# 设计文档：乳品喷雾干燥塔乳粉水分微批分片聚合架构

## 1. 业务背景与数值挑战

乳品离心喷雾干燥塔在连续生产全脂/脱脂乳粉时，上环（雾化区）、中环（主蒸发区）与下环（锥底流化区）的近红外水分仪与热焓传感器会以不同微批大小、分片路由与网络延迟上报读数。工业现场同时面临以下核心工程问题：

1. **切批与乱序引发的数值漂移**：单条流式处理、微批聚合、整批重算、乱序到达与按环分片并行计算时，普通浮点累加会因结合律失效产生漂移，进而扰动下游水分判定与温控反馈。
2. **高基线偏移与退化输入**：累计热焓计数器与含水率偏置可能处于 `10^8~10^9` 量级，直接展开平方和会出现灾难性抵消；设备空转或恒值期间则易触发除零或 `NaN`。
3. **CIP 原位清洗与填充掩码污染**：干燥塔切换班次或执行 CIP 清洗期间的无效帧、补齐帧和哨兵值若混入统计，将直接扭曲有效乳粉水分分布。
4. **因果水位越界与迟到分片**：未来时间戳样本若泄露入当前窗口会破坏在线评估因果性；迟到但已被确认需撤销的错误分片必须支持精确可逆撤回。
5. **标定规则换版与并发写入冲突**：切换乳粉配方标定版本时，并发旧版本写入必须被乐观锁拒绝，且旧版本的未提交温控梯度不得混入新版本。

## 2. 分层无环模块依赖（DAG）

```text
Level 0: atomizer_run_feed (采样流接入/水位/掩码)      dairy_snap_wal (SQLite WAL 规则与快照库)
                 \                                           /    |     \      \
Level 1:          `----------> powder_humid_norm <----------'     |      |      |
                                      |                           |      |      |
Level 2:                       tower_ring_reduce <----------------'      |      |
                                   /       \                             |      |
Level 3:           inlet_temp_accum <-------+----------------------------'      |
                   scorch_drift_fence <-----+-----------------------------------'
                                   \       /
Level 4:                       spray_order_bench
                                      |
Orchestration:        pipeline.py -> http_api.py / cli.py -> __main__.py
```

### 跨模块规则版本传播

`dairy_snap_wal` 维护权威活动规则 `DairyRuleVersion`（包含 `rule_version`、`target_moisture_pct`、`enthalpy_baseline_kj`、`moisture_scale`、`grad_decay`、`scorch_threshold`），并传播至下游 4 个核心模块：

- `powder_humid_norm`：绑定规则基线与尺度参数执行中心化归一化。
- `tower_ring_reduce`：将分片聚合结果锚定至规则版本并生成确定性摘要。
- `inlet_temp_accum`：绑定梯度衰减系数，并在版本切换或回滚时触发累积器隔离重置。
- `scorch_drift_fence`：绑定焦粉漂移阈值判定离群环区隔离动作。

## 3. 关键数值与状态一致性机制

### 3.1 规范键二叉树双精度补偿归约

`tower_ring_reduce` 对每个有效样本按不可变规范键 `(ring_zone, event_ts_ms, nozzle_id, sample_id)` 排序，随后按固定配对二叉树折叠，每步使用无误差浮点变换（double-double `(hi, lo)` 对）累积有效计数、偏移均值与二阶中心偏差和。分片合并时使用精确并行中心矩合并公式，使单条、微批、整批、乱序与多分片五种路径的最大偏差严格低于 `1e-12`。

### 3.2 迟到分片可逆撤回与 O(N) 有界内存

各塔环仅保留常数大小的充分统计量（计数、中心均值、中心平方偏差和）及固定上限的滚动审计队列，不保存随样本量二次增长的历史明细副本。撤回已提交分片时，通过逆向并行中心矩公式精确扣除分片贡献并持久化撤回记录。

### 3.3 极端得分防溢权重与 SQLite WAL 事务

`scorch_drift_fence` 对三环焦粉风险得分先减去最大得分后再做指数映射与补偿归一，彻底规避极大正值溢出与极小负值全下溢导致的 `0/0` 异常。`dairy_snap_wal` 采用 `WAL` 日志模式和 `BEGIN IMMEDIATE` 显式写锁，对 `expected_rule_version` 执行乐观锁校验，并通过 `batch_key` 唯一约束保证重复提交幂等。

## 4. 第二阶段演进：混合动态打包（已实现）

第二阶段在保持 v1 全部模块与契约向后兼容的前提下，落地了动态混合微批打包，并为双版本灰度与自适应降权保留剩余两个低耦合扩展点。

### 4.1 新增模块与依赖位置

```text
Level 0: atomizer_run_feed   dairy_snap_wal (新增 packing_buffers/control_checkpoints/packing_runs 表)
                 \                  /
Level 1:          powder_humid_norm
                          |
Level 2:           tower_ring_reduce (新增 nozzle x ring 双精度累积器与状态快照/恢复)
                     /            \
Level 3:  inlet_temp_accum   scorch_drift_fence
                     \            /
Level 3.5:        mixed_dynamic_packing  <-- 第二阶段：系统决策合批（仅依赖充分统计量）
                          |
Level 4:            spray_order_bench
                          |
Orchestration: pipeline.py (ingest_packing_sub_batch/flush/sweep/recover) -> http_api.py / cli.py
```

`mixed_dynamic_packing` 不接触原始样本，只接收上游已归约的常数大小 double-double 状态，因此内存与喷嘴/环组合数成正比、与样本总量无关。

### 4.2 喷嘴维度归约如何保证混报/单报一致

`tower_ring_reduce` 在环累积器之外并行维护 `(nozzle_id, ring_zone)` 维度的同构 `RingAccumulatorState`，二者复用 `_binary_tree_fold` 与 `merge_ring_states` 同一套无误差 double-double 核。混报（一个子批含多喷嘴）与单报（每子批一喷嘴）只是对同一批规范键叶子的不同分组，结合律保证：

1. 喷嘴 × 环投影水分在两种上报方式下逐位一致；
2. 喷嘴状态按环向上合并复现环级摘要（float 投影误差为 0）；
3. 掩码样本在 Level 0 已零贡献，喷嘴统计天然不被洗塔/填充/超窗帧污染。

### 4.3 系统决策合批与确定性重放

`MixedDynamicPackingService` 的合批判定是事件时间、水位、缓冲容量与已观测喷嘴集合的纯函数，触发优先级固定为：全喷嘴到齐 → 容量上限 → 水位老化。所有阈值来自不可变 `PackingPolicy`，不读取墙钟，因此整批回放会复现与在线拆批完全相同的合批点，进而产生相同的梯度步数与温偏。

### 4.4 温偏拆批等价、并发与重启续跑

- 一个逻辑 run 关闭时，pipeline 用**独立的临时 reducer** 仅对该 run 的合并状态求一次 run 级归约并驱动一次梯度 step；长生命周期全局累积器只服务跨 run 的喷嘴水分查询接口，避免重启后把恢复的在途子批重复计入 run 级温偏。
- HTTP 提交由进程内 `RLock` 串行化，SQLite 侧 `BEGIN IMMEDIATE` 与 `(run_id, batch_key)` 主键保证跨进程/跨线程的幂等与不丢不重。
- 子批先写 `packing_buffers` 再改内存；累积器检查点每次合批后落 `control_checkpoints`。重启时打包缓冲只从缓冲行这一个事实来源重建，消除双重装载；`run_epoch` 单调递增以支持同一 `run_id` 的重复开关。
- 换版/回滚通过 `clear_packing_buffers_for_rule` 丢弃旧版本在途缓冲，并重置打包/环/梯度累积器，实现跨版本零污染。

### 4.5 资源边界

打包路径不保存样本明细，流式状态为常数大小；基准脚本（`bench_scripts/`）实测同规模下打包路径耗时约为 v1 的 1.0–1.1 倍、单批峰值内存仍随 N 线性且绝对值约百 KB 级，满足 SPEC 第 8 条不变量。

### 4.6 剩余预留钩子

1. **双版本灰度影子回滚隔离（Canary Shadow Dual-Version Hook）**：`dairy_rules.mode` 字段已支持 `active`/`shadow`，可在同一采样流上并行主/影子累积器。
2. **自适应离群分片降权（Adaptive Outlier Downweighting Hook）**：`RingQuarantineAction.weight_dampening` 系数已预留，可结合对账快照做平滑降权而非硬隔离。
