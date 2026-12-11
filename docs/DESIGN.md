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

## 4. 第二阶段演进预留钩子

当前 v1 版本保持核心协议简洁稳定，文档与契约中为后续第二阶段演进预留三个低耦合扩展点：

1. **动态混合微批打包对齐（Mixed Dynamic Packing Hook）**：`FeedWindowPolicy` 与 `TowerRingReduceService` 预留 `pack_strategy` 扩展位，可在 v2 中接入按喷嘴组异构长度打包与子批边界对齐校验。
2. **双版本灰度影子回滚隔离（Canary Shadow Dual-Version Hook）**：`DairySnapWalStore` 的 `dairy_rules` 表已包含 `mode` 字段，v2 可在同一采样流上并行运行主版本与影子版本累积器并在回滚时零污染切换。
3. **自适应离群分片降权与增量对账快照（Adaptive Outlier Downweighting Hook）**：`ScorchDriftFenceService` 的隔离决策契约预留 `weight_dampening` 系数，v2 可结合历史对账快照对高黏壁风险环区执行平滑降权而非硬隔离。
