# 接口与不变量规范（SPEC）

## 1. 核心数据契约

### 1.1 采样记录 `SpraySample` (`atomizer_run_feed`)
- `sample_id: str`：全局唯一采样编号。
- `nozzle_id: str`：离心雾化盘或喷嘴编号（如 `NZ-01`）。
- `ring_zone: str`：塔环区域，合法集合为 `{"upper", "middle", "lower"}`。
- `event_ts_ms: int`：传感器事件时间戳（毫秒）。
- `moisture_pct: float`：乳粉含水率读数（%），哨兵值 `<= -900.0` 或非有限值将被掩码隔离。
- `inlet_enthalpy_kj: float`：进风热焓读数（kJ/kg），允许包含 `1e8+` 高基线偏置。
- `exhaust_temp_c: float`：排风温度读数（℃）。
- `speck_index: float`：焦粉斑点光学指数（可为极端大值或负值）。
- `cip_wash_active: bool`：是否处于 CIP 清洗时段。
- `is_padding: bool`：是否为微批对齐填充帧。

### 1.2 标定规则版本 `DairyRuleVersion` (`dairy_snap_wal`)
- `rule_version: int`：单调递增版本号（默认初始版本 `1`）。
- `formula_code: str`：乳粉配方编码（如 `WMP-26`）。
- `target_moisture_pct: float`：目标含水率中心。
- `enthalpy_baseline_kj: float`：进风热焓标定基线。
- `moisture_scale: float`：含水率归一化缩放因子（必须 `> 0`）。
- `grad_decay: float`：进排风温差梯度衰减因子（`(0, 1]`）。
- `max_grad_norm: float`：L2 梯度范数限幅上限（`> 0`）。
- `scorch_threshold: float`：焦粉风险权重隔离阈值（`[0, 1]`）。
- `mode: str`：规则运行模式（v1 固定为 `"active"`，v2 预留 `"shadow"`）。

## 2. 数值与状态不变量

1. **五态等价不变量**：对同一批有效采样，分别以单条流、微批（如 batch=3）、整批、随机乱序、按环分片五种模式执行归一化与塔环归约，任意环区的均值、方差与加权残差最大绝对误差必须 `< 1e-12`。
2. **掩码零贡献不变量**：任意增加或篡改 `is_padding=True`、`cip_wash_active=True` 或哨兵/非有限值样本，所有有效统计量、梯度更新值与漂移权重必须保持严格一致。
3. **高基线抗抵消不变量**：当采样值叠加 `1e9` 级别常量偏移时，归一化后中心值与标准差相对无偏移基线的误差必须 `< 1e-9`，且不得出现负方差、除零或 `NaN`。
4. **极端风险得分有限性不变量**：焦粉风险输入在 `[-1e4, +1e4]` 区间内时，输出权重全部有限、非负、总和误差 `< 1e-12`，且对整体加常数偏移严格不变。
5. **因果水位不变量**：所有 `event_ts_ms > watermark_ms` 的样本被强制拦截至 `future_fenced`，绝不参与当前窗口统计。
6. **并发与幂等不变量**：SQLite WAL 提交在 `expected_rule_version` 不匹配当前活动版本时必须拒绝并抛出冲突异常；重复提交相同 `batch_key` 返回幂等重放标记且不重复修改累积器与快照。
7. **换版与回滚隔离不变量**：激活新版本或回滚旧版本后，温控梯度累积器必须隔离清空先前版本的未结算微批缓冲，防止跨版本梯度污染。
8. **内存线性边界不变量**：处理规模 `N` 扩大时，流式聚合状态内存保持常数级，单批端到端处理峰值内存呈 `O(N)` 线性增长。

## 3. CLI 与 HTTP 协议约定

### 3.1 CLI 子命令
- `demo`：运行默认乳粉干燥塔合成采样流水线并输出 JSON 诊断摘要。
- `bench --items <N> --batches <B>`：输出吞吐（samples/sec）、P95 单批耗时（ms）与 `tracemalloc` 峰值内存（KB）。
- `fault-replay`：执行五态等价验证、并发版本冲突回放与迟到分片撤回核验，输出 JSON 报告。
- `serve --host <H> --port <P>`：启动多线程标准库 HTTP 服务。

### 3.2 HTTP 端点
- `GET /healthz` -> `200 OK`，返回服务状态、活动规则版本与已提交批次数。
- `GET /routes` -> `200 OK`，返回全部已注册端点列表。
- `POST /api/v1/spray/runs` -> `200 OK` / `400` / `409`，提交批次采样；版本冲突返回 `409 Conflict`。
- `GET /api/v1/spray/state` -> `200 OK`，返回当前规则版本、三环统计、温控状态与隔离清单。
- `GET /api/v1/spray/audit` -> `200 OK`，返回提交审计历史与撤回计数。
- `POST /api/v1/spray/rollback` -> `200 OK` / `400` / `404`，切换或回滚至指定规则版本。
- 未注册路径 -> `404 Not Found` JSON 错误体。

## 4. 第二阶段协议扩展约束

第二阶段引入混合动态打包、双版本灰度影子回滚与自适应降权时，必须保持以上全部 v1 契约字段向后兼容，新增字段一律提供保守默认值以确保现有客户端与回放测试持续通过。

## 5. 第二阶段混合动态打包契约（已落地）

### 5.1 喷嘴 × 塔环水分采样接口
- `GET /api/v1/spray/nozzles` 返回 `{nozzle_id: {ring_zone: 水分充分统计量}}`，每个喷嘴在每个塔环上的计数、均值、方差均由与塔环归约同一套 double-double 合并核产生。
- **混报/单报一致性**：同一批有效采样无论以单条混合上报还是按喷嘴拆批上报，喷嘴水分结果严格一致；将喷嘴 × 环状态按环向上合并可复现环级摘要（投影 float 误差为 0，DD 低位肢重结合噪声 `< 1e-15` 相对误差）。
- **掩码零贡献延续**：CIP 洗塔空位（`cip_wash_active`）、微批填充（`is_padding`）、哨兵/非有限值与超水位（`future_fenced`/`late_dropped`）样本在 feed 层即被隔离，绝不进入任何喷嘴统计。

### 5.2 系统决策的混合动态打包
- 客户端只负责提交子批（`POST /api/v1/spray/packing/runs`，携带 `run_id` + `batch_key`），**合批时机由系统决定**并在 `packing_decision.reason` 给出机器可读理由：
  - `all_nozzles_reported`：预期喷嘴全部到齐（最高优先级）；
  - `capacity_limit`：缓冲样本数或子批数达到 `PackingPolicy` 上限；
  - `watermark_age`：最老缓冲事件（按子批内最小事件时间）相对事件时间水位超过 `watermark_age_ms`，全部触发仅依赖事件时间、不依赖墙钟，保证可确定性重放；
  - `explicit_flush`：`POST /api/v1/spray/packing/flush` 显式关单；`POST /api/v1/spray/packing/sweep` 按水位批量老化。
- 打包器只保留常数大小 double-double 充分统计量，不保留随样本量增长的明细。

### 5.3 温偏拆批等价与重启续跑
- 一个逻辑 run 关闭时只产生**一次**梯度累积与一次 `finalize_step`，因此拆批、乱序、并发交错与整批回放的最终进风温偏（`ring_temp_offsets_c`）严格一致，LR 衰减按 run 步数推进。
- 子批先持久化进 SQLite WAL（`packing_buffers`，按 `(run_id, batch_key)` 幂等），累积器检查点（`control_checkpoints`）在每次合批后写入；进程重启通过 `recover_packing_state` 从缓冲行重建在途 run，续跑结果与无重启一致且不重复计数。
- run 可重复打开/关闭，`packing_runs` 以单调 `run_epoch` 记录每次关闭实例及其合批理由；换版/回滚清空旧版本全部在途缓冲（版本隔离）。

### 5.4 资源边界
- 流式聚合状态（环 + 喷嘴 × 环累积器、梯度累积器、打包缓冲）保持常数大小，与已关闭 run 数量无关；单批端到端处理峰值内存仍为 O(N)，处理耗时相对 v1 路径无显著回归（同规模实测约 1.0–1.1 倍）。
