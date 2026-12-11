> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# spray_milk_reduce

乳品喷雾干燥塔雾化乳粉水分微批分片聚合与重排等价后端服务（纯 Python 3.11 标准库实现）。

本项目面向乳品离心喷雾干燥塔的在线水分与热焓采样场景，解决单条流入、微批切分、整批重算、乱序重排及多塔环分片聚合时的数值偏移问题，同时结合 SQLite WAL 标定快照库完成规则版本传播、迟到分片撤回、进排风温差梯度累积与焦粉黏壁漂移拦截。

## 本地运行与测试

无需安装任何第三方依赖，直接使用 Python 3.11+ 运行单元测试与命令行工具：

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本地已安装 pytest，也可直接执行
pytest -q

# 运行端到端乳粉水分聚合演示
PYTHONPATH=src python3 -m spray_milk_reduce.cli demo

# 运行吞吐、P95 时延与 tracemalloc 内存基准
PYTHONPATH=src python3 -m spray_milk_reduce.cli bench --items 600 --batches 6

# 运行五态切批等价、并发换版冲突与迟到分片撤回回放
PYTHONPATH=src python3 -m spray_milk_reduce.cli fault-replay

# 本地启动 HTTP API 服务（默认端口 8000）
PYTHONPATH=src python3 -m spray_milk_reduce.cli serve --host 127.0.0.1 --port 8000
```

## 系统架构与模块职责

代码位于 `src/spray_milk_reduce/`，按单向无环依赖（DAG）划分为 7 个独立业务子包与顶层编排层，跨模块仅通过公开契约 `contracts.py` 与服务门面 `service.py` 交互：

1. `atomizer_run_feed`：离心雾化盘与干燥塔环采样流接入、因果水位过滤、CIP 清洗/填充/哨兵掩码隔离与规范键排序。
2. `powder_humid_norm`：高基线乳粉含水率与进风热焓中心化归一化、零方差与空塔环保护，以及规则版本标定参数绑定。
3. `tower_ring_reduce`：干燥塔上/中/下三环规范键二叉树双精度补偿归约、五态切批/重排等价聚合、喷嘴 × 塔环双精度水分统计与迟到分片精确撤回。
4. `inlet_temp_accum`：进排风温差控制梯度微批累积、确定性 L2 范数限幅、版本绑定衰减调度与换版/回滚缓冲区隔离。
5. `scorch_drift_fence`：焦粉斑点与黏壁漂移监测、极端得分防上下溢偏移归一权重计算与离群环区隔离动作生成。
6. `dairy_snap_wal`：基于 SQLite WAL 的标定快照存储（`dairy_rules`、`ring_commits`、`tower_snapshots`、`packing_buffers`、`control_checkpoints`、`packing_runs`），提供 `BEGIN IMMEDIATE` 乐观锁、幂等重放、撤回标记、版本回滚与重启续跑检查点。
7. `mixed_dynamic_packing`：第二阶段混合动态打包，按事件时间确定性决定合批时机（全喷嘴到齐/容量/水位老化）并给出机器可读理由，仅缓冲常数大小充分统计量。
8. `spray_order_bench`：单条/微批/整批/乱序/多分片五态等价对拍验证器、故障注入回放与 `tracemalloc` O(N) 内存基线压测。

顶层编排包含 `pipeline.py`、`http_api.py`、`cli.py` 与 `__main__.py`。设计细节与第二阶段演进接口见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP API 接口说明

服务基于标准库 `http.server.ThreadingHTTPServer` 提供 JSON 接口，统一前缀为 `/api/v1/spray/`：

- `GET /healthz`：健康检查与活动标定版本状态。
- `GET /routes`：列出当前注册的全部路由元数据。
- `POST /api/v1/spray/runs`：提交干燥塔乳粉采样微批，执行水位过滤、中心化归一、分片归约、梯度累积、漂移检测并提交 WAL 快照。
- `GET /api/v1/spray/state`：查询当前活动规则版本、三环聚合统计、梯度累积器状态与漂移隔离记录。
- `GET /api/v1/spray/audit`：查询最近提交批次摘要、幂等重放计数、撤回记录与五态一致性核验结果。
- `POST /api/v1/spray/rollback`：切换或回滚至目标标定规则版本，并同步隔离旧版本未提交梯度状态。

### 第二阶段：混合动态打包与喷嘴水分接口

- `POST /api/v1/spray/packing/runs`：按 `run_id` + `batch_key` 提交一个喷嘴/混合子批；系统依据 `PackingPolicy`（全喷嘴到齐、容量上限、事件时间水位老化）自动决定何时合批，并在 `packing_decision.reason` 返回理由。合批时一个逻辑 run 只产生一次温控梯度 step，拆批/乱序/并发/重启续跑的最终温偏与整批回放严格一致。
- `POST /api/v1/spray/packing/flush`：显式关闭一个在途逻辑 run。
- `POST /api/v1/spray/packing/sweep`：按给定事件时间水位批量关闭超龄在途 run。
- `GET /api/v1/spray/packing/state`：查询在途 run、打包策略、合批审计（含单调 `run_epoch` 与合批理由）与打包路径温控状态。
- `GET /api/v1/spray/nozzles`：返回各喷嘴各塔环的水分充分统计量；混报与单报一致，CIP 洗塔空位、填充帧、哨兵/超窗样本零贡献。

打包子批与累积器检查点均持久化于 SQLite WAL，进程重启后调用 `recover_packing_state`（pipeline 构造时默认自动执行）即可无损续跑。

## 容器化部署（可选）

如需以容器方式运行服务，可使用根目录提供的编排配置将容器 8000 端口映射到宿主 18460 端口：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18460/healthz
```
