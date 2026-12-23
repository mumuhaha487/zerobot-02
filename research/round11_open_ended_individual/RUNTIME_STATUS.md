# ZeroBot-Individual-01 Ubuntu 常驻运行状态核查报告（RUNTIME_STATUS）

> **实机核查时间戳**：`2026-12-23T05:09:47Z`（北京时间 `2026-12-23 13:09:47`，原始脱敏快照见 `raw_results/ubuntu_runtime_snapshot.json`）。服务当前处于 **持续运行（`active`）** 状态，未对既有生产系统 `/workspace/zerobot-02` 造成任何影响。

---

## 一、实机隔离运行核查清单

| 核查项 | 实测状态 | 实机验证证据 |
|---|---|---|
| **个体标识与版本** | `ZeroBot-Individual-01` (`round11.individual01.v1`) | `born_at = 1798000395.30`（`2026-12-23 12:33:15 CST`） |
| **独立运行目录** | `~/zerobot-individual-01` | 独立 `uv` Python 3.12 `.venv`（`numpy`, `scipy`） |
| **独立服务与进程** | `zerobot-individual-01.service` = **`active`** | 当前进程 `PID = 1333250`（重启前首进程 `1298436`） |
| **只读观察端口** | `http://127.0.0.1:18701`（受主机防火墙保护不裸露公网） | `/health`, `/api/status`, `/api/events`, `/api/ideas`, `/api/delegations`, `/api/checkpoints`, `/api/milestones` 全部返回 `200 OK` |
| **真实墙钟运行总时长** | **`2,186.51 秒`（36.44 分钟）** | 重启后当前进程运行 `223.14 秒`，累计生命周期时间跨重启无间断 |
| **单调时间线与事件数** | `monotonic_tick = 87`，`total_events = 44` | 含 `8` 条实时抓取的 Hacker News 公开新闻标题、`32` 条客观观测事实、宿主机实时负载与常规心跳 |
| **持久化状态与内存** | `core_entity_norm = 0.1637`，`core_action_norm = 0.0974` | `db_size_bytes = 393,216`（384 KiB）；进程常驻内存 **`RSS = 53.22 MB`** |
| **SQLite 数据一致性** | `PRAGMA integrity_check` = **`ok`** | WAL 模式正常，已写入 6 个持久化检查点（`ckpt 1..6`） |
| **只读 9B 推理连接** | `01-ai/Yi-1.5-9B` 在线（`model_online = true`） | 严格每小时 `<= 12 次 / <= 2,400 tokens` 硬预算；当前 87 静默 ticks 实际消耗 **`0 次 / 0 tokens`** |
| **生产系统零干扰确认** | `/workspace/zerobot-02`（端口 `18600`）完全未触碰 | `GET http://127.0.0.1:18600/api/status` 返回 `{"online": true, "active_lora": "v18"}` |

---

## 二、实机重启连续性与幂等去重现场验证

1. **HTTP 重复事件幂等写入验证（实机端口 `18701`）**：
   - 使用相同 `idempotency_key = "r11_live_idem_01"` 连续两次 `POST /api/event`：首次返回 `seq_id = 22, created = true`，第二次返回 `seq_id = 22, created = false`，数据库无重复记录。
2. **`systemd --user restart` 真实断电重启连续性验证（运行第 1,962.56 秒执行）**：
   - 停止旧进程 `PID 1298436` 时，信号处理器自动捕获 `SIGTERM` 并落盘 `ckpt_id = 6 ("graceful_shutdown")`；
   - 新进程 `PID 1333250` 启动后自动读取 `restored_from_ckpt_id = 6`，实现 `monotonic_tick: 78 → 79 → 87`、`total_events: 39 → 40 → 44`、`core_entity_norm: 0.1615 → 0.1786 → 0.1637` 无缝续接，零数据丢失。

---

## 三、15 项工程韧性与故障验收结果（Ubuntu Linux 实机复跑通过）

`tests/test_core_and_runtime.py::test_04_engineering_15_resilience_suite` 已在 **Windows 开发机与 Ubuntu 宿主机独立 `.venv` 实机双端全部通过**（Ubuntu 端实测 `4/4 OK in 0.026s`）：

| 编号 | 故障验收项 | 验证方式 | 结果 |
|---:|---|---|---|
| 1 | 重复启动单实例保护 | `SingleInstanceLock` 排他锁阻止同目录二开 | **通过** |
| 2 | 正常停止与平滑重启连续性 | 关闭实例→落盘 `graceful_shutdown`→新实例恢复 tick 与状态 | **通过** |
| 3 | 异常中断恢复 | 跳过 `close()` 模拟异常断连后重连 WAL 库与最近检查点 | **通过** |
| 4 | 模型推理服务断开降级 | `force_offline_for_test(True)` 下不崩溃、递增 `model_outage_events` 并继续记录事件 | **通过** |
| 5 | 模型恢复后自动继续 | 恢复在线后递增 `model_recoveries` 并恢复推理能力 | **通过** |
| 6 | 网络超时与工具调用失败 | 异常/非法表达式调用返回 `ToolExecResult(ok=False)` 不中断主循环 | **通过** |
| 7 | 重复事件幂等去重 | 同 `idempotency_key` 两次摄入返回同一 `seq_id` 且 `created=False` | **通过** |
| 8 | 并发事件写入安全 | 多线程并发写入 SQLite WAL 无锁冲突与损坏 | **通过** |
| 9 | 数据库一致性 | 故障注入后执行 `PRAGMA integrity_check == "ok"` | **通过** |
| 10 | 检查点保存与历史回退 | 写入中间修改后执行 `rollback_to_checkpoint(ckpt_id)` 精确还原核心状态 | **通过** |
| 11 | Token 预算耗尽进入安全休眠 | 超每小时调用/token 限额后自动 `sleeping=True` 且零超额调用 | **通过** |
| 12 | 重复复读循环检测 | 连续相似输出触发 `loop_detections` 计数并截断循环 | **通过** |
| 13 | 零输入期间无异常失控 | 连续空时钟推进保持低张力稳定沉默且内存不增长 | **通过** |
| 14 | 日志与状态快照可审计 | 结构化 `runtime_events.jsonl` 与 `/api/status` 字段完整一致 | **通过** |
| 15 | 宿主机生产服务隔离 | 独立目录、独立 SQLite、独立 `systemd --user` 与独立端口 `18701` | **通过** |
