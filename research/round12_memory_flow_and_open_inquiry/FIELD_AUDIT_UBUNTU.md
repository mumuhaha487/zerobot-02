# ZeroBot-Individual-01 现场只读核查记录（FIELD_AUDIT_UBUNTU）

> **只读现场核查时间（UTC）**：`2026-12-23T05:46:23Z`（北京时间 `2026-12-23 13:46:23`）  
> **核查方式**：全程严格只读（`systemctl --user show`、`ps`、`ss`、`curl GET`、`sqlite3 ...?mode=ro`、`sha256sum`），未向原个体 `ZeroBot-Individual-01` 或生产系统 `/workspace/zerobot-02` 写入任何字节。

---

## 一、远端仓库与本地工作区起始核查

1. **GitHub 远端最新提交**：`https://github.com/mumuhaha487/zerobot-02` 仅存在 `main` 分支，HEAD 精确为第十一轮复核基准 **`f251bf76fbda6665a9494d2b564520742143ca4b`**，无未合并新分支或他人并行提交。
2. **宿主机并行进程核查**：除既有生产服务（`/workspace/zerobot-02` `PID 2427063` 端口 `18600`、其他长期后台进程）与本项原研究个体 `ZeroBot-Individual-01`（`PID 1333250` 端口 `18701`）外，无其他第十二轮或冲突实验在跑。
3. **本轮隔离工作方式**：使用独立 Git worktree 与新分支 `round12-memory-flow-audit`，全部新增代码/结果放在 `research/round12_memory_flow_and_open_inquiry/`，不触碰第十一轮及更早档案。

---

## 二、原研究个体 `ZeroBot-Individual-01` 实机现状与自 R11 快照以来的真实增量

| 核查项 | 第十一轮旧快照 (`2026-12-23T05:09:47Z`) | 本次只读核查 (`2026-12-23T05:46:23Z`) | 自旧快照以来净增量 |
|---|---|---|---|
| 用户服务状态 | `active` (`PID 1333250`) | `active` (`running`, `PID 1333250`, `NRestarts=0`) | 无意外重启，稳定连续运行 |
| 监听端口 | `0.0.0.0:18701` | `0.0.0.0:18701`（注：保留原个体不动；新副本将严格仅监听 `127.0.0.1:18702`） | — |
| 首次启动后**日历时长** | `2,186.51 s` (36.44m) | **`4,388.14 s` (73.14m)**（已真实跨过 **`T+1h = 3,604.40 s`**） | `+2,201.63 s` (+36.69m) |
| 当前进程**真实存活时长** (`PID 1333250`) | `223.14 s` | **`2,424.77 s` (40.41m)**（启动于 `2026-12-23 13:05:58 CST`） | `+2,201.63 s` |
| 历史累计**真实进程存活时长** | `2,186.25 s` | **`4,387.88 s`**（首进程 `1,963.11 s` + 重启停顿 `0.261 s` + 现进程 `2,424.77 s`） | `+2,201.63 s` |
| **模拟时长** | `0 s` | **`0 s`**（全真实墙钟） | `0` |
| 单调周期 `monotonic_tick` | `87` | **`175`（API）/ `176`（DB 随后 1 步）** | **`+88 ~ +89` 周期** |
| 数据库事件总数 `timeline_events` | `44` (`seq_id 1..44`) | **`85` (`seq_id 1..85`)** | **`+41` 事件**（`system_telemetry +15`, `routine +10`, `mundane_note +9`, `public_feed +7`） |
| 离线重放 `offline_replays` | `20` | **`42`** | **`+22` 次** |
| 偶然噪声抑制 `aleatoric_suppressions` | `5` | **`9`** | `+4` 次 |
| 记忆表计数 `memories` | `32 observed_fact`, `8 external_info` | **`47 observed_fact`, `15 external_info`**（其余 23 条重复文本被指纹合并） | `+15 observed_fact`, `+7 external_info` |
| 检查点 `checkpoints` | `6` (`ckpt 1..6`) | **`12` (`ckpt 1..12`，最新 `periodic_tick_165`)** | **`+6` 个周期检查点** |
| 最后检查点之后已提交事件 | — | **`5` 条 (`seq_id 81..85`)**（证明真实库常态存在检查点后未落盘核心态缺口） | — |
| 模型调用尝试 / 成功次数 | `0 / 0` | **`0 / 0`**（`active_lora` 仍为 `"unknown"`，因尚未实发任何请求） | `0 / 0` |
| JSONL 日志行数与缺口 | — | `102` 行（`2 runtime_started`, `85 event_ingested`, `12 checkpoint_saved`, `3 milestone_reached`），**`> 180s` 缺口数为 `0`**，事件时间 `> 300s` 缺口数为 `0` | 完整连续 |
| 进程内存 RSS / DB 大小 | `53.22 MB` / `384 KiB` | `53.46 MB` (`systemd MemoryCurrent=28.25 MiB`) / `384 KiB` | 稳定无泄漏 |
| 生产服务 `/workspace/zerobot-02` (`18600`) | `online: true, active_lora: v18` | `online: true, active_lora: v18` (`PID 2427063`, 运行 4 天 17 小时) | 100% 未触碰 |

---

## 三、已核实的线上部署代码来源与第十一轮关键结构缺陷定位

对 Ubuntu `~/zerobot-individual-01` 全部已部署 Python 文件计算 SHA-256，与 GitHub 基准 `f251bf7` 的 `research/round11_open_ended_individual/` 源码逐字节一致（`individual_daemon.py = a81b20abebcfb30f...`，`cognitive_core_v2.py = 51cffae2da0c883e...`，`memory_store.py = 90fd186f0e9914b4...`）。

本次只读核查直接确认了原个体在运行层面的五项客观事实（均为本轮隔离副本与对照实验的直接切入点）：
1. **实体偏好未接入检索**：`individual_daemon.py:L354` 仅调用 `store.retrieve_memories(query_hint, limit=4)`，`self.core.h_entity` 从未参与记忆排序；
2. **`retrieve_memories` 存在查询副作用**：`memory_store.py:L324` 每次查询都会执行 `UPDATE memories SET access_count=access_count+1`，若多策略顺序共享同一库会导致先查者污染后查者的冷却因子；
3. **`model_online=True` 未经连通性实证**：`Yi9BCompletionsAdapter.__init__` 默认置 `_online = True`；原个体运行 73 分钟因张力始终 `< 0.24` 从未发出真实请求，故尚未在独立进程内实证后端连通性与可核验元数据；
4. **重启丢失运行态与小时预算窗口**：`hourly_call_timestamps`、`hourly_token_records`、`pending_salient_events`、`last_obs_vec`、`recent_outputs` 在旧版中全为内存变量，重启后预算清零且检查点后事件（如当前 `seq_id 81..85`）不会被补重放；
5. **中文编码边界**：`embed_text_latent` 使用 `re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]{2,}", ...)`，连续无空格中文整句会被当成单一整串 token 哈希，将在本轮第 6 项中定量解剖。
