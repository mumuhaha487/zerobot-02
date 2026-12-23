# Items 1–4：Ubuntu 实机隔离副本、9B 连通性实证与共享预算账本（UBUNTU_REPLICA_AND_BUDGET_LEDGER）

> **最新现场核查时间（UTC）**：`2026-12-23T06:12:50Z`（北京时间 `2026-12-23 14:12:50`；脱敏原始凭据见 `raw_results_r12/ubuntu_live_field_snapshot.json`）。

---

## 一、原个体、隔离副本与既有生产服务三方状态核对

| 维度 | 生产系统 `/workspace/zerobot-02` | 原研究个体 `ZeroBot-Individual-01` | 本轮隔离副本 `ZeroBot-Individual-01-R12-Replica` |
|---|---|---|---|
| **服务状态 / PID** | `active` (`PID 2427063`) | `active` (`PID 1333250`, `NRestarts=0`) | **`active` (`PID 1383890`, `NRestarts=0`)** |
| **监听地址与端口** | `0.0.0.0:18600`（未触碰） | `0.0.0.0:18701`（未触碰） | **`127.0.0.1:18702`（严格仅本机回环只读）** |
| **代码与数据库隔离** | 生产独立 | 原个体独立（零写入、零调参、零探针） | 独立目录 `~/zerobot-individual-01-r12-replica`、独立 `.venv`、独立 SQLite WAL、独立锁、独立用户服务 |
| **首次启动后日历时长** | 4d 17h+ | **`5,975.17 s` (99.59 min)** | **`1,145.73 s` (19.10 min)**（出生 `05:53:44Z`） |
| **真实进程存活时长** | 4d 17h+ | 现进程 `4,011.8 s` / 累计 `5,974.9 s` | **`1,145.73 s`**（`process_start_count=1`） |
| **模拟时长** | `0 s` | `0 s` | **`0 s`** |
| **单调周期 `monotonic_tick`** | — | `238`（自 R11 旧快照 `87` 新增 `+151`） | `238`（自备份截点 `192` 推进 **`+46` 真实周期**） |
| **真实里程碑状态** | — | `T+10m`, `T+30m`, `T+1h` 已到达 | **`T+10m` 已真实到达**；`T+30m..T+7d` 标为 `pending_real_time` |
| **真实 9B 请求尝试 / 成功** | `online: true, active_lora: v18` | **`0 / 0`**（全程保持原状） | **连通性测试 `1/1` + 自然触发 `3/3`（`failed=0`）** |

---

## 二、Item 2：SQLite 在线一致备份血缘与截点对账

- **备份方式**：`sqlite3.Connection.backup()` 经只读 URI (`?mode=ro`) 在原个体持续运行期间完成一致热备，未中断原服务。
- **血缘记录（`replica_lineage.json`）**：
  - `source_individual_id`: `ZeroBot-Individual-01`
  - `source_code_commit`: `f251bf76fbda6665a9494d2b564520742143ca4b`
  - `backup_utc`: `2026-12-23T05:53:42Z`
  - `source_ckpt_id = replica_ckpt_id = 13`；`cutoff_seq_id = 92`；`cutoff_tick = 192`
  - 行数对账：`source_counts == replica_counts == {"events": 92, "memories": 65, "checkpoints": 13}`，`parity_ok = True`，`sqlite_integrity_check = "ok"`。
  - 副本启动时自动补处理 `ckpt 13` 之后的 **`5` 条已提交事件**（`recovered_gap_events_on_start = 5`），并将全部 `92` 条旧记录来源标记为 **`legacy_unknown`**。

---

## 三、Item 3：显式标注的真实 9B 连通性测试凭据

- **测试时间（UTC）**：`2026-12-23T05:53:44Z`，`request_tag = "connectivity_test"`
- **请求参数**：`model="01-ai/Yi-1.5-9B"`, `max_tokens=8`, `temperature=0.0`, `top_p=0.92`, `repetition_penalty=1.05`, `stop=["\n"]`
- **发送可见输入原文**：`Connectivity test (no task). Reply with one word: OK.\nAnswer:`
- **真实返回结果**：
  - `http_status`: **`200`**, `ok: true`, `latency_sec: 1.795 s`
  - `model_returned`: **`"01-ai/Yi-1.5-9B"`**
  - `active_lora_returned`: **`"v18"`**（后端响应直接返回字段 `["active_lora", "adapter_slot", "model"]`，可核验）
  - `raw_text_exact`: `"C"`, `finish_reason: "stop"`（证实 `/v1/completions` 为原始基座续写，未强制包聊天模板）
  - 用量：`prompt_tokens=18`, `completion_tokens=2`, `total_tokens=20`；其他未返回后端属性保持 `unknown`。

---

## 四、全进程共享小时预算对账（滚窗 `05:53Z – 06:53Z`，总授权 `<= 12 次 / 2,400 tokens`）

| 来源进程 | 真实调用次数 | 真实 / 保守 Token 用量 | 说明 |
|---|---:|---:|---|
| 原个体 `ZeroBot-Individual-01` | `0` | `0` | 未触碰；账本保留预留额度 |
| Ubuntu 隔离副本 `connectivity_test` (`slot 1`) | `1` | `20` | 显式连通性实证（`05:53:44Z`） |
| Ubuntu 隔离副本自然触发 (`slots 2, 3, 4`) | `3` | `633` | `tick 196` (`219 tok`), `tick 204` (`206 tok`), `tick 232` (`208 tok`) |
| 本地中断任务 `task-833`（保守全计） | `3` | `876` | `item7` 首轮中途终止（2 次已完成 `584 tok` + 1 次发送中被中断保守估 `292 tok`） |
| 本地最终实验 `task-845` (`Items 10–11`) | `4` | `551` | `BR-002` (`156`), `BR-003` (`210`), `BR-004` (`112`), `BR-006` (`73`)；随后 `BR-001`/`BR-007` 被账本硬拦截 |
| **本滚窗全机器合计** | **`11 / 12`** | **`2,080 / 2,400`** | **严格未超 12 次 / 2,400 tokens 总授权上限**；无新增收费调用 |

> **实机暴露的并发扣减教训**：Ubuntu 副本 `slot 4`（`tick 232`, `06:09Z`）发生在本地 `task-845` 完成后的 `5` 分钟，因本轮 Windows 实验机与 Ubuntu 副本各自持有本地 SQLite 预算账本（通过预先静态扣减同步），导致合计达到 `11/12`（压缩原个体预留至 1 次）。下一阶段应让所有外部实验脚本通过受控只读/代理账本或单机共享同一 SQLite 预算文件实现跨主机原子扣减。

---

## 五、Ubuntu 隔离副本实机自然触发的 3 次真实追踪摘要（Item 4 全链路）

- **Trace 1 (`tick 196`, `pair 54:65`, `consequence=candidate_idea_recorded`)**：两条 HN 新闻因共享 `"Public feed item:"` 前缀触发 `replay_discrepancy_gate`；`Policy C (h_entity)` 对宿主机遥测给出 `pref_cos=0.790` 拉入两条 `"Host status"`；9B 续写伪造 `"Host status at 2026-12-23 13:49:07..."`（入盲审包 `BR-005`）。
- **Trace 2 (`tick 204`, `pair 65:69`, `consequence=duplicate_suppressed`)**：同机制触发，`pref_cos=0.767` 拉入两条遥测；9B 再次续写 `"Host status at 2026-12-23 13:36:15..."`，被 `duplicate_suppressed` 拦截（入盲审包 `BR-008`）。
- **Trace 3 (`tick 232`, `pair 73:75`, `consequence=duplicate_suppressed`)**：`h_entity` 对遥测余弦升至 **`0.894`**，拉入 4 条遥测；9B 续写 `"Host status at 2026-12-23 14:03:44..."`，再次被 `duplicate_suppressed` 拦截，随后 `core_tension` 衰减至 `0.018 < 0.05`，进入静默。
