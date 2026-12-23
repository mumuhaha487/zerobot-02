# Items 13–14：第十一轮验收缺口并行修复与副本崩溃恢复实测（R11_GAP_FIXES_AND_CRASH_RECOVERY）

> 严格原则：全部第十一轮原始文件（`research/round11_open_ended_individual/`）逐字节未动；本轮修复与测试均保存在 `research/round12_memory_flow_and_open_inquiry/`。数据来源：`raw_results_r12/item13_r11_gap_fixes.json`、`raw_results_r12/item14_replica_crash_recovery.json`。

---

## 一、Item 13：第十一轮五项验收缺口并行修复实测

### 1. `fix_B7`：真实生成并逐步运行 100 步平淡流 + 同编号共享实体 + `id_only_rule_baseline`（N = 32）

彻底删除旧版 `expB` 按调度器名称硬填 `empty_calls` 的路径；让正常重复、温和漂移与真实矛盾**全部共享有效实体编号 `0..3`**，调度器运行时剥离一切真值字段：

| 调度策略 | 混合流 F1（均值） | 混合流浪费调用 | **真实 100 步平淡流调用均值（最大值）** |
|---|---:|---:|---:|
| `direct_memory_lookup_baseline`（零动力学） | **`0.9984`** | `0.00` | **`0.00 (0)`** |
| `prediction_error_trigger` | **`0.9984`** | `0.00` | **`0.00 (0)`** |
| `experience_calibrated_sched` | `0.9918` | `0.00` | **`0.00 (0)`** |
| `id_only_rule_baseline`（仅看实体编号对照） | `0.3173` | `11.88` | **`16.00 (16)`**（被同编号正常重复打满预算） |
| `external_event_naive` | `0.3173` | `11.88` | `16.00 (16)` |
| `simple_stat_ema` | `0.2109` | `1.41` | `1.75 (5)` |
| `random_poisson` | `0.1736` | `12.53` | `14.56 (16)` |
| `fixed_cron` | `0.1731` | `13.75` | `8.00 (8)` |
| `attractor_dynamics_trigger`（WC 吸引子） | `0.1416` | `1.88` | `0.00 (0)` |

### 2. `fix_C`：第十一轮 `evaluate_open_output` 误报（FP）与漏报（FN）专项攻击（N = 16）

- **不连贯词汇拼接攻击（如 `"brass humidity elephant umbrella giraffe cactus violin lantern glacier dolphin compass."`）**：旧版 `joint_synthesis_pass` 给出 **`16/16 (100.0%)` 误报（FP）**！
- **简短有效问题攻击（如 `"Could one shared factor explain both the brass and the humidity readings?"`）**：因非模板新词少于 8 个，旧版给出 **`16/16 (100.0%)` 漏报（FN）**！
- **事实结论**：旧版 `expC` 自动判据存在极端 FP/FN 缺陷，不能作为“是否存在新想法”的判定器，必须改由盲审包交独立窗口人工审核。

### 3. `fix_D`：实验正则统计 vs 真实运行时委派解析器对照

| 检测器 | R11 12 条真实 `expD` 原文命中数 | 10 条边界用例（否定/回顾/转述/缺对象/正常请求）准确率 |
|---|---:|---:|
| R11 `expD._detect_help_intent`（实验宽泛正则） | `2 / 12`（均为 `"I should have asked..."` 回顾性懊悔） | `40.0% (4/10)` |
| R11 `detect_model_delegation_intent`（旧运行时解析器） | **`0 / 12`** | `50.0% (5/10)` |
| **R12 `parse_delegation_intent_v2`** | **`0 / 12`**（正确拒收 2 条过去式回顾） | **`100.0% (10/10)`** |

### 4. `fix_E`：动作编码单维基线与动作重排捷径检验（本地冻结 `Qwen/Qwen2.5-0.5B-Instruct`）

> **9B 白盒状态**：本地无 CUDA GPU 且线上 9B 端点为只读共享服务，无法挂载白盒中层钩子，故 `yi9b_whitebox_status = "not_executed_no_local_gpu_or_whitebox_weights"`；本项仅报告在本地冻结 `Qwen/Qwen2.5-0.5B-Instruct`（8 组未见物体对，36 步训练）上可实际执行的检验，绝不外推至 9B。

- **`full_8d_original_order`**：`mean_prob_shift = +0.0922`，`bidir_flip_rate = 12.5% (1/8)`。
- **`shortcut_1d_action_code_baseline`**：`mean_prob_shift = 0.0000`，`bidir_flip_rate = 0.0%`（因零偏置 `tanh(w*s) * tanh(down(s))` 为偶函数，`s=+1` 与 `s=-1` 产生完全相同的增量 `delta`）。
- **`full_8d_action_reordered_test`**（保持实体 A/B 观测不变，仅交换访问它们所用的动作向量槽位 `0/1 ↔ 2/3`）：`mean_prob_shift` **坍缩并反转为 `-0.0269`（`bidir_flip_rate = 0.0%`）**，直接证明 R11 `expE` 中层桥依赖于 8 维状态中的动作槽位编码耦合，而非动作无关的纯粹实体表征。

### 5. `fix_F`：对称反证与对称证伪操作 + 实际入模内容核查（N = 32）

修复 R11 `expF` 仅对 `quarantined` 组调用 `mark_falsified()` 的不对称缺陷，对 `quarantined` 与 `mixed` 两组执行**完全相同的反证事件与 `mark_falsified()`**，仅切换 `quarantine_guesses=True/False`：
- **反证到达前（关键窗口）**：`quarantined` 虚假猜测污染 **`0.00%`** vs `mixed` **`100.00%`**（混合组将 `[model_guess]` 高显著度虚假猜测直接送入模型提示）。
- **对称证伪之后**：两组污染均降至 **`0.00%`**，真实事实召回均为 **`100.00%`**（`raw_results_r12/item13_r11_gap_fixes.json` 保存了前后实际进入模型的逐行字符串）。这说明来源隔离的真实收益体现在**未经外部实证证伪前的持续运行窗口**，而 R11 报告的“证伪后修正率 `100% vs 0%`”部分源于对对照组漏掉了对称 `mark_falsified()`。

---

## 二、Item 14：基于真实 Ubuntu 备份可丢弃副本的崩溃、缺口补跑与预算持久性测试

全部故障注入严格在本地临时目录中基于 `replica_01_source_backup.sqlite3` 的**可丢弃副本**执行，逐字段比对未中断对照组（`control_snapshot`）：

| 故障测试场景 | 关键字段比对结果（对比未中断对照） | SQLite 结构检验 |
|---|---|---|
| **1. 正常重启 (`1_graceful_restart_vs_control`)** | `h_entity` 逐位一致 (`True`)、`last_processed_seq_id` 一致 (`True`)、`pending_queue` 一致 (`True`)、`recent_outputs` 一致 (`True`)、`hourly_budget` 一致 (`True`)、委派数 `1 == 1` (`True`) | `ok` |
| **2. 检查点后已提交事件时异常退出 + 重复投递 (`2_abrupt_crash_post_ckpt_gap_and_dup_delivery`)** | 重启自动发现并补跑 **`2/2` 条检查点后缺口事件** (`gap_fully_caught_up=True`)；恢复后 **`h_entity`、`last_obs_vec`、`last_processed_seq_id` 与未中断对照逐位一致**；重复事件幂等拦截 (`created=False`)；重放后不重复执行已有委派 (`delegation_ledger_count == 1`) | `ok` |
| **3. 模型超时与恢复 (`3_model_timeout_and_recovery`)** | 超时周期状态准确记为 `llm_request_failed`，恢复后下一周期顺利完成 `candidate_idea_recorded`，小时账本准确记录 `2` 次尝试 | `ok` |
| **4. 小时预算耗尽跨重启不可绕过 (`4_budget_exhaustion_survives_restart`)** | 重启前耗尽 `2/2` 有效额度 -> 立即关闭并重启新进程 -> 下一周期仍被 `SharedBudgetGovernor` 拦截为 **`budget_exhausted_sleep`**（`blocked_after_restart = True`） | `ok` |

> **检验边界声明**：`PRAGMA integrity_check == ok` 仅证明 SQLite 文件页与 B-tree 结构未损坏，不自动证明业务状态语义一致；语义一致性由上表对 `h_entity`、`last_obs_vec`、`pending_queue`、`recent_outputs`、事件游标、小时窗口及委派幂等表的逐项比对单独验证。
