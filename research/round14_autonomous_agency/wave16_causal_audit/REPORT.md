# Wave16 r1 因果审计报告（离线 / CPU / 只读快照）

> 原执行记录，保留初判供追溯。**更正见[技术复核](REVIEW.md)**。首批状态扫描、静默记录、向量归因及首词反馈，均不能按原报告直接认定。

- 运行号 `wave16_causal_audit_20261225T0115Z`；[冻结计划](PLAN_FROZEN.md)。
- 代码基线：工作树 `round13-experience-choice`，HEAD `c8a34cb913e96682395449d8b083cf9d9f0527a4`；原库/旧源码/旧测试/Git 索引均未修改。
- 时间：r1 诊断落盘于 2026-12-25T01:21:27Z–01:22:02Z；r1 CPU 总耗时约数秒（`r1_snn_cpu_audit.json` wall 0.384s，其余脚本为 JSON 读写/CPU 小样）。无 9B、无 GPU、无联网、无外部工具执行、无新个体。
- **重要边界**：r2 追加约定了“照抄公式不能当原程序因果证据”。本报告中的 L18 静默回访模型是**抽象条件上界**，不是原 `step_tick` 执行；原 `step_tick` 隔离结果见 `REPORT_R2.md`，其自然高残差路径**优先于 L18**并周期性重发相同材料，已修正 r1 手算模型对真实调度的解释。

## 一、改动文件（全部在本目录）

- 冻结文件：`PLAN_FROZEN.md`、`PLAN_R2_ADDENDUM.md`。
- 可复现代码：`wave16_lib.py`、`run_r1_evidence.py`、`run_r1_quiet.py`、`run_r1_action.py`、`run_r1_alternative.py`、`run_r1_snn.py`、`run_r2_original.py`。
- 诊断原始记录：`diagnostics/r1_evidence_status.json`、`r1_quiet_revisit_abstract.json`、`r1_action_channel_offline.json`、`r1_alternative_opportunity.json`、`r1_snn_cpu_audit.json`、`r2_original_step_tick.json`。
- 测试：`tests/test_wave16.py`（6 项）、`tests/test_wave16_r2.py`（1 项）；`python -B -m unittest discover -s tests -v` 共 7 项通过（约 3.4s）。
- 报告：本文件、`REPORT_R2.md`、`README.md`。
- 私有快照仅在本机运行区（`snapshot_18706_wave16_ro.sqlite3`，在线备份时间 2026-12-25T01:16:14Z，1,187,840 字节；原库未写入）。公开材料不含私聊、凭据、会话 ID、绝对私有路径。

## 二、H3 / snn_reentry / Colab 证据核对（`r1_evidence_status.json`）

1. **H3 历史 `deepseek_h3_20261224T1349Z` 未完成**：脚本 SHA-256 `98b56dc2…`；实际部分计数 h3a 140/140、h3b 1/42、h3c_initial 0/24、回执对照没有记录（按实际调用资格生成，32 是上限）。模型配置请求 `01-ai/Yi-1.5-9B-Chat`，`adapter=none`，NF4 `double_quant=True`、`compute_dtype=float16`、`device_map={': 0}`；它是无 v18 适配器的独立 Chat 9B 诊断，不是正式个体。原始结果目录无 H3 文件，完成状态 `incomplete_partial_only`。
2. **未找到本批正式 9B 运行证据**：扫描 `snn_reentry` 未发现相应产物。本机缺 `peft`、`bitsandbytes`、`accelerate`，虚拟文件加载测试在依赖检查时终止。脚本内 `real_9b_loaded` 为固定值，不能据此判断远端历史。
3. **18706 只读状态与私有快照**：备份时 `/api/status` 可达，版本 `round14.open_v2_neural_l18_daemon.v3`，个体 `ZeroBot-Individual-02-OpenV2-Win`；备份时 tick 4452、events 419、decisions 4450、dedicated_natural_budget 182、verified 168。稍后实时状态 tick 4459、events 419、`dedicated_natural_calls_1h=6/36`、`t4_verified_calls_total=168`、outcome：filtered 129、failed 14、open 168、quiet 4145。快照 outcome：filtered 128、failed 14、open 168、quiet 4140；触发源：`l18_two_axis_neural_quiet_recall` 12、`predictive_surprisal_residual` 298、`none` 4140。快照只用于只读计数与历史交叉核对，未改原库。
4. **Colab 只读检查**：`colab` CLI 返回 0，仅列出 1 个非目标会话；目标会话 `zerobot-r14-v4-t4` 未列出，因此**未执行**远端 `/health` 或 `/t4_audit/protocol`（未新建/恢复/复用其他会话）。离线或未列出不等于已停止，远端服务状态未确认。
5. **Git 确认**：分支 `round13-experience-choice`，HEAD `c8a34cb913e96682395449d8b083cf9d9f0527a4`；未做任何 Git 索引/提交/推送操作。

## 三、L18 静默回访：抽象条件上界（`r1_quiet_revisit_abstract.json`）

- 模型标签：`abstract_v3_l18_equations_conditional_upper_bound_not_original_step_tick`；固定阈值与人工预载初态（`energy=1.0, last_llm_tick=0, gains=1`，tick0 后无新输入），80 tick/情景；材料 `E1 raw_cos=1.0`、`E2=0.6`。
- 完整分母 5 情景 × 80 tick：
  - `cooldown_only_no_habituation_no_energy_decay`：调用 tick `[12,24,36,48,60,72]`（6 次）。
  - `full_state`（含习惯化与能量衰减）：调用 tick `[12,24]`（2 次）；第 36 tick `energy=0.2025 < 0.35` 被能量门拦截，且 `hop_mode=l18_no_open_thought`。
  - `full_state_plus_external_surprisal_at_36`：调用 `[12,24,36,48]`（4 次，外部惊讶刷新能量与想法）。
  - `restart_after_two_no_new_thought`：调用 `[12,24]`（2 次，重启后不产生新想法）。
  - `restart_after_two_with_new_thought`：调用 `[12,24,36,48]`（4 次，需人工/外部新想法）。
- 历史快照交叉核对：12 次静默调用共 19 个材料位置，9 个此前确认送达，10 个首次确认送达。第 274、295、307 拍均含 `ev_26`，但这只是筛出静默标签后的相邻行，第 283 拍还发生过其他调用。见 [r3 对账](r3/REPORT_R3.md)。

## 四、离线动作/回执通道（`r1_action_channel_offline.json`）

- 来源：只读导入 `open_v2_r14/wave15_common.py` 的 `parse_protocol_orig` 与 `separated_action_channel_parse`；固定 14 个合成标记（M01–M14），不执行任何工具。
- 完整分母 14（逐行见 JSON `parsed_rows`）：
  - Wave 15 原解析器 calls 7/14；分离通道 execute 5/14；两者同判 12/14（共同不调用 7 条），其中共同标记调用 5/14：`M01_standalone_calc`、`M02_standalone_archive`、`M03_standalone_delegate`、`M07_revoked`、`M12_prose_then_marker`。注意 `M07_revoked` 在两种解析器下都被判执行，**撤销文本未被区分**；`M12` 是正文后接终态标记，按终态通道被接受。
  - 原解析器单独误判（false positive）：`M05_code_fence`、`M11_two_lines_then_marker`（分离通道拒绝）。
  - 两者均不执行：`M04_quoted`、`M06_inline_prose`、`M08_past`、`M09_negated`、`M10_conditional`、`M13_standalone_unknown_tool`、`M14_empty`。
  - 外部动作 `M03_standalone_delegate` 被安全阻断（`external_safety_blocked`），不计为自主拒绝。
- 回执/预算模拟（明确为测试假设，不是原程序发现）：真实回执仅在写回开启时进入下一观察；No/Failed 不进入，无关回执按写回假设进入；持久单资源两次调用执行 `[True, False]`、余额 `[0,0]`，失败/替代的“每次调用重置”执行 `[True, True]`；小时 `dedicated_natural_budget_v2` 与单次 `resource_credits=1` 分开；**无真实替代机会成本**。原解析器“文本是否误判”与“真实回执能否影响后续”是两个独立问题。

## 五、SNN `snn_reentry` CPU 夹具审计（`r1_snn_cpu_audit.json`）

- 冻结协议 `ZeroBot02_SelfGeneratedReentry_Minimal_v2`，协议 SHA-256 `0b0dfbaed754…`，probe 配置 SHA-256 `b65f13263a9d…`；全程 `FixtureBackend` 非语言 CPU 夹具，非 9B、不是研究证据。全部批次/探针均为外部内容探针（非自主内部事件），固定 512 步 silent_exact。
- **Batch A（5 臂 × 2 静默模式）**：自然模型调用 15，外部探针调用 5；probe 状态 `called_nonempty=5`；有效干预计数 off=1、unmeasured=4、measured 5 中变化均为 0；`measured max=None`。审计不变式 true，前缀一致 true。首段摘要：normal / call_no_branch / matched = `29b129a480…`，cut=`f6cb152a86…`，scrambled=`d803595e0b…`。`silent_exact` 512 步无事件（各臂），`background_noise` 事件步 15（各臂）。
- **Batch B 零历史**：self_steps=3、`applied_l2=0.0`；silent_exact 512 无事件，noise 事件步 16。
- **Batch C 无学习对照**（`a_plus=a_minus=0`）：与 normal 相同事件步 15。
- **Batch D 中止**：首生成失败，探针跳过（`not_run_arm_aborted=1`），保留失败分母；未把 off/not_executed 混入 measured 分母。
- **篡改审计**：先改首段文本/token 但保留旧摘要，原审计器仍 `invariants_ok=true`、`prefix_identical=true`，**未检出** prompt/token 篡改；改输出哈希则因 probe 前缀哈希不匹配而被检出（`invariants_ok=false`）。现有审计不足以单独证明 base/adapter/数据版本同一。
- **身份校验缺口**：`validate_local_assets` 接受 16 字节假权重与假适配器；正式加载因缺依赖失败。已有检查含本地目录/文件、模型 config 与适配器文件前后 SHA-256、adapter 名称 v18、可训练参数 0、要求 CUDA/NF4；缺少期望 base `model_type/architectures/_name_or_path` 断言、权重内容哈希与期望 manifest、tokenizer/vocab 身份哈希或 revision/commit 固定、受信适配器期望哈希（H3 元数据 commit 也为空）。
- **固定时刻真实分支 dtype 前后测量**：hidden_dim 4096 诊断、gamma 0.05、rank 4；低 trace 最大值 3.9308e-12，l2 3.1447e-11，fp16 加前 1.5933e-13、有效变化 0（`nonzero_but_rounded_to_zero`）；fp32 同样舍入为 0；全零 trace 理论为 0；正对照 ones 在 fp16 有效变化（加前 .0315、有效 .03418、1907 个值变化）。因此该 512 步低 trace 在 fp16 下无实际信号，**停止内容归因**，不能宣称分支调制在冻结精度下发生了有效改变。

## 六、替代机制与丙/丁机会成本（`r1_alternative_opportunity.json`）

- 私有快照完整计数：decisions 4450、events 419、hourly budget 182 行（ok 168）、`tool_call_decisions=0`、本地执行 0、待外部未授权 0；**没有真实工具调用或回执**。12 条 quiet recall 均向模型提供了环境材料（见上节）。
- 真实替代机会成本未观察到：原程序每次显式工具调用新建 `OpenWorkbenchEnv(resource_credits=1)`，无跨调用持久资源账本；`dedicated_natural_budget_v2` 只是小时自然调用预算；工具分支无竞争行为成本/放弃替代记录；H3 h3c 也为 0。因此无法从该档案评估“仍在意”或丙/丁自主分配，不能把系统未提供机会算作个体拒绝。
- 提出但**未执行**的异构机制 `matched_offer_persistent_resource_ledger`：两个可行对象竞争同一持久信用，在相同后续机会、相同 prompt/seed/成本下比较“旧连续状态 vs 匹配新料 vs 重提旧文本”，并预登记反证（冷却/近因/词汇重叠可解释则否决“仍在意”；同等新料+相同历史即可解释则否决旧状态因果；无持久替代成本/真实回执则记不可评估）。无 9B 运行，不能声称已验证。

## 七、最强反例与缺口

- **反例 1（材料重现）**：r2 和 r3 的高残差对照都重发了同一对材料。即使每次返回空内容，仍然重发。
- **反例 2（文本误判）**：原解析器把代码围栏/多行文本中的标记当作动作（M05/M11），而分离通道拒绝；文本出现≠动作。
- **反例 3（审计盲区）**：原审计器在旧摘要保留时检不出首段 prompt/token 篡改。
- **反例 4（精度归零）**：冻结 fp16 下 512 步低 trace 的有效分支改变为 0，正对照有效；不能拿“有分支”替代“有有效信号”。
- **缺口**：H3 仅见 141 条部分记录 且无 v18；无真实 9B/GPU；Colab 目标会话未列出，无远端 `/health`/`/t4_audit/protocol`；18706 只读，不能说其已停止；动作/回执/预算的持久化与机会成本只做了有标签模拟；原程序真实调度与回执写回补证见 `REPORT_R2.md`；仍无真实丙/丁分配机会与真实回执数据，相关结论保持“不可评估”。

## 八、r2 对 r1 的修正摘要

`REPORT_R2.md` 的隔离原 `step_tick` 运行号 `wave16_r2_20261225T0128Z`：高残差自然入库后原程序在 tick `[1,9,19,29,39,49,59,69,79]` 调用（9/80），全部触发源 `predictive_surprisal_residual`，每次 prompt 都含两条相同材料；原回执写回路径只写 DB 结果、不进入下一 prompt/状态；注入模拟解析结果后，四种回执的下一 prompt 哈希完全一致。故 r1 抽象模型的 `[12,24]` 静默再调用只能作条件上界，不能当原程序行为。
