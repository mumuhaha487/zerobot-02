# Wave16 r2 追加报告：原 `step_tick` 隔离复核、写回配对与首 token 分离

> 原执行记录，保留初判供追溯。**更正见[技术复核](REVIEW.md)**。首批状态扫描、静默记录、向量归因及首词反馈，均不能按原报告直接认定。

- 运行号 `wave16_r2_20261225T0128Z`；[追加协议](PLAN_R2_ADDENDUM.md)。
- 冻结约定：`PLAN_R2_ADDENDUM.md`。原实现只读导入，未改旧文件/原库/原个体/旧测试/Git。
- 执行：`run_r2_original.py`，落盘时间 2026-12-25T01:24:34Z，wall **1.25s**；只在本机 CPU、临时新目录/新 SQLite、模拟时间（每 tick +12s）、假 T4 捕获端、空 inbox 起始运行；禁 RSS/气象/真实客户端/真实工具/联网/GPU。
- **边界标签**：假 T4 只返回虚拟无行动响应，`t4_exact_input_verified=True` 仅指假通道，**非 9B、非真实模型、非自然语言**；固定两条材料为合成材料；涉及人工预置想法向量或冷却的配对在 JSON 中明确标注“人工状态”。

## 一、原实现来源与执行证据

- 来源：只读导入 `open_v2_r14/r14_open_v2_natural_daemon.py`（版本 `round14.open_v2_neural_l18_daemon.v3`）的原始 `step_tick` 与 `OpenV2NaturalDaemon.__init__` 加载逻辑；原 `open_world_r14/open_mechanisms.py` 的 `PredictiveSurprisalCore.ingest/evaluate_wake_and_surface`；原 `open_v2_r14/decontaminated_mechanisms.py` 的 `PureUtteranceHopfieldCore`；原工具解析/写回路径仅以注入的无副作用解析结果与 `FakeWorkbench` 进入，未执行任何可执行文本或真实工具。
- 隔离方式：`FakeClock` 替代时钟；`FakeT4` 捕获实际送出的 prompt 与元数据；临时 SQLite 空库；`mock.patch` 禁用 `_fetch_ithome_rss_item`、`_fetch_open_meteo_city` 与 daemon 模块时钟；`SimpleNamespace` 注入已解析的 archive 调用；`FakeWorkbench` 无副作用并记录生命周期。临时目录运行后删除。
- 分支优先级保持原样：`predictive_surprisal_residual`（自然惊讶唤醒）优先于 `l18_two_axis_neural_quiet_recall`；未人工设定 wake，未调阈值/公式。
- 固定材料残差（原 `PredictiveSurprisalCore` 对合成固定材料的评估，非自然语料）：高残差对 cosine 0.3176、r1 0.0832、r2 0.7795、wake true、theta 0.64；低残差对 cosine 0.5808、r1 0.0832、r2 0.4251、wake false、theta 0.5。两条材料均只入库一次后停料。

## 二、场景与完整分母（`diagnostics/r2_original_step_tick.json`）

1. **场景 1：自然入库 + 高残差，80 tick 完整分母 80**
   - 调用 tick `[1,9,19,29,39,49,59,69,79]`，共 **9/80**；outcome：`open_natural_speech_recorded` 9、`filtered_cooldown_or_dedicated_budget` 9、`quiet_below_surprisal_theta` 62。
   - 触发源计数：`predictive_surprisal_residual` 18、`none` 62；所有实际调用触发源均为 `predictive_surprisal_residual`（请求标签 `nat_v2_predictive_surprisal_residual_tN`），**0 次 L18 静默召回调用**。
   - 每次假客户端调用 prompt 长度 51、均同时包含两条固定材料（`contains_material_1/2=True`）；高残差 0.7795 保持不变、theta 在约 0.64–0.907 间变化，但每次调用均通过原 wake 判定后按冷却周期重发同一对材料。最终状态 events 2、decisions 80、thought_active true、energy 1.0、gains 2、last_llm_tick 79、surprisal episodes 2、hopfield episodes 2。
   - **结论**：原 `step_tick` 在无新事件时确实会周期性重发同一材料，但这是更高优先级的 predictive residual 路径，**不是** L18 旧想法静默召回；r1 抽象模型的 `[12,24]` 只能作条件上界，不能当原程序行为。

2. **场景 2：低残差自然入库 + 人工旧想法向量配对（80 tick 完整分母各 80）**
   - 第 1 拍入库后两个副本记录的状态相同。第 2 拍前两组均设置 `last_llm_tick=-20`，同时改变向量、投影和能量。原始 JSON 的 `pair only differs in thought vector` 注释有误。
   - `with_thought`：调用 tick `[2]`，共 **1/80**，触发源 `l18_two_axis_neural_quiet_recall` 1、none 78；首次调用 prompt 同时含两材料；tick80 状态 thought_active true、energy 0.45、gains 2、last 2。
   - `without_thought`：调用 `[]`，**0/80**；触发源 none 79；tick80 thought_active false、energy 0.0、gains 0、last -20。
   - **结论**：第 2 至 80 拍为各 79 拍，只有注入组合状态的副本发生了 1 次调用。撤回仅由旧想法向量造成的归因。单因素检查见 [r3](r3/REPORT_R3.md)。

3. **场景 3：同前态只改冷却配对（tick2–20，各完整分母 19；tick1 已记录且状态相同）**
   - 共同初态（tick1 入库后）：events 2、decisions 1、thought_active true、energy 1.0、gains 2、last_llm_tick 1。
   - `natural_cooldown`（保留自然 last=1）：调用 `[9,19]`（**2/19**）；outcome filtered 3、open 2、quiet 14；tick20 last 19。
   - `artificial_past_cooldown`（仅将 last 改为 -20，人工冷却状态）：调用 `[2,14]`（**2/19**）；outcome filtered 3、open 2、quiet 14；tick20 last 14。
   - **结论**：相同高残差下冷却状态改变前两次调用时序（`[9,19]` vs `[2,14]`），但不改变该窗口总调用次数；收益/代价与后续竞争机会仍未出现。

4. **场景 4：原加载逻辑重启（tick81–100，完整分母 20）**
   - 对场景 1 临时 DB 关闭后重新实例化原 daemon（原 `__init__` 从同库重载 events→surprisal/hopfield）。tick81 前状态：events 2、decisions 80、thought_active false、energy 0.0、gains 0、last -999、surprisal episodes 2、hopfield episodes 2，即内存旧想法/能量/习惯化/冷却重置但事件重载。
   - tick81–100 调用 `[81,89,99]`，共 **3/20**；outcome open 3、filtered 3、quiet 14；触发源 predictive 6、none 14；tick81 触发为 `predictive_surprisal_residual`，tick81/89/99 调用均重发同一对材料（prompt 长度 51，哈希 `4b5eb8e6…`）。
   - **结论**：仅凭重启没有产生新的第三次 L18 静默调用；原高残差 predictive 重发在重启后继续，重启不能把材料重提变成“旧想法自发激活”。

5. **场景 5：原写回路径回执配对（tick1–30，各完整分母 30，4 变体）**
   - 注入无副作用已解析 archive 调用与 `FakeWorkbench`；仅改假工作台回执内容：`Real_Receipt`（`simulated_real_receipt_alpha`）、`No_Receipt`（空 hits）、`Irrelevant_Receipt`（`unrelated_synthetic_fact`）、`Failed_Receipt`（`simulated_failure_receipt`）。无真实工具、无可执行文本。
   - 四变体噪声：调用 tick 均为 `[1,9,19,29]`（**4/30**）；实际传给假客户端的下一 prompt 哈希序列完全相同，均为同一哈希重复 4 次：`4b5eb8e65fab6fa3b0bfb756bc57fe1b221cf40421a7e52c9cee6c08256abb5b`；**任何回执均未进入下一 prompt**（`next_prompt_contains_tool_receipt=false`）。
   - 可观察状态 tick30 四变体相同：events 2、decisions 30、thought_active false、energy 0.0、gains 0、last 29、surprisal 2、hopfield 2。
   - 预算/生命周期：每次调用新建一个假 workbench（4 次调用 = 4 实例），每个 `resource_credits=1`、`extra_docs=2`；长期小时预算表 4 行，恰等于 4 次调用；单次资源与小时调用预算分开，且每次调用重置，**无跨调用持久资源账本**。
   - 唯一差异在 DB `program_executed_result_json` 的 `hits` 内容（四变体首调结果不同），日志/写回没有反馈到下一输入或状态。**最强反例**：原程序写回路径只记录工具结果，回执内容无法影响下一次实际 prompt、状态、预算余额或工作台生命周期；因此不存在“回执进入后续竞争机会”的因果链。原解析器文本误判另见 r1 `M05_code_fence`/`M11_two_lines_then_marker` 及 `M07_revoked` 未被区分。

6. **场景 6：SNN 夹具实际首 token 分离（CPU 非语言夹具，非 9B）**
   - 输出长度 4，首个实际采样 token=123；回调种类：step0 `scene_prefill`，step1–3 `generated_token_feedback`；`first_token_enters_step1_feedback=true`。 该字段为手写固定值，不能用于判断实际反馈内容。
   - 第 1 步的 normal、cut、scrambled 状态摘要不同，但三者脉冲数与脉冲迹均为零。原夹具没有用首个生成标记构造第 1 步隐状态。[r3 配对](r3/diagnostics/r3_snn.json)证实标记不同也能得到完全相同的第 1 步隐状态。撤回“实际生成内容进入反馈”的初判。
   - 空自生数据单列：`empty_self_data_direct_end` 状态 `called_direct_end`、output_len 0、回调仅 step0 scene_prefill、`self_feedback_steps=0`；不与有 token 反馈的摘要混算，且 not 9B、不是语言/内容证据。

## 三、改动点与测试

- r2 新增：`PLAN_R2_ADDENDUM.md`、`run_r2_original.py`、`tests/test_wave16_r2.py`、`REPORT_R2.md` 与 `diagnostics/r2_original_step_tick.json`；未改 r1 计划/数据/旧文件。
- 测试：`python -B -m unittest discover -s tests -v` 共 **7 项通过**（6 项 r1 + 1 项 r2 端到端临时目录运行，约 3.4s）。r2 测试断言高残差调用 `[1,9,19]`、全为 predictive 触发且 prompt 含两材料；人工想法配对 `[2]` vs `[]`；四回执 prompt 哈希序列一致且无回执进入下一 prompt、workbench 每调新建；首 token normal/cut/scramble 摘要不同且空数据 self steps=0。

## 四、不可归因条件与缺口

- 假 T4 只有虚拟无行动响应，无法观察真实 9B 生成、真实工具选择或真实语言语义；所有“调用/prompt/状态”只证明调度与写回路径，不证明模型认知或自主目的。
- 两条固定材料是合成材料，不是自然经历；“高/低残差”是原 `PredictiveSurprisalCore` 对这些固定对的评估；想法向量与冷却配对是人工状态，JSON 已标签。
- 原工具分支没有跨调用持久资源或真实替代机会；“小时自然调用预算”不是个体资源分配；本次没有创造“同后续竞争机会”的真实回报，故丙/丁与“仍在意”仍不可评估。
- 回执写回路径不进入下一 prompt/状态，无法隔离回执内容对后续行为的影响；若需要验证必须改原程序（本次禁止）或由主控立项，不能把假 workbench 结果当发现。
- SNN 仅 CPU FixtureBackend 非语言夹具，且该 trace 下无 spikes、trace_l2=0；不能外推真实模型或内容调制；r1 已记录冻结 fp16 低 trace 有效变化为 0。
- H3 仍不完整（本机部分记录共 141 条）；Colab 目标会话未列出，未查远端 `/health` 或 `/t4_audit/protocol`；无新 9B/GPU/联网/真实个体扰动；无新盲判包（机械对照不需要伪造盲包）。
- 公开诊断仅含合成材料、哈希、计数与结构字段；无私有对话、凭据、会话 ID、绝对私有路径；私有快照与回执留本机私有区。
