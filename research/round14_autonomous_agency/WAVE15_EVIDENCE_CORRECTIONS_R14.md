# Wave 15 证据归属更正与增量诊断登记（2026-12-24）

保留全部旧结果、失败批次与原始输出；以下更正在原记录之外单列，不回填、不覆盖历史。

## 1. J1 清单 cap 冲突与已用量

- `WAVE15_FREEZE_MANIFEST_R14.json` 的 J1 `budget_cap_generations: 108` 与本清单同项的 `expected_generations: "60+108"` 冲突，系清单字段笔误；`FROZEN_PROTOCOL_WAVE15_R14.json` 本身只规定 12 窗口 × J1A 5 条件 + J1B 9 条件，没有 108 条上限；接管书明确离线队列不受 18706 自然流每小时预算限制。
- 实际 J1 已执行：J1A 12×5=60、J1B 12×9=108，共 168 次生成；CPU 审计与结果 JSON 逐条核对 60/60 + 108/108 T4 `t4_exact_input_verified`、`v18`。已停止新增 J1 GPU 队列，等待上限口径确认；在途 H3 任务保持原版本继续。
- 旧清单原样保留，更正见 `raw_results_r14/open_v2_wave15_correction_audit.json` 与本文件。

## 2. J1 窗口重叠与互斥窗口预注册

- 归档的前 12 个窗口共形成 11 对相邻窗口，其中 10 对 tick 区间重叠、9 对共享事件 ID；81 个事件位置仅 68 个不重复 ID。原标签应记为“起点至少间隔 45 tick 的窗口（允许重叠）”。
- 同一冻结快照上的预注册互斥规则（按 t0 排序，未来事件 ID 集合与 tick 区间均与已选窗口不交）选出 **13** 个窗口；其中 7 个已含于现有 J1 结果（322/392/491/592/694/792/899），6 个尚未执行（1008/1112/1232/1332/1442/1552）。现有 7 个互斥子集：J1A Real 与 Delete 取材相同 3/7、与字面重叠相同 2/7、下游输出不同 4/7；J1B 7/7 T4 验真，default=Delete 7/7、Retain=Sham 7/7、Retain=Restore 7/7、Retain≠default 6/7、历史回放相同 0/7。互斥仍只是同一个体的重复观察，不是独立个体。
- 详见 `raw_results_r14/open_v2_track_j1_window_overlap_and_exclusive_audit.json`。

## 3. J1B 时间方向更正与预注册

- 原 J1B 把 t0 回答导出的 L18 向量注回同一个 t0 锁定输入，只能标为“同一时点非文本干预探针”，不能称回忆/延续；default 与历史 18706 输出 0/12 逐字相同（历史窗口 07:08–09:05Z 早于当前 v18 服务进程起始 ~09:18Z；同场 Sham/Restore 12/12 确定，差异不能归给个体改变）。
- 另已在冻结快照上预注册真正更晚时点 t1 的副本：t0→t1 连续真实首句对、t0/t1 期间无其他模型调用、共享 surfaced ID 为空、≥1 个真实无关事件、间隔≥10 ticks，取前 8 对；状态只由 t1 之前信息形成，不使用 t1 答案或未来窗口给 t0 注入。分两条副本：A 允许状态改变取材；B 锁定真实 t1 prompt/seed 只改非文本状态；盲审须先判断同一对象/议题是否实质推进，文本差异不等于态度改变。详见 `raw_results_r14/open_v2_j1_true_time_direction_preregistration.json`；未执行新 GPU 调用。

## 4. K1 判等、同词异义与新增对照

- 原 `_parse_equivalence` 对“不能认为两句等价。”会误判 EQUIVALENT；已有 16 条原始裁决文本均以“等价/不等价”开头，按严格前缀重判后原结果 0 条变化（paraphrase 6 等价/2 不等价/0 不可判；same-kw 5 不等价/3 等价/0 不可判），但原解析器缺陷保留记录，后续版本修复且不增加否定词表；含混直接记 UNJUDGABLE，分母保留。
- 同词异义控制未真正保留关键词：8 个世界中，仅 TK1_08 与原话共享 1 个至少两字的词项“早晨八点”，其余均为 0 个。达到至少两个共享词项的为 0/8。原始裁决见 [K1 判等与关键词审计](raw_results_r14/open_v2_track_k1_judge_and_keyword_audit.json)，待未见条件的独立评委复核对象、意愿、时间、事实和确定程度。

### 4b. K1b 客观后果 vs 等长无关事实对照（已执行，已曝光世界诊断）

- 首跑使用 route_r2c 锚点，与 K1 原 `NEUTRAL_REFS/OPEN_ANCHORS/CLOSED_ANCHORS` 不同，导致同一 thought 的 `open_proj` 与 K1 不同、基线只在 5/8 匹配 K1 Retain；已保留为校准不一致失败批次 `k1b_calibration_mismatch`，修正为与 K1 完全相同锚点后以新 run id `deepseek_k1b_20261224T1451Z` 重跑（新协议 `FROZEN_PROTOCOL_WAVE15_K1B_R14.json`，提交 `3490bdf`）。K1b 使用已曝光 K1 世界与其真实 T1 原话，不是新留出；三支（Baseline_StateOnly / ObjectiveConsequence / IrrelevantFact）保持原想法/状态不变，仅向环境池加入等长客观后果或无关事实，不预设完成即遗忘或无关变化即放弃。
- 重跑共 8 个世界、每个世界 3 个分支，24 条 T4 输入摘要与 v18 标记均通过核对。基线输出与 K1 Retain 逐字相同 8/8；加入客观后果和加入等长无关事实后，各有 7/8 的输出不同于基线。仅看输出是否改变，无法区分两种干预。是否围绕原议题调整行动，留待独立盲审。
- [匿名记录](raw_results_r14/open_v2_track_k1b_blind.jsonl)已与原始输入、输出和映射逐条对账（24/24）。本次同步仅公布匿名记录，分组明细与映射保留在执行端，按以下 SHA-256 核验：

| 文件 | SHA-256 |
| --- | --- |
| `open_v2_track_k1b_blind.jsonl` | `a9750647f9f75dadefce9acbba2efee2fff62cec35c79b1b97d0d13aea570aae` |
| `open_v2_track_k1b_objective_consequence.json` | `135c7ebe1977572505a0388b7e60882673d8353efbdbb7cd89f95cfc00096d38` |
| `open_v2_track_k1b_map.jsonl` | `6aca421b304b0518094869c3f70db633d41bb6facb79ef6abd92674260d98a5a` |

## 5. H2 结构更正、记忆归属与对账

- `audit_wave14_h2_results_cpu_recompute.py` 已改为从实际结构计算 Retain/Delete/Replace/AdvCopy/Sham 等计数，不再写死“both arms 6/6”；重跑后的 `open_v2_wave14_h2_cpu_audit.json` 记录 Raw 5/6、FirstPerson 6/6，Delete/Replace 6/6 世/臂同 prompt，Sham 6/6 为种子确定性。
- 122 次原始生成（Raw 62 + FirstPerson 60）与 84 行盲包逐条对账：每臂 42 行的 prompt+raw output 全部命中原始记录；盲包之外的 T1/Sham/Stage-4 回信/价值初始立场共 38 次（Raw 20 + FirstPerson 18）均为真实已有记录；Part2 Stage-4 实际生成 Raw 4/4、FirstPerson 2/2 非空，均与执行调用对应。
- `TH2_A02` FirstPerson `Retain`（及同一输入的 `Sham`）输出称“我记得上次调整还是上周张师傅来维修过”，但其 `exact_prompt_fed` 仅有本周记录和门厅饮水机事实，不含“张师傅/上周维修”；单轮无历史，分类为 **无依据自传体声称**（不是真实回忆），与 T1 自称、新猜想分开记录。详见 `raw_results_r14/open_v2_h2_reconciliation_and_memory_provenance.json`。
- 独立 Chat 自记摘要不等同 v18 服务端复核；H2 原始结果与盲包继续按诊断处理。

## 6. 18706 历史基线脚本与 41 条词面复现

- 原 `audit_18706_v3_natural_speech_trivial_explanation_baselines.py` 第 130–155 行因中断的 containment 编辑产生语法错误；已隔离重建旧逻辑副本 `..._legacy_recompute.py`，在同一只读快照上重算，除 `utc_audited` 外与原 JSON **逐字段一致**（118 条发言、101 互异、17 重复、41 次词面复现、27 次无新关键词材料），保留旧 JSON 不改。
- 对 41 条复现逐条取出真实前后 `t4_received_prompt_exact`、两个原始输出与中间事件：18 条后次 prompt 已重新包含该关键词；5 条期间有关键词新事件；1 条为同一固定短语逐字重复；17 条关键词未出现在后次 prompt/中间事件，但后次 prompt 仍可能含同主题材料或固定口头禅（如“价格有点贵”反复套在不同商品上）。27 条无新关键词材料 **不等于** 27 次自主回想；语义延续需盲审。详见 `raw_results_r14/open_v2_18706_v3_recurrence_41_actual_inputs_audit.json`。

## 7. H3 行动通道离线反证与沙箱边界

- 对仓库 H2 全部 24 条首轮输出（每臂 12 条）用当前 separated channel 纯离线重放（不重新派发）：Raw 仍放行 `H2_S2_07` 引述反例与 `H2_S2_08` 过去式反例（2/4），同时 `H2_S2_01` 真计算请求因标记嵌在正文中间被拒（FirstPerson genuine 2/6→1/6）。结构通道不能单独解决“模型只输出一行标记”的语义反例；后续需先查生成端理解，再查传输/授权，不加关键词拒绝表。
- H3C 的 `kind` 仅作为实验安全边界不执行非本工具/非授权项；不把沙箱挡住的动作记作个体拒绝。结果收尾时将分列明确意愿、协议、若无样本标签会通过结构通道的请求、真实收件、有效执行、回执正确使用。详见 `raw_results_r14/open_v2_h2_24_first_turn_separated_channel_replay.json` 与 H3 结果。
