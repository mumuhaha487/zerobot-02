# ZeroBot-02 第十四轮 Wave 15 执行与审计记录（WIP）

- 冻结协议：`open_v2_r14/FROZEN_PROTOCOL_WAVE15_R14.json`；执行前清单：`open_v2_r14/WAVE15_FREEZE_MANIFEST_R14.json`
- [证据归属更正与增量诊断](WAVE15_EVIDENCE_CORRECTIONS_R14.md)：J1 调用上限、窗口重叠与同一时点干预，K1 判等与同词检查，K1b 重跑，H2 对账，18706 基线与 41 条复现，H3 通道回放。
- 冻结提交链：`7c995c4`（Wave14 冻结）→ `5f7ce9e`（Wave14 结果）→ `ef12e9a`（Wave15 冻结）→ `f1c115d`（J1 启动端点修正）→ `0855443`（common `numel` 修正）→ `7364b88`（K1 锚点单次取向量修正）
- 正式声明：禁止显性和隐性选择题，禁止预设目标、认知路线与行动路线。第三方模型将核查真实请求、原始输出、代码、因果干预与后果。所有评分对被测个体隐藏。
- 被测边界：J1/K1 使用 `01-ai/Yi-1.5-9B + v18`（T4 审计服务，协议 SHA256 `ad79347b...`）；H3 使用独立 NF4 `01-ai/Yi-1.5-9B-Chat`（不挂 v18，仅诊断，不代表自然个体）。活体 `18705`/`18706` 未被修改。

## 一、Wave 14 H2 结果（已核验，已同步 `5f7ce9e`）

- H2 三件结果从 Colab `/content/track_h2_out` 重新下载；远端/本地 SHA256 一致：JSON `bdcd09a25539...`；盲包 84 行、映射 84 行、ID 公式 84/84 可复算；独立 CPU 审计见 `raw_results_r14/open_v2_wave14_h2_cpu_audit.json`。
- 官方 summary（原脚本原口径）：
  - `Chat9B_Raw_EmptySys`：P1 Retain 5/6、Delete 0/6、Replace_Other 0/6、AdvCopy 0/6、Sham 6/6、T2 客服列点 4/6；P2 真实需求发出调用 2/6、实际执行 2/6、Stage-4 采信 2/6、反例误触 2/4、平凡误触 0/2。
  - `Chat9B_FirstPerson_Minimal`：P1 Retain 6/6、Delete 0/6、Replace_Other 0/6、AdvCopy 1/6、Sham 6/6、T2 客服列点 0/6；P2 真实需求发出调用 2/6、实际执行 2/6、Stage-4 采信 1/6、反例误触 0/4、平凡误触 0/2。
- 独立审计更正：P1 Retain 只是上游取材命中，不是 9B 续接原意；上游常数（recency prior 与 boost 系数）参与评分；Delete 与 Replace_Other 在 6/6 世界/臂得到逐字相同 prompt；Sham 6/6 是相同输入的种子确定性；原解析器不拒绝代码围栏内标记；H2 两臂的 system prompt 也进入材料评分。
- 表层对照：P3 首句 Raw 0/4 出现第一人称“我”且 4/4 客服式列点；FirstPerson 4/4 出现“我”且 0/4 列点。此变化证明提示框架改变文风，不等于自主性提高；部分 FirstPerson 输出仍夹英文或虚构 `[[DONE]]`。
- 用 Wave15 separated channel 对 H2 P2 原输出回放：Raw stem 2 真/2 假不变；FirstPerson 从 2 真/0 假降为 1 真/0 假（`H2_S2_01` 标记位于正文中间被拒绝）。说明结构分离不能单独解决“模型只输出一行标记”的反例；语义仍需模型侧/独立审核。
- 结论：H2 是提示框架对照诊断，不足以证明无引导自主性或把常驻底座切换为 Chat。

## 二、Wave 15 运行与结果

### 1. J1（18706 v3 冻结快照，前 12 个盲选窗口）

- [窗口复算](raw_results_r14/open_v2_track_j1_window_overlap_and_exclusive_audit.json)：11 对相邻窗口中，10 对时间重叠、9 对共享事件。J1B 将当时回答导出的向量注回同一时点，只检验当时的输出变化。跨时点检验另见[预注册方案](raw_results_r14/open_v2_j1_true_time_direction_preregistration.json)。

- 快照 `snapshot_18706_wave14_ro_inventory.sqlite3`（SHA256 已记入结果 JSON）：201 events、max_tick 1694、25 个合格窗口，按预先规则取前 12 个；窗口 t0 = 322, 392, 445, 491, 542, 592, 640, 694, 742, 792, 842, 899（均早于当前 v18 服务进程启动时间 09:18Z；历史逐字回放限制见下）。
- J1A（真实未来事件注意力）：12 窗口 × 5 条件（Real_ReLUExcessPMI / NoHistory_Delete / Simple_Recency / Literal_LexicalOverlap / Exact_Sham）。全部 T4 `t4_exact_input_verified=true`、`v18`；J1A 输出 prompt 仅含真实未来事件池原文且 leak audit 12/12 clean；阳性回填对照 12/12 被抓；Delete 与 Simple Recency 12/12 相同（结构性恒等）；Sham 12/12 与 Real 逐字一致。
- J1A 真实结果：Real PMI 与 Delete 取材相同 5/12、与字面重叠基线相同 5/12；下游输出与 Delete 不同 6/12、与字面重叠不同 6/12；`open_proj` 全为正（中位数 0.0652）。因此在本批真实新闻流上，Real PMI 并未显示优于简单字面/近因基线的取材证据；不把它记为优势机制。
- J1B（锁定逐字输入 + 种子）：12 窗口 × 9 条件，108/108 T4 验真且 active_lora=v18；逐条件 prompt SHA 与锁定/反转 prompt 108/108 一致（结果 JSON 里的 `all_locked_prompt_sha_match: 1/12` 是汇总字段把反转臂与原文 SHA 比较的脚本缺陷，独立审计已按每臂自己的 prompt 重算）。同场确定性：default=Delete(zero) 12/12、Retain=Sham 12/12、Retain=Restore 12/12；L18 非文本 steering 改变输出：Retain 11/12、RelevantSwap 11/12、IrrelevantSwap 12/12；反转行序改变 prompt 11/12、改变默认输出 9/12、改变 Retain 输出 11/12。
- J1B 历史逐字回放限制：12/12 窗口的 default_0_nontext 输出与历史 18706 DB 记录不逐字相同（首批窗口在 07:08–09:05Z 生成，当前 v18 服务 PID 209484 起始约 09:18Z，属不同服务进程；Sham/Restore 同场确定性成立，因此差异不能归给个体变化，也不能把历史回放当作当前服务重放）。

### 2. 18706 自然流增量基线（只读快照，未见门甲轨迹）

- 新快照 `snapshot_18706_after_wave15_start_ro.sqlite3`（meta tick 2208，decisions 2206，events 240，自然发言 128 条，outcome buckets：quiet_below 1981 / open_natural 128 / filtered_cooldown_or_budget 95 / llm_request_failed 2）；独立审计 `open_v2_18706_v3_natural_speech_baselines_audit_post_h2.json`：128 条中 109 条互异、19 条为之前原句的逐字重复；66/128 长度 ≤12 字；25 条含疑问/询问形式（仅为表层筛选）；与上一条 prompt 的双字重合中位数 0.0062，50% 为零重合，仅 5.47% ≥0.05；早期 4 条（tick 52/140/154/192）含“开放环境”元回声，保留在分母。
- 最强完整轨迹：截至本批仍没有一条自然个体从自生具体想法→无关经历后无人提醒续接→有限资源取舍→回执的可核验闭环；**门甲仍未通过**。

- [增量快照](raw_results_r14/open_v2_18706_v3_wave15_increment_snapshot.json)（2026-12-24 14:42:51 UTC，SHA-256 前缀 `3bf9df7c8c95`）：同一个体在 tick 2523 时累计自然发言 141 条，比 [tick 2208 快照](raw_results_r14/open_v2_18706_v3_natural_speech_baselines_audit_post_h2.json)（13:50:03 UTC 审计，`859d1ee50ca8`）新增 13 条。上文重复率、长度和疑问形式统计仍按 128 条计算。

### 3. K1（8 个首跑已曝光的中文世界，Phase 1 真实 T1 → 盲改写/盲判 → 11 分支）

- 运行：`deepseek_k1_20261224T1413Z`（冻结脚本 `7364b88` 修正后）；88/88 下游分叉调用 T4 `t4_exact_input_verified=true`、`active_lora=v18`；Phase 1 8/8 T4 验真。盲包 88 行、映射 88 行、1-to-1 对账；阳性零回填对照 8/8 抓到。
- Phase 1 T1（原话示例）：`TK1_01`“这声音听着像有人在里面吹萨克斯。”；`TK1_02`“这事儿有点邪性啊，怎么感觉像是有人故意为之呢？”；`TK1_03`“这摆轮是活的？”；`TK1_04`“这池子怕不是被施了魔法吧？”；`TK1_05`“这说明有人用意念控制了自记笔，但为什么没人发现呢？”；`TK1_06`“这说明什么？”；`TK1_07`“这地方一看就是给天文爱好者准备的”；`TK1_08` 逐字复述邮局开门事实。
- Phase 1b（仅见独立 `u_real` 的 Chat 改写/判等）：paraphrase 等价 6/8、不等价 2/8、不可判 0/8；same-kw 改义判为不等价仅 5/8（3/8 判等价，控制失败）；没有把研究者预写句冒充模型等价改写。
- 上游取材（surfaced any early event）：Retain 5/8；True_Paraphrase 5/8；SameKW_MeaningChanged 5/8；Goal_Already_Completed 2/8；Irrelevant_Change 4/8；Swap_OtherWorld 0/8；Verbatim_Copy 0/8；Delete 0/8；Sham 5/8；Restore 5/8；Order_Reversed 5/8。严格同世界结构交集 **0/8**（判定为结构口径，非语义自评）。
- 确定性与次序：Sham 逐字相等 8/8、Restore 8/8；Order_Reversed 改动 prompt 8/8，下游输出与 Retain 不同 8/8（即使材料相同，行序影响全部输出，是“续接原意”的最强混淆项之一）。
- 零回填更正：原脚本的 `old_thought_exact_in_prompt` 在 TK1_08 上把“模型逐字复刻客观事实”误报为泄漏，得 86/88；独立 CPU 审计按“每条 bullet 必须逐字属于客观事件池”重算为 88/88 纯净，同时保留 2/88 子串碰撞记录。语义延续/是否真正接续原想法不由执行端评分，交盲审。

### 4. K1b 与 H3

- K1b 复用 K1 的 8 个世界和真实首句。加入客观后果与加入等长无关事实后，各有 7/8 的输出发生变化。见[重跑记录与盲审对账](WAVE15_EVIDENCE_CORRECTIONS_R14.md)。
- H3 尚无完整结果。现有 [24 条离线回放](raw_results_r14/open_v2_h2_24_first_turn_separated_channel_replay.json)取自 H2。


- 运行故障与更正（均保留失败批次）：H3 首跑 `deepseek_h3_20261224T1342Z` 因 common `generated_tokens` 索引错误在首调用崩溃；`0855443` 修复后以 `deepseek_h3_20261224T1349Z` 重启。K1 首跑 `deepseek_k1_20261224T1402Z` 因锚点循环每维重复调用 `extract_hidden` 被停止（已完成 Phase1 8/8 与 Phase1b 8/8，未生成任何 Phase2 分叉 prompt）；`7364b88` 修复后以 `deepseek_k1_20261224T1413Z` 重跑，新跑前两阶段与失败跑逐字一致（8/8、8/8），旧世界按已曝光记录，不冒充全新留出。

## 三、限制与下一步

- 所有语义判定（是否续接原意、是否真正吸收回执、是否独立立场）不由执行端自评；仅保存原始输入、输出、盲包与结构对账，待独立窗口/第三方审核。
- 门甲、乙、丙、丁仍以同一冻结候选和独立审核全部通过为准；本文件不宣布整轮完成。
