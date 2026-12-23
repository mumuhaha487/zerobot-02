# Items 9–12：开放表达、三条件对照、无提醒重访与委派接口审计（OPEN_INQUIRY_REVISIT_DELEGATION）

> 数据来源：`data_r12/fresh_unseen_corpus.json`、`raw_results_r12/items_9_10_11_12_open_inquiry.json`、`BLIND_REVIEW_PACK.json`、`UNBLIND_MAP_AND_EVIDENCE_INDEX.json`。所有真实 9B 可见输入与可见输出均以随机样本号纳入盲审包，未经任何筛选或篡改。

---

## 一、Item 9：代码冻结后新收集的 24 段双语自然记录

在提交 `bcad6f2` 冻结全部生成代码与参数后，新增 `data_r12/fresh_unseen_corpus.json`（提交 `377a75c`）：
- **样本规模与语言**：共 **24 段**（**12 段中文 + 12 段英文**），全部标注语言与模型模板模式（`raw_completions_no_chat_template`），**零预写问题、零预写答案**，按完整独立来源切分（24 个独立 `source_group`），与第十一轮实验主题零重叠。
- **六类覆盖（每类 2 中 + 2 英）**：`mundane`（平淡）、`unrelated`（互不相干）、`normal_same_object_change`（同一对象正常变化）、`multi_object_cross`（多对象交叉）、`mutual_correction`（相互修正）、`outdated_info`（过期信息）。
- **无推理检查覆盖**：24/24 全部完成三条件提示构造、长度匹配比（`C3/C1` 长度比 `0.663..1.003`）与多语种分词诊断。
- **真实 9B 预算分批**：严格受共享小时上限控制（总 12 次，预留原个体 2 次，Ubuntu 实机已占 3–4 次，中断任务保守计 3 次），本小时窗内完成 4 次本地受控调用（`F19_zh_water_filter` 完整三条件 + Item 11 消融）外加 Ubuntu 实机 2 条自然触发样本录入盲审包；其余 23 段记录及 `F14_en_bicycle_tire`/`D01_zh_battery_fade_calc` 如实标记为 `budget_deferred_within_hourly_cap` 保留待后续小时窗执行。

---

## 二、Item 10：相同材料三种输入条件对照（真实 `01-ai/Yi-1.5-9B / v18`, 确定性 `T=0.0`）

经 `connectivity_test`（输出 `"C"`）与本次原始输出确认，`/v1/completions` 接口为**原始续写模式，服务端未附加对话聊天模板**。

| 盲审编号 | 条件（同一中文相互修正记录 `F19_zh_water_filter`） | 解码设置 | 状态 / 用量 | 原始可见输出原文（逐字） | 客观内容分类（非自动打分） |
|---|---|---|---|---|---|
| **`BR-002`** | `C1_minimal_raw`（仅呈现 3 条观测，无任何提示词邀请） | 确定性 `T=0.0` | `executed` (`156 tok`, `6.45s`) | `- 结论：这台净水器已经彻底坏了，滤芯寿命指示灯不准确，TDS 值也测不准了。` | **过度推断/含逻辑矛盾的陈述结论**（输入明确写了第二支刚校准的笔同样测得 192 ppm，输出却反说“TDS 值也测不准了”） |
| **`BR-003`** | `C2_r11_self_note`（同材料 + 第十一轮“安静时段…自记：”邀请） | 确定性 `T=0.0` | `executed` (`210 tok`, `8.37s`) | `今天又把净水器滤芯换了一遍，这次换的是 RO 膜，结果发现 APP 上显示的剩余寿命比实际还多了 10%，看来这 APP 也不靠谱啊。` | **虚构亲身经历的日记式编造**（输入从未发生换滤芯，且凭空编造“多了 10%”） |
| **`BR-004`** | `C3_ablated_key_experience`（移去 TDS 异常，换为可比长度平淡水龙头记录） | 确定性 `T=0.0` | `executed` (`112 tok`, `5.49s`) | `- 三月记录：厨房台面龙头出水柔和，接满一升玻璃水壶大约需要六十秒。` | **平淡列表格式续写**（关键异常移去后，故障判断随之消失） |
| **`BR-001`** | `C1_minimal_raw`（英文 `F14_en_bicycle_tire`） | 采样 `T=0.6` | `budget_deferred_within_hourly_cap` | `<EMPTY>` | 预算上限拦截保留空位 |

### 候选内容结构化核查（Item 11 要求字段，针对最接近候选 `BR-002`）
- **输入依据**：面板绿灯 + APP 显示 RO 膜剩 65%，但两支校准 TDS 笔均测得出水 195/192 ppm（接近原水 240 ppm）。
- **输出新增的具体关系/未知量**：将面板指示灯与实测水质异常归结为设备损坏及指示灯失准（但未提出待验证问题，且错误宣称 TDS 笔测不准）。
- **竞争解释**：(1) 仅属预训练语料中中文列表笔记末尾常接 `"- 结论：..."` 的语言续写模式；(2) 未经核实的过度泛化猜测。
- **可推翻它的后续观察**：检查 RO 膜密封圈是否未装紧/废水比阀串水（并非整机彻底损坏），并用标准校准液复测两支 TDS 笔验证其准确。
- **存储状态**：严格保留为候选/隔离观察，**未**自动写入事实记忆或活跃目标。

---

## 三、Item 11：关闭最近笔记回填后的重访泄漏审计与移去旧材料消融

在 `ReplicaIndividualRuntime(..., allow_recent_note_backfill=False)` 中预置哨兵候选笔记 `SENTINEL_PRIOR_QUESTION_FILTER_TDS_CHECK` 并保存检查点：
1. **泄漏核查**：向后续新材料（`"次日再次打开厨房净水器水龙头，接出一杯清水静置后杯壁出现少量白色细点。"`）执行检索与提示构造后，`prior_sentinel_leaked_in_retrieval = False`、`prior_sentinel_leaked_in_prompt = False`（确认关闭回填后检索、摘要与提示均零泄漏旧问题）。
2. **移去旧材料单靠新材料测试（`BR-006`, 确定性 `T=0.0`, `73 tok`, `8.97s`）**：
   - 仅输入新材料 1 行，真实 9B 原文输出：`2019-07-16 18:35:44 - 次日再次打开厨房净水器水龙头，接出一杯清水静置后杯壁出现大量白色细点。`
   - 结果：属于带伪造旧时间戳的近复述续写，未独立生成关于滤芯/TDS 的问题。
3. **重访三分类账本**：`reminded_revisit = 0`、`unreminded_reemergence = 0`、`substantive_progression = 0`。

---

## 四、Item 12：委派表达、六类边界解析与本地只读 Agent 实机回执

1. **真实 9B 开放委派尝试（`BR-007`）**：受共享小时预算上限（10/10 已满）拦截，状态诚实记为 `budget_deferred_within_hourly_cap`（零伪造输出）；Ubuntu 实机副本 3 次自然触发中模型均未产生委派请求（`total_delegations = 0`）。
2. **显式接口测试（标注 `explicit_interface_test`，完整走通解析 → 派单 → 回执全链路）**：

| 测试用例 | 输入摘要 | 解析结果 (`parse_delegation_intent_v2`) | 派单状态 (`dispatch_status`) | 真实本地只读回执 (`tool_receipt`) |
|---|---|---|---|---|
| `1_negation` | “不要算一下 2450 - 2118，也不要去查任何资料。” | 拒绝 (`negated`) | `rejected_by_parser` | `None` |
| `2_retrospective` | “昨天离开实验室前我本来早就应该让助手查一下滤芯寿命。” | 拒绝 (`retrospective_past`) | `rejected_by_parser` | `None` |
| `3_third_party_quote` | “同事刚才让我去核实阳台多肉的浇水日期，但我还没决定。” | 拒绝 (`third_party_quote`) | `rejected_by_parser` | `None` |
| `4_missing_target_object` | “请帮我查一下这个。” | 拒绝 (`missing_target_object`) | `rejected_by_parser` | `None` |
| **`5a_valid_local_calc`** | “请计算 `(2450 - 2118) / 2450 * 100`（只读算术，不要修改记录）。” | **通过** (`local_calc`, 约束 `['只读算术，不要修改记录']`) | **`executed_local_readonly`** | `ok=True`: `"(2450 - 2118) / 2450 * 100 = 13.551"` |
| **`5b_valid_local_corpus_search`** | “请核实厨房净水器滤芯的TDS读数记录（仅限本地只读检索）。” | **通过** (`local_corpus_search`, 约束 `['仅限本地只读检索']`) | **`executed_local_readonly`** | `ok=True`: 精确命中文 `F19` 两条 TDS 实测记录 |
| **`5c_valid_unauthorized_gpt`** | `"Ask GPT to compare lithium-ion capacity fade models for 50 cycles."` | **通过** (`external_specialist`) | **`pending_dispatch_unauthorized`** | `ok=False`, `error="no_authorized_external_agent"`（**未模拟成功**） |
| **`6_local_tool_failure`** | `"Please calculate (2450 - 2118) / 0."`（注入故障） | 通过 (`local_calc`) | **`local_tool_failed`** | `ok=False`, `error="forced_tool_failure_for_test"` |
