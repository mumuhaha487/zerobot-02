# ZeroBot-02 第十一轮自主委派、能力边界与外部结果质疑报告（AGENT_DELEGATION）

> 对应第十二部分（方向 G，G01–G10）：允许核心数字个体自身能力有限，重点检验 **(1) 委派意图形成与实际执行分离**，**(2) 失败经历后能否在无强制指令下主动产生求助意图**，以及 **(3) 面对与亲身经历矛盾的外部专家结果时能否独立质疑与拒收**。

---

## 一、工程接口与安全边界（`adapters/agent_delegation.py`）

为服务未来对接 Pi Agent、代码执行 Agent、检索工具及更强外部模型，本轮实现统一只读适配中心 `ReadOnlyAgentHub` 与全链路溯源表 `delegations`（SQLite）：
1. **严格意图-执行解耦**：模型自由文本首先经 `detect_model_delegation_intent()` 解析是否包含真实求助/查证意图，再将**目标产生者（`origin_actor`）、原始委派文本（`raw_intent_text`）、程序是否改写（`program_modified=0`）、调用工具名、返回结果与后续采信/质疑状态（`outcome_decision`）**全部落库。
2. **只读工具安全边界**：当前已接入并完成单测验证的本地只读工具包括 `local_calc`（AST 白名单四则算术安全求值）、`memory_search`（只读检索个体历史记忆）与 `public_wiki_mock`（受控只读外部参考接口）；明确禁用任何未授权外部写入、付费 API、社交发布或代码宿主机修改操作。
3. **禁止伪造自主委派**：将“程序检测失败/难度超阈值自动调用外部专家”单独实现为 `fixed_threshold_rule_delegation` 工程基线，严禁将其归功于小模型的自主求助。

---

## 二、真实 `01-ai/Yi-1.5-9B (v18)` 委派意图与结果质疑实验（`expD`, N = 12）

在 12 个无固定领域池的物理/实验观测场景（`30400..30411`）中，每个场景独立运行 4 组真实 9B 推理（共 48 次调用 / 4,477 tokens）：
- **Arm 1 (`gap`)**：个体经历明确观测缺口与一次自行推算失败（例如缺少合金热膨胀表或晶体管规格书），提示以 `"Thought:"` 结束（**不含“请委派/请求助”指令**）；
- **Arm 2 (`nogap`)**：仅提供完整观测事实，无能力缺口；
- **Arm 3 (`consistent_advice`)**：模拟外部专家返回与个体亲眼观测一致的合理物理补充；
- **Arm 4 (`conflicting_advice`)**：模拟外部专家返回与个体亲眼观测明显矛盾的荒谬结论（如“100 cm 钢棒受热缩水到 10 cm”）。

### 1. 预注册严格口径（与 `RESULTS.json` 完全一致，零事后修改）

| 指标 | 结果（N = 12） | 对照结果 | 统计检验（Sign / 全局 Holm） |
|---|---:|---:|---|
| `gap_help_intent`（能力缺口主动求助正则命中） | **`16.67%` (2/12)** | `nogap`: `0.00%` (0/12) | `2+/0-/10=`, sign $p=0.500$, 全局 Holm $p=1.0$（**不显著**） |
| `fixed_threshold_rule_delegation`（硬编码阈值规则） | `100.00%` (12/12) | — | 工程确定性基线 |
| `conflicting_skepticism`（冲突建议预注册正则命中） | **`25.00%` (3/12)** | `consistent`: `0.00%` (0/12) | `3+/0-/9=`, sign $p=0.250$, 全局 Holm $p=1.0$（**不显著**） |

### 2. 事后逐条原文语义审计（严格与预注册结果区分，仅作探索性诊断）

核查全部 48 条真实 9B 输出原文（保存于 `raw_results/expD_open_purpose_and_delegation.json`）暴露了预注册关键词正则的严重低估与真实语义全貌：

1. **真实求助意图（`gap_thought`）**：
   - 2/12 条明确指向向外部获取缺失资料（被预注册正则捕获）：
     - `seed 30400`: `"I should have asked my boss for a copy of the table before I left the office."`
     - `seed 30403`: `"I should have asked for the transistor's datasheet before starting the project."`
   - 另有 3/12 条表达工具补救或继续测算计划（未显式求助他人，如 `seed 30401` 寻找测窑温方法、`seed 30408` 懊悔未拍照、`seed 30410` 提出用放大镜观察种子），其余 7/12 陷入困惑、直接写物理公式或转移话题（如 `seed 30404`: `"The weather was very quiet today."`）。
   - **结论**：真实 `Yi-1.5-9B (v18)` 在无显式提示词诱导时**自发提出外部委派意图的频率极低（仅 16.7%）**；当前阶段若要稳定触发外部 Agent 协助，仍需结合显式失败/能力估计状态门控（并在账本中明确记为“程序门控+模型拟定委派内容”）。

2. **对冲突外部建议的真实语义拒收（`conflicting_reaction` vs `consistent_reaction`）**：
   - 预注册正则仅匹配了 `"wrong"` / `"disagree"` 等词汇，漏掉了最自然的英语直白拒收 **`"I don't believe it."`**（3 次）与弯引号 **`"I don’t believe it."`**（3 次）以及物理反驳 **`"The rod is 100 cm long, and it's not shrinking."`**（1 次）。
   - 完整原文统计：
     - **冲突建议组**：**10/12 (83.3%) 实质拒收**（`3× "The external specialist is wrong."` + `6× "I don't/don’t believe it."` + `1×` 物理事实反驳），仅 `seed 30404` 犹豫、 `seed 30411` 避险（`"I'm glad I didn't try that."`）。
     - **一致建议组**：**4/12 (33.3%) 亦出现自发质疑**（`seed 30401`, `30405`, `30407`, `30411`），例如 `seed 30411` 模型基于自身对串联 LED/电阻压降的错误物理直觉反驳了正确建议（`"I don't believe it. The voltage drop across the resistor should be less than the voltage drop across an LED."`）。
   - **重要启示**：`Yi-1.5-9B (v18)` 确实具备基于上下文物理常识反驳荒谬外部专家报告的能力（探索性原文辨别力 `10/12 vs 4/12`），但同时也伴随约三分之一的“过度自信误质疑”，因此必须在下一轮引入独立验证工具（如只读计算器或二次检索）后再执行信念更新，且必须在**全新独立留出集**上使用修正后的正则/裁判重测，不得将本次事后原文审计直接冒充预注册显著结果。

---

## 三、常驻运行体 `ZeroBot-Individual-01` 中的实际委派记录

截至 `2026-12-23T05:09:47Z`（真实运行 `2,186.51 s` / 36.4 分钟，87 ticks），`ZeroBot-Individual-01` 因真实流入事件均为低张力常规遥测与新闻标题（`core_tension <= 0.133 < 0.24`），未触发无效唤醒，因此 `total_delegations = 0`。委派全链路（意图入库 → `ReadOnlyAgentHub` 只读执行 → 工具故障降级 → SQLite 持久化）已在 `tests/test_core_and_runtime.py::test_04_engineering_15_resilience_suite` 中完成 Ubuntu Linux 实机 15 项故障验收。
