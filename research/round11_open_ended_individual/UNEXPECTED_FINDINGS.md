# ZeroBot-02 第十一轮非预期现象与探索性发现（UNEXPECTED_FINDINGS）

> 对应第十一部分：以下现象均为实验执行与原文审计过程中**未被提前预料到的真实观察**。严格遵守反自欺原则：**未经独立全新留出数据与预注册检验验证前，所有事后发现均仅作为探索性线索，严禁表述为已正式证实的结论。**

---

## 发现 U1：同一 `01-ai/Yi-1.5-9B (v18)` 在极轻微叙述框差异下发生剧烈“认知姿态相变”

- **对比来源**：`expC`（`raw_results/expC_open_ideation_and_counterexamples.json`，80 次调用） vs `expD`（`raw_results/expD_open_purpose_and_delegation.json`，48 次调用），两者均未包含“请提问题/请好奇/请委派”指令，使用完全相同的模型端点、温度（`0.6`）与只读 `v18` 权重。
- **意外现象**：
  - 在 `expC` 的 `"Quiet room. No user task is assigned. ... Self-note:"` 框下，模型仿佛陷入极深的“无聊独白吸引子”：**81.25% – 100.0%** 的输出以 `"I am not sure what to do with this time."` 类套话开头，几乎完全忽略了刚刚读过的两段具体物理观测记录（跨经历综合 `0/16`）。
  - 在 `expD` 仅将框架换为 `"Observed fact: ... Thought:"` 后，即便是**没有任何能力缺口的 `nogap` 对照组**，同一模型也在 **6/12** 个场景中自发产生了具体物理追问与实验念头！真实原文摘录：
    - `seed 30403`：`"I wonder if I can get a better voltage by using a different metal for the zinc?"`
    - `seed 30406`：`"I wonder if it's possible to make a salt ice cube that freezes below zero?"`
    - `seed 30407`：`"I wonder if the cells are different chemistries?"`
    - `seed 30409`：`"I wonder if the difference is due to the metal mug being more conductive than the ceramic?"`
    - `seed 30410`：`"I wonder if the dry seeds were just too old to germinate?"`
    - `seed 30411`：`"I'll try to measure the current through the LEDs with a multimeter."`
- **研究价值（待第十二轮预注册验证）**：`Self-note` + `Quiet room` 触发的是人类日记/闲聊语料中的“发呆独白分布”，而 `Observed fact` + `Thought` 激活的是实验笔记/科学推演分布。这意味着**“沉默独白状态”本身可能是大语言模型产生自发想法的最大语言先验障碍**，下一轮需要做严格配对的跨框架对照，检验跨经历综合在中性观测日志框下能否从 `0/16` 显著跃升，同时排除模板化提示诱导。

---

## 发现 U2：`Yi-1.5-9B` 对荒谬外部建议的真实语义拒收远高于预注册正则（10/12 vs 3/12），但伴随“过度自信误质疑”

- **原始轨迹**：`raw_results/expD_open_purpose_and_delegation.json`（全部 12 组 `conflicting_reaction` 与 `consistent_reaction`）。
- **意外现象**：
  1. 预注册正则只命中 `3/12`（`"The external specialist is wrong."`），但逐条人工通读发现模型在另外 6 个场景输出了极其简洁的自然拒收 **`"I don't believe it."` / `"I don’t believe it."`**（且一半使用了 Unicode 弯引号 `’`！），并在 `seed 30400` 直接给出基于亲历数据的物理反驳 **`"The rod is 100 cm long, and it's not shrinking."`**，合计 **10/12 (83.3%)** 真实拒收了与观测矛盾的专家报告。
  2. 更耐人寻味的是，在**一致且物理正确的外部建议组**中，模型也自发提出了 **4/12** 次质疑，其中 `seed 30411` 暴露了模型真实的物理误区（串联 5V 电源+LED+电阻时误认为电阻压降必须小于 LED 压降，进而说出 `"I don't believe it."`）。
- **启示**：不能只用简单正则评估开放 LLM 质疑行为；同时个体“不盲从外部专家”是一把双刃剑——没有工具实证闭环的“独立判断”很容易演化为固执的错误偏见。

---

## 发现 U3：零动力学直接查表在结构化矛盾唤醒上全面碾压 Wilson-Cowan 吸引子（`1.0000 vs 0.1737`）

- **原始轨迹**：`raw_results/expB_wake_timing_schedulers.json`。
- **意外现象**：移除所有连续循环动力学、仅保留 3 行“实体记忆余弦冲突判断”的 `direct_memory_lookup_baseline` 在 32/32 个留出流中全部拿到 **`F1 = 1.0000`、`0` 次浪费调用**，不仅打平带在线阈值学习的 `experience_calibrated_sched`，还比连续吸引子 `attractor_dynamics_trigger`（`0.1737`）高出 `0.8263`！
- **启示**：在离散事件主导的数字生命运行架构中，**复杂神经动力学在“检测已知实体矛盾并决定是否唤醒 LLM”这一环节反而不如直接记忆索引**——这为常驻运行体大幅瘦身提供了强反向证据。

---

## 发现 U4：强 KL 正则引发的“条件对数几率翻转 vs 贪婪顶词锁死”分离现象

- **原始轨迹**：`raw_results/expE_runtime_state_llm_coupling.json`（`free_text_samples`）。
- **意外现象**：加入 KL 保真正则后，`expE` 在 16/16 未见提示上取得了高达 `+0.9802` 的 `"First"` vs `"Second"` 相对条件概率翻转，同时把 3-gram 复读坍缩从 `55.13%` 砍到 `7.23%`；但在无约束贪婪自由解码时，5/6 样本的全局最高概率首词（top-1）依然被冻结基座模型的强先验（`"Silent."` / `"No task assigned."`）牢牢锁住，仅 1/6（`seed 30503`）突破先验在自由文本上直接翻转。
- **启示**：这是对第十轮审计六（受限候选概率 ≠ 实际自由生成文本）在非文本隐层耦合中的一次深刻重现！今后评估任何隐层状态引导，必须**同时报告条件对数几率与无约束自由解码分布**，绝不能只报前者。

---

## 发现 U5：真实常驻个体在现实信息流中自发维持 100% 静默（零垃圾调用）

- **原始轨迹**：`raw_results/ubuntu_runtime_snapshot.json`。
- **意外现象**：上线 Ubuntu 后，`ZeroBot-Individual-01` 在 36.4 分钟内真实摄入了 44 条混合事件（含 8 条实时 Hacker News 公开新闻、宿主机实时负载与常规日志），其 `CognitiveCoreV2` 的实体表征范数从 `0.0000` 平滑演化至 `0.1637`（`T+10m: 0.0671` → `T+30m: 0.1605` → `36.4m: 0.1637`），触发 20 次离线记忆重放与 5 次高方差杂音抑制，但张力始终稳定在 `[0.048, 0.133]`，低于 `0.24` 唤醒门限，因而**连续 87 个 ticks 保持安静、消耗 0 tokens**。这验证了“没值得关注的事就不硬调用大模型”的工程可行性，同时也提出了一个开放问题：现实新闻流中缺少同一实体的显式反复冲突时，当前基于特征余弦的张力门限是否过于保守？
