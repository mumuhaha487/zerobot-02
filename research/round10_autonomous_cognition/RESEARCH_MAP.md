# ZeroBot-02 第十轮扩展跨领域研究地图（RESEARCH_MAP）

> **与第九轮的关系**：本文件不重复第九轮 `research/round9_endogenous_agency/RESEARCH_MAP.md` 已覆盖的经典路线（ICM/RND/LP/EFE/Empowerment/OMNI/Hopfield/Mattar-Daw/Berridge/Keramati-Gutkin），而是围绕第十轮五大核心方向（A 个体分化相变、B 严格零外输入自发动力学、C 非退化记忆重组、D 真实语言模型非文本/触发耦合、E 饱和态自主目的生态）系统拓展**第九轮未充分覆盖的 8 个新跨领域文献方向与批判性反例**。  
> **证据标签**：`[已有研究事实]` · `[数学/理论推导]` · `[本轮实验待验]` · `[未验证原创假设]`。

---

## 一、新增跨领域候选理论与实证基础（方向 F）

### 1. 路径依赖、递增报酬与 Pólya 坛模型（复杂系统 / 统计物理 / 经济学）
- **核心文献 `[已有研究事实]`**：
  - Arthur (1989), *Economic Journal*, "Competing technologies, increasing returns, and lock-in by historical events"；Pólya 坛（Pólya Urn）随机过程；Baldassarre & Mirolli (2013), *Intrinsically Motivated Learning in Natural and Artificial Systems*（对内在动机与多臂赌博机“路径依赖锁死”的系统批评）。
- **核心洞察与对方向 A 的直接冲击**：
  - **关键替代解释**：两个完全相同的个体在相同对称环境中出现 64/64 的跨时段身份配对，**并不自动证明它们拥有复杂的“心理兴趣”或“情感系统”**——一个完全不看奖励、只按访问频次自我强化的 3 行 Pólya 坛模型，或者一个高回报单标量赌博机，只要满足“早期随机抽样 → 正反馈放大 → 对称性破缺”，同样能产生极高的跨时段锁死与行为分化！
  - **鉴别预测 `[数学/理论推导]`**：
    1. 简单 Pólya 坛在**零奖励**下也会分化，但**完全无法将偏好迁移到重编号的陌生特征对象**；
    2. 单标量 Q 赌博机受环境平均回报与熟练度正反馈曲线共同控制（相变边界），同样无法跨 ID 重编号迁移；
    3. 只有携带**连续特征慢权（$W_{\text{slow}}$）**的模型能在“打乱主题 ID + 全新未见特征向量”条件下保持个体身份迁移；
    4. 引入**自然厌倦/饱和（satiation）**后会削弱或周期性瓦解简单锁死，从而揭示“持久兴趣 vs 瞬时好奇”的动力学张力。
  - **本轮验证**：`expA1_differentiation_phase_diagram.py` 直接将 `polya_frequency_habit`、`simple_q_bandit`、`satiating_curiosity_model` 与 `tri_factor_affective` 纳入 3×3 回报×熟练度相图及重编号迁移对照 `[本轮实验待验]`。

### 2. 聚类平衡脉冲网络与零输入亚稳态跃迁（计算神经科学）
- **核心文献 `[已有研究事实]`**：
  - Litwin-Kumar & Doiron (2012), *Nature Neuroscience*, "Slow dynamics and high variability in balanced cortical networks with clustered connections"；Litwin-Kumar & Doiron (2014), *PLoS Computational Biology*。
- **解决什么问题（针对第九轮 Exp03 暴露的致命缺陷）**：
  - 第九轮独立复核证实：移除 `0.22` 均匀背景输入后，原 Wilson-Cowan 网络在 39/64 次完全沉默，且无初始刺激时 64/64 沉默——只存在 2 步以内的短期刺激残留（B2），而非真正的零外输入长期自发活动（B3–B5）。
  - Litwin-Kumar & Doiron 实证指出：纯随机平衡 E/I 网络只能产生毫秒级不规则发放，而一旦兴奋性连接呈现**经历塑形的聚类子网（clustered assemblies）**，网络在**严格零外部输入**下即可产生跨越数百毫秒至数秒的**亚稳态慢跃迁（metastable switching）**，并可在外部刺激到达时发生“变异淬灭（stimulus quenching）”。
- **本轮验证**：`expB1_zero_input_spontaneous.py` 构建 90 神经元聚类平衡 LIF-SNN，在 300 步严格 `0.0` 外部输入下检验后期窗 `[50..300)` 的经历保真自发活动 `[本轮实验待验]`。

### 3. 稳态突触缩放与临界态维持（神经可塑性基础）
- **核心文献 `[已有研究事实]`**：
  - Turrigiano (2008, 2012), *Cell* / *Cold Spring Harbor Perspectives in Biology*, "Homeostatic synaptic plasticity: local and global mechanisms for stabilizing neuronal function"。
- **解决什么问题**：
  - 赫布正反馈与模块损毁都会破坏循环网络的兴奋度平衡（直接解释了第九轮 Exp08 损毁张力项后发生的 `0` 唤醒分岔休克！）。
  - 慢时间尺度的**稳态内在兴奋度缩放**（$\tau_h \dot{h}_k = r_{\text{target}} - r_k$）能自动把失活网络推回临界分岔边缘，使之即使在**严格 `0.0` 外部输入且 `0.0` 内部随机噪声**的纯确定性条件下，仍能依靠不对称经历赫布权与慢适应持续沿经历轨迹巡游。
- **本轮验证**：`expB1_zero_input_spontaneous.py` 正面对比 `homeostatic_wc_attractor`（含稳态缩放）与 `r9_non_homeostatic_wc`（无稳态缩放），覆盖有噪与严格零噪两种零外输入条件 `[本轮实验待验]`。

### 4. 动态神经场理论（Dynamic Field Theory, DFT）
- **核心文献 `[已有研究事实]`**：
  - Amari (1977), *Biological Cybernetics*, "Dynamics of pattern formation in lateral-inhibition type neural fields"；Schöner, Spencer, & the DFT Research Group (2016), *Dynamic Thinking: A Primer on Dynamic Field Theory*。
- **核心机制与适用性**：
  - 用连续空间/概念环上的局部兴奋+全局抑制墨西哥帽核（Mexican-hat kernel）替代离散节点，工作记忆与注意力表现为自维持激活峰（bump attractor），通过**检测不稳定性（detection instability）**从连续场中自主点火，已在发育机器人与认知机器人中实证。
  - **局限**：高维开放概念空间无法直接铺在 1D/2D 神经场上，需与低维表征或记忆索引耦合。
- **本轮验证**：`expB1_zero_input_spontaneous.py` 实现 36 位点环形连续动态神经场 + 适应场 + 经历记忆迹，与聚类 SNN、稳态吸引子、回声状态储层做同条件零输入对照 `[本轮实验待验]`。

### 5. 自催化集（RAF 理论）与记忆再巩固（自组织系统 × 记忆动力学）
- **核心文献 `[已有研究事实]`**：
  - Kauffman (1986, 1993); Hordijk & Steel (2004, 2017), *Journal of Theoretical Biology*, Reflexively Autocatalytic and Food-generated (RAF) sets；Nader, Schafe, & Le Doux (2000), *Nature*, "Fear memories require protein synthesis in the amygdala for reconsolidation after retrieval"；Lee, Nader, & Schiller (2017), *Trends in Cognitive Sciences*。
- **理论启发 `[未验证原创假设]`**：
  - RAF 理论说明“持续存在的功能目标网络”不一定要来自单一顶层源指令——当一组经历、技能与衍生目标彼此催化（完成目标 $G_1$ 产生新经历片段，进而催化出下一代衍生目标 $G_2$，同时以环境信息为“食物集”），系统就形成操作闭合的**目标生态（Goal Ecology）**（本轮 `expE1` 初探 L1→L7 目标衍生链）。
  - 记忆再巩固理论揭示：静态只读 RAG 记忆无法像生物记忆那样在“自发回忆激活时进入不稳定窗口并被新语境重写整合”；然而正如第九轮 Exp06 所警示，**未经外部实测检验就重写记忆极易坠入回音室幻觉**，因此再巩固必须区分“假设草稿”与“事实记忆”。

### 6. 计算精神科学：异常精度、妄想牵强附会与反刍（负面病理镜鉴）
- **核心文献 `[已有研究事实]`**：
  - Huys, Maia, & Frank (2016), *Nature Neuroscience*, "Computational psychiatry as a bridge from neuroscience to clinical applications"；Adams et al. (2013), *Frontiers in Psychiatry*。
- **对数字生命设计的警示**：
  - **异常精度（Aberrant Precision）→ 妄想性牵强附会（Apophenia）**：当联想重放给无关随机共现赋予过高先验精度时，系统会在纯噪声中不断“发现”虚假因果联系（对应 `expC1` 中的 180 条非传递二跳陷阱与 `exp06` 的回音室污染）。
  - **负性决策树剪枝失败 → 强迫性反刍（Rumination）**：无法在不可解或停滞目标上触发习惯化退出时，系统会锁死耗尽资源（对应 `expE1` 中的 `no_abandonment_obsessive` 对照）。
  - **动机缺乏（Avolition）与威胁过度警戒（Hypervigilance）**：在 `expA2` 中必须严格检验“只盯防高不确定性危险源，不盯防已确定安全/可预测的厌恶源”，否则只是把焦虑症硬编码进系统。

### 7. 大语言模型表征工程与激活引导及其批判性反例（方向 D 核心文献）
- **核心文献与负面批判 `[已有研究事实]`**：
  - Zou et al. (2023), *Representation Engineering (RepE)*；Turner et al. (2023), *Activation Addition (ActAdd)*；Rimsky et al. (2023), *Contrastive Activation Addition (CAA)*。
  - **关键负面研究**：Tan & Chanin (2024) 及后续安全/泛化评估指出，朴素激活引导向量存在三大硬伤：(1) **跨输入高方差与 OOD 脆弱性**（对未见提示极易失效）；(2) **概念纠缠**（单一向量同时污染文风、格式或拒绝子空间）；(3) **控制力与语言连贯性的权衡**（增益过大导致重复循环或胡言乱语）。
- **本轮应对与检验（`expD1` & `expD2`）**：
  - 在真实冻结 **`Qwen/Qwen2.5-0.5B-Instruct`（494M 参数，100% 主干冻结）** 上同时正面测试四条不同耦合路线：**D1 外置动力触发、D2 零文本连续前缀适配器、D3 零槽位中层残差门控引导（含精确中性态 `KL=0` 审计）、D4 联想记忆片段耦合**，并全部设置严格未见留出测试集、静音选项 `S`、贪心解码对照、等信息量打乱对照与自由续写崩坏检查 `[本轮实验待验]`。

### 8. 经典认知架构（ACT-R / LIDA）的“无具身目标栈”局限
- **核心文献 `[已有研究事实]`**：
  - Anderson et al. (2004), *Psychological Review* (ACT-R)；Franklin et al. (2014), *IEEE TAMD* (LIDA / Global Workspace)。
- **批判性吸收**：ACT-R 依赖外部手工装入的目标栈；LIDA 虽有全局工作空间广播与情感/驱动代理，但多为符号级手工规则。本轮坚持将**底层连续动力竞争（`expB1`）**与**上层符号/真实语言认知（`expC1`, `expD1`, `expD2`, `expE1`）**清晰拆解并逐层因果检验。

---

## 二、第十轮 8 项实验路线全景横向对照

| 实验模块 | 所属方向与优先级 | 核心机制 | 关键竞争基线/简单替代方案 | 独立留出规模 |
|---|---|---|---|---|
| `expR9_corrections` | 第九轮必要修正（10%） | 公平参数 Exp01 + 可达 EFE；对称可供性 Exp02 因子拆解；Exp03 严格 0 输入；Exp04 等动作轮询；Exp05 修正 JSD | 朴素 EFE、盲习惯、轮询、原错误 JSD | 32 新种子 `20000–20031` |
| `expA1_differentiation_phase_diagram` | 方向 A（S） | 3×3 回报×熟练度相图 + 单组件因果换权/换短期态 + 重编号陌生迁移 + 撤奖延续 | **Pólya 坛频率习惯、单标量 Q 赌博机**、自然厌倦好奇、冻结随机 | 64 新种子 `20100–20163` |
| `expA2_aversive_vigilance_decoupling` | 方向 A（S） | 独立威胁中断门控 vs 共享平权 Softmax vs 含监控动作单标量 Q（5 类原型含“可预测厌恶”反硬编码对照） | 含 `monitor` 权限单标量 Q、第九轮共享 Softmax | 64 新种子 `20200–20263` |
| `expB1_zero_input_spontaneous` | 方向 B（S） | 300 步严格 `0.0` 外输入（含零噪确定性条件）：稳态 Wilson-Cowan / 动态神经场 DFT / 聚类平衡 LIF-SNN / 临界储层 ESN + B5 静默巩固后决策 | B0 定时 Cron、B1 同频泊松、B2 第九轮非稳态 WC、清空状态对照、静默钳制对照 | 32 新种子 `20300–20331` |
| `expC1_non_degenerate_ideation` | 方向 C（S） | 60 概念 1,770 候选对、180 非传递二跳陷阱、3 类异质真问题（预算 20）：世界模型矛盾重放 vs 现代 Hopfield 语义重组 + 经历删减/交换 | **二跳枚举（第九轮捷径）**、kNN 嵌入最近邻、BFS 路径计数、随机检索 | 32 新种子 `20400–20431` |
| `expD1_llm_dynamical_and_replay` | 方向 D（S，真实 LLM） | 冻结 `Qwen2.5-0.5B-Instruct`（D1 动力触发 + D4 记忆耦合，显式沉默 `S`，贪心解码 $T=0$） | 无经历预训练先验、等信息量打乱记忆、交换经历手术、提示词强诱导、采样噪声对照 | 24 独立场景 `20500–20523` |
| `expD2_llm_nontext_adapter_midlayer` | 方向 D（S，真实 LLM） | 冻结 `Qwen2.5-0.5B-Instruct` 零文本连续状态接口：D2 嵌入前缀适配器 vs D3 中层残差门控（8/16 层，零槽位、`KL=0` 审计） | 无状态冻结模型、等值数字文本状态基线、未见文本状态双向交换 | 16 训练 / 16 零重叠留出 + 6 双语长段 |
| `expE1_autonomous_purpose_lifecycle` | 方向 E（A） | 饱和态跨经历组合目标生态（L1→L7 衍生 + 零奖泄露模拟助手 + L5 品味拒收 + L6 停滞放弃） | 仅未完成任务基线、无放弃强迫锁定、外部脚本 L0、经历删减对照 | 32 新种子 `20700–20731` |
