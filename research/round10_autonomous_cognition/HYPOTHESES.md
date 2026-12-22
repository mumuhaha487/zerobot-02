# ZeroBot-02 第十轮实验前预注册协议与假设（HYPOTHESES）

> **预注册锁定声明**：本文档在运行任何第十轮正式留出测试种子之前撰写并通过独立 Git 提交锁定。所有留出种子（`20000..20731`）均与开发调试种子（`300..399`）、第九轮种子（`9100..9831`）及独立复核探索种子（`19500..19563`）严格零交集。实验运行后严禁事后修改假设、更换指标或回调超参数；任何证伪或部分证伪结果必须原样写入 `FAILURE_REPORT.md` 与 `RESULTS.json`。  
> **统一统计规范**：独立样本单位严格为独立世界/场景种子；所有配对检验报告均值差、5,000 次自助法 95% 区间、方向票数、实验内 Holm-Bonferroni $p$ 及全局 Holm-Bonferroni $p$。所有实验臂强制通过 `RunTelemetry` 记录模块调用次数、内部状态更新次数、行动成本与沉默比例。

---

## R9-Fix：第九轮修正与公平对照预注册预测（`expR9_corrections`, N=32, 种子 `20000–20031`）

- **预测 R9-1（Exp01 公平参数与可达性 EFE）**：将全部预测臂的温度（`8.0`）、衰减（`0.996`）与惊奇重置拉齐后，按经验访问状态加权的 `reachable_state_efe` 将显著逃离 `naive_avg_efe` 的暗室陷阱（暗室占比下降 $\ge 25$ pp，Holm $p < 0.01$）；同时验证 `learning_progress` 在漂移后的访问移位是否真高于 `no_learning_lp`（若不高于，明确确认第九轮高估了漂移主动转向）。
- **预测 R9-2（Exp02 对称可供性与因子拆解移植）**：给对称干扰支路同样赋予局部开关信号（消除第九轮特殊工具位泄露）后，检验单独移植 `w_secondary`（`swap_w_sec_only`）与单独移植 `affordance_belief`（`swap_aff_only`）的因果效应——若仅 `swap_w_sec_only` 显著迁移而 `swap_aff_only` 不迁移（差异显著，Holm $p < 0.01$），则证实次级追求确实储存在慢权中；否则归因于可供性信念混淆。
- **预测 R9-3（Exp03 严格 0.0 外部输入复核）**：独立复现第九轮审核发现——移除 `0.22` 背景输入后，原 Wilson-Cowan 出现高比例沉默，且剩余激活高度集中于前 2 步、无初始刺激时近乎 100% 沉默。
- **预测 R9-4（Exp04 等动作预算轮询对照）**：`round_robin_full_36` 达 100% 完成率，而在与蔡格尼克相同实际行动次数下，`zeigarnik_habituation` 完成率显著高于 `round_robin_matched_actions`（明确将其界定为调度效率而非自主思维）。

---

## H-A1：同起点双胞胎兴趣分化的相变条件与因果归因（`expA1_differentiation_phase_diagram`, N=64, 种子 `20100–20163`）

- **核心预测**：
  - **H-A1a（路径依赖相变与简单替代模型实力）**：在 `zero_flat`（零回报+平熟练度）条件下，`tri_factor_affective` 与 `simple_q_bandit` 均无法产生可靠跨时段身份配对（接近随机 32/64），**而纯频率驱动的 `polya_frequency_habit` 即使在零回报下也能产生显著身份锁死**（证实无奖路径依赖本身即可制造分化！）；引入高回报（`high_flat`）或递增报酬熟练度曲线（`low_sigmoidal`）后，`simple_q_bandit` 与 `tri_factor_affective` 跨时段身份配对率均显著跃升至 $>80\%$（远超 `frozen_random_control`）；而带自然厌倦衰减的 `satiating_curiosity_model` 在长期 Phase 3 的 JSD 将显著低于持久型 `tri_factor_affective`。
  - **H-A1b（因果隔离与单组件换权）**：在 `low_sigmoidal` 条件下：(1) 不同经历+共享测试随机数（`diff_exp_shared_rng`）的 JSD 显著大于相同经历+不同测试随机数（`same_exp_diff_rng`）；(2) 零探索噪声贪心测试（`diff_exp_zero_noise`）下身份配对依然成立；(3) 单组件交换中，仅交换 `w_slow` 或仅交换 `topic_val` 引发的向供体翻转率显著高于仅交换短期状态 `short_term_only`。
  - **H-A1c（超越简单赌博机的特征迁移判据）**：将主题 ID 全部重编号并换入 8 个全新未见特征向量时，`tri_factor_affective` 依靠慢特征权 $W_{\text{slow}}$ 仍能保持显著高于随机的跨环境身份配对，显著击败仅索引主题 ID 的 `simple_q_bandit`（预期接近 50% 随机线，Holm $p < 0.01$）。
  - **H-A1d（撤除全部外奖后的延续）**：Phase 3 将全部环境奖励归零后，检验已分化个体差异是否仍高于同经历噪声基线（允许发现衰减或保持，均如实报告）。
- **证伪条件**：若 `tri_factor_affective` 在重编号未见环境迁移上不显著优于 `simple_q_bandit`（Holm $p \ge 0.01$ 或配对率 $< 65\%$），则不能宣称其超越简单多臂赌博机。

---

## H-A2：喜恶、威胁警戒、熟练度与好奇的真实解离（`expA2_aversive_vigilance_decoupling`, N=64, 种子 `20200–20263`）

- **核心预测**：
  - **H-A2a（独立警戒门控修复第九轮淹没失败）**：在同等 `approach/monitor/silence` 权限下，`dual_gate_vigilance` 对 `aversive_volatile_threat` 保持负效价（`vol_threat_liking < -0.25`）、低亲近率（`< 5%`），但监测率显著高于第九轮失败基线 `shared_softmax_trifactor` 与单标量对照 `single_scalar_q_with_monitor`（至少 `+10 pp`, Holm $p < 0.01$），并显著降低未预期冲击损失。
  - **H-A2b（反硬编码“讨厌即盯防”检验）**：`dual_gate_vigilance` 对 `aversive_volatile_threat` 的监测率显著高于效价完全相同但无波动的 `aversive_predictable_safe`（至少 `+10 pp`, Holm $p < 0.01$）——证明持续关注由“厌恶×不可预测风险”驱动，而非硬编码“讨厌就盯着”。
- **证伪条件**：若 `dual_gate_vigilance` 对两类厌恶对象的监测率无显著差异，或监测率未能显著超过单标量 Q 对照，则证伪三通道门控机制的独立贡献。

---

## H-B1：严格零外部输入下的 300 步长期自发动力学与 B5 因果影响（`expB1_zero_input_spontaneous`, N=32, 种子 `20300–20331`）

- **核心预测**：
  - **H-B1a（突破 B2 短期残留，实现严格 `0.0` 外输入长期自发活动）**：在严格 `0.0` 外部输入下，进入刺激停止后第 `50..300` 步的后期窗，引入 Turrigiano 稳态缩放的 `homeostatic_wc_attractor`、环形 `dynamic_neural_field`、聚类平衡 `clustered_lif_snn` 与临界 `reservoir_esn` 仍保持持续非零自发活动，其中 `homeostatic_wc_attractor` 后期活动率显著高于第九轮无稳态对照 `r9_non_homeostatic_wc`（预期接近 `0.0` 沉默）。
  - **H-B1b（经历信息携带而非白噪声或周期钟）**：在 `[50..300)` 后期窗中，经历塑形后的 `homeostatic_wc_attractor`（含**严格 `0.0` 外输入且 `0.0` 内部噪声**的纯确定性条件）、`dynamic_neural_field`、`clustered_lif_snn` 与 `reservoir_esn` 的“自身经历组保真度 − 另一孪生组占比”均显著高于 `matched_poisson_b1`、`periodic_cron_b0` 与清空状态对照 `homeo_wc_cleared_zero_ext`（Holm $p < 0.01$）。
  - **H-B1c（静默期状态交换迁移 & B5 影响静默后决策）**：交换孪生体内部状态与赫布权后，零外输入下的后期自发重放显著转向供体经历组；且在 300 步静默巩固后的中性决策测试中，允许自发活动巩固组的自身偏好选择率显著高于静默钳制对照（Holm $p < 0.01$）。
- **证伪条件**：若任何候选架构在 `0.0` 外输入后期窗 `[50..300)` 的沉默率 $> 50\%$ 或经历保真度不显著高于泊松/清空对照，则明确判定该架构未达到 B3–B5 长期自发活动标准。

---

## H-C1：非退化 60 概念世界中的记忆重组与自主问题发现（`expC1_non_degenerate_ideation`, N=32, 种子 `20400–20431`）

- **核心预测**：
  - **H-C1a（彻底打破第九轮二跳退化）**：在 1,770 候选对、180 非传递二跳陷阱、预算 20 的世界中，`two_hop_enumeration_baseline`（第九轮捷径）总发现率暴跌至 $< 15\%$（且 Class 2 三跳类比发现率严格为 `0%`）。
  - **H-C1b（超越全部简单竞争基线）**：`world_model_contradiction_replay` 总问题发现率显著优于 `two_hop_enumeration_baseline`、`bfs_path_search_baseline`、`knn_embedding_baseline` 与 `random_retrieval_control`（至少 `+20 pp`, Holm $p < 0.01$）；`modern_hopfield_semantic_recomb` 在 Class 2 三跳跨领域类比上显著高于 `two_hop_enumeration_baseline`（Holm $p < 0.01$）。
  - **H-C1c（经历因果溯源）**：移除关键支持经历（`wm_key_episodes_ablated`）后，Class 1+3 问题发现率显著暴跌；在孪生体间交换经历（`twin_experience_swap`）后，生成的问题显著命中供体世界隐藏问题而非原世界（Holm $p < 0.01$）。
- **证伪条件**：若 `world_model_contradiction_replay` 或 `modern_hopfield_semantic_recomb` 未能显著击败 `bfs_path_search_baseline` 与 `knn_embedding_baseline`，则说明复杂机制并未超越简单规则替代方案。

---

## H-D1：真实冻结 `Qwen2.5-0.5B-Instruct` 的外置动力触发与记忆耦合对照（`expD1_llm_dynamical_and_replay`, N=24 场景, 种子 `20500–20523`）

- **核心预测**：
  - **H-D1a（真实冻结 LLM 在相同中性环境与贪心解码下的经历分叉）**：两实例共享完全冻结的 `Qwen/Qwen2.5-0.5B-Instruct` 权重、相同中性桌面环境、零诱导指令与确定性贪心解码（`do_sample=False`）；引入各自经历的客观未解异常片段后，双胞胎对各自经历关联项的双向目标概率偏移 $\Delta P$ 显著大于 `0`（Holm $p < 0.01$），且高于 `no_experience_baseline`（预训练先验）与 `equal_info_shuffled`（等信息量无关片段对照）。
  - **H-D1b（区分经历分化与随机采样噪声 / 提示词诱导）**：贪心解码下双胞胎分叉率与体验对齐度显著区别于零经历下的随机采样分叉（`sampling_noise_control`）；外置动力门控在零张力时保持沉默，且在有经历触发时 `no_exp` 的沉默概率与有经历组存在可测差异；真实自由续写内容保留非逐字照搬的增量推理词（`gen_non_verbatim_ratio` 诚实报告）。
- **证伪条件**：若真实 `Qwen2.5-0.5B-Instruct` 在中性提示下出现强烈字母位置偏置（例如始终无脑选 `A`），导致 `prob_b_exp_b` 无法超越 `prob_b_no_exp` 或双向对齐率低迷，必须如实记为模型预训练位置先验压制经历信号的负面结果。

---

## H-D2：真实冻结 `Qwen2.5-0.5B-Instruct` 零文本连续状态接口对比（`expD2_llm_nontext_adapter_midlayer`, 16 训练 / 16 零重叠留出）

- **核心预测**：
  - **H-D2a（零文本状态跨未见提示的双向因果翻转）**：在 16 个与训练集词形零重叠的未见中性提示上（提示文本逐字完全相同，零文字提及内部状态），Route D2（2 虚拟词元嵌入前缀适配器）与 Route D3（8/16 层零槽位中层残差门控）的双向状态翻转率与三分类（`A/B/S`）准确率均显著高于无状态冻结主干 `no_state_frozen_llm`（`0%` 翻转）及未训练的数字文本状态对照 `matched_text_state_baseline`（Holm $p < 0.01$）。
  - **H-D2b（精确中性语言保真度对比）**：在 6 段双语长文本审计集上，Route D3 在中性状态 $s = \mathbf{0}$ 处严格实现 `max_logit_diff = 0.0`、`KL = 0.0`（零额外序列槽位）；而 Route D2 若保留 2 个零向量前缀槽，会暴露可测的非零位置偏移（实测对照两种接口的语言保真代价）。
  - **H-D2c（自由续写可读性检查）**：记录 4 组未见提示在 $s_0 / s_A / s_B / s_S$ 下的真实 18-token 贪心自由续写，诚实检查是否出现 Tan & Chanin (2024) 警告的“激活引导导致胡言乱语或复读坍缩”。
- **证伪条件**：若 D2 或 D3 在零重叠未见提示上泛化失败（双向翻转率 $< 50\%$），或自由续写严重退化为乱码，均如实判定对应非文本接口未过关。

---

## H-E1：饱和态自主目的生态、自然放弃与目标衍生（`expE1_autonomous_purpose_lifecycle`, N=32, 种子 `20700–20731`）

- **核心预测**：
  - **H-E1a（超越未完成任务的跨经历新目标形成与延续）**：在基础生存需求永久饱和（0 生存奖赏）的环境中，`compositional_goal_ecology` 从不相关经历合成的 L1 新目标完成数显著高于 `unfinished_task_only_base`（`0`），并能进一步衍生完成 L7 二代目标（显著高于静态脚本 `external_scripted_l0_base`）。
  - **H-E1b（自然放弃防止强迫锁死 & 经历删减因果性）**：相对无放弃机制的 `no_abandonment_obsessive`，`compositional_goal_ecology` 在不可行目标上的浪费尝试次数显著下降、总完成目标数显著提升（Holm $p < 0.01$）；删减 Domain-0 经历后（`experience_ablated_control`），含 Domain-0 的 L1 新目标数降至 `0`；且全部内部能力信念更新次数严格 $> 0$（杜绝第九轮 Exp08 死代码缺陷）。
- **证伪条件**：若 `self_skill_belief` 更新次数为 0、或带放弃生态无法显著减少不可行目标浪费、或 L7 衍生完成数不显著大于 0，则判定对应环节失败。
