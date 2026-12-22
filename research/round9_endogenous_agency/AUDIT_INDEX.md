# AUDIT_INDEX — ZeroBot-02 第九轮独立代码审核定位索引

本文件仅提供客观文件清单、精确行号、指纹与复现命令，不含结论性引导或主观阐释。

---

## 1. 工作区状态与版本标识

- **研究根目录**：`research/round9_endogenous_agency/`
- **仓库基线标识**：基于公开研究档案 `https://github.com/mumuhaha487/zerobot-02` `main` 分支基线提交 `2ea4334`（R1–R8 归档）增量提交；全部 R1–R8 历史档案与校验清单保持原样未改动。
- **运行环境**：Windows 11 / CPython 3.12.10 / NumPy 2.5.4 / SciPy 1.18.1 / CPU 确定性仿真（未使用 GPU 或外部 LLM API）。

---

## 2. 全部新增研究文件与源码指纹（SHA-256 前 16 位）

### 核心文档与结果产物
- `research/round9_endogenous_agency/README.md`
- `research/round9_endogenous_agency/RESEARCH_MAP.md`
- `research/round9_endogenous_agency/HYPOTHESES.md`
- `research/round9_endogenous_agency/EXPERIMENTS.md`
- `research/round9_endogenous_agency/RESULTS.json`
- `research/round9_endogenous_agency/LIMITATIONS.md`
- `research/round9_endogenous_agency/NEXT_ROUND.md`
- `research/round9_endogenous_agency/AUDIT_INDEX.md`
- `research/round9_endogenous_agency/ROUND_SUMMARY.md`

### 可执行源码与校验脚本
| 文件（相对 `research/round9_endogenous_agency/`） | 行数 | SHA-256[:16] | 职责 |
|---|---:|---|---|
| `run_all.py` | 140 | `139c1d28c5f12842` | 8 项实验总入口、全局 Holm 校正与 `RESULTS.json` 生成 |
| `common/__init__.py` | 1 | `751bbaaafc90bac1` | 包初始化 |
| `common/stats.py` | 125 | `4a8cf8a0ca79f027` | 配对自助法 CI、精确双侧符号检验、Wilcoxon、Holm-Bonferroni |
| `experiments/__init__.py` | 1 | `3bb771aee14dd42d` | 包初始化 |
| `experiments/exp01_intrinsic_drivers.py` | 377 | `308cf828ef78502a` | 实验 1：暗室×噪声电视×可学生态内在驱动对照 |
| `experiments/exp02_drive_differentiation.py` | 351 | `8bb4f63f29d79299` | 实验 2：异稳态 SR 次级驱动与饱和后撤离/移植 |
| `experiments/exp03_spontaneous_dynamics.py` | 409 | `af2be85c793577cb` | 实验 3：连续吸引子 vs LIF-SNN vs Cron vs FSM vs 泊松 |
| `experiments/exp04_zeigarnik_tension.py` | 277 | `7c3fbb7c04e20612` | 实验 4：蔡格尼克未闭合张力与习惯化刹车 |
| `experiments/exp05_affective_divergence_values.py` | 431 | `651e0b0d6c071ebb` | 实验 5：三通道效价/显著性解离、克隆分化与抗谄媚 |
| `experiments/exp06_associative_replay_ideation.py` | 371 | `e963e016dcac73fa` | 实验 6：现代 Hopfield 离线联想新问题发现与回音室对照 |
| `experiments/exp07_metacognitive_delegation.py` | 379 | `1f85cc9a7890ddef` | 实验 7：贝叶斯自我能力模型、自学与外部专家委派 |
| `experiments/exp08_integrated_agency_ablation.py` | 484 | `e0d30fb06803c661` | 实验 8：多机制解耦集成、模块损毁与反口头剧场对照 |
| `tests/test_invariants.py` | 100 | `6e5978d223850f33` | 开发种子确定性、对称性与防真值泄露单元测试 |
| `verify_repro.py` | 81 | `2cd1cb2455da033d` | 原始文件 SHA-256 与首尾留出种子逐位复现核验 |
| `analyze_results.py` | 46 | `b7947c13b087a55c` | `RESULTS.json` 文本摘要输出 |
| `generate_audit_index.py` | 33 | `93e98a1de2c40acb` | AST 类/函数行号提取工具 |

### 原始逐种子结果文件
- `raw_results/exp01_intrinsic_drivers.json`
- `raw_results/exp02_drive_differentiation.json`
- `raw_results/exp03_spontaneous_dynamics.json`
- `raw_results/exp04_zeigarnik_tension.json`
- `raw_results/exp05_affective_divergence_values.json`
- `raw_results/exp06_associative_replay_ideation.json`
- `raw_results/exp07_metacognitive_delegation.json`
- `raw_results/exp08_integrated_agency_ablation.json`

---

## 3. 逐实验审核精确行号定位表

所有文件路径均相对于 `research/round9_endogenous_agency/`。

### Exp 01：`experiments/exp01_intrinsic_drivers.py`
- **实验入口**：`run_single_seed` (`L231-L292`), `run_experiment` (`L295-L371`)
- **环境真值位置**：`NicheWorld.__init__` (`L38-L45`, `_table_structured` L43, `_table_drifting` L44, `_dark_const` L45), `NicheWorld.step` (`L58-L79`, 漂移更新 L61-L62)
- **奖励函数位置**：外源生存奖赏 `homeostatic_reward = 0.0` (`L78-L79`)；各内在驱动打分 `BaseIntrinsicAgent.niche_scores` (`L126-L142`)、`_dirichlet_eig` (`L102-L113`)、`_empirical_empowerment` (`L115-L124`)
- **核心决策函数**：`BaseIntrinsicAgent.select_action` (`L144-L188`)
- **内部状态更新**：`BaseIntrinsicAgent.observe` (`L190-L228`)
- **对照组实现**：`mode` 分支位于 `L128-L141`、`L148-L165`、`L202-L216`（含 `homeostatic_only`, `dark_room_surprise_min`, `raw_pe_curiosity`, `random_policy`, `no_learning_lp`）
- **提示词与模型调用**：无（纯数值仿真）
- **数据统计位置**：`raw_comps` (`L306-L355`), `apply_holm_bonferroni` (`L356`)

### Exp 02：`experiments/exp02_drive_differentiation.py`
- **实验入口**：`run_single_seed` (`L258-L297`), `run_experiment` (`L300-L351`)
- **环境真值位置**：`AllostaticWorld.__init__` (`L52-L67`, 随机工具支路 `_tool_is_a`/`_tool_node` L56-L60), `AllostaticWorld.step` (`L79-L124`, Phase 3 死胡同 L97-L99)
- **奖励函数位置**：饱和态 `primary_reward = 0.0` (`L108-L111`)；稀缺态 Keramati-Gutkin 稳态误差缩减 `primary_reward = prev_deficit - new_deficit` (`L113-L122`)
- **核心决策函数**：`AllostaticAgent._state_values` (`L146-L150`), `AllostaticAgent.select_next_node` (`L152-L169`)
- **内部状态更新**：`AllostaticAgent.observe` (`L171-L224`, SR 更新 L203-L205, 慢可塑次级权重 L216-L224)
- **对照组实现**：`reactive_homeostasis` (`L187-L191`, `L271-L274`), `habitual_inertia_ctrl` (`L193-L199`, `L277-L280`), `drive_removed_birth` (`L283-L286`), `slow_weight_swap` (`L289-L295`)
- **提示词与模型调用**：无
- **数据统计位置**：`_branch_metrics` (`L239-L255`), `raw_comps` (`L311-L336`), `apply_holm_bonferroni` (`L337`)

### Exp 03：`experiments/exp03_spontaneous_dynamics.py`
- **实验入口**：`run_single_seed` (`L322-L344`), `run_experiment` (`L347-L409`)
- **环境真值位置**：`SilentCognitiveStream.__init__` (`L38-L54`, `_work_remaining` L42, `_schedule` L46-L54), `step_input` (`L56-L74`), `apply_ignition` (`L76-L84`)
- **奖励/成本函数位置**：外部评估标尺 `IGNITION_COST = 0.25` (`L27`), `SOLVE_REWARD = 1.0` (`L28`), `net_utility` (`L261`)（智能体不可见）
- **核心决策与内部动力学更新**：
  - `ContinuousAttractorEngine.tick` (`L98-L123`)
  - `LifSnnAdaptationEngine.tick` (`L141-L176`)
- **对照组实现**：`ThresholdFsmEngine` (`L179-L195`), `PeriodicCronEngine` (`L198-L216`), `PoissonNoiseEngine` (`L219-L229`), `_run_state_swap_test` (`L283-L319`)
- **提示词与模型调用**：无
- **数据统计位置**：`_eval_engine` (`L232-L280`), `raw_comps` (`L357-L394`), `apply_holm_bonferroni` (`L395`)

### Exp 04：`experiments/exp04_zeigarnik_tension.py`
- **实验入口**：`run_single_seed` (`L212-L220`), `run_experiment` (`L223-L277`)
- **环境真值位置**：`CognitiveItem` (`L34-L39`), `ZeigarnikWorkspace.__init__` (`L45-L67`, 分层平衡曝光顺序 L61-L67), `daytime_stream` (`L69-L76`), `revisit` (`L78-L88`)
- **奖励函数位置**：无显式外源奖励；环境仅返回可观测残差 `obs_err` (`L74`, `L84`, `L87`)
- **核心决策函数**：`ZeigarnikAgent.select_free_slot` (`L129-L153`)
- **内部状态更新**：`encode_daytime` (`L109-L115`), `pass_distractor_buffer` (`L117-L122`), `observe_revisit` (`L155-L170`, 习惯化刹车 L165-L170)
- **对照组实现**：`no_habituation_zeigarnik` (`L143`), `recency_fifo_control` (`L136-L140`), `completed_matched_control` (`L51`, `L216`), `shuffled_memory_control` (`L124-L127`, `L182-L183`), `random_retrieval_control` (`L131-L134`)
- **提示词与模型调用**：无
- **数据统计位置**：`_run_arm` (`L173-L209`), `raw_comps` (`L234-L263`), `apply_holm_bonferroni` (`L264`)

### Exp 05：`experiments/exp05_affective_divergence_values.py`
- **实验入口**：`run_single_seed` (`L357-L363`), `run_experiment` (`L366-L431`)
- **环境真值位置**：`CulturalTopicWorld.__init__` (`L49-L86`, 经历主题特征/类别 L51-L74, 陌生主题 L77-L86), `interact` (`L88-L117`)
- **奖励/效价信号位置**：`interact` 返回 `(hedonic, volatility)` (`L96-L117`)
- **核心决策函数**：`AffectiveValuationAgent.select_topic_and_action` (`L142-L180`), `evaluate_stance_and_update` (`L215-L247`)
- **内部状态更新**：`AffectiveValuationAgent.observe` (`L182-L213`, Liking & `w_liking` L193-L201, Curiosity L203-L206, Threat Salience L208-L213)
- **对照组实现**：`single_scalar_rl_control` (`L148-L160`, `L191`), `sycophantic_unanchored_ctrl` (`L234`), `frozen_weights_control` (`L144-L146`, `L183-L184`, `L226-L227`), 慢权移植 (`L330-L337`)
- **提示词与模型调用**：无
- **数据统计位置**：`_js_divergence` (`L39-L43`), `_evaluate_arm` (`L264-L354`), `raw_comps` (`L377-L414`), `apply_holm_bonferroni` (`L415`)

### Exp 06：`experiments/exp06_associative_replay_ideation.py`
- **实验入口**：`run_single_seed` (`L302-L318`), `run_experiment` (`L321-L371`)
- **环境真值位置**：`RelationalWorld.__init__` (`L39-L79`, `_daytime_edges` L52, `_hidden_edges` L53, `_hidden_exceptions` L54), `daytime_observations` (`L81-L85`), `query_environment` (`L87-L94`), `ground_truth_hidden` (`L96-L98`)
- **奖励函数位置**：无显式奖励；评估基于醒后实测与 `_hidden_edges` 对比 (`L244-L299`)
- **核心决策与离线联想更新**：`_modern_hopfield_retrieve` (`L120-L126`), `offline_sleep_replay` (`L128-L242`), `awake_verify` (`L244-L299`)
- **对照组实现**：`no_replay_control` (`L130-L132`, `L246-L253`), `uniform_random_pair_control` (`L134-L142`), `shuffled_episodes_control` (`L146-L152`), `unchecked_self_reinforcing` (`L174`, `L202-L226`, `L254-L256`)
- **提示词与模型调用**：无
- **数据统计位置**：`awake_verify` (`L278-L299`), `raw_comps` (`L332-L357`), `apply_holm_bonferroni` (`L358`)

### Exp 07：`experiments/exp07_metacognitive_delegation.py`
- **实验入口**：`run_single_seed` (`L310-L317`), `run_experiment` (`L320-L379`)
- **环境真值位置**：`MetacognitiveProjectWorld.__init__` (`L49-L87`, `_domain_roles` L53, `_true_skill` L54, `_skill_ceiling` L55, 外部专家真实参数 L70-L73), `execute_solo` (`L89-L94`), `execute_self_study` (`L96-L103`), `execute_delegate` (`L105-L119`)
- **奖励/价值与泄露对照位置**：真实净价值累计 `net_real_value` (`L227`, `L256`, `L262`, `L276-L281`)；人工奖励泄露对照 `leak_bonus = 0.55` (`L170-L174`)
- **核心决策函数**：`MetacognitiveAgent.decide` (`L150-L187`)
- **内部状态更新**：`observe_solo` (`L189-L200`), `observe_study` (`L202-L207`), `observe_delegate` (`L209-L219`, L5 品味阈值验收 L214)
- **对照组实现**：`no_self_model_control` (`L141-L142`), `overconfident_control` (`L143-L144`), `always_delegate_wrapper` (`L152-L153`, `L211-L213`), `reward_leaked_delegation` (`L170-L174`)
- **提示词与模型调用**：无
- **数据统计位置**：`_run_arm` (`L222-L307`), `raw_comps` (`L331-L364`), `apply_holm_bonferroni` (`L365`)

### Exp 08：`experiments/exp08_integrated_agency_ablation.py`
- **实验入口**：`run_single_seed` (`L416-L424`), `run_experiment` (`L427-L484`)
- **环境真值位置**：`IntegratedLifeWorld.__init__` (`L40-L80`, `_roles` L43-L50, `_rules` L53, `_unresolved` L56, `_hidden_bridges` L61-L64, `_core_skill` L67), `step_background` (`L82-L102`), `probe_topic` (`L104-L141`), `test_bridge` (`L143-L148`)
- **奖励/综合评分位置**：外部评估指标 `net_agency_score` (`L353-L359`)（智能体不可见）
- **核心决策函数**：`IntegratedAgencySystem.step_and_decide` (`L184-L264`)
- **内部状态更新**：`IntegratedAgencySystem.observe_outcome` (`L266-L311`)
- **对照组实现**：`no_dynamical_core_cron` (`L196-L202`, `L267`), `verbal_theater_only` (`L205-L214`, `L267`), `no_epistemic_lp` (`L218`), `no_zeigarnik_replay` (`L190-L193`, `L250`, `L299`), `_eval_cross_agent_swap` (`L372-L413`)
- **提示词与模型调用**：无外部模型或 LLM 提示词调用；`verbal_theater_only` 仅生成本地占位字符串样本 (`L209-L212`) 用于对照计数
- **数据统计位置**：`_eval_arm` (`L314-L369`), `raw_comps` (`L437-L470`), `apply_holm_bonferroni` (`L471`)

### 全局统计与公共模块：`common/stats.py` & `run_all.py`
- `summarize_values`: `common/stats.py:L35-L44`
- `paired_comparison`: `common/stats.py:L47-L103`
- `apply_holm_bonferroni`: `common/stats.py:L106-L120`
- `default_seeds`: `common/stats.py:L123-L125`
- 全局 65 项 Holm 校正与 `RESULTS.json` 装配：`run_all.py:L56-L136`

---

## 4. 完整复现命令（仓库根目录运行）

```powershell
# 1. 运行开发种子不变量、零真值泄露与对称性测试
python -B research\round9_endogenous_agency\tests\test_invariants.py -v

# 2. 从零重跑全部 8 项实验（8 x 32 = 256 独立世界种子）并生成 raw_results/*.json 与 RESULTS.json
python -B research\round9_endogenous_agency\run_all.py

# 3. 逐文件校验 SHA-256 及首尾留出种子逐位复现
python -B research\round9_endogenous_agency\verify_repro.py

# 4. 打印全部实验均值与 65 项配对统计检验摘要
python -B research\round9_endogenous_agency\analyze_results.py

# 5. 重新提取源码 AST 行号与指纹核对本索引
python -B research\round9_endogenous_agency\generate_audit_index.py
```
