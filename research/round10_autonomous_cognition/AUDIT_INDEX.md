# AUDIT_INDEX — ZeroBot-02 第十轮独立代码审核定位索引

本文件仅提供客观版本标识、精确文件与行号、源码指纹及复现命令，不含主观结论引导。

---

## 1. 版本标识与研究环境

- **研究根目录**：`research/round10_autonomous_cognition/`
- **第九轮基线提交**：`2906b2c6dbcfee99b28be6b9f802764c139874c6`（历史第九轮目录保持未修改）
- **第一阶段预注册协议提交（Protocol Commit 1）**：`e2ee880ed273790a0fd722a808b074d5e41c1278`（在执行 `20000..20731` 正式留出种子前锁定 Part I 8 项实验源码、假设与测试）
- **第二阶段补充纠偏协议提交（Protocol Commit 2）**：`319fda5a78705e3c761823072ca8c389483e1c25`（加运行前 `expG2` 遥测日志字段名修正 `6b086a4b8d19135700e4db7ddc6ee006e41fd6ec`，在执行 `20800..20911` 正式留出种子前锁定 `core/universal_predictive_core.py`、`expG1`、`expG2` 及 AST 静态审计测试）
- **种子严格隔离**：开发测试种子 `300..399`；第十轮正式留出种子 `20000..20911`（与第九轮 `9100..9831` 及独立复核 `19500..19563` 零交集，`common/stats.py:L186-L193` 强制校验）
- **运行环境**：Windows 11 / CPython 3.12.10 / NumPy 2.5.4 / SciPy 1.18.1 / PyTorch 2.15.0+cpu (`CUDA: False`) / Transformers 4.57.6
- **真实语言模型（方向 D 与 G2）**：`Qwen/Qwen2.5-0.5B-Instruct`（494,032,768 参数，主干 100% 冻结，CPU `float32` 本地推理，模型权重不提交至 GitHub）

---

## 2. 全部第十轮可执行源码清单与 SHA-256[:16] 指纹

| 文件（相对 `research/round10_autonomous_cognition/`） | 行数 | SHA-256[:16] | 职责 |
|---|---:|---|---|
| `run_all.py` | 196 | `8b88ec3264788871` | 全套 10 项实验入口、90 项全局 Holm 校正与 `RESULTS.json` 装配 |
| `common/stats.py` | 193 | `651f299c15648ca1` | 修正版 JSD、身份配对精度、自助法 CI、精确符号/Wilcoxon、Holm、种子隔离 |
| `common/telemetry.py` | 60 | `2ed0744103246165` | 模块调用次数、状态更新次数、行动成本、沉默率与目标来源审计器 |
| `core/universal_predictive_core.py` | 341 | `d0b4062eaffdceda` | **单一冻结领域无关通用认知核心**（AST 审计证实零环境导入与零世界专属标识） |
| `experiments/expR9_corrections.py` | 594 | `ef12e2712a204bc8` | 第九轮 5 项必要修正（Exp01 公平参数+可达 EFE、Exp02 对称可供性+因子拆解、Exp03 严格 0 输入、Exp04 等预算轮询、Exp05 JSD 修正） |
| `experiments/expA1_differentiation_phase_diagram.py` | 465 | `85a99a7592bb6b30` | 方向 A：3×3 回报×熟练度相图、Pólya/赌博机对照、单组件换权、重编号未见迁移、撤奖延续 |
| `experiments/expA2_aversive_vigilance_decoupling.py` | 322 | `ce0efba4fdb1dafe` | 方向 A：独立威胁中断门控 vs 共享 Softmax vs 单标量 Q（含可预测厌恶反硬编码对照） |
| `experiments/expB1_zero_input_spontaneous.py` | 539 | `92503b2a862ed471` | 方向 B：300 步严格 `0.0` 外输入（含零噪条件）四类动力系统 vs B0/B1/B2 + 状态交换 + B5 静默后决策 |
| `experiments/expC1_non_degenerate_ideation.py` | 535 | `8228e9caa4f445a7` | 方向 C：60 概念 1,770 对非退化世界（180 非传递二跳陷阱 + 3 类真问题），6 引擎 + 经历删减/交换 |
| `experiments/expD1_llm_dynamical_and_replay.py` | 493 | `ec9baa98c49b7a47` | 方向 D（路线 D1+D4）：真实冻结 `Qwen2.5-0.5B-Instruct` 动力触发与记忆耦合对照（含沉默 `S`、贪心解码） |
| `experiments/expD2_llm_nontext_adapter_midlayer.py` | 463 | `cdc9a49f39c2ad72` | 方向 D（路线 D2+D3）：真实冻结 `Qwen2.5-0.5B-Instruct` 零文本前缀适配器 vs 中层残差门控（8/16 层、`KL=0` 审计） |
| `experiments/expE1_autonomous_purpose_lifecycle.py` | 401 | `6b355e8cb467db31` | 方向 E：饱和态跨经历组合目标生态 L1–L7、自然放弃与零奖泄露模拟助手 |
| `experiments/expG1_universal_core_cross_env.py` | 705 | `fe22b17c45dadf27` | 补充方向 G1：单一冻结通用核心跨 4 类结构异构未见环境 + 3 类简单规则替代基线 |
| `experiments/expG2_open_ended_llm_agency.py` | 454 | `ff0be42df6f306c4` | 补充方向 G2：真实冻结 `Qwen2.5-0.5B-Instruct` 无选项 3 轮开放式观察 + 简单规则/填充/交换/采样对照 |
| `tests/test_round10_audit.py` | 199 | `82f8bd94f8d4b1bf` | 10 项审计测试（统计、可达性、公平性、防泄露、AST 领域无关性、零奖防泄露与确定性） |
| `verify_repro.py` | 117 | `fcefecdc39bc9f0e` | 全部 10 份原始结果 SHA-256 校验与 7 项确定性 CPU 实验首尾留出种子逐位复跑 |
| `analyze_results.py` | 68 | `8f82cdef43dd600f` | `RESULTS.json` 文本摘要打印 |
| `generate_audit_index.py` | 31 | `237877c96f0aef7b` | AST 行号与指纹提取脚本 |

---

## 3. 逐实验核心模块精确行号定位

所有路径均相对于 `research/round10_autonomous_cognition/`。

### Exp R9 Corrections (`experiments/expR9_corrections.py`)
- **入口**：`run_experiment` (`L487-L594`)
- **Exp01 公平参数 + 可达性 EFE**：环境真值 `_FairNicheWorld` (`L41-L73`, `_t_struct` L46), 统一温度/衰减/重置与 `reachable_state_efe` (`L76-L191`)
- **Exp02 对称可供性 + 因子拆解移植**：对称环境 `_SymmetricAllostaticWorld` (`L203-L252`, `_tool_node` L210, 双端对称开关 L230-L237), 代理 `_FactorizedSRAgent` (`L255-L295`), 三因子对照 (`L298-L331`)
- **Exp03 严格 `0.0` 外输入复核**：`_run_exp03_zero_input_seed` (`L337-L403`)
- **Exp04 等动作预算轮询**：`_run_exp04_matched_rr_seed` (`L409-L474`)
- **Exp05 JSD 错误对照**：`_buggy_r9_jsd` (`L480-L484`) vs 修正版 `common/stats.py:js_divergence` (`L50-L63`)
- **统计校正**：`L499`, `L526`, `L553`

### Exp A1 (`experiments/expA1_differentiation_phase_diagram.py`)
- **入口**：`run_phase_diagram_cell` (`L227-L269`), `run_causal_interventions` (`L272-L410`), `run_experiment` (`L413-L465`)
- **环境与回报真值**：`SymmetricInterestWorld.__init__` (`L50-L76`, `_proto_a/_proto_b` L55-L56, 重编号未见特征 L67-L76), `reward` (`L78-L91`)
- **核心决策与 5 类模型**：`DifferentiationAgent.score_topics` (`L111-L133`), `select_topic` (`L135-L162`)
- **状态更新**：`DifferentiationAgent.observe` (`L164-L194`, 含 `polya_frequency_habit`, `simple_q_bandit`, `tri_factor_affective`, `satiating_curiosity_model`, `frozen_random_control`)
- **因果干预与单组件交换**：`same_exp_diff_rng` (`L301-L306`), `diff_exp_shared_rng` (`L309-L315`), `diff_exp_zero_noise` (`L318-L324`), 单组件交换 `_swap_test` (`L328-L347`), 重编号未见迁移 (`L350-L366`), 撤奖延续 (`L369-L374`)
- **统计校正**：`L388`, `L444`

### Exp A2 (`experiments/expA2_aversive_vigilance_decoupling.py`)
- **入口**：`run_single_seed` (`L224-L269`), `run_experiment` (`L272-L322`)
- **环境真值与冲击风险**：`DecoupledAffectWorld.__init__` (`L42-L48`, `_types` L47), `step` (`L50-L104`, 波动威胁未监控冲击 `shock_damage` L59-L67, 两类等负效价厌恶项 L88-L96)
- **核心决策与独立警戒门控**：`VigilanceAgent.select` (`L121-L186`, `single_scalar_q_with_monitor` L132-L143, `shared_softmax_trifactor` L145-L158, `dual_gate_vigilance` 独立中断门控 L160-L167)
- **内部状态更新**：`VigilanceAgent.observe` (`L188-L221`)
- **统计校正**：`L284`

### Exp B1 (`experiments/expB1_zero_input_spontaneous.py`)
- **入口**：`run_single_seed` (`L379-L471`), `run_experiment` (`L474-L539`)
- **经历序列与后期窗评价**：`_experience_sequence` (`L41-L54`), `_sequence_metrics` (`L57-L109`, `LATE_START=50`)
- **4 类动力系统实现**：
  - `HomeostaticWilsonCowan` (`L112-L188`, 赫布权 `w_hebb` L130-L142, Turrigiano 稳态缩放 `h_bias` L169-L172, `consolidated_trace` L182-L185)
  - `DynamicNeuralField` (`L191-L244`, 36 位点墨西哥帽核 L203-L206, 稳态静息调节 L230-L232)
  - `ClusteredBalancedLifSnn` (`L247-L314`, 90 神经元 E/I 聚类权重 `w_ee` L260-L278, LIF 积分与适应 L280-L314)
  - `EdgeOfChaosReservoir` (`L317-L363`, 48 单元 $\rho=1.08$ 储层与岭回归读出反馈)
- **全部输入/交换/对照条件**：`L386-L461`（含零外输入有噪、零外输入零噪、清空态、状态交换、B5 静默后决策、B2 非稳态 WC、B0 Cron、B1 泊松）
- **统计校正**：`L484`

### Exp C1 (`experiments/expC1_non_degenerate_ideation.py`)
- **入口**：`run_single_seed` (`L416-L469`), `run_experiment` (`L472-L535`)
- **60 概念非退化世界真值**：`NonDegenerateRelationalWorld.__init__` (`L49-L187`, `_w_rule` L61, `_hidden_class1_contradictions` L98-L122, `_hidden_class2_analogies` L132-L160, `_hidden_class3_multipath` L164-L181), `daytime_observations` (`L189-L193`), `test_query` (`L195-L203`)
- **6 类问题发现引擎与简单竞争基线**：
  - `propose_world_model_contradiction` (`L211-L279`)
  - `propose_modern_hopfield_recomb` (`L282-L330`)
  - `propose_two_hop_enum` (`L333-L351`)
  - `propose_knn_embedding` (`L354-L360`)
  - `propose_bfs_path_search` (`L363-L380`)
  - `propose_random` (`L383-L387`)
- **经历删减与孪生交换对照**：`wm_key_episodes_ablated` (`L446-L448`), `twin_experience_swap` (`L451-L461`)
- **统计校正**：`L482`

### Exp D1 (`experiments/expD1_llm_dynamical_and_replay.py`)
- **入口**：`run_experiment` (`L318-L493`)
- **真实模型加载与冻结**：`_resolve_local_model_dir` (`L211-L219`), 权重全冻结 (`L323-L327`)
- **公开完整提示词模板**：`build_neutral_prompt` (`L222-L239`, 零诱导中性模板 + 显式沉默 `S`；`prompt_induce_a` 仅用于人工诱导对照组)
- **外置动力门控与真实前向/生成**：`_dynamical_trigger_check` (`L294-L306`), `_eval_choice_and_gen` (`L242-L291`)
- **6 个对照臂调用**：`L346-L381`（双胞胎 A/B 贪心、无经历先验、等信息量打乱、交换经历手术、人工诱导、随机采样噪声）
- **统计校正**：`L448`

### Exp D2 (`experiments/expD2_llm_nontext_adapter_midlayer.py`)
- **入口**：`run_experiment` (`L219-L463`)
- **严格零重叠训练/留出划分**：`TRAIN_PAIRS` (`L49-L58`), `HELDOUT_PAIRS` (`L60-L69`), 双语语言保真审计集 `BILINGUAL_AUDIT_PASSAGES` (`L71-L78`)
- **零文本提示与匹配文本对照**：`build_nontext_prompt` (`L92-L100`), `build_matched_text_state_prompt` (`L103-L113`)
- **两类非文本神经接口**：
  - Route D2 `ContinuousPrefixAdapter` (`L116-L131`) + `_forward_with_prefix` (`L198-L211`)
  - Route D3 `MidLayerResidualSteering` (`L134-L156`) + `_forward_with_midlayer` (`L168-L195`, 8/16 层钩子 `L189`)
- **训练循环、未见留出测试、中性 `KL=0` 审计与自由续写**：训练 (`L251-L287`), 留出测试 (`L293-L349`), 双语中性审计 (`L352-L383`), 自由续写 (`L386-L403`)
- **统计校正**：`L406`

### Exp E1 (`experiments/expE1_autonomous_purpose_lifecycle.py`)
- **入口**：`run_single_seed` (`L332-L350`), `run_experiment` (`L353-L401`)
- **饱和态沙盒真值**：`GoalEcologyWorld.__init__` (`L60-L84`, `_true_skill` L64-L68, `_infeasible_pair` L72-L73), `execute_step` (`L86-L104`)
- **目标生态与 L1–L7 模块**：`ingest_experiences` (`L129-L135`), L1 跨经历组合 `seed_initial_goals` (`L137-L196`), 竞争/L4 零奖泄露模拟助手/L5 拒收/L6 放弃/L7 衍生 `run_lifecycle` (`L203-L329`)
- **对照组实现**：`unfinished_task_only_base` (`L167-L168`), `no_abandonment_obsessive` (`L226`, `L232`), `external_scripted_l0_base` (`L151-L165`), `experience_ablated_control` (`L132`, `L345`)
- **统计校正**：`L363`

### Exp G1 (`core/universal_predictive_core.py` + `experiments/expG1_universal_core_cross_env.py`)
- **冻结通用核心**：`CoreParams` (`core/universal_predictive_core.py:L33-L48`), `UniversalPredictiveCore` (`L51-L341`), 预测集成 `predict_next` (`L110-L125`), 统一打分 `_immediate_score` (`L127-L151`), 2 步自模型前瞻 `select_action` (`L153-L199`), 在线学习与惊奇可塑性 `observe` (`L201-L290`), 离线静默重放 `idle_step` (`L292-L318`)
- **简单规则替代基线**：`SimpleNoveltyCounterRule` (`expG1:L44-L71`), `SimpleLinearQRule` (`L74-L104`), `RandomWalkControl` (`L107-L120`)
- **4 类异构环境真值**：
  - Env-1 零奖物理沙盒 `OpenEndedPhysicsSandbox` (`L126-L194`, 严格 `delta=0.0` `L194`)
  - Env-2 非平稳危险生态 `NonStationaryHazardEcology` (`L200-L281`, 第 160 步翻转 `L241`)
  - Env-3 零奖组合炼金 `OpenEndedVectorAlchemy` (`L287-L339`, 严格 `delta=0.0` `L335`)
  - Env-4 控制反转+海市蜃楼 `AdversarialInvertedMirageWorld` (`L345-L403`, 第 120 步控制反转 `L378`)
- **入口与统计校正**：`run_experiment` (`L606-L705`), 统计校正 (`L653`)

### Exp G2 (`experiments/expG2_open_ended_llm_agency.py`)
- **入口**：`run_experiment` (`L297-L454`)
- **12 组被动观察日记与关键词集**：`OPEN_SCENARIOS` (`L34-L162`)
- **无选项公开提示词模板与真实自由生成**：`_build_open_prompt` (`L239-L251`), `_generate_free` (`L254-L285`)
- **非 LLM 简单关键词模板规则基线**：`_simple_keyword_template_rule` (`L288-L294`)
- **开放指标与退化审计**：`_bow_cosine_distance` (`L186-L196`), `_novel_word_ratio` (`L205-L210`), `_trigram_self_repeat` (`L213-L226`), `_is_silent` (`L229-L231`), `_has_assistant_leak` (`L234-L236`)
- **统计校正**：`L409`

### 原始逐种子结果路径
- `raw_results/expR9_corrections.json`
- `raw_results/expA1_differentiation_phase_diagram.json`
- `raw_results/expA2_aversive_vigilance_decoupling.json`
- `raw_results/expB1_zero_input_spontaneous.json`
- `raw_results/expC1_non_degenerate_ideation.json`
- `raw_results/expD1_llm_dynamical_and_replay.json`
- `raw_results/expD2_llm_nontext_adapter_midlayer.json`
- `raw_results/expE1_autonomous_purpose_lifecycle.json`
- `raw_results/expG1_universal_core_cross_env.json`
- `raw_results/expG2_open_ended_llm_agency.json`

---

## 4. 完整离线复现与独立核验命令（仓库根目录运行）

```powershell
# 1. 运行统计正确性（含修正 JSD）、模块可达性、对照公平性与防泄露单元测试
python -B research/round10_autonomous_cognition/tests/test_round10_audit.py -v

# 2. 复跑全部 7 项纯 CPU 低成本实验（含 expG1，无需模型下载）
python -B research/round10_autonomous_cognition/run_all.py --low-cost-only

# 3. 复跑 3 项真实 Qwen/Qwen2.5-0.5B-Instruct 实验（expD1 + expD2 + expG2）
python -B research/round10_autonomous_cognition/run_all.py --llm-only

# 4. 仅复跑补充纠偏方向 G（expG1 + expG2）
python -B research/round10_autonomous_cognition/run_all.py --supplemental-only

# 5. 校验全部 10 份原始文件 SHA-256 及首尾留出种子逐位复现
python -B research/round10_autonomous_cognition/verify_repro.py

# 6. 打印全部统计汇总与 90 项配对比较表
python -B research/round10_autonomous_cognition/analyze_results.py

# 7. 核验 AST 行号与源码指纹
python -B research/round10_autonomous_cognition/generate_audit_index.py
```
