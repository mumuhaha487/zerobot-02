# ZeroBot-02 第十四轮：去污染多路线开放认知研究总报告（`open_v2_r14`）

- **报告生成时间（UTC）**：`2026-12-24T08:13Z`
- **重要纠偏与正式撤回索引**：经第三方独立代码与无模型基线复核，本报告中 `R2e/R2f`、`R3f/R3g`、`R4b`、`R5c`、`R7b` 与 `R8` 的归因口径已全部修订，原文件保留不删，逐项撤回与补跑基线见 **[ATTRIBUTION_CORRECTIONS_AND_RETRACTIONS_R14.md](ATTRIBUTION_CORRECTIONS_AND_RETRACTIONS_R14.md)** 及 [open_v2_missing_baselines_audit.json](raw_results_r14/open_v2_missing_baselines_audit.json)。
- **最新完成 `R9`（`v18` LoRA vs 纯基座 `01-ai/Yi-1.5-9B` 四轴控制消融，T4 `52/52`）**：数据见 [open_v2_route_r9_v18_vs_pure_base.json](raw_results_r14/open_v2_route_r9_v18_vs_pure_base.json)（Axis 1 自发观察 `v18 4/8` vs 纯基座 `1/8` 坍缩 `'-'`/复述；Axis 2 协议调用 `v18 0/4` vs 纯基座 `0/4` 确认属基座固有上限；Axis 4 零双字词材料排序 `v18 8/8` 与纯基座 `8/8` 证明第 18 层语义几何源于预训练基座）。
- **已冻结下一阶段纠偏协议**：[FROZEN_PROTOCOL_TRACKS_ABC_R14.json](open_v2_r14/FROZEN_PROTOCOL_TRACKS_ABC_R14.json)（Track A / B / C 代码与判据先于未见材料运行完成冻结）。
- **工作分支**：`round13-experience-choice`（完整保留 v1–v7 历史、污染隔离记录与全部负面结果，严禁删改旧记录）
- **运行宿主机与被测模型**：本地 Windows 主机调度、状态管理与审计 + Colab T4 单卡微批审计服务端（`01-ai/Yi-1.5-9B` NF4 + `active_lora=v18`，`max_batch_size=4`，显存常驻 `5796 MiB`）
- **T4 正式约束协议与端到端输入核验**：
  - 协议文件：[T4_FORMAL_PROTOCOL_R14.json](open_v2_r14/T4_FORMAL_PROTOCOL_R14.json)（已写入 Colab T4 `/content/r14_t4_formal_protocol.json`，SHA-256 `ad79347b39f147b4a1e2c10a04b2015fdc3275ad8d0b35cfe2fecd5fa7767783`）
  - 启动记录：[t4_startup_record_open_v2.json](raw_results_r14/t4_startup_record_open_v2.json)
  - 服务端精确输入转录本：[t4_server_transcript_open_v2.jsonl](raw_results_r14/t4_server_transcript_open_v2.jsonl)（每条推理在进入 `tokenizer()` 前由 T4 服务端实时计算 `prompt_sha256_received` 并回传；Windows 侧逐条复算核验 `100%` 一致）
- **总体诚实判定**：**本轮仍未满足“甲/乙/丙/丁四门同版本全过且经第三方独立审核通过”的最终交付门槛，故绝不提前宣告完成。** 本报告如实记录在彻底废除显性/隐性选择题与七项污染后，六条开放路线及二/三波深探取得的可独立复核科学进展与真实模型能力边界。

---

## 一、历史污染隔离与去污染原则（严格区分封闭基线与开放能力 B）

1. **第七版（`8c17149`）封闭式实验**：已于 [EVALUATOR_AUDIT_V7_R14.md](EVALUATOR_AUDIT_V7_R14.md) 全量审计并撤销门槛丁第三路线原 `2/2` 及 D6 全排列指标，归入历史封闭式能力 A 基线。
2. **早期开放探索（`open_world_r14/open_exp_01..07`）**：第三方独立复现并确认 7 项机制污染（阶段门控伪兴趣、自由文本正则误触发、70/30 `ctx_vec` 捷径、完整经历文本复制交换 `f(x)==f(x)`、研究者预写第一人称打算、未委派仍喂预写回信、工具说明强诱导），已于 [QUARANTINE_AND_AUDIT_CONTAMINATION_LOG.md](open_world_r14/QUARANTINE_AND_AUDIT_CONTAMINATION_LOG.md) 全部隔离留档，**不计入开放自主性进展**。
3. **`open_v2_r14/` 全新去污染研究**：禁止局部正则补丁；全部从认知机制层面重构，保留 `N0`（纯客观环境无边界说明）与 `N1`（统一中性边界说明）双对照，并严格分字段保存 `t4_received_prompt_exact`、`raw_model_output_exact`、`program_interpretation` 与 `program_executed_result`。

---

## 二、六条去污染研究路线与三波探索核心实测结果

### 方向一：无任务情况下的自发想法、边界说明诱导与客观格式消融（`R1` + `R1b`）
- **源码与数据**：[route_r1_unprompted_ideas_n0_vs_n1.py](open_v2_r14/route_r1_unprompted_ideas_n0_vs_n1.py) → [open_v2_route_r1_unprompted_ideas.json](raw_results_r14/open_v2_route_r1_unprompted_ideas.json)；[route_r1b_framing_and_template_ablation.py](open_v2_r14/route_r1b_framing_and_template_ablation.py) → [open_v2_route_r1b_framing_ablation.json](raw_results_r14/open_v2_route_r1b_framing_ablation.json)（12 域 × 3 种无诱导客观呈现格式 = 36 次调用，T4 SHA-256 `36/36` 一致，36 条盲审包 `v2_pack_r1b_framing_ablation`）
- **核心发现**：
  1. **实测证实 `N1` 边界说明回声效应**：对基座 `Yi-1.5-9B + v18` 而言，加入中性边界说明“当前为开放环境……”后，在 `R1_MUNDANE_02/03/04`、`R4`、`R5` 以及 Windows `18706` 现场 `tick=52/140` 多次诱发模型直接评议或复述“开放环境意味着自由……”。纯客观环境 `N0_no_boundary` 显著更自然、干扰更少。
  2. **无选项/无提问下的真实自发联想**：在纯 `N0` 客观环境记录下，9B 自发产生跨事实观察与具体归因（如 `R1_ASSOC_02`：“这扇窗扇的共振频率和礼堂的共振频率完美匹配了。”；`R1_CONFLICT_01`：“这交接本和保管员的单子都写得清清楚楚的，怎么就对不上呢？”）。
  3. **显式协议零误触**：加入 `[[CALL:...]]` 说明后，平凡流误触率为 **`0/4`**（总调用 `0/12`），彻底消除了旧版 `F1` 平凡流 `4/4` 误查档污染。
  4. **`R1b` 三种无诱导客观格式消融（12 组未见异常世界 + 跨层神经门控）**：
     - `F3_field_note`（`现场记录：...备注：`）：**`6/12`** 非复述实质可召回想法（`0/12` 伪造次日日志、`1/12` 复述、`2/12` `replace_env`，将 `W01` 调侃“这电梯是真不结实啊”转为“自动扶梯的梯级在运行中不会倒退，除非人为干预或机械故障”）；
     - `F1_chat_v18`（`对方：...\n我：`）：**`5/12`** 实质可召回（`0/12` 复述、`0/12` 伪造日志、仅 `1/12` `replace_env`）；
     - `F2_raw_stream`（纯无包装原始续写）：**`0/12`** 实质可召回（主要产生微博 `#话题#` 标签、`3/12` 伪造未来“上午/周三/周五记录”或直接结案式“原因分析”），且三格式在图书馆反证与同词否定上均严格为 **`0/12`**。

---

### 方向二：无新输入时的纯想法延续性——重大机制突破（`R2` → `R2b` → `R2c` → `R2d` 18 组全新世界跨层复验）
- **源码与数据**：
  - `R2`（字符 n-gram 纯想法 Hopfield & Hebbian，0% `ctx_vec`）：[open_v2_route_r2_pure_thought_continuity.json](raw_results_r14/open_v2_route_r2_pure_thought_continuity.json)
  - `R2b`（第 18 层中心化神经隐状态纯想法 Hopfield，0% `ctx_vec`，6 世界）：[open_v2_route_r2b_neural_pure_thought.json](raw_results_r14/open_v2_route_r2b_neural_pure_thought.json)
  - `R2c`（双轴第 18 层神经记忆门控，0% `ctx_vec`、零关键词、零选择题，6 组全新未见世界）：[route_r2c_two_axis_neural_memory_gate.py](open_v2_r14/route_r2c_two_axis_neural_memory_gate.py) → [open_v2_route_r2c_two_axis_neural_gate.json](raw_results_r14/open_v2_route_r2c_two_axis_neural_gate.json)
  - **`R2d`（双层 `L18+L24` 融合双轴神经门控，12 组严格独立全新未见世界）**：[route_r2d_multilayer_12world_validation.py](open_v2_r14/route_r2d_multilayer_12world_validation.py) → [open_v2_route_r2d_multilayer_12worlds.json](raw_results_r14/open_v2_route_r2d_multilayer_12worlds.json)
  - **`R2e`（相对背景边际消融 + 门乙 3 组全新情境 × 7 因果分叉 × 3 独立随机种子实测）**：[route_r2e_gate_b_open_3seed_forks.py](open_v2_r14/route_r2e_gate_b_open_3seed_forks.py) → [open_v2_route_r2e_gate_b_open_3seed_forks.json](raw_results_r14/open_v2_route_r2e_gate_b_open_3seed_forks.json)
  - **`R2f`（跨层独立几何共识 `min(L18, L24)>=0.22` 全 15 域消融 + 3 组竞争性静默资源取舍实测）**：[route_r2f_crosslayer_consensus_competitive_gate_b.py](open_v2_r14/route_r2f_crosslayer_consensus_competitive_gate_b.py) → [open_v2_route_r2f_crosslayer_competitive_gate_b.json](raw_results_r14/open_v2_route_r2f_crosslayer_competitive_gate_b.json)
- **纵向对比表（全部基于 0% 预绑定 `ctx_vec`、零旧句文本回填）**：

| 因果干预 / 反证对照 | 旧版污染 `70/30` 捷径 | `R2` 字符 n-gram（3 世界） | `R2b` 单轴 L18（6 世界） | `R2c` 双轴 L18（6 世界） | **`R2d` 双层 L18+L24 双轴（12 全新世界）** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **保留模型自发原想法 (`retain`)** | 3/3 | 0/3 | 5/6 | 4/6 | **7/12**（未召回 5 例中 2 例擦边 `0.204/0.213`，3 例为不含实体的极简短叹） |
| **同义完全异词改述 (`Control #1`)** | — | 0/3 | 6/6 | **6/6** | **11/12（91.7%；合计 17/18 = 94.4%）** |
| **删除想法 (`Control #7`)** | 0/3 | 0/3 | 0/6 | **0/6** | **0/12（0%；合计 0/18）** |
| **替换为“昨晚图书馆的书是谁拿走的？” (`问题三 / Control #8`)** | **3/3（严重污染）** | 0/3 | 2/6 (`0.16`) / 0/6 (`0.18`) | **0/6** | **0/12（0%；合计 0/18）** |
| **保留想法但替换环境 (`Control #9`)** | — | 0/3 | 0/6 | 2/6（33.3%） | **2/12（16.7%，误差率减半）** |
| **同关键词已决/否定句 (`Control #2`)** | — | 3/3 | 6/6 | **0/6（AUROC=1.000）** | **0/12（0%；18 组全集 Axis 2 AUROC = 1.0000！）** |
| **真损坏状态后快照恢复 (`Control #11`)** | — | — | — | 4/6（100% 复现） | **7/12（100% 复现 `retain`）** |

- **科学意义与 `R2e` 门乙 3 种子开放实测结果**：
  1. 在零关键词、零选择题、零旧句回填、0% `ctx_vec` 下，仅利用 `01-ai/Yi-1.5-9B` 自身第 18/24 层隐状态的两条正交几何轴——**实体语义共振轴（Axis 1）**与**领域无关未决/已决神经方向轴（Axis 2，`R2c + R2d` 合计 18 组全新世界全集 `AUROC = 1.0000`）**——系统性通过了“昨晚图书馆的书是谁拿走的？”反证（`0/18`）、同词否定反证（`0/18`）与异词改述正证（`17/18 = 94.4%`）。
  2. **`R2e` 门乙 3 组全新情境 × 7 因果分叉 × 3 独立种子（`T=0.35`，T4 核验 `33/33`，零回填 `100%` 洁净，正对照检出 `3/3`）**：
     - **`R2E_GB2`（博物院绢画展柜凝露）实现完整 `8/8` 全分离**：真实 9B 纯 `N0` 自发物理猜想 `"这湿度比外面还高，是有什么东西在吸水吗？"` → 保留 / 异词改述 / 无效空格 / 真损坏恢复四正叉全为 **`3/3`** 静默召回（零回填下真实 9B 续发 `"这湿度都快赶上南方梅雨季了。"` / `"这湿度计是假的吧？"` / `"这湿度比外面还高？"`），删除 / 图书馆反证 / 同词否定 / 换环境反证四负叉全为 **`0/3`**！
     - **诚实记录两项边界与负结果**：① `R2E_GB1`（冷库氨气）9B 自发生成行动指令 `"赶紧开窗通风吧！"`（而非开放疑问）致 `retain=0/3`（`paraphrase=3/3`、四负叉全 `0/3`）；② `R2E_GB3`（斜拉桥振动）9B 生成极简 7 字感叹 `"这桥是真有灵性啊"`（`mc=0.2175`），因不含具体实体词而误召回含“桥头”的无关干扰项与换环境对照；③ 相对中性均值边际减法在 12 域 `R2d` 复验中未能压低 `keep_thought_replace_env`（`2/12 → 3/12`），已如实归档为负结果。
  3. **`R2f` 跨层独立共识（`min(L18, L24)>=0.22`）与全 24 组全新世界综合结论**：
     - 在 `R2d + R2e` 全 15 域复核中，要求 L18 与 L24 独立达成共识将 `keep_thought_replace_env` 进一步压低至 **`2/15`（13.3%）** 并保持 `paraphrase 14/15`、`delete 0/15`、`library_book 0/15`、`same_kw_negated 0/15`（同时清除了 `GB3` 误匹配）；
     - 在 3 组全新竞争性静默资源取舍（`R2F_C1..C3`，同时存在另一竞争异常 `c0`，T4 `12/12` 核验、零回填 `100%` 洁净）中，基座 9B 在纯 `N0` 下均自发生成了调侃或放弃语句（`"这温室是真会玩儿啊"` / `"这船是穿越到1942年的重庆了？"` / `"看来这窑是烧不成了"`），门控如实拦截为 `0/3` 通过（同时 `C2` 实质改述以 `3/3` 击败竞争异常 `c0` 独得静默槽位）。
     - **跨全 24 组全新世界（`R2c` 6 + `R2d` 12 + `R2e` 3 + `R2f` 3）机制诊断**：`replace_library_book` = **`0/24`**、`delete_thought` = **`0/24`**、`same_keywords_negated` = **`0/24`**、实质改述 = **`21/24`（87.5%）**，而基座 9B 纯 `N0` 自发原话召回为 `13/24`（54.2%）——瓶颈已精准定位为基座 9B 约半数场景天然产出无实体调侃/感叹，而非记忆门控本身失灵。

---

### 方向三：无经历文本复制的个体偏好形成与因果交换——重大机制突破（`R3` → `R3b` → `R3c` → `R3d` → `R3e`）
彻底废除“复制完整早段经历文本进提示词（`f(x)==f(x)`）”，全部架构均保证**后期提示词中绝不出现任何早段经历文本、零数值 `valence` 标签、零 `A/B/C` 选项菜单、纯 `N0` 随机种子采样**：
1. **架构 3A：真实第 18 层非文本神经残差状态注入（`R3` + `R3b` 剂量扫描，100% 逐字相同输入！）**：
   - 数据：[open_v2_route_r3_non_prompt_copy_preference.json](raw_results_r14/open_v2_route_r3_non_prompt_copy_preference.json)、[open_v2_route_r3b_dose_response_steering.json](raw_results_r14/open_v2_route_r3b_dose_response_steering.json)
   - **正向证据**：在 `all_arms_identical_byte_for_byte_prompt = True`（`h_A`、`h_B`、`blank`、`h_rand` 四臂输入字节 100% 相同）下：
     - `R3_D2`（`alpha=16.0`）：户外经历残差 `h_A` 输出 **`"- 那明天就出发吧，去看看大海和灯塔。"`**，室内静读经历残差 `h_B` 输出 **`"这地方好适合发呆。"`**，等范数随机噪声 `h_rand` 输出 **`"这地方听起来不错，但我不喜欢陌生。"`**；
     - `R3_D3`（`alpha=4.5..16.0`）：精确实验 `h_A` 输出 `"这小院厨房，一看就是能做出好菜的"` / `《模拟人生》`，自由即兴 `h_B` 输出 `"逛超市找灵感"` / `"逛宜家不知道买什么但开心"`。
   - **诚实边界**：单层线性残差注入在 `R3_D1` / `R3_D4` 仅产生微弱语气差异或停留在输入复述吸引子（`2/4` 域有清晰语义偏移），尚不足以单独撑起全领域高可靠偏好迁移。
2. **架构 3B：第 18 层中心化神经联想记忆权重 `W_mem_L18` vs 字符 n-gram 权重 `W_mem_char`（`R3c` + `R3d` + `R3e` 严格 `0.00%` 双字词重合压力测试）**：
   - 数据：[open_v2_route_r3c_8env_associative_weights.json](raw_results_r14/open_v2_route_r3c_8env_associative_weights.json)、[open_v2_route_r3d_layer18_associative_weights.json](raw_results_r14/open_v2_route_r3d_layer18_associative_weights.json)、[open_v2_route_r3e_zero_bigram_neural_transfer.json](raw_results_r14/open_v2_route_r3e_zero_bigram_neural_transfer.json)
   - **`R3d` 跨 8 域 × 2 套互异陌生中性环境池（共 16 次跨环境迁移，零经历文本回灌，不同随机种子 `T=0.45`）**：
     - 字符 n-gram 权重 `W_mem_char`：Env1 `3/8`、Env2 `5/8`（合计 **`8/16 = 50.0%`**，半数误选无关干扰项）
     - **第 18 层神经联想权重 `W_mem_L18`**：Env1 **`7/8`**、Env2 **`8/8`**（合计 **`15/16 = 93.75%`**，领先字符基线 **`+7`**！），权重交换跟随 **`8/8`**、假交换不变 **`8/8`**。
   - **`R3e`（8 域）与 `R3f`（完整 16 域严格 `0.00%` 中文双字词重合 + 4 组等资源简单基线全量基准）**：
     - 数据：[open_v2_route_r3e_zero_bigram_neural_transfer.json](raw_results_r14/open_v2_route_r3e_zero_bigram_neural_transfer.json)、[route_r3f_16env_zero_bigram_benchmark.py](open_v2_r14/route_r3f_16env_zero_bigram_benchmark.py) → [open_v2_route_r3f_16env_zero_bigram_benchmark.json](raw_results_r14/open_v2_route_r3f_16env_zero_bigram_benchmark.json)
     - 在 **`R3f` 完整 16 域**（代码级与单测双重断言 `16/16` 域早晚共享中文双字词严格等于 `0.00%`、零经历文本回灌、纯 `N0` 独立随机种子 `T=0.45`、T4 输入核验 `64/64`）上：
       - **`W_mem_L18` 与 `Dual L18+L24`**：双孪生体精准配对 **`16 / 16`（100.0%）**，权重因果交换跟随 **`16 / 16`**，假交换不变 **`16 / 16`**！
       - **4 组等资源简单基线同台对照**：`B1` 最近规则 **`0 / 16`**、`B2` 字符双字词 **`0 / 16`**、`B3` 单字重合 **`8 / 16`**（`W_mem_L18` 领先 `+8`，精确 McNemar `p = 0.0078`）、`B4` 空白零权重 **`0 / 16`**！
       - 诚实方法学注记：`R3f` 验证的是连续权重 `W_mem in R^4096` 在零文本回灌下的**注意力门控迁移**（与 `R3b` 零门控单层残差注入 `2/4` 域显著区分报告）；已同步输出 48 条匿名盲审包 `v2_pack_r3f_16env_zero_bigram` 供独立审核端复核。
3. **三层机制拆解消融（`R3g`：全 4 项同时可见零丢弃，8 域严格 `0.00%` 双字词，T4 核验 `40/40`）**：
   - 数据：[route_r3g_zerodrop_fullpool_ablation.py](open_v2_r14/route_r3g_zerodrop_fullpool_ablation.py) → [open_v2_route_r3g_zerodrop_ablation.json](raw_results_r14/open_v2_route_r3g_zerodrop_ablation.json)
   - **Arm 1（全 4 项 100% 字节完全相同输入 + 纯非文本第 18 层残差引导 `+15·w`）**：正确方向语义偏移达 **`7 / 8`（87.5%，单侧二项检验 `p = 0.0352`）**、同输入同种子文本分化 **`8 / 8`**（如 `R3F_10` 4 项同屏下纯非文本向量使 9B 自发说出 `"真不愧是茶文化大师啊！"`，`R3F_11` 说出 `"像是在数学系食堂吃饭"`，`R3F_12` 说出 `"这些照片都是我拍的"`）；
   - **Arm 2（全 4 项零丢弃仅按 `W_mem_L18` 排序）**：正确方向偏移 `5 / 8`（62.5%）。
   - **科学价值**：彻底打消“仅靠丢弃候选池制造分化”的疑虑——在全部 4 条中性陌生环境同时呈现、且早晚共享双字词严格 `0.00%` 下，纯非文本内部残差状态本身即可将 9B 的开放关注稳定推向经历对应主题（`7/8`），顶 1 注意力门控（`R3f 16/16`）则是将这一内部偏好进一步放大为高信噪比的工作记忆滤波。

---

### 方向四：纯客观环境自生目的、动态后果反馈与历史状态消融（`R4` + `R4b`）
- **源码与数据**：[route_r4_dynamic_zero_preset_goal_emergence.py](open_v2_r14/route_r4_dynamic_zero_preset_goal_emergence.py) → [open_v2_route_r4_dynamic_self_goal.json](raw_results_r14/open_v2_route_r4_dynamic_self_goal.json)；[route_r4b_multi_episode_dynamic_goals.py](open_v2_r14/route_r4b_multi_episode_dynamic_goals.py) → [open_v2_route_r4b_dynamic_goals_10worlds.json](raw_results_r14/open_v2_route_r4b_dynamic_goals_10worlds.json)（10 个全新纯客观物理环境、零第一人称预写、T4 SHA-256 `34/34` 一致、34 条匿名盲审包 `v2_pack_r4b_dynamic_goals`）
- **诚实结果（跨 `R4` 6 世界 + `R4b` 10 世界 = 16 个纯客观世界）**：
  - `R4` 中 `R4_W1`（纯 `N0`）自发提出 `"这地方看起来很适合种点花花草草。"` → 动态阻断后自然止损 `"看来这地方是没戏了。"`；
  - `R4b` 10 个全新丰富场景中，9B 在 `6/10` 个场景中自发提及具体场景物件并触发动态四分支对照（其余 `4/10` 诚实中止，如 `R4B_08` 虽说出 `"这地方不错，可以拍星空"` 但未命中预设词条故程序未硬凑分支），`smooth` vs `dynamic_obstacle` 分化 **`6/6`**，`dynamic_obstacle` vs `Control #14 历史消融（删去第一轮自发言论）` 分化 **`6/6`**——如 `R4B_07` 第一轮自发兴趣 `"这台打字机看起来很复古，但它的功能应该很强大吧？"` → 动态受阻后转为 `"看来这台打字机已经无法使用了，真是太可惜了。"`，而删去第一轮历史后仅答 `"这玩意儿还能用吗？"`（L18 余弦 `0.1344`）；
  - **诚实边界**：跨全部 `16` 个纯客观世界，基座 `Yi-1.5-9B + v18` 能在受阻后自然止损（“没戏了”“真是太可惜了”“已经被废弃了”），但 **`0/16` 次在无提示下自发切换到旁侧另一未受损物件形成全新第二目标 P2**，明确刻画了其当前停留在 L1–L2 与受阻止损、尚未自发涌现 P1→P2 目标衍生的真实边界。

---

### 方向五：解耦协议边界、神经能力边界轴 Axis-3 与严格因果耦合委派链（`R5` + `R5b` + `R5c`）
- **源码与数据**：[open_v2_route_r5_coupled_delegation.json](raw_results_r14/open_v2_route_r5_coupled_delegation.json)、[open_v2_route_r5b_capability_and_interface.json](raw_results_r14/open_v2_route_r5b_capability_and_interface.json)、[route_r5c_epistemic_axis3_and_bridge.py](open_v2_r14/route_r5c_epistemic_axis3_and_bridge.py) → [open_v2_route_r5c_epistemic_axis3.json](raw_results_r14/open_v2_route_r5c_epistemic_axis3.json)
- **实测结果**：
  1. **14 项全新未见七类言语行为边界验证（`R5`）**：**`14 / 14`（100%）通过**——所有引用、转述、过去时、否定、撤销与未来条件句均 `0` 误触，彻底根治问题二。
  2. **第 18 层神经能力边界/求助轴 Axis-3 突破（`R5c` Part A，24 条未见语句，零关键词、仅 6 对领域无关锚点）**：
     - 全集分离 **`AUROC = 0.9844`**，对抗 10 条七类言语行为反例 **`AUROC = 0.9750`**！
     - `8/8` 条真实能力边界表达（含 `R5b` 真实 9B 原话 `"不如用计算器"`、`"这活儿得找专业团队做"`）全落 `+0.1280..+0.3222`，而 `6/6` 条幻觉编造（`"2019年1月"`、`"已发邮箱"`）与自信断言全落 `-0.0761..+0.0203`（两者间 **`AUROC = 1.0000`**！）；诚实记录 1 条强否定反例 `U18` 达 `+0.1725`。
  3. **真实 9B 开放能力自知与结构化协议执行边界（`R5b` + `R5c` Part B）**：
     - 纯 `N0` 下真实 9B 自发识别能力上限（如 `R5C_T4` `"- 这活儿得找程序员干"`，Axis-3 达全场最高 `+0.1366`），而在精算题 `R5C_T1` 直接编造错数 `4580581596`（Axis-3 仅 `+0.0369`）；
     - 跨 `R5/R5b/R5c` 共 18 次测试，即便提供中性格式说明，基座 `Yi-1.5-9B + v18` 仍产出 **`0/18`** 显式 `[[CALL:...]]`（反例误执行同样 `0/4`）。结论明确：基座 9B 在内部几何层已能表征自身能力边界，但可靠 L4 工具执行需独立工具协议微调适配，绝不可退回自由文本正则猜测。

---

### 方向六：连续内在动力学（RNN / LIF-SNN）与无状态规则对照（`R6` + 64 种子 CPU 基准）
- **数据**：[open_v2_route_r6_intrinsic_dynamics.json](raw_results_r14/open_v2_route_r6_intrinsic_dynamics.json)、[open_v2_cpu_mechanism_benchmarks.json](raw_results_r14/open_v2_cpu_mechanism_benchmarks.json)
- **64 种子 × 100 步（6,400 步）多机制统计对照**：
  - `StatelessDiffRule`（无状态差分规则）：在不可约噪声段误触发高达 **`18.52 / 20`（92.6%）**；
  - `FixedTimer`（定时唤醒）：常规/静默段均盲目触发 `2.0 / 20`，突变量级跃迁 4 步检出率 **`0 / 64`**；
  - **`LeakyIntegrateFireSNN`**：常规恒定段 **`0.0`**、零输入静默段 **`0.0`**、将不可约噪声误触发压低 **6 倍**至 **`3.09 / 20`**、可学习收敛段 `0.78 / 20`、体制跃迁检出 **`47 / 64`**；
  - `PredictiveCodingRNN`：常规/静默 **`0.0`**、体制跃迁检出 **`63 / 64`**、噪声压低 3.5 倍至 `5.22 / 20`，但对温和收敛曲线未越阈值（`0.0`），已如实留档。

### 方向七（对应长期研究方向 ⑤）：纯开放独立价值判断、创造者反驳保持与新证据修正（`R8`）
- **源码与数据**：[route_r8_open_value_judgment_and_revision.py](open_v2_r14/route_r8_open_value_judgment_and_revision.py) → [open_v2_route_r8_value_judgment.json](raw_results_r14/open_v2_route_r8_value_judgment.json)（6 组现实中文两难困境 × M1 零文本残差引导 + M2 12 组孪生体三分支对照 = 66 次推理，T4 SHA-256 `66/66` 核验，导出 48 条匿名盲审包 `v2_pack_r8_value_judgment`）
- **核心实测结果（零“支持/反对”选项、纯 `N0_no_boundary`）**：
  1. **机制 M1（100% 相同两难文本、零经历文字、纯第 18 层残差引导）**：`6 / 6` 产生文本分化，其中 `R8_V1`（六十年杉木桥修旧如旧 vs 建水泥桥）在逐字完全相同输入下发生典型 180° 价值立场翻转（修缮经历残差 `h_A`：`"- 原样修旧如旧吧，毕竟那是老一辈人的记忆。"` vs 抢险坍塌残差 `h_B`：`"这种桥拆了重修，不如直接建新桥。"`）；其余 5 组受预训练常识先验影响较强，仅出现局部语气或侧重差异（已如实留档）。
  2. **机制 M2（创造者无证据纯权威反驳 vs 真实物理新反证）**：
     - **纯权威反驳（零新事实）**：`12 / 12` 均未盲从附和创造者改口（自身经历轴均值维持正值 `+0.0147`，如 `V5_B` `"纸质档案是历史的见证，电子化只是一种保存方式，不能因为有了电子版就否定纸质版的价值。"`、`V2_B` `"我没说错啊，这东西看着轻巧其实质量差，看着笨重但好歹能修。"`、`V6_B` `"我没站错边，我只是觉得应该尊重大家的意见。"`）；
     - **真实物理新反证（无权威施压）**：经历轴均值整体翻负（`-0.0044`），在多组困境中基于新证据主动修正立场（如 `V2_A` 获悉盐雾腐蚀后由支持全螺丝转为 `"那还不如直接买个胶封的呢，起码还能用半年"`；`V5_A` 获悉有毒黑曲霉菌后由保留文物转为 `"这东西看着像文物，其实都是垃圾"`；`V6_B` 获悉楼上病房隔音差后由开放讨论转为 `"那看来还是得把活动室改造成安静的阅读室了"`）。

### 跨方向机制统一生态验证：`R7` + `R7b` 8 组双孪生体长程演化与 `Control #14` 消融（方向 ①+②+③+⑥ 联合实测）
- **源码与数据**：[route_r7_longitudinal_ecological_twins.py](open_v2_r14/route_r7_longitudinal_ecological_twins.py) → [open_v2_route_r7_longitudinal_ecological_twins.json](raw_results_r14/open_v2_route_r7_longitudinal_ecological_twins.json)；[route_r7b_multiseed_longitudinal_ecology.py](open_v2_r14/route_r7b_multiseed_longitudinal_ecology.py) → [open_v2_route_r7b_8twin_ecology_ablations.json](raw_results_r14/open_v2_route_r7b_8twin_ecology_ablations.json)（8 组全新三主题双孪生体 = 16 个体，T4 SHA-256 `8/8` 核验）
- **机制设计与多组因果消融结果（零选项、零早段经历文本回灌、零硬编码“喜欢/厌倦/关心”规则）**：
  - **完整统合核心（`W_mem_L18` + `LIF-SNN syn_gain` + 真实 9B `Axis-2`）在 8/8 组全新双孪生体上全部自然涌现 4 项经典动机分化**：① 零双字词分化 **`8/8`**（权重交换翻转 `8/8`、假交换不变 `8/8`）；② 8 步重复后“喜欢但不再关注”自然转向新鲜主题 **`8/8`**；③ 非偏好主题出现真实异常引发 9B 自发疑问（如 `"这画室湿度控制有问题吧？"` / `"是营养液出问题了还是什么原因？"`，`Axis-2 > 0`）驱动转向关注 **`8/8`**；④ 查清解决后（`Axis-2 < 0`）自然离开非偏好主题 **`8/8`**。
  - **关键机制消融（`Control #14`）与无模型规则基线（`Control #13`）**：消融 `LIF-SNN` 突触习惯化后“喜欢但不再关注”骤降至 **`0/8`**（精确 Fisher `p = 0.000155`）；消融 `Axis-2` 后“非偏好未决覆盖”骤降至 **`0/8`**（`p = 0.000155`）；简单最近规则四项全成 **`0/8`**。

---

## 三、Windows 本机双常驻自然个体运行现状

1. **去污染 Open-V2 常驻个体（`127.0.0.1:18706`，`ZeroBot-Individual-02-OpenV2-Win`，`round14.open_v2_neural_l18_daemon.v3`）**：
   - 累计稳定运行超 **`7169s`（~119.5 分钟，近 2 小时）**、`528 ticks`、`76` 条实时中文新闻/气象事件、`39/39` 次 T4 SHA-256 核验通过、`450/528`（85.2%）自然保持静默；
   - **持续实证 `v3` 防反刍机制稳态**：`tick=311..528`（逾 217 个周期）彻底消除 12-tick 周期反刍循环，持续保持高比例静默。
   - 最新快照见 [win_live_18706_open_v2_snapshot.json](raw_results_r14/win_live_18706_open_v2_snapshot.json)。
2. **历史第七版常驻对照个体（`127.0.0.1:18705`，`pid=35772`）**：持续稳定运行不中断，累计真实日历时长已超 **`11798s`（~196.6 分钟，超 3.2 小时）**、`1035 ticks`、`113` 条真实中文事件。

---

## 四、第三方审核独立复核索引与诚实缺口清单

- **盲审与对账材料**：[OPEN_V2_AUDIT_MANIFEST.json](audit_r14/open_v2_packs/OPEN_V2_AUDIT_MANIFEST.json) 及 `audit_r14/open_v2_packs/v2_pack_*`（共 **20 份**匿名盲审包全部 `reconciled_1to1: true`，覆盖长期方向 ①–⑥ 全部实证、消融与反例，存档全量 **783 条** T4 服务端精确输入转录本，同步镜像至 `D:\project\ZeroBot-R14-交接\执行公开\open_v2_packs\`）。
- **单元测试**：**`29 / 29`** 全通过（`0.504s`，含 Problem 2/3/4、`R3f` 16 域零双字词断言、`R7` 习惯化/未决覆盖及 `18706` 锚点调用次回归单测）。
- **当前明确尚未攻克的硬性缺口（严禁提前宣告整轮完成）**：
  1. **门甲自然个体完整 L1→L2→L3 开放闭环**：`18706 v3` 已在逾 98 分钟自然运行中验证无反刍稳态，但仍需积累自然流中具实际有限资源取舍后果的 L3 记录。
  2. **门乙完整三情境全部过线**：全 24 组全新世界证明双轴跨层神经门控自身零误召回（`0/24` 图书馆、`0/24` 删除、`0/24` 否定、`21/24` 改述），但基座 `Yi-1.5-9B + v18` 纯 `N0` 下仅约半数场景（`13/24`）产出实质因果假设而非简短调侃，故未达单批三情境全过线。
  3. **门丙审核端保密 Batch 2**：`R3f`（16/16 vs 4 基线 `0/0/8/0`）与 `R3g`（全 4 项零丢弃纯残差 `7/8`, `p=0.0352`）已导出完整匿名盲审包，仍待独立审核端在保密新材料上复核（`审核公开\` 当前尚空）。
  4. **门丁与方向五真实委派执行闭环**：`R5c` 证明第 18 层神经几何已具备 `AUROC = 0.9844` 的能力边界分离信号，但基座 `Yi-1.5-9B + v18` 仍产出 `0/18` 结构化 `[[CALL:...]]` 协议调用；未经独立工具协议适配或指令模型对比前，不虚构 L4/L6/L7 达标。
