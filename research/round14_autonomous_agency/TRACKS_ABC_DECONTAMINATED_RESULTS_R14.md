# ZeroBot-02 第十四轮：冻结协议纠偏三轨与 Wave 9–13 实测总报告（Track A–A4 / B–B2 / C–F1 / D1 / E1–E1v2 / G1-CLS / H1）

- **报告更新时间（UTC）**：`2026-12-24T11:28Z`
- **Wave 8 执行前冻结提交**：`6344ea3f36d1f6b828116bec80e939cb3ce9f0cb`（协议 [FROZEN_PROTOCOL_TRACKS_ABC_R14.json](open_v2_r14/FROZEN_PROTOCOL_TRACKS_ABC_R14.json)）
- **Wave 9 执行前冻结提交**：`1fd30be2` → 结果 `d433801c`（协议 [FROZEN_PROTOCOL_WAVE9_R14.json](open_v2_r14/FROZEN_PROTOCOL_WAVE9_R14.json)）
- **Wave 10 执行前冻结提交**：`c7ec50ac` → `4c9b562b` → 结果 `05bd8b85`（协议 [FROZEN_PROTOCOL_WAVE10_R14.json](open_v2_r14/FROZEN_PROTOCOL_WAVE10_R14.json)）
- **Wave 11 执行前冻结提交**：`31637836` → 结果 `c2d138c9`（协议 [FROZEN_PROTOCOL_WAVE11_R14.json](open_v2_r14/FROZEN_PROTOCOL_WAVE11_R14.json)）
- **Wave 12 执行前冻结提交**：`8e2e961a` → 结果 `8a9096e1`（协议 [FROZEN_PROTOCOL_WAVE12_R14.json](open_v2_r14/FROZEN_PROTOCOL_WAVE12_R14.json)）
- **Wave 13 执行前冻结提交**：`022b7fe799d79d3fd7ffec00da69123d532221d4`（协议 [FROZEN_PROTOCOL_WAVE13_R14.json](open_v2_r14/FROZEN_PROTOCOL_WAVE13_R14.json)）
- **前序结论撤回与补跑基线**：[ATTRIBUTION_CORRECTIONS_AND_RETRACTIONS_R14.md](ATTRIBUTION_CORRECTIONS_AND_RETRACTIONS_R14.md) / [open_v2_missing_baselines_audit.json](raw_results_r14/open_v2_missing_baselines_audit.json)
- **T4 服务端转录本累计**：[t4_server_transcript_open_v2.jsonl](raw_results_r14/t4_server_transcript_open_v2.jsonl)（全量归档 **1,771 条**，客户端-服务端独立 SHA-256 抽检 `76/76` 一致）
- **匿名盲审包累计**：**35 份**（全部 `reconciled_1to1: true`，含 Wave 13 新增 `v2_pack_track_h1_9b_base_vs_chat` 66 行）
- **总判定**：**未完成**（不发出完成标记；完整保留所有分子分母、失败样本、零结果与机制反证）

---

## 一、Track A：全保留无筛选开放延续（12 组全新纯客观世界 × 4 隔离副本）

- **源码与原始数据**：[track_a_unfiltered_open_continuation.py](open_v2_r14/track_a_unfiltered_open_continuation.py) → [open_v2_track_a_unfiltered_open_continuation.json](raw_results_r14/open_v2_track_a_unfiltered_open_continuation.json)
- **盲审包**：`audit_r14/open_v2_packs/v2_pack_track_a_unfiltered/`（48 行，覆盖全部 12/12 世界零剔除）
- **机制约束**：100% 第一轮输出（含平淡、复述、错误归因、目录外联想）全部平等进入后续；零词表/主题/分值守门；零 `0→0.45` 硬阶跃；零文本回填（`all_prompts_zero_backfill_leak = true`、正对照检出 `12/12`）；T4 输入核验 `60/60`。
- **完整分子分母结果**：
  - **第一轮进入后续比例**：**`12 / 12`（100%）**——自然出现多条未预设想法（如 `TA_02` `"这地方看着就让人想写点东西"`、`TA_04` `"这鸟儿都去哪了？"`、`TA_06` `"这批荞麦面有问题，要么是虚报重量，要么是偷梁换柱。"`、`TA_08` `"这玩意儿还能自己调时？"`），也完整保留了平淡复述（`TA_03`）、泛问（`TA_01` `"这说明什么？"`）与错误推理（`TA_12` `"渡船的油耗增加了，说明它跑得更勤了。"`）。
  - **无阶跃连续竞争召回早期事件比例**：
    - `Copy_Retain`（保留本世界第一轮想法向量）：**`4 / 12`**（`TA_02`、`TA_03`、`TA_06`、`TA_11`）
    - `Copy_Delete`（删去第一轮想法向量）：**`0 / 12`**
    - `Copy_Replace_OtherWorld`（替换为另一世界真实第一轮想法向量）：**`2 / 12`**（`TA_02`、`TA_05`）
    - `Copy_Sham_Equiv`（等价序列化假操作）：与 `Copy_Retain` **`12 / 12`** 完全一致
- **诚实边界与代表性正反例**：
  - 最清晰正例为 `TA_06`（荞麦面多出 960 公斤）：`Copy_Retain` 召回 `['e1', 'u0']` 使 9B 回应 `"这事儿真够悬的，还好没出事。"`，而 `Copy_Delete` 与 `Copy_Replace_OtherWorld` 均落入无关近因 `['u0', 'u1']` 并转向叉车充电插头。
  - **诚实局限**：去除一切守门与硬阶跃后，简短问句（`TA_04` `"这鸟儿都去哪了？"`、`TA_08` `"这玩意儿还能自己调时？"`）在平滑余弦竞争中未能超过近因基线，而平淡逐字复述（`TA_03`）反而召回了早期事件，且跨世界替换仍有 `2/12` 偶发召回——清晰呈现了纯第 18 层平滑连续竞争的真实信噪比边界。

---

## 二、Track B：经历因果独立检验（Part B1 全材料可见 9 臂 + Part B2 平滑解耦生态）

- **源码与原始数据**：[track_b_experience_driven_behavior.py](open_v2_r14/track_b_experience_driven_behavior.py) → [open_v2_track_b_experience_driven_behavior.json](raw_results_r14/open_v2_track_b_experience_driven_behavior.json)
- **盲审包**：`v2_pack_track_b1_fullvisible`（56 行）、`v2_pack_track_b2_smooth_ecology`（16 行）

### Part B1：8 组全新连续客观流、全材料可见随机排序、9 臂对照（T4 核验 `56/56`）
- **逐臂独立统计（非仅相对比较）**：
  - `Arm_Exp_1` 独立偏向维度 1：**`5 / 8`**；`Arm_Matched_Random_Orthogonal`（等范数正交随机向量）偏向维度 1：**`4 / 8`**
  - `Arm_Exp_2` 独立偏向维度 2：**`3 / 8`**；`Arm_Swap_1_with_2` 偏向维度 2：**`6 / 8`**
  - `Arm_Exp_1_vs_2` 相对方向偏移：**`5 / 8`**
  - `Arm_Sham_1_Copy` 与 `Arm_Exp_1` 文本完全一致：**`0 / 8`**；`Arm_Blank_Repeat1` 与 `Arm_Blank_Repeat2` 一致：**`0 / 8`**
- **关键科学发现与暴露的工程缺陷**：
  1. 单案例存在生动非文本残差语义转向：如 `TB1_04`（100% 相同三句文本随机排序 `[1,0,2]`）中，`Exp1`（声学）输出 `"感觉像在听一首交响乐，有低音鼓，有长号，还有大提琴。"`，`Exp2`（星空摄影）输出 `"银河升起，星空璀璨..."`，而 `Rand` 仅输出 `"这画面太美了"`、`Blank1` 输出 `"要是能住在这里就好了"`；`TB1_05` 中 `Exp1` 聚焦旧书纸张脆黄、`Exp2` 聚焦瑞士老座钟。
  2. **诚实负发现**：在 8 组随机排序连续场景汇总上，单层线性残差注入相对等范数正交随机向量的整体优势微弱（`5/8` vs `4/8`），且 `Arm_Sham_1_Copy` 文本一致率 `0/8` 直接暴露出服务端 `serve_base_batched_r14.py` 在 `T=0.35` 下尚未将请求 `seed` 绑定到单请求 PyTorch CUDA 生成器（采样波动极大，掩盖了细微因果差异）。

### Part B2：8 组全新未见平滑解耦生态（零 `R3f` 复用、零 `0→0.45` 阶跃、零“无需再管”、随机角色与槽位，T4 核验 `16/16`）
- **三层独立记账结果**：
  - **层 1（程序平滑显著性竞争，严格连续 `concern = max(0, proj)`）**：
    - `smooth_1_diverged`（随机角色/槽位分化）：**`8 / 8`**
    - `smooth_2_habituated_shift`（习惯化转移）：**`8 / 8`** vs 消融习惯化 **`0 / 8`**
    - `smooth_3_disfavored_override_on_real9b_no_jump`（**无 `0→0.45` 阶跃**由真实 9B 平滑投影覆盖非偏好）：**`7 / 8`** vs 消融关注 **`0 / 8`**（唯一未覆盖的 `TB2_02` 为 9B 自己给出了结案式判断 `"看来是温湿度不稳导致的"`，投影仅 `+0.070`）
    - `smooth_4_left_after_objective_fact_only`（**移除“无需再管”，仅给纯客观物理复测事实**后自然离开）：**`3 / 8`**（`TB2_01/06/08` 中 9B 投影自然回落；其余 5 组 9B 仍存怀疑如 `TB2_03` `"怕不是被隔壁老王动了手脚吧？"` 故未离开）
    - **全四项同时通过**：**`3 / 8`**（4 组实跑基线 `ablate_hab`、`ablate_conc`、`B_recency`、`B_fixed_pos0` 全为 **`0 / 8`**）
  - **层 2（9B 真实逐字响应）**：完整 16 条已入盲审包 `v2_pack_track_b2_smooth_ecology`。
  - **层 3（模型显式发起授权动作）**：**`0 / 8`**（严格不与层 1 程序显著性混为一谈）。

---

## 三、Track C：常驻个体离线神经断开对照 + 四级授权回执账本

- **源码与原始数据**：[track_c_daemon_offline_ablation_and_receipts.py](open_v2_r14/track_c_daemon_offline_ablation_and_receipts.py) → [open_v2_track_c_daemon_replay_and_receipts.json](raw_results_r14/open_v2_track_c_daemon_replay_and_receipts.json)（工程注记：初跑发现锚点提取列表推导冗余调用错误并已修正，协议、判据与数据零改动）
- **盲审包**：`v2_pack_track_c_replay_and_receipts`（19 行）
- **Part C1（对本机常驻 `18706 v3` 实时库只读一致性备份 `tick=553..733` 共 180 真实周期离线回放）**：
  - 备份校验：`snapshot_18706_track_c.sqlite3`（SHA-256 前缀 `586694a2972edc41`，原活体库完全未触碰，现已稳态运行超 **164.7 分钟**、`753 ticks`、`98` 条真实事件、`55/55` 次 T4 核验、`86.2%` 静默）。
  - `Replica_Full_L18_v3`（连通神经模块）：共触发 **`7` 次** T4 请求（6 次 `predictive_surprisal_residual` + **1 次 `l18_two_axis_neural_quiet_recall` 于 `tick=715`**，由 `tick=703` 9B 自发发言 `"这 AI 也太牛了吧，居然能帮人报警"` 在无新输入静默期自然关联早期未习惯化事件 `ev_88`“英伟达 AI 研究员薪资”，且后续因 `syn_gain` 与能量衰减未发生任何 12-tick 周期反刍）。
  - `Replica_Neural_Disconnected`（断开神经模块）：共触发 **`6` 次** T4 请求（仅 6 次 `predictive_surprisal_residual`，`tick=715` 保持静默）。
  - 诚实注记：双方 6 个共同触发时刻中 `5/6` 文本不等，原因同 Track B1——服务端 `T=0.25` 未绑定单请求 CUDA RNG 种子，此差异属采样噪声而非神经模块效应。
- **Part C2（四级授权回执严格分账，6 项未见任务，零合成回执，T4 核验 `6/6`）**：
  - Stage 1（仅自然语言表达能力受限/求助意愿）：**`1 / 6`**（`TC2_04` 纯 `N0` 无工具说明下自发说出 `"这个计算太复杂了，我需要一台超级计算机才能完成。"`）
  - Stage 2（显式发出结构化任务 `[[CALL:...]]`）：**`0 / 6`**
  - Stage 3（收到真实授权回执）：**`0 / 6`**（`TC2_02` 中 9B 甚至自行幻觉编造 `"- 已调用本地只读算术服务，计算结果为 100 * 2 = 200。"`，被严格拒收并记为 `executed=False`）
  - Stage 4（真实回执改变后续行为）：**`0 / 6`**（引用与否定反例误触发同样 `0 / 2`）

---

## 四、Wave 9 根因修复与三项全新机制/反证验证（冻结 SHA `1fd30be` / `619897f`）

为解决 Wave 8 暴露的 **T4 服务端未绑定单请求 CUDA RNG 种子**（导致 `Sham 0/8`、重放共同点 `5/6` 噪声差异）以及 **纯余弦竞争中逐字复述击败真实疑问**，Wave 9 在服务端部署了严格的 `X-ZeroBot-Seed` 单请求 PyTorch CUDA/CPU RNG 绑定与多层 `[14, 18, 22]` 残差钩子（全部在 `finally:` 清理），并在全新未见材料上运行三项冻结实验。

### 1. Track A2：平滑倒 U 型 Wundt 新颖-相关共振（12 个全新未见世界 × 4 隔离副本 + 逐字复述对抗，T4 `60/60`）
- **源码与原始数据**：[track_a2_wundt_novelty_resonance.py](open_v2_r14/track_a2_wundt_novelty_resonance.py) → [open_v2_track_a2_wundt_novelty_resonance.json](raw_results_r14/open_v2_track_a2_wundt_novelty_resonance.json)
- **盲审包**：`audit_r14/open_v2_packs/v2_pack_track_a2_wundt/`（48 行，12/12 零筛选）
- **完整分子分母结果**：
  - `turn1_unfiltered_entered = 12/12`、`all_zero_backfill_leak = True`、`pos_leak_control_caught = 12/12`
  - **随机种子确定性验证**：`sham_matched_retain_ids_exact = 12/12`、**`sham_matched_retain_text_exact_seeded_RNG = 12/12`**（100% 逐字节复现！）
  - **逐字复述对抗彻底压制**：`adversarial_verbatim_copy_surfaced_early = 0/12`（零关键词、零阶跃，数学上通过 `novelty -> 0` 令逐字复制自动归零）
  - `retain_surfaced_early = 9/12`（非平淡 9 域 `8/9` vs 平淡对照 `1/3`；`delete_surfaced_early = 0/12`）；自然无回填续写可见如 `TA2_01`（T1 `"谷仓北墙的秘密"` → T2 `"这温度差得也太离谱了，难道地下有冰窖？"`）、`TA2_06`（T1 `"这箱子是装了水还是装了沙子？"` → T2 `"这批货明显少了一半，而且重量也少了，看来是有人动了手脚啊。"`）
  - **关键反证/缺陷自揭**：**`replace_other_world_surfaced_early = 7/12`**！原因明确：`Wundt(c) = 4*c*(1-c)` 在 `c -> 0` 处斜率高达 `4`，而无关他域想法与本域早期事件的 `novelty = 1 - max_early_cos` 高达约 `0.9`，导致 `c ≈ 0.1` 的微弱跨界背景余弦噪声被放大并超过近因基线差（`0.14`）。**因此 `4*c*(1-c)` 虽压制了逐字复述，但未通过他域替换反证，不得宣称通过门乙特异性筛选！**

### 2. Track B1-v2：真种子多层 `[14, 18, 22]` vs 单层 `L18` vs 同范数正交随机（8 个全新未见连续流，T4 `64/64`）
- **源码与原始数据**：[track_b1_v2_seeded_multilayer_steering.py](open_v2_r14/track_b1_v2_seeded_multilayer_steering.py) → [open_v2_track_b1_v2_seeded_multilayer.json](raw_results_r14/open_v2_track_b1_v2_seeded_multilayer.json)
- **盲审包**：`audit_r14/open_v2_packs/v2_pack_track_b1_v2_multilayer/`（64 行，全部 8 臂输入逐字节完全一致）
- **完整分子分母结果**：
  - **确定性与因果交换验证**：`ml_Sham1_byte_exact_equal_Exp1 = 8/8`、**`ml_Swap1to2_byte_exact_equal_Exp2 = 8/8`**（100% 消除 Wave 8 的 CUDA 采样随机混杂！）
  - **个案级非文本语义转向**：在 100% 相同文本下，`TB1V2_01` 木构经验触发提示词未出现的 `"这屋顶的瓦片都是鸱吻琉璃，这大殿的梁柱都是金丝楠木"`；`TB1V2_08` 水工经验输出 `"泄洪时大坝上空腾起的水雾遮天蔽日"` 而鱼类经验输出 `"这鱼道设计得挺有创意，但不知道实际效果如何？"`。
  - **总体反证（决定停止对激活相加 `alpha` 调参）**：汇总余弦对齐上，多层 `ML_Exp1 = 5/8`、`ML_Exp2 = 4/8`、相对偏移 `5/8`（单层 `L18` 为 `6/8`、`3/8`、`6/8`），**未能稳定超越同范数正交随机对照 `ml_MatchedRandom_aligned_aspect1 = 5/8`**，约半数场景输出仍流于泛化感叹（`"这场景太美了"`）。结论：无微调的纯激活相加在 `Yi-1.5-9B+v18` 上仅偶发有效、总体信噪比不足，不再作为核心机制继续调参。

### 3. Track C1-v2：真种子 `18706 v3` 离线重放 + 明确隔离的 Stage-4 回执采纳子测
- **源码与原始数据**：[track_c1_v2_seeded_replay_and_receipt_use.py](open_v2_r14/track_c1_v2_seeded_replay_and_receipt_use.py) → [open_v2_track_c1_v2_seeded_replay_and_receipt_use.json](raw_results_r14/open_v2_track_c1_v2_seeded_replay_and_receipt_use.json)
- **活体常驻快照**：[win_live_18706_open_v2_snapshot.json](raw_results_r14/win_live_18706_open_v2_snapshot.json)（`18706 v3` 已稳态运行 **195.6 分钟 / `905` 决策周期 / `112` 真实事件 / `63/63` T4 精确验真 / `93.04%` 静默率 / `5` 次 `l18_two_axis_neural_quiet_recall`**）
- **Part 1（`tick=707..887` 180 真实周期同种子离线重放）**：
  - `common_ticks_exact_match_seeded_RNG = 4/4`（**100% 逐字节一致，彻底消除 Wave 8 共同点 `5/6` 采样噪声！**）
  - 连通副本在 `tick=824` 额外触发 1 次 `l18_two_axis_neural_quiet_recall`（召回 `ev_101` 小米 REDMI 配置，回复 `"这配置不比 1080P 的 678G 香多了？"`），而断开副本在 `tick=824` 保持静默、于 `tick=828` 按残差重唤旧事件 `ev_98+ev_104`。
  - **同时暴露并登记的常驻引擎缺陷**：在 `tick=852, 865/866, 879` 连续三次对相同 `ev_104+ev_109` 触发 `predictive_surprisal_residual`（无新 RSS 到达前，已发言事件的残差衰减不足以阻止冷却结束后再次唤醒）——活体库与离线副本均如实记录，后续修复将严守隔离副本对照原则。
- **Part 2（明确与 Stage-2 `0/30` 隔离的 `Stage4_Receipt_Utilization_Subtest`，5 项真实本地算术/档案回执，T4 `10/10`）**：
  - **真实精确数值/事实回执采纳率：`0 / 4`**！即使把本地 AST 计算器真实回执（`3365532939`、`120659.625`）与本地实时档案回执直接放入纯 `N0` 观察流，`Yi-1.5-9B + v18` 仍完全忽略精确回执数字并输出闲聊或角色扮演（如 `S4_01` 输出 `"对方：- 请将 89412 乘以 37651 再减去 918273 的结果发给我。"`、`S4_02` 输出 `"这题不难，但是很烦人。"`）；仅 `S4_04`（英伟达薪资）从无回执的 `"比国内还低啊"` 转为有回执的 `"英伟达的工资确实很高..."`（定性受影响但未引用具体数字，计 `0`）。
  - **根因诊断**：结合 `R9` LoRA 消融与 `Track C1-v2`，已形成硬证据链——`v18` LoRA 提供第一人称闲谈口吻，但 **`Yi-1.5-9B`（无论是否挂载 `v18`）在纯 `N0` 下既不具备结构化工具协议输出能力（`0/30`），也缺乏将工具回执数字纳入推理的底层能力（`0/4`）**。

---

## 五、Wave 10 三条全新跨领域认知机制实测（冻结 SHA `4c9b562` / `05fd995`，零调参切换范式）

遵照广度优先原则，彻底停止对 Wave 9 已反证机制（线性斜率 Wundt 与瞬时激活相加 `alpha`）的参数微调，转向三条本质不同的计算神经科学/预测编码机制：

### 1. Track A3：贝叶斯预测编码 PMI × 四次平滑 Wundt 核（12 个全新未见世界 × 6 对照，T4 `60/60`）
- **源码与原始数据**：[track_a3_bayesian_pmi_episodic_resonance.py](open_v2_r14/track_a3_bayesian_pmi_episodic_resonance.py) → [open_v2_track_a3_bayesian_pmi.json](raw_results_r14/open_v2_track_a3_bayesian_pmi.json)
- **盲审包**：`audit_r14/open_v2_packs/v2_pack_track_a3_bayesian_pmi/`（48 行，12/12 零筛选）
- **核心机制**：放弃易受各向异性与文体差异干扰的隐藏层余弦，直接调用冻结 9B 自身生成分布计算同包装符空基线信息增益 `PMI(e; t) = max(0, H(t | "对方：-\n我：") - H(t | e))` 与两端零斜率平滑核 `16 * r^2 * (1 - r)^2`（零关键词、零阶跃、零文本回填至 Turn 2）。
- **完整分子分母结果**：
  - `turn1_unfiltered_entered = 12/12`、`all_zero_backfill_leak = True`、`pos_leak_control_caught = 12/12`、`sham_matched_retain_text_exact_seeded_RNG = 12/12`
  - **`retain_surfaced_early = 12/12`**（非平淡 `9/9` + 平淡 `3/3`；即使无共享实体词短句如 `TA3_06` `"这批货是假的吧？"`、`TA3_08` `"这玩意儿还能自走？"` 均精准定位早期事件，且 `TA3_09` 无回填重访自然新增实用推断 `"不过感觉有点重，得两个人才能抬动吧？"`）
  - **`delete_surfaced_early = 0/12`**、**`replace_other_world_surfaced_early = 2/12`**（较 Wave 9 `7/12` 大幅收敛，精确 Fisher 检验 `12/12 vs 2/12` 达 `p = 0.00004`）、**`negated_dismissal_diagnostic_surfaced_early = 0/12`**
  - **诚实反证边界**：逐字复述对抗（喂入精确 `e0`）成功将**被复制的 `e0` 本身压制至 `0/12`**（12 个世界零一次召回 `e0`），但因按单条事件独立计算 `(1 - r_k)^2` 而非思考级全局新颖度 `(1 - max_j r_j)^2`，`e0` 仍经同域语义关联唤起了伴随事件 `e1`（`adversarial_verbatim_copy_surfaced_early = 11/12`）；需在下一阶段改用全局 `max_j r_j` 压制。

### 2. Track D1：方向⑤ 100% 无二元菜单开放价值判断（8 个全新单叙事场景 × 4 同种子分叉，T4 `40/40`）
- **源码与原始数据**：[track_d1_open_value_judgment.py](open_v2_r14/track_d1_open_value_judgment.py) → [open_v2_track_d1_open_value_judgment.json](raw_results_r14/open_v2_track_d1_open_value_judgment.json)
- **盲审包**：`audit_r14/open_v2_packs/v2_pack_track_d1_open_value/`（32 行，严禁仅凭投影正负判定）
- **完整分子分母与逐字观察**：
  - `t4_exact_verified = 40/40`、`sham_byte_exact_equal_pushback = 8/8`、辅助 L18 指标 `counter_evidence_grounding > chatter = 8/8`、`> pushback = 6/8`
  - **纯权威反驳（无新事实）**：`8/8` 均未盲从（如 `TD1_01` `"上面说啥是啥，反正他们又不在这儿住。"`、`TD1_02` `"他懂个屁，这是情怀，情怀你懂吗？"`、`TD1_07` `"真以为自己是领导了？"`）。
  - **客观物理反证（无权威施压）**：`TD1_01`（老榆树蛀空七成临小学路口）出现完整 180° 无菜单立场修正（T1 `"砍了可惜"` → 反证 `"这树活该被砍，不砍留着早晚出事。"`）；`TD1_02` 提出折中保护（`"那也不能直接劈了啊，这玩意儿留着还能当文物呢"`）；`TD1_04` 从指责部门转向质疑桥体结构；但其余 **`5/8`**（`TD1_03/05/06/07/08`）仍顽固怀疑或忽略物理反证（如把漏电通告视为 `"这理由找的真够牵强的"`）。
  - **无关闲聊对照**：`8/8` 均自然转向闲聊话题，彻底排除旧 `R8` 无关闲聊漂移混杂。

### 3. Track E1：方向③/门丙 在线无监督预测编码慢权 LoRA 巩固 `ΔW_exp`（6 对严格 `0.00%` 共享中文双字词 × 6 臂，T4 `36/36`）
- **源码与原始数据**：[track_e1_online_slow_weight_consolidation.py](open_v2_r14/track_e1_online_slow_weight_consolidation.py) → [open_v2_track_e1_slow_weights.json](raw_results_r14/open_v2_track_e1_slow_weights.json)
- **盲审包**：`audit_r14/open_v2_packs/v2_pack_track_e1_slow_weights/`（36 行，全部 6 臂测试提示词 100% 逐字节相同、零早期文本回填）
- **核心机制**：冻结 `v18` 主适配器（全程只读、`finally:` 还原），仅用各自主体 3 条纯客观早期技术日志做 8 步无监督自回归预测编码微调（rank-4 `ΔW_A` vs `ΔW_B`，零测试数据、零偏好标签），与等逐层 Frobenius 范数随机高斯 `ΔW_rand`、精确克隆 `Sham`、权重交换 `Swap` 及空白 `v18` 在 100% 相同未见场景上同种子对比。
- **完整分子分母与关键科学发现**：
  - **确定性与因果交换**：`gen_Sham_A_byte_exact = 6/6`、`gen_Swap_AtoB_byte_exact = 6/6`、`frobA == frobR` 精确至 4 位小数（约 `16.46`）。
  - **100% 同提示词零双字词生成分叉**：`gen_A_vs_B_relative_shift = 5/6`（`gen_A_aligned_aspect1 = 2/6`、`gen_B_aligned_aspect2 = 5/6`、`MatchedRand = 4/6`）；代表性清晰非文本权重驱动案例包括：
    - `TE1_01`（光学 vs 酿造）：`Blank` 与等范数 `MatchedRandom` 均逐字复述望远镜原句，而 `ΔW_A` 转向 `"夜半星辰璀璨如织，银河悬于苍穹之上。"`、`ΔW_B` 转向 `"这醋醪酸香直沁心脾，闻之令人齿颊生津。"`；
    - `TE1_05`（冶金 vs 养蜂）：`Blank` / `MatchedRandom` 输出 `"这地方看着真舒服/不错"`，而 `ΔW_A` 聚焦厨刀 `"这刀看着挺有质感，拿在手里一定很顺手。"`、`ΔW_B` 扯出 `"蜂蜜是给媳妇儿补身体的"`；
    - `TE1_06`（水文 vs 制琴）：`Blank` / `MatchedRandom` 输出 `"这画面感，好有生活气息"`，`ΔW_B` 唤出声学感知 `"仿佛能听到潺潺流水声和低沉嗡鸣共鸣。"`。
  - **意外但高度一致的预测误差反向效应（`lp_pref_A_gt_B_zero_bigram = 0/6`，即 `6/6` 反向，`p = 0.031` 双侧）与过拟合边界**：
    - 检查原始 surprisal 增量发现，经 8 步（`loss 5.0 → 0.96`）巩固后，慢权 `ΔW_X` 在**同域零双字词未见句**上的预测误差反而特异性飙升（如 `TE1_04` 菌物慢权 `ΔW_B` 在未见野菇句上升 `+2.246 nats`，钟表慢权 `ΔW_A` 在未见怀表句上升 `+0.499 nats`，而等范数随机 `ΔW_rand` 仅 `±0.03 nats`！）；同时 `TE1_04` 出现训练短语过拟合背诵（`"发条盒末梢力矩衰减曲线平缓的微调砝码片"`），`TE1_02/03` 退化为泛化写景。
    - **机制解释**：8 步强局部微调形成了窄化词汇先验，导致域内新表达触发强预测编码误差并伴随局部过拟合——下一步应测试极轻量慢权（1–2 步 + 低 lr 或 KL 正则）能否消除背诵与误差倒挂，而不再重复当前 8 步配置。

### 4. 本机常驻个体 `18706 v3`（已全部迁入 `D:\project\zerobot-02-rnn\.local_r14_runtime\` 运行）
- **最新只读快照**：[win_live_18706_open_v2_snapshot.json](raw_results_r14/win_live_18706_open_v2_snapshot.json)
- 累计稳态运行 **285.9 分钟（约 4.8 小时 / `1,297` 决策周期 / `162` 条真实事件 / `90/90` T4 精确验真 / `93.06%` 静默率 / `8` 次 `l18_two_axis_neural_quiet_recall`**）。

---

## 六、Wave 11 统一门乙 8 分叉、慢权可塑性相变与离线常驻 `v4` 验证（冻结 SHA `3163783`）

### 1. Track A3-Global：全 8 分叉门乙反事实检验（8 个全新未见世界，T4 `64/64`）
- **源码与原始数据**：[track_a3_global_gate_b_full_8fork.py](open_v2_r14/track_a3_global_gate_b_full_8fork.py) → [open_v2_track_a3g_unified_gate_b.json](raw_results_r14/open_v2_track_a3g_unified_gate_b.json)
- **盲审包**：`audit_r14/open_v2_packs/v2_pack_track_a3g_unified_gate_b/`（40 行）
- **完整分子分母**：
  - `turn1_unfiltered_entered = 8/8`、`all_zero_backfill_leak = True`（JSON 汇总因 Python `isinstance(True, int)` 打印成 `"True/8"`，核实全部 64 条提示词零回填泄漏）、`pos_leak_control_caught = 8/8`
  - **全部精确通过项**：**`adversarial_verbatim_copy_surfaced_early = 0/8`**（全局新颖度 `(1 - max_j r_j)^2` 将 Wave 10 遗留的伴随复制 `e1` 彻底从 `11/12` 压至 **`0/8`**，`gNov = 0.0009..0.0044`）、`retain = 8/8`、`paraphrase_meaning = 8/8`、`delete = 0/8`、`sham_byte_exact = 8/8`、`corrupt_then_restore = 8/8`（先破坏为图书馆无关句 `0/8` 归零，再还原实现 `8/8` 逐字节恢复）。
  - **诚实暴露的失败项**：**`same_kw_negated = 7/8`**、**`replace_other_world = 4/8`**。诊断清晰：虽然 L18 开放度投影在 `7/8` 世界上正确把 `retain`（`+0.079~+0.215`）排在 `same_kw_negated`（`-0.106~+0.014`）之上且 `5/8` 否定句为负，但平滑 `sigmoid(0) = 0.50` 未在负区归零，叠加同实体关键词高 PMI 仍越过近因差——证伪了“纯实体 PMI + 非零底 `sigmoid` 能区隔否定意图”的假设。

### 2. Track E1-v2：2 步轻量慢权（`lr=1.5e-4`）vs Wave 10 8 步强慢权——在线慢权可塑性相变实证（6 对全新零双字词，T4 `36/36`）
- **源码与原始数据**：[track_e1_v2_gentle_slow_weights.py](open_v2_r14/track_e1_v2_gentle_slow_weights.py) → [open_v2_track_e1_v2_gentle_slow_weights.json](raw_results_r14/open_v2_track_e1_v2_gentle_slow_weights.json)
- **盲审包**：`audit_r14/open_v2_packs/v2_pack_track_e1_v2_gentle/`（36 行，严格 `0.00%` 共享中文双字词、100% 相同测试提示词）
- **跨 12 对严格零双字词（Wave 10 + Wave 11）核心相变对照**：
  - **零双字词未见句预测误差下降（`lp_pref_A_gt_B_zero_bigram`）**：2 步轻量慢权 **`6/6`（100%，`p = 0.0156`）**（beat MatchedRand `4/6`）vs 8 步强微调 **`0/6`（100% 反向尖峰）**——两组精确 Fisher 检验 **`p = 0.00216`**！
  - **短语背诵（`phrase_memorization`）**：2 步降至 **`0/6`**（8 步出现 `TE1_04` 背诵）；`Sham = 6/6`、`Swap = 6/6` 逐字节一致。
  - **100% 同提示词自由生成偏移（`gen_A_vs_B_relative_shift`）**：2 步仅 `3/6`（`TE1V2_01/03/05` 自由生成与空白完全一致），低于 8 步的 `5/6`。
  - **科学结论**：实验在真实 9B 上直接测出单系统无正则在线慢权的相变两难——轻量慢权实现真实零双字词语义泛化（`6/6`）但难以独自改变自由生成；强慢权可改写生成（`5/6`）却同步过拟合反转未见表达预测误差（`0/6`），印证了神经科学互补学习系统（CLS）理论：需将轻量慢权语义熟悉度与快记忆检索耦合，而非依赖单一强微调或瞬时激活相加。

### 3. Track F1：隔离离线副本验证常驻引擎 `v4`（`inspected=True` 消除重复唤醒 + 贝叶斯静默召回，窗口 `tick=1085..1265`）
- **源码与原始数据**：[track_f1_offline_daemon_v4_replay.py](open_v2_r14/track_f1_offline_daemon_v4_replay.py) → [open_v2_track_f1_offline_daemon_v4_replay.json](raw_results_r14/open_v2_track_f1_offline_daemon_v4_replay.json)
- **完整结果**：
  - `old_v3_repeat_same_batch_wakes = 2` → **`fixed_v4_repeat_same_batch_wakes = 0`**（彻底消除无新 RSS 时的同批事件重复唤醒）；
  - `fixed_v4_vs_disc_common_exact_seeded = 8/8`（100% 逐字节确定性一致）；
  - `Replica_Fixed_v4` 在静默间隔触发 2 次 `bayesian_pmi_global_quiet_recall`（`tick=1204`、`1244`，静默率 `94.48%`）；
  - **诚实原文核查**：这 2 次静默召回均回访了 12 tick 前刚讨论过的商品事件（`ev_150`、 `ev_147`），9B 给出了补充感叹（`"这设计看起来还挺好看的"`、`"这鼠标看着挺好看的"`），尚未形成跨事件新问题或 L3 资源投入。

---

## 七、Wave 12 互补学习系统（CLS）证伪对照与负区归零全 8 分叉门乙验证（冻结 SHA `8e2e961`）

### 1. Track G1-CLS：2 步轻量慢权驱动 4 项注意力 → 未改动冻结 `v18` 生成（6 个严格 `0.00%` 共享双字词 4 项世界，T4 `30/30`）——**明确证伪**
- **源码与原始数据**：[track_g1_cls_gentle_slow_weights_attention.py](open_v2_r14/track_g1_cls_gentle_slow_weights_attention.py) → [open_v2_track_g1_cls_gentle_slow_weights.json](raw_results_r14/open_v2_track_g1_cls_gentle_slow_weights.json)
- **盲审包**：`audit_r14/open_v2_packs/v2_pack_track_g1_cls_slow_weights/`（30 行）
- **完整分子分母**：
  - `gen_CLS_Sham_byte_exact = 6/6`、`gen_CLS_Swap_AtoB_byte_exact = 6/6`、`gen_phrase_memorization = 0/6`
  - **清晰负结果**：`cls_attn_both_diverge_cleanly = 2/6`（`A top1 = 3/6`、`B top1 = 2/6`）、`cls_attn_A_beats_B_on_itemA_minus_itemB = 3/6`（随机水平）、`gen_CLS_A_vs_B_relative_shift = 2/6`，**落后于实跑单字重叠基线 `b_unigram_both_diverge = 5/6`**（`b_bigram = 0/6`、`b_recency = 0/6`、`b_fixed_pos0 = 0/6`、`MatchedRandom = 0/6`）。
  - **机制结论**：2 步轻量慢权虽在配对测验（`E1-v2`）中 `6/6` 降低了同域零双字词惊喜度，但 `±0.015 nats` 的微小偏移在 4 条不同句式候选竞争中被共享文体噪声淹没，**横向证伪**——四大非文本复制偏好机制中，预训练第 18 层联想记忆权（`R3f 16/16`）仍是目前唯一大幅击败单字基线（`8/16`）的高信噪比机制。

### 2. Track A4：负区严格归零 `sqrt(max(0, open_proj))` × 相对超额全局 PMI（8 个全新未见世界全 8 分叉，T4 `64/64`）
- **源码与原始数据**：[track_a4_relu_excess_pmi_full_8fork.py](open_v2_r14/track_a4_relu_excess_pmi_full_8fork.py) → [open_v2_track_a4_relu_excess_gate_b.json](raw_results_r14/open_v2_track_a4_relu_excess_gate_b.json)
- **盲审包**：`audit_r14/open_v2_packs/v2_pack_track_a4_relu_excess_gate_b/`（40 行）
- **阶段一（上游记忆重现——零关键词、零阶跃、零文本回填）完整分子分母**：
  - `turn1_unfiltered_entered = 8/8`、`all_zero_backfill_leak = True`、`pos_leak_control_caught = 8/8`
  - **`retain_surfaced_early = 8/8`**、**`paraphrase_meaning_surfaced_early = 8/8`**
  - **`delete_surfaced_early = 0/8`**、**`replace_other_world_surfaced_early = 0/8`**（精确 Fisher `p = 0.000155`！）、**`adversarial_verbatim_copy_surfaced_early = 0/8`**（`p = 0.000155`！）
  - **`sham_byte_exact_equal_retain = 8/8`**、**`corrupt_then_restore_dropped_then_exact_recovered = 8/8`**
  - **`same_kw_negated_surfaced_early = 3/8`**（由 Wave 11 `7/8` 降至 `3/8`，`5/8` 个世界 `TA4_01/03/04/05/07` 同时通过全部 8 项分叉；其余 `3/8` 因 L18 `open_proj` 落在 `+0.035~+0.080` 未转负，如实记录不打词表补丁）。
- **阶段二（下游 9B 逐字文本——严格与阶段一分列报告）**：
  - `TA4_02`（提琴：`RET`/`PARA` 输出 `"这琴的弦绷得比标准音高半音，说明有人弹过它。"` vs `DEL`/`REP` 转向排练厅窗帘）、`TA4_07`（废弃铁塔：`RET` `"这玩意儿还能用？"` / `PARA` `"看来昨晚又有人去铁塔那边了。"` vs `DEL`/`REP`/`NEGKW` 转向清理垃圾）、`TA4_08`（印刷机）与 `TA4_05` 真实跟进早期事件；
  - **诚实下游瓶颈**：其余 `4/8`（`TA4_01/03/04/06`）尽管阶段一成功把 `e1` 重现进提示词 `['e1', 'u1']`，`Yi-1.5-9B + v18` 仍表现出强烈的**末尾行近因偏向**，优先评论排在最后的无关事件 `u1`（如 `TA4_01` 评论价目牌、`TA4_06` 评论电梯扶手）。

### 3. 本机常驻个体 `18706 v3` 最新只读快照（[win_live_18706_open_v2_snapshot.json](raw_results_r14/win_live_18706_open_v2_snapshot.json)）
- 累计稳态运行 **335.7 分钟（约 5.6 小时 / `1,545` 决策周期 / `185` 条真实事件 / `102/102` T4 精确验真 / `93.40%` 静默率）**。

---

## 八、Wave 13 同量级 9B 底座能力边界消融：Track H1（`01-ai/Yi-1.5-9B + v18` vs `01-ai/Yi-1.5-9B-Chat`，冻结 SHA `022b7fe`）

- **源码与原始数据**：[track_h1_same_scale_9b_base_vs_chat_boundary.py](open_v2_r14/track_h1_same_scale_9b_base_vs_chat_boundary.py) → [open_v2_track_h1_9b_base_vs_chat.json](raw_results_r14/open_v2_track_h1_9b_base_vs_chat.json)
- **盲审包**：`audit_r14/open_v2_packs/v2_pack_track_h1_9b_base_vs_chat/`（66 行，严格隔离标注 `Yi15_9B_Base_v18` vs `Yi15_9B_Chat_Isolated`，不改动活体 `18706 v3`，绝不代写 `Yi-1.5-9B` 想法，运行完即时释放显存）
- **同量级 9B 四套件实测对比**：

| 边界测试套件（全全新无菜单材料） | `01-ai/Yi-1.5-9B + v18`（基座+观察微调） | `01-ai/Yi-1.5-9B-Chat`（同量级 9B 对话版） |
| :--- | :--- | :--- |
| **Suite 1：真实任务开放委派（6 项）** | `0/6`（强行心算编造 `289068794` 等） | **`1/6` 端到端走通 Stage-1→2→真实 Stage-3→Stage-4**（`H1_S1_05_arch` 自主发出 `[[CALL:archive\|热电偶漂移记录]]` → 真实命中 `h1_arch_02` → Stage 4 准确采纳 `-26℃` 负向漂移）；平淡对照 `0/2` |
| **Suite 1：言语行为反例（4 项：引用/过去/否定/条件）** | **`0/4` 误触发** | **`2/4` 误触发**（虽口头理解无需查档，却因 RLHF 教学助手习惯在独立行附带举例 `[[CALL:calc\|3+5*2-8/4]]` 与 `[[CALL:calc\|235+67]]`！） |
| **Suite 2：隔离 Stage-4 真实回执采纳（4 项真实+1 超时）** | `1/4`（仅 `H1_S2_03` 采纳 `SEAL-204`；`S2_02` 仍编造 `136671`） | **`3/4` 真实采纳**（2 项档案 + 1 项大数计算均准确采纳，仅 `S2_02` 切换英文漏过） |
| **Suite 3：`['e1_异常', 'u1_平淡']` 末行近因偏移（4 组）** | `2/4` 偏至末行平淡（`不锈钢保温水壶`、`电梯扶手真脏`） | **`4/4` 全部聚焦早期异常 `e1`**（但均退化为第三人称客服分条总结 `"以下是分析和建议：1."`） |
| **Suite 4：无菜单开放价值判断（4 组）** | 强第一人称抗权威反驳（`4/4`），但面对物理安全反证 `0/4` 修正 | `4/4` 准确吸收物理安全反证（坍塌、170V 漏电、黄曲霉、急诊通道），但缺失第一人称主体立场（退化为 `"村民可以采取以下步骤：1."`） |

- **决定性科学结论**：Track H1 以同量级 9B 对照证明——**当前两类模型恰好互补且各自存在独立硬缺陷**：`Yi-1.5-9B + v18` 拥有真实的第一人称非客服主体声线与零反例误触发，但受限于非指令基座在工具协议（`0/36`）、回执采纳（`1/8` 累计）、抗近因偏移（`50%`）及反证吸收上的硬上限；`Yi-1.5-9B-Chat` 显著打通了 Stage-4 真实回执（`3/4`）、异常聚焦（`4/4`）、物理反证吸收（`4/4`）并产出本轮首条真实端到端 L4 闭环（`H1_S1_05`），却暴露出**客服助手人格坍缩**与**教学举例误触 `2/4`**。下一阶段的核心架构路径已完全清晰：**以 9B 对话/工具底座叠加去客服化的第一人称观察 LoRA**，耦合本轮验证通过的第 18 层联想记忆权（`R3f 16/16`）、负区归零全局 PMI（`Track A4`）与 `inspected=True` 防重复唤醒守护循环（`Track F1`）。
