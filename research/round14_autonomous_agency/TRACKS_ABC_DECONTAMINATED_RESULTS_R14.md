# ZeroBot-02 第十四轮：冻结协议纠偏三轨与 Wave 9 实测总报告（Track A/A2 / Track B/B1-v2/B2 / Track C/C1-v2）

- **报告更新时间（UTC）**：`2026-12-24T09:07Z`
- **Wave 8 执行前冻结提交**：`6344ea3f36d1f6b828116bec80e939cb3ce9f0cb`（协议 [FROZEN_PROTOCOL_TRACKS_ABC_R14.json](open_v2_r14/FROZEN_PROTOCOL_TRACKS_ABC_R14.json)）
- **Wave 9 执行前冻结提交**：`1fd30be29a742ca5513ecd2563153b18d9204995`（C1-v2 安全算术字符串解析修复：`619897f006e1521b4ef29ed2a88ed62849d951fd`；协议 [FROZEN_PROTOCOL_WAVE9_R14.json](open_v2_r14/FROZEN_PROTOCOL_WAVE9_R14.json)）
- **前序结论撤回与补跑基线**：[ATTRIBUTION_CORRECTIONS_AND_RETRACTIONS_R14.md](ATTRIBUTION_CORRECTIONS_AND_RETRACTIONS_R14.md) / [open_v2_missing_baselines_audit.json](raw_results_r14/open_v2_missing_baselines_audit.json)
- **T4 服务端转录本累计**：[t4_server_transcript_open_v2.jsonl](raw_results_r14/t4_server_transcript_open_v2.jsonl)（全量归档 **1,222 条**，客户端-服务端独立 SHA-256 核验 `76/76` 一致）
- **匿名盲审包累计**：**27 份**（全部 `reconciled_1to1: true`，含 Wave 9 新增 `v2_pack_track_a2_wundt` 48 行、`v2_pack_track_b1_v2_multilayer` 64 行）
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

## 五、下一步广度探索方向（拒绝在已反证方向上继续调参）
1. **停止对 `4*c*(1-c)` Wundt 线性斜率与单/多层激活相加 `alpha` 进行循环调参**；
2. **探索两条本质不同的跨领域替代路线**：
   - **路线甲（高阶平滑阈值型新颖-相关核 + 联想扩散对比）**：检验在 `c -> 0` 处高阶归零（如 `c^3*(1-c)`，零硬阈值、零词表）是否能在全新未见世界上同时压制逐字复述（`0/N`）与他域替换噪声（`replace_other_world << retain`）；
   - **路线乙（底座模型能力边界核查）**：在授权范围内核查 Colab 可用开源 7B–9B 指令/推理底座（如 `Qwen2.5-7B-Instruct` 等，仅作对比实验、绝不代写 `Yi-1.5-9B` 的想法），直接检验 `0/30` 结构化委派与 `0/4` 真实回执采纳究竟是开放式无菜单范式的根本障碍，还是 `Yi-1.5-9B` 基座本身的特定能力瓶颈！
