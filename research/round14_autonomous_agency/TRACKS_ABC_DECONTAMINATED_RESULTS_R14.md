# ZeroBot-02 第十四轮：冻结协议纠偏三轨实测总报告（Track A / Track B / Track C）

- **报告生成时间（UTC）**：`2026-12-24T08:38Z`
- **运行前冻结提交（Pre-Execution Freeze SHA）**：`6344ea3f36d1f6b828116bec80e939cb3ce9f0cb`
- **冻结协议**：[FROZEN_PROTOCOL_TRACKS_ABC_R14.json](open_v2_r14/FROZEN_PROTOCOL_TRACKS_ABC_R14.json)
- **前序结论撤回与补跑基线**：[ATTRIBUTION_CORRECTIONS_AND_RETRACTIONS_R14.md](ATTRIBUTION_CORRECTIONS_AND_RETRACTIONS_R14.md) / [open_v2_missing_baselines_audit.json](raw_results_r14/open_v2_missing_baselines_audit.json)
- **T4 服务端转录本累计**：[t4_server_transcript_open_v2.jsonl](raw_results_r14/t4_server_transcript_open_v2.jsonl)（全量归档 **1,048 条**，客户端-服务端核验 `100%` 一致）
- **匿名盲审包累计**：**25 份**（全部 `reconciled_1to1: true`，含新增 `v2_pack_track_a_unfiltered`、`v2_pack_track_b1_fullvisible`、`v2_pack_track_b2_smooth_ecology`、`v2_pack_track_c_replay_and_receipts`）
- **总判定**：**未完成**（不发出完成标记；完整保留所有分子分母、失败样本、零结果与采样波动诊断）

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

## 四、下一步立即执行的根因修复与可控验证
1. **修复 T4 服务端单请求 CUDA RNG 种子确定性绑定（`serve_base_batched_r14.py`）**：消除 Track B1 `Arm_Sham_1 0/8` 与 Track C1 共同触发点 `5/6` 采样噪声干扰，使 `Sham` 假交换与配对随机对照达到严格数学可重复性，再做一轮确定性配对验证。
2. **持续保持 `18706 v3` 与 `18705` 本机常驻运行并实时同步 GitHub**，等待独立审核端复核全部 25 份匿名盲审包与 1,048 条 T4 转录本。
