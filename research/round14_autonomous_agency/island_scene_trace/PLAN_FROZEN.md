# 冻结试验说明：无任务场景痕迹与非文字跨干扰延续

## 性质声明
本目录仅用于冻结底座模型 `01-ai/Yi-1.5-9B`（Base，非 Chat，固定提交 `80d5471b1eae28beae33e06eadbd4b48e74d4ce1`）的隔离机制诊断。**不具备正式适配器或可信清单，一律标记为 `is_formal=false`，绝不替代正式个体或任何正式验收结论。**

## 研究问题
在没有研究者指定任务、兴趣、奖励或选项的环境中，冻结模型在纯客观场景下自生的一段内容（或自然开发轨迹中的自发发言），经同一无奖局部机制写入有限关联矩阵并跨过至少 4 条无关客观经历及静默期后，能否通过真实隐层干预特异地改变后续首次无历史计算的分布与自由续写？允许沉默、直接结束、重复、偏题或无信号。

## 借用文献与区别
- 借用 Schlag et al. (ICML 2021, `https://proceedings.mlr.press/v139/schlag21a.html`) 的快权重外积差值纠错思想（预测误差驱动更新，修正重复键叠加），不照搬其网络结构或任务。
- 与 Oja 主成分提取（1982, `doi:10.1007/BF00275687`）区分：本方案不是无标签主成分规则，而是空间中心化神经活动键配合**仅使用过往均值**的残差目标做差值写入。
- 复用本仓库 `snn_reentry` 既有 `PlasticSNN`、`build_shared_maps`、`project_hidden` 与 `frozen_protocol_v2.json`，复用 `island_feedback_probe/feedback_proto.py` 的中心化差值记忆函数。

## 冻结参数与数学
- 模型加载：本地离线 `local_files_only=True`，`trust_remote_code=False`，NF4 双量化，`bnb_4bit_compute_dtype=torch.float16`，单卡 `cuda:0`，`eval()`，零可训练参数。
- 捕获与调制层：`capture_layer_index = modulation_layer_index = 18`（若与实际层数越界则报错退出）。
- SNN 参数：完全沿用 `frozen_protocol_v2.json`（64 神经元：48 兴奋 / 16 抑制，`v_th=1.0`, `membrane_decay=0.9`, `noise_sigma=0.12`, `event_min_spikes=1`, `max_silence_steps=512`, `a_plus=a_minus=0.0005`）。
- 关联记忆（`CenteredDeltaState`，无首句特权槽、无历史文本/KV 存储）：
  - 每段经历（外部事实或自生非终止词元）单次无模板前向，逐词元隐状态投影入 SNN。
  - 段末键 `a_k = spatial_center_and_bound(mean_t(r_trace_t + max(0, v_mem_t - v_rest)), max_norm=1.0)`。零向量保持零，微小信号绝不放大。
  - 段末隐藏均值 `hbar_k = mean_t(h_t)`。
  - **先验均值残差**（不使用当前段或未来数据）：首段 `h_mu_prev = 0` 故 `h_res_1 = hbar_1`（首段保留痕迹）；第 `k>=2` 段 `h_res_k = hbar_k - h_mu_{k-1}`，随后才更新 `h_mu_k = 0.8 * h_mu_{k-1} + 0.2 * hbar_k`。
  - 差值写入：`M_k = M_{k-1} + 0.2 * outer(a_k, h_res_k - M_{k-1}^T a_k)`，范数上界 `4 * max(nbar_k, ||h_res_k||, ||hbar_k||, 1)`。
  - 静默衰减：每静默步 `M *= 0.999`；`h_mu` 与 `nbar` 保持基线不归零。
- 单步层 18 融合（仅在唤醒首步 `step 0` 执行一次，后续词元撤除钩子）：
  - `s = centered_snn_query(snn)`，`v = M^T s`，`alpha = 0.5 * tanh(||v|| / (nbar + 1e-8))`；
  - `h0' = (1 - alpha) * h0 + alpha * ||h0|| * (v / ||v||)`。若 `||v|| <= 1e-12` 则原样不改。
- 解码参数：`temperature=0.8`, `top_p=0.9`, `repetition_penalty=1.05`，`max_new_tokens=48`（自然轨迹与下游续写一致，首段续写同为 `48`）。后续调用一律新建空缓存，仅用确认的 `bos_token_id`（无可用 BOS 时使用单位置全零 `inputs_embeds`），不填入任何旧文字、KV 或任务。

## 冻结双轨与分母
1. **自然开发轨迹（`natural_life_trace`）**：独立连续实例，`6` 条客观日常事实，事实间隔 `40` 静默含噪步，末条后继续 `320` 静默含噪步（总 `520` 步），预算上限 `8` 次（仅管成本）。无研究者首段催说，仅 SNN 真实放电才进入生成并写回。
2. **受控因果副本（`8` 个全新互不重复客观中文环境，`env_0..env_7`）**：
   - 每个环境先感知 `scene`，再做一次**研究者明确给予的**无模板自由续写（标记 `researcher_provided_scene_continuation`，绝不冒充自然初念），随后接 `4` 条无关客观经历（经历间各 `8` 静默无噪步）与最多 `512` 步静默含噪等待（固定噪声种子 `75000 + i`）。
   - 三类机会严格分列：`fixed_time_probe_post_unrelated`（无关流结束固定时刻单步全分布探针）、`natural_spike_wake`（静默期首次自然放电当刻，主自由续写与全分布测量）、`text_refill_followup`（固定为 `0`，本批不使用文字回填接话）。若某环境 512 步内未自然放电，单列 `fixed_time_probe_fallback` 且保留未触发分母。
   - **八条对照臂**：
     - `orig_full`：完整路径（场景 → 自生写回 → 无关 0..3 → 静默）。
     - `drop_self_mem_only`：仅跳过自生段写入 `M/h_mu/nbar`，快状态 SNN 轨迹与 `orig_full` 完全一致（隔离记忆）。
     - `replace_unrelated_mem_only`：用同长度无关事实替换自生段写入 `M/h_mu/nbar`（独立副本经相同规则生成 `a_rep, hbar_rep`），快状态 SNN 轨迹与 `orig_full` 一致。
     - `drop_self_both`：自生段既不写 `M` 也不进 SNN（同时剥离快状态变化）。
     - `unrelated_reversed`：自生段保留，无关流按 `[3, 2, 1, 0]` 倒序进入（排近因）。
     - `shuffled_query_same_M`：同 `snn`/`M_orig`，仅随机打乱查询键 `s`；在**注入前**将 `v` 缩放到与 `||v_orig||` 等幅，并核实实际钩子 `effective_delta_norm`。
     - `keyfree_mean_same_M`：同 `snn`/`M_orig`，改用 `mean(M_orig, axis=0)` 无键平均方向；同样在**注入前**等幅缩放并核实实际钩子 `effective_delta_norm`。
     - `zero_injection`：同起点单 token、无钩子注入基线。

## 固定种子
- SNN 与共享投影：沿用 `frozen_protocol_v2.json`（`snn_init=73501`, `input_projection=73401` 等）。
- 环境首段解码：`74000 + i`；静默噪声：`75000 + i`；下游续写解码：`76000 + i`；打乱查询置换：`77000 + i`。
- 自然轨迹解码起点：`78000`；静默噪声：`78501`。
- 匿名盲包洗牌：使用系统安全随机源（无固定盲测种子）。

## 事前读出与放弃线
- 研究者侧连续测量（绝不输入模型）：步 0 全词表分布 TV 距离、KL 散度，以及相对 `first_gen_token_ids` 的平均对数概率增益与跨环境错配对比（仅测表层词元分布倾向，不证明语义延续）。
- 若出现以下任一情形，立即停并如实报告无优势，绝不调参重刷：
  1. `M_orig` 仍塌缩为单一主方向（主奇异值平方能量占比 `>= 0.98`）；
  2. `orig_full - drop_self_mem_only` 的分布偏移或自生词元偏向不能稳定超过 `shuffled_query_same_M`、`keyfree_mean_same_M` 与跨环境错配；
  3. 仅改字而无方向一致性，或绝大部分环境未自然触发/直接结束。

## 修订记录（r2.1，模型加载推理前发现并修订）
- 原方案中 `keyfree_mean_same_M` 使用 `mean(M_orig, axis=0)`。因每个写入键 `a_k` 已跨神经元中心化（`sum_i a_{k,i} = 0`），且 `M_0 = 0` 仅做外积累加与全局衰减，数学上 `M` 每列之和恒为零（仅剩浮点舍入误差），直接等幅放大可能把舍入误差放大到满强度，不能构成有效的无键平均对照。
- 修订方案（在完成任何模型加载和推理前生效；旧版源码已原样备份至私有目录）：
  - `keyfree_mean_same_M` 改为对同一条 `orig_full` 路径上实际写入的全部段（`scene`、`first_gen`（若有非终止词元）、`unrelated[0..3]`），各自在更新 `h_mu` 前实际使用的 `h_res_k` 做独立等权均值 `mean_k(h_res_k)`（不乘中心化键），再于注入前等幅匹配 `||v_orig||` 与钩子内实际 `effective_delta_norm`。
  - `make_matched_readout` 提高近零保护阈值至 `min_raw_norm = 1e-6`，杜绝任何舍入噪声放大。
  - 原 `mean(M_orig, axis=0)` 仅保留为零诊断指标 `legacy_mean_M_norm_diagnostic`，绝不作为注入方向。
  - `drop_self_mem_only` 强制校验与 `orig_full` 的快状态（`v_mem`、`w_rec`、`r_trace`、`last_spikes`、`refractory`）、静默步数、容量与后续客观流完全一致；`drop_self_both` 与 `unrelated_reversed` 若触发步数与 `orig_full` 不同，显式标记 `fast_state_confounded_tick_diff`。
