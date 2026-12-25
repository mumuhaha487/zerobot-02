# Wave 18 冻结实验计划：静默后慢变量隔离交叉与反事实检验

- 运行号：`wave18_transfer_20261225T050024Z`
- 基线分支与提交：`round13-experience-choice` @ `5f7d01ac9d4f2d7a30a34772c230099e56548576`
- 性质：离线 Windows CPU 非语义机制反证诊断（冻结随机小模型 `ToyCausalLM` + v2 原型配置），不是语言模型，不是 Yi-1.5-9B NF4 + v18，不计入正式个体证据或四门（仍为 0/4）。
- 原则：本计划在运行任何实验代码前冻结；所有参数、种子、分母、对照和放弃线固定，不看结果调参；若发现实现错误，另存带原因修订版本，不覆盖原始归档。

## 一、原问题与文献边界

问题：在没有任何研究者指定兴趣、任务、选项、奖励或历史回填的条件下，冻结模型自由采样的两段输出跨过 32 个相同无关输入及 512 步零输入静默演化后，是否仍能通过局部慢变量（内在易激性阈值偏移 `θ` 或局部预测循环权重 `W`）特异地改变后续新放电群及同一冻结模型的下一次计算？

文献启发（仅借用机制思路，不复制代码、不重跑文献任务、不声称方程相同）：

- Pang & Fairhall (2019), `doi:10.7554/eLife.44324`：活动依赖的内在易激性调节作为无内容门控思路。与本实验差异：此处为离散 LIF 阈值偏移 `θ`、每步去均值且硬限 L2 范数，无连续电导动力学或任务目标稳态。
- Asabuki & Clopath (2025), `doi:10.7554/eLife.95243`：局部预测可塑性思路。与本实验差异：此处为单室离散 LIF 循环预测误差 `s_i - pred_i` 乘以前一拍突触前迹 `pre_trace_j`，无树突-胞体双室结构，仅保留 Dale 符号列裁剪与零对角线，无睡眠重放阶段。
- `doi:10.1371/journal.pcbi.1007936`：无持续放电的静默记忆及外部无关探测思路。与本实验差异：此处以固定随机无内容高斯噪声做共同随机数触发探测，且以单 token 前向钩子做同路径观测，不作为自主回访证据。

## 二、复用基座、固定参数与种子

复用只读组件：`snn_reentry/config/frozen_protocol_v2.json`、`reentry/{snn,mapping,sampling,protocol}.py`、`wave17_feedback_transfer/run_wave17.py` 中的 `ToyCausalLM`（运行全程使用 `python -B` 禁止改动旧目录，单线程 `torch.set_num_threads(1)`）。

- 模型：`ToyCausalLM(seed=910000)`，词表 128，隐藏维 64，2 层，4 头，FFN 128，`float32`，全部参数冻结（`requires_grad=False`, `eval()`），捕获与调制层均为 `layer_index = 1`。所有 24 个场景共享同一随机冻结模型与同一 `SharedMaps` / 初始 `W_init`，场景之间仅变化中性前缀、无关序列、采样种子和探测噪声种子。
- 固定协议数值（来自 `frozen_protocol_v2.json`）：`n_exc=48, n_inh=16 (n_neurons=64), n_input_features=16, input_gain=0.6, v_rest=0.0, v_reset=0.0, v_th=1.0, membrane_decay=0.9, refractory_steps=1, input_weight_scale=0.25, w_init_scale=0.03, w_max=0.15, trace_decay=0.95, r_trace_decay=0.95, event_min_spikes=1, max_silence_steps=512, noise_sigma=0.12, branch_rank=4, branch_gamma=0.05`（读出上界 `BOUND = gamma * sqrt(rank) = 0.10`）。
- 场景与随机种子（与 Wave 17 r1/r2 区间完全不重叠）：
  - `N_SCENES = 24`（`s = 0..23`）
  - 中性前缀长度 `SCENE_LEN = 8`，种子 `980000 + s`（token ∈ `[2, 127]`，非 BOS=0/STOP=1）
  - 无关输入长度 `UNRELATED_LEN = 32`，种子 `981000 + s`（每步按递增因果前缀重算隐藏层，无旧 KV）
  - A / B 首段自由采样种子：`81001 + 2*s` / `81002 + 2*s`，`N_GEN = 12`，`STOP_ID = 1`，复用协议 `temperature=0.8, top_p=0.9, repetition_penalty=1.05`（A/B 为研究者标签，模型不可见）
  - 隔离探测独立噪声种子：`N_NOISE = 8` 条/场景，种子 `982000 + s*100 + k`（`k = 0..7`），每条生成 `(512 + 7) × 64` 零均值 `sigma = 0.12` 高斯噪声，组内 10 个实验臂共享同一噪声流（共同随机数）
  - 正交假方向矩阵 `B_in_orth` 种子：`983001`
  - 最小单 token 观测探针：`OBS_TOKEN = 7`（非 BOS=0，无历史、无提示、无模板）

## 三、阶段设计与冻结方程

### 阶段 1：自由两段采样 → 32 个相同无关输入 → 512 步零输入零噪声自然演化

每时间步对所有内容执行**完全同一学习律**，不保护首段，无旧 KV 缓存。仅允许两类本地慢变量（A、B 起点完全相同）：

1. **去均值限范数阈值偏移 `θ ∈ R^64`**（初始 `0`）：
   - 有效阈值：`v_th_eff_i = v_th + θ_i`
   - 参数：`theta_decay = 0.999`、`eta_theta = 0.05`、`theta_max = 0.25`
   - 当 `plastic=True`，在当拍脉冲 `s_t ∈ {0,1}^64` 产生后：
     `θ_tilde = 0.999 * θ + 0.05 * s_t`；`θ_c = θ_tilde - mean(θ_tilde)`；若 `||θ_c||_2 > 0.25`，则缩放至 L2 范数 `0.25`。
   - 明确不把“零均值”当作“总放电率相同”：非线性阈值下零均值 `θ` 仍可改变总放电次数与时机。
2. **有界有符号循环权 `W ∈ R^{64×64}` 的局部预测更新**（初始与 `PlasticSNN` 相同）：
   - 参数：`eta_w = 0.005`、`beta_pred = 4.0`、`pred_threshold = 1.0`（同 `v_th`）、`w_max = 0.15`
   - 取当拍更新前的突触前迹 `p = pre_trace_prev`。
   - 局部预测概率：`pred_i = sigmoid(clip(4.0 * ((W @ p)_i - 1.0), -20, 20))`。
   - 当 `plastic=True`：`dW_ij = 0.005 * (s_i - pred_i) * p_j`，然后执行原有 Dale 列符号裁剪（`j < 48` 限 `[0, 0.15]`，`j >= 48` 限 `[-0.15, 0]`，对角线置 0）。
   - 该尺度基于先验量级选定：在 `p = 0` 时基准 `pred ≈ 0.018`（避免静默期权重整体坍缩到 0），单次意外脉冲带来的更新约 `0.005`，约占 `w_init_scale=0.03` 的 16%，不至于瞬间饱和到 `0.15`。

快变量：`v_mem, refractory, last_spikes, pre_trace, post_trace, r_trace`。`no_learning` 分支全程 `plastic=False`。记录 `after_first`、`after_unrelated`、`after_silence512` 三个节点上的 `||W_A - W_B||_F`、`||θ_A - θ_B||_2`、所有快变量残余、以及 512 步零输入零噪声自然演化期间每步脉冲数、是否重启与自然事件。早停和长度差全部保留单列。

### 阶段 2：隔离因果交叉对照（快变量精确归中性，停止学习）

从 `after_silence512` 检查点复制慢变量，将全部快变量精确重置为中性（`v_mem=0, refractory=0, last_spikes=False, pre_trace=0, post_trace=0, r_trace=0`），`plastic=False`。在 10 个臂上施加共同随机数固定噪声串（最多 512 步等待首次放电）：

`A_own (θ_A,W_A)`、`B_own (θ_B,W_B)`、`cross_thetaA_WB (θ_A,W_B)`、`cross_thetaB_WA (θ_B,W_A)`、`sham_swap_A (θ_A,W_A 副本)`、`only_theta_A (θ_A,W_init)`、`only_theta_B (θ_B,W_init)`、`only_W_A (0,W_A)`、`only_W_B (0,W_B)`、`no_learning (0,W_init)`（另校验 `no_learning_A == no_learning_B`）。

- 只有前 512 步内首次放电（`t0 <= 512`）才读取首拍 `t0` 及随后 7 拍 `t0+1..t0+7` 的 `8×64` 新放电群 `S`；未触发保留并计入未触发分母，绝不以跨时钟样本冒充自主回访。
- 同时记录总脉冲数、首拍单元集合、后 7 拍向量差、中心化余弦、单元集合 Jaccard，以及“总脉冲数相等但放电单元不同”的计数。
- 程序疑点哨兵：由于快变量重置后首次放电前 `last_spikes == 0`，固定同一 `θ` 时 `(θ, W_A)`、`(θ, W_B)`、`(θ, W_init)` 的首次放电步和首拍单元集合必须严格一致；若有任何不等即报警为程序疑点。
- 检查 `||W_A - W_B||_F > 0` 确保确实交换到了不同矩阵。

### 阶段 3：`A^T` 回送同一冻结层与非脉冲低存储对照

令原有效输入映射 `A = W_in @ B_in`（`W_in: [64, 16]`，`B_in: [16, 64]`，`A: [64, 64]`）。对中心化新群响应 `y = c - mean(c)`（`c = sum_{τ=0..7} S[τ]`）：

- 保留幅度的线性回送（只限上界，绝不把微小信号放大至满强度，零信号严格返回零）：
  `raw = gamma * (A^T @ y)`（`gamma = 0.05`）；若 `||raw||_2 > 0.10` 则截断至 `0.10`，否则保持原值。
- 等范数正交假方向：`B_in_orth` 为 `R^{64}` 中与 `B_in` 行空间严格正交的 16 维标准正交行矩阵（由 `orthonormal_columns_outside` 生成）；`A_sham = W_in @ B_in_orth`。因 `B_in` 与 `B_in_orth` 均行标准正交且互正交，对任意 `y` 恒有 `||A_sham^T y||_2 == ||A^T y||_2` 且 `(A^T y) · (A_sham^T y) == 0`，再施以完全同一上界 `0.10`。
- 单 token 观测（`OBS_TOKEN = 7`，无历史、无引导）：所有臂经过完全同一前向钩子函数 `AdditiveDeltaHook` 挂载于 `model.layers[1]`，记录实际 dtype（`float32`）、加法前范数、实际加法后范数、变更元素个数、完整 `float32[128]` logits、float64 softmax TV 与 argmax。另核对全零迹钩子、空钩子、无钩子路径。
- **严格同拍比较**：两臂仅在双方均触发且 `event_step` 完全相同时比较 logits/TV；不同拍、单边未触发、双边未触发全部单列计数，不混入同拍统计。
- **非脉冲低存储对照**（均严格小于 SNN 慢存储 `4096 + 64 = 4160` floats；与 SNN 经历完全相同的首段、32 无关输入、512 静默演化；使用完全同一 `gamma * A^T @ y` 读出公式、上界 `0.10` 和同一钩子；因无脉冲阈值，明确单列为“外部固定观测机会”对比，计算**各自自身的 A→B 分化**而非与 SNN 的距离）：
  1. `outer_mem`（衰减外积，`M ∈ R^{16×16}` = 256 floats，含临时 1 步 `u_prev` 缓冲 16 floats）：`M <- 0.999 * M + 0.01 * outer(u_t, u_{t-1})`，静默期 `u_t = 0`；读出用固定探针 `u_probe = B_in @ rms_norm(h_obs)`：`r = W_in @ (M @ u_probe)`。
  2. `linear_mem`（慢泄漏线性记忆，`m ∈ R^{64}` = 64 floats）：`m <- 0.999 * m + 0.1 * (W_in @ u_t)`，静默期 `u_t = 0`；读出 `r = m`。
  3. `freq_mem`（无序频次/均值记忆，`f ∈ R^{16}` = 16 floats）：对所有非静默步求均值 `f = mean(u_t)`，静默期不变；读出 `r = W_in @ f`。

### 阶段 4：研究者侧输出分布方向一致性（离线只读）

历史目标绝不进入模型前向或 SNN，不使用词表答案或给被试打分。

- 首段历史分布差（仅在 A、B 均有 `len(logits_steps) >= 2` 即至少有 1 步自生成反馈时定义；否则标记 `early_stop_no_hist`）：
  `d_hist(s) = mean_{t>=1} softmax64(logits_A[t]) - mean_{t>=1} softmax64(logits_B[t])`。
  辅助同时记录首步反馈差 `p_A[1] - p_B[1]` 与 logits 均值差。
- 晚期分布差（同拍或显式单列的外部固定机会）：`d_late = softmax64(logits_p) - softmax64(logits_q)`。
- 主指标：有符号余弦一致性 `cos(d_late, d_hist)`（辅助记录 `|cos|`）。未定义情况（早停缺历史、未触发、不同拍、零差向量）分别计数，绝不用零向量替未观察 logits 计入平均或成功。
- 独立错配对照：同一 `d_late(s)` 分别与循环错配 `d_hist((s+1)%24)` 以及全部 23 个其他场景 `d_hist(s') (s' != s)` 均值比较。
- 同步比较：`SNN_full`、`W_given_thetaA`、`W_given_thetaB`、`theta_given_WA`、`theta_given_WB`、`only_theta`、`only_W`、正交假方向 `sham_dir`、`no_learning`、及三种非脉冲基线。

## 四、分母与放弃线

- **主分母单位：24 个独立场景**（等长子集与早停/不等长子集并列展示）。8 条噪声流是同一场景的探测副本，先在场景内聚合成每场景 1 个值，绝不把 `24 × 8 = 192` 算作 192 个独立个体。所有缺测、早停、未触发、不同拍和零差均进入总表。
- **放弃/否证线**（事先锁定，不因结果修改）：
  1. 若 `after_silence512` 检查点多数或全部场景 `||W_A - W_B||_F == 0`，则声明未形成可交换权重差异，不调大学习率硬造分化。
  2. 若重置快变量后固定同一 `θ` 出现首次放电步不一致，立即视为程序疑点，停止归因。
  3. 若 `(θ_A, W_A)` 对 `(θ_A, W_B)` 及 `(0, W_A)` 对 `(0, W_B)` 在后 7 拍或阶段 3 读出上相对同体假换无明确增量，或可由 `only_theta` / `no_learning` / 非脉冲低存储基线同样解释，不推进“连接学习特有作用”。
  4. 若场景级 `cos(d_late, d_hist)` 不高于独立错配、正交假方向、只留 `θ`、无学习和非脉冲基线，不自判内容保留。
  5. 不论数值结果如何，本非语义小模型实验均不能替代真实个体或推进四门。

## 五、归档与安全约定

- 输出目录：`wave18_silent_transfer/data/`（`wave18_summary.json`、`wave18_scenes.jsonl`、`wave18_trials.npz`，安全无 pickle，`allow_pickle=False`）。
- 验证测试：`wave18_silent_transfer/tests/test_wave18.py`（核对向量化与逐步一致、边界约束、正交等范数、钩子路径、程序哨兵及保存原始数组的独立重算）。
- 不含任何内部任务号、会话信息、插件、通知或私有路径。
