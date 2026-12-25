# 突触传播电流读出端到端探针（冻结说明）

本说明在运行前冻结，不根据输出调参、筛选或重跑。

## 一、核心决定与机制

- 不设“连续两拍簇”发言门槛；保留每一次自然首次放电（含仅一拍）。
- 在放电当刻直接读取 `PlasticSNN` 即将向其余神经元传播的真实递归突触电流 `c = W_rec @ spikes.astype(float64)`（不额外走一步、不加新输入、不开原句保护槽）。
- 以 `bound_l2(c, 1.0)` 作为查询键读出自身原生关联矩阵 `M_own`（`v = M_own^T key`），不放大微小差分或零信号；经冻结小模型第 18 层单步非文字融合（无提示、无旧缓存、零输入起点 `inputs_embeds=0`）进入下一步预测。
- 借鉴脉冲传播（Beggs & Plenz 2003, doi:10.1523/JNEUROSCI.23-35-11167.2003）与局部稳态可塑性（SORN 2009, doi:10.3389/neuro.10.023.2009）的思路，不复现其任务，也不由论文替本系统作证。

## 二、样本、流程与冻结参数

- 样本：`8` 对（`16` 段）本机 CPU 离线 `Qwen2.5-0.5B-Instruct` 自由零文字生成（解码种子 `74000..74015`，`max_new_tokens=24`，`temperature=0.8`，`top_p=0.9`，`repetition_penalty=1.05`）；全部保留，含空或无意义输出。
- 经历链：各自从相同初始稳态脉冲网（种子 `73501`，`sorn_homeostatic_stdp`：`a_plus=a_minus=0.005`、保号行和缩放、`ip_eta=0.002`、`target_rate=0.05`、`theta_limit=0.4`）与空 `M` 出发，写入自身自由生成全部非终止词元隐层 → 经历同对完全相同的 `4` 条无关客观中文末段（`gap_steps=4`）→ `64` 步无输入静默缓冲（`M` 按 `0.999` 衰减）→ 共同噪声流（种子 `140000+pair`，`noise_sigma=0.12`，上限 `512` 步）等待各自自然首次放电；未触发保留在分母中。
- 同对共享初始 SNN 与共同噪声，**不是 16 个独立个体**。

## 三、锁定快照 5 臂对照与预先承诺读出

在每侧自然放电当刻锁住同一 `spikes`、`M_own`、`nbar_own`、`h0`：
1. `curr_own_W`：自身连接电流 `bound_l2(W_own @ spk, 1.0)`
2. `curr_partner_W_matched`：同伴连接电流 `W_partner @ spk`，仅在非零时等幅匹配 `||c_own_key||`（绝不放大零信号）
3. `curr_shuffled_matched`：对 `c_own_key` 按固定置换 `141000+pair` 打乱神经元顺序（严格等幅）
4. `plain_activity_readout`：原普通活动键 `bound_l2(r_trace + max(0, v_mem - v_rest), 1.0)`
5. `zero_injection`：无注入（`v=0`，`alpha=0`）

- 预先承诺的连续研究者侧读出（绝不传回个体，仅测字面/分布倾向，不证明语义）：
  `pair_logprob_align = dot(logp_A - logp_B, q_A - q_B)`，其中 `q_A/q_B` 为各自首段无干预生成词元的经验分布，`logp_A/logp_B` 为第 18 层单步干预后的全词表对数概率分布。同步记录全词表 `TV`、同侧换 `W` 对 `q_own - q_partner` 的方向差、`cos(c_own, c_partner)`、`cos(v_own, v_partner)` 及实际生效幅度。
- 自由续写：对全部触发侧保留 `curr_own_W` 与 `curr_partner_W_matched` 两条 `24` 词元自由续写（种子 `74200 + 2*pair + side_idx`），完整记录停止原因、未触发分母与逐词元一致率；同步输出乱序随机编号的匿名盲包与隔离映射。

## 四、停止边界

若首拍电流极小或高度共线、通路无影响、或同伴/打乱/普通读出可同样复现倾向，则如实报告无优势，不追着调参。
