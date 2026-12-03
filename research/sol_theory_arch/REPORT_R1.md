# Round 1｜数字生命的理论架构与数学耦合

## 总控摘要

1. **文字桥会限流，不会自动让 SNN 冗余。** 病灶与状态交换检验身体的因果贡献；同预算下打赢状态机、速率网络和 GRU，才支持采用脉冲架构。C1 的“四取三”不成立。
2. **用连续前缀启动冻结模型，由学习路由决定是否开口。** 身体在每次唤醒时生成 4 个连续向量，第 5 个查询向量产生首 token。连续向量替代的是文字提示，不是条件信息或接口训练。
3. **把“活下去”写进资源动力学。** 先在 256 神经元的模拟体中测试：同样的瞬时输入，不同经历能否经资格迹留下可交换、可持续的策略差异。语言和 9B 都不是第一轮的测量条件。
4. **8 GiB 优先 CPU 身体、GPU 语言。** 9B Q4 权重样本约 5.37 GiB；Gemma 2 9B 的 FP16 KV 每个未裁剪位置约 336 KiB。共存取决于空闲显存、上下文和后端；50 ms 是调度频率，不是生成时限。

## 1｜C1：怎样判定 SNN 的价值

### 1.1 信息、因果和资源是三个问题

设 $H$ 为经历，$S$ 为身体状态，$Z$ 为协议完整桥包（内容、时戳、是否唤醒），$C$ 为语言侧其他输入，$A$ 为接收侧动作。身体只有这一路且没有共享随机源旁路时，$H\to S\to Z\to A$ 在固定 $C$ 时给出

$$p(a\mid s,z,c)=p(a\mid z,c),\qquad I(A;S\mid C)\le I(Z;S\mid C).$$

因果图：**经历 → 身体 → 桥包 → 冻结语言核/路由 → 环境 → 下一次经历**。路由另外读身体时也要把那条输出纳入 $Z$。固定频率、每帧定长 $b$ bit 时，$T$ 帧桥历史容量至多 $Tb$ bit；变长或异步发送须计入长度、缺帧及可观测时序。浮点向量也按实传位宽计算。这个上界说明接收端能读到什么，不说明替代器能否廉价地生成 $Z$。

反例：早期环境给公平随机比特 $b$，后续探针完全相同，正确动作是选 $b$。只见当前探针的冻结模型成功率至多 $1/2$；SNN 记住后经文字传输可达 1；一位锁存器也可达 1。有限精度、有限内存的身体连同 PRNG 本身可用状态机仿真。因此不能证明对任意算法的绝对必要性。

**限预算判据。** 给定测试干预族 $\mathcal E$、资源向量 $B$ 和替代集合 $\mathcal F_B$，定义 $\Delta_B=J(S)-\sup_{f\in\mathcal F_B}J(f)$。预算对齐共同观测和可访问历史、训练样本/试验次数、持久内存、桥带宽、LLM 上下文/唤醒、行动机会、时延和算量。理论主张是 $\Delta_B>\delta$；实测只推及注册的有限基线。随机配对做病灶、伪病灶和保存状态救援：目标性能损失须大于预设效应量，非目标任务及行动机会应稳定，救援差的区间须落在 $[-\epsilon,\epsilon]$。再要求对每个强基线 $j$，$\mathrm{LCB}(J(S)-J(f_j))>\delta$。任一强基线的 $\mathrm{UCB}\le\delta$ 推翻实用优势；区间跨阈值记证据不足。固定桥包回放只检验不存在旁路；检验总效应不能固定中介 $Z$。

**C1 的替代结论。** 四项机制各做消融。速率 RNN 能有可塑性、滞回、异步唤醒；冻结脉冲网络也可能在同计数异相任务上有价值。连续时间是建模假设，当前实现是 1 ms 数字步进；临界雪崩既非必要也非充分，不能凭对数图直线定论。固定输入下的多吸引子可以从方程证明；有限窗里的滞回只说明这段时间仍有历史影响。遍历但混合很慢的过程也会如此；每回合独立以 80% 选 A 同样会显示稳定偏好。

### 1.2 四个工程雷区

| 雷区 | 机制与检查 |
|---|---|
| 朴素二因子 STDP | 独立 Poisson 近似下 $E[\dot w]\simeq\eta r_i r_j(A_+\tau_+-A_-\tau_-)$，相关性还会加上核与互相关的卷积。无约束时可系统性触顶或归零，E 回路可正反馈；零漂移也可能扩散。权重依赖、归一和竞争可以稳定，故“必然发散”是错的。监测放电率、饱和权重占比、无输入假唤醒。 |
| 时间错配 | 1 ms 内部步、50 ms 摘要/调度、200 ms 竞争是三种时钟。高频波形平均后无法恢复相位；先提取计数、同步和相位，再发布快照。语言超时丢结果，不回堵神经时钟。 |
| 显存/带宽 | 分别验证容量与同跑延迟。即使短上下文装得下，批一解码扫权重与 SNN 散射更新仍会争带宽。 |
| 零文字启动 | 空序列没有最后位置的 logits；BOS 和聊天模板是在提供输入。有 BOS 的 Base 可连贯续写，Instruct 可能进入助手先验；两者都没有天然身体语义。流畅性不能代替接地成功率。 |

## 2｜C2：冻结皮层的连续接口

### 2.1 时钟与张量

每 50 ms 因果汇总 $F\in\mathbb R^{16\times6}$。每区记录两窗放电率（10/50 ms）、50 ms 内 1 ms 计数的峰均比、40 Hz 傅里叶系数实部/虚部和恢复变量均值；40 Hz 在降采样前计算，用统一时钟定相，静音窗置零。加 8 个生理/预测量、上次完成的反馈 16 维和 8 维观测嵌入，得 $z\in\mathbb R^{128}$。用训练集统计归一化并截断；每包携带序号、时刻、有效期和通道有效位，缺失项经掩码置零。初版只用数值传感器。严格无文本实验连用户正文 token 也不送进生成器；以后可另测由独立编码器读用户正文的模式。

9B 锚点取 Gemma 2 9B：$B=1,L=42,d=3584,H_q=16,H_{kv}=8,d_h=256,V=256000$；隔层使用 4096 局部窗口，全局上下文 8192。Q 投影维为 4096。冻结参数 $\theta$ 含词嵌入和语言头；小型 Base 先做桥验证。预算用 9B IT 文件，Base/IT 行为必须分开报告。无文字条件允许连续上下文、离线训练和自生成 token，但没有人工指令、模板或答案 token。

### 2.2 四个算子

**M1｜前缀 embedding 或逐层 KV。** 取 $P=4$，$u=\operatorname{reshape}(W_p z+b_p,[P,d])$，$W_p\in\mathbb R^{Pd\times128}$。把向量 RMS 限在检查点词嵌入可用范围，遵循该模型输入缩放。可训练 $q_\star\in\mathbb R^d$；$\mathrm{LM}_\theta([u;q_\star])$ 的隐层输出形状 $[1,5,d]$，用最后位置产生首分布。桥参数 $Pd(128+1)+d=1{,}852{,}928$，FP16 3,705,856 B。

直接 KV 令 $[\widehat K_\ell,V_\ell]=\operatorname{reshape}(W^{{KV}}_\ell z+b_\ell,[2,H_{kv},P,d_h])$，每层缓存 $[1,H_{kv},P,d_h]$。不共享的直接线性映射用 $L\cdot2H_{kv}P d_h(128+1)=88{,}768{,}512$ 参数（FP16 177,537,024 B），宜低秩/共享；默认只用 embedding 前缀。缓存若存 post-RoPE 的 K，按位置 0–3 旋转一次 K，V 不旋转。即使写好 KV，仍要计算位置 4 的查询；生成 token 查表的位置从 5 起。GQA 只按 KV 头存，局部窗口照原位置和 mask。先用原模型产生的真实前缀 KV 做回灌，把首步和后续 logits 与一次前向比对，再试直接学习 KV。4 个位置新增全层 FP16 KV 1,376,256 B。

**M2｜动态残差基组。** 在两层选定的残差点，对当前 token 的 $h_\ell\in\mathbb R^d$ 作

$$h'_\ell=h_\ell+\operatorname{clipnorm}_{\epsilon\|h_\ell\|_2}\!\left(\sum_{k=1}^4 m_k B_{\ell k}A_{\ell k}\mathrm{RMSNorm}(h_\ell)\right),\quad m=\operatorname{softmax}(W_m z+b_m).$$

$A\in\mathbb R^{8\times d}$，$B_{\ell k}\in\mathbb R^{d\times8}$，$W_m\in\mathbb R^{4\times128}$。基组 458,752 参数，每 token 约 458,752 MAC（FP16 基组 917,504 B，门控另 1,032 B）。若改为某个线性投影的 LoRA，按该投影的 $d_{in},d_{out}$ 定义 A、B。小增量或零初始化，扫 $\epsilon\in\{0,0.01,0.03,0.1\}$、对照基础语料 NLL。锁定一段短解码的调制最容易验证；逐 token 更新时旧 KV 保留旧调制。要换前缀或追溯修改，就重算受影响后缀。

**M3｜注意力与动作精度。** 用模型原有缩放和软截断后的注意分数 $s_{ijh}$，对合法位置作

$$\alpha_{ijh}=\operatorname{softmax}_j\bigl(\pi_a(z)s_{ijh}+\lambda_s(z)1_{j\in\mathrm{身体前缀}}+M_{ij}\bigr),\qquad \ell'_v=\pi_y(z)\ell_v.$$

$M$ 是因果/局部 mask；$\pi_a,\pi_y>0$ 初值约束在 $[0.8,1.2]$，$\lambda_s\in[-1,1]$。动作价值进动作头 $q'_a=q_a+\lambda_v\hat Q_a$，不撒到词表。纯温度不会改变 greedy argmax，不能单独传递感官语义。在高效注意力核不能表达 bias 时，先只做 $\pi_y$ 和动作价值；不要物化整段 $O(H_qT^2)$ bias。避免用无约束 $\mathbb R^V$ 词表旁路让小头单独输出答案。递质名只是通道标签，校准用预测 NLL/ECE，探索用环境指标。

**M4｜反向闭环。** 取已算位置 $h\in\mathbb R^d$、额外调温前分布 $p$，编码其熵及已生成 token 的惊奇度；用后来实际观察到的环境结果构造配对的、带符号的预测误差。举例：

$$f=\tanh\!\left(W_f[h;H(p)/\log V;\operatorname{clip}(-\log p(y));\varepsilon_o;\hat v]+b_f\right)\in\mathbb R^{16},\qquad W_f\in\mathbb R^{16\times(d+4)}.$$

$\hat v$ 是独立校准的语义效价；尚无环境反馈或效价标签的通道按掩码置零。设 $U\in\mathbb R^{16\times16}$，回灌 current $I_i^{fb}=g_i\operatorname{clip}((Uf)_{r(i)},-I_{\max},I_{\max})$ 后按设定时间常数衰减。每 50 ms 至多收一个已完成的匹配回包，过期丢弃。熵的设备内归约是 $O(V)$，只回送 16 个数及元数据。语言惊奇度可更新注意力或价值估计，不能代替环境 TD 奖励；否则语言可自己制造信号再给自己发奖。

| 算子 | 表达能力 | 冻结先验与资源风险 | 无文字启动 |
|---|---|---|---|
| M1 | 传内容与上下文；逐层 KV 自由度较高 | embedding 多几个 prefill 位置；直接 KV 容易偏离分布并产生参数/缓存开销 | 有查询且训练过才支持任务接地 |
| M2 | 改特征取舍及反应偏置 | 扰动过大会损语言；额外小核可能破坏融合 | 不产生首位置 |
| M3 | 改置信、探索和键来源权重 | 调温不等于接地；attention bias 可能需改核 | 单独不够 |
| M4 | 把语言/环境反馈映成身体响应 | 必须限制自激和时间错配；摘要开销小 | 回路组件，不直接生成 |

### 2.3 推荐组合：M1 + 学习路由 + 有界 M4

- **首 token。** GWT 点火且资源许可后，取不可变 $z$，前向 $[u;q_\star]$ 得 $p(y_0)=\operatorname{softmax}(\operatorname{head}_\theta(h_4))$。不塞 BOS，不走聊天模板。若量化后端不支持嵌入输入，先用能调用前向的小模型，不能把“支持 GGUF”当作“支持连续注入”。
- **四路。** 可训练路由从 $[z;g;b]$ 打分，$g$ 是工作空间状态，$b$ 是资源状态。$\pi_\phi(r|\cdot)=\operatorname{softmax}(q_\phi+\log 1_{r\in\mathcal A_{\rm safe}})$，$r\in\{\text{内部},\text{发言},\text{动作},\varnothing\}$。无点火默认 $\varnothing$。内部只回写记忆；发言发布文本；动作头 $\pi_\psi(a|z,g,h)$ 选择模拟器原语，无 LM 时 $h$ 掩码。语言可给动作头提供特征；自由文本不直接执行。沉默是输出选择；休息是有资源效果的动作。接口预定权限、动作语法和边界，不预定何时用哪路。路由用后果学习价值；思考只有改善观测或下游决策才获得回报，生成 token 只消耗资源。
- **停止。** EOS、独立 STOP 概率过校准阈值、用完 token/时长配额或过期，任一即停。初版每个 episode 最多 32 token；主动等待不推进 token 位置。发言只提交最终有效内容。完成后才做 M4；下一次点火取得新快照和新缓存。
- **训练。** 冻结小模型 $\theta$，对桥和路由保留梯度，用短段损失 $\mathrm{NLL}(y_{0:T}|z)+\lambda_o\mathcal L_{\rm pred}+\lambda_a\mathcal L_{\rm act}+\lambda_{\rm stop}\mathcal L_{\rm stop}$，用环境回报校准决策。动作和停止监督来自合法轨迹及结束事件；未来后果只作标签。Teacher forcing 先预测 $y_t$ 再送入 $y_t$；追加未来事件重放时比较此前桥包不变。先按环境家族、会话主体或模板划分数据，再取窗口。冻结骨干仍有反传激活开销，不能把 9B 的推理显存预算套到桥训练。

M2/M3 只有在固定 M1 对照上提高盲测成功并满足 NLL/延迟约束时才加入。M4 对照是开环、时序置换和等边际分布反馈；与禁用 LM、同信息文字桥、单独小动作头比较，分离身体、桥和语言核各自的贡献。

## 3｜C3：把生存写成状态转移

### 3.1 存活集和可用行动

设 $x=(E,F,R_e,R_i,U,M,C,Q)$，分别是模拟资源、疲劳、E/I 两类放电率、可约不确定性、记忆负载、配准误差与环境存量/关系状态。$E,Q$ 用模拟资源单位，其余归一化或 Hz。硬约束 $\mathcal K=\{E>0,\ F<F_{\max},\ R_e,R_i\in[0,R_{\max}],\ M\le M_{\max},\ldots\}$。生理舒适带只需作为代价；E/I 同时测两个率，避免静音时比值虚假正常。$\mathcal K$ 通常不是流形。有限期生存核：

$$\operatorname{Viab}_{H,\alpha}(\mathcal K)=\{x:\sup_\pi P_\pi(x_0,\ldots,x_H\in\mathcal K\mid x_0=x)\ge1-\alpha\}.$$

Phase 0 用短视执行掩码限制动作的即时代价，无法避免的环境死亡照常记录；有限环境动态规划只用于评分。令 $k$ 为 200 ms 控制周期，$n_k$ 是期间实际 token 消耗：

$$\begin{aligned}
E_{k+1}&=\min(E_{\max},E_k+g_{\rm env}(o_k,a_k)-c_0-c(a_k)-c_{\rm tok}n_k),\\
F_{k+1}&=\operatorname{clip}_{[0,1]}(F_k+\lambda_a c(a_k)+\lambda_n n_k-\lambda_r 1_{a_k=\mathrm{rest}}),\\
M_{k+1}&=\operatorname{clip}_{[0,M_{\max}]}(M_k+\lambda_m N_{\rm write}-\lambda_c N_{\rm consolidate}),\\
b^{\rm tok}_k&=\min\!\left(B_{\max},\left\lfloor (E_k-E_{\rm reserve})_+/c_{\rm tok}\right\rfloor\right).
\end{aligned}$$

请求时先预留额度，完成按实际消耗结算，预算不足不点火。输入噪声方差例如 $\sigma_0^2+\sigma_F^2F_k^2$，后果真实作用于读数与算力。$R_e,R_i$ 用放电率指数平均，$C$ 记录环境预测误差，$U$ 取预测集成不一致；不可约噪声不给信息奖励。$\mathcal D(x)=\sum_j a_jd(x_j,[l_j,u_j])^2$ 表示舒适带代价。初版不做不可逆损伤，以便用保存状态恢复验证因果。

### 3.2 1 ms 身体、200 ms 工作空间、50 ms 语言调度

每个 Izhikevich 单元用

$$\dot v_i=0.04v_i^2+5v_i+140-u_i+I_i,\quad \dot u_i=a_i(b_iv_i-u_i),\quad v_i\ge30\ \Rightarrow\ (s_i,v_i,u_i)\leftarrow(1,c_i,u_i+d_i).$$

时间单位 ms；每 1 ms 更新，$v$ 可用两个 0.5 ms 子步，检查阈值、重置与单细胞参考轨迹。初始 E 单元 $(a,b,c,d)=(.02,.2,-65,8)$、I 单元 $(.1,.2,-65,2)$。本步未发放记 $s_i=0$。固定延迟一 tick：

$$I_i[n]=I_i^{\rm obs}+I_i^{fb}+I_i^{\rm tonic}+\sum_j \sigma_j w_{ji}[n]s_j[n-1],\quad \sigma_j\in\{+1,-1\},\quad w_{ji}\ge0.$$

GWT 从身体摘要、环境预测、待处理回包提取候选证据 $c_k$：

$$g_{r,k+1}=(1-\nu)g_{r,k}+\nu d_\phi(r,c_k)-\nu\beta\!\sum_{q\ne r}[g_{q,k}]_+.$$

初值 $\nu=0.5,\beta=0.1$，3 个活动候选，分数可截断；$d_\phi$ 是学习的效用。最高合法分过 $\theta_{\rm on}$ 且领先 $\kappa$ 时点火，降到 $\theta_{\rm off}<\theta_{\rm on}$ 或预算到期时释放。第 2 节路由在获准路与沉默间取样（未点火时只有沉默），所以门限不保证必发言。校准无输入假点火。200 ms 是竞争节拍：刚错过截止的事件可能等待近 200 ms，不含生成延迟。50 ms slot 发布快照、收割已完成 token 或回包；推理可跨多个 slot，也可单 slot 多 token。

### 3.3 秒级信用与长期固化

兴奋性候选边记 $e_{ji}$，$\tilde s_j[n]=s_j[n-1]$ 为到达脉冲，$p_j,p_i$ 分别是前突触到达短迹和后突触短迹：

$$\begin{aligned}
p_j[n+1]&=\rho_+p_j[n]+\tilde s_j[n],\quad p_i[n+1]=\rho_-p_i[n]+s_i[n],\quad \rho_\pm=e^{-1{\rm ms}/\tau_\pm},\\
e_{ji}[n+1]&=e^{-1{\rm ms}/\tau_e}e_{ji}[n]+A_+p_j[n]s_i[n]-A_-p_i[n]\tilde s_j[n].
\end{aligned}$$

用 $\tau_\pm=20$ ms、$\tau_e=2$ s 起步；同 tick 不记零差对。延迟奖赏实验用发出动作的边打迹、等待结果期间不做第二个待归因动作，阻止两个行动争同一奖励。连续任务中可用动作 ID 保存或隔离重叠资格迹；单个全局 pair-Hebbian 迹不是一般 POMDP 的无偏梯度。可学习读出可另用 $\nabla\log\pi(a|z)$ 作为 actor 迹。单个二因子规则看不到相同局部相关性下符号相反的迟到后果；有显式记忆的 TD/策略梯度也能处理延迟，三因子不是唯一解。

非单位时长转移用实际时长 $d_k$（秒）：

$$\begin{aligned}
r_k&=-(\mathcal D(x_{k+1})-\mathcal D(x_k))-c_{\rm time}-c_{\rm out}(a_k)-c_{\rm fail}1_{\rm terminal}+\beta_{\rm ig}\widehat{\rm IG}_k,\\
\delta_k&=r_k+e^{-d_k/\tau_\gamma}(1-1_{\rm terminal})V_\omega(\hat x_{k+1})-V_\omega(\hat x_k),\\
w^f_{ji}&\leftarrow\Pi_{\mathcal W}\!\left(w^f_{ji}+\eta\,\operatorname{clip}(\delta_k,-D,D)e_{ji}(t_{\rm outcome})-\lambda(w^f_{ji}-w^s_{ji})\right).
\end{aligned}$$

值函数实际读估计 $\hat x$，不能窥视环境隐变量；TD 事件按 ID 去重。资源已计入 $\mathcal D$ 时不再重复计价，除非 $c_{\rm out}$ 代表另一个通信机会成本。$\mathcal W$ 包含逐边上限、Dale 符号与目标入强度上限；放电率例如用 $I_i^{\rm tonic}\leftarrow\operatorname{clip}(I_i^{\rm tonic}+\lambda_h(r_i^*-\bar r_i))$ 稳定。$\tau_e=2$ s 时，两秒后还有 $e^{-1}$，20 ms 短迹只剩 $e^{-100}$；有资格迹也要奖励符号可靠且事件可归因。

分钟级用有界环形记忆存 $(z,a,r,z',d,\mathrm{terminal})$ 和少量有效片段。休息且有预算时批次重训预测器或 critic；用新算的目标，不把旧 TD 再乘正在运行的迹。每日模拟边界，只对重现且留出片段有增益的边更新 $w^s\leftarrow\Pi_{\mathcal W}((1-\zeta)w^s+\zeta w^f)$（例如 $\zeta=0.01$），保存快/慢权重与慢记忆。只调整边权，不声称生成新拓扑。检查点分别清瞬态、持久权重、慢记忆及两者，日志区别模拟时间与墙钟时间。

### 3.4 主动推理是一条可比较的路径

预测器可用变分自由能 $\mathcal F(q)=\mathbb E_q[\log q(s)-\log p(o,s)]$ 做状态推断。规划若采用主动推理，用 $p_{\rm pref}(o)\propto e^{-D(o)}$ 表达资源代价、死亡风险和行动代价，最小化一段预测的

$$G(\pi)=\sum_{j=1}^{H}\left[\mathbb E_\pi[-\log p_{\rm pref}(o_{k+j})]-\beta_g\,\mathbb E_\pi D_{\rm KL}\!\left(q(s_{k+j}|o_{k+j},\pi)\|q(s_{k+j}|\pi)\right)\right].$$

$G$ 和带有界 IG 的 TD 是并列实验臂，不重复加同一代价和奖励。信息增益来自能改变隐状态后验的观测，不是 token 熵或白噪声。补给能降低断粮概率，探索能降低未来预测代价，休息在未来收益超过机会成本时才入选；社会试探须有伙伴反应及互惠资源，语言回灌无法凭空制造它们。关闭补给、置换反馈、移除休息恢复可分别证伪因果链。系统定义了偏好、边界、动作；留给学习的是何时选什么和如何组合。
