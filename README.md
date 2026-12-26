# ZeroBot：SNN × LLM 混合数字生命实验

> **当前有效路线（2026-12-26 起）**：活动个体唯一允许 `01-ai/Yi-1.5-9B` Base 修订 `80d5471b1eae28beae33e06eadbd4b48e74d4ce1` + NF4 双量化 + 经核验 `v18` LoRA + 外部可信清单。`Qwen2.5-0.5B`、其他小模型、Chat 模型和裸底座不得用于任何活动个体。本页下方及仓库中历史轮次的 Qwen/小模型记录只作只读历史审计，其结论存疑，不得作为当前选型或启动依据。详见 [research/round14_autonomous_agency/MODEL_POLICY_YI9B_ONLY.md](research/round14_autonomous_agency/MODEL_POLICY_YI9B_ONLY.md) 与 [research/round14_autonomous_agency/README.md](research/round14_autonomous_agency/README.md)。

同一句夸赞，经历不同的两个身体会做出相反的选择吗？固定语言模型，让两个身体交换各自从经历中学到的 **15 个数**：在冻结 Qwen3-4B 的早期实验中，24 个测试世界有 **17 个**出现双向偏好翻转；第八轮改善语言感知后，纯夸赞达到 **24/24**，带提议的完整句达到 **22/24**。把数换回去，选择概率也回到原值。这是本项目研究“自己的看法”的方式：固定外界输入，观察经历究竟改变了哪一步行动。

[八轮总报告](research/FINAL_BREAKTHROUGH_REPORT.md) · [三页系统契约](research/astra_bridge_lab/MINIMAL_SPEC.md) · [第八轮合成行为](research/r8a_higher_emergence/REPORT_R8A_HIGHER_EMERGENCE.md) · [第八轮真实模型](research/r8b_colab_e2e_crack/REPORT_R8B_COLAB_CRACK.md) · [第九轮内源动力与自主目的](research/round9_endogenous_agency/README.md) · **[第十轮经历分化、通用核心与开放式自发观察](research/round10_autonomous_cognition/README.md)**

## 五个研究问题

项目把约 700 万字的研究材料压缩成五个可检验的问题。每项结论都尽量连到报告、原始统计或可以重跑的脚本。

这里的“身体”是一段程序：它感受线索、付出能量、执行动作，并把后果写进少量长期参数（**慢权**）。“冻结”指语言模型的原有权重不变。实验既用过脉冲神经网络（SNN），也用连续数值描述同一个身体，比较哪一种值得采用。

| 问题 | 怎样检验 |
| --- | --- |
| 身体能做什么，必须用脉冲吗？ | 给脉冲体、连续率体和小控制器相同的信息与记忆预算，比较动作和存活。 |
| 不写文字提示，身体如何影响模型？ | 用连续向量代替身体描述，或接入模型中间层；与精确描述同一状态的文字、无身体和错配身体比较。 |
| 只靠“活下去”，能学会什么？ | 让行动真实消耗模拟能量，收益可以迟到；观察何时值得花钱买线索。 |
| 经历能否留下自己的偏好？ | 固定输入、清空短期记忆，只换慢权；检查偏好是否随供体迁移，换回后是否恢复。 |
| 模型越大越好吗，8 GB 显卡够吗？ | 分开测显存、按时返回、任务得分；相同任务和词元预算下比较不同尺度。 |

**怎么看分数：** HVS 是所有计划观察时段里，个体既活着、能量又达到该任务稳态标准的比例。死亡后的时段仍计入分母。“块”是独立测试世界或配对单位；同一世界的重复动作不增加独立样本数。

## 第十轮研究（经历驱动个体分化、通用认知核心与真实 LLM 开放式观察）

基于第九轮独立代码复核与第十轮补充纠偏指令，第十轮通过**双阶段实验前预注册提交**（`e2ee880` 锁定第一阶段局部机制 8 项实验；`319fda5` + `6b086a4` 锁定第二阶段领域无关通用核心与无选项开放式观察 2 项实验），在全新隔离留出种子 `20000..20911` 上真实执行 **10 项实验（90 项全局 Holm-Bonferroni 校正，含 3 项基于真实冻结 `Qwen/Qwen2.5-0.5B-Instruct` 的 CPU 实验）**，明确标出 `expD3_yi_9b_gpu` 与 `expD5_coconut` 未执行，并诚实披露全部证伪与简单规则反击案例。

- **完整文档导航**：[第十轮总索引](research/round10_autonomous_cognition/README.md) · [最终总结](research/round10_autonomous_cognition/ROUND_SUMMARY.md) · [跨领域研究地图](research/round10_autonomous_cognition/RESEARCH_MAP.md) · [预注册假设](research/round10_autonomous_cognition/HYPOTHESES.md) · [第九轮修正复核](research/round10_autonomous_cognition/ROUND9_CORRECTIONS.md) · [完整实验报告](research/round10_autonomous_cognition/EXPERIMENTS.md) · [机器结果 JSON](research/round10_autonomous_cognition/RESULTS.json) · [失败与证伪报告](research/round10_autonomous_cognition/FAILURE_REPORT.md) · [意外发现记录](research/round10_autonomous_cognition/UNEXPECTED_FINDINGS.md) · [机制归因与遥测](research/round10_autonomous_cognition/MECHANISM_ATTRIBUTION.md) · [独立审核索引](research/round10_autonomous_cognition/AUDIT_INDEX.md) · [第十一轮规划](research/round10_autonomous_cognition/NEXT_ROUND.md)

| 分组 | 实验 | 核心实测结果与真实证伪边界 |
| --- | --- | --- |
| Part I<br>局部机制 | **Exp R9 / A1 / A2 / E1** | 第九轮 8 项缺陷闭环（Exp02 对称可供性仅换 `w_sec` 达 **65.8%**, 仅换 `aff` 无效）；Exp A1 重编号未见 $\mathbb{R}^8$ 对象迁移 **88.3% vs 赌博机 43.8%**，但撤奖后 JSD 塌缩至 `0.0059`、纯频率 Pólya 罐零奖即可锁死 `57/64`；Exp A2 波动威胁监测 **22.3% vs 安全厌恶 1.2%**（64/64）；Exp E1 修复死代码（`self_skill_belief` 100% 真实更新）但明示属局部符号原型。 |
| Part I<br>局部机制 | **Exp B1 / C1** | **重大诚实证伪**：Exp B1 严格 `0.0` 外输入后期窗中，带稳态 WC 与聚类 SNN 均 **0/32 激活**，反而去稳态对照 28/32 存活（自身保真 **87.5%**，但呈低变异周期环 `isi_cv=0.052`）；Exp C1 彻底打破二跳退化（`100%→2.26%`），却被简单无权 **BFS（31.6%）** 反杀世界模型（20.3%）。 |
| Part I<br>真实 0.5B | **Exp D1 / D2** | 真实冻结 `Qwen2.5-0.5B-Instruct`：Exp D1 揭露等长无关前缀 `shuffled`（0.231）追平 `exp_A`（0.228）且无经历采样制造 4× 虚假分叉；Exp D2 零重叠未见提示双向翻转 **16/16（100%）** 且零槽位中层门控 Route D3 中性双语严格 **`KL = 0.0`**（对比 D2 零前缀槽 `15.72` 畸变），同时如实曝光 $s_B$ 无 KL 正则自由续写 4/4 复读坍缩。 |
| **Part II<br>通用与开放** | **Exp G1 / G2** | **Exp G1**：单一冻结、AST 审计零环境分支的 `UniversalPredictiveCore` 跨 4 类异构环境——在两个零奖励世界均实现显著孪生分化（Env-1 **32/32**, Env-3 **29/32**）与未列出 2 步物理耦合，但在 Env-4 暴露惊奇抖动自喂海市蜃楼陷阱（`21.9%` 劣于线性 Q `3.3%`）及 Env-3 三步合成短板。**Exp G2**：无菜单无任务 3 轮自由续写中，真实 0.5B 模型 12/12 展现显著双向领域特异性（`0.233 vs 填充 0.011`）与 `92.8%` 新词延展，但也暴露 **`0/144` 次自愿沉默**、局部复读与空白日记虚构。 |

## 第九轮跨领域广度探索（内源动力、自发思考与自主目的）

在无外部用户下达任务、无定时唤醒且原始生存需求已饱和的条件下，数字个体为何会产生想做某事的倾向？第九轮以广度优先策略覆盖 A–H 八大领域 16 条候选路线，并在 CPU 确定性仿真中完成 **8 项具有实质机制差异的对照实验**（每项 32 个独立留出世界种子，共 256 个独立世界、65 项 Holm-Bonferroni 校正配对检验；真实 9B GPU 耦合与跨天互联网长测明确标记为未执行，不做外推）。

- **完整文档导航**：[第九轮目录索引](research/round9_endogenous_agency/README.md) · [最终总结与总表](research/round9_endogenous_agency/ROUND_SUMMARY.md) · [跨领域研究地图](research/round9_endogenous_agency/RESEARCH_MAP.md) · [预注册假设与证伪条件](research/round9_endogenous_agency/HYPOTHESES.md) · [实验报告](research/round9_endogenous_agency/EXPERIMENTS.md) · [机器可读结果](research/round9_endogenous_agency/RESULTS.json) · [失败案例与局限](research/round9_endogenous_agency/LIMITATIONS.md) · [下轮研究规划](research/round9_endogenous_agency/NEXT_ROUND.md) · [独立代码审核索引](research/round9_endogenous_agency/AUDIT_INDEX.md)

| 实验 | 核心实测结果与真实证伪边界 |
| --- | --- |
| **Exp 01 内在驱动对比** | 原始预测误差好奇 **75.6%** 陷入噪声电视，纯惊奇最小化 **89.8%** 塌缩入暗室；学习进度（LP）漂移模型准确率最高（**64.1%**）；赋权（Empowerment）停留可学区 **81.4%** 但掌握后滞留熟境（-40.0 pp）；**意外证伪**：无可达性约束的全状态平均贝叶斯 EFE 因暗室不可达状态保留永久先验熵而陷入暗室 **63.3%**。 |
| **Exp 02 异稳态次级驱动** | 后继表征 SR + 慢可塑次级价值在零外源奖赏饱和期维持 **74.3%** 经历习得追求（超出生饱和对照 +44.5 pp），结构塌缩时主动撤离 **-43.6 pp**（区别于盲习惯惯性），慢权移植给未经历稀缺的孪生体立即产生 **66.0%** 次级追求。 |
| **Exp 03 自发动力学 vs SNN vs Cron/FSM** | 连续 Wilson-Cowan 吸引子精准度 **96.4%**、净效用 **+3.57**，显著优于定时唤醒（+0.31）与泊松噪声（-2.02），且比 96 神经元 LIF-SNN（+3.05）更准、快 **2.41×**；状态交换定向翻转 **81.3% vs 0%**；**边界发现**：干净标量槽输入下 6 行显式阈值 FSM 达 **+5.36** 击败两者。 |
| **Exp 04 蔡格尼克张力与习惯化止损** | 带进度门控习惯化刹车跨干扰窗闭合 **100%** 可解任务（超近因对照 +87.0 pp）并主动休息 30.7%；移除刹车则 **93.4%** 后期算力锁死于无解噪声，闭合率崩塌至 **3.1%**。 |
| **Exp 05 三通道喜恶、分化与价值判断** | 精度加权更新实现 **100%** 抗无证据创造者口头反驳 + **100%** 客观反证改口，陌生迁移 **81.3%**；**部分证伪**：平权 softmax 下高熟练正面爱好淹没威胁监测（仅 2.75%），双克隆分化微弱（JSD 0.0174）。 |
| **Exp 06 现代 Hopfield 离线联想新问题** | 接地重放在零任务列表下发现 **100%** 隐藏二跳桥与例外（超随机配对 +94.1 pp），0% 误信；取消防火墙的自强化回音室产生均 **101.1 条虚假信念（93.4% 污染）**，F1 跌至 **0.12**。 |
| **Exp 07 自我能力模型与 L4–L6 委派** | 零先验自估校准 MAE **0.072**，自发分化强项自做 94%、可学项自学提能（0.38→0.695）、硬瓶颈委派 39.5%、0 误收低品味外包产物，净价值 **84.1** 全面胜过对照；奖励泄露对照引发 **70.2%** 强项盲目外包。 |
| **Exp 08 多机制解耦集成与反口头剧场** | 完整解耦臂净得分显著优于定时基线（+7.36）与纯口头剧场（+10.46），跨体状态交换 **100% vs 0%**；纯口头剧场臂虽达 100% 自我宣言但问题发现 0%、得分垫底（-11.36）；**集成教训**：损毁张力项引发 0 唤醒分岔休克，证实多驱动需引入稳态兴奋度缩放。 |

## 第八轮新证据

### R8A：合成身体从经历中学到了什么？

用四个独立设计的小身体，各测试 32 个留出世界块。下表的名字指可测动作。四项完整预测中，睡眠重放达标，其余三项各通过部分预定判据。[事前协议](research/r8a_higher_emergence/PROTOCOL.md) · [逐项裁决](research/r8a_higher_emergence/results/verdicts.json)

| 实验 | 观察到的行为与对照 |
| --- | --- |
| **M1 条件性“战术撒谎”** | 双方先在合作中学会方向符号。进入混合生态后，侦察者遇小食物有 **59.9%** 的回合发反向信号，遇大食物仅 12.0%。与同回合改发诚实信号相比，每百回合多让同伴走错约 33 次，自己也获得更多能量。纯稀缺环境未见同样的获益，也没有形成周期性欺骗与反制。 |
| **M2 “睡眠顿悟”** | 睡前尚不能区分四个出口。把白天分段经历正确连接并倒序重放一次后，醒来不用搜索，第一步走对 **512/512（100%）**：32 块，每块 16 张图；只装回慢权并冷启动仍全对。与不重放相比，首步正确率高 74.2 个百分点。 |
| **M3 代际社会学习** | 幼体不继承长辈权重，除了自己试错，还能观察长辈的公开动作。与独学组相比，青年期健康时间多 **17.63 个百分点**（95% 区间 14.67 至 20.63）；比打乱长辈动作的对照多 27.22 个百分点。没有观察到收益持续累积十代。 |
| **M4 自我、世界与他者的边界** | 每块打乱三路接线。实验者只看身体动作对匿名反馈的影响强弱，就能在 **32/32** 块正确区分自体、他者与世界来源；切断动作反馈后仅 7/32。身体还能重学反馈延迟，但两种扰动没有都引发足够的应急探查。这里测的是反馈来源的功能区分。 |

![睡前、不同重放方式及冷重启后的首步选择对照](research/r8a_higher_emergence/figures/m2_sleep.svg)

### R8B：读懂一句话，能改善哪些行动？

在 Colab T4 上冻结 Qwen3-4B，只训练 **3.94 MB 的纯感知 LoRA**（让模型把句子读成五类信号的附加参数），不把奖励、动作或追问规则交给它。与同卡关闭 LoRA 相比，留出主榜从 **569/1,248（45.6%）升至 878/1,248（70.4%）**。

- **偏好移植。** 只交换 15 个身体慢权，纯夸赞 **24/24** 个世界块双向翻转，完整句 **22/24**；假手术与换回误差均为零。带慢权但没有后果推演的身体也达到这两个数。另一个测试让原来可靠的对象中途背叛：**14/24** 块出现连续确认的双向反转，预定门槛是 18/24。[逐臂结果](research/r8b_colab_e2e_crack/organism/results/results.json)
- **主动追问。** 词语相同、意思相反的付费线索，只有 **34/96 对**两侧都读对；隐藏线索时首问率为 10.88%，HVS 为 40.81%。读句子更准改善了移植，还没有让身体稳定学会花钱买线索。[感知与闭环报告](research/r8b_colab_e2e_crack/REPORT_R8B_COLAB_CRACK.md)
- **中层桥接。** 在另一组实验中，M2 指把身体数值接入冻结语言模型中间层，与 R8A 的睡眠实验同名。1.7B、4B 的中性身体都新增 **0 个缓存槽**，40 段中英文共 669 个预测位置上，全词表分数逐值相同：**KL = 0、困惑度变化 = 0**。54 对连续难题上，两种模型的单次正确率均为 50.62%，区间跨过 50%。[桥接计分表](research/r8b_colab_e2e_crack/bridge/tables.md) · [4B 逐词审计](research/r8b_colab_e2e_crack/bridge/results4/neutral.json)

## 前七轮六项实测

| 发现 | 支持它的实验 |
| --- | --- |
| **1. 8 GB 笔记本能同时运行身体与模型。** | 本地 RTX 3070 Laptop 上，10 万神经元、800 万突触的双迹分片内核，两个负载下独跑的 GPU p99 为 **0.429 / 0.431 ms**。再和量化 Qwen3-1.7B 或 4B 同卡，最少分别剩 **3,677 / 2,328 MiB**。共享 GPU 时身体错过 1 ms 墙钟截止的比例为 **7.21% 至 11.65%**。[内核原始数据](research/astra_sim_lab/round2/results/a1.json) · [同卡实测](research/r4_2b4b_hw/REPORT_R4A_HW.md) |
| **2. 记住习惯与预判后果是两种本领。** | 在合成世界，收益迟到 1 秒，长资格迹（给刚做过的动作留记号）比每个世界最强的退化对照高 **0.1088 HVS**。跨过 24 小时模拟时间并冷启动后，仍保留 **97.36% 至 99.05%** 的组间偏好差。终点变坏时，加上后果推演，走旧路的首步概率从 **51.85% 降至 3.39%**；把真、假阻断也算入完整判据，则为 **10/32** 块通过。[延迟与冷启](research/astra_sim_lab/round2/REPORT_R2_SIM.md) · [重估与消融统计](research/astra_sim_lab/round3/results/summary.json) |
| **3. 只给生存后果，也能测到四种自主行为。** | 四个各自训练的合成任务，每项 32 个留出块，主实验用连续率身体。**分化**：17/32 个相同环境出现两派；**改口**：拒绝延迟有害的甜信号 90.3%，听从有用警报 83.0%；**试探**：线索隐藏时 94.8% 首选付费，答案首次免费时降到 3.1%；**通信**：保留双方学出的符号约定，比打乱消息高 50.8 个 HVS 百分点。[四项报告](research/r4c_emergent_agency/REPORT_R4C_EMERGENCE.md) · [配对统计](research/r4c_emergent_agency/results/statistics.json) |
| **4. 连续身体信号可以直接接进冻结模型。** | Colab T4 上，M2 将信号送入 Qwen3-1.7B / 4B 的中间层，新增 **0 个 KV 缓存槽**。中性身体下，40 段中英文、669 个预测位置的全词表分数逐值相同（KL 和困惑度变化均为 0）。1.7B 在 T1 达 **0.6300 HVS**，比固定前缀高 0.0228；4B 没有重复这项 T1 收益。[桥接报告](research/r6b_colab_diffbridge/REPORT_R6B_DIFF_BRIDGE.md) · [1.7B 各组分数](research/r6b_colab_diffbridge/results/tables.md) |
| **5. 15 个身体慢权可以搬运一项语言偏好。** | 在同一条纯夸赞文本和同一冻结感知模型下，只交换慢权。本地 4B **17/24** 对双向翻转，假手术与换回误差为 0。用 T4 采集的 8B 读数做 EPFC Hybrid 校准和本地重放，纯夸赞 **22/24**，完整句 **14/24**，没有达到两种文本均至少 20/24 的联合标准。[4B 实验](research/r5b_unified_organism/REPORT_R5B_UNIFIED_GPU.md) · [8B 校准重放](research/r6a_colab_8b14b/epfc_fix/REPORT_R7_EPFC.md) |
| **6. 扩大语言模型解决不了每一种决策。** | 135M 的两位记忆任务，小读出头与完整模型都得 **0.997 HVS**。8B 在三个思考预算下，四栏物理账本最好仅 **7/192** 全对。EPFC Hybrid 把 8B 的“未说明”场景识别恢复到 **88/96**，但在收到“未说明”的 223 个隐藏首节点里只付费 **6 次**。这促成了第八轮的纯感知适配实验；能量账本与后果推演仍由可核对的模块负责。[135M 对照](research/astra_bridge_lab/MINIMAL_SPEC.md) · [8B 账本](research/r6a_colab_8b14b/cognitive/8b_summary.json) · [EPFC 评估](research/r6a_colab_8b14b/epfc_fix/REPORT_R7_EPFC.md) |

![在合成任务中，对比信息隐藏、免费和无用时是否花能量试探](research/r4c_emergent_agency/figures/e3.svg)

同样问“值不值得买线索”，合成感知与真实语言读数给出了不同答案。下图并列显示校准后的场景识别、付费线索读数与实际行动。

![R7 各校准方案的场景识别、付费线索、首问率差和隐藏 HVS](research/r6a_colab_8b14b/epfc_fix/EPFC_COMPARISON.svg)

## 四条证据纪律

1. **看动作和后果。** 模型说“我不信”不算拒绝。记录它是否接近、是否付费、能量如何变化；用同体假交换和换回操作检查因果方向。这里的“身份”指冷启后可辨认的行为偏好。
2. **换成便宜的替代者再比。** 固定输入、持久位数和动作机会。连续率身体在延迟学习、跨日偏好和重估上能追平或略超 SNN；身体有用与脉冲必需是两个不同的结论。
3. **按独立世界判分。** 固定开发种子和判据后再看留出块；按块配对，保留完整分母、置信区间和未过门的结果。R7 复用了 R6A 世界，是事后机制检验，不增加独立样本。
4. **说清跑的是什么。** 合成线索读对、真实语言模型读对、闭环采取正确行动分开计分；容量估算、设备执行时间和程序墙钟也分开报告。R1 的 9B 是字节核算；R6A 的 8B 实跑于 T4，L4 未获分配，14B 未跑。

## 8 GB 怎么选

先以 **Qwen3-1.7B Q4_K_M** 作为同卡软实时起点（脚本别名 `2b`），保留 4B 做同任务对照。在这张 RTX 3070 Laptop 上，缓存 512 槽历史、只追加 5 个身体槽时，两轮较慢的首词 p95 分别是 **13.4 / 25.5 ms**。若每个窗口都重读历史，4B 的首词 p95 升至 **221 ms**，超过 200 ms 窗口。只有任务收益值得增加的延迟与显存时才切换 4B。

若身体每一步**必须**在墙钟 1 ms 内完成，就把它移出共享 GPU 的截止路径，并重新测当地硬件上的尾延迟。用 200 ms 的语言窗只接收最新快照；语言反馈赶上窗口，不等于每个身体步都按时。[缓存窗口记录](research/r4_2b4b_hw/results/cache_window.json) · [显存与错期报告](research/r4_2b4b_hw/REPORT_R4A_HW.md)

## 八轮导航

| 轮次 | 要查的问题 | 报告 |
| --- | --- | --- |
| R1 | 如何检验身体有用？9B 的字节预算是多少？ | [理论与判据](research/astra_theory_arch/REPORT_R1.md) · [理论交叉分析](research/sol_theory_arch/REPORT_R1.md) · [模拟基线](research/astra_sim_lab/REPORT_R1.md) |
| R2 | 如何跑亚毫秒内核、记住延迟收益，并接上真实 135M？ | [R2A 模拟与硬件](research/astra_sim_lab/round2/REPORT_R2_SIM.md) · [R2B 冻结桥](research/astra_bridge_lab/REPORT_R2_BRIDGE.md) |
| R3 | 拆掉习惯或推演，各自会失去什么？身体与 135M 能否并发？ | [R3A 双系统](research/astra_sim_lab/round3/REPORT_R3_UNIFIED.md) · [R3B 语义与并发](research/astra_bridge_lab/round3/REPORT_R3_SEMANTIC_COEXEC.md) |
| R4 | 8 GB 共跑、2B/4B 缩放与合成自主行为各得到什么？ | [R4A 硬件](research/r4_2b4b_hw/REPORT_R4A_HW.md) · [R4B 认知](research/r4_2b4b_cog/REPORT_R4B_SCALING.md) · [R4C 行为](research/r4c_emergent_agency/REPORT_R4C_EMERGENCE.md) |
| R5 | 瓶颈在语言接口还是身体？真实输入能否搬运偏好？ | [R5A 接口诊断](research/r5a_interface_diag/REPORT_R5A_INTERFACE.md) · [R5B 端到端](research/r5b_unified_organism/REPORT_R5B_UNIFIED_GPU.md) |
| R6 | 8B 的表现如何？中间层接线能否保留原语言分布？ | [R6A 8B 缩放](research/r6a_colab_8b14b/REPORT_R6A_L4_BREAKTHROUGH.md) · [R6B 可微桥](research/r6b_colab_diffbridge/REPORT_R6B_DIFF_BRIDGE.md) |
| R7 | 修复“未说明”类别后，身体愿意付费问吗？ | [EPFC 机制消融](research/r6a_colab_8b14b/epfc_fix/REPORT_R7_EPFC.md) · [重放步骤](research/r6a_colab_8b14b/epfc_fix/REPRODUCE.md) |
| R8 | 合成身体能否误导同伴、睡后选路、向长辈学习和辨别反馈？真实 4B 改善感知后，哪些行动跟着改变？ | [R8A 合成行为](research/r8a_higher_emergence/REPORT_R8A_HIGHER_EMERGENCE.md) · [R8B 真实模型](research/r8b_colab_e2e_crack/REPORT_R8B_COLAB_CRACK.md) |

## 复现与校验

以下 PowerShell 命令均从仓库根目录开始。只看结论或核验已有文件不需要下载模型。

**第八轮离线核验：** `python -B verify_archive.py` 会对照 [R8A 双跑回执](research/r8a_higher_emergence/REPRODUCED.json)校验 18 份源码或协议、11 份产物。运行 `python -I -B research/r8b_colab_e2e_crack/ops/verify_public.py` 可检查 R8B 的公开哈希、4 份下载回执和 20,736 条盲测预测；两条命令均不需要 GPU、模型权重或云账号。

要从头复跑 R8A，在独立工作副本执行 `python -B research/r8a_higher_emergence/run_r8a.py`，它会用两个独立的单线程 CPU 进程依次生成结果。[R8B 从头训练与原始包核验](research/r8b_colab_e2e_crack/REPRODUCE.md)需要已登录的 Colab CLI、GPU 配额及公开模型下载网络；原实验的[离线核验回执](research/r8b_colab_e2e_crack/receipts/offline_verification.json)可直接查阅。

**最快核验（Python 3.11+）：** 运行 `python -B verify_archive.py`。它检查 86 份[脱敏文件的 SHA-256](PUBLIC_ARCHIVE.json)、R4C 的 19 项原始文件，以及 R6A 的全部 81 项交付物（74 项原样，7 项去除了机器或云会话标识）。历史清单保留实验当时的哈希；R7 的 `audit_inputs.py before` 要求整套原始字节，不适用于公开副本。权重、运行库和传输包见[大文件排除清单](EXCLUDED_FILES.md)。

**1. 核验现有 R4C 档案，不重跑。** [清单](research/r4c_emergent_agency/MANIFEST.json)列出 9 个源码或协议文件和 10 个产物的 SHA-256；[两次逐字节复跑回执](research/r4c_emergent_agency/REPRODUCED.json)记录了该清单的指纹。

```powershell
$dir = 'research/r4c_emergent_agency'
$manifest = Get-Content -Raw -Encoding UTF8 "$dir/MANIFEST.json" | ConvertFrom-Json
$receipt = Get-Content -Raw -Encoding UTF8 "$dir/REPRODUCED.json" | ConvertFrom-Json
if ((Get-FileHash "$dir/MANIFEST.json" -Algorithm SHA256).Hash -ne $receipt.manifest_sha256) { throw 'MANIFEST.json' }
foreach ($group in @($manifest.source, $manifest.artifacts)) {
    foreach ($entry in $group.PSObject.Properties) {
        if ((Get-FileHash (Join-Path $dir $entry.Name) -Algorithm SHA256).Hash -ne $entry.Value) { throw $entry.Name }
    }
}
'R4C: 19 files OK'
```

**2. 用 CPU 重新做四项合成实验。** 在独立工作副本操作：运行会重写该实验的报告、图、统计和清单。归档环境为 Python 3.12.10、NumPy 2.5.4、单 CPU 线程。下面的入口连续运行两遍，比较两遍输出；要与历史版本比对，另保留原始回执。

```powershell
python -m pip install numpy==2.5.4
python -B research/r4c_emergent_agency/verify_two.py
```

**3. 核验真实语言模型。** CPU 路线见 [135M 环境与运行说明](research/astra_bridge_lab/README.md)。先从 PyTorch 官方 CPU 软件源安装与[锁定依赖](research/astra_bridge_lab/requirements.txt)匹配的 CPU 构建，再安装剩余依赖，执行 `python -B research/astra_bridge_lab/run_all.py`。首次运行从 Hugging Face 下载固定版本；[下载器](research/astra_bridge_lab/model_io.py)核对全部文件的大小，权重用 SHA-256，小型配置和分词文件用 Git blob SHA-1。

要复现 1.7B/4B 的本地 GPU 接口，使用 Windows x64、兼容 CUDA 12.4 的驱动、64 位 Python 3.12 和 PATH 中可调用的 MinGW-w64 `g++`。[准备脚本](research/r4_shared/prepare_artifacts.py)从 ModelScope 下载两份 GGUF，从 GitHub 下载 llama.cpp b6800 的运行库压缩包和头文件：前两类核验字节数与 SHA-256，头文件核对固定提交的 Git blob。新克隆需联网准备这些文件，再编译本项目的桥接 DLL。最后的验收脚本还要求设备名含 `3070` 且全层卸载；其他 NVIDIA 显卡可以查看分项读数，但不会通过这一型号门槛。

```powershell
python -m pip install requests numpy
python -B research/r4_shared/prepare_artifacts.py
Push-Location research/r4_shared
python -B -c "from gguf_gpu_bridge import build_native; build_native()"
python -B verify_bridge.py
Pop-Location
```

已有 GGUF 时，可直接按[模型清单](research/r4_shared/manifest.json)核对字节数和 SHA-256。清单的 `url` 指向固定版本，`path` 是下载后相对于 `research/r4_shared` 的位置：

```powershell
$dir = 'research/r4_shared'
$models = (Get-Content -Raw -Encoding UTF8 "$dir/manifest.json" | ConvertFrom-Json).models
foreach ($m in @($models.'2b', $models.'4b')) {
    $path = Join-Path $dir $m.path
    if ((Get-Item $path -ErrorAction Stop).Length -ne $m.size_bytes -or (Get-FileHash $path -Algorithm SHA256).Hash -ne $m.sha256) { throw $m.filename }
    "$($m.filename): SHA-256 OK"
}
```

**4. 离线检查 R7 校准规则。** 以下四个单元测试只用 Python 标准库和固定输入，分别检查偏置抵消、“未说明”门控、并列与非法输入、三个锚的均值。

```powershell
Push-Location research/r6a_colab_8b14b/epfc_fix
python -B -m unittest test_epfc.Rules.test_relative_centering test_epfc.Rules.test_gate_protection_and_hybrid test_epfc.Rules.test_ties_and_invalid test_epfc.Rules.test_exact_three_means
Pop-Location
```

若要从头生成云端读数，R6A 和 R6B 使用仓库外的 `colab` 命令行工具。需要自行安装支持会话创建、执行、上传、下载与停止的版本，登录自己的 Colab 账号，确认 GPU 配额和计算费用，并能从云端访问 Python 软件源与 Hugging Face。R6B 从公共固定版本下载模型，不需要 Hugging Face 令牌。[R6B 完整流程](research/r6b_colab_diffbridge/REPRODUCE.md)的“纯本地复算”会校验每份桥权重；仓库不分发这些 `.pt` 或训练归档，需先完成训练并取回产物，才能通过这一步。已有结果可直接查看[1.7B](research/r6b_colab_diffbridge/results/tables.md) 和 [4B](research/r6b_colab_diffbridge/results/4b/tables.md) 计分表。

[GPU 桥接口说明](research/r4_shared/BRIDGE.md) · [R7 已采集读数重放与 4B 锚点重测](research/r6a_colab_8b14b/epfc_fix/REPRODUCE.md)
