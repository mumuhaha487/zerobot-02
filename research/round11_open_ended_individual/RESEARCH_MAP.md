# ZeroBot-02 第十一轮跨领域前沿研究地图（RESEARCH_MAP）

> **调研范围与纪律**：覆盖第五部分要求的跨领域前沿文献与开源实现，严格核验真实论文、作者、年份、实际链接与已证伪反例；严禁虚构论文或将人类神经科学相关性误作已实现的数字智能体机制。

---

## 一、核心候选路线与反例证据总表

| 编号与领域 | 代表文献（作者, 年份, 来源） | 实际链接 / 开源 | 核心计算机制 | 已验证结论与局限/反例 | 算力要求 | 第十一轮采用决策 |
|---|---|---|---|---|---|---|
| **01. 自主目标 / Autotelic RL** | Colas et al., *Autotelic Agents with Intrinsically Motivated Goal-Conditioned RL*, JAIR 2022 | [arXiv:2012.09830](https://arxiv.org/abs/2012.09830) | 目标条件策略 + 内在学习进度课程自动选择目标 | 在抽象/机器人目标空间验证自发课程；**局限**：仍依赖预定义目标表示空间，难以从无标注文本/生活流自发生成新概念目标。 | 低–中 | 借鉴**目标表征开放化与自然淘汰**（方向 D），拒绝固定组合池。 |
| **02. 开放式演化 / OMNI & OMNI-EPIC** | Zhang et al., *OMNI* (ICLR 2024); Faldor et al., *OMNI-EPIC* (ICLR 2025) | [jennyzzt/omni](https://github.com/jennyzzt/omni) · [maxencefaldor/omni-epic](https://github.com/maxencefaldor/omni-epic) | 用基础模型过滤“可学但无趣”任务并生成环境代码 | 突破“纯可学性陷入无意义组合”瓶颈；**反例/局限**：依赖强外部基础模型定义“人类趣味”，若直接代小模型生成目标则违背本研究自主归因纪律。 | 中–高 | **仅作反面警示**：核心个体不得借外部强模型代拟原始兴趣。 |
| **03. 主动推断与不确定性分解** | Friston et al. (2017); Pezzulo et al., *Active Inference, epistemic value, and VTE* | [arXiv:1703.00975](https://arxiv.org/abs/1703.00975) · [PMC](https://pmc.ncbi.nlm.nih.gov/) | 将不确定性严格拆分为**可约认识论不确定性（epistemic）**与**不可约偶然噪声（aleatoric）** | 理论阐明“信息觅食”与“逃离随机电视”的条件；**第十轮教训**：若用单步高 PE 触发重探索，会把高方差偶然噪声误作结构变化（Exp G1 海市蜃楼陷阱）。 | 低（CPU） | **核心采用（方向 A）**：引入**异方差残差基线**分离偶然方差与结构均值漂移。 |
| **04. 默认模式网络（DMN）与海马重放** | Joshi, Tompary, & Kucyi (2026), *Curr. Opin. Behav. Sci.*; Antony & Schapiro *Dark Control* 理论框架 | [PubMed/PMC](https://pubmed.ncbi.nlm.nih.gov/) | 离线无外部任务状态下，海马重放与 DMN 协同执行结构推断与记忆整合 | **反例/边界**：人类脑成像相关研究**不等于**人工网络已实现真正自发思维；第十轮 Exp B1 与复核证实稳态 WC 在零外输入 50 步后归零、早期痕迹即可解释后续选择。 | 低（CPU） | **审慎检验（方向 B）**：将“直接读记忆替代动力学”列为硬对照，重点测何时值得唤醒 9B 模型。 |
| **05. 后继特征与无监督技能发现** | Barreto et al. (2017) Successor Features; Eysenbach et al. *DIAYN* (ICLR 2019); Park et al. *METRA* (ICLR 2024) | [arXiv:1802.06070](https://arxiv.org/abs/1802.06070) | 状态转移特征期望 $\psi(s,a)$ 与偏好权重解耦，支持跨环境迁移 | **第十轮复核警示**：Exp A1 特征均值基线竟以 `92.97%` 胜过慢权 `90.63%`！表明简单统计常能替代未受动作/对象置换考验的特征权重。 | 低（CPU） | **方向 A 必过考验**：所有核心必须显式击败**特征均值、频率统计、动作乱序**三大简单基线。 |
| **06. 潜空间推理（COCONUT）及独立批判** | Hao et al., *Training LLMs to Reason in a Continuous Latent Space* (COLM 2025 / arXiv:2412.06769) | [facebookresearch/coconut](https://github.com/facebookresearch/coconut) | 将末层隐态直接回送作连续思维词元 | **独立反例批判**：社区对照实验（pause-token 基线）指出收益很大程度源于多阶段课程而非循环隐态本身，且长度外推（OOD）脆弱、需重训主干。 | 高（多卡） | **不重训主干（止损）**；方向 E 改用**零槽位 KL 正则化中层残差**并用真实运行态状态驱动。 |
| **07. 代理记忆与冲突感知（A-Mem / STALE / MemGPT）** | Xu et al., *A-Mem* (NeurIPS 2025); *From RAG to Memory* (ICML 2025); *Memory in the Age of AI Agents* (2025); STALE 冲突记忆 (2026) | [WujiangXu/A-mem](https://github.com/WujiangXu/A-mem) · [Shichun-Liu/Agent-Memory-Paper-List](https://github.com/Shichun-Liu/Agent-Memory-Paper-List) | 主动卡片链接、情景/语义分层、显式冲突检测与陈旧前提失效机制 | **核心失败模式**：把模型猜测写回事实库会造成自我强化幻觉回音室（第九轮 Exp06 93.4% 污染；第十轮 Exp G2 空白房间虚构疲惫日记）。 | 低（CPU+SQLite） | **核心采用（方向 F + 运行时）**：强制**来源隔离记忆分区**（观察事实/外部信息/猜测/计划/他者建议/证伪记录）。 |
| **08. 小模型元认知与步骤级自主委派** | *STEPGATE / Uncertainty-Aware Step-Level Handoff for SLM Agents* (2025); `llm-metacognition` / `brainception` 开源验证 | [tristan-day-research/llm-metacognition](https://github.com/tristan-day-research/llm-metacognition) · [himanshu5trpth/brainception](https://github.com/himanshu5trpth/brainception) | 基于输出熵、失败历史与循环/停滞检测动态决定自做、等待或委派强模型 | **反例/局限**：固定难度阈值自动调 GPT 只是硬编码工程路由，不是模型自身求助意图；需分离“模型自主表述求助意图”与“实际外部执行”。 | 低–中 | **核心采用（方向 G + 运行时）**：记录原始求助意图、能力自估更新、以及对外部返回冲突结果的质疑/拒收。 |

---

## 二、第十一轮架构定位（不做大而空的理论堆砌）

结合上述前沿与反例，本轮确立**“双层解耦 + 严格来源隔离 + 反例先行”**策略：
1. **底层通用认知核心（`CognitiveCoreV2`）**：纯连续向量接口、零环境专属分支，显式拆分**实体特征偏好 vs 动作槽位偏好**、**转移因果模型 vs 访问频率**、**异方差偶然方差 vs 可约认识论分歧**，支持跨异构环境携带状态连续迁移；
2. **上层持久化个体运行时（`ZeroBot-Individual-01`）**：部署于独立 Ubuntu 目录与端口（`18701`），接入真实在线 **`01-ai/Yi-1.5-9B`**（只读 `/v1/completions`）与来源隔离 SQLite 记忆、无引导日常公开信息流、预算化唤醒调度、循环检测、自主委派意图日志与离线降级机制，在真实墙钟时间里持续运行并接受 15 项故障注入验收。
