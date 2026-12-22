# ZeroBot-02 第九轮研究：数字生命内源动力、自发思考与自主目的形成

本目录包含 ZeroBot-02 第九轮**跨领域广度探索**的完整文档、预注册假设、8 项机制独立实验源码、原始逐种子实验数据、机器可读结果与独立代码审核索引。全部实验均基于 32 个独立留出世界种子（共 256 个独立世界、65 项 Holm-Bonferroni 校正配对检验）在 CPU 上确定性运行，并通过 SHA-256 与逐位复现核验。

> **致审核者与外部模型**：本目录全部内容已去敏且不含任何私钥、令牌或本地私密数据。建议按下方顺序阅读核心 Markdown 文档，或直接通过 [AUDIT_INDEX.md](AUDIT_INDEX.md) 按精确文件与行号核查源码。

---

## 核心交付文档索引

| 文档 | 内容说明 |
| --- | --- |
| [ROUND_SUMMARY.md](ROUND_SUMMARY.md) | 最终研究摘要与 10 列全方向横向汇总表（含已验证、部分证伪与未执行项） |
| [RESEARCH_MAP.md](RESEARCH_MAP.md) | A–H 八大领域 16 条候选机制全景地图、文献/反例审查、历史 R1–R8 与运行时边界核查、Q7 意识边界 |
| [HYPOTHESES.md](HYPOTHESES.md) | 预注册假设 H1–H8、定量预测、替代解释与严格证伪条件 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 8 项实验（Exp 01–Exp 08）的架构、对照设计、实测数据表与真实证伪归因 |
| [RESULTS.json](RESULTS.json) | 机器可读完整汇总统计（含 65 项实验内与全局 Holm-Bonferroni $p$ 值及未执行项声明） |
| [LIMITATIONS.md](LIMITATIONS.md) | 5 项失败/部分证伪案例根因剖析、CPU/9B 边界、未排除替代解释与反过度解释红线 |
| [NEXT_ROUND.md](NEXT_ROUND.md) | 淘汰止损清单、第十轮 P0–P3 优先级研究清单与四层解耦 V3 架构蓝图 |
| [AUDIT_INDEX.md](AUDIT_INDEX.md) | 纯客观代码审核索引（精确类/函数/奖励/真值/对照行号、SHA-256 指纹与复现命令） |

---

## 实验源码与原始数据

- 总入口与统计校验：[run_all.py](run_all.py) · [common/stats.py](common/stats.py) · [tests/test_invariants.py](tests/test_invariants.py) · [verify_repro.py](verify_repro.py) · [analyze_results.py](analyze_results.py) · [generate_audit_index.py](generate_audit_index.py)
- 8 项实质机制差异实验（`experiments/`）：
  1. [exp01_intrinsic_drivers.py](experiments/exp01_intrinsic_drivers.py) — 暗室 × 噪声电视 × 可学/漂移生态中的 6 种内在驱动对照（含贝叶斯 EFE 意外暗室陷阱证伪）
  2. [exp02_drive_differentiation.py](experiments/exp02_drive_differentiation.py) — 异稳态后继表征 SR 次级驱动分化、饱和后保持、死胡同撤离与慢权移植
  3. [exp03_spontaneous_dynamics.py](experiments/exp03_spontaneous_dynamics.py) — 静默流连续吸引子 vs 96 神经元 LIF-SNN vs 定时 Cron vs 阈值 FSM vs 泊松噪声 + 状态交换
  4. [exp04_zeigarnik_tension.py](experiments/exp04_zeigarnik_tension.py) — 蔡格尼克未闭合张力 + 进度门控习惯化刹车 vs 无刹车强迫性反刍
  5. [exp05_affective_divergence_values.py](experiments/exp05_affective_divergence_values.py) — Berridge 三通道喜恶/显著性解离、双克隆分化、陌生迁移与抗谄媚/客观证据更新
  6. [exp06_associative_replay_ideation.py](experiments/exp06_associative_replay_ideation.py) — 现代 Hopfield + Need×Gain 离线联想自发发现新问题（L1–L3）与回音室自强化崩塌
  7. [exp07_metacognitive_delegation.py](experiments/exp07_metacognitive_delegation.py) — 贝叶斯自我能力模型、自主学习需求、外部专家委派（L4–L6）与奖励泄露反例
  8. [exp08_integrated_agency_ablation.py](experiments/exp08_integrated_agency_ablation.py) — 多机制解耦集成架构、单模块损毁（暴露分岔休克）、反“口头剧场”审计与跨体状态交换
- 原始逐种子结果（`raw_results/`）：`exp01_intrinsic_drivers.json` 至 `exp08_integrated_agency_ablation.json`（完整记录全部 256 个独立世界的逐臂原始指标）。

---

## 一键离线复现与核验

在仓库根目录执行（仅需 Python 3.12 + NumPy + SciPy，全程约 47 秒，不联网、无 GPU 依赖）：

```bash
python -B research/round9_endogenous_agency/tests/test_invariants.py -v
python -B research/round9_endogenous_agency/run_all.py
python -B research/round9_endogenous_agency/verify_repro.py
python -B research/round9_endogenous_agency/analyze_results.py
```
