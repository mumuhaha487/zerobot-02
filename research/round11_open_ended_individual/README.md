# ZeroBot-02 Round 11 — Open-Ended Autonomous Cognition & Persistent Individual (`ZeroBot-Individual-01`)

本目录保存 ZeroBot-02 第十一轮完整研究协议、统一认知核心 `CognitiveCoreV2`、来源隔离记忆 `EpistemicMemoryStore`、简单替代基线、真实语言模型与只读委派适配器、Ubuntu 常驻运行个体源码、6 项正式留出实验及原始数据、自动化测试与独立审计复现工具。

> **基线与隔离**：基于第十轮最终提交 `8f487acdb0fa13114e13a94c6c1959c0ff58aca7` 开展于独立分支 `round11/open-ended-individual`，对第九轮、第十轮历史档案及既有生产系统 `/workspace/zerobot-02` 零改动。

---

## 快速复现与审计入口

```bash
# 1. 一键校验全部 6 项实验原始结果 SHA-256 与确定性数值抽查（预期 6/6 PASS）
python -B research/round11_open_ended_individual/verify_repro.py

# 2. 运行全部 8 项单元测试（含 AST 领域无关扫描、来源隔离、反例防作弊与 15 项工程故障注入）
python -B -m unittest discover -s research/round11_open_ended_individual/tests -v

# 3. 刷新全目录源码 AST 行号与 SHA-256 定位索引
python -B research/round11_open_ended_individual/generate_audit_index.py
```

---

## 核心交付物导航

### 1. 研究总览、协议与独立审计
- [`ROUND_SUMMARY.md`](ROUND_SUMMARY.md) — 本轮全部方向实测汇总与核心结论边界
- [`AUDIT_INDEX.md`](AUDIT_INDEX.md) — 面向独立审核窗口的纯定位代码索引（含文件、行号、SHA-256 与复现命令）
- [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md) — 阶段冻结策略、种子隔离区间（`30100..30661`）与防自欺规范
- [`HYPOTHESES.md`](HYPOTHESES.md) — 实验前预注册假设、对照与证伪条件（冻结提交 `718011b`）
- [`ROUND10_CORRECTIONS.md`](ROUND10_CORRECTIONS.md) — 第十轮独立复核 7 项问题纳入清单
- [`RESEARCH_MAP.md`](RESEARCH_MAP.md) — 跨领域前沿文献、开源实现与反例调查
- [`TASK_PROGRESS.md`](TASK_PROGRESS.md) — 各阶段节点最终执行与证据账本

### 2. 实验、机制分析与失败/意外记录
- [`EXPERIMENTS.md`](EXPERIMENTS.md) — 6 项正式实验（`expA`–`expF`，32 项全局 Holm 检验）完整实测数据
- [`RESULTS.json`](RESULTS.json) — 机器可读汇总统计与原始文件 SHA-256
- [`raw_results/`](raw_results/) — 逐种子/逐场景完整原始 JSON（含 152 次真实 `01-ai/Yi-1.5-9B` 原始生成文本与脱敏 Ubuntu 运行快照）
- [`GENERALIZATION_REPORT.md`](GENERALIZATION_REPORT.md) — 冻结核心跨异构环境泛化评估与盲度声明
- [`SIMPLE_BASELINES.md`](SIMPLE_BASELINES.md) — 简单基线全面对抗与反向极简替代研究
- [`LLM_INTEGRATION.md`](LLM_INTEGRATION.md) — 真实 `01-ai/Yi-1.5-9B (v18)` 与白盒 `Qwen2.5-0.5B-Instruct` 耦合分析
- [`AGENT_DELEGATION.md`](AGENT_DELEGATION.md) — 自主委派意图、只读安全接口与冲突专家质疑分析
- [`MEMORY_AND_LEARNING.md`](MEMORY_AND_LEARNING.md) — 7 类认识论来源隔离记忆与抗回音室验证
- [`MECHANISM_ATTRIBUTION.md`](MECHANISM_ATTRIBUTION.md) — 七维度行为来源拆解与未排除替代解释
- [`FAILURE_REPORT.md`](FAILURE_REPORT.md) — 全部证伪假设、零结果、修复记录与未执行项
- [`UNEXPECTED_FINDINGS.md`](UNEXPECTED_FINDINGS.md) — 非预期探索性发现（严禁直接作为正式证实结论）
- [`NEXT_ROUND.md`](NEXT_ROUND.md) — 第十二轮优先级研究路线图

### 3. 架构设计、Ubuntu 常驻部署与真实运行观察
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — `CognitiveCoreV2`、`EpistemicMemoryStore` 与 `ZeroBot-Individual-01` 系统架构
- [`UBUNTU_DEPLOYMENT.md`](UBUNTU_DEPLOYMENT.md) — 独立用户态部署、只读观测、启停与检查点回退手册
- [`RUNTIME_STATUS.md`](RUNTIME_STATUS.md) — Ubuntu 实机运行核查、重启连续性与 15 项工程故障验收
- [`LONGITUDINAL_OBSERVATION.md`](LONGITUDINAL_OBSERVATION.md) — 真实墙钟观察账本（已真实到达 `T+10m`、`T+30m` 与 `36.44m` 快照，`T+1h..T+7d` 为 `pending_real_time`）

### 4. 源码目录
- `core/` — `cognitive_core_v2.py`、`memory_store.py`、`stats.py`
- `baselines/` — `simple_baselines.py`（7 类简单对照与反向极简替代体）
- `adapters/` — `llm_adapter.py`、`agent_delegation.py`、`experience_feeds.py`
- `runtime/` — `individual_daemon.py`（常驻个体守护进程与端口 `18701` 只读观测 API）
- `environments/` — `cross_env_suite.py`（4 类后冻结异构环境）
- `experiments/` — `expA` ~ `expF` 正式实验脚本
- `deployment/` — `deploy_ubuntu.py`、`zerobot-individual-01.service`
- `tests/` — `test_core_and_runtime.py`、`test_experiments_audit.py`
