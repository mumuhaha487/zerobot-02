# ZeroBot-02 第十轮研究：从经历驱动的个体分化，到通用认知核心与开放式自发观察

本目录包含 ZeroBot-02 第十轮研究的完整双阶段预注册协议、第九轮独立复核修正、五大局部机制方向（方向 A–E + 方向 F 扩展文献地图）以及响应补充纠偏指令新增的**方向 G（单一冻结通用核心跨 4 类异构环境 + 真实冻结 LLM 无选项多轮开放式观察）**共 **10 项已执行实验**的源码、原始逐种子/逐场景数据、模块调用与状态更新遥测日志、统计与 AST 审计测试套件及复现工具。

> **双阶段实验前预注册与防自欺纪律**：
> - **第一阶段协议提交（Protocol Commit 1）**：`e2ee880ed273790a0fd722a808b074d5e41c1278` — 在运行任何 `20000..20731` 留出种子前锁定 `RESEARCH_MAP.md`、`HYPOTHESES.md` 及 Part I 全部 8 项实验源码与审计测试。
> - **第二阶段补充纠偏协议提交（Protocol Commit 2）**：`319fda5a78705e3c761823072ca8c389483e1c25`（加运行前纯遥测参数名修正 `6b086a4b8d19135700e4db7ddc6ee006e41fd6ec`） — 在运行任何 `20800..20911` 留出种子前锁定领域无关通用核心 `core/universal_predictive_core.py`、`expG1`、`expG2`、补充假设 `H-G1/H-G2` 及 AST 静态零环境分支测试。
> - 第十轮全部正式留出种子 `20000..20911` 与开发种子 `300..399`、第九轮种子 `9100..9831` 及独立复核种子 `19500..19563` 严格零交集。
> - 本目录已全面去敏，不包含任何 API 密钥、令牌、私人数据、本地绝对路径或模型权重文件。

---

## 核心交付文档导航（15 项必交付项全齐）

| 文档 / 目录 | 内容说明 |
| --- | --- |
| [ROUND_SUMMARY.md](ROUND_SUMMARY.md) | 10 项已执行 + 2 项未执行实验全景表、真实正负结果与严格结论边界 |
| [RESEARCH_MAP.md](RESEARCH_MAP.md) | 方向 F 扩展跨领域文献地图（Pólya 坛、聚类平衡 SNN、稳态缩放、动态神经场、RAF、再巩固、计算精神科学、激活引导批判） |
| [HYPOTHESES.md](HYPOTHESES.md) | 双阶段实验前预注册假设、竞争基线、评价指标与严格证伪条件（含补充 `H-G1/H-G2`） |
| [ROUND9_CORRECTIONS.md](ROUND9_CORRECTIONS.md) | 针对第九轮独立复核的 8 项问题闭环修正与新留出种子复验 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Part I（8 项局部机制探针）与 Part II（2 项通用核心/开放观察）完整方案与实测表（含 90 项全局 Holm 校正） |
| [RESULTS.json](RESULTS.json) | 机器可读完整汇总统计（10 项已执行 + 2 项 `not_executed`，90 项全局校正，全量文件 SHA-256） |
| `raw_results/` | 全部 10 份原始逐种子/逐场景 JSON（含 `expD1/D2/G2` 真实冻结 LLM 原始文本与 `expG1` 开放行为轨迹） |
| [FAILURE_REPORT.md](FAILURE_REPORT.md) | 10 项正式失败/证伪记录（含 `expG1` 通用核心海市蜃楼陷阱与 `expG2` 零沉默僵死）+ Part I 局部特化局限自我审计 |
| [UNEXPECTED_FINDINGS.md](UNEXPECTED_FINDINGS.md) | 8 项未提前预料的探索性发现（严格标注事后探索属性，不冒充正式证实） |
| [MECHANISM_ATTRIBUTION.md](MECHANISM_ATTRIBUTION.md) | 逐项拆解局部机制 vs 通用核心、人工先验、学习贡献、简单规则对比与完整 `RunTelemetry` 实测表 |
| [AUDIT_INDEX.md](AUDIT_INDEX.md) | 独立代码审核定位索引（精确类/函数/真值/奖励/提示词/钩子/统计行号与 SHA-256[:16]） |
| [NEXT_ROUND.md](NEXT_ROUND.md) | 第十一轮 4 条高杠杆通用化攻关方向与 3 条止损路线 |
| [verify_repro.py](verify_repro.py) | 独立核验全部 10 份原始文件 SHA-256 及 7 项确定性 CPU 实验首尾留出种子逐位复现 |
| [tests/test_round10_audit.py](tests/test_round10_audit.py) | 10 项审计单元测试（含修正 JSD、种子隔离、模块可达性、AST 零环境分支验证、零奖励防泄露与确定性） |

---

## 源码架构概览

- **领域无关通用核心（`core/`）**：[core/universal_predictive_core.py](core/universal_predictive_core.py) — 单一冻结 `UniversalPredictiveCore`（经 AST 测试验证零环境导入、零世界专属标识），原封不动复用至 4 类异构环境。
- **主控与公共组件**：[run_all.py](run_all.py) · [verify_repro.py](verify_repro.py) · [analyze_results.py](analyze_results.py) · [generate_audit_index.py](generate_audit_index.py) · [common/stats.py](common/stats.py) · [common/telemetry.py](common/telemetry.py)
- **10 项实验模块（`experiments/`）**：
  - *Part I（局部机制探针与 R9 修正）*：`expR9_corrections.py`、`expA1_differentiation_phase_diagram.py`、`expA2_aversive_vigilance_decoupling.py`、`expB1_zero_input_spontaneous.py`、`expC1_non_degenerate_ideation.py`、`expD1_llm_dynamical_and_replay.py`、`expD2_llm_nontext_adapter_midlayer.py`、`expE1_autonomous_purpose_lifecycle.py`
  - *Part II（补充纠偏通用核心与无选项开放式观察）*：`expG1_universal_core_cross_env.py`、`expG2_open_ended_llm_agency.py`

---

## 运行环境与离线复现命令

- **已验证环境**：Windows 11 / CPython 3.12.10 / `numpy==2.5.4` / `scipy==1.18.1` / `torch==2.15.0+cpu` / `transformers==4.57.6`（`CUDA: False`）。
- **真实开源语言模型（`expD1 / expD2 / expG2`）**：`Qwen/Qwen2.5-0.5B-Instruct`（494,032,768 参数，100% 冻结，`model.safetensors` SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`），缓存至标准 HF 目录 `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/<rev>/`。

```bash
# 1. 运行 10 项统计正确性、模块可达性、AST 领域无关性与确定性审计测试
python -B research/round10_autonomous_cognition/tests/test_round10_audit.py -v

# 2. 复跑 7 项纯 CPU 低成本实验（含 expG1 跨 4 异构环境通用核心，无需 LLM 权重）
python -B research/round10_autonomous_cognition/run_all.py --low-cost-only

# 3. 复跑 3 项真实 Qwen/Qwen2.5-0.5B-Instruct 实验（expD1 + expD2 + expG2，纯 CPU）
python -B research/round10_autonomous_cognition/run_all.py --llm-only

# 4. 仅复跑第二阶段补充纠偏方向 G（expG1 + expG2）
python -B research/round10_autonomous_cognition/run_all.py --supplemental-only

# 5. 校验全部 10 份原始文件 SHA-256 与首尾留出种子逐位复现
python -B research/round10_autonomous_cognition/verify_repro.py
```
