# ZeroBot-02 Round 12 — Memory Flow Audit, Isolated Ubuntu Replica & Open-Inquiry Blind Review

基于第十一轮复核基准 `f251bf76fbda6665a9494d2b564520742143ca4b`，在独立分支 `round12-memory-flow-audit` 与独立目录 `research/round12_memory_flow_and_open_inquiry/` 开展增量核查、隔离部署与可盲审交付。全部第十一轮及更早历史档案、原个体 `ZeroBot-Individual-01` 与生产系统 `/workspace/zerobot-02` 均未改动。

## 核心交付入口

- **盲审双文件（Item 15，逐条 SHA-256 可对账）**：
  - 盲审材料：[`BLIND_REVIEW_PACK.md`](BLIND_REVIEW_PACK.md) / [`BLIND_REVIEW_PACK.json`](BLIND_REVIEW_PACK.json)
  - 解盲映射与证据索引：[`UNBLIND_MAP_AND_EVIDENCE_INDEX.md`](UNBLIND_MAP_AND_EVIDENCE_INDEX.md) / [`UNBLIND_MAP_AND_EVIDENCE_INDEX.json`](UNBLIND_MAP_AND_EVIDENCE_INDEX.json)
- **协议与现场核查**：
  - [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md)（阶段 1 冻结）
  - [`FIELD_AUDIT_UBUNTU.md`](FIELD_AUDIT_UBUNTU.md)（原个体只读现场核查）
  - [`UBUNTU_REPLICA_AND_BUDGET_LEDGER.md`](UBUNTU_REPLICA_AND_BUDGET_LEDGER.md)（隔离副本、9B 连通性实证与共享预算账本）
- **专项实验与修复记录**：
  - [`MEMORY_FLOW_AND_WAKE_AUDIT.md`](MEMORY_FLOW_AND_WAKE_AUDIT.md)（Items 5–8）
  - [`OPEN_INQUIRY_REVISIT_DELEGATION.md`](OPEN_INQUIRY_REVISIT_DELEGATION.md)（Items 9–12）
  - [`R11_GAP_FIXES_AND_CRASH_RECOVERY.md`](R11_GAP_FIXES_AND_CRASH_RECOVERY.md)（Items 13–14）
  - [`AUDIT_INDEX_R12.md`](AUDIT_INDEX_R12.md)（代码索引、失败清单与四类状态表）
  - [`RESULTS_R12.json`](RESULTS_R12.json)（机器可读摘要与 SHA-256 清单）

## 一键核验

```bash
python -B research/round12_memory_flow_and_open_inquiry/verify_repro_r12.py
python -B -m unittest research/round12_memory_flow_and_open_inquiry/tests_r12/test_round12_suite.py -v
```
