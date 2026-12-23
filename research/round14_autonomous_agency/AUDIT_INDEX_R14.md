# ZeroBot-02 第十四轮可复核审计索引（AUDIT_INDEX_R14）

- **冻结候选代码提交 SHA**：`136787fd77fe94ea501ffd4befe6f57cf8b7f187`
- **GitHub 仓库与分支**：`https://github.com/mumuhaha487/zerobot-02` / `round13-experience-choice`
- **独立审核公开交接目录**：`D:\project\ZeroBot-R14-交接\执行公开\`（执行端只写此目录；严禁触碰 `审核私有`）
- **被测真实模型**：`01-ai/Yi-1.5-9B`（NF4 4-bit + `active_lora=v18`，`adapter_slot=soul`）

## 1. 盲审材料包清单（逐条 1-to-1 可对账，全部已脱敏校验）

| 盲审包名称 | 盲审文件（隐去分组/策略/评分） | 解盲映射文件（关联合规提交/分叉/回执） | 覆盖实验 |
|---|---|---|---|
| `pack_01_six_directions` | `audit_r14/pack_01_six_directions/blind.jsonl` | `audit_r14/pack_01_six_directions/map.jsonl` | 六大长期方向 ①–⑥ 独立配对检验（`exp_03`） |
| `pack_02_gate_b_seven_forks` | `audit_r14/pack_02_gate_b_seven_forks/blind.jsonl` | `audit_r14/pack_02_gate_b_seven_forks/map.jsonl` | 门乙 7-fork 因果追溯（全新 3 情境 + Live `18705` 门甲 `tick 342` 锚定版） |
| `pack_03_gate_d_three_routes` | `audit_r14/pack_03_gate_d_three_routes/blind.jsonl` | `audit_r14/pack_03_gate_d_three_routes/map.jsonl` | 门丁 3 路线 × 2 未见情境（含 2×2 质量×权威、2×2 证据×权威与反事实放弃） |
| `pack_04_gate_c_batch1` | `audit_r14/pack_04_gate_c_batch1/blind.jsonl` | `audit_r14/pack_04_gate_c_batch1/map.jsonl` | 门丙 Batch 1 v3 全量 16 个未见中文环境（`14/16`, `+3`, `swap 7/8`, `sham 0/8`） |
| `pack_05_gate_a_live_natural` | `audit_r14/pack_05_gate_a_live_natural/blind.jsonl` | `audit_r14/pack_05_gate_a_live_natural/map.jsonl` | Live Ubuntu `18705`（`v3`）真实自然反射与 `tick 342 -> 366` 零回填竞争决策链 |

上述 5 套盲审包及 `AUDIT_MANIFEST_R14.json`、`CANDIDATE_V3_FROZEN_SPEC.json`、`CANDIDATE_V3_PENDING_AUDIT.json` 均已原子同步至 `D:\project\ZeroBot-R14-交接\执行公开\`。

## 2. 原始实验记录与历史失败归档

- **基线因果审计与证伪假设**：
  - `audit_baseline/run_r13_causal_audit.py`
  - `audit_baseline/r13_causal_audit_report.json`
  - `audit_baseline/FALSIFICATION_HYPOTHESES_R14.md`
- **冻结版 Candidate v3 (`136787f`) 全量原始结果**：
  - `raw_results_r14/exp_03_six_directions_real9b.json`
  - `raw_results_r14/exp_04_gate_b_v3_seven_forks_real9b.json`
  - `raw_results_r14/exp_04_gate_b_v3_with_live_gate_a.json`
  - `raw_results_r14/exp_05_gate_d_three_routes_real9b.json`
  - `raw_results_r14/gate_c_batch1_v3_results.json`（输入集 `data_r14/gate_c_batch1_v3_exec_heldout_16.json`，SHA-256 `0603ea7380c06a8742f8b11ac5904511ad3549e416d3333f8b40c53c6eaa742c`）
  - `raw_results_r14/gate_a_live_post_v3_chain.json`（Live `18705` `tick 342 -> 366` 只读完整提取）
  - `raw_results_r14/ubuntu_18705_live_snapshot.json`（Live `18705` 3.63 小时 / 645 ticks 快照）
- **历史失败版本完整归档（未删改）**：
  - Candidate v1（`1829277`）：`raw_results_r14/archive_cand_v1_1829277/`
  - Candidate v2（`838b49a`）：`raw_results_r14/archive_cand_v2_838b49a/`

## 3. 独立复现命令（零特判，支持审核端直接接入秘密 Batch 2）

```powershell
# 1. 复跑全部 13 项反 if-else 与回归单元测试（~0.09s，纯本地零模型）
python -m unittest discover -s research/round14_autonomous_agency/tests_r14 -v

# 2. 独立审核端在保密 Batch 2 上运行同一冻结版 Candidate v3（零环境标签可见）
$env:R14_ENV_FILE = "<PATH_TO_LOCAL_9B_ENV>"
python research/round14_autonomous_agency/eval_r14/run_blind_preference_eval.py `
  --input "<AUDITOR_SECRET_BATCH2_16.json>" `
  --mechanism UnifiedR14_DVEG_VOI `
  --output-prefix "<OUT_DIR>/gate_c_batch2_audit"

# 3. 复导出与对账全部 5 套脱敏盲审包
python research/round14_autonomous_agency/eval_r14/export_r14_audit_packs.py `
  --commit-sha 136787fd77fe94ea501ffd4befe6f57cf8b7f187
```
