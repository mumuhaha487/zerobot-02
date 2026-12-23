# Round 13 Independent Audit Index (`AUDIT_INDEX_R13.md`)

> **Branch**: `round13-experience-choice`  
> **Prior Baselines (Untouched)**: `main` (`f251bf76fbda6665a9494d2b564520742143ca4b`), `round12-memory-flow-audit` (`b2f9e0e85a7a89e9fe25fe80104668cdb28429f1`).  
> **Note for Independent Auditors**: Inspect `audit/<batch>/blind.jsonl` BEFORE opening `audit/<batch>/map.jsonl`, `STATUS.md`, or `raw_results_r13/analysis_*.json`.

---

## 1. Chronological Freeze & Amendment Lineage

| Stage | Commit | Contents Frozen |
|---|---|---|
| Stage 1 (Protocol) | `a9b3c2b` | `RESEARCH_PROTOCOL_R13.md`, `FIELD_DELTA_FROM_R12.md` |
| Stage 2 (Core Freeze v1) | `e4b237b` | `core_r13/*`, `deployment_r13/*`, `tests_r13/test_r13_core.py` (frozen BEFORE post-freeze dataset) |
| Stage 3 (v1.1 + Dataset) | `fd84d56` | `data_r13/fresh_heldout_pairs.json`, `r13_queue_manifest_v1.json`, `v1.1` Mech C & Delegation v3 fixes (with `offline_r13_suite_v1_initial_catches.json` preserved!) |
| Stage 4 (Batch 01) | `c8ef4fe` | `audit/batch_01/`, `exp_counterfactual_replay_and_ablation.py` |
| Stage 5 (Mech E Freeze) | `f8a5a47` | `core_r13/mechanism_e.py`, `tests_r13/test_mechanism_e.py` (frozen BEFORE v2 held-out), `audit/natural_t30m/` |
| Stage 6 (v2 Held-Out) | `065442b` | `data_r13/heldout_validation_v2_6pairs.json`, `eval_mechanism_e_ablation.py`, `mechanism_e_ablation_and_v2_heldout.json` |
| Stage 7 (Batch 02) | `8108d62` | `audit/batch_02/`, `r13_p01_falsification_manifest.json` |
| **Stage 8 (Amendment 01 & v2 Cutover)** | **`d3f3134`** | **`PROTOCOL_AMENDMENT_01_OFFLINE_NATURAL_DECOUPLING.md`, `offline_queue_worker.py`, atomic `persistent_queue.py`, `LocalBackendPriorityCoordinator`, `OfflineUsageLedgerV13`, `deploy_r13_v2_cutover.py`, `test_v2_decoupled_scheduling.py`** |
| Stage 9 (Batch 03 — Wave 1 72/72) | `ea8409b` | `audit/batch_03/` (59/59 complete), `r13_wave2_manifest_v2.json`, `analysis_wave1_72jobs.json` |
| Stage 10 (Batch 04 — Wave 2 71/71) | `8bb1391` | `audit/batch_04/` (71/71 complete), `r13_wave3_manifest_v1.json`, `analysis_wave2_143jobs.json` |
| Stage 11 (Batch 05 — Wave 3 24/24) | HEAD | `audit/batch_05/` (24/24 complete), `analysis_wave3_167jobs.json`, updated `STATUS.md`, `RESUME.md`, `AUDIT_INDEX_R13.md` |

---

## 2. Frozen Blind / Unblind Audit Packs (`170` Unique Random IDs, `all_ok=true`)

| Batch | Blind File | Unblind Map | Rows (Done / Pending at Freeze) | Scope |
|---|---|---|---:|---|
| `batch_01` | `audit/batch_01/blind.jsonl` | `audit/batch_01/map.jsonl` | `7` (`5 / 2`) | Format audit `FMT_ZH_01` (4/4) + Natural #1 + 2 quiet pending markers |
| `natural_t30m` | `audit/natural_t30m/blind.jsonl` | `audit/natural_t30m/map.jsonl` | `2` (`2 / 0`) | Natural observation Calls #1–#2 at `T+30m` |
| `batch_02` | `audit/batch_02/blind.jsonl` | `audit/batch_02/map.jsonl` | `7` (`5 / 2`) | `P01` 4-way pair + distractor + 2 decode-variance pending markers |
| `batch_03` | `audit/batch_03/blind.jsonl` | `audit/batch_03/map.jsonl` | `59` (`59 / 0`) | `P01` prior falsifications + `P02..P12` + 4 single-turn sandbox sets (Wave 1 complete) |
| `batch_04` | `audit/batch_04/blind.jsonl` | `audit/batch_04/map.jsonl` | `71` (`71 / 0`) | Post-freeze `V01..V06` priors/Mech E/IDF + `REV01..04` + `EXP01..03` + 12 two-turn sandboxes |
| `batch_05` | `audit/batch_05/blind.jsonl` | `audit/batch_05/map.jsonl` | `24` (`24 / 0`) | Wave-3 cross-turn vs Turn-2-only falsifications + 2 open uncertainty probes |

All 6 packs are mirrored identically outside the repo at `../ZeroBot-R13-audit/<batch>/`.

---

## 3. Core Source Entrypoints

- `core_r13/r13_daemon.py` — Natural observation daemon (`round13.daemon.v2`, `127.0.0.1:18703`, natural-only)
- `core_r13/offline_queue_worker.py` — Decoupled continuous offline worker (`round13.offline_worker.v2`, `127.0.0.1:18704`)
- `core_r13/persistent_queue.py` — Atomic `BEGIN IMMEDIATE` queue with `worker_id`, `attempt_id`, `job_attempts`, live-PID reconciliation
- `core_r13/budget_v13.py` — `SharedBudgetGovernorV13` (natural), `LocalBackendPriorityCoordinator`, `OfflineUsageLedgerV13`, `DecoupledOfflineYi9BClientV13`
- `core_r13/channel_store.py` — Channel-separated SQLite WAL store (`ops_telemetry` vs `experience_events` vs `model_self_retained_items` vs `decision_chain_log`)
- `core_r13/selection_mechanisms.py` & `core_r13/mechanism_e.py` — Mechanisms A, B, C, D, E + pure corpus-IDF + unified baselines
- `core_r13/delegation_v3.py` — Generalized delegation parser v3 & isolated read-only local agent
- `core_r13/sandbox_env.py` — Isolated verifiable consequence-branching sandbox (`local_sandbox_env`)
