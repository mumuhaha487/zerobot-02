# Round 13 Resume, Rollback & Reproducibility Guide (`RESUME.md`)

## 1. Repository, Branch & Audit Handoff Paths

- **Repository**: `https://github.com/mumuhaha487/zerobot-02`
- **Branch**: `round13-experience-choice` (do NOT roll back to `main` or `round12-memory-flow-audit`)
- **Research Directory**: `research/round13_experience_choice/`
- **Protocol & Amendment**:
  - Historical original protocol (unchanged): `RESEARCH_PROTOCOL_R13.md` (`a9b3c2b`)
  - Decoupled scheduling amendment (v2 boundary): `PROTOCOL_AMENDMENT_01_OFFLINE_NATURAL_DECOUPLING.md` (`d3f3134`)
- **Local Audit Mirror (Outside Repo)**: `../ZeroBot-R13-audit/` (exact mirrors of `audit/batch_01..batch_05` and `audit/natural_t30m`; execution agent reads any `findings-<batch>.json` strictly as data).

---

## 2. Ubuntu Live Services (Both Loopback-Only, Zero Public Admin Ports)

1. **Natural Observation Daemon (`zerobot-individual-01-r13.service`)**:
   - Version: `round13.daemon.v2` (`127.0.0.1:18703`)
   - Scope: Natural observation ONLY (`r13_individual.sqlite3`, `r13_shared_budget.sqlite3` strictly `<= 12 calls/h & 2400 tok/h`, `18701` reserve `>= 2/400`, real wall-clock milestones `T+6h..T+7d`).
   - Control file: `~/zerobot-individual-01-r13/data/control.json` (`paused`, `stop_requested`, `natural_llm_enabled`).
   - Observer endpoints: `GET /health`, `/api/status`, `/api/budget`, `/api/decisions`, `/api/events`, `/api/retained`, `/api/milestones`.
2. **Dedicated Offline Queue Worker (`zerobot-r13-offline-worker.service`)**:
   - Version: `round13.offline_worker.v2` (`127.0.0.1:18704`)
   - Scope: Continuous back-to-back frozen-input offline queue (`r13_job_queue.sqlite3`, `r13_offline_usage.sqlite3`, `concurrency=1`, atomic conditional claim, yields to `natural_priority.flag`, **NEVER opens or writes `r13_individual.sqlite3`**).
   - Control file: `~/zerobot-individual-01-r13/data/offline_control.json` (`paused`, `stop_requested`).
   - Observer endpoints: `GET /health`, `/api/status`, `/api/queue`, `/api/jobs`, `/api/usage`, `/api/attempts`.
3. **Pre-v2 Verified Rollback Backup**:
   - Stored on Ubuntu at `~/zerobot-individual-01-r13/data/pre_v2_rollback_backup/` (`r13_individual.sqlite3`, `r13_job_queue.sqlite3`, `r13_shared_budget.sqlite3`, all `PRAGMA integrity_check == ok`).
4. **Zero-Touch Instances**: `18600` (production), `18701` (`ZeroBot-Individual-01`), `18702` (`R12 replica`) are strictly untouched.

---

## 3. Exact Reproducible Commands

```powershell
# 1. Run all 12 unit & v2 concurrency/isolation tests (0 9B tokens)
python -B -m unittest discover -s research/round13_experience_choice/tests_r13 -v

# 2. Verify 100% blind/map reconciliation & zero privacy leaks across all frozen audit packs
python -B research/round13_experience_choice/experiments_r13/exp_audit_reconciliation_check.py

# 3. Run offline Mechanisms A-D, prefix generalization, fair overlap & crash recovery suite (0 9B tokens)
python -B research/round13_experience_choice/experiments_r13/run_offline_r13_suite.py
python -B research/round13_experience_choice/experiments_r13/exp_counterfactual_replay_and_ablation.py
python -B research/round13_experience_choice/experiments_r13/eval_mechanism_e_ablation.py

# 4. Enqueue any new pre-approved offline manifest onto Ubuntu (idempotent by job_id)
python -B research/round13_experience_choice/deployment_r13/enqueue_ubuntu_manifest.py --manifest <manifest.json>

# 5. Export frozen sanitized audit batch from live Ubuntu 18703/18704
python -B research/round13_experience_choice/experiments_r13/export_audit_batch.py --batch-name <batch> --batch-ids <id1> <id2>
```

```bash
# Ubuntu read-only status & safe control
systemctl --user status zerobot-individual-01-r13.service zerobot-r13-offline-worker.service --no-pager
curl -sS http://127.0.0.1:18703/api/status
curl -sS http://127.0.0.1:18704/api/status
curl -sS http://127.0.0.1:18704/api/usage
```
