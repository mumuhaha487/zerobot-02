# Round 13 Resume & Reproducibility Guide (`RESUME.md`)

## 1. Repository & Branch Location

- **GitHub Repository**: `https://github.com/mumuhaha487/zerobot-02`
- **Round 13 Branch**: `round13-experience-choice`
- **Research Directory**: `research/round13_experience_choice/`
- **Round 11 / 12 Baselines (Untouched)**:
  - `main`: `f251bf76fbda6665a9494d2b564520742143ca4b`
  - `round12-memory-flow-audit`: `b2f9e0e85a7a89e9fe25fe80104668cdb28429f1`
- **Local Audit Handoff Mirror (Outside Repo)**: `../ZeroBot-R13-audit/` (sanitized copies of `audit/<batch>/blind.jsonl` and `map.jsonl`; auditor may deposit `findings-<batch>.json` there).

---

## 2. Ubuntu Isolated Service (`zerobot-individual-01-r13.service`)

- **Directory**: `~/zerobot-individual-01-r13/`
- **Loopback Read-Only Observer**: `http://127.0.0.1:18703` (ZERO public ports, ZERO admin write endpoints)
  - `GET /health`
  - `GET /api/status`
  - `GET /api/budget`
  - `GET /api/queue`
  - `GET /api/jobs`
  - `GET /api/decisions`
  - `GET /api/events`
  - `GET /api/retained`
  - `GET /api/milestones`
- **Databases & Logs**:
  - `~/zerobot-individual-01-r13/data/initial_r11_hot_backup.sqlite3` (immutable online read-only hot backup of `18701`)
  - `~/zerobot-individual-01-r13/data/r13_individual.sqlite3` (channel-separated WAL store: `ops_telemetry` vs `experience_events` vs `model_self_retained_items` vs `decision_chain_log`)
  - `~/zerobot-individual-01-r13/data/r13_shared_budget.sqlite3` (single authoritative persistent rolling-3600s budget ledger dynamically deducting unmodified `18702` read-only)
  - `~/zerobot-individual-01-r13/data/r13_job_queue.sqlite3` (persistent multi-hour experiment queue with per-call disk flush & in-flight reconciliation)
  - `~/zerobot-individual-01-r13/data/r13_runtime.log` (rotating log, 2 MB × 4 backups)
- **Control File (Pause / Resume / Safe-Stop without Editing Code)**:
  - `~/zerobot-individual-01-r13/data/control.json`
  - Keys: `{"paused": false, "stop_requested": false, "queue_enabled": true, "natural_llm_enabled": true}`
- **Zero-Touch Verification**:
  - Production `18600` (`/workspace/zerobot-02`), Original `18701` (`zerobot-individual-01.service`), and R12 Replica `18702` (`zerobot-individual-01-r12-replica.service`) are strictly untouched.

---

## 3. Exact Commands to Reproduce & Resume

### Run Unit Tests (Zero 9B Tokens)
```powershell
python -B -m unittest discover -s research/round13_experience_choice/tests_r13 -v
```

### Run Offline Mechanisms A–D, Prefix Generalization, Fair Overlap & Crash Recovery Suite (Zero 9B Tokens)
```powershell
python -B research/round13_experience_choice/experiments_r13/run_offline_r13_suite.py
```

### Rebuild Verified Multi-Hour Queue Manifest (Zero 9B Tokens)
```powershell
python -B research/round13_experience_choice/experiments_r13/build_queue_batches.py
```

### Enqueue Manifest Idempotently on Ubuntu (Never Duplicates Existing `job_id`)
```powershell
python -B research/round13_experience_choice/deployment_r13/enqueue_ubuntu_manifest.py
```

### Export Frozen Sanitized Audit Batch (`blind.jsonl` + `map.jsonl`) & Live Snapshot
```powershell
python -B research/round13_experience_choice/experiments_r13/export_audit_batch.py --batch-name batch_01 --batch-ids batch_01_format_audit --include-natural
```

### Inspect Live Ubuntu Service (Read-Only)
```bash
systemctl --user status zerobot-individual-01-r13.service --no-pager
curl -sS http://127.0.0.1:18703/api/status
curl -sS http://127.0.0.1:18703/api/queue
curl -sS http://127.0.0.1:18703/api/budget
```

### Safe Stop / Restart on Ubuntu
```bash
systemctl --user restart zerobot-individual-01-r13.service
# or safe stop:
systemctl --user stop zerobot-individual-01-r13.service
```
