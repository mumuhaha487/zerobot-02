# Round 13 Protocol Amendment 01 — Decoupling Offline Controlled Experiments from Natural Observation Rate Limits

- **Amendment UTC**: `2026-12-23T09:28:00Z`
- **Prior Protocol Preserved Intact**: `RESEARCH_PROTOCOL_R13.md` (commit `a9b3c2b`, kept unchanged as historical record)
- **Pre-Amendment Boundary Commit**: `8108d625782a197e747a138c1b10781d1ea3df47` (`round13.daemon.v1` / `v1.1`)
- **Post-Amendment Code Version**: `round13.daemon.v2` (natural observation only) + `round13.offline_worker.v2` (independent continuous offline queue worker)

---

## 1. Exact Scope & Verified Source of Rate Limits

Read-only inspection of the Ubuntu server and `/workspace/zerobot-02/zerobot/llm/` at `2026-12-23T09:25:53Z` established:
1. The Ubuntu host has no local GPU (`nvidia-smi` unavailable); `01-ai/Yi-1.5-9B (v18)` is served by the project's private self-hosted `/v1/completions` HTTPS endpoint (observed single-call latency `3.2s–7.9s`, `0` HTTP 429 errors across all 20 prior R13 calls).
2. `/workspace/zerobot-02/zerobot/llm/` contains **no** hardcoded provider rate limit; the `12 calls/h & 2400 tokens/h` ceiling originated solely from Round 11/12's natural-observation research budget policy.
3. Because the self-hosted inference backend is shared across production (`18600`), original (`18701`), R12 (`18702`), and R13 (`18703`), offline execution still respects shared hardware capacity via single concurrency (`concurrency=1` default), explicit natural-priority yielding, and adaptive HTTP 429/5xx backoff — **not** by throttling frozen-input offline experiments under the natural-observation hourly cap or 25-second tick loop.

---

## 2. Clean Old vs New Scheduling Boundary

| Track | Pre-Amendment (`<= 8108d62`, Jobs 1–14) | Post-Amendment (`v2`, Jobs 15+) |
|---|---|---|
| **Natural Observation (`18703`)** | `r13_daemon.py` (`v1/v1.1`), shared `12/h, 2400 tok/h` (`r13_shared_budget.sqlite3`), `25s` real tick | **Unchanged natural rules & real timeline**: `r13_daemon.py` (`v2`, natural-only), `r13_shared_budget.sqlite3` (`<=12/h, 2400 tok/h`, `18701` reserve `>=2/400`), real wall-clock ticks (`T+6h..T+7d`), **priority over offline worker** |
| **Offline Frozen-Input Queue** | Coupled inside `r13_daemon.py` `step_queue_once()` (25s tick + shared hourly budget + held daemon lock) | **Dedicated `zerobot-r13-offline-worker.service` (`127.0.0.1:18704`, `v2`)**: continuous back-to-back execution (`concurrency=1`), separate `r13_offline_usage.sqlite3`, atomic conditional claim (`worker_id`, `attempt_id`, `heartbeat_at`), yields to natural priority, **zero writeback to `r13_individual.sqlite3`** |
| **Offline Non-LLM Compute** | Immediate parallel execution | Unchanged: immediate parallel execution |
| **Zero-Touch Instances (`18600`, `18701`, `18702`)** | Untouched | **Strictly untouched** |

---

## 3. Time-Axis & Drift Audit (Amendment Item 4)

- **Wall-Clock Time vs Logical Time**:
  - Real natural observation (`18703` natural track, `18701`, `18702`) runs strictly on real wall-clock time (`simulated_seconds = 0.0`).
  - Frozen-input offline trials in `queue_jobs` freeze `prompt_sent_exact`, `retrieved_mem_ids`, `temperature`, `max_tokens`, and `stop_sequences` at enqueue time; **zero wall-clock wait duration is injected into offline prompts, retrieval decay, or model parameters** (verified by static inspection of `build_queue_batches.py` and `selection_mechanisms.py`).
  - Multi-step simulated consequence/cooldown/forgetting chains (e.g., sandbox branches) advance in causal order with explicit logical timestamps and are tagged `simulated_logical_time` (never presented as real wall-clock duration).
- **Pre- vs Post-Amendment Accounting**:
  - Already-completed `Jobs 1–14` (`batch_01_format_audit` `6/6`, `batch_02_first_pair_P01` `7/7`, `batch_02b_P01_no_history_raw` `1/2`) are preserved untouched and tagged with `runner_version = pre_amendment_v1` in reconciliation reports; `Jobs 15+` record `runner_version = round13.offline_worker.v2` plus full per-stage timestamps (`enqueued_at`, `claimed_at`, `sent_at`, `completed_at`, `flushed_at`, `queue_wait_sec`, `inference_sec`, `wait_reason`).
