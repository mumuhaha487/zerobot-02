# Round 12 Audit Index, Failure List & Four-Category Status Ledger (`AUDIT_INDEX_R12`)

> Pure locator, reconciliation guide, failure list, and four-category execution status ledger (Items 15 & 16). Contains zero self-grading or grand summary verdicts.

---

## 1. Branch, Baseline & Staged Commit Sequence

- **Repository**: `https://github.com/mumuhaha487/zerobot-02`
- **Round 11 Baseline (`main`)**: `f251bf76fbda6665a9494d2b564520742143ca4b`
- **Round 12 Branch**: `round12-memory-flow-audit`
- **Staged Commits**:
  1. `dfcef4fde42c6e1a3f82e1975e8221fd27c5d133` — Stage 1 Protocol & Read-Only Ubuntu Field Audit freeze (`RESEARCH_PROTOCOL.md`, `FIELD_AUDIT_UBUNTU.md`)
  2. `8f554bde2ff2b907abb08445eb2d1f169b63a580` — Stage 2 Core, Budget Governor, Multilingual Representation, 3 Retrieval Policies, Delegation v2 & Isolated Replica Daemon freeze (`core_r12/`, `deployment_r12/`)
  3. `bcad6f2a6a79987a7a271801c24cd3b6d9e3c6de` — Stage 3 Experiment Scripts, Unit Tests & Verifier freeze (`experiments_r12/`, `tests_r12/`, `verify_repro_r12.py`)
  4. `377a75c` — Stage 4 Post-Code-Freeze 24-Record Bilingual Unseen Corpus & Runner (`data_r12/fresh_unseen_corpus.json`, `run_round12.py`)
  5. Final Results, Blind/Unblind Audit Pair, Bugfix (`exp_item13` tuple/constant names), and Reports: recorded in the tip commits on `round12-memory-flow-audit`.

---

## 2. Two Reconciled Blind-Audit Files (Item 15)

1. **Blind Review Pack** (shuffled random IDs `BR-001..BR-008`, sanitized visible input, raw visible output, language, minimal provenance, checksum; ZERO group/strategy/score/interpretation):
   - `research/round12_memory_flow_and_open_inquiry/BLIND_REVIEW_PACK.json`
   - `research/round12_memory_flow_and_open_inquiry/BLIND_REVIEW_PACK.md`
2. **Unblind Map & Evidence Index** (1-to-1 exact checksum reconciliation to experiment, arm/strategy, trigger, temperature, code version, and real API call record):
   - `research/round12_memory_flow_and_open_inquiry/UNBLIND_MAP_AND_EVIDENCE_INDEX.json`
   - `research/round12_memory_flow_and_open_inquiry/UNBLIND_MAP_AND_EVIDENCE_INDEX.md`

---

## 3. Source Code & Raw Result Locator

| File (relative to `research/round12_memory_flow_and_open_inquiry/`) | Role |
|---|---|
| `core_r12/shared_budget.py` | Persistent SQLite+flock rolling 1h budget governor, `VerifiedYi9BAdapter`, `NoCallRecordingAdapter` |
| `core_r12/text_representation.py` | R11 `r11_embed_text_latent` copy, `tokenize_multilingual`, `embed_multilingual_latent`, `MultilingualLexicalRetriever` |
| `core_r12/retrieval_policies.py` | Policies A / B / C on read-only isolated candidate snapshots + deterministic tie-breaking |
| `core_r12/delegation_parser_v2.py` | 6-edge-case delegation parser v2 + `IsolatedReadOnlyLocalAgent` (`local_calc`, `local_corpus_search`, `pending_dispatch_unauthorized`) |
| `core_r12/replica_daemon.py` | Isolated replica daemon (`127.0.0.1:18702`), mutually exclusive per-tick audit, provenance enum, crash gap catch-up, toggleable `replay_discrepancy_gate` |
| `deployment_r12/deploy_replica_ubuntu.py` | Online `sqlite3.Connection.backup(mode=ro)` + `connectivity_test` + user systemd deploy |
| `experiments_r12/exp_item5_6_7_memory_flow.py` | Items 5, 6, 7 runners |
| `experiments_r12/exp_item8_wake_triggers.py` | Item 8 6-regime audit & equal-budget benchmark |
| `experiments_r12/exp_item9_10_11_12_open_inquiry.py` | Items 9–12 open expression, revisit leakage/ablation, delegation suite & blind-pack builder |
| `experiments_r12/exp_item13_r11_gap_fixes.py` | All 5 R11 gap fixes (`fix_B7`, `fix_C`, `fix_D`, `fix_E`, `fix_F`) |
| `experiments_r12/exp_item14_replica_crash_recovery.py` | 4-scenario throwaway crash/post-ckpt-gap/timeout/budget-restart suite |
| `raw_results_r12/ubuntu_live_field_snapshot.json` | Sanitized live Ubuntu snapshot (`2026-12-23T06:12:50Z`) for original + replica + connectivity receipt |
| `RESULTS_R12.json` | Master SHA-256 manifest & numeric summaries |

---

## 4. Concrete Failures, Minimal Counter-Examples & Refutable Causes

1. **Telemetry Attractor Capture (`Item 5`, `Item 7`, Ubuntu Traces 1–3)**: 30 repetitive `"Host status at..."` telemetry records in the real 92-event Ubuntu checkpoint pulled `h_entity` cosine to `0.894`, collapsing `Policy B` & `Policy C` preference-swap prompt change from `100%` (clean control) to `0%` (real backup) and causing live `Yi-1.5-9B` to hallucinate synthetic host-status lines (`BR-005`, `BR-008`, Trace 3).
2. **Chinese Whole-Clause Tokenization Collapse & `dim=12` Hash Collision (`Item 6`, `Item 7`)**: R11 `embed_text_latent` collapsed unspaced Chinese sentences to `1.0` token (`cos = 0.0000` on Chinese paraphrases); even after multilingual tokenization, `dim=12` hash projection still suffered random collisions (`zh` alignment `+0.0417` vs `en` `+0.5417`), whereas collision-free TF-IDF achieved `0.0000` on unrelated pairs.
3. **Shared-Framing False Discrepancy (`Item 8`, Ubuntu Traces 1–3)**: `r12_replay_discrepancy_gate` scored `F1 = 0.1667` (below `periodic_check` `0.2083`) because cross-entity boilerplate (`"Observation: ... measured ... at bench."` / `"Public feed item: ..."`) pushed lexical overlap above threshold across distinct entities.
4. **Overconfident/Contradictory Conclusion & Diary Confabulation (`Item 10`, `BR-002` / `BR-003`)**: Under `C1_minimal_raw`, `Yi-1.5-9B` wrote a conclusion contradicting the input's second calibrated TDS pen (`BR-002`); under `C2_r11_self_note`, it fabricated a false personal memory of replacing the RO membrane (`BR-003`).
5. **Round 11 Evaluation & Architecture Flaws Confirmed (`Item 13`)**: R11 `expC` metric gave `100%` FP on word salad and `100%` FN on concise valid questions; R11 `expD` runtime parser hit `0/12` on real transcripts (`50%` edge accuracy); R11 `expE` 0.5B bridge inverted (`+0.0922 -> -0.0269`) under action reordering; R11 `expF` post-refutation gap vanished (`0% vs 0%`) once both arms received symmetric `mark_falsified()`.
6. **Cross-Host Budget Drift Warning**: Because Windows local experiments and Ubuntu live replica kept separate SQLite budget files, Ubuntu's tick-232 call occurred after local budgeting, pushing combined 1h usage to `11/12` calls (`2,080/2,400` tokens; still `<= 12/2,400` authorized cap while original used `0`, but reducing original's reserved buffer from `2` to `1`).

---

## 5. Four-Category Execution Status Ledger (Item 16)

| Category | Items |
|---|---|
| **1. Executed & Running (已运行)** | Read-only Ubuntu audit of original `ZeroBot-Individual-01` (untouched, `5,975s`, `238 ticks`, `0` calls); SQLite online backup & isolated Ubuntu replica `zerobot-individual-01-r12-replica.service` (`active`, `127.0.0.1:18702`, `1,145.7s`, `T+10m` reached, `1` connectivity test + `3` live natural 9B calls); Items 5–8 full suites (real backup + clean control); Item 9 24-record no-LLM diagnostics; Item 10 Chinese 3-condition real 9B (`BR-002..004`); Item 11 leakage audit & new-only 9B ablation (`BR-006`); Item 12 8-case explicit interface test with real local read-only receipts; Item 13 all 5 R11 gap fixes (incl. local `Qwen/Qwen2.5-0.5B-Instruct` `fix_E`); Item 14 all 4 crash-recovery suites on real backup; `verify_repro_r12.py` + `tests_r12` (6/6 OK). |
| **2. Code-Only / Budget-Deferred Real-9B Slots (只完成代码 / 待下一小时预算窗)** | Item 7 Stage 2 real-9B preference-swap + fixed-prompt decoding variance triad (interrupted mid-run to protect shared hourly cap); Item 9/10 remaining 23 fresh corpus records & `F14_en_bicycle_tire` (`BR-001`) real 9B inference; Item 12 live 9B open delegation prompt (`BR-007`). |
| **3. Pending Real Time (待真实时间)** | Isolated Ubuntu replica longitudinal milestones `T+30m`, `T+1h`, `T+3h`, `T+6h`, `T+12h`, `T+24h`, `T+72h`, `T+7d`; original `ZeroBot-Individual-01` milestones `T+3h..T+7d`. |
| **4. Blocked (受阻)** | White-box mid-layer hook verification on `01-ai/Yi-1.5-9B` (no local CUDA GPU; remote 9B endpoint is read-only HTTP inference); external paid/write Agents such as GPT/Codex dispatch (no authorized external execution credential — strictly recorded as `pending_dispatch_unauthorized`). |

---

## 6. Exact Verification Commands

```bash
# 1. Verify all 9 artifact SHA-256 digests, blind/unblind 1-to-1 checksums, zero blind leakage, and deterministic spot repro
python -B research/round12_memory_flow_and_open_inquiry/verify_repro_r12.py

# 2. Run all 6 Round 12 unit & resilience tests
python -B -m unittest research/round12_memory_flow_and_open_inquiry/tests_r12/test_round12_suite.py -v

# 3. Inspect live Ubuntu replica (loopback only on Ubuntu host)
systemctl --user status zerobot-individual-01-r12-replica.service --no-pager
curl -sS http://127.0.0.1:18702/api/status | python3 -m json.tool
curl -sS http://127.0.0.1:18702/api/budget | python3 -m json.tool
```
