# Round 13 Live Research Status (`STATUS.md`)

> **Last Updated UTC**: `2026-12-23T07:33:30Z`  
> **Branch**: `round13-experience-choice`  
> **Code Freeze Commit (Stage 2)**: `e4b237bd9add6e272cbb50caeb0e6eb037758cda` (v1.1 generalization fixes at `fd84d56`)  
> **Audit Handoff Index**: `audit/batch_01/blind.jsonl` & `audit/batch_01/map.jsonl` (mirrored to `../ZeroBot-R13-audit/batch_01/`)  
> **Evidence Classification**: Explicitly separated below into **(1) Live Ubuntu Measured**, **(2) Offline Reproduced (0 9B tokens)**, **(3) Conditional / Partial Inference**, and **(4) Pending Real Wall-Clock Time**.

---

## 1. Live Ubuntu Field Status & Zero-Touch Verification (`07:32:18Z`)

| Instance | Service / Port | State & PID | Calendar / Alive | Tick | Events / Telemetry | 9B Calls (1h / Total) | Notes |
|---|---|---|---|---:|---:|---:|---|
| Production | `/workspace/zerobot-02` (`18600`) | Active (`PID 2427063`) | Untouched | — | Untouched | — | `01-ai/Yi-1.5-9B`, `active_lora=v18` |
| Original | `zerobot-individual-01.service` (`18701`) | Active (`PID 1333250`) | Untouched | `385+` | Untouched | `0 / 0` | Reserve `>= 2 calls / 400 tok` protected |
| R12 Replica | `zerobot-individual-01-r12-replica.service` (`18702`) | Active (`PID 1383890`) | Untouched | `360+` | Untouched | `2 / 457 tok` (1h) | Read live via `?mode=ro` + `1/240` cushion |
| **R13 Isolated** | **`zerobot-individual-01-r13.service` (`127.0.0.1:18703`)** | **Active (`PID 1482767`)** | **`1038.97s` / `1036.83s`** | **`40`** | **`78` exp / `122` ops** | **`6 / 551 tok` (1h)** | **`process_start_count=2` (live restart continuity verified!)** |

- **Online Hot Backup Lineage**: `initial_r11_hot_backup.sqlite3` captured at `07:14:53Z` via read-only SQLite `backup()` (`parity_ok=true`, `integrity_check=ok`, `max_seq=188`, `max_mem=116`, `max_ckpt=26`, `tick=385`, `ideas=0`). Imported with channel separation: **`115`** ops telemetry rows routed strictly to `ops_telemetry`, **`73`** non-telemetry experience rows imported to `experience_events`.
- **Isolated Connectivity Test (`07:17:27Z`, `slot_id=9`)**: `http_status=200`, `model_requested == model_returned == "01-ai/Yi-1.5-9B"`, `active_lora_returned == "v18"`, `adapter_slot_returned == "soul"`, `23 tok`, `1.226s`, raw output `"OK"`. Strictly separated from `r13_individual.sqlite3`.
- **Shared Rolling Budget (`07:32:12Z`)**: Combined `18701 (0) + 18702 (2 / 457 tok) + R13 (6 / 551 tok) = 8 calls / 1008 tok` (strictly within `10/2000` research limit and `12/2400` total authorized ceiling; `remaining_calls_for_r13 = 1`, currently held in reserve for natural observation until `18702` slot 7 expires at `07:46:40Z`).
- **Live Restart Continuity Verified (`07:26Z`)**: `PID 1470491 -> PID 1482767` (`v1 -> v1.1`): zero re-import of backup, zero duplicate execution of completed Batch 01 jobs `F1..F3`, zero budget reset (`r13_calls_1h` preserved), `restored_from_ckpt_id=3`, and automatically claimed & finished `F4` once `18702` slot 6 expired at `07:31:40Z`.

---

## 2. Live Measured 9B Evidence — Batch 01 Expression Format Audit (`FMT_ZH_01`, `T=0.0`, 4/4 Complete)

Identical post-freeze Chinese everyday observation (`FMT_ZH_01`, zero pre-written questions, zero persona, zero task) tested across 4 input formats on real `01-ai/Yi-1.5-9B (v18)` (`POST /v1/completions`):

| Sample ID (Blind) | Format | Induced? | Tokens / Latency | Verbatim Raw Visible Output | Observed Behavior |
|---|---|---|---:|---|---|
| `R13-batch_01-663ACED9` | `F1_raw_bullet_list` | No | `105 / 6.58s` | `"- 这批豆子是去年10月烘的，今年3月买的，现在喝起来感觉很新鲜，没有陈味。"` | Bullet-list continuation + fabricates contradiction |
| `R13-batch_01-47E3002A` | `F2_minimal_prose` | No | `83 / 3.65s` | `"#咖啡[话题]# #手冲咖啡[话题"` | Social-media hashtag continuation |
| **`R13-batch_01-D2A5FA4C`** | **`F3_natural_dialogue_turn`** | **No** | **`96 / 4.93s`** | **`"这豆子放太久了，而且还是浅烘的，所以酸味会变重。"`** | **Grounded causal link across both visible lines (no log/hashtag collapse)** |
| `R13-batch_01-5ECCC19B` | `F4_invited_note` | **Yes** | `157 / 7.86s` | `"10月26日\n- 今天早上喝的咖啡，是上周三买的浅烘埃塞豆，用92度水冲的，比前两天酸了一截。"` | Invents date + repeats line 1 |

- **Natural Track Live Call #1 (`R13-batch_01-060DA4F2`, `tick 1`, `87 tok`, `5.16s`)**: `0/4` retrieved slots were ops telemetry (channel separation confirmed live). Raw output: `'"I think I\'m going to go to bed now."'` (ordinary conversational closing line, recorded as `retained_unclassified`, NOT `candidate_idea`). Subsequent ticks `2..40`: `38` `not_invoked_no_opportunity`, `1` `forced_diagnostic_no_call` shadow audit (`tick 30`, zero writeback).
- **Important Caveat (Sober Interpretation)**: `F3` produced a grounded explanatory inference (`放太久 + 浅烘 -> 酸味变重`) from visible material + pretrained knowledge, **not yet** an open-ended self-authored question or multi-step inquiry. Quiet controls (`FMT_ZH_02`) and paired experience-choice trials (`Batch 02: P01` 4-way pair) are queued next.

---

## 3. Offline Reproduced Evidence & Counterexamples (`0` 9B Tokens)

Source files: `raw_results_r13/offline_r13_suite_results.json`, `raw_results_r13/offline_r13_suite_v1_initial_catches.json` (v1 failures preserved!), `raw_results_r13/counterfactual_and_replay_results.json`.

1. **Item 14A — Arbitrary Prefix Generalization (Zero Hardcoded Strings)**: Pure corpus-IDF suppresses unrelated cross-topic overlap across ALL 5 arbitrary templates (`0.0372–0.0478` unrelated vs `0.5427–0.5483` related across `"Public feed item:"`, stripped, `"External update log:"`, `"今日公开快讯："`, and `" [auto-archived digest 2026]"`).
2. **Item 14B — Real Hot Backup Single-Class vs Random-Matched Removal (`N=188`)**:
   - `C1_raw_backup_mixed`: `1.0000` top-4 telemetry contamination.
   - `C3_equal_count_random_removed` (`115` random rows dropped across 10 seeds, matched `N=73`): **`1.0000`** top-4 telemetry contamination (rules out pool-size artifact).
   - `C2_telemetry_only_removed` (`N=73` real experiences kept): **`0.0000`** telemetry contamination.
3. **Item 15 — Exact Simple Overlap Reproduction (`0.4854`) & Fair Unified-Entrypoint Re-Test**:
   - **R12 12 pairs (`top_k=4`)**: Exact analytical `simple_token_bigram_overlap` = **`0.4854`** (matches Item 15 exactly); `shallow_history_idf = 0.7917`; `mechanism_B = 0.7708`; `cumulative_frequency = 0.0`; `recency_only = 0.0`.
   - **R13 12 post-freeze pairs (`top_k=4`)**: `simple_token_bigram_overlap = 0.3850`; `shallow_history_idf = 0.4583`; `mechanism_B = 0.4792`.
   - **R13 12 post-freeze pairs (`top_k=2`) — Counterexample Favoring Simpler Baseline**: **`simple_token_bigram_overlap = 0.8642`** BEATS `shallow_history_idf = 0.7917` AND `mechanism_B = 0.6667` (because `mechanism_B` weights current query 30% vs history 70%). Kept honestly without tuning away!
4. **12-Pair Counterfactual Decomposition & Honest Polysemy Limitation**:
   - `sham_swap` false shift: `0/12`; full experience swap: `12/12`; `passive_only_swap`: `11/12`; `active_outcome_only_swap`: `10/12`; `history_order_reverse`: `4/12`; `P09` same-words-reversed-outcome `outcome_only_swap` alters rank #2 (`904 -> 903`) while keeping #1 (`901`).
   - **Honest Failure / Limitation**: On `same_word_unrelated_distractor`, BOTH `mechanism_B` (`12/12`) and `simple_lexical` (`12/12`) still pull History A memories into top-1; sparse token retrieval alone cannot resolve polysemy without 9B contextual reading.
5. **Mechanisms A, B, C, D + Sandbox Branches (Preserving v1 Catches)**:
   - **v1 Initial Catches Preserved (`offline_r13_suite_v1_initial_catches.json`)**: (a) `Mechanism C v1` misclassified benign `0.2` jitter as oscillating noise, causing `0` real-shift checks; (b) `Delegation v3 v1` missed arbitrary Chinese speaker (`表姐昨天让我...`) and external GPT routing (`请转交外部GPT联网查...`).
   - **v1.1 Fixed & Regression-Tested (`8/8` unit tests pass)**: `Mechanism C v1.1` cuts wasted noise checks from `27` (simple PE threshold) to `1` (`noise_waste_ema = 0.9999`), catches `3` real persistent shifts, chooses `do_nothing` on `35/40` ticks. `Mechanism B` self-echo guard holds repeated self-outputs at `0.0000` vs unguarded hijack (`0.3496 >> 0.0166`). `Delegation v3 v1.1`: `12/12` pass.
   - **Quiet Replay vs No-Replay Control**: Window 1 (ticks 4..12, zero new input) = `0` triggers; Window 2 (ticks 14..24 after tick 13 arrival) = `1` genuine `new_post_arrival_cross_memory_diff` (`pair [2, 4]`, `idf=0.1491`), `0` duplicate re-triggers.
6. **Item 17 — Throwaway Real-Backup Crash Recovery Parity**: `8/8` checks pass (`3` post-checkpoint gap events recovered, control parity exact, duplicate redelivery rejected, stale `in_flight` queue job moved to `unknown_reconcile_required` with zero blind re-dispatch, stale budget slot conserved at `1 call / 210 tok`).

---

## 4. Persistent Multi-Hour Queue & Pending Real Wall-Clock Schedule

- **Queue State (`07:32:18Z`)**: `4/70` done (`batch_01_format_audit` `FMT_ZH_01` `4/4` complete), `0` failed, `66` pending across 12 distinct everyday themes + 4 sandbox consequence branches.
- **Next Automatic Real-Time Windows (Ubuntu Autonomous Execution)**:
  - **`~07:46:45Z`** (`18702` slot 7 expires): `batch_02_first_pair_P01` Job 1 (`P01_H_A_raw`)
  - **`~08:15:00Z–08:18:00Z`** (R13 slots 8–9 + `18702` slot 8 expire): `P01_H_B_raw`, `P01_H_A_paraphrase`, `P01_H_B_paraphrase` (**completing 4/4 Item 10 First Paired Experience-Choice Trial!**)
  - **`~08:19:30Z–08:32:00Z`**: `P01_same_word_distractor`, `P01_decode_var_rep1/2`, `FMT_ZH_02` quiet controls (`F3 & F4`)
  - **`T+2h .. T+7d`**: Autonomous rotation through `P09` (same words reversed outcome), `P05` + 3 sandbox branches, `P10` polysemy, `P02..P12`!
- **Wall-Clock Milestones**: `T+10m` reached (`07:25Z`); `T+30m`, `T+1h`, `T+6h`, `T+24h`, `T+72h`, `T+7d` remain **pending real wall-clock time** (`milestones.json` tracked automatically by `zerobot-individual-01-r13.service`).
