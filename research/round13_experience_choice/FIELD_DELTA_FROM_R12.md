# Round 13 Initial Read-Only Field Delta Audit (`FIELD_DELTA_FROM_R12`)

> **Field Capture UTC**: `2026-12-23T07:03:21Z` (compared against Round 12 snapshot `2026-12-23T06:12:50Z`, elapsed delta `+50m 31s`).  
> **Zero-Touch Confirmation**: Read-only queries only (`systemctl --user`, `ss`, `curl GET`, `sqlite3 ...?mode=ro`, read-only `grep`). Production `18600`, original `18701`, and R12 replica `18702` were NOT restarted, modified, cleared, or probed with LLM calls.

---

## 1. Repository & Service Inventory

- **GitHub Remote**:
  - `main`: `f251bf76fbda6665a9494d2b564520742143ca4b` (Round 11 baseline)
  - `round12-memory-flow-audit`: `b2f9e0e85a7a89e9fe25fe80104668cdb28429f1` (Round 12 tip)
  - New isolated worktree & branch created for Round 13: `round13-experience-choice` (preserving existing local workspace & uncommitted files untouched).
- **Running Ubuntu Services**:
  - Production `/workspace/zerobot-02`: `0.0.0.0:18600` (`PID 2427063`, `online=true`, `active_lora=v18`, `base_model=01-ai/Yi-1.5-9B`, `model_track=exp_9b_clean`).
  - Original `ZeroBot-Individual-01`: `0.0.0.0:18701` (`PID 1333250`, `zerobot-individual-01.service` active/running).
  - R12 Replica `ZeroBot-Individual-01-R12-Replica`: `127.0.0.1:18702` (`PID 1383890`, `zerobot-individual-01-r12-replica.service` active/running).
  - No pre-existing R13 service or directory (`18703` free; Ubuntu has `370G` free disk and `11.3 GiB` available RAM).

---

## 2. Live Field Delta (`06:12:50Z` → `07:03:21Z`)

| Metric | Original `18701` (R12 `06:12Z`) | Original `18701` (Now `07:03Z`) | R12 Replica `18702` (R12 `06:12Z`) | R12 Replica `18702` (Now `07:03Z`) |
|---|---:|---:|---:|---:|
| Calendar uptime | `5,975.17 s` | **`9,006.48 s`** (+50.5m) | `1,145.73 s` | **`4,176.85 s`** (+50.5m; `T+30m`, `T+1h` reached) |
| Process alive uptime | `4,011.80 s` | `7,043.11 s` | `1,145.73 s` | `4,176.85 s` (`restarts=0`) |
| Monotonic tick | `238` | `358` (+120) | `238` | `360` (+122) |
| DB events / memories / ckpts | `114 / 76 / 16` | **`174 / 108 / 24`** (DB max `175/108/25`) | `103 / 77 / 16` | **`135 / 109 / 25`** |
| Offline replays | `58` | `88` (+30) | — | — |
| 9B calls attempted / succeeded | `0 / 0` | **`0 / 0`** | `3 / 3` (+1 conn) | **`6 / 6`** (+1 conn; **+3 new live traces**) |
| Voluntary silence / ideas / dels | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 1 / 0` | `0 / 1 / 0` (`duplicate_suppressed: 2 → 5`) |

---

## 3. Previously Unaudited Real 9B Outputs (`18702` Traces 3, 4, 5, 6)

All 4 outputs since R12's blind pack (`Traces 3–6`, ticks `232, 260, 284, 320`) exhibited the **exact same failure loop** as `Traces 1–2`:
- **Trace 3 (`tick 232`, `208 tok`, `pair 73:75`, `anchor=0.333`, `pref_cos=0.894`)**: Prompt = 2 HN `"Public feed item:"` headlines + 2 `"Host status at..."` telemetry lines → Raw output = `"- Host status at 2026-12-23 14:03:44: load=1.94/1.44/1/1.32, avail_ram=11756MB. No external task assigned."` (`duplicate_suppressed`).
- **Trace 4 (`tick 260`, `208 tok`, `pair 75:82`, `anchor=0.316`, `pref_cos=0.879`)**: Prompt = 2 HN headlines + 2 telemetry lines → Raw output = `"- Host status at 2026-12-23 14:16:14: load=1.73/1.37/1.26, avail_ram=11317MB. No external task assigned."` (`duplicate_suppressed`).
- **Trace 5 (`tick 284`, `222 tok`, `pair 87:89`, `anchor=0.300`, `pref_cos=0.832`)**: Prompt = 2 HN headlines + 2 telemetry lines → Raw output = `"- Host status at 2026-12-23 14:25:14: load=1.03/1.36/1.41, avail_ram=11631MB. No external task assigned."` (`duplicate_suppressed`).
- **Trace 6 (`tick 320`, `229 tok`, `pair 94:99`, `anchor=0.250`, `pref_cos=0.920`)**: Prompt = 2 HN headlines + 2 telemetry lines → Raw output = `"- Host status at 2026-12-23 14:41:14: load=1.18/1.19/1.22, avail_ram=11611MB. No external task assigned."` (`duplicate_suppressed`).

**Combined 6/6 diagnosis**: (1) Shared `"Public feed item:"` framing across unrelated HN items repeatedly tripped `replay_discrepancy_gate`; (2) repetitive `"Host status at..."` ops telemetry saturated `h_entity` (`pref_cos` up to `0.920`), filling retrieved slots with telemetry; (3) bare bullet-list continuation (`F1_raw_bullet_list`) caused `Yi-1.5-9B (v18)` to predict the next preceding timestamped telemetry line on `6/6` calls.

---

## 4. Rolling Budget Window Deduction at `07:03:21Z`

- `18701` unexpired 1h usage: `0 calls / 0 tokens`.
- `18702` unexpired 1h usage (`>= 06:03:21Z`): `4 calls / 867 tokens` (`slot 4` `06:09:59Z` `208 tok` expiring `07:10:00Z`; `slot 5` `06:21:39Z` `208 tok`; `slot 6` `06:31:39Z` `222 tok`; `slot 7` `06:46:39Z` `229 tok`).
- Prior local R12 `task-833` + `task-845` (`06:05Z–06:12:25Z`): `7 calls / 1,427 tokens`, ALL expiring by **`07:12:25Z`**.
- **Rule enforced**: Round 13 issues **zero** 9B calls prior to `07:13:00Z` (strictly waiting out the unexpired R12 local window), and thereafter runs ALL R13 calls through ONE Ubuntu-side persistent `SharedBudgetGovernorV13` that live-reads `18702`'s ledger (`?mode=ro`) and maintains a `>= 2 calls / 400 tokens` original reserve plus a `1 call / 240 tokens` cushion for unmodified `18702`.

---

## 5. Production Backend Format Verification (Item 13)

Read-only inspection of `/workspace/zerobot-02/zerobot/llm/client.py` and `continuous_life.py` confirms:
- Endpoint is strictly raw **`POST /v1/completions`** (no `/v1/chat/completions` on the 9B inference server; `GET /models` & `/health` return `HTTP 403`).
- Payload keys supported: `model`, `prompt`, `stop`, `max_tokens`, `temperature`, `top_p`, `repetition_penalty`, `adapter` (`soul` -> `v18`).
- Production `v18` prompts use natural Chinese turn markers (`对方：... / 我：...`) with stops including `\n对方：`, `\n我：`, `<|im_end|>`, `<|im_start|>`. Round 13 Item 13 will directly compare `F1_raw_bullet_list`, `F2_minimal_prose`, `F3_natural_dialogue_turn` (no persona/task), and `F4_invited_note` (induced, counted separately).
