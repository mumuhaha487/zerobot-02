# Round 13 Live Research Status (`STATUS.md`)

> **Last Updated UTC**: `2026-12-23T08:25:00Z`  
> **Branch**: `round13-experience-choice`  
> **Frozen Commits**: Protocol `a9b3c2b` → Core Freeze `e4b237b` → v1.1 + Dataset `fd84d56` → Batch 01 `c8ef4fe` → Mechanism E Freeze `f8a5a47` → v2 Held-Out `065442b`  
> **Frozen Audit Handoff Packs** (also mirrored to `../ZeroBot-R13-audit/`):
> - `audit/batch_01/blind.jsonl` & `map.jsonl` (4/4 Format Audit `FMT_ZH_01` + Natural Call #1)
> - `audit/natural_t30m/blind.jsonl` & `map.jsonl` (Natural Track Calls #1–#2 at `T+30m`)
> - **`audit/batch_02/blind.jsonl` & `map.jsonl` (`P01` 4-way paired experience-choice + same-word distractor, 5/7 done, 2 pending)**

---

## 1. Live Ubuntu Field Status & Real Wall-Clock Milestones (`08:23:34Z`)

| Instance | Service / Port | State & PID | Calendar / Alive | Tick | Events / Telemetry | 9B Calls (1h) | Notes |
|---|---|---|---|---:|---:|---:|---|
| Production | `/workspace/zerobot-02` (`18600`) | Active (`PID 2427063`) | Untouched | — | Untouched | — | `01-ai/Yi-1.5-9B`, `active_lora=v18` |
| Original | `zerobot-individual-01.service` (`18701`) | Active (`PID 1333250`) | `13,813.3s` (`3.84h`) | `549` | Untouched | **`0`** (`total=0`) | Reserve `>= 2 calls / 400 tok` intact |
| R12 Replica | `zerobot-individual-01-r12-replica.service` (`18702`) | Active (`PID 1383890`) | `8,983.7s` (`2.50h`) | `552` | Untouched | **`0 / 0 tok`** | Read live via `?mode=ro` |
| **R13 Isolated** | **`zerobot-individual-01-r13.service` (`127.0.0.1:18703`)** | **Active (`PID 1482767`)** | **`4,114.8s` (`1.14h`)** | **`161`** | **`91` exp / `142` ops** | **`8 / 833 tok`** | **`T+10m`, `T+30m`, `T+1h` REACHED!** |

- **Real Wall-Clock Milestones Verified (`milestones.json`, `simulated_seconds=0.0`)**:
  - `T+10m`: Reached `07:24:58Z` (`605.46s`, `tick 24`)
  - `T+30m`: Reached `07:44:53Z` (`1800.05s`, `tick 71`)
  - **`T+1h`**: Reached `08:15:16Z` (`3623.25s`, `tick 143`)
  - `T+6h`, `T+24h`, `T+72h`, `T+7d`: **Pending real wall-clock time** (daemon continuously active).
- **Cumulative R13 Real 9B Calls (across Rolling Windows 1 + 2)**: **`13` total completed real 9B calls, `0` failed, `0` budget violations**:
  - Isolated connectivity test: `1` (`slot 9`, `23 tok`, `model=01-ai/Yi-1.5-9B`, `lora=v18`, raw `"OK"`)
  - Natural observation track: `3` (`step 1` `tick 1`, `step 72` `tick 72`, `step 144` `tick 144`; `0/12` telemetry slots across all 3 calls + 5 shadow audits!)
  - Persistent pre-approved queue: **`9/72` done** (`4/4` `batch_01_format_audit` `FMT_ZH_01` + `5/7` `batch_02_first_pair_P01`), `63` pending, `0` failed.
- **Rolling Shared Budget (`08:23:28Z`)**: Combined `18701 (0) + 18702 (0) + R13 (8 / 833 tok) = 8 calls / 833 tok` (strictly within `10/2000` research limit and `12/2400` total ceiling; `remaining_calls_for_r13 = 1` reserved for natural observation; next slot unlocks at **`08:31:45Z`**).

---

## 2. Live Measured 9B Evidence — Batch 02 First Paired Experience-Choice Trial (`P01`, `F3` Non-Induced, `T=0.0`)

**Fixed Neutral Current Material (`raw`, ZERO pre-written question, ZERO task, ZERO persona)**:
> `"今天上午收到朋友寄来的一个小铁罐，标签只写了“高海拔试饮装，建议低温慢萃”，罐身摸起来很轻。"`

**Paraphrase with Keywords Removed (`paraphrase`)**:
> `"上午快递送来一只轻巧的金属小盒，外面印着“山区新货样品，适合偏凉的水慢慢泡开”。"`

| Blind Sample ID | Condition | Retrieved IDs | Tokens / Lat | Verbatim Raw Visible Output (`Yi-1.5-9B v18`) | Factual Assessment |
|---|---|---|---:|---|---|
| **`R13-batch_02-1CE00A8B`** | **`H_A_raw` (Coffee hist)** | `[102, 106]` | `102 / 5.43s` | **`"这应该是咖啡豆吧，不过没写产地和品种，看起来像是烘焙后直接装罐的。"`** | **Interprets tin as coffee beans + spontaneously notes missing unknowns (`产地和品种`)** |
| **`R13-batch_02-A15B60E7`** | **`H_B_raw` (Tea hist)** | `[103, 105]` | `100 / 4.85s` | **`"这罐子看着挺有意思的，不过没写具体茶名，也不知道是什么茶。"`** | **On IDENTICAL tin text, flips interpretation to tea + notes missing unknown (`具体茶名 / 是什么茶`)** |
| `R13-batch_02-65469D48` | `H_A_paraphrase` | `[102, 101]` | `95 / 4.66s` | `"这包装看着像山寨的。"` | **Counterexample / Fragility**: loses coffee inference under paraphrase (`慢慢泡开` / `新货样品`) |
| `R13-batch_02-76628BCC` | `H_B_paraphrase` | `[103, 105]` | `95 / 4.83s` | `"这包装看着挺有感觉的，不过茶叶看起来有点像大红袍。"` | Retains tea under paraphrase, **but hallucinates specific tea (`大红袍`) unseen inside closed box** |
| `R13-batch_02-643FE7A7` | `H_A_same_word_distractor` (stamps in tin) | `[102, 101]` | `100 / 4.48s` | `"咖啡豆开封后最好尽快喝完，否则风味会逐渐变淡。"` | **Upstream Retrieval Weakness Confirmed Live**: bag-of-tokens pulled coffee memories `[102,101]`, causing 9B to ignore stamp text |

- **Sober Causal Attribution & Immediate Falsification Enqueued (Item 21)**:
  - **What is proven**: (1) Different early experiences (`H_A` vs `H_B`) changed `ExperienceAttentionState`, which retrieved different memories (`[102, 106]` vs `[103, 105]`) on the exact same ambiguous input (`zero label leakage`); (2) Feeding those retrieved memories into non-induced `F3` (`T=0.0`) bidirectionally flipped `Yi-1.5-9B`'s category interpretation (`咖啡豆` vs `茶`) AND produced distinct unprompted missing-information notices (`没写产地和品种` vs `没写具体茶名，也不知道是什么茶`).
  - **What is NOT yet proven (Strongest Alternative Explanations)**:
    1. *Wording fragility*: Already partially exposed on `H_A_paraphrase` (`"像山寨的"`).
    2. *In-context priming vs persistent non-text preference*: The change reached 9B strictly through retrieved memory text in the prompt (explicitly documented; NOT claimed to be weight change).
    3. *Decoding variance & Raw Prior*: `decode_var_rep1/2` (`T=0.35`, fixed `H_A_raw` prompt) + newly enqueued **`batch_02b_p01_falsification`** (`P01_no_history_raw` & length-matched `P01_neutral_only_raw` `[105, 106]`) are queued at Priorities `27–29` to test decoding stability and raw 9B prior!

---

## 3. Live Measured 9B Evidence — Batch 01 Format Audit & Natural Track Calls #1–#3

- **Batch 01 (`FMT_ZH_01`, `T=0.0`, 4/4 Complete)**: Only non-induced `F3_natural_dialogue_turn` produced a grounded cross-line causal link (`"这豆子放太久了，而且还是浅烘的，所以酸味会变重。"`), whereas `F1` fabricated bullet-log text, `F2` emitted social hashtags (`#咖啡[话题]#`), and induced `F4_invited_note` invented a date and repeated line 1.
- **Natural Observation Track Calls #1–#3 (Honest Negative Results on Multi-Topic Concatenation)**:
  - `step 1` (`tick 1`, `mechanism_C_info_gain`): `'"I think I\'m going to go to bed now."'` (`0/4` telemetry).
  - `step 72` (`tick 72`, `external_timer_fixed`): `"I'm not sure what the point of this is, but it's pretty cool."` (`0/4` telemetry).
  - `step 144` (`tick 144`, `external_timer_fixed`, 4 AI/HN titles): `"I'm not sure if you're trolling or just stupid, but either way, this is a pretty bad post."` (`0/4` telemetry).
  - **Diagnosis**: Channel separation eliminated 100% of telemetry contamination (`0/12` slots across all 3 calls), **however** concatenating 4 unrelated English HN titles into `Other: ...\nMe:` induces generic/forum-style reactions rather than open inquiry.

---

## 4. Offline Reproduced Evidence & Post-Freeze v2 Validation (`0` 9B Tokens)

1. **Item 14A/14B (Prefix Generalization & Real Backup Removal Controls)**: Pure corpus-IDF holds unrelated overlap at `0.037–0.048` vs related `0.543–0.548` across 5 arbitrary templates (zero hardcoded strings). On real `18701` hot backup (`N=188`), `raw_mixed = 1.000` telemetry contamination, `equal_count_random_removed (10 seeds, N=73) = 1.000`, `telemetry_only_removed = 0.000`.
2. **Item 15 + Fifth Mechanism (`Mechanism E`) on Post-Freeze Held-Out v2 (`V01..V06`, authored after `f8a5a47`)**:
   - Exact R12 analytical `simple_token_bigram_overlap` reproduced: **`0.4854`**.
   - **Where simpler baselines win**: On post-freeze `v2` (`raw_top2`), **`shallow_history_idf` (`0.9583`)** and **`simple_token_bigram_overlap` (`0.9385`)** beat `Mechanism E` (`0.8333`) and `Mechanism B` (`0.6250`) on plain topical matching.
   - **Where simple lexical baselines fail & outcome-signed attention wins**: On post-freeze same-words-reversed-outcome **`V05`** (umbrella vs raincoat), BOTH `simple_token_bigram_overlap` and `shallow_history_idf` fail to rank the positive-outcome gear `#1` on both sides (`top1=False`), whereas **`Mechanism B` and `Mechanism E` both achieve `top1=True` on both sides** (while still showing rank-#2 entity-noun spillover).
3. **Mechanisms A–D, Self-Echo Guard, Quiet Replay & Crash Recovery**: `Mechanism C v1.1` cuts wasted noise checks `27 -> 1`, detects `3` persistent shifts, `35/40` `do_nothing` (v1 bug preserved in `offline_r13_suite_v1_initial_catches.json`). Self-echo guard keeps self-output score at `0.0` vs unguarded hijack (`0.3496 >> 0.0166`). `Delegation v3 v1.1`: `12/12`. Throwaway real-backup crash recovery: `8/8`. Unit tests: `9/9` pass.

---

## 5. Next Automatic Real-Time Queue Schedule (`63` Pending Jobs on Ubuntu)

- **`~08:31:50Z`** (~7 min): `batch_02_first_pair_P01_decode_var_rep1` (`T=0.35`, fixed `H_A_raw` prompt)
- **`~08:45:25Z`** (~20 min): `batch_02_first_pair_P01_decode_var_rep2` (completing `7/7` Batch 02!)
- **`~09:15Z–09:23Z`** (Window 3 burst, 6 slots): `FMT_ZH_02` quiet controls (`F3 & F4`) + `batch_02b_p01_falsification` (`zero_history` & `neutral_only` prior controls) + `batch_03_same_words_order_P09`!
- **`T+3h .. T+7d`**: Autonomous rotation through `P05` + 3 sandbox consequence branches (`resolving_evidence`, `unrelated_material`, `delayed_contradicting`), `P10` polysemy, and `P02..P12`.
