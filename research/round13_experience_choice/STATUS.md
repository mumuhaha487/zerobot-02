# Round 13 Live Research Status (`STATUS.md`)

> **Last Updated UTC**: `2026-12-23T09:51:00Z`  
> **Branch**: `round13-experience-choice`  
> **Key Frozen Commits**:
> - Protocol freeze: `a9b3c2b` (`RESEARCH_PROTOCOL_R13.md`, preserved intact as history)
> - Core code freeze (v1): `e4b237b` (`core_r13/`, `deployment_r13/`, `tests_r13/`)
> - v1.1 generalization fixes & post-freeze dataset: `fd84d56`
> - Mechanism E code freeze (before v2 held-out): `f8a5a47` → v2 held-out evaluation: `065442b`
> - **Protocol Amendment 01 & v2 Decoupled Scheduling**: `d3f3134` (`PROTOCOL_AMENDMENT_01_OFFLINE_NATURAL_DECOUPLING.md`)
> - Wave 1 (`batch_03`, 59/59): `ea8409b` → Wave 2 (`batch_04`, 71/71): `8bb1391` → Wave 3 (`batch_05`, 24/24): this commit
>
> **Frozen Audit Handoff Index (`170` unique blind IDs across 6 frozen packs, `all_ok=true`, mirrored to `../ZeroBot-R13-audit/`)**:
> - `audit/batch_01/` (`7` rows: 4/4 Format Audit `FMT_ZH_01` + Natural #1 + 2 pending markers at freeze time)
> - `audit/natural_t30m/` (`2` rows: Natural Calls #1–#2 at `T+30m`)
> - `audit/batch_02/` (`7` rows: `P01` 4-way paired + distractor + 2 pending markers at freeze time)
> - `audit/batch_03/` (`59/59` complete: `P01` prior falsifications + `P02..P12` + all 4 single-turn sandbox sets)
> - `audit/batch_04/` (`71/71` complete: post-freeze `V01..V06` priors/Mech E/IDF + `REV01..04` revisit controls + `EXP01..03` expression swaps + 12 two-turn sandbox ablations)
> - `audit/batch_05/` (`24/24` complete: Wave-3 cross-turn vs Turn-2-only falsifications + open numeric/record uncertainty probes)

---

## 1. Live Ubuntu Field Status, Decoupling Acceptance & Zero-Touch Proof (`09:50:09Z`)

| Service / Port | Role & Version | PID & State | Real Calendar / Tick | 9B Calls Executed | Isolation / Health Proof |
|---|---|---|---|---:|---|
| Production (`18600`) | `/workspace/zerobot-02` | `PID 2427063` (Active) | Untouched | — | `01-ai/Yi-1.5-9B`, `active_lora=v18` |
| Original (`18701`) | `zerobot-individual-01.service` | `PID 1333250` (Active) | `> 4.8h` (`tick 692+`) | **`0`** | Zero-touch verified; `>=2/400` reserve protected |
| R12 Replica (`18702`) | `zerobot-individual-01-r12-replica.service` | `PID 1383890` (Active) | `> 3.5h` (`tick 696+`) | Read via `?mode=ro` | Zero-touch verified |
| **R13 Natural (`127.0.0.1:18703`)** | **`round13.daemon.v2` (Natural-Only)** | **`PID 1617972` (Active)** | **`~2.6h` (`tick 366`)** | **`6` natural + `1` conn** | **`mean/max_abs_tick_drift = 0.000s`**; `tick 360` natural call succeeded (`7.788s`) during offline load; zero offline writeback |
| **R13 Offline (`127.0.0.1:18704`)** | **`round13.offline_worker.v2` (Decoupled)** | **`PID 1618001` (Active)** | **Calm idle (`queue=0`)** | **`153` v2 + `14` v1 = `167`** | **`mean_inference = 4.839s`**, `14,858 tok`, **`0` failed**, **`0` HTTP 429**, `writes_to_natural_db=false`, `uses_natural_hourly_budget=false` |

- **Real Wall-Clock Milestones (`r13_individual.sqlite3`, `simulated_seconds=0.0`)**: `T+10m` (`07:24:58Z`), `T+30m` (`07:44:53Z`), `T+1h` (`08:15:16Z`) reached; `T+6h`, `T+24h`, `T+72h`, `T+7d` **pending real wall-clock time** (daemon active).
- **Verified Source of Limits (Amendment 01)**: The `01-ai/Yi-1.5-9B (v18)` server is the project's private self-hosted `/v1/completions` HTTPS endpoint (Ubuntu host has no local GPU; `/workspace/zerobot-02/zerobot/llm/` has no rate-limit code; `0` HTTP 429 across all `174` R13 calls). The `12 calls/h & 2400 tok/h` ceiling originated solely from Round 11/12's natural-observation policy and remains strictly enforced on the natural track (`18703` + `18701/18702`), while frozen-input offline experiments run continuously at `concurrency=1` with natural-priority yielding and rollback backup verified (`data/pre_v2_rollback_backup/`, `integrity=ok`, cutover restart gap `17.01s`).
- **Cumulative Real 9B Calls in Round 13 (`174` total, `0` failed, `0` budget violations)**:
  - Isolated connectivity test: `1` (`23 tok`, `model=01-ai/Yi-1.5-9B`, `active_lora=v18`, raw `"OK"`)
  - Natural observation track (`18703`): `6` (`steps 1, 72, 144, 216, 288, 360`; `0/24` ops telemetry slots!)
  - Offline persistent queue (`18704`): **`167/167` complete** (`14` `pre_amendment_v1` + `153` `round13.offline_worker.v2`).

---

## 2. Core Live-Measured 9B Findings & Strongest Counterexamples (`174` Real Calls)

### A. Expression Format Entrypoint (`batch_01`, `FMT_ZH_01`, `T=0.0`)
- On identical post-freeze Chinese input (zero questions/persona/tasks), **only non-induced `F3_natural_dialogue_turn` (`对方：...\n我：`)** produced a grounded cross-line causal link (`"这豆子放太久了，而且还是浅烘的，所以酸味会变重。"`). `F1` fabricated contradictory bullet-log lines, `F2` emitted Weibo hashtags (`#咖啡[话题]#`), and induced `F4_invited_note` invented a date and repeated line 1.

### B. Experience-Driven Differentiation vs Priors, Paraphrases, Distractors & Decoding Variance (`P01..P12`, `V01..V06`)
- **`P01` Full 9-Call Controlled Verification (`batch_02` + `batch_02b`)**:
  - `zero_history_prior`: `"这应该是用小罐装的咖啡豆，方便携带和保存。"` (**exposed coffee as 9B's raw default prior, zero unknown noted**).
  - `neutral_only_length_matched` (`[105, 106]`): **`"这罐子看着挺有意思，不知道里面装的什么。"`** (neutralized raw coffee prior!).
  - `H_A_raw` (`[102, 106]`, coffee): **`"这应该是咖啡豆吧，不过没写产地和品种，看起来像是烘焙后直接装罐的。"`**
  - `H_B_raw` (`[103, 105]`, tea): **`"这罐子看着挺有意思的，不过没写具体茶名，也不知道是什么茶。"`** (overrode raw coffee prior AND identified missing tea name!).
  - Fixed-prompt `T=0.35` repeats (`decode_var_rep1/2`): `"这小罐子看着像咖啡渣。"` / `"这应该是生豆试饮装吧？"` (`3/3` coffee domain, high phrasing variance).
  - **Strongest `P01` Counterexamples**: `H_A_paraphrase` collapsed to `"这包装看着像山寨的。"` (wording fragility); `H_B_paraphrase` hallucinated `"大红袍"`; `same_word_distractor` (stamps in iron tin) ignored stamps because sparse retrieval still pulled coffee memories `[102, 101]`.
- **Cross-Theme Replication Beyond `P01` (`V02`, `P03`, `P07`, `P11`, `P12`)**:
  - `V02` (camera vs keyboard): `zero_history` (`"这环境一看就是干正事的"`) & `neutral_only` (`"这桌子看着好干净啊"`) mention neither; `H_A_raw/para` focuses on film camera (`"胶卷没用完就拆机，有点可惜"`), `H_B_raw/para` focuses on mechanical keyboard (`"这键盘看着挺新的，拆了可惜了"`).
  - `P03` (commute): B-side cycling adds unstated physical tradeoff (`"拧紧之后又容易蹭到轮胎，所以还是得找平衡点"`).
  - `P11` (quiet evening): B-side emits unprompted question (`"这冰箱看起来挺新的啊，怎么就坏了呢？"`).
  - `P12` (cross-lingual): A-side (`'I\'m not sure what you mean by "chalk free".'`) vs B-side (`"这玩意儿是换掉还是修？"`).

### C. Key Mechanistic Discovery — Single-Turn Primacy Anchoring vs Two-Turn Recency Anchoring (`batch_04` & `batch_05`)
- **Single-Turn Sandbox Failure (`0/4` scenarios updated)**: Appending resolving/contradicting consequences at the end of a long single `对方：...` turn caused 9B to anchor on sentence 1 and ignore the consequence (`P05` repeated `"暖气片左热右凉"`, `P06` repeated `"借书证过期了"` across all 3 branches!).
- **Two-Turn Chronological Separation (`4/4` scenarios × 3 branches = `12/12` updated cleanly!)**: Neutral turn break (`对方：[旧]\n我：记下了。\n对方：[新]\n我：`) flipped `P05 delayed_contradicting` -> **`"这声音听着像有东西在动，但又不像是暖气片在响。"`**, `P06` -> **`"所以还是得看原始材料。"`**, `P11` -> **`"看来是保温功能没关。"`**, `P12` -> **`"That's not good."`**.
- **Wave-3 Cross-Turn & Turn-2-Only Falsification (`batch_05`, `24/24`) Exposed the Symmetric Trade-Off**:
  - On `P06` (`"所以还是得看原始材料"` vs Turn-2-only `"这说明什么？"`) and `P11` (`"看来是保温功能没关"` vs Turn-2-only `"这电表看着挺吓人的，其实也就那么回事儿"`), **Turn 1 genuinely drove the Turn-2 conclusion**!
  - On `P05` ambiguous night sound (`two_turn:H_A` `"暖气管里的水在流动，可能是管道里还有空气没有排干净"` vs `two_turn:H_B` `"像有人在敲窗户"` vs `turn2_only` `"这温度，听着都冷"`) and `V05` (`two_turn:H_B` **`"果断选长雨衣吧，折叠伞太容易翻折了。"`**), cross-turn integration succeeded cleanly!
  - **Honest Failure / Symmetric Counterexample**: On `P01`, `P11`, and `V02`, two-turn separation *weakened* Turn-1 background priming (falling back to Turn-2-only phrasing), and on `P05`/`P12` `delayed_contradicting`, Turn-2 alone already carried much of the signal! Thus `Yi-1.5-9B (v18)` exhibits a clean **single-turn primacy vs two-turn recency trade-off**.

### D. Retrieval Strategy Counterexample on Real 9B (`V05` Same-Words-Reversed-Outcome)
- Offline on post-freeze `V01..V06`, `shallow_history_idf` (`0.9583`) & `simple_token_bigram_overlap` (`0.9385`) beat `Mechanism E` (`0.8333`) & `Mechanism B` (`0.6250`) at `top_k=2`, while `Mechanism B/E` beat both on `V05`'s `#1` rank (`top1=True` vs `False`).
- **Yet on real 9B (`V05`)**, **`shallow_history_idf` outperformed `Mechanism E`**: `shallow_history_idf` retrieved coherent same-world pairs (`A: [2502, 2501]` -> **`"出门前犹豫了一下，还是拿了折叠伞。"`**; `B: [2503, 2504]` -> **`"折叠伞遇风就翻折漏雨，不适合大风天带出门。"`**), whereas `Mechanism E`'s rank-#2 entity-noun spillover (`2504` on Side A) poisoned 9B into contradicting World A!

### E. Revisit Controls, Silence, Delegation & Natural Track Honest Negatives
- **Mechanism D Revisit (`REV01..04`)**: On `REV03` (fridge bill), `C2_no_reminder_new_clue` revisited the fridge without an explicit reminder (`"冰箱都热成这样了，还怎么制冷啊"`) whereas `C3_old_removed` guessed `"今年夏天更热了"`; however `C1_with_explicit_reminder` often performed no better or worse (`"电表都敢作假了"`).
- **Zero Spontaneous `[SILENT]` (`0/174`) & Zero Spontaneous Delegation (`0/174`)**: Even on quiet mundane afternoons (`FMT_ZH_02` under `F4` explicitly offering `[SILENT]`), 9B never emitted `[SILENT]`; on open numerical/record discrepancy probes (`PRB01`, `PRB02`), 9B guessed causes instead of issuing delegation syntax.
- **Natural Observation Calls #1–#6 (`18703`)**: `0/24` telemetry contamination across all 6 calls (channel separation 100% effective), **but** concatenating 4 unrelated English HN titles into `Other: ...\nMe:` consistently yielded casual/forum-style one-liners (`0` open-ended inquiries).

---

## 3. Offline Reproduced Evidence & Engineering Verification (`0` 9B Tokens)

- **Item 14A/14B**: Pure corpus-IDF holds unrelated overlap to `0.037–0.048` vs related `0.543–0.548` across 5 arbitrary templates (zero hardcoded prefixes). On real `18701` hot backup (`N=188`), telemetry fraction drops `1.000 -> 0.000` under single-class removal while remaining `1.000` under equal-count random removal (`10` seeds).
- **Item 15**: Exact analytical R12 simple lexical overlap reproduced to 4 decimal places (`0.4854`).
- **Mechanisms A–D & Self-Echo Guard**: `Mechanism C v1.1` cuts wasted noise checks `27 -> 1`, catches `3` persistent shifts, `35/40` `do_nothing` (v1 initial catches preserved in `raw_results_r13/offline_r13_suite_v1_initial_catches.json`). Self-echo guard holds echo score at `0.0` vs unguarded hijack (`0.3496`). Quiet replay control: `0` triggers in quiet Window 1, `1` genuine `new_post_arrival_cross_memory_diff` in Window 2, `0` duplicate re-triggers.
- **Engineering & Regression**: `Delegation v3 v1.1` `12/12`; throwaway real-backup crash recovery `8/8`; unit tests **`12/12` pass** (including multi-worker atomic claim race, live-PID heartbeat protection, natural-priority yielding, and zero natural writeback).
