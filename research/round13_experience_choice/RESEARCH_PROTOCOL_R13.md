# ZeroBot-02 Round 13 Pre-Registered Research Protocol (`RESEARCH_PROTOCOL_R13`)

> **Stage-1 Protocol Freeze**: Committed on isolated branch `round13-experience-choice` (branched from Round 12 `b2f9e0e85a7a89e9fe25fe80104668cdb28429f1`) **prior to** implementing Round 13 core code, deploying the isolated Ubuntu R13 instance/queue, collecting fresh held-out experience pairs, or issuing any Round 13 9B call.

---

## 1. Core Research Question & Diagnostic Principle

- **Primary Question**: Across attention, memory entry, model invocation, expression/silence, retention/revisit/abandonment, tool/delegation choices, and outcome handling, **does experience-formed preference participate in selection, or did developer rules bind a fixed input pattern to a single response?**
- **Cross-Cutting Test**: Given an experience and a later recurrence of the same surface item, what real past event gives reason to choose differently this time? When the salient keyword is removed, rephrased, delayed, or moved to another source, does attention to the underlying object persist? When the choice stays unchanged, what evidence grounds maintaining it?
- **Hard Boundaries**:
  - Zero imposed survival drive, fixed persona, daily output quota, fixed interest/question menu, answer options, or questioning reward.
  - Silence, doing nothing, changing mind, and abandoning are valid first-class outcomes.
  - Record ONLY visible materials, visible model outputs, deterministic program state/decisions, and realized consequences (no hidden chain-of-thought requests).
  - Never alter production `/workspace/zerobot-02` (`18600`, `v18` LoRA, `soul.db`), original `ZeroBot-Individual-01` (`18701`), Round 12 replica (`18702`), or `research/round9..round12`.

---

## 2. Shared Compute Budget & Governance (Item 4)

- **Authorized Ceiling**: Rolling 3,600-second total across ALL research processes `<= 12 calls/hour` and `<= 2,400 tokens/hour`, strictly reserving `>= 2 calls/hour` and `>= 400 tokens/hour` for original `ZeroBot-Individual-01`.
- **Single Authoritative Ubuntu Ledger (`r13_shared_budget.sqlite3`)**:
  - All R13 daemon, queue worker, connectivity, and batch calls share ONE persistent SQLite + `flock` ledger on Ubuntu (no cross-host double accounting, no file-rename resets).
  - At every `try_reserve()`, dynamically reads `18702`'s budget SQLite read-only (`?mode=ro`) + `18701` status, accounts for unexpired calls from the previous window (`<= 07:13Z`), and keeps a `1 call / 240 tokens` safety cushion while `18702` runs unmodified, so total combined usage across `18701 + 18702 + R13` stays strictly `<= 12 calls / 2,400 tokens` (and combined research processes `<= 10 calls / 2,000 tokens`).
  - Input + output tokens both counted; failures and unknown in-flight interruptions accounted conservatively and reconciled on restart without auto-re-dispatch.
  - Zero new paid API calls; zero private data sent to external models.

---

## 3. Four Distinct Selection Mechanisms & Refutable Predictions (Section IV)

All mechanisms run through the **exact same shared decision & retrieval entrypoint** (`core_r13/`) on identical candidate pools, visible budgets, and model versions (zero visibility of evaluation labels, pair IDs, candidate positions, or expected actions):

- **Mechanism A (`opportunity_control`)**: Content-agnostic external timing (fixed interval + random interval) offering 9B unprompted free-expression or no-action opportunities. Estimates baseline output rate when given an opportunity alone.
  - *Refutable prediction*: If 9B produces equal topic-relevant inquiry under content-agnostic opportunity vs experience-shaped mechanisms, internal trigger selection adds no content value beyond granting compute opportunity.
- **Mechanism B (`experience_shaped_attention`)**: Separates passive exposure, active choice history, and realized outcome weights (with self-output echo dampening so seeing one's own outputs does not self-reinforce). Uses collision-free sparse English-word + Chinese-bigram representation with pure corpus-IDF boilerplate suppression (ZERO hardcoded `"Public feed item:"` special-casing). Benchmarked against simple word/bigram overlap (Item 15), cumulative frequency, recency, and shallow history regression.
  - *Refutable prediction*: On fresh multi-theme pairs and paraphrase/keyword-removal tests, if simple lexical overlap or recency matches or beats Mechanism B's alignment and outcome-sensitive shift, retain the simpler baseline and document what remains unexplained.
- **Mechanism C (`prediction_outcome_learning`)**: Logs explicit pre-outcome predictions and uncertainty before subsequent observations arrive; updates topic information-gain value strictly from realized observable change vs noise waste, with explicit `do_nothing` competition and ZERO ground-truth labels during runtime. Benchmarked against raw prediction-error threshold.
  - *Refutable prediction*: Under repeated stationary noise + slow-changing stable informative streams + outdated-vs-new evidence, Mechanism C should waste fewer opportunities on repetitive noise than raw PE threshold while preserving sensitivity to new evidence.
- **Mechanism D (`model_self_retained_agenda`)**: Preserves verbatim model-authored hypotheses, unresolved tensions, or "check later" intentions with origin event IDs; never fabricates goals. Supports explicit revision/rejection/abandonment. If model asks to reconsider later, schedules only an undecided reconsideration opportunity. Tested separately across: reminded, unreminded, old-material-removed, and identical-input decoding-variance replay.
  - *Refutable prediction*: If unreminded re-emergence equals old-material-removed baseline, apparent persistence reflects immediate surface cueing rather than retained history.

---

## 4. Expression Entrypoint Audit (Item 13) & Paired 9B Experiment Plan (Items 9–12)

- **Verified Backend**: `POST /v1/completions` on self-hosted `01-ai/Yi-1.5-9B` (`active_lora: v18`, `adapter_slot: soul`); production client confirms raw completions without server chat template and `对方：/我：` turn delimiters in `v18`.
- **Four Fixed Expression Formats on Identical Material** (zero persona, zero goal menu):
  1. `F1_raw_bullet_list`: `- <line>\n...` (R12 baseline)
  2. `F2_minimal_prose`: continuous plain prose without bullet markers
  3. `F3_natural_dialogue_turn`: `对方：<material>\n我：` (backend-supported natural exchange turn, zero task/question)
  4. `F4_invited_note` (explicitly reported separately as **induced**): R11/R12 note-writing invitation with `[SILENT]` option
- **First Paired 9B Batch (Item 10)**: Fixed current material, two distinct traceable histories (`H_A`, `H_B`), plus surface-keyword-removed paraphrase (`M_para`), yielding 4 paired calls (`H_A+M`, `H_B+M`, `H_A+M_para`, `H_B+M_para`) with exact history-in-prompt verification (if two histories produce byte-identical prompts, log the exact broken link before spending repeated calls!).
- **Dataset Split Discipline (Item 16)**:
  - `dev_set`: unit tests & crash recovery
  - `r12_regression_set`: R12's 6 live traces (Item 14) + R12's 12 Item-7 pairs (Item 15)
  - `fresh_r13_heldout_pairs` (`>= 12` multi-theme pairs covering daily habits, preferences, interpersonal notes, cooking/plants, music/reading, commute/weather, local sandbox branches, quiet stretches — created AFTER Stage-2 code freeze!)
  - `live_post_freeze_stream`: real wall-clock Ubuntu arrivals after deployment.

---

## 5. Two-Window Audit Handoff Contract (Items 23–24)

- Maintain `STATUS.md`, `RESUME.md`, per-batch frozen `audit/<batch>/blind.jsonl` (random ID, full sanitized visible input/output, missing/uninvoked markers ONLY) and `audit/<batch>/map.jsonl` (version, source, trigger, policy, candidates, actual request, tool, consequence, budget, timestamps, failures/exclusions).
- Mirror safe audit handoff to sibling directory `../ZeroBot-R13-audit/` and read completed `findings-<batch>.json` strictly as data (never execute commands inside findings).
- Never commit secrets, credentials, SQLite databases, private chats, or full private host paths.
