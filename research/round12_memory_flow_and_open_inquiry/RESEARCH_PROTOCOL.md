# ZeroBot-02 Round 12 Pre-Registered Research Protocol (`RESEARCH_PROTOCOL`)

> **Stage 1 Protocol Freeze**: Committed on branch `round12-memory-flow-audit` from Round 11 baseline `f251bf76fbda6665a9494d2b564520742143ca4b` **prior to** freezing Round 12 runtime/experiment code, creating the Ubuntu isolated replica, executing any real 9B connectivity or experiment request, or collecting fresh unseen corpus records.

---

## 1. Scientific Objective & Anti-Self-Deception Boundaries

1. **Primary Low-Bar Question**: After `01-ai/Yi-1.5-9B` encounters an unprompted stretch of material with no user-assigned task, does it ever surface something it wants to clarify or investigate next — even once, even without ability to execute or delegate?
2. **Strict Prohibitions**:
   - No hardcoded survival drive, fixed persona, daily output quota, default pursuit, fixed question categories, answer menu, or questioning reward.
   - Silence, abandonment, mind-changing, and `"I don't know"` are explicitly valid outcomes.
   - Never request or store private chain-of-thought; record **only** visible inputs, raw visible outputs, and deterministic program decisions.
   - Never use event keywords, scenario IDs, pre-baked conclusions, or manual mappings to tell the model what to think about.
   - Never train or fine-tune on 9B evaluation items; never let a stronger external model substitute or backfill 9B's initial motive.
   - Never alter or overwrite any Round 1–11 files (`research/round11_open_ended_individual/` remains byte-identical).
   - Never modify, reset, lower thresholds on, or inject probe events into original `ZeroBot-Individual-01` or production `/workspace/zerobot-02`.

---

## 2. Shared Real-9B Budget Governance & Connectivity Verification (Item 3)

- **Authorized Shared Hourly Ceiling**: `<= 12 calls/hour` and `<= 2,400 tokens/hour` across **all** research processes combined (original `ZeroBot-Individual-01` + Ubuntu isolated replica + local experiment runner).
- **Mandatory Reserve for Original Individual**: Reserve at least `2 calls/hour` and `400 tokens/hour` for original `ZeroBot-Individual-01`. Therefore all Round 12 replica + experiment processes share a **persistent SQLite + file-lock rolling 1-hour governor capped at `<= 10 calls/hour` and `<= 2,000 tokens/hour`** (`core_r12/shared_budget.py`). Restarts CANNOT reset or bypass the rolling 3,600-second window.
- **No Paid External Calls**: Zero unauthorized paid API calls. Any unauthorized external Agent request (e.g., GPT) is recorded strictly as `pending_dispatch`, never simulated as executed.
- **Connectivity Verification Standard**: `model_online` starts `"unverified"` (`False`). Only an explicit tagged `connectivity_test` request succeeding against the real endpoint verifies connectivity, recording HTTP status, returned `model` field, verifiable `active_lora` (strictly `"unknown"` if backend omits or cannot prove it), request params, latency, token usage, and whether the server wraps the prompt with any template.

---

## 3. Per-Tick Accounting & Provenance Taxonomy (Item 4)

Every replica tick emits **exactly one** mutually exclusive `final_tick_state`:
`idle_no_input`, `ingested_below_threshold`, `budget_exhausted_sleep`, `model_offline_degraded`, `llm_request_failed`, `model_voluntary_silence`, `ordinary_output`, `duplicate_suppressed`, `candidate_idea_recorded`, `delegation_recorded`, `forced_diagnostic_no_call`.

Every tick logs independent gate values (`trigger_source`, `queue_len`, `tension_before`, `tension_after`, `delta_tension`, `replayed_count`, `new_events_count`, `budget_calls_1h`, `budget_tokens_1h`, `request_attempted`, `request_failed`, `voluntary_silence`, `ordinary_output`, `duplicate_flag`, `candidate_idea_flag`, `delegation_flag`) and maintains three separate counter families: `tick_counts`, `request_counts`, and `content_counts`.

Every event/memory carries an explicit `provenance` tag:
- `natural_arrival`
- `builtin_synthetic`
- `technical_telemetry`
- `external_text`
- `experimental_injection`
- `model_guess`
- `legacy_unknown` (assigned to all pre-existing R11 backup rows lacking provenance; never fabricated retroactively).

---

## 4. Pre-Registered Memory-Flow, Embedding, Retrieval & Wake Designs (Items 5–8)

1. **Item 5 (R11 Breakpoint Paired Replay)**: From a consistent snapshot of `ZeroBot-Individual-01`, feed identical post-cutoff events under two pre-formed distinct preferences (`pref_A`, `pref_B`), comparing: `raw_A`, `raw_B`, `swap_entity_only`, `sham_swap`, and `swap_action_only`. Inspect the exact constructed prompt using a non-calling `RecordingAdapter` (`forced_diagnostic`) whenever natural wake does not trigger; retain all non-triggered samples.
2. **Item 6 (`embed_text_latent` Audit & Interpretable Multilingual Baseline)**: Probe R11 `embed_text_latent` across Chinese paraphrases, English paraphrases, ID/number substitutions, entity swaps with fixed wording, word-order shuffles, and unrelated text. Pair it with an interpretable zero-label multilingual character-bigram + word-token TF-IDF/BM25-lite retriever (`MultilingualLexicalRetriever`).
3. **Item 7 (Three Switchable Retrieval Policies at the Real Daemon Entrypoint)**:
   - **Policy A (`legacy_salience_recency`)**: R11 token-overlap + salience + decay + access-count cooling (`0.65 * overlap + 0.35 * salience`).
   - **Policy B (`feature_mean_retrieval`)**: `0.50 * lexical_overlap + 0.50 * max(0.0, cos(mem_vec, feature_mean_vec))` multiplied by `decay * cool`.
   - **Policy C (`h_entity_ranked_retrieval`)**: `0.50 * lexical_overlap + 0.50 * max(0.0, cos(mem_vec, h_entity_vec))` multiplied by `decay * cool`.
   - **Frozen Invariants**: Identical candidate pool (`limit_pool=250`, quarantined guesses), identical visible top-K (`K=4`), identical character budget (`max_chars=900`), deterministic tie-breaking `(score DESC, ts DESC, mem_id DESC)`, and **strict read-only isolated snapshot per query** (zero `access_count` mutation between A/B/C!).
   - **Two-Stage Reporting**: Stage 1 runs full no-LLM paired preference swaps measuring memory-set Jaccard, rank order change, and prompt byte diff; Stage 2 runs real 9B within shared budget including a **fixed-identical-prompt replay arm** to separate preference effect from decoding variance.
4. **Item 8 (When to Speak & Toggleable Replay-Discrepancy Gate)**:
   - Benchmark 6 stream regimes: `no_new_input`, `normal_repetition`, `substantive_change`, `telemetry_only`, `replay_only`, `true_no_change`.
   - Separate `periodic_check`, `external_event_trigger`, `internal_state_only_trigger`, and `forced_diagnostic`.
   - Implement toggleable `replay_discrepancy_gate` (default `False` on diagnostic baseline, `True` on experimental replica arm): after offline replay, detect pairs `(mem_id_1, mem_id_2)` sharing high lexical/entity anchor overlap (`>= 0.25`) while exhibiting newly divergent numeric/polarity/latent values (`latent_cos <= 0.15` or numeric delta); track `first_detected_tick` and `consumed` dedup key so each pair grants at most ONE check opportunity without writing any contradiction conclusion into the prompt. Compare against equal-budget `periodic_check` and `simple_memory_compare`.

---

## 5. Pre-Registered Open Expression, Revisit & Delegation Protocol (Items 9–12)

1. **Fresh Unseen Corpus (`>= 24` natural continuous records, created AFTER code freeze)**:
   - Must cover **Chinese and English**, explicitly tagged with `language` and `model_template_mode` (`raw_completions_no_chat_template`).
   - Six categories with zero pre-written questions/answers: `mundane`, `unrelated`, `normal_same_object_change`, `multi_object_cross`, `mutual_correction`, `outdated_info`.
   - Split by whole episode/source (no title-only swaps); natural observations and synthetic stress tests kept in strictly separate tables.
   - All `>= 24` records run full no-LLM diagnostics; real 9B runs in strictly pre-ordered budgeted batches within the shared hourly cap (unexecuted items retained honestly as `budget_deferred`).
2. **Three Prompt Conditions on Identical Material**:
   - `C1_minimal_raw`: Material only + minimal stop boundary (`\n`), zero instruction asking for questions or notes.
   - `C2_r11_self_note`: Round 11 note-writing prompt (`Quiet room... Self-note:` / Chinese equivalent matched strictly by language).
   - `C3_ablated_key_experience`: Key experience replaced/removed with length-matched mundane material.
   - Deterministic (`temperature=0.0`) separated from sampling (`temperature=0.6`). Zero carry-over across samples.
3. **Blind Audit Pair (Item 15)**:
   - `BLIND_REVIEW_PACK.json` / `.md`: Shuffled random IDs (`BR-001..`), full sanitized visible prompt, raw visible output, minimal provenance; all blanks/failures preserved; zero arm/strategy/score/interpretation leakage.
   - `UNBLIND_MAP_AND_EVIDENCE_INDEX.json` / `.md`: 1-to-1 exact reconciliation map with SHA-256 verification.
4. **Revisit & Delegation (Items 11–12)**:
   - Revisit turns OFF recent-note backfill and audits summaries/retrieval/tool receipts for accidental leakage; runs same-checkpoint ablation removing old material.
   - Delegation parser v2 explicitly handles 6 edge classes (`negation`, `retrospective`, `third_party_quote`, `missing_object`, `valid_request`, `tool_failure`) and dispatches authorized read-only local Agent tools (`local_calc`, `local_corpus_search`) while recording unauthorized external Agents strictly as `pending_dispatch`.

---

## 6. Pre-Registered Round 11 Gap Fixes & Replica Crash-Recovery Suite (Items 13–14)

- **Item 13 (New files under `r11_gap_fixes/`, original R11 files untouched)**:
  - `fix_expB`: True 100-tick mundane stream execution (zero method-name hardcoding), shared entity IDs across repeats/changes/contradictions, `id_only_rule_baseline`, strict zero ground-truth visibility.
  - `fix_expC`: Add incoherent word-salad FP probes and concise valid-question FN probes against R11 `evaluate_open_output`.
  - `fix_expD`: Side-by-side comparison of R11 `expD._detect_help_intent`, R11 `detect_model_delegation_intent`, and R12 `parse_delegation_intent_v2` on identical 12 transcripts + 6 edge cases.
  - `fix_expE`: On local frozen `Qwen/Qwen2.5-0.5B-Instruct`, compare 1-D action-index baseline vs 8-D `CognitiveCoreV2` state and test action-reordering shortcut exposure (9B white-box unavailable locally -> explicitly reported).
  - `fix_expF`: Apply identical contradicting event + `mark_falsified()` to BOTH `quarantined` and `mixed`, toggling ONLY `quarantine_guesses`, and record exact retrieved text entering the model.
- **Item 14 (Throwaway Replica Copy Crash-Recovery Tests)**:
  - Graceful restart, abrupt crash with committed post-checkpoint events (`events_after_last_ckpt > 0`), duplicate delivery, model timeout, budget exhaustion across restart, and service recovery — compared field-by-field against uninterrupted control (`pending_queue`, `last_obs`, `recent_outputs`, `hourly_window`, `core_state`, `last_processed_seq_id`, no duplicate delegation execution).
