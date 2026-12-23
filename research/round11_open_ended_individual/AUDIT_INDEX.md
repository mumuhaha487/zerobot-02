# ZeroBot-02 Round 11 Independent Audit Index (`AUDIT_INDEX`)

> Pure structural locator index for independent code review and replication. All paths are relative to `research/round11_open_ended_individual/`. Line ranges and SHA-256 prefixes were extracted mechanically by `generate_audit_index.py`.

---

## 1. Repository, Branch & Staged Commit Sequence

- **Repository**: `https://github.com/mumuhaha487/zerobot-02`
- **Round 10 Starting Baseline (`main`)**: `8f487acdb0fa13114e13a94c6c1959c0ff58aca7`
- **Branch**: `main` (staged Round 11 commits fast-forwarded directly onto `main`)
- **Staged Pre-Execution Commits**:
  1. Protocol & Hypotheses Freeze: `718011b81a6f2429ae9ac4d39ef0f9f6f6edc9e6`
  2. Core, Epistemic Memory, Baselines & Runtime Freeze: `39c27c99cf7f7656c3f23331c40b9e2d63504189`
  3. Post-Core-Freeze Held-Out Environments & Experiments A–F: `1f79dcd68bb96945e9fb236e5bf297c5b6d17564`
  4. Pre-Execution `expE` Hook Training Fix: `96513dc4d15f9d28f775ef070cdee3f241134d47`
  5. Post-Audit Determinism Fixes (`expA` sys.path isolation, `expB` `blake2b` replacing `hash()`), `RESULTS.json`, `raw_results/`: `c456d049aa4a23fef43d78da4408a825093f05b2`
  6. Final Round 11 Reports, `AUDIT_INDEX.md`, and live Ubuntu runtime observations: `4d430b8e0b004f7abecd1fbc0f01608327bff006` (followed by branch-reference alignment on `main`).

---

## 2. Core Cognitive, Memory, Statistics & Baseline Modules

| File (`sha256[:16]`) | Symbol / Role | Line Range |
|---|---|---|
| `core/cognitive_core_v2.py` (`51cffae2da0c883e`) | `CoreV2Params` (frozen hyperparameters) | `L43-L65` |
| `core/cognitive_core_v2.py` | `_project_vec` / `_unit` (dimension-agnostic random projection) | `L68-L86` |
| `core/cognitive_core_v2.py` | `CognitiveCoreV2._get_aleatoric_var` (heteroscedastic variance baseline) | `L142-L147` |
| `core/cognitive_core_v2.py` | `CognitiveCoreV2.predict_latent` & `_step_score` (forward latent model & scoring) | `L156-L203` |
| `core/cognitive_core_v2.py` | `CognitiveCoreV2.select_action` (core action decision function) | `L205-L274` |
| `core/cognitive_core_v2.py` | `CognitiveCoreV2.observe` (internal state update: `h_entity`, `h_action`, `var_ema`, `tension`) | `L276-L402` |
| `core/cognitive_core_v2.py` | `CognitiveCoreV2.idle_tick` & `offline_replay` | `L404-L444` |
| `core/cognitive_core_v2.py` | `CognitiveCoreV2.get_runtime_state_vector` (8-D runtime vector for LLM coupling) | `L446-L454` |
| `core/cognitive_core_v2.py` | `CognitiveCoreV2.to_state_dict` / `from_state_dict` (checkpoint & swap API) | `L456-L508` |
| `core/memory_store.py` (`90fd186f0e9914b4`) | `MemoryKind` (7 epistemic provenance types) | `L27-L34` |
| `core/memory_store.py` | `semantic_fingerprint` & `jaccard_similarity` (idea deduplication) | `L50-L61` |
| `core/memory_store.py` | `EpistemicMemoryStore._init_schema` (SQLite WAL tables) | `L78-L169` |
| `core/memory_store.py` | `record_event` (idempotent event ingestion) & `add_memory` | `L191-L266` |
| `core/memory_store.py` | `mark_falsified`, `retrieve_memories` (quarantine filter), `apply_natural_decay` | `L268-L336` |
| `core/memory_store.py` | `record_open_idea`, `record_delegation_intent`, `save_checkpoint` / `load_latest_checkpoint` | `L338-L456` |
| `core/stats.py` (`1ffe359bf3561d39`) | `round11_seeds`, `js_divergence`, `summarize_values`, `paired_comparison`, `apply_holm_bonferroni` | `L17-L145` |
| `baselines/simple_baselines.py` (`6de0907b6dff8a98`) | `FeatureMeanBaseline`, `TopOneObjectBaseline`, `FrequencyCounterBaseline` | `L27-L152` |
| `baselines/simple_baselines.py` | `EMABanditBaseline`, `LinearQBaseline`, `LIFSpikingBaseline` | `L155-L259` |
| `baselines/simple_baselines.py` | `SimpleNonAutonomousComposite` (reverse-research baseline) | `L268-L299` |

---

## 3. Adapters, Persistent Runtime & Deployment

| File (`sha256[:16]`) | Symbol / Role | Line Range |
|---|---|---|
| `adapters/llm_adapter.py` (`0bc285e48be9ecba`) | `NullOfflineAdapter` (offline fallback) | `L50-L68` |
| `adapters/llm_adapter.py` | `Yi9BCompletionsAdapter.complete` (HTTP `/v1/completions` read-only client, retry & outage tracking) | `L111-L201` |
| `adapters/agent_delegation.py` (`3b16f655a071d965`) | `_safe_eval_expr`, `detect_model_delegation_intent`, `ReadOnlyAgentHub.execute_readonly` | `L40-L142` |
| `adapters/experience_feeds.py` (`76607e0df10bfa8a`) | `collect_system_telemetry_event`, `fetch_public_open_headline` (public HN feed) | `L40-L90` |
| `runtime/individual_daemon.py` (`a81b20abebcfb30f`) | `SingleInstanceLock` (exclusive runtime lock) | `L110-L151` |
| `runtime/individual_daemon.py` | `PersistentIndividualRuntime.ingest_event` (idempotent event + CoreV2 update) | `L253-L292` |
| `runtime/individual_daemon.py` | `_build_neutral_reflection_prompt` & `maybe_wake_and_reflect` (tension gate, budget gate, loop guard, LLM call) | `L294-L455` |
| `runtime/individual_daemon.py` | `step_tick`, `save_checkpoint`, `rollback_to_checkpoint`, `_check_real_milestones` | `L457-L529` |
| `runtime/individual_daemon.py` | `_start_observer_http` (read-only observer API on port `18701`) | `L591-L685` |
| `deployment/deploy_ubuntu.py` (`d7e8727b304e338b`) | `deploy_and_start` (isolated user-level deployment, no production path touched) | `L90-L156` |
| `deployment/zerobot-individual-01.service` | User `systemd` unit definition | Full file |

---

## 4. Held-Out Environments & Formal Experiments (A–F)

| File (`sha256[:16]`) | Ground Truth / Reward / Prompt / Model Call / Control Locations | Line Range |
|---|---|---|
| `environments/cross_env_suite.py` (`236f56f852458136`) | `EntityExperienceWorld` (W1 reward & ground-truth prototypes) | `L27-L54` |
| `environments/cross_env_suite.py` | `PermutedActionRelabeledWorld` (W2 action permutation & dim shift) | `L57-L91` |
| `environments/cross_env_suite.py` | `CausalOrderCoupledWorld` (W3 3-step chain + shortcut reward) | `L94-L149` |
| `environments/cross_env_suite.py` | `HeteroscedasticMirageInversionWorld` (W4 mirage noise + step-100 inversion) | `L152-L212` |
| `experiments/expA_core_v2_cross_env.py` (`863a8d9d602f12c7`) | `_make_agent`, `_run_world2_probe`, `run_single_seed` (swaps, order-shuffle, R10 v1 regression), `run_experiment` | `L50-L288` |
| `experiments/expB_wake_timing_schedulers.py` (`871f9faa8c492b9f`) | `_generate_stream` (ground-truth `worth_waking`), `_eval_scheduler` (9 schedulers incl. `direct_memory_lookup_baseline`), `run_experiment` | `L30-L234` |
| `experiments/expC_open_ideation_and_counterexamples.py` (`2784c4baeeac50eb`) | `evaluate_open_output` (anti-cheat joint metric), `_build_neutral_yi_prompt`, `_load_yi9b_adapter`, `run_experiment` (6 counterexamples + `SimpleNonAutonomousComposite` + 5 Yi-9B arms) | `L184-L401` |
| `experiments/expD_open_purpose_and_delegation.py` (`9e2829718ea13d4c`) | `_detect_skepticism`, `_detect_help_intent`, `run_experiment` (12 scenarios × 4 Yi-9B prompts + fixed-threshold rule) | `L141-L273` |
| `experiments/expE_runtime_state_llm_coupling.py` (`84fef8606602ed6f`) | `_generate_real_runtime_states` (real `CognitiveCoreV2` 8-D states), `GatedMidLayerBridge`, `_forward_steered`, `_gen_18`, `run_experiment` (Qwen2.5-0.5B neutral audit + KL vs unreg) | `L67-L367` |
| `experiments/expF_memory_provenance_quarantine.py` (`848ba0eaadce4ff6`) | `run_numeric_single_seed` (32 SQLite multi-restart), `run_experiment` (12 Yi-9B anti-echo-chamber) | `L47-L191` |

---

## 5. Raw Result Files, SHA-256 Digests & Reproduction Commands

| Result Artifact | SHA-256 Digest (matches `RESULTS.json`) |
|---|---|
| `raw_results/expA_core_v2_cross_env.json` | `7268b4a9b091a4f7199f6c6b23d9cf73b6e11e81e590f1aa9a659fdc8e39cf83` |
| `raw_results/expB_wake_timing_schedulers.json` | `ab2cc4331cc0560d82022b6eb7c6776c59bd830ef3080e28b922771eb7340928` |
| `raw_results/expC_open_ideation_and_counterexamples.json` | `fccc6344676ff503909fd6f32b1395e4fa3d130c143bc0948fa6582f33e7d5ce` |
| `raw_results/expD_open_purpose_and_delegation.json` | `c99f1119c08bfd6f8f6591a54434f179bc3666c18e59921f241c538c0c5fdc9d` |
| `raw_results/expE_runtime_state_llm_coupling.json` | `2998024b66f537d12bcf7b9e6536a7a522578371edf6da323f04b84d0127d6f7` |
| `raw_results/expF_memory_provenance_quarantine.json` | `92340d1263b842cb69c0a9fcdedce1d9427b4903b8d24f0390c2597f044e482c` |
| `raw_results/ubuntu_runtime_snapshot.json` | Sanitized live runtime receipt (`2026-12-23T05:09:47Z`) |

### Exact Reproduction & Audit Commands

```bash
# 1. Verify all 6 raw JSON SHA-256 digests and spot-reproduce deterministic seeds (expA, expB, expF)
python -B research/round11_open_ended_individual/verify_repro.py

# 2. Run all 8 unit, AST domain-agnostic, epistemic quarantine, anti-cheat & 15-item resilience tests
python -B -m unittest discover -s research/round11_open_ended_individual/tests -v

# 3. Re-extract AST line numbers & SHA-256 prefixes across all Round 11 Python files
python -B research/round11_open_ended_individual/generate_audit_index.py

# 4. Full re-execution (requires authorized Yi-1.5-9B endpoint for expC/D/F and local Qwen2.5-0.5B cache for expE)
python -B research/round11_open_ended_individual/run_all.py
```
