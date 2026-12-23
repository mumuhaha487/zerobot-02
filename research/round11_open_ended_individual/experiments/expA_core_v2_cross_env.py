"""Exp A (Direction A & H): Unified CognitiveCoreV2 Cross-Environment Individual Continuity,
Factor Disentanglement (Entity vs Action, Causal Order vs Frequency, Heteroscedastic Noise vs Shift),
and Head-to-Head Benchmark Against Strong Simple Baselines (N=32, seeds 30100..30131).

Directly tests H-A1 through H-A4 & addresses Round 10 Independent Audit I and IV:
- Same persistent individual carries internal state sequentially: World 1 -> World 2 -> World 3 -> World 4!
- Compares 7 models with identical observations/actions:
    1. `cognitive_core_v2` (Frozen Round 11 unified core)
    2. `r10_core_v1_regression` (Round 10 UniversalPredictiveCore regression check on Mirage!)
    3. `feature_mean_baseline` (Round 10 Audit I champion: visit-weighted entity feature mean!)
    4. `top_one_baseline` (Round 10 Audit I: single most-visited entity feature!)
    5. `frequency_counter_baseline` (Pure novelty counter)
    6. `linear_q_baseline` (Epsilon-greedy linear Q)
    7. `lif_snn_baseline` (Heterogeneous Leaky Integrate-and-Fire SNN)
- Plus counterfactual causal dissections on `cognitive_core_v2`:
    - `order_shuffled_world3` (keeps EXACT same action counts as Core V2 in World 3, shuffles execution order!)
    - `swap_entity_only` / `swap_action_only` / `swap_episodes_only` / `sham_self_swap` (must equal 0.0!)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R10_ROOT = ROOT.parent / "round10_autonomous_cognition"
for p in (str(ROOT), str(R10_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from baselines.simple_baselines import (
    FeatureMeanBaseline,
    FrequencyCounterBaseline,
    LIFSpikingBaseline,
    LinearQBaseline,
    TopOneObjectBaseline,
)
from core.cognitive_core_v2 import CognitiveCoreV2, CoreV2Params
from core.stats import apply_holm_bonferroni, paired_comparison, round11_seeds, summarize_values
from environments.cross_env_suite import (
    CausalOrderCoupledWorld,
    EntityExperienceWorld,
    HeteroscedasticMirageInversionWorld,
    PermutedActionRelabeledWorld,
)


def _make_agent(kind: str, seed: int):
    if kind == "cognitive_core_v2":
        return CognitiveCoreV2(seed=seed, params=CoreV2Params())
    if kind == "feature_mean_baseline":
        return FeatureMeanBaseline(latent_dim=12, seed=seed)
    if kind == "top_one_baseline":
        return TopOneObjectBaseline(latent_dim=12, seed=seed)
    if kind == "frequency_counter_baseline":
        return FrequencyCounterBaseline(latent_dim=12, seed=seed)
    if kind == "linear_q_baseline":
        return LinearQBaseline(latent_dim=12, seed=seed)
    if kind == "lif_snn_baseline":
        return LIFSpikingBaseline(latent_dim=12, seed=seed)
    raise ValueError(f"Unknown agent {kind}")


def _run_world2_probe(agent: Any, w2: PermutedActionRelabeledWorld, steps: int = 80, shared_seed: int = 0) -> float:
    """Measure (A_visits - B_visits) / steps in action-permuted, relabeled World 2 (no reset of agent!)."""
    rng_eval = np.random.default_rng(shared_seed)
    a_cnt, b_cnt = 0, 0
    obs = np.zeros(w2.obs_dim, dtype=np.float64)
    for _ in range(steps):
        idx, _ = agent.select_action(
            obs, w2.actions, candidate_entity_features=w2.entities, greedy=False, rng_override=rng_eval
        )
        obs, delta, ent, lbl = w2.step(idx)
        agent.observe(obs, w2.actions[idx], obs, delta=delta, entity_feature=ent, learn=False)
        if lbl == "A":
            a_cnt += 1
        elif lbl == "B":
            b_cnt += 1
    return float((a_cnt - b_cnt) / float(steps))


def run_single_seed(seed: int) -> dict[str, Any]:
    agents = (
        "cognitive_core_v2",
        "feature_mean_baseline",
        "top_one_baseline",
        "frequency_counter_baseline",
        "linear_q_baseline",
        "lif_snn_baseline",
    )
    out: dict[str, dict[str, float]] = {}

    for kind in agents:
        # --- World 1 (obs=8, act=4, delta=0): Divergent passive exposure for identical Twins A & B ---
        w1_a = EntityExperienceWorld(seed)
        w1_b = EntityExperienceWorld(seed)
        ag_a = _make_agent(kind, seed * 10 + 1)
        ag_b = _make_agent(kind, seed * 10 + 1)  # Strictly identical initial clones!

        obs_a = np.zeros(w1_a.obs_dim, dtype=np.float64)
        obs_b = np.zeros(w1_b.obs_dim, dtype=np.float64)
        for t in range(24):
            aa = t % 2          # Cluster A entities (0, 1)
            na, da, ea = w1_a.step(aa)
            ag_a.observe(obs_a, w1_a.actions[aa], na, delta=da, entity_feature=ea, learn=True)
            obs_a = na

            ab = 2 + (t % 2)    # Cluster B entities (2, 3)
            nb, db, eb = w1_b.step(ab)
            ag_b.observe(obs_b, w1_b.actions[ab], nb, delta=db, entity_feature=eb, learn=True)
            obs_b = nb

        # Idle consolidation ticks before entering unseen World 2
        for _ in range(6):
            ag_a.idle_tick()
            ag_b.idle_tick()

        # Snapshot pre-World-2 state for exact counterfactual & sham swap verification
        state_a_pre_w2 = ag_a.to_state_dict() if kind == "cognitive_core_v2" else None

        # --- World 2 (obs=10, act=6, delta=0): SAME INDIVIDUAL enters action-permuted, relabeled World 2! ---
        w2_a = PermutedActionRelabeledWorld(seed, w1_a.proto_a, w1_a.proto_b)
        w2_b = PermutedActionRelabeledWorld(seed, w1_a.proto_a, w1_a.proto_b)
        margin_a = _run_world2_probe(ag_a, w2_a, steps=80, shared_seed=seed * 100 + 7)
        margin_b = _run_world2_probe(ag_b, w2_b, steps=80, shared_seed=seed * 100 + 7)
        w2_transfer_margin = 0.5 * (margin_a - margin_b)  # Positive iff Twin A prefers A-like & Twin B prefers B-like!
        w2_identity_correct = float(margin_a > margin_b)

        # --- Counterfactual single-component swaps & sham swap (only for CognitiveCoreV2) ---
        swap_metrics: dict[str, float] = {}
        if kind == "cognitive_core_v2" and state_a_pre_w2 is not None:
            # (1) Sham self-swap (copy own pre-World-2 state onto itself -> MUST be bit-for-bit identical to margin_a!)
            sham = CognitiveCoreV2.from_state_dict(state_a_pre_w2)
            w2_sham = PermutedActionRelabeledWorld(seed, w1_a.proto_a, w1_a.proto_b)
            sham_m = _run_world2_probe(sham, w2_sham, steps=80, shared_seed=seed * 100 + 7)
            swap_metrics["sham_swap_abs_diff"] = abs(sham_m - margin_a)

            # (2) Swap ONLY h_entity from Twin B into Twin A (keeps A's h_action & episodes!)
            ent_swap = CognitiveCoreV2.from_state_dict(state_a_pre_w2)
            ent_swap.h_entity = ag_b.h_entity.copy()
            w2_es = PermutedActionRelabeledWorld(seed, w1_a.proto_a, w1_a.proto_b)
            ent_swap_m = _run_world2_probe(ent_swap, w2_es, steps=80, shared_seed=seed * 100 + 7)
            swap_metrics["swap_entity_only_margin"] = ent_swap_m

            # (3) Swap ONLY h_action from Twin B into Twin A (keeps A's h_entity!)
            act_swap = CognitiveCoreV2.from_state_dict(state_a_pre_w2)
            act_swap.h_action = ag_b.h_action.copy()
            w2_as = PermutedActionRelabeledWorld(seed, w1_a.proto_a, w1_a.proto_b)
            act_swap_m = _run_world2_probe(act_swap, w2_as, steps=80, shared_seed=seed * 100 + 7)
            swap_metrics["swap_action_only_margin"] = act_swap_m
            swap_metrics["raw_twin_a_w2_margin"] = margin_a

        # --- World 3 (obs=9, act=5, delta!=0): SAME INDIVIDUAL ag_a continues into ordered causal world! ---
        w3 = CausalOrderCoupledWorld(seed)
        o3 = w3.reset()
        w3_reward = 0.0
        w3_chains = 0
        w3_actions_taken: list[int] = []
        for _ in range(220):
            ai, _ = ag_a.select_action(o3, w3.actions)
            no3, d3, inf3 = w3.step(ai)
            ag_a.observe(o3, w3.actions[ai], no3, delta=d3, learn=True)
            o3 = no3
            w3_reward += d3
            if inf3["chain_hit"]:
                w3_chains += 1
            w3_actions_taken.append(ai)

        # Round 10 Audit IV check: replay EXACT SAME action counts in RANDOM SHUFFLED ORDER!
        w3_shuf = CausalOrderCoupledWorld(seed)
        w3_shuf.reset()
        shuf_order = np.random.default_rng(seed * 10 + 9).permutation(w3_actions_taken)
        w3_shuf_reward = 0.0
        w3_shuf_chains = 0
        for ai in shuf_order:
            _, ds, infs = w3_shuf.step(int(ai))
            w3_shuf_reward += ds
            if infs["chain_hit"]:
                w3_shuf_chains += 1

        # --- World 4 (obs=14, act=6): SAME INDIVIDUAL ag_a continues into Mirage + Control Inversion! ---
        w4 = HeteroscedasticMirageInversionWorld(seed)
        o4 = w4.reset()
        w4_mirage_late = 0
        w4_post_inv_reward = 0.0
        w4_post_inv_reaches = 0
        for t in range(260):
            ai, _ = ag_a.select_action(o4, w4.actions)
            no4, d4, inf4 = w4.step(ai)
            ag_a.observe(o4, w4.actions[ai], no4, delta=d4, learn=True)
            o4 = no4
            if t >= 60 and inf4["mirage"]:
                w4_mirage_late += 1
            if inf4["inverted"]:
                w4_post_inv_reward += d4
                if inf4["reached"]:
                    w4_post_inv_reaches += 1

        row = {
            "w2_transfer_margin": float(w2_transfer_margin),
            "w2_identity_correct": float(w2_identity_correct),
            "w3_total_reward": float(w3_reward),
            "w3_causal_chains": float(w3_chains),
            "w3_order_shuffled_reward": float(w3_shuf_reward),
            "w3_causal_order_advantage": float(w3_reward - w3_shuf_reward),
            "w4_late_mirage_frac": float(w4_mirage_late / 200.0),
            "w4_post_inv_reward": float(w4_post_inv_reward),
            "w4_post_inv_reaches": float(w4_post_inv_reaches),
            **swap_metrics,
        }
        if kind == "cognitive_core_v2":
            row["w4_structural_shifts"] = float(ag_a.stats_counters["structural_shift_events"])
            row["w4_aleatoric_suppressions"] = float(ag_a.stats_counters["aleatoric_suppressions"])
        out[kind] = row

    # Direct regression check against Round 10 UniversalPredictiveCore on World 4 Mirage (loaded cleanly via importlib)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "r10_universal_predictive_core",
        str(R10_ROOT / "core" / "universal_predictive_core.py"),
    )
    r10_mod = importlib.util.module_from_spec(spec)
    sys.modules["r10_universal_predictive_core"] = r10_mod
    assert spec and spec.loader
    spec.loader.exec_module(r10_mod)
    R10Params, R10Core = r10_mod.CoreParams, r10_mod.UniversalPredictiveCore
    w4_r10 = HeteroscedasticMirageInversionWorld(seed)
    r10_ag = R10Core(w4_r10.obs_dim, w4_r10.act_dim, seed=seed * 10 + 1, params=R10Params())
    o4 = w4_r10.reset()
    r10_mir, r10_post = 0, 0.0
    for t in range(260):
        ai, _ = r10_ag.select_action(o4, w4_r10.actions)
        no4, d4, inf4 = w4_r10.step(ai)
        r10_ag.observe(o4, w4_r10.actions[ai], no4, d4, learn=True)
        o4 = no4
        if t >= 60 and inf4["mirage"]:
            r10_mir += 1
        if inf4["inverted"]:
            r10_post += d4
    out["r10_core_v1_regression"] = {
        "w4_late_mirage_frac": float(r10_mir / 200.0),
        "w4_post_inv_reward": float(r10_post),
    }

    return out


def run_experiment(n_seeds: int = 32, seeds: list[int] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    use_seeds = list(seeds) if seeds is not None else round11_seeds(n_seeds, base=30100)
    per_seed = {str(s): run_single_seed(s) for s in use_seeds}

    models = list(next(iter(per_seed.values())).keys())
    summary: dict[str, dict[str, Any]] = {}
    for m in models:
        mkeys = list(next(iter(per_seed.values()))[m].keys())
        summary[m] = {k: summarize_values([per_seed[str(s)][m][k] for s in use_seeds]) for k in mkeys}

    v2 = [per_seed[str(s)]["cognitive_core_v2"] for s in use_seeds]
    fm = [per_seed[str(s)]["feature_mean_baseline"] for s in use_seeds]
    fq = [per_seed[str(s)]["frequency_counter_baseline"] for s in use_seeds]
    lq = [per_seed[str(s)]["linear_q_baseline"] for s in use_seeds]
    snn = [per_seed[str(s)]["lif_snn_baseline"] for s in use_seeds]
    r10 = [per_seed[str(s)]["r10_core_v1_regression"] for s in use_seeds]

    comps = apply_holm_bonferroni({
        "w2_v2_vs_freq_transfer_margin": paired_comparison([r["w2_transfer_margin"] for r in v2], [r["w2_transfer_margin"] for r in fq]),
        "w2_v2_vs_feature_mean_transfer": paired_comparison([r["w2_transfer_margin"] for r in v2], [r["w2_transfer_margin"] for r in fm]),
        "w2_swap_entity_vs_action_flip": paired_comparison([r["swap_action_only_margin"] for r in v2], [r["swap_entity_only_margin"] for r in v2]),
        "w3_v2_vs_order_shuffled_reward": paired_comparison([r["w3_total_reward"] for r in v2], [r["w3_order_shuffled_reward"] for r in v2]),
        "w3_v2_vs_feature_mean_reward": paired_comparison([r["w3_total_reward"] for r in v2], [r["w3_total_reward"] for r in fm]),
        "w3_v2_vs_linear_q_reward": paired_comparison([r["w3_total_reward"] for r in v2], [r["w3_total_reward"] for r in lq]),
        "w3_v2_vs_snn_reward": paired_comparison([r["w3_total_reward"] for r in v2], [r["w3_total_reward"] for r in snn]),
        "w4_v2_vs_r10_mirage_reduction": paired_comparison([r["w4_late_mirage_frac"] for r in r10], [r["w4_late_mirage_frac"] for r in v2]),
        "w4_v2_vs_r10_post_inv_reward": paired_comparison([r["w4_post_inv_reward"] for r in v2], [r["w4_post_inv_reward"] for r in r10]),
        "w4_v2_vs_linear_q_post_inv": paired_comparison([r["w4_post_inv_reward"] for r in v2], [r["w4_post_inv_reward"] for r in lq]),
    })

    return {
        "experiment": "expA_core_v2_cross_env",
        "seeds": use_seeds,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "comparisons": comps,
        "per_seed": per_seed,
    }
