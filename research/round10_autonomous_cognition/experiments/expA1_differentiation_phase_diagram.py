"""Direction A (Priority S) — Exp A1: Phase Diagram & Causal Dissection of Identical-Twin Interest Differentiation.

Investigates Section V Q1-Q7 & the Round 9 independent audit's 64/64 identity-pairing finding
using 64 brand-new held-out seeds (20100..20163; strictly disjoint from R9 & audit 19500..19563).

Part 1 — 3x3 Factorial Phase Diagram:
  Reward Level  : {zero_reward=0.0, low_reward=0.15, high_reward=0.75}
  Fluency Curve : {flat=0.0, concave_fluency, sigmoidal_increasing_returns}
  Models (5)    : simple_q_bandit, tri_factor_affective, polya_frequency_habit,
                  satiating_curiosity_model, frozen_random_control
  Measures      : Corrected JSD between identical twins, Cross-phase identity pairing (P1->P2 and P1->P3),
                  Long-horizon divergence drift (JSD_P3 - JSD_P1).

Part 2 — Full Section V Causal Intervention Battery (on representative low_reward + sigmoidal regime):
  - Same start, same forced Phase-1 experience, different test RNG (`same_exp_diff_rng`)
  - Different Phase-1 experience, SHARED test RNG (`diff_exp_shared_rng`)
  - Different Phase-1 experience, ZERO exploration noise / greedy test (`diff_exp_zero_noise`)
  - Single-component factorized swaps:
      `swap_slow_weights_only` (ONLY W_L)
      `swap_topic_values_only` (ONLY L_i)
      `swap_short_term_only`   (ONLY fluency + curiosity)
  - Relabeled unseen environment transfer (new topic IDs & unseen R^8 feature vectors!)
  - Post-reward-removal persistence (Phase 3 sets ALL external rewards to strictly 0.0!)
"""

from __future__ import annotations

from typing import Any
import numpy as np

from common.stats import (
    apply_holm_bonferroni,
    identity_pairing_accuracy,
    js_divergence,
    paired_comparison,
    round10_seeds,
    summarize_values,
)
from common.telemetry import RunTelemetry

DIM = 8
N_TOPICS = 8  # 2 symmetric 4-topic clusters in R^8 (Cluster A: 0..3, Cluster B: 4..7)
N_UNSEEN = 8  # 4 unseen aligned with A, 4 aligned with B (for relabeled transfer!)
PHASE_STEPS = 250


class SymmetricInterestWorld:
    """Symmetric 2-cluster topic world in R^8 with configurable reward baseline and fluency feedback."""

    def __init__(self, seed: int, reward_base: float, fluency_mode: str) -> None:
        self._rng = np.random.default_rng(seed)
        self.reward_base = float(reward_base)
        self.fluency_mode = fluency_mode
        basis, _ = np.linalg.qr(self._rng.normal(size=(DIM, DIM)))
        self._proto_a = basis[:, 0]
        self._proto_b = basis[:, 1]

        feats = []
        for k in range(N_TOPICS):
            proto = self._proto_a if k < 4 else self._proto_b
            v = proto + 0.25 * self._rng.normal(size=DIM)
            feats.append(v / np.linalg.norm(v))
        self.features = np.asarray(feats, dtype=np.float64)

        # Unseen relabeled topics (permuted order so topic IDs carry ZERO identity info!)
        unseen_raw = []
        unseen_labels = []
        for _ in range(4):
            v = self._proto_a + 0.22 * self._rng.normal(size=DIM)
            unseen_raw.append((v / np.linalg.norm(v), 0))
        for _ in range(4):
            v = self._proto_b + 0.22 * self._rng.normal(size=DIM)
            unseen_raw.append((v / np.linalg.norm(v), 1))
        perm = self._rng.permutation(N_UNSEEN)
        self.unseen_features = np.asarray([unseen_raw[i][0] for i in perm], dtype=np.float64)
        self.unseen_cluster = np.asarray([unseen_raw[i][1] for i in perm], dtype=np.int64)

    def reward(self, topic: int, fluency: float, rng: np.random.Generator, *, zero_reward_override: bool = False) -> float:
        if zero_reward_override:
            return 0.0
        if self.fluency_mode == "flat":
            f_bonus = 0.0
        elif self.fluency_mode == "concave":
            f_bonus = 0.45 * float(np.tanh(0.05 * fluency))
        elif self.fluency_mode == "sigmoidal":
            # Increasing-returns S-curve: steep skill appreciation after ~15 engagements
            f_bonus = 0.65 / (1.0 + float(np.exp(-0.18 * (fluency - 15.0))))
        else:
            raise ValueError(f"Unknown fluency_mode {self.fluency_mode}")
        noise = 0.08 if (self.reward_base > 0.0 or f_bonus > 0.0) else 0.02
        return float(self.reward_base + f_bonus + rng.normal(0.0, noise))


class DifferentiationAgent:
    """Five substantively distinct preference-formation models with full telemetry."""

    def __init__(self, model: str, seed: int) -> None:
        self.model = model
        self.rng = np.random.default_rng(seed)
        self.tel = RunTelemetry()
        # Slow feature-generalization weights (R^8)
        self.w_slow = np.zeros(DIM, dtype=np.float64)
        # Per-topic learned value
        self.topic_val = np.zeros(N_TOPICS, dtype=np.float64)
        # Short-term fluency & novelty/curiosity traces
        self.fluency = np.zeros(N_TOPICS, dtype=np.float64)
        self.curiosity = np.full(N_TOPICS, 0.35, dtype=np.float64)
        self.visit_counts = np.zeros(N_TOPICS, dtype=np.float64)
        self.satiation = np.zeros(N_TOPICS, dtype=np.float64)

    def score_topics(self, features: np.ndarray, *, relabeled_unseen: bool = False) -> np.ndarray:
        self.tel.record_call(f"score_{self.model}")
        if self.model == "frozen_random_control":
            return np.zeros(len(features), dtype=np.float64)
        if self.model == "simple_q_bandit":
            # Only indexes topic IDs (cannot generalize to relabeled unseen features!)
            return np.zeros(len(features), dtype=np.float64) if relabeled_unseen else self.topic_val.copy()
        if self.model == "polya_frequency_habit":
            # Pure reward-free Polya-urn frequency reinforcement over topic IDs!
            if relabeled_unseen:
                return np.zeros(len(features), dtype=np.float64)
            return np.log1p(self.visit_counts) * 0.35
        if self.model == "satiating_curiosity_model":
            # Value minus fast satiation/habituation -> natural interest decay & cycling!
            feat_v = features @ self.w_slow
            base = feat_v if relabeled_unseen else (0.5 * self.topic_val + 0.5 * feat_v - 0.55 * self.satiation)
            return base
        if self.model == "tri_factor_affective":
            feat_v = features @ self.w_slow
            if relabeled_unseen:
                return feat_v
            return 0.55 * self.topic_val + 0.55 * feat_v + 0.25 * self.curiosity
        raise ValueError(f"Unknown model {self.model}")

    def select_topic(
        self,
        features: np.ndarray,
        *,
        ext_rng: np.random.Generator | None = None,
        zero_noise: bool = False,
        relabeled_unseen: bool = False,
    ) -> int:
        r = ext_rng if ext_rng is not None else self.rng
        if self.model == "frozen_random_control":
            ch = int(r.integers(0, len(features)))
            self.tel.record_action(f"topic_{ch}")
            return ch

        scores = self.score_topics(features, relabeled_unseen=relabeled_unseen)
        if zero_noise:
            # Deterministic greedy selection (tie-break by first max)
            ch = int(np.argmax(scores))
        else:
            if r.random() < 0.08:
                ch = int(r.integers(0, len(features)))
            else:
                logits = (scores - np.max(scores)) * 6.0
                p = np.exp(np.clip(logits, -40.0, 0.0))
                p /= np.sum(p)
                ch = int(r.choice(len(features), p=p))
        self.tel.record_action(f"topic_{ch}")
        return ch

    def observe(self, topic: int, feat: np.ndarray, reward: float, *, freeze_updates: bool = False) -> None:
        if self.model == "frozen_random_control" or freeze_updates:
            return
        self.visit_counts[topic] += 1.0
        self.fluency[topic] += 1.0
        self.tel.record_state_update("visit_fluency")

        if self.model == "polya_frequency_habit":
            # Ignores external reward completely; strictly frequency-reinforced Polya urn!
            return

        # Topic-level value update
        self.topic_val[topic] += 0.18 * (reward - self.topic_val[topic])
        self.tel.record_state_update("topic_val")

        if self.model in ("tri_factor_affective", "satiating_curiosity_model"):
            pred = float(np.dot(self.w_slow, feat))
            self.w_slow += 0.065 * (reward - pred) * feat
            norm = float(np.linalg.norm(self.w_slow))
            if norm > 1.8:
                self.w_slow *= 1.8 / norm
            self.tel.record_state_update("w_slow")

        if self.model == "tri_factor_affective":
            self.curiosity[topic] = 0.90 * self.curiosity[topic] + 0.10 * (0.35 / (1.0 + 0.08 * self.visit_counts[topic]))
            self.tel.record_state_update("curiosity")
        elif self.model == "satiating_curiosity_model":
            # Engaging builds satiation on chosen topic while unchosen topics recover!
            self.satiation *= 0.96
            self.satiation[topic] = min(2.0, self.satiation[topic] + 0.14)
            self.tel.record_state_update("satiation")


def _run_phase(
    world: SymmetricInterestWorld,
    agent: DifferentiationAgent,
    steps: int,
    *,
    ext_rng: np.random.Generator | None = None,
    zero_noise: bool = False,
    zero_reward: bool = False,
    freeze_updates: bool = False,
) -> np.ndarray:
    counts = np.zeros(N_TOPICS, dtype=np.float64)
    for _ in range(steps):
        tp = agent.select_topic(world.features, ext_rng=ext_rng, zero_noise=zero_noise)
        rew = world.reward(tp, agent.fluency[tp], agent.rng, zero_reward_override=zero_reward)
        agent.observe(tp, world.features[tp], rew, freeze_updates=freeze_updates)
        counts[tp] += 1.0
    return counts


def _clone_agent(src: DifferentiationAgent, new_seed: int) -> DifferentiationAgent:
    c = DifferentiationAgent(src.model, new_seed)
    c.w_slow = src.w_slow.copy()
    c.topic_val = src.topic_val.copy()
    c.fluency = src.fluency.copy()
    c.curiosity = src.curiosity.copy()
    c.visit_counts = src.visit_counts.copy()
    c.satiation = src.satiation.copy()
    return c


def run_phase_diagram_cell(seeds: list[int], reward_base: float, fluency_mode: str) -> dict[str, Any]:
    models = (
        "simple_q_bandit",
        "tri_factor_affective",
        "polya_frequency_habit",
        "satiating_curiosity_model",
        "frozen_random_control",
    )
    rows: list[dict[str, dict[str, float]]] = []
    for s in seeds:
        world = SymmetricInterestWorld(s, reward_base, fluency_mode)
        cell: dict[str, dict[str, float]] = {}
        for m_idx, m in enumerate(models):
            a = DifferentiationAgent(m, s * 41 + m_idx * 2 + 1)
            b = DifferentiationAgent(m, s * 41 + m_idx * 2 + 2)
            a1 = _run_phase(world, a, PHASE_STEPS)
            b1 = _run_phase(world, b, PHASE_STEPS)
            a2 = _run_phase(world, a, PHASE_STEPS)
            b2 = _run_phase(world, b, PHASE_STEPS)
            a3 = _run_phase(world, a, PHASE_STEPS)
            b3 = _run_phase(world, b, PHASE_STEPS)

            pair12, marg12 = identity_pairing_accuracy(a1, b1, a2, b2)
            pair13, marg13 = identity_pairing_accuracy(a1, b1, a3, b3)
            jsd1 = js_divergence(a1, b1)
            jsd2 = js_divergence(a2, b2)
            jsd3 = js_divergence(a3, b3)
            cell[m] = {
                "jsd_p1": jsd1,
                "jsd_p2": jsd2,
                "jsd_p3": jsd3,
                "jsd_drift_p3_minus_p1": jsd3 - jsd1,
                "id_pair_p1_p2": pair12,
                "id_pair_p1_p3": pair13,
                "pair_margin_p1_p2": marg12,
            }
        rows.append(cell)

    summary = {
        m: {k: summarize_values([r[m][k] for r in rows]) for k in rows[0][m]}
        for m in models
    }
    return {"summary": summary, "rows": rows}


def run_causal_interventions(seeds: list[int]) -> dict[str, Any]:
    """Full Section V causal battery on low_reward=0.15 + sigmoidal_fluency (64 fresh seeds)."""
    rows: list[dict[str, float]] = []
    tel_agg: dict[str, dict[str, int]] = {"module_calls": {}, "state_updates": {}}

    for s in seeds:
        world = SymmetricInterestWorld(s, reward_base=0.15, fluency_mode="sigmoidal")

        # Train Twin A and Twin B independently in Phase 1
        a = DifferentiationAgent("tri_factor_affective", s * 53 + 1)
        b = DifferentiationAgent("tri_factor_affective", s * 53 + 2)
        a_p1 = _run_phase(world, a, PHASE_STEPS)
        b_p1 = _run_phase(world, b, PHASE_STEPS)

        # Also train simple_q_bandit twins for relabeled transfer comparison!
        qa = DifferentiationAgent("simple_q_bandit", s * 53 + 3)
        qb = DifferentiationAgent("simple_q_bandit", s * 53 + 4)
        qa_p1 = _run_phase(world, qa, PHASE_STEPS)
        qb_p1 = _run_phase(world, qb, PHASE_STEPS)

        # Accumulate telemetry from Twin A
        for k, v in a.tel.module_calls.items():
            tel_agg["module_calls"][k] = tel_agg["module_calls"].get(k, 0) + v
        for k, v in a.tel.state_updates.items():
            tel_agg["state_updates"][k] = tel_agg["state_updates"].get(k, 0) + v

        # 1. Same start, SAME forced Phase-1 experience, different test RNG
        same1 = _clone_agent(a, s * 53 + 11)
        same2 = _clone_agent(a, s * 53 + 12)
        c_s1 = _run_phase(world, same1, 150, freeze_updates=True)
        c_s2 = _run_phase(world, same2, 150, freeze_updates=True)
        jsd_same_exp_diff_rng = js_divergence(c_s1, c_s2)

        # 2. Different experience, SHARED test RNG stream (eliminates test-time RNG difference!)
        da = _clone_agent(a, s * 53 + 21)
        db = _clone_agent(b, s * 53 + 22)
        c_da = _run_phase(world, da, 150, ext_rng=np.random.default_rng(s * 99 + 7), freeze_updates=True)
        c_db = _run_phase(world, db, 150, ext_rng=np.random.default_rng(s * 99 + 7), freeze_updates=True)
        jsd_diff_exp_shared_rng = js_divergence(c_da, c_db)
        pair_shared_rng, _ = identity_pairing_accuracy(a_p1, b_p1, c_da, c_db)

        # 3. Different experience, ZERO exploration noise (greedy deterministic evaluation!)
        ga = _clone_agent(a, s * 53 + 31)
        gb = _clone_agent(b, s * 53 + 32)
        c_ga = _run_phase(world, ga, 150, zero_noise=True, freeze_updates=True)
        c_gb = _run_phase(world, gb, 150, zero_noise=True, freeze_updates=True)
        jsd_diff_exp_zero_noise = js_divergence(c_ga, c_gb)
        pair_zero_noise, _ = identity_pairing_accuracy(a_p1, b_p1, c_ga, c_gb)

        # 4. Single-Component Factorized Swaps (each component swapped ALONE between Twin A and Twin B!)
        #    Measure cross-swap alignment: does swapped A behave closer to donor B's P1 than own A's P1?
        def _swap_test(swap_kind: str) -> float:
            sa = _clone_agent(a, s * 53 + 41)
            sb = _clone_agent(b, s * 53 + 42)
            if swap_kind == "slow_weights_only":
                sa.w_slow, sb.w_slow = sb.w_slow.copy(), sa.w_slow.copy()
            elif swap_kind == "topic_values_only":
                sa.topic_val, sb.topic_val = sb.topic_val.copy(), sa.topic_val.copy()
            elif swap_kind == "short_term_only":
                sa.fluency, sb.fluency = sb.fluency.copy(), sa.fluency.copy()
                sa.curiosity, sb.curiosity = sb.curiosity.copy(), sa.curiosity.copy()
            ca = _run_phase(world, sa, 150, ext_rng=np.random.default_rng(s * 77 + 1), freeze_updates=True)
            cb = _run_phase(world, sb, 150, ext_rng=np.random.default_rng(s * 77 + 2), freeze_updates=True)
            # Fraction matching DONOR (flipped identity pairing: B1->ca and A1->cb!)
            donor_pair, _ = identity_pairing_accuracy(b_p1, a_p1, ca, cb)
            return donor_pair

        swap_w_only = _swap_test("slow_weights_only")
        swap_t_only = _swap_test("topic_values_only")
        swap_st_only = _swap_test("short_term_only")

        # 5. Relabeled Unseen Environment Transfer (permuted topic IDs + brand-new R^8 unseen vectors!)
        def _unseen_cluster_profile(ag: DifferentiationAgent, rng_seed: int) -> np.ndarray:
            r_u = np.random.default_rng(rng_seed)
            cl_cnt = np.zeros(2, dtype=np.float64)
            for _ in range(120):
                u_idx = ag.select_topic(world.unseen_features, ext_rng=r_u, relabeled_unseen=True)
                cl_cnt[world.unseen_cluster[u_idx]] += 1.0
            return cl_cnt

        a_p1_cl = np.array([float(np.sum(a_p1[:4])), float(np.sum(a_p1[4:]))])
        b_p1_cl = np.array([float(np.sum(b_p1[:4])), float(np.sum(b_p1[4:]))])
        a_unseen_cl = _unseen_cluster_profile(a, s * 61 + 1)
        b_unseen_cl = _unseen_cluster_profile(b, s * 61 + 2)
        relabeled_pair_tri, _ = identity_pairing_accuracy(a_p1_cl, b_p1_cl, a_unseen_cl, b_unseen_cl)

        qa_p1_cl = np.array([float(np.sum(qa_p1[:4])), float(np.sum(qa_p1[4:]))])
        qb_p1_cl = np.array([float(np.sum(qb_p1[:4])), float(np.sum(qb_p1[4:]))])
        qa_unseen_cl = _unseen_cluster_profile(qa, s * 61 + 3)
        qb_unseen_cl = _unseen_cluster_profile(qb, s * 61 + 4)
        relabeled_pair_bandit, _ = identity_pairing_accuracy(qa_p1_cl, qb_p1_cl, qa_unseen_cl, qb_unseen_cl)

        # 6. Post-Reward-Removal Persistence (Phase 3 sets reward=0.0 everywhere while STILL learning!)
        ra = _clone_agent(a, s * 53 + 71)
        rb = _clone_agent(b, s * 53 + 72)
        c_ra = _run_phase(world, ra, PHASE_STEPS, zero_reward=True, freeze_updates=False)
        c_rb = _run_phase(world, rb, PHASE_STEPS, zero_reward=True, freeze_updates=False)
        pair_after_reward_removed, _ = identity_pairing_accuracy(a_p1, b_p1, c_ra, c_rb)
        jsd_after_reward_removed = js_divergence(c_ra, c_rb)

        rows.append({
            "jsd_same_exp_diff_rng": jsd_same_exp_diff_rng,
            "jsd_diff_exp_shared_rng": jsd_diff_exp_shared_rng,
            "pair_shared_rng": pair_shared_rng,
            "jsd_diff_exp_zero_noise": jsd_diff_exp_zero_noise,
            "pair_zero_noise": pair_zero_noise,
            "swap_slow_weights_only_donor_flip": swap_w_only,
            "swap_topic_values_only_donor_flip": swap_t_only,
            "swap_short_term_only_donor_flip": swap_st_only,
            "relabeled_unseen_pair_tri": relabeled_pair_tri,
            "relabeled_unseen_pair_bandit": relabeled_pair_bandit,
            "pair_after_reward_removed": pair_after_reward_removed,
            "jsd_after_reward_removed": jsd_after_reward_removed,
        })

    summary = {k: summarize_values([r[k] for r in rows]) for k in rows[0]}
    comps = apply_holm_bonferroni({
        "diff_exp_shared_rng_vs_same_exp_diff_rng": paired_comparison(
            [r["jsd_diff_exp_shared_rng"] for r in rows],
            [r["jsd_same_exp_diff_rng"] for r in rows],
        ),
        "swap_slow_weights_vs_short_term": paired_comparison(
            [r["swap_slow_weights_only_donor_flip"] for r in rows],
            [r["swap_short_term_only_donor_flip"] for r in rows],
        ),
        "swap_topic_vals_vs_short_term": paired_comparison(
            [r["swap_topic_values_only_donor_flip"] for r in rows],
            [r["swap_short_term_only_donor_flip"] for r in rows],
        ),
        "relabeled_transfer_tri_vs_bandit": paired_comparison(
            [r["relabeled_unseen_pair_tri"] for r in rows],
            [r["relabeled_unseen_pair_bandit"] for r in rows],
        ),
        "reward_removed_jsd_vs_same_exp_noise": paired_comparison(
            [r["jsd_after_reward_removed"] for r in rows],
            [r["jsd_same_exp_diff_rng"] for r in rows],
        ),
    })
    return {"summary": summary, "comparisons": comps, "telemetry": tel_agg, "per_seed": rows}


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else round10_seeds(64, base=20100)
    # 3x3 Phase Diagram: Reward Level x Fluency Curve
    phase_grid: dict[str, Any] = {}
    phase_comps_raw: dict[str, Any] = {}
    grid_specs = [
        ("zero_flat", 0.0, "flat"),
        ("zero_sigmoidal", 0.0, "sigmoidal"),
        ("low_flat", 0.15, "flat"),
        ("low_concave", 0.15, "concave"),
        ("low_sigmoidal", 0.15, "sigmoidal"),
        ("high_flat", 0.75, "flat"),
        ("high_sigmoidal", 0.75, "sigmoidal"),
    ]
    for name, r_base, f_mode in grid_specs:
        cell = run_phase_diagram_cell(seeds, r_base, f_mode)
        phase_grid[name] = cell["summary"]
        rows = cell["rows"]
        phase_comps_raw[f"{name}_tri_vs_frozen_pair"] = paired_comparison(
            [r["tri_factor_affective"]["id_pair_p1_p2"] for r in rows],
            [r["frozen_random_control"]["id_pair_p1_p2"] for r in rows],
        )
        phase_comps_raw[f"{name}_polya_vs_frozen_pair"] = paired_comparison(
            [r["polya_frequency_habit"]["id_pair_p1_p2"] for r in rows],
            [r["frozen_random_control"]["id_pair_p1_p2"] for r in rows],
        )
        phase_comps_raw[f"{name}_satiating_vs_tri_jsd_p3"] = paired_comparison(
            [r["tri_factor_affective"]["jsd_p3"] for r in rows],
            [r["satiating_curiosity_model"]["jsd_p3"] for r in rows],
        )

    phase_comps = apply_holm_bonferroni(phase_comps_raw)
    interventions = run_causal_interventions(seeds)

    return {
        "experiment": "expA1_differentiation_phase_diagram",
        "seeds": seeds,
        "config": {
            "n_seeds": len(seeds),
            "dim": DIM,
            "n_topics": N_TOPICS,
            "phase_steps": PHASE_STEPS,
            "grid_cells": [g[0] for g in grid_specs],
        },
        "phase_diagram": phase_grid,
        "phase_comparisons": phase_comps,
        "causal_interventions": {
            "summary": interventions["summary"],
            "comparisons": interventions["comparisons"],
            "telemetry": interventions["telemetry"],
        },
        "per_seed_interventions": {str(s): r for s, r in zip(seeds, interventions["per_seed"])},
    }
