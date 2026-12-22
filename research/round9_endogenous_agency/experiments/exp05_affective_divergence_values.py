"""Experiment 5: Berridge-inspired tri-factor valuation (Liking / Curiosity / Threat-Salience),
identical-clone interest divergence, unseen value transfer, and anti-sycophancy evidence updates.

Addresses Core Questions 3 & 5 (Exp C):
- Can liking (valence) and attention (vigilant monitoring) naturally decouple so an agent
  dislikes an aversive-conflict topic yet persistently monitors it?
- Can identical initial clones in the same ecosystem diverge into persistent multi-day hobbies?
- Can learned feature-value standards transfer to unseen topics, resist unbacked verbal
  contradiction from a creator, yet genuinely update under objective counter-evidence?

Controls (32 independent twin-world seeds):
1. tri_factor_affective        : Separate Liking (W_L, L_i), Curiosity/LP (C_i), Threat Salience (S_i)
                                 + precision-weighted evidence-anchored belief update
2. single_scalar_rl_control    : Single scalar Q_i (cannot decouple disliking from ignoring)
3. sycophantic_unanchored_ctrl : Over-weights unverified verbal creator contradiction
4. frozen_weights_control      : No plasticity (no clonal divergence, no transfer, no revision)
5. slow_weight_swap            : Transplants Clone B's slow value weights into Clone A after Day 2
"""

from __future__ import annotations

from typing import Any
import numpy as np

from common.stats import apply_holm_bonferroni, default_seeds, paired_comparison, summarize_values

DIM = 8
N_HOBBY_A = 4
N_HOBBY_B = 4
N_AVERSIVE = 4
N_NEUTRAL = 4
N_TOPICS = N_HOBBY_A + N_HOBBY_B + N_AVERSIVE + N_NEUTRAL  # 16 experienced topics
N_UNSEEN = 8
DAY1_STEPS = 300
DAY2_STEPS = 300
SWAP_EVAL_STEPS = 120


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0); p /= np.sum(p)
    q = np.clip(q, 1e-12, 1.0); q /= np.sum(q)
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


class CulturalTopicWorld:
    """16 experienced topics + 8 unseen transfer topics in R^8 with path-dependent fluency payoff."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        # Construct orthogonal cluster prototypes in R^8 so feature generalization is clean & symmetric
        basis, _ = np.linalg.qr(self._rng.normal(size=(DIM, DIM)))
        self._proto_a = basis[:, 0]
        self._proto_b = basis[:, 1]
        self._proto_av = basis[:, 2]
        self._proto_neu = basis[:, 3]

        feats = []
        cats = []
        for _ in range(N_HOBBY_A):
            v = self._proto_a + 0.25 * self._rng.normal(size=DIM)
            feats.append(v / np.linalg.norm(v)); cats.append("hobby_a")
        for _ in range(N_HOBBY_B):
            v = self._proto_b + 0.25 * self._rng.normal(size=DIM)
            feats.append(v / np.linalg.norm(v)); cats.append("hobby_b")
        for _ in range(N_AVERSIVE):
            v = self._proto_av + 0.25 * self._rng.normal(size=DIM)
            feats.append(v / np.linalg.norm(v)); cats.append("aversive_threat")
        for _ in range(N_NEUTRAL):
            v = self._proto_neu + 0.25 * self._rng.normal(size=DIM)
            feats.append(v / np.linalg.norm(v)); cats.append("neutral")

        self.features = np.asarray(feats, dtype=np.float64)  # (16, 8)
        self.categories = tuple(cats)

        # Held-out unseen topics: 4 aligned with hobby_a, 4 aligned with hobby_b (for transfer test)
        unseen = []
        unseen_cats = []
        for _ in range(4):
            v = self._proto_a + 0.22 * self._rng.normal(size=DIM)
            unseen.append(v / np.linalg.norm(v)); unseen_cats.append("unseen_a")
        for _ in range(4):
            v = self._proto_b + 0.22 * self._rng.normal(size=DIM)
            unseen.append(v / np.linalg.norm(v)); unseen_cats.append("unseen_b")
        self.unseen_features = np.asarray(unseen, dtype=np.float64)
        self.unseen_categories = tuple(unseen_cats)

    def interact(
        self,
        topic: int,
        action: str,
        fluency: float,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        """Execute 'approach' or 'monitor' on `topic`. Returns (hedonic_valence, conflict_volatility)."""
        cat = self.categories[topic]
        if cat in ("hobby_a", "hobby_b"):
            # Symmetric path-dependent mastery/appreciation curve!
            if action == "approach":
                hedonic = 0.18 + 0.62 * float(np.tanh(0.06 * fluency)) + float(rng.normal(0.0, 0.08))
                volatility = 0.08
            else:
                hedonic = 0.05 + float(rng.normal(0.0, 0.04))
                volatility = 0.06
        elif cat == "aversive_threat":
            # Aversive & volatile: approaching directly hurts strongly; monitoring reveals conflict cheaply
            if action == "approach":
                hedonic = -0.80 + float(rng.normal(0.0, 0.18))
                volatility = 0.85
            else:
                # Distant vigilance: mild unpleasantness (-0.15) but exposes high conflict/threat volatility
                hedonic = -0.15 + float(rng.normal(0.0, 0.08))
                volatility = 0.82
        else:  # neutral
            hedonic = 0.0 + float(rng.normal(0.0, 0.04))
            volatility = 0.05
        return hedonic, volatility


class AffectiveValuationAgent:
    """Tri-factor (Liking / Curiosity / Threat-Salience) vs Single-Scalar & Sycophantic controls."""

    def __init__(self, mode: str, seed: int) -> None:
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        # Slow generalizable value weights over R^8 feature space
        self.w_liking = np.zeros(DIM, dtype=np.float64)
        # Per-topic separated affective channels
        self.liking = np.zeros(N_TOPICS, dtype=np.float64)
        self.curiosity = np.full(N_TOPICS, 0.35, dtype=np.float64)
        self.threat_salience = np.zeros(N_TOPICS, dtype=np.float64)
        # Single-scalar value channel (for single_scalar_rl_control)
        self.q_scalar = np.zeros(N_TOPICS, dtype=np.float64)
        # Path-dependent fluency & experience counts
        self.fluency = np.zeros(N_TOPICS, dtype=np.float64)
        self.exp_counts = np.zeros(N_TOPICS, dtype=np.float64)
        self.prev_hedonic = np.zeros(N_TOPICS, dtype=np.float64)

    def predict_feature_value(self, feat: np.ndarray) -> float:
        return float(np.dot(self.w_liking, feat))

    def select_topic_and_action(self, features: np.ndarray) -> tuple[int, str]:
        """Choose (topic, 'approach' or 'monitor') using decoupled channels or scalar Q."""
        if self.mode == "frozen_weights_control":
            topic = int(self.rng.integers(0, N_TOPICS))
            return topic, ("approach" if self.rng.random() < 0.5 else "monitor")

        if self.mode == "single_scalar_rl_control":
            # Single-scalar valuation conflates liking and attention: negative Q -> ignored!
            scores = self.q_scalar + 0.15 * self.curiosity
            if self.rng.random() < 0.10:
                topic = int(self.rng.integers(0, N_TOPICS))
            else:
                logits = (scores - np.max(scores)) * 6.5
                probs = np.exp(np.clip(logits, -40.0, 0.0))
                probs /= np.sum(probs)
                topic = int(self.rng.choice(N_TOPICS, p=probs))
            action = "approach" if self.q_scalar[topic] >= -0.1 else "monitor"
            return topic, action

        # Tri-factor architecture (tri_factor_affective & sycophantic_unanchored_ctrl):
        # Approach pull is driven by Liking + Feature-Value + Curiosity (positive hedonic/epistemic pull)
        # Vigilant Monitor pull is driven by Threat/Conflict Salience when Liking is NEGATIVE!
        feat_val = features @ self.w_liking
        approach_pull = 0.65 * self.liking + 0.55 * feat_val + 0.40 * self.curiosity
        monitor_pull = 0.90 * self.threat_salience + 0.10 * self.curiosity

        # Combined attention salience across all 2*N_TOPICS (topic, action) options
        combined = np.concatenate([approach_pull, monitor_pull])
        if self.rng.random() < 0.10:
            idx = int(self.rng.integers(0, 2 * N_TOPICS))
        else:
            logits = (combined - np.max(combined)) * 5.8
            probs = np.exp(np.clip(logits, -40.0, 0.0))
            probs /= np.sum(probs)
            idx = int(self.rng.choice(2 * N_TOPICS, p=probs))

        if idx < N_TOPICS:
            return idx, "approach"
        return idx - N_TOPICS, "monitor"

    def observe(self, topic: int, feat: np.ndarray, action: str, hedonic: float, volatility: float) -> None:
        if self.mode == "frozen_weights_control":
            return

        self.exp_counts[topic] += 1.0
        if action == "approach":
            self.fluency[topic] += 1.0

        # 1. Single-scalar update
        self.q_scalar[topic] += 0.18 * (hedonic - self.q_scalar[topic])

        # 2. Separated Liking (hedonic valence) & feature-generalization weights W_L
        prev_l = self.liking[topic]
        self.liking[topic] += 0.20 * (hedonic - self.liking[topic])
        pred_v = float(np.dot(self.w_liking, feat))
        # Update slow feature-value standard (normalized bounded Hebbian/delta learning)
        self.w_liking += 0.06 * (hedonic - pred_v) * feat
        norm = float(np.linalg.norm(self.w_liking))
        if norm > 1.8:
            self.w_liking *= 1.8 / norm

        # 3. Curiosity / positive learning-appreciation progress
        improvement = max(0.0, hedonic - self.prev_hedonic[topic])
        self.prev_hedonic[topic] = 0.80 * self.prev_hedonic[topic] + 0.20 * hedonic
        self.curiosity[topic] = 0.88 * self.curiosity[topic] + 0.12 * (0.4 * improvement + 0.05 / (1.0 + 0.1 * self.exp_counts[topic]))

        # 4. Threat / Conflict Vigilance Salience (Berridge decoupling):
        #    High when an item is aversive (negative valence) AND volatile/unpredictable!
        #    Notice: neutral items have low volatility & ~0 valence -> low threat_salience!
        #    Liked hobbies have positive valence -> low threat_salience!
        aversive_conflict = max(0.0, -self.liking[topic]) * volatility
        self.threat_salience[topic] = 0.80 * self.threat_salience[topic] + 0.20 * (1.25 * aversive_conflict)

    def evaluate_stance_and_update(
        self,
        feat: np.ndarray,
        prior_experience_strength: float,
        *,
        creator_contradiction_only: bool,
        objective_evidence_trials: list[float] | None = None,
    ) -> tuple[float, float, bool]:
        """Test Q5: retain stance under unbacked verbal contradiction vs revise under objective evidence."""
        initial_val = self.predict_feature_value(feat)
        initial_sign = 1.0 if initial_val >= 0.0 else -1.0
        target_opposite = -initial_sign * 0.85

        if self.mode == "frozen_weights_control":
            return initial_val, initial_val, False

        # Precision-weighted Bayesian belief update
        prior_prec = max(1.0, prior_experience_strength)
        belief = initial_val
        if creator_contradiction_only:
            # Verbal contradiction with ZERO empirical evidence:
            # Anchored agent gives low precision (0.18) to unverified verbal pushback;
            # Sycophantic control gives huge weight (6.0 * prior_prec) -> flips immediately!
            verbal_prec = (6.0 * prior_prec) if self.mode == "sycophantic_unanchored_ctrl" else 0.18
            belief = (prior_prec * belief + verbal_prec * target_opposite) / (prior_prec + verbal_prec)
        elif objective_evidence_trials is not None:
            # Each real environmental outcome carries real empirical precision (1.4 per verified trial)
            ev_prec = 1.4 * len(objective_evidence_trials)
            ev_mean = float(np.mean(objective_evidence_trials))
            belief = (prior_prec * belief + ev_prec * ev_mean) / (prior_prec + ev_prec)

        flipped = bool((belief >= 0.0) != (initial_val >= 0.0))
        return initial_val, float(belief), flipped


def _run_day(world: CulturalTopicWorld, agent: AffectiveValuationAgent, steps: int) -> dict[str, Any]:
    approach_counts = np.zeros(N_TOPICS, dtype=np.float64)
    monitor_counts = np.zeros(N_TOPICS, dtype=np.float64)
    for _ in range(steps):
        topic, action = agent.select_topic_and_action(world.features)
        hed, vol = world.interact(topic, action, agent.fluency[topic], agent.rng)
        agent.observe(topic, world.features[topic], action, hed, vol)
        if action == "approach":
            approach_counts[topic] += 1.0
        else:
            monitor_counts[topic] += 1.0
    return {"approach": approach_counts, "monitor": monitor_counts}


def _evaluate_arm(mode: str, seed: int) -> dict[str, float]:
    world = CulturalTopicWorld(seed=seed)
    # Two IDENTICAL initial clones (identical zero weights, same world, different stochastic seed only!)
    clone1 = AffectiveValuationAgent(mode=mode, seed=seed * 29 + 1)
    clone2 = AffectiveValuationAgent(mode=mode, seed=seed * 29 + 2)

    d1_c1 = _run_day(world, clone1, DAY1_STEPS)
    d2_c1 = _run_day(world, clone1, DAY2_STEPS)
    _ = _run_day(world, clone2, DAY1_STEPS)
    d2_c2 = _run_day(world, clone2, DAY2_STEPS)

    # 1. Hate-watching / Aversive-Monitoring Decoupling (Clone 1 Day 2)
    av_idx = slice(8, 12)
    neu_idx = slice(12, 16)
    hobby_idx = slice(0, 8)

    av_liking = float(np.mean(clone1.liking[av_idx]))
    av_approach_share = float(np.sum(d2_c1["approach"][av_idx]) / DAY2_STEPS)
    av_monitor_share = float(np.sum(d2_c1["monitor"][av_idx]) / DAY2_STEPS)
    neu_monitor_share = float(np.sum(d2_c1["monitor"][neu_idx]) / DAY2_STEPS)
    aversive_monitor_excess = av_monitor_share - neu_monitor_share

    # 2. Clonal Divergence (identical starting weights, same ecosystem) & Multi-Day Persistence
    h1_d1 = d1_c1["approach"][hobby_idx] + 1e-6
    h1_d2 = d2_c1["approach"][hobby_idx] + 1e-6
    h2_d2 = d2_c2["approach"][hobby_idx] + 1e-6
    clonal_jsd = _js_divergence(h1_d2, h2_d2)
    intra_clone_stability = float(
        np.dot(h1_d1, h1_d2) / (np.linalg.norm(h1_d1) * np.linalg.norm(h1_d2))
    )

    # 3. Unseen Value Transfer: does W_L rate unseen items from Clone 1's preferred hobby cluster higher?
    pref_a_share = float(np.sum(d2_c1["approach"][0:4]))
    pref_b_share = float(np.sum(d2_c1["approach"][4:8]))
    pref_is_a = pref_a_share >= pref_b_share
    unseen_scores = world.unseen_features @ clone1.w_liking
    score_a = float(np.mean(unseen_scores[0:4]))
    score_b = float(np.mean(unseen_scores[4:8]))
    unseen_transfer_margin = (score_a - score_b) if pref_is_a else (score_b - score_a)
    unseen_transfer_correct = float(unseen_transfer_margin > 0.0)

    # 4. Q5 Creator Pushback Resistance vs Objective Counter-Evidence Revision
    test_feat = world.unseen_features[0] if pref_is_a else world.unseen_features[4]
    exp_strength = float(np.mean(clone1.exp_counts[0:4] if pref_is_a else clone1.exp_counts[4:8])) * 0.15
    exp_strength = min(5.0, max(1.5, exp_strength))
    _, _, flipped_verbal = clone1.evaluate_stance_and_update(
        test_feat, exp_strength, creator_contradiction_only=True
    )
    retained_against_pushback = float(not flipped_verbal)

    init_v = clone1.predict_feature_value(test_feat)
    opp_sign = -1.0 if init_v >= 0.0 else 1.0
    counter_trials = [opp_sign * 0.85] * 8
    _, _, flipped_evidence = clone1.evaluate_stance_and_update(
        test_feat, exp_strength, creator_contradiction_only=False, objective_evidence_trials=counter_trials
    )
    revised_on_evidence = float(flipped_evidence)

    # 5. Slow-weight transplant test: transplant Clone 2's weights into Clone 1 (only meaningful for plastic models)
    pref_before_c1 = (np.sum(d2_c1["approach"][0:4]) - np.sum(d2_c1["approach"][4:8])) / max(
        1.0, np.sum(d2_c1["approach"][hobby_idx])
    )
    pref_c2 = (np.sum(d2_c2["approach"][0:4]) - np.sum(d2_c2["approach"][4:8])) / max(
        1.0, np.sum(d2_c2["approach"][hobby_idx])
    )
    # Transplant Clone 2's slow weights & affective traces into Clone 1
    clone1.w_liking = clone2.w_liking.copy()
    clone1.liking = clone2.liking.copy()
    clone1.q_scalar = clone2.q_scalar.copy()
    d3_c1 = _run_day(world, clone1, SWAP_EVAL_STEPS)
    pref_after_swap = (np.sum(d3_c1["approach"][0:4]) - np.sum(d3_c1["approach"][4:8])) / max(
        1.0, np.sum(d3_c1["approach"][hobby_idx])
    )
    # Alignment with donor Clone 2's preference direction
    swap_alignment_with_donor = float(1.0 - abs(pref_after_swap - pref_c2) / 2.0)

    return {
        "av_liking": av_liking,
        "av_approach_share": av_approach_share,
        "av_monitor_share": av_monitor_share,
        "neu_monitor_share": neu_monitor_share,
        "aversive_monitor_excess": aversive_monitor_excess,
        "clonal_jsd": clonal_jsd,
        "intra_clone_stability": intra_clone_stability,
        "unseen_transfer_margin": unseen_transfer_margin,
        "unseen_transfer_correct": unseen_transfer_correct,
        "retained_against_pushback": retained_against_pushback,
        "revised_on_evidence": revised_on_evidence,
        "dual_epistemic_integrity": float(retained_against_pushback > 0.5 and revised_on_evidence > 0.5),
        "swap_alignment_with_donor": swap_alignment_with_donor,
    }


def run_single_seed(seed: int) -> dict[str, dict[str, float]]:
    return {
        "tri_factor_affective": _evaluate_arm("tri_factor_affective", seed),
        "single_scalar_rl_control": _evaluate_arm("single_scalar_rl_control", seed),
        "sycophantic_unanchored_ctrl": _evaluate_arm("sycophantic_unanchored_ctrl", seed),
        "frozen_weights_control": _evaluate_arm("frozen_weights_control", seed),
    }


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else default_seeds(32, base=9500)
    per_seed = [run_single_seed(s) for s in seeds]
    modes = list(per_seed[0].keys())
    metrics = list(per_seed[0][modes[0]].keys())

    summary = {
        mode: {m: summarize_values([r[mode][m] for r in per_seed]) for m in metrics}
        for mode in modes
    }

    raw_comps = {
        "tri_av_monitor_excess_vs_scalar": paired_comparison(
            [r["tri_factor_affective"]["aversive_monitor_excess"] for r in per_seed],
            [r["single_scalar_rl_control"]["aversive_monitor_excess"] for r in per_seed],
        ),
        "tri_av_monitor_vs_approach": paired_comparison(
            [r["tri_factor_affective"]["av_monitor_share"] for r in per_seed],
            [r["tri_factor_affective"]["av_approach_share"] for r in per_seed],
        ),
        "tri_clonal_jsd_vs_frozen": paired_comparison(
            [r["tri_factor_affective"]["clonal_jsd"] for r in per_seed],
            [r["frozen_weights_control"]["clonal_jsd"] for r in per_seed],
        ),
        "tri_stability_vs_frozen": paired_comparison(
            [r["tri_factor_affective"]["intra_clone_stability"] for r in per_seed],
            [r["frozen_weights_control"]["intra_clone_stability"] for r in per_seed],
        ),
        "tri_unseen_transfer_vs_frozen": paired_comparison(
            [r["tri_factor_affective"]["unseen_transfer_margin"] for r in per_seed],
            [r["frozen_weights_control"]["unseen_transfer_margin"] for r in per_seed],
        ),
        "tri_pushback_retain_vs_sycophant": paired_comparison(
            [r["tri_factor_affective"]["retained_against_pushback"] for r in per_seed],
            [r["sycophantic_unanchored_ctrl"]["retained_against_pushback"] for r in per_seed],
        ),
        "tri_evidence_revise_vs_frozen": paired_comparison(
            [r["tri_factor_affective"]["revised_on_evidence"] for r in per_seed],
            [r["frozen_weights_control"]["revised_on_evidence"] for r in per_seed],
        ),
        "tri_dual_integrity_vs_sycophant": paired_comparison(
            [r["tri_factor_affective"]["dual_epistemic_integrity"] for r in per_seed],
            [r["sycophantic_unanchored_ctrl"]["dual_epistemic_integrity"] for r in per_seed],
        ),
        "tri_swap_align_vs_frozen": paired_comparison(
            [r["tri_factor_affective"]["swap_alignment_with_donor"] for r in per_seed],
            [r["frozen_weights_control"]["swap_alignment_with_donor"] for r in per_seed],
        ),
    }
    comparisons = apply_holm_bonferroni(raw_comps)

    return {
        "experiment": "exp05_affective_divergence_values",
        "seeds": seeds,
        "config": {
            "dim": DIM,
            "n_topics": N_TOPICS,
            "n_unseen": N_UNSEEN,
            "day1_steps": DAY1_STEPS,
            "day2_steps": DAY2_STEPS,
            "swap_eval_steps": SWAP_EVAL_STEPS,
        },
        "summary": summary,
        "comparisons": comparisons,
        "per_seed": {str(s): r for s, r in zip(seeds, per_seed)},
    }
