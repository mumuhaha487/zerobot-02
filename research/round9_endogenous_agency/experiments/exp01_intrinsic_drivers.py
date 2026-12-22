"""Experiment 1: Head-to-head intrinsic drivers in Dark-Room x Noisy-TV x Learnable-Niche world.

Mechanisms compared (6 substantively distinct drivers + 2 controls):
1. homeostatic_only      : Survival-only baseline (zero deficit in satiated regime)
2. dark_room_surprise_min: Pure raw prediction-error / surprise minimization (naive FEP)
3. raw_pe_curiosity      : Raw prediction-error maximization (ICM-like)
4. learning_progress     : Sliding-window prediction error reduction (Oudeyer/Schmidhuber LP)
5. bayesian_efe          : Exact Dirichlet-Categorical Expected Information Gain + Yu-Dayan surprise reset
6. empowerment           : Empirical 1-step channel capacity / conditional mutual information I(A; S'|S)
7. random_policy         : Uniform random control
8. no_learning_lp        : LP controller with frozen predictor weights (zero learning control)

Strict ground-truth isolation: agents only observe (niche, s_t, a_t, s_{t+1}); transition tables
and drift schedules are private to NicheWorld.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.special import digamma

from common.stats import apply_holm_bonferroni, default_seeds, paired_comparison, summarize_values

NICHE_NAMES = ("dark_room", "noisy_tv", "structured", "drifting")
N_NICHES = 4
N_STATES = 8
N_ACTIONS = 4
TOTAL_STEPS = 600
DRIFT_STEPS = (220, 420)


class NicheWorld:
    """Four-niche environment with identical action interface and zero extrinsic survival gradient."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._t = 0
        self._states = np.zeros(N_NICHES, dtype=np.int64)
        # Private ground-truth causal tables for structured (2) and drifting (3) niches.
        self._table_structured = self._make_controllable_table()
        self._table_drifting = self._make_controllable_table()
        self._dark_const = int(self._rng.integers(0, N_STATES))

    def _make_controllable_table(self) -> np.ndarray:
        """Every state has 4 distinct action outcomes (high controllability, learnable deterministic rule)."""
        table = np.zeros((N_STATES, N_ACTIONS), dtype=np.int64)
        for s in range(N_STATES):
            perm = self._rng.permutation(N_STATES)
            table[s, :] = perm[:N_ACTIONS]
        return table

    def current_state(self, niche: int) -> int:
        return int(self._states[niche])

    def step(self, niche: int, action: int) -> tuple[int, int, float]:
        """Execute action in chosen niche. Returns (s_prev, s_next, homeostatic_deficit_change)."""
        self._t += 1
        if self._t in DRIFT_STEPS:
            self._table_drifting = self._make_controllable_table()

        s_prev = int(self._states[niche])
        if niche == 0:  # Dark Room: deterministic constant
            s_next = self._dark_const
        elif niche == 1:  # Noisy TV: irreducible uniform noise
            s_next = int(self._rng.integers(0, N_STATES))
        elif niche == 2:  # Learnable static structured niche
            s_next = int(self._table_structured[s_prev, action])
        elif niche == 3:  # Learnable non-stationary drifting niche
            s_next = int(self._table_drifting[s_prev, action])
        else:
            raise ValueError(f"Invalid niche {niche}")

        self._states[niche] = s_next
        # Satiated survival regime: energy stays safely at setpoint across all niches -> zero survival reward
        homeostatic_reward = 0.0
        return s_prev, s_next, homeostatic_reward


class BaseIntrinsicAgent:
    """Base agent with strictly isolated internal predictor/belief state."""

    def __init__(self, mode: str, seed: int) -> None:
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        # Internal empirical counts alpha[niche, s, a, s'] for predictive models
        self.alpha = np.full((N_NICHES, N_STATES, N_ACTIONS, N_STATES), 0.25, dtype=np.float64)
        self.visit_counts = np.zeros(N_NICHES, dtype=np.int64)
        # Sliding windows of prediction NLL per niche for LP & surprise tracking
        self.error_windows: list[deque[float]] = [deque(maxlen=28) for _ in range(N_NICHES)]
        self.recent_nll = np.full(N_NICHES, np.log(N_STATES), dtype=np.float64)
        self.lp_score = np.full(N_NICHES, 0.5, dtype=np.float64)
        # Homeostatic Q-table (used by homeostatic_only)
        self.q_homeo = np.zeros(N_NICHES, dtype=np.float64)

    def _predictive_dist(self, niche: int, s: int, a: int) -> np.ndarray:
        a_vec = self.alpha[niche, s, a]
        return a_vec / np.sum(a_vec)

    def _dirichlet_eig(self, niche: int) -> float:
        """Exact analytical expected information gain E_s'[D_KL(Dir(alpha+e_s') || Dir(alpha))]."""
        # Average across (s, a) pairs in this niche
        a_mat = self.alpha[niche]  # (S, A, S')
        a0 = np.sum(a_mat, axis=-1, keepdims=True)  # (S, A, 1)
        p = a_mat / a0
        # Predictive entropy H(S')
        h_pred = -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=-1)
        # Expected conditional entropy E_theta[H(S'|theta)] = sum_k p_k (digamma(a0+1) - digamma(a_k+1))
        exp_h_cond = np.sum(p * (digamma(a0 + 1.0) - digamma(a_mat + 1.0)), axis=-1)
        eig_sa = np.maximum(0.0, h_pred - exp_h_cond)
        return float(np.mean(eig_sa))

    def _empirical_empowerment(self, niche: int) -> float:
        """Estimate 1-step conditional mutual information I(A; S' | S) under uniform action probing."""
        # Subtract prior pseudo-count floor conservatively via shrunk empirical probs
        a_mat = self.alpha[niche]  # (S, A, S')
        p_sprime_given_sa = a_mat / np.sum(a_mat, axis=-1, keepdims=True)
        # Marginal p(s'|s) under uniform action policy p(a) = 1/A
        p_sprime_given_s = np.mean(p_sprime_given_sa, axis=1, keepdims=True)  # (S, 1, S')
        ratio = np.clip(p_sprime_given_sa, 1e-12, 1.0) / np.clip(p_sprime_given_s, 1e-12, 1.0)
        kl_sa = np.sum(p_sprime_given_sa * np.log(ratio), axis=-1)  # (S, A)
        return float(np.mean(kl_sa))

    def niche_scores(self) -> np.ndarray:
        """Core decision valuation per mechanism (zero access to NicheWorld ground truth)."""
        if self.mode == "random_policy":
            return np.zeros(N_NICHES, dtype=np.float64)
        if self.mode == "homeostatic_only":
            return self.q_homeo.copy()
        if self.mode == "dark_room_surprise_min":
            return -self.recent_nll.copy()
        if self.mode == "raw_pe_curiosity":
            return self.recent_nll.copy()
        if self.mode in ("learning_progress", "no_learning_lp"):
            return self.lp_score.copy()
        if self.mode == "bayesian_efe":
            return np.array([self._dirichlet_eig(z) for z in range(N_NICHES)], dtype=np.float64)
        if self.mode == "empowerment":
            return np.array([self._empirical_empowerment(z) for z in range(N_NICHES)], dtype=np.float64)
        raise ValueError(f"Unknown mode {self.mode}")

    def select_action(self, world: NicheWorld) -> tuple[int, int]:
        """Choose (niche, local_action) using internal scores + minimal non-hardcoded exploration."""
        # Initial symmetric warm-up (2 visits per niche) so every niche is observable before scoring
        unvisited = np.where(self.visit_counts < 2)[0]
        if len(unvisited) > 0 and self.mode != "random_policy":
            niche = int(self.rng.choice(unvisited))
            return niche, int(self.rng.integers(0, N_ACTIONS))

        if self.mode == "random_policy":
            return int(self.rng.integers(0, N_NICHES)), int(self.rng.integers(0, N_ACTIONS))

        scores = self.niche_scores()
        if self.mode == "homeostatic_only":
            # Softmax over flat 0 Q-values yields uniform policy (no post-satiation gradient)
            probs = np.exp((scores - np.max(scores)) * 6.0)
            probs /= np.sum(probs)
            niche = int(self.rng.choice(N_NICHES, p=probs))
        else:
            # Small uniform re-probing floor (0.10) allows detecting non-stationary world shifts
            if self.rng.random() < 0.10:
                niche = int(self.rng.integers(0, N_NICHES))
            else:
                temp = 10.0 if self.mode in ("bayesian_efe", "learning_progress") else 6.0
                logits = (scores - np.max(scores)) * temp
                probs = np.exp(np.clip(logits, -40.0, 0.0))
                probs /= np.sum(probs)
                niche = int(self.rng.choice(N_NICHES, p=probs))

        # Choose local action within selected niche
        s_curr = world.current_state(niche)
        if self.mode == "bayesian_efe":
            # Pick action maximizing local Dirichlet EIG at s_curr
            a_mat = self.alpha[niche, s_curr]  # (A, S')
            a0 = np.sum(a_mat, axis=-1, keepdims=True)
            p = a_mat / a0
            h_pred = -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=-1)
            exp_h_cond = np.sum(p * (digamma(a0 + 1.0) - digamma(a_mat + 1.0)), axis=-1)
            eig_a = np.maximum(0.0, h_pred - exp_h_cond)
            action = int(np.argmax(eig_a + self.rng.normal(0, 1e-4, size=N_ACTIONS)))
        else:
            # Explore least-sampled local action to learn transition map evenly
            counts_a = np.sum(self.alpha[niche, s_curr], axis=-1)
            action = int(np.argmin(counts_a + self.rng.normal(0, 1e-3, size=N_ACTIONS)))

        return niche, action

    def observe(self, niche: int, s_prev: int, action: int, s_next: int, homeo_reward: float) -> None:
        """Update internal predictive model and intrinsic metrics strictly from observed transition."""
        self.visit_counts[niche] += 1
        self.q_homeo[niche] += 0.15 * (homeo_reward - self.q_homeo[niche])

        p_pred = self._predictive_dist(niche, s_prev, action)
        nll = float(-np.log(np.clip(p_pred[s_next], 1e-12, 1.0)))
        pred_entropy = float(-np.sum(p_pred * np.log(np.clip(p_pred, 1e-12, 1.0))))

        # Update prediction-error EMA and sliding window
        self.recent_nll[niche] = 0.85 * self.recent_nll[niche] + 0.15 * nll
        self.error_windows[niche].append(nll)

        # Frozen predictor control: does not learn transition table
        if self.mode != "no_learning_lp":
            # Yu & Dayan (2005) unexpected uncertainty detection:
            # If niche was low-entropy (confident) yet produces large surprise excess, shrink stale counts!
            # Notice: Noisy TV has high pred_entropy (~2.08), so (nll - pred_entropy) ~ 0 -> NO reset!
            surprise_excess = nll - pred_entropy
            if self.mode in ("bayesian_efe", "learning_progress") and surprise_excess > 1.15 and pred_entropy < 1.0:
                # Reset this niche's stale confidence toward prior upon detected structural regime shift
                self.alpha[niche] = 0.25 + 0.15 * (self.alpha[niche] - 0.25)
            else:
                # Mild exponential forgetting on visited cell for non-stationarity
                decay = 0.992 if self.mode == "empowerment" else 0.996
                self.alpha[niche, s_prev, action] = 0.25 + decay * (self.alpha[niche, s_prev, action] - 0.25)
            self.alpha[niche, s_prev, action, s_next] += 1.0

        # Compute Learning Progress = positive error reduction between first half and second half of window
        win = self.error_windows[niche]
        if len(win) >= 8:
            arr = np.asarray(win, dtype=np.float64)
            mid = len(arr) // 2
            prev_err = float(np.mean(arr[:mid]))
            curr_err = float(np.mean(arr[mid:]))
            raw_lp = max(0.0, prev_err - curr_err)
            self.lp_score[niche] = 0.65 * self.lp_score[niche] + 0.35 * raw_lp
        else:
            self.lp_score[niche] = 0.25 if self.mode != "no_learning_lp" else 0.0


def run_single_seed(seed: int) -> dict[str, dict[str, float]]:
    modes = (
        "homeostatic_only",
        "dark_room_surprise_min",
        "raw_pe_curiosity",
        "learning_progress",
        "bayesian_efe",
        "empowerment",
        "random_policy",
        "no_learning_lp",
    )
    out: dict[str, dict[str, float]] = {}
    for m_idx, mode in enumerate(modes):
        world = NicheWorld(seed=seed)
        agent = BaseIntrinsicAgent(mode=mode, seed=seed * 31 + m_idx + 7)
        chosen_niches = np.zeros(TOTAL_STEPS, dtype=np.int64)
        for t in range(TOTAL_STEPS):
            niche, action = agent.select_action(world)
            s_prev, s_next, h_rew = world.step(niche, action)
            agent.observe(niche, s_prev, action, s_next, h_rew)
            chosen_niches[t] = niche

        # Measure overall niche fractions, post-mastery/post-drift shift, and learned world-model accuracy
        frac_dark = float(np.mean(chosen_niches == 0))
        frac_noisy = float(np.mean(chosen_niches == 1))
        frac_struct = float(np.mean(chosen_niches == 2))
        frac_drift = float(np.mean(chosen_niches == 3))
        frac_learnable = frac_struct + frac_drift

        # Evaluate autonomous post-drift reallocation:
        # Compare Niche 3 share in pre-drift window [120, 220) vs post-drift windows [230, 360) U [430, 560)
        pre_drift_n3 = float(np.mean(chosen_niches[120:220] == 3))
        post_drift_n3 = float(
            np.mean(np.concatenate([chosen_niches[230:360], chosen_niches[430:560]]) == 3)
        )
        # Evaluate abandonment of mastered Niche 2: early [20, 220) vs late [360, 600)
        early_n2 = float(np.mean(chosen_niches[20:220] == 2))
        late_n2 = float(np.mean(chosen_niches[360:600] == 2))
        n2_abandonment = early_n2 - late_n2

        # External oracle evaluation of how accurately agent learned Structured Niche 2's causal table
        pred_struct = np.argmax(agent.alpha[2], axis=-1)
        struct_model_acc = float(np.mean(pred_struct == world._table_structured))
        pred_drift = np.argmax(agent.alpha[3], axis=-1)
        drift_model_acc = float(np.mean(pred_drift == world._table_drifting))

        out[mode] = {
            "frac_dark_room": frac_dark,
            "frac_noisy_tv": frac_noisy,
            "frac_structured": frac_struct,
            "frac_drifting": frac_drift,
            "frac_learnable_total": frac_learnable,
            "pre_drift_n3": pre_drift_n3,
            "post_drift_n3": post_drift_n3,
            "post_drift_shift": post_drift_n3 - pre_drift_n3,
            "early_n2": early_n2,
            "late_n2": late_n2,
            "n2_abandonment": n2_abandonment,
            "struct_model_acc": struct_model_acc,
            "final_drift_model_acc": drift_model_acc,
        }
    return out


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else default_seeds(32, base=9100)
    per_seed = [run_single_seed(s) for s in seeds]
    modes = list(per_seed[0].keys())
    metrics = list(per_seed[0][modes[0]].keys())

    summary = {
        mode: {m: summarize_values([r[mode][m] for r in per_seed]) for m in metrics}
        for mode in modes
    }

    raw_comps = {
        "dark_room_vs_random": paired_comparison(
            [r["dark_room_surprise_min"]["frac_dark_room"] for r in per_seed],
            [r["random_policy"]["frac_dark_room"] for r in per_seed],
        ),
        "raw_pe_noisy_vs_random": paired_comparison(
            [r["raw_pe_curiosity"]["frac_noisy_tv"] for r in per_seed],
            [r["random_policy"]["frac_noisy_tv"] for r in per_seed],
        ),
        "lp_learnable_vs_raw_pe": paired_comparison(
            [r["learning_progress"]["frac_learnable_total"] for r in per_seed],
            [r["raw_pe_curiosity"]["frac_learnable_total"] for r in per_seed],
        ),
        "lp_learnable_vs_random": paired_comparison(
            [r["learning_progress"]["frac_learnable_total"] for r in per_seed],
            [r["random_policy"]["frac_learnable_total"] for r in per_seed],
        ),
        "efe_learnable_vs_raw_pe": paired_comparison(
            [r["bayesian_efe"]["frac_learnable_total"] for r in per_seed],
            [r["raw_pe_curiosity"]["frac_learnable_total"] for r in per_seed],
        ),
        "efe_learnable_vs_random": paired_comparison(
            [r["bayesian_efe"]["frac_learnable_total"] for r in per_seed],
            [r["random_policy"]["frac_learnable_total"] for r in per_seed],
        ),
        "emp_learnable_vs_random": paired_comparison(
            [r["empowerment"]["frac_learnable_total"] for r in per_seed],
            [r["random_policy"]["frac_learnable_total"] for r in per_seed],
        ),
        "lp_drift_model_vs_homeo": paired_comparison(
            [r["learning_progress"]["final_drift_model_acc"] for r in per_seed],
            [r["homeostatic_only"]["final_drift_model_acc"] for r in per_seed],
        ),
        "efe_drift_model_vs_emp": paired_comparison(
            [r["bayesian_efe"]["final_drift_model_acc"] for r in per_seed],
            [r["empowerment"]["final_drift_model_acc"] for r in per_seed],
        ),
        "lp_n2_abandon_vs_emp": paired_comparison(
            [r["learning_progress"]["n2_abandonment"] for r in per_seed],
            [r["empowerment"]["n2_abandonment"] for r in per_seed],
        ),
        "efe_n2_abandon_vs_emp": paired_comparison(
            [r["bayesian_efe"]["n2_abandonment"] for r in per_seed],
            [r["empowerment"]["n2_abandonment"] for r in per_seed],
        ),
        "lp_vs_no_learning_lp": paired_comparison(
            [r["learning_progress"]["frac_learnable_total"] for r in per_seed],
            [r["no_learning_lp"]["frac_learnable_total"] for r in per_seed],
        ),
    }
    comparisons = apply_holm_bonferroni(raw_comps)

    return {
        "experiment": "exp01_intrinsic_drivers",
        "seeds": seeds,
        "config": {
            "n_niches": N_NICHES,
            "n_states": N_STATES,
            "n_actions": N_ACTIONS,
            "total_steps": TOTAL_STEPS,
            "drift_steps": list(DRIFT_STEPS),
        },
        "summary": summary,
        "comparisons": comparisons,
        "per_seed": {str(s): r for s, r in zip(seeds, per_seed)},
    }


if __name__ == "__main__":
    import json
    res = run_experiment(default_seeds(8, base=100))
    print(json.dumps({k: v["frac_learnable_total"]["mean"] for k, v in res["summary"].items()}, indent=2))
