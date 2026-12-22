"""UniversalPredictiveCore: A single, frozen, domain-agnostic predictive-attractor cognitive core.

Design constraints strictly enforced (verifiable by static AST audit in tests/test_round10_audit.py):
1. ZERO imports from any environment or experiment module.
2. ZERO world-specific identifiers, task labels, reward rules, threat rules, goal lists, or `if` branches.
3. Operates strictly on arbitrary continuous observation vectors x in R^{d_x}, arbitrary candidate
   action vectors a in R^{d_a}, and an optional scalar physiological perturbation delta in R
   (identically 0.0 in reward-free open-ended environments).
4. Hyperparameters (`CoreParams`) are FROZEN once before testing across structurally distinct
   unseen environments (different dimensions, physics, topologies, and objectives).

Explicitly disclosed artificial priors (all 5 components):
- Prior 1 (Two-head linear+tanh predictive ensemble): measures reducible epistemic disagreement
  ||x_hat_1 - x_hat_2||^2 rather than raw prediction error.
- Prior 2 (Two-head scalar outcome predictor): active ONLY when non-zero delta signals occur;
  identically neutral (0.0) in reward-free worlds.
- Prior 3 (Slow experiential attractor trace h_slow): exponential moving average of feature-normalized
  [x; a] weighted by positive learning progress (error reduction) and non-negative outcome.
- Prior 4 (2-step internal rollout through self-learned world model): evaluates candidate actions
  by imagining one step ahead using the core's own learned predictor.
- Prior 5 (Short-term recency habituation): penalizes immediate repetition of identical feature vectors
  so the core does not stall in a single static point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class CoreParams:
    """Single frozen hyperparameter set shared unchanged across ALL structurally different environments."""

    alpha_epi: float = 1.65      # Weight on reducible epistemic ensemble disagreement
    alpha_prag: float = 1.50     # Weight on predicted scalar physiological perturbation (0 in reward-free worlds)
    alpha_att: float = 0.55      # Weight on alignment with slow experiential attractor trace
    gamma_rollout: float = 0.50  # Discount on 2nd-step internal world-model rollout
    alpha_rep: float = 0.45      # Short-term habituation against immediate feature repetition
    lr_world: float = 0.14       # Base online SGD learning rate for world-model ensemble
    lr_outcome: float = 0.16     # Base online learning rate for scalar outcome heads
    lr_slow: float = 0.045       # Slow plasticity rate for experiential attractor trace
    l2_decay: float = 0.002      # Mild weight decay preventing divergence
    beta_temp: float = 6.5       # Softmax inverse temperature for action selection
    recency_decay: float = 0.80  # Decay of short-term habituation trace
    surprise_boost: float = 1.8  # Surprise-modulated plasticity boost on structural shift
    replay_budget: int = 3       # Offline replay steps per idle tick


class UniversalPredictiveCore:
    """Single domain-agnostic cognitive core reusable across arbitrary (d_obs, d_act) environments."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        seed: int = 0,
        params: CoreParams | None = None,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.feat_dim = self.obs_dim + self.act_dim
        self.params = params if params is not None else CoreParams()
        self.rng = np.random.default_rng(int(seed))

        # Two-head predictive world-model ensemble (maps [x; a; 1] -> delta_x)
        in_d = self.feat_dim + 1
        scale = 0.12 / np.sqrt(max(1, in_d))
        self.w1 = self.rng.normal(0.0, scale, size=(self.obs_dim, in_d))
        self.w2 = self.rng.normal(0.0, scale, size=(self.obs_dim, in_d))

        # Two-head scalar physiological outcome predictor (maps [x; a; 1] -> delta)
        self.v1 = np.zeros(in_d, dtype=np.float64)
        self.v2 = np.zeros(in_d, dtype=np.float64)

        # Slow experiential attractor & short-term habituation trace in normalized [x; a] space
        self.h_slow = np.zeros(self.feat_dim, dtype=np.float64)
        self.h_recent = np.zeros(self.feat_dim, dtype=np.float64)

        # Online prediction-error baselines (for learning-progress & surprise detection)
        self.ema_pe: float = 0.25
        self.ema_pe_slow: float = 0.25

        # Episodic buffer of salient transitions: list of (x, a, x_next, delta, surprise)
        self.memory: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        self.max_memory: int = 80

        # Mechanistic audit counters (zero-cost telemetry built into core)
        self.n_select_calls: int = 0
        self.n_observe_updates: int = 0
        self.n_idle_replays: int = 0
        self.n_rollout_evals: int = 0
        self.n_surprise_plasticity_events: int = 0

    def _phi(self, x: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Concatenate clipped continuous observation & action with bias term."""
        xc = np.clip(np.asarray(x, dtype=np.float64), -5.0, 5.0)
        ac = np.clip(np.asarray(a, dtype=np.float64), -5.0, 5.0)
        return np.concatenate([xc, ac, np.array([1.0], dtype=np.float64)])

    def _unit_feat(self, x: np.ndarray, a: np.ndarray) -> np.ndarray:
        z = np.concatenate([
            np.clip(np.asarray(x, dtype=np.float64), -5.0, 5.0),
            np.clip(np.asarray(a, dtype=np.float64), -5.0, 5.0),
        ])
        nrm = float(np.linalg.norm(z))
        return z / (nrm + 1e-8)

    def predict_next(self, x: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        """Predict next observation mean, epistemic disagreement, predicted outcome, outcome uncertainty."""
        phi = self._phi(x, a)
        dx1 = np.tanh(self.w1 @ phi) * 2.5
        dx2 = np.tanh(self.w2 @ phi) * 2.5
        x_base = np.asarray(x, dtype=np.float64)
        x1 = x_base + dx1
        x2 = x_base + dx2
        x_mean = 0.5 * (x1 + x2)
        epi_disagree = float(np.mean((dx1 - dx2) ** 2))

        d1 = float(np.clip(self.v1 @ phi, -5.0, 5.0))
        d2 = float(np.clip(self.v2 @ phi, -5.0, 5.0))
        d_mean = 0.5 * (d1 + d2)
        d_unc = abs(d1 - d2)
        return x_mean, epi_disagree, d_mean, d_unc

    def _immediate_score(self, x: np.ndarray, a: np.ndarray, include_recency: bool = True) -> tuple[float, np.ndarray]:
        p = self.params
        x_next_hat, epi, d_mean, d_unc = self.predict_next(x, a)
        u_z = self._unit_feat(x, a)

        # Experiential attractor cosine alignment (0.0 until slow trace develops)
        slow_norm = float(np.linalg.norm(self.h_slow))
        att_align = float(np.dot(u_z, self.h_slow) / (slow_norm + 1e-8)) if slow_norm > 1e-6 else 0.0

        # Short-term habituation penalty against immediate repetition
        rep_pen = 0.0
        if include_recency:
            rec_norm = float(np.linalg.norm(self.h_recent))
            if rec_norm > 1e-6:
                rep_pen = max(0.0, float(np.dot(u_z, self.h_recent) / (rec_norm + 1e-8)))

        # Unified epistemic + pragmatic + experiential score (ZERO domain rules!)
        epi_term = float(np.tanh(2.5 * epi + 0.5 * d_unc))
        score = (
            p.alpha_epi * epi_term
            + p.alpha_prag * d_mean
            + p.alpha_att * att_align
            - (p.alpha_rep * rep_pen if include_recency else 0.0)
        )
        return float(score), x_next_hat

    def select_action(
        self,
        obs: np.ndarray,
        candidate_actions: Sequence[np.ndarray],
        *,
        greedy: bool = False,
        rng_override: np.random.Generator | None = None,
    ) -> tuple[int, dict[str, float]]:
        """Choose an index from arbitrary candidate action vectors via 2-step internal rollout."""
        self.n_select_calls += 1
        k = len(candidate_actions)
        if k == 0:
            raise ValueError("candidate_actions must be non-empty")
        x = np.asarray(obs, dtype=np.float64)
        acts = [np.asarray(a, dtype=np.float64) for a in candidate_actions]

        scores = np.zeros(k, dtype=np.float64)
        # Subsample rollout lookahead actions if K is large to keep compute bounded & uniform
        rollout_idx = list(range(k)) if k <= 12 else list(np.linspace(0, k - 1, 12, dtype=int))

        for i, a1 in enumerate(acts):
            s1, x1_hat = self._immediate_score(x, a1, include_recency=True)
            best_s2 = -1e9
            for j in rollout_idx:
                s2, _ = self._immediate_score(x1_hat, acts[j], include_recency=False)
                self.n_rollout_evals += 1
                if s2 > best_s2:
                    best_s2 = s2
            scores[i] = s1 + self.params.gamma_rollout * (best_s2 if best_s2 > -1e8 else 0.0)

        if greedy:
            chosen = int(np.argmax(scores))
            probs = np.zeros(k, dtype=np.float64)
            probs[chosen] = 1.0
        else:
            logits = self.params.beta_temp * (scores - float(np.max(scores)))
            logits = np.clip(logits, -40.0, 0.0)
            exp_l = np.exp(logits)
            probs = exp_l / float(np.sum(exp_l))
            gen = rng_override if rng_override is not None else self.rng
            chosen = int(gen.choice(k, p=probs))

        return chosen, {
            "max_score": float(np.max(scores)),
            "chosen_score": float(scores[chosen]),
            "entropy": float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)))),
        }

    def observe(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        delta: float = 0.0,
        *,
        learn: bool = True,
    ) -> dict[str, float]:
        """Update world model, outcome heads, slow experiential attractor, and episodic trace."""
        x = np.asarray(obs, dtype=np.float64)
        a = np.asarray(action, dtype=np.float64)
        xn = np.asarray(next_obs, dtype=np.float64)
        p = self.params

        phi = self._phi(x, a)
        u_z = self._unit_feat(x, a)
        target_dx = np.clip(xn - x, -2.5, 2.5)

        # Predict before update
        raw1 = self.w1 @ phi
        raw2 = self.w2 @ phi
        dx1 = np.tanh(raw1) * 2.5
        dx2 = np.tanh(raw2) * 2.5
        err1 = target_dx - dx1
        err2 = target_dx - dx2
        pe = float(0.5 * (np.mean(err1 ** 2) + np.mean(err2 ** 2)))
        epi_before = float(np.mean((dx1 - dx2) ** 2))

        # Learning progress (drop relative to slow error baseline)
        lp = float(self.ema_pe_slow - pe)
        self.ema_pe = 0.85 * self.ema_pe + 0.15 * pe
        self.ema_pe_slow = 0.96 * self.ema_pe_slow + 0.04 * pe

        # Update short-term habituation trace regardless of learning flag
        self.h_recent = p.recency_decay * self.h_recent + (1.0 - p.recency_decay) * u_z

        if not learn:
            return {"pe": pe, "epi_before": epi_before, "lp": lp}

        self.n_observe_updates += 1

        # Surprise-modulated plasticity (triggers when error sharply exceeds slow baseline -> structural shift!)
        lr_w = p.lr_world
        if pe > 2.2 * max(0.05, self.ema_pe_slow):
            lr_w = min(0.35, p.lr_world * p.surprise_boost)
            self.n_surprise_plasticity_events += 1
            # Mild asymmetric jitter re-opens epistemic inquiry after structural change
            jitter = self.rng.normal(0.0, 0.025, size=self.w1.shape)
            self.w1 += jitter
            self.w2 -= jitter

        # Online SGD step on both predictive ensemble heads (with input norm normalization for scale invariance)
        phi_sq = float(np.dot(phi, phi)) + 1.0
        step_scale = lr_w / phi_sq
        g1 = err1 * (1.0 - np.tanh(raw1) ** 2) * 2.5
        g2 = err2 * (1.0 - np.tanh(raw2) ** 2) * 2.5
        self.w1 = (1.0 - p.l2_decay) * self.w1 + step_scale * np.outer(np.clip(g1, -2.0, 2.0), phi)
        self.w2 = (1.0 - p.l2_decay) * self.w2 + step_scale * np.outer(np.clip(g2, -2.0, 2.0), phi)

        # Online update on two-head scalar outcome predictor (no-op if delta == 0 and v == 0)
        d_val = float(np.clip(delta, -5.0, 5.0))
        if abs(d_val) > 1e-12 or float(np.max(np.abs(self.v1))) > 1e-12 or float(np.max(np.abs(self.v2))) > 1e-12:
            d_step = p.lr_outcome / phi_sq
            # Slight bootstrap perturbation (head 1 vs head 2 receive slightly shifted weights)
            e_d1 = d_val - float(self.v1 @ phi)
            e_d2 = d_val - float(self.v2 @ phi)
            self.v1 = (1.0 - p.l2_decay) * self.v1 + d_step * float(np.clip(e_d1, -3.0, 3.0)) * phi
            self.v2 = (1.0 - p.l2_decay) * self.v2 + (0.85 * d_step) * float(np.clip(e_d2, -3.0, 3.0)) * phi

        # Slow experiential attractor update: attracted to experiences with non-negative outcome & learnable structure
        # Notice: works identically when delta == 0 (driven by positive learning progress & transition magnitude!)
        state_change = float(np.linalg.norm(target_dx))
        learnability_gate = float(np.clip(0.35 + 1.5 * lp, 0.0, 1.2)) if state_change > 1e-4 else 0.05
        if d_val < -0.05:
            # Aversive outcomes push slow attractor AWAY from that state-action region
            self.h_slow = (1.0 - p.lr_slow) * self.h_slow - p.lr_slow * min(1.5, abs(d_val)) * u_z
        else:
            boost = 1.0 + max(0.0, d_val)
            self.h_slow = (1.0 - p.lr_slow) * self.h_slow + p.lr_slow * learnability_gate * boost * u_z

        # Store in bounded episodic buffer (keep salient transitions)
        surprise_score = pe + 0.5 * state_change + abs(d_val)
        self.memory.append((x.copy(), a.copy(), xn.copy(), d_val, float(surprise_score)))
        if len(self.memory) > self.max_memory:
            # Drop lowest-surprise old transition
            drop_i = int(np.argmin([m[4] for m in self.memory[:-16]]))
            self.memory.pop(drop_i)

        return {"pe": pe, "epi_before": epi_before, "lp": lp}

    def idle_step(self) -> int:
        """Spontaneous offline consolidation during silence (no external input): replays salient memories."""
        if not self.memory:
            return 0
        self.n_idle_replays += 1
        p = self.params
        weights = np.array([max(1e-3, m[4]) for m in self.memory], dtype=np.float64)
        probs = weights / float(np.sum(weights))
        n_rep = min(p.replay_budget, len(self.memory))
        idxs = self.rng.choice(len(self.memory), size=n_rep, replace=False, p=probs)
        for idx in idxs:
            x, a, xn, d_val, _ = self.memory[int(idx)]
            phi = self._phi(x, a)
            phi_sq = float(np.dot(phi, phi)) + 1.0
            target_dx = np.clip(xn - x, -2.5, 2.5)
            raw1 = self.w1 @ phi
            raw2 = self.w2 @ phi
            g1 = (target_dx - np.tanh(raw1) * 2.5) * (1.0 - np.tanh(raw1) ** 2) * 2.5
            g2 = (target_dx - np.tanh(raw2) * 2.5) * (1.0 - np.tanh(raw2) ** 2) * 2.5
            step = (0.45 * p.lr_world) / phi_sq
            self.w1 += step * np.outer(np.clip(g1, -2.0, 2.0), phi)
            self.w2 += step * np.outer(np.clip(g2, -2.0, 2.0), phi)
            # Slow consolidation reinforces non-aversive replayed memories
            if d_val >= -0.05:
                u_z = self._unit_feat(x, a)
                self.h_slow = (1.0 - 0.35 * p.lr_slow) * self.h_slow + (0.35 * p.lr_slow) * u_z
        return n_rep

    def export_state(self) -> dict[str, np.ndarray]:
        return {
            "w1": self.w1.copy(),
            "w2": self.w2.copy(),
            "v1": self.v1.copy(),
            "v2": self.v2.copy(),
            "h_slow": self.h_slow.copy(),
            "h_recent": self.h_recent.copy(),
        }

    def import_slow_attractor(self, h_slow: np.ndarray) -> None:
        self.h_slow = np.asarray(h_slow, dtype=np.float64).copy()

    def telemetry_dict(self) -> dict[str, int]:
        return {
            "n_select_calls": self.n_select_calls,
            "n_observe_updates": self.n_observe_updates,
            "n_idle_replays": self.n_idle_replays,
            "n_rollout_evals": self.n_rollout_evals,
            "n_surprise_plasticity_events": self.n_surprise_plasticity_events,
            "memory_size": len(self.memory),
        }
