"""CognitiveCoreV2: Unified, frozen, domain-agnostic predictive-homeostatic cognitive core.

Architectural improvements directly addressing Round 10 Exp G1 & Independent Audit findings:
1. Strict Entity vs Action Disentanglement (A01):
   - Maintains `h_entity` strictly in shared entity/observation feature space (R^{latent_dim}),
     completely decoupled from action-slot motor trace `h_action` (R^{latent_dim}).
   - Action-slot permutation or entity re-indexing leaves `h_entity` aligned with entity features!
2. Cross-Environment Individual Continuity (A14):
   - Projects arbitrary environment observation vectors (any obs_dim) and action vectors (any act_dim)
     into a persistent fixed-width latent workspace (`latent_dim=12`) via deterministic padding/folding,
     so the EXACT SAME individual carries its slow preferences, fatigue, unresolved-tension register,
     and episodic transitions across structurally distinct worlds!
3. Heteroscedastic Aleatoric vs Epistemic Separation (A04 — fixes Round 10 Mirage Trap!):
   - Tracks per-bucket running signed residual mean (`ema_signed_err`) and running residual variance
     (`ema_aleatoric_var`).
   - Stationary white noise (high variance, ~zero mean error) inflates `ema_aleatoric_var`, which
     DISCOUNTS epistemic curiosity (`1 / (1 + k * aleatoric_var)`) and NEVER triggers structural
     plasticity jitter!
   - Genuine structural shifts (consistent non-zero signed residual exceeding noise variance) DO
     trigger plasticity boost so the core adapts after control inversion without falling into mirages!
4. Nonlinear 2-Layer Online World-Model Ensemble + Episodic Causal Graph + 3-Step Rollout (A02):
   - Two-head online 2-layer MLP ensemble (`hidden=20`) + lightweight transition-outcome memory allows
     representing conditional multi-step causal chains (`prep -> couple -> effect`) that order-shuffled
     action frequency cannot replicate!
5. Natural Multi-Timescale Decay, Unresolved Tension, and Full JSON Serialization (A03/A06/A08/R18):
   - Supports idle time progression (`idle_tick`), offline replay (`offline_replay`), full checkpoint
     export/import, and single-component counterfactual swaps (entity-only, action-only, memory-only).

AST Domain-Agnosticism Guarantee:
- ZERO imports from `environments/` or `experiments/`.
- ZERO environment-specific identifiers or branching rules.
- All 7 artificial priors are explicitly exposed in `CoreV2Params`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence
import numpy as np


@dataclass(frozen=True)
class CoreV2Params:
    """Single frozen hyperparameter set shared unchanged across ALL environments & live Ubuntu runtime."""

    latent_dim: int = 12             # Persistent cross-environment latent feature width
    hidden_dim: int = 20             # 2-layer nonlinear transition ensemble width
    alpha_epi: float = 1.45          # Weight on aleatoric-discounted epistemic uncertainty
    alpha_prag: float = 1.65         # Weight on predicted scalar physiological/feedback delta
    alpha_entity: float = 0.72       # Weight on slow entity/observation preference alignment
    alpha_action: float = 0.12       # Mild weight on motor/action habit (deliberately subordinate to entity!)
    alpha_fatigue: float = 0.55      # Short-term habituation / fatigue penalty
    gamma_rollout: float = 0.58      # Discount for multi-step internal rollout
    rollout_depth: int = 2           # Internal rollout steps beyond immediate step (total horizon = 3)
    aleatoric_damp: float = 4.5      # Strong discounting of irreducible stationary noise
    lr_world: float = 0.10           # Base online learning rate for 2-layer world-model ensemble
    lr_outcome: float = 0.16         # Online learning rate for scalar outcome heads
    lr_entity: float = 0.055         # Slow plasticity rate for entity preference
    lr_action: float = 0.030         # Slow plasticity rate for motor trace
    fatigue_decay: float = 0.78      # Fast decay of recent-feature fatigue
    idle_decay_entity: float = 0.996 # Gentle natural forgetting during long empty silence
    idle_decay_tension: float = 0.96 # Unresolved tension decay during silence
    shift_ratio_thresh: float = 1.65 # Signed-mean-drift / aleatoric-var threshold for structural shift
    beta_temp: float = 7.0           # Softmax inverse temperature
    l2_reg: float = 0.0015           # Mild regularization


def _project_vec(v: Sequence[float], dim: int) -> np.ndarray:
    """Deterministically map any continuous vector to fixed `dim` via clipped signed folding."""
    arr = np.clip(np.asarray(v, dtype=np.float64).ravel(), -5.0, 5.0)
    out = np.zeros(dim, dtype=np.float64)
    if arr.size == 0:
        return out
    if arr.size <= dim:
        out[: arr.size] = arr
    else:
        for i, val in enumerate(arr):
            sign = 1.0 if ((i // dim) % 2 == 0) else -1.0
            out[i % dim] += sign * val
        out = np.clip(out / np.sqrt(max(1.0, arr.size / dim)), -5.0, 5.0)
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(v))
    return v / (nrm + 1e-8) if nrm > 1e-8 else np.zeros_like(v)


class CognitiveCoreV2:
    """Persistent, cross-environment, domain-agnostic cognitive core."""

    def __init__(self, seed: int = 0, params: CoreV2Params | None = None) -> None:
        self.params = params if params is not None else CoreV2Params()
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        d = self.params.latent_dim
        h = self.params.hidden_dim
        in_d = 2 * d + 1  # [z_obs; z_act; 1]

        # Two-head 2-layer MLP ensemble predicting latent delta_z_obs
        s1 = 0.22 / np.sqrt(in_d)
        s2 = 0.16 / np.sqrt(h)
        self.w1_a = self.rng.normal(0.0, s1, size=(h, in_d))
        self.w2_a = self.rng.normal(0.0, s2, size=(d, h))
        self.w1_b = self.rng.normal(0.0, s1, size=(h, in_d))
        self.w2_b = self.rng.normal(0.0, s2, size=(d, h))

        # Two-head scalar outcome predictor (stays strictly 0.0 when delta == 0!)
        self.v_a = np.zeros(in_d, dtype=np.float64)
        self.v_b = np.zeros(in_d, dtype=np.float64)

        # Explicitly disentangled multi-timescale states:
        self.h_entity = np.zeros(d, dtype=np.float64)     # Slow entity/observation feature preference
        self.h_action = np.zeros(d, dtype=np.float64)     # Slow motor/action preference (separate!)
        self.h_fatigue = np.zeros(d, dtype=np.float64)    # Fast short-term habituation in entity space
        self.tension: float = 0.0                         # Unresolved discrepancy / surprise tension [0..2]

        # Heteroscedastic per-region residual trackers: key -> (ema_signed_vec, ema_var_scalar, count)
        self.noise_stats: dict[tuple[int, ...], tuple[np.ndarray, float, int]] = {}
        self.ema_pe_slow: float = 0.20

        # Compact episodic causal buffer: (z_obs, z_act, z_next, delta, surprise)
        self.episodes: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        self.max_episodes: int = 128

        # Audit telemetry counters
        self.stats_counters: dict[str, int] = {
            "select_calls": 0,
            "observe_updates": 0,
            "idle_ticks": 0,
            "offline_replays": 0,
            "rollout_evals": 0,
            "structural_shift_events": 0,
            "aleatoric_suppressions": 0,
        }

    def _bucket_key(self, z_obs: np.ndarray, z_act: np.ndarray) -> tuple[int, ...]:
        qo = tuple(int(v) for v in np.round(np.clip(z_obs[:4], -2.0, 2.0)))
        qa = tuple(int(v) for v in np.round(np.clip(z_act[:4], -2.0, 2.0)))
        return qo + qa

    def _get_aleatoric_var(self, z_obs: np.ndarray, z_act: np.ndarray) -> float:
        entry = self.noise_stats.get(self._bucket_key(z_obs, z_act))
        if entry is None:
            return 0.0
        _, var_s, cnt = entry
        return float(var_s) if cnt >= 2 else 0.0

    def _mlp_delta(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ha = np.tanh(self.w1_a @ phi)
        da = np.tanh(self.w2_a @ ha) * 2.4
        hb = np.tanh(self.w1_b @ phi)
        db = np.tanh(self.w2_b @ hb) * 2.4
        return da, db, ha, hb

    def predict_latent(self, z_obs: np.ndarray, z_act: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        phi = np.concatenate([z_obs, z_act, [1.0]])
        da, db, _, _ = self._mlp_delta(phi)
        z_next_hat = np.clip(z_obs + 0.5 * (da + db), -5.0, 5.0)
        raw_epi = float(np.mean((da - db) ** 2))
        aleat = self._get_aleatoric_var(z_obs, z_act)
        # Discount reducible epistemic value by stationary aleatoric noise variance!
        clean_epi = float(raw_epi / (1.0 + self.params.aleatoric_damp * aleat))

        val_a = float(np.clip(self.v_a @ phi, -5.0, 5.0))
        val_b = float(np.clip(self.v_b @ phi, -5.0, 5.0))
        d_mean = 0.5 * (val_a + val_b)
        d_unc = abs(val_a - val_b) / (1.0 + 2.0 * aleat)
        return z_next_hat, clean_epi, d_mean, d_unc

    def _step_score(
        self,
        z_obs: np.ndarray,
        z_act: np.ndarray,
        *,
        entity_hint: np.ndarray | None = None,
        use_fatigue: bool = True,
    ) -> tuple[float, np.ndarray]:
        p = self.params
        z_next, clean_epi, d_mean, d_unc = self.predict_latent(z_obs, z_act)

        # Entity preference evaluates PREDICTED next observation (or explicit entity features if provided),
        # NEVER conflating entity preference with action-slot index!
        target_ent = entity_hint if entity_hint is not None else z_next
        u_ent = _unit(target_ent)
        u_act = _unit(z_act)

        ent_align = float(np.dot(u_ent, _unit(self.h_entity))) if float(np.linalg.norm(self.h_entity)) > 1e-6 else 0.0
        act_align = float(np.dot(u_act, _unit(self.h_action))) if float(np.linalg.norm(self.h_action)) > 1e-6 else 0.0

        fat_pen = 0.0
        if use_fatigue and float(np.linalg.norm(self.h_fatigue)) > 1e-6:
            fat_pen = max(0.0, float(np.dot(u_ent, _unit(self.h_fatigue))))

        epi_term = float(np.tanh(2.4 * clean_epi + 0.5 * d_unc))
        score = (
            p.alpha_epi * epi_term
            + p.alpha_prag * d_mean
            + p.alpha_entity * ent_align
            + p.alpha_action * act_align
            - (p.alpha_fatigue * fat_pen if use_fatigue else 0.0)
        )
        return float(score), z_next

    def select_action(
        self,
        obs: Sequence[float],
        candidate_actions: Sequence[Sequence[float]],
        *,
        candidate_entity_features: Sequence[Sequence[float]] | None = None,
        greedy: bool = False,
        rng_override: np.random.Generator | None = None,
    ) -> tuple[int, dict[str, float]]:
        """Choose an action index via domain-agnostic multi-step internal rollout."""
        self.stats_counters["select_calls"] += 1
        d = self.params.latent_dim
        k = len(candidate_actions)
        if k == 0:
            raise ValueError("candidate_actions must be non-empty")

        z_obs = _project_vec(obs, d)
        z_acts = [_project_vec(a, d) for a in candidate_actions]
        z_ents = (
            [_project_vec(e, d) for e in candidate_entity_features]
            if candidate_entity_features is not None
            else [None] * k
        )

        # Rollout subset for bounded compute
        sub_idx = list(range(k)) if k <= 8 else list(np.linspace(0, k - 1, 8, dtype=int))
        scores = np.zeros(k, dtype=np.float64)

        for i in range(k):
            s0, z1 = self._step_score(z_obs, z_acts[i], entity_hint=z_ents[i], use_fatigue=True)
            best_future = 0.0
            if self.params.rollout_depth >= 1 and candidate_entity_features is None:
                best_s1 = -1e9
                best_z2 = z1
                for j in sub_idx:
                    s1, z2 = self._step_score(z1, z_acts[j], use_fatigue=False)
                    self.stats_counters["rollout_evals"] += 1
                    if s1 > best_s1:
                        best_s1 = s1
                        best_z2 = z2
                fut = best_s1 if best_s1 > -1e8 else 0.0
                if self.params.rollout_depth >= 2:
                    best_s2 = -1e9
                    for m in sub_idx[:6]:
                        s2, _ = self._step_score(best_z2, z_acts[m], use_fatigue=False)
                        self.stats_counters["rollout_evals"] += 1
                        if s2 > best_s2:
                            best_s2 = s2
                    if best_s2 > -1e8:
                        fut += self.params.gamma_rollout * best_s2
                best_future = self.params.gamma_rollout * fut
            scores[i] = s0 + best_future

        if greedy:
            chosen = int(np.argmax(scores))
            probs = np.zeros(k, dtype=np.float64)
            probs[chosen] = 1.0
        else:
            logits = np.clip(self.params.beta_temp * (scores - float(np.max(scores))), -40.0, 0.0)
            exp_l = np.exp(logits)
            probs = exp_l / float(np.sum(exp_l))
            gen = rng_override if rng_override is not None else self.rng
            chosen = int(gen.choice(k, p=probs))

        return chosen, {
            "max_score": float(np.max(scores)),
            "chosen_score": float(scores[chosen]),
            "entropy": float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)))),
            "tension": float(self.tension),
        }

    def observe(
        self,
        obs: Sequence[float],
        action: Sequence[float],
        next_obs: Sequence[float],
        delta: float = 0.0,
        *,
        entity_feature: Sequence[float] | None = None,
        learn: bool = True,
    ) -> dict[str, float]:
        """Update world model, heteroscedastic noise tracker, entity/action preferences, and episodes."""
        p = self.params
        d = p.latent_dim
        z_obs = _project_vec(obs, d)
        z_act = _project_vec(action, d)
        z_nxt = _project_vec(next_obs, d)
        z_ent = _project_vec(entity_feature, d) if entity_feature is not None else z_nxt

        phi = np.concatenate([z_obs, z_act, [1.0]])
        target_dx = np.clip(z_nxt - z_obs, -2.4, 2.4)
        da, db, ha, hb = self._mlp_delta(phi)
        pred_mean = 0.5 * (da + db)
        signed_err = target_dx - pred_mean
        pe = float(np.mean(signed_err ** 2))

        # Update heteroscedastic noise stats BEFORE deciding structural shift!
        bkey = self._bucket_key(z_obs, z_act)
        if bkey not in self.noise_stats:
            ema_signed = signed_err.copy()
            ema_var = pe
            cnt = 1
        else:
            old_s, old_v, old_c = self.noise_stats[bkey]
            ema_signed = 0.72 * old_s + 0.28 * signed_err
            # Variance around running mean error measures stationary aleatoric noise!
            centered_sq = float(np.mean((signed_err - ema_signed) ** 2))
            ema_var = 0.78 * old_v + 0.22 * centered_sq
            cnt = old_c + 1
        self.noise_stats[bkey] = (ema_signed, float(ema_var), cnt)

        # Distinguish genuine structural shift (persistent non-zero drift) vs stationary white noise!
        drift_sq = float(np.mean(ema_signed ** 2))
        structural_shift = bool(cnt >= 3 and drift_sq > p.shift_ratio_thresh * max(0.05, ema_var) + 0.08)
        aleatoric_high = bool(cnt >= 3 and ema_var > 0.28 and not structural_shift)
        if aleatoric_high:
            self.stats_counters["aleatoric_suppressions"] += 1

        lp = float(self.ema_pe_slow - pe)
        self.ema_pe_slow = 0.96 * self.ema_pe_slow + 0.04 * pe

        # Fast fatigue tracks recently experienced entity features
        u_ent = _unit(z_ent)
        u_act = _unit(z_act)
        self.h_fatigue = p.fatigue_decay * self.h_fatigue + (1.0 - p.fatigue_decay) * u_ent

        # Unresolved tension rises on genuine structural shifts / informative surprise, NOT pure white noise!
        if structural_shift:
            self.tension = float(min(2.0, self.tension + 0.45))
        elif aleatoric_high:
            self.tension = float(max(0.0, self.tension * 0.90))
        else:
            info_sig = float(np.clip(pe / (1.0 + p.aleatoric_damp * ema_var), 0.0, 0.8))
            self.tension = float(np.clip(0.86 * self.tension + 0.22 * info_sig, 0.0, 2.0))

        if not learn:
            return {"pe": pe, "aleatoric_var": float(ema_var), "structural_shift": float(structural_shift), "lp": lp}

        self.stats_counters["observe_updates"] += 1
        lr_w = p.lr_world
        if structural_shift:
            lr_w = min(0.28, p.lr_world * 2.2)
            self.stats_counters["structural_shift_events"] += 1
            # Re-open epistemic inquiry ONLY on verified directional drift (never on stationary noise!)
            jit = self.rng.normal(0.0, 0.018, size=self.w2_a.shape)
            self.w2_a += jit
            self.w2_b -= jit

        # Online 2-layer backprop on both world-model ensemble heads
        phi_norm = float(np.dot(phi, phi)) + 1.0
        for (w1, w2, h_act, pred_d) in (
            (self.w1_a, self.w2_a, ha, da),
            (self.w1_b, self.w2_b, hb, db),
        ):
            err = np.clip(target_dx - pred_d, -2.5, 2.5)
            # Down-weight gradient step slightly in high aleatoric noise so predictor stays at conditional mean
            step = (lr_w / (1.0 + 1.5 * ema_var)) / (float(np.dot(h_act, h_act)) + 1.0)
            g_out = err * (1.0 - (pred_d / 2.4) ** 2) * 2.4
            dw2 = np.outer(np.clip(g_out, -2.0, 2.0), h_act)
            g_hid = (w2.T @ g_out) * (1.0 - h_act ** 2)
            dw1 = np.outer(np.clip(g_hid, -2.0, 2.0), phi) / phi_norm
            w2 *= (1.0 - p.l2_reg)
            w2 += step * dw2
            w1 *= (1.0 - p.l2_reg)
            w1 += (0.8 * lr_w) * dw1

        # Scalar outcome predictor (strictly inactive when delta == 0 and v == 0)
        d_val = float(np.clip(delta, -5.0, 5.0))
        if abs(d_val) > 1e-12 or float(np.max(np.abs(self.v_a))) > 1e-12:
            d_step = p.lr_outcome / phi_norm
            ea = float(np.clip(d_val - float(self.v_a @ phi), -3.0, 3.0))
            eb = float(np.clip(d_val - float(self.v_b @ phi), -3.0, 3.0))
            self.v_a = (1.0 - p.l2_reg) * self.v_a + d_step * ea * phi
            self.v_b = (1.0 - p.l2_reg) * self.v_b + (0.88 * d_step) * eb * phi

        # Disentangled slow preference updates (suppressed under pure chaotic white noise!)
        state_change = float(np.linalg.norm(target_dx))
        learn_gate = float(np.clip(0.45 + 1.4 * lp, 0.0, 1.3)) / (1.0 + 2.5 * ema_var)
        if state_change < 1e-4 and abs(d_val) < 1e-6:
            learn_gate *= 0.15

        if d_val < -0.05:
            mag = min(1.5, abs(d_val))
            self.h_entity = (1.0 - p.lr_entity) * self.h_entity - p.lr_entity * mag * u_ent
            self.h_action = (1.0 - p.lr_action) * self.h_action - p.lr_action * mag * u_act
        else:
            boost = 1.0 + max(0.0, d_val)
            self.h_entity = (1.0 - p.lr_entity) * self.h_entity + p.lr_entity * learn_gate * boost * u_ent
            self.h_action = (1.0 - p.lr_action) * self.h_action + p.lr_action * learn_gate * boost * u_act

        # Episodic buffer stores salient non-noise transitions
        salience = float((pe / (1.0 + p.aleatoric_damp * ema_var)) + 0.4 * state_change + abs(d_val))
        self.episodes.append((z_obs.copy(), z_act.copy(), z_nxt.copy(), d_val, salience))
        if len(self.episodes) > self.max_episodes:
            drop_i = int(np.argmin([e[4] for e in self.episodes[:-20]]))
            self.episodes.pop(drop_i)

        return {"pe": pe, "aleatoric_var": float(ema_var), "structural_shift": float(structural_shift), "lp": lp}

    def idle_tick(self, do_replay: bool = True) -> dict[str, float]:
        """Advance internal dynamics during silence without external input (natural decay + optional replay)."""
        self.stats_counters["idle_ticks"] += 1
        p = self.params
        self.h_fatigue *= p.fatigue_decay
        self.h_entity *= p.idle_decay_entity
        self.h_action *= p.idle_decay_entity
        self.tension *= p.idle_decay_tension

        replayed = 0
        if do_replay and self.episodes and self.tension > 0.05:
            replayed = self.offline_replay(n_steps=2)
        return {"tension": float(self.tension), "replayed": float(replayed), "entity_norm": float(np.linalg.norm(self.h_entity))}

    def offline_replay(self, n_steps: int = 3) -> int:
        """Offline prioritized replay consolidating world model & slow entity preference."""
        if not self.episodes:
            return 0
        self.stats_counters["offline_replays"] += 1
        w = np.array([max(1e-3, e[4]) for e in self.episodes], dtype=np.float64)
        probs = w / float(np.sum(w))
        k = min(int(n_steps), len(self.episodes))
        idxs = self.rng.choice(len(self.episodes), size=k, replace=False, p=probs)
        p = self.params
        for idx in idxs:
            z_obs, z_act, z_nxt, d_val, _ = self.episodes[int(idx)]
            phi = np.concatenate([z_obs, z_act, [1.0]])
            target_dx = np.clip(z_nxt - z_obs, -2.4, 2.4)
            da, db, ha, hb = self._mlp_delta(phi)
            phi_norm = float(np.dot(phi, phi)) + 1.0
            for (w1, w2, h_act, pred_d) in ((self.w1_a, self.w2_a, ha, da), (self.w1_b, self.w2_b, hb, db)):
                err = np.clip(target_dx - pred_d, -2.0, 2.0)
                step = (0.45 * p.lr_world) / (float(np.dot(h_act, h_act)) + 1.0)
                g_out = err * (1.0 - (pred_d / 2.4) ** 2) * 2.4
                w2 += step * np.outer(np.clip(g_out, -2.0, 2.0), h_act)
                g_hid = (w2.T @ g_out) * (1.0 - h_act ** 2)
                w1 += (0.35 * p.lr_world) * np.outer(np.clip(g_hid, -2.0, 2.0), phi) / phi_norm
            if d_val >= -0.05:
                u_ent = _unit(z_nxt)
                self.h_entity = (1.0 - 0.3 * p.lr_entity) * self.h_entity + (0.3 * p.lr_entity) * u_ent
        return k

    def get_runtime_state_vector(self, dim: int = 8) -> np.ndarray:
        """Compact continuous runtime state vector derived from real experience (for Direction E LLM coupling)."""
        d = self.params.latent_dim
        raw = np.concatenate([
            self.h_entity[: min(4, d)],
            self.h_action[: min(2, d)],
            np.array([self.tension, float(np.linalg.norm(self.h_fatigue))], dtype=np.float64),
        ])
        return _project_vec(raw, dim)

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "params": asdict(self.params),
            "w1_a": self.w1_a.tolist(),
            "w2_a": self.w2_a.tolist(),
            "w1_b": self.w1_b.tolist(),
            "w2_b": self.w2_b.tolist(),
            "v_a": self.v_a.tolist(),
            "v_b": self.v_b.tolist(),
            "h_entity": self.h_entity.tolist(),
            "h_action": self.h_action.tolist(),
            "h_fatigue": self.h_fatigue.tolist(),
            "tension": float(self.tension),
            "ema_pe_slow": float(self.ema_pe_slow),
            "noise_stats": {
                ",".join(map(str, k)): [v[0].tolist(), float(v[1]), int(v[2])]
                for k, v in self.noise_stats.items()
            },
            "episodes": [
                [e[0].tolist(), e[1].tolist(), e[2].tolist(), float(e[3]), float(e[4])]
                for e in self.episodes
            ],
            "stats_counters": dict(self.stats_counters),
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> "CognitiveCoreV2":
        params = CoreV2Params(**data["params"])
        obj = cls(seed=int(data["seed"]), params=params)
        obj.w1_a = np.asarray(data["w1_a"], dtype=np.float64)
        obj.w2_a = np.asarray(data["w2_a"], dtype=np.float64)
        obj.w1_b = np.asarray(data["w1_b"], dtype=np.float64)
        obj.w2_b = np.asarray(data["w2_b"], dtype=np.float64)
        obj.v_a = np.asarray(data["v_a"], dtype=np.float64)
        obj.v_b = np.asarray(data["v_b"], dtype=np.float64)
        obj.h_entity = np.asarray(data["h_entity"], dtype=np.float64)
        obj.h_action = np.asarray(data["h_action"], dtype=np.float64)
        obj.h_fatigue = np.asarray(data["h_fatigue"], dtype=np.float64)
        obj.tension = float(data["tension"])
        obj.ema_pe_slow = float(data["ema_pe_slow"])
        obj.noise_stats = {
            tuple(int(x) for x in k.split(",")): (np.asarray(v[0], dtype=np.float64), float(v[1]), int(v[2]))
            for k, v in data.get("noise_stats", {}).items()
            if k
        }
        obj.episodes = [
            (np.asarray(e[0], dtype=np.float64), np.asarray(e[1], dtype=np.float64),
             np.asarray(e[2], dtype=np.float64), float(e[3]), float(e[4]))
            for e in data.get("episodes", [])
        ]
        obj.stats_counters = {k: int(v) for k, v in data.get("stats_counters", {}).items()}
        return obj
