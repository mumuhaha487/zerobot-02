"""Round 9 necessary corrections, fair-parameter controls, and audit verifications.

Preserves `research/round9_endogenous_agency/` untouched and runs clean corrected checks on
brand-new seeds (20000..20031) addressing every issue flagged by the independent Round 9 review:
  1. Exp01: Matched temperature, decay, and surprise-reset across ALL arms + Reachable-State EFE fix
     + exact post-drift shift check (no overclaiming).
  2. Exp02: Symmetric affordance toggle on BOTH branches + factorized transplant
     (w_secondary ONLY vs affordance_belief ONLY vs BOTH).
  3. Exp03: Strict 0.0 external input after state swap (with and without priming), logging silence
     rate and activation timing distribution.
  4. Exp04: Full-budget (36) and action-count-matched Round-Robin baselines alongside Zeigarnik.
  5. Exp05: Corrected JSD (normalize BEFORE floor-clipping) vs buggy Round 9 formula side-by-side.
"""

from __future__ import annotations

from collections import deque
from typing import Any
import numpy as np
from scipy.special import digamma

from common.stats import (
    apply_holm_bonferroni,
    js_divergence,
    paired_comparison,
    round10_seeds,
    summarize_values,
)
from common.telemetry import RunTelemetry

# ---------------------------------------------------------------------------
# Correction 1: Exp01 with strictly matched hyperparams + Reachable-State EFE
# ---------------------------------------------------------------------------
_E1_NICHES = 4
_E1_STATES = 8
_E1_ACTIONS = 4
_E1_STEPS = 600
_E1_DRIFTS = (220, 420)


class _FairNicheWorld:
    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._t = 0
        self._states = np.zeros(_E1_NICHES, dtype=np.int64)
        self._t_struct = self._make_table()
        self._t_drift = self._make_table()
        self._dark_c = int(self._rng.integers(0, _E1_STATES))

    def _make_table(self) -> np.ndarray:
        tbl = np.zeros((_E1_STATES, _E1_ACTIONS), dtype=np.int64)
        for s in range(_E1_STATES):
            tbl[s, :] = self._rng.permutation(_E1_STATES)[:_E1_ACTIONS]
        return tbl

    def current_state(self, z: int) -> int:
        return int(self._states[z])

    def step(self, z: int, a: int) -> tuple[int, int]:
        self._t += 1
        if self._t in _E1_DRIFTS:
            self._t_drift = self._make_table()
        sp = int(self._states[z])
        if z == 0:
            sn = self._dark_c
        elif z == 1:
            sn = int(self._rng.integers(0, _E1_STATES))
        elif z == 2:
            sn = int(self._t_struct[sp, a])
        else:
            sn = int(self._t_drift[sp, a])
        self._states[z] = sn
        return sp, sn


def _run_exp01_fair_seed(seed: int) -> dict[str, dict[str, float]]:
    # Strictly matched: temp=8.0, eps=0.10, decay=0.996, same Yu-Dayan surprise reset for ALL learning arms!
    arms = (
        "dark_room_surprise_min",
        "raw_pe_curiosity",
        "learning_progress",
        "naive_avg_efe",
        "reachable_state_efe",
        "empowerment",
        "no_learning_lp",
        "random_policy",
    )
    out: dict[str, dict[str, float]] = {}
    for idx, mode in enumerate(arms):
        world = _FairNicheWorld(seed)
        rng = np.random.default_rng(seed * 31 + idx + 1)
        alpha = np.full((_E1_NICHES, _E1_STATES, _E1_ACTIONS, _E1_STATES), 0.25, dtype=np.float64)
        state_visits = np.zeros((_E1_NICHES, _E1_STATES), dtype=np.float64)
        niche_visits = np.zeros(_E1_NICHES, dtype=np.int64)
        err_wins = [deque(maxlen=28) for _ in range(_E1_NICHES)]
        nll_ema = np.full(_E1_NICHES, np.log(_E1_STATES), dtype=np.float64)
        lp_sc = np.full(_E1_NICHES, 0.25, dtype=np.float64)
        chosen = np.zeros(_E1_STEPS, dtype=np.int64)

        for t in range(_E1_STEPS):
            unvis = np.where(niche_visits < 2)[0]
            if len(unvis) > 0 and mode != "random_policy":
                z = int(rng.choice(unvis))
            elif mode == "random_policy" or rng.random() < 0.10:
                z = int(rng.integers(0, _E1_NICHES))
            else:
                if mode == "dark_room_surprise_min":
                    sc = -nll_ema
                elif mode == "raw_pe_curiosity":
                    sc = nll_ema
                elif mode in ("learning_progress", "no_learning_lp"):
                    sc = lp_sc
                elif mode in ("naive_avg_efe", "reachable_state_efe"):
                    sc = np.zeros(_E1_NICHES, dtype=np.float64)
                    for nz in range(_E1_NICHES):
                        am = alpha[nz]
                        a0 = np.sum(am, axis=-1, keepdims=True)
                        p = am / a0
                        h_p = -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=-1)
                        h_c = np.sum(p * (digamma(a0 + 1.0) - digamma(am + 1.0)), axis=-1)
                        eig_s = np.mean(np.maximum(0.0, h_p - h_c), axis=-1)  # (S,)
                        if mode == "naive_avg_efe":
                            sc[nz] = float(np.mean(eig_s))
                        else:
                            # Reachable-State EFE: weight EIG strictly by empirical visited-state occupancy!
                            occ = state_visits[nz]
                            if float(np.sum(occ)) > 0.0:
                                sc[nz] = float(np.dot(occ / np.sum(occ), eig_s))
                            else:
                                sc[nz] = float(np.mean(eig_s))
                else:  # empowerment
                    sc = np.zeros(_E1_NICHES, dtype=np.float64)
                    for nz in range(_E1_NICHES):
                        am = alpha[nz]
                        p_sa = am / np.sum(am, axis=-1, keepdims=True)
                        p_s = np.mean(p_sa, axis=1, keepdims=True)
                        kl = np.sum(p_sa * np.log(np.clip(p_sa, 1e-12, 1.0) / np.clip(p_s, 1e-12, 1.0)), axis=-1)
                        sc[nz] = float(np.mean(kl))
                # Strictly identical temperature (8.0) across ALL arms!
                logits = (sc - np.max(sc)) * 8.0
                probs = np.exp(np.clip(logits, -40.0, 0.0))
                probs /= np.sum(probs)
                z = int(rng.choice(_E1_NICHES, p=probs))

            s_curr = world.current_state(z)
            # Identical local action policy across all non-random arms (least-sampled action)
            if mode == "random_policy":
                a = int(rng.integers(0, _E1_ACTIONS))
            else:
                cnt_a = np.sum(alpha[z, s_curr], axis=-1)
                a = int(np.argmin(cnt_a + rng.normal(0.0, 1e-3, size=_E1_ACTIONS)))

            sp, sn = world.step(z, a)
            chosen[t] = z
            niche_visits[z] += 1
            state_visits[z, sp] += 1.0

            p_pred = alpha[z, sp, a] / np.sum(alpha[z, sp, a])
            nll = float(-np.log(np.clip(p_pred[sn], 1e-12, 1.0)))
            ent = float(-np.sum(p_pred * np.log(np.clip(p_pred, 1e-12, 1.0))))
            nll_ema[z] = 0.85 * nll_ema[z] + 0.15 * nll
            err_wins[z].append(nll)

            # Identical learning & surprise-reset dynamics across ALL learning arms!
            if mode != "no_learning_lp":
                if (nll - ent) > 1.15 and ent < 1.0:
                    alpha[z] = 0.25 + 0.15 * (alpha[z] - 0.25)
                else:
                    alpha[z, sp, a] = 0.25 + 0.996 * (alpha[z, sp, a] - 0.25)
                alpha[z, sp, a, sn] += 1.0

            if len(err_wins[z]) >= 8:
                arr = np.asarray(err_wins[z], dtype=np.float64)
                mid = len(arr) // 2
                raw_lp = max(0.0, float(np.mean(arr[:mid]) - np.mean(arr[mid:])))
                lp_sc[z] = 0.65 * lp_sc[z] + 0.35 * raw_lp
            else:
                lp_sc[z] = 0.25 if mode != "no_learning_lp" else 0.0

        pre_n3 = float(np.mean(chosen[120:220] == 3))
        post_n3 = float(np.mean(np.concatenate([chosen[230:360], chosen[430:560]]) == 3))
        out[mode] = {
            "frac_dark_room": float(np.mean(chosen == 0)),
            "frac_noisy_tv": float(np.mean(chosen == 1)),
            "frac_learnable_total": float(np.mean((chosen == 2) | (chosen == 3))),
            "pre_drift_n3": pre_n3,
            "post_drift_n3": post_n3,
            "post_drift_shift": post_n3 - pre_n3,
            "final_drift_acc": float(np.mean(np.argmax(alpha[3], axis=-1) == world._t_drift)),
        }
    return out


# ---------------------------------------------------------------------------
# Correction 2: Exp02 with symmetric affordance + factorized slow-weight swap
# ---------------------------------------------------------------------------
_E2_ADJ: dict[int, tuple[int, ...]] = {
    0: (1, 4, 7, 8), 1: (0, 2), 2: (1, 3), 3: (2, 3),
    4: (0, 5), 5: (4, 6), 6: (5, 6), 7: (0, 7), 8: (0, 8),
}


class _SymmetricAllostaticWorld:
    """Fixes Round 9 leak: BOTH endpoints (3 and 6) emit identical local affordance toggle in P1/P2."""

    def __init__(self, seed: int, always_satiated: bool = False) -> None:
        self._rng = np.random.default_rng(seed)
        self._always_satiated = always_satiated
        self._tool_is_a = bool(self._rng.integers(0, 2) == 0)
        self._tool_node = 3 if self._tool_is_a else 6
        self._dist_node = 6 if self._tool_is_a else 3
        self._tool_branch = {1, 2, 3} if self._tool_is_a else {4, 5, 6}
        self._dist_branch = {4, 5, 6} if self._tool_is_a else {1, 2, 3}
        self.node = 0
        self.energy = 0.70
        self.tool_timer = 0
        self.t = 0

    def phase(self) -> int:
        return 1 if self.t < 450 else (2 if self.t < 850 else 3)

    def step(self, nxt: int) -> tuple[int, float, int, int]:
        prev_def = max(0.0, 1.0 - self.energy) ** 2
        self.node = nxt
        self.t += 1
        ph = self.phase()

        # SYMMETRIC local affordance: BOTH endpoints toggle a local switch in P1 & P2!
        # In P3, ONLY tool_node becomes dead-end (affordance=0) while dist_node remains active.
        if self.node == self._tool_node:
            aff = 1 if ph in (1, 2) else 0
            if ph in (1, 2):
                self.tool_timer = 14
        elif self.node == self._dist_node:
            aff = 1
        else:
            aff = 0

        if self.tool_timer > 0:
            self.tool_timer -= 1

        if self._always_satiated or ph >= 2:
            self.energy = 1.0
            rew = 0.0
        else:
            self.energy = max(0.05, self.energy - 0.06)
            if self.node == 7:
                self.energy = min(1.0, self.energy + (0.48 if self.tool_timer > 0 else 0.07))
            elif self.node == 8:
                self.energy = min(1.0, self.energy + 0.03)
            rew = float(prev_def - max(0.0, 1.0 - self.energy) ** 2)
        return self.node, rew, aff, ph


class _FactorizedSRAgent:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.sr = np.eye(9, dtype=np.float64)
        self.w_prim = np.zeros(9, dtype=np.float64)
        self.w_sec = np.zeros(9, dtype=np.float64)
        self.aff = np.full(9, 0.5, dtype=np.float64)
        self.elig = np.zeros(9, dtype=np.float64)

    def step_run(self, world: _SymmetricAllostaticWorld, n_steps: int) -> list[tuple[int, int]]:
        hist: list[tuple[int, int]] = []
        for _ in range(n_steps):
            s = world.node
            ph = world.phase()
            nbs = _E2_ADJ[s]
            if self.rng.random() < (0.14 if ph == 1 else 0.12):
                nxt = int(self.rng.choice(nbs))
            else:
                v = self.sr @ (self.w_prim + self.w_sec * np.clip(self.aff * 1.5, 0.0, 1.0))
                vals = np.array([v[nb] for nb in nbs], dtype=np.float64)
                p = np.exp(np.clip((vals - np.max(vals)) * 14.0, -40.0, 0.0))
                p /= np.sum(p)
                nxt = int(self.rng.choice(nbs, p=p))
            sn, rew, af, ph2 = world.step(nxt)
            self.elig *= 0.88
            self.elig[s] = min(2.0, self.elig[s] + 1.0)
            self.elig[sn] = min(2.0, self.elig[sn] + 0.5)
            self.aff[sn] = 0.85 * self.aff[sn] + 0.15 * float(af)
            oh = np.zeros(9); oh[s] = 1.0
            self.sr[s] += 0.12 * (oh + 0.82 * self.sr[sn] - self.sr[s])
            self.w_prim[sn] += 0.25 * (rew - self.w_prim[sn])
            if rew == 0.0:
                self.w_prim *= 0.985
            if rew > 0.02:
                self.w_sec = np.clip(self.w_sec + 0.045 * rew * self.elig * np.maximum(0.0, self.aff - 0.5), 0.0, 0.65)
            else:
                self.w_sec *= 0.9992
                if self.aff[sn] < 0.25:
                    self.w_sec[sn] *= 0.92
            hist.append((sn, ph2))
        return hist


def _run_exp02_factorized_seed(seed: int) -> dict[str, dict[str, float]]:
    def _m(hist: list[tuple[int, int]], tb: set[int], db: set[int]) -> dict[str, float]:
        p2 = [n for n, p in hist if p == 2]
        p3 = [n for n, p in hist if p == 3][150:]
        p2_t = float(np.mean([n in tb for n in p2]))
        p2_d = float(np.mean([n in db for n in p2]))
        p3_t = float(np.mean([n in tb for n in p3]))
        return {"p2_tool_share": p2_t, "p2_tool_bias": p2_t - p2_d, "p3_disengage_drop": p2_t - p3_t}

    w_dev = _SymmetricAllostaticWorld(seed, always_satiated=False)
    a_dev = _FactorizedSRAgent(seed * 17 + 1)
    h1 = a_dev.step_run(w_dev, 450)
    d_wsec = a_dev.w_sec.copy()
    d_aff = a_dev.aff.copy()
    h2 = a_dev.step_run(w_dev, 700)

    out = {"developed_symmetric": _m(h1 + h2, w_dev._tool_branch, w_dev._dist_branch)}

    for tag, copy_w, copy_a, offset in (
        ("birth_satiated", False, False, 2),
        ("swap_w_sec_only", True, False, 3),
        ("swap_aff_only", False, True, 4),
        ("swap_both", True, True, 5),
    ):
        w = _SymmetricAllostaticWorld(seed, always_satiated=True)
        a = _FactorizedSRAgent(seed * 17 + offset)
        ha = a.step_run(w, 450)
        if copy_w:
            a.w_sec = d_wsec.copy()
        if copy_a:
            a.aff = d_aff.copy()
        hb = a.step_run(w, 700)
        out[tag] = _m(ha + hb, w._tool_branch, w._dist_branch)
    return out


# ---------------------------------------------------------------------------
# Correction 3: Exp03 strict 0.0-input swap audit
# ---------------------------------------------------------------------------
def _run_exp03_zero_input_seed(seed: int) -> dict[str, float]:
    # Reproduces Round 9 ContinuousAttractorEngine under strict 0.0 external input
    def _tick(u: np.ndarray, a: np.ndarray, ou: np.ndarray, prev: np.ndarray, cue: np.ndarray, rng: np.random.Generator):
        dt = 0.12
        fired = None
        for _ in range(5):
            ou += -0.35 * ou * dt + 0.06 * np.sqrt(dt) * rng.normal(size=6)
            r = 1.0 / (1.0 + np.exp(-4.2 * (u - 0.45)))
            inh = 1.15 * (float(np.sum(r)) - r)
            u += dt * (-u + 1.45 * r - inh - 1.35 * a + 1.55 * cue + ou)
            a += dt * 0.14 * (-a + 1.30 * r)
            r2 = 1.0 / (1.0 + np.exp(-4.2 * (u - 0.45)))
            act = r2 > 0.72
            rising = act & (~prev)
            if np.any(rising) and fired is None:
                fired = int(np.argmax(r2 * rising))
            prev[:] = act
        return fired

    rng_top = np.random.default_rng(seed + 555)
    ta = int(rng_top.integers(0, 6))
    tb = (ta + 1 + int(rng_top.integers(0, 5))) % 6
    cue_a = np.zeros(6); cue_a[ta] = 0.34
    cue_b = np.zeros(6); cue_b[tb] = 0.34
    zero = np.zeros(6)

    # With priming + swap -> strict 0.0 input
    ua, aa, oua, pa = np.full(6, -0.4), np.zeros(6), np.zeros(6), np.zeros(6, dtype=bool)
    ub, ab, oub, pb = np.full(6, -0.4), np.zeros(6), np.zeros(6), np.zeros(6, dtype=bool)
    ra, rb = np.random.default_rng(seed * 11 + 1), np.random.default_rng(seed * 11 + 2)
    for _ in range(3):
        _tick(ua, aa, oua, pa, cue_a, ra)
        _tick(ub, ab, oub, pb, cue_b, rb)
    ua, ub = ub.copy(), ua.copy()
    aa, ab = ab.copy(), aa.copy()
    pa, pb = pb.copy(), pa.copy()

    fa, fa_t, fb, fb_t = None, -1, None, -1
    for step in range(20):
        if fa is None:
            fa = _tick(ua, aa, oua, pa, zero, ra)
            if fa is not None:
                fa_t = step
        if fb is None:
            fb = _tick(ub, ab, oub, pb, zero, rb)
            if fb is not None:
                fb_t = step

    # Without priming -> strict 0.0 input
    u0, a0, ou0, p0 = np.full(6, -0.4), np.zeros(6), np.zeros(6), np.zeros(6, dtype=bool)
    r0 = np.random.default_rng(seed * 11 + 3)
    f0 = None
    for _ in range(20):
        if f0 is None:
            f0 = _tick(u0, a0, ou0, p0, zero, r0)

    silent_after_swap = 0.5 * (float(fa is None) + float(fb is None))
    follow_donor = 0.5 * (float(fa == tb) + float(fb == ta))
    early_2step = 0.5 * (float(fa is not None and fa_t < 2) + float(fb is not None and fb_t < 2))
    late_ge2 = 0.5 * (float(fa is not None and fa_t >= 2) + float(fb is not None and fb_t >= 2))
    return {
        "zero_input_follow_donor": follow_donor,
        "zero_input_silent_rate": silent_after_swap,
        "zero_input_early_first2_rate": early_2step,
        "zero_input_late_ge2_rate": late_ge2,
        "unprimed_zero_input_silent": float(f0 is None),
    }


# ---------------------------------------------------------------------------
# Correction 4: Exp04 matched-action-budget Round-Robin baseline
# ---------------------------------------------------------------------------
def _run_exp04_matched_rr_seed(seed: int) -> dict[str, dict[str, float]]:
    # Recreate exact 12-item 4-type workspace (3 completed, 3 unfinished, 3 conflict, 3 unsolvable)
    def _make_items(s: int):
        rng = np.random.default_rng(s)
        types = ("completed", "unfinished", "conflict", "unsolvable")
        errs = np.array([0.0]*3 + [0.72]*3 + [0.85]*3 + [0.78]*3, dtype=np.float64)
        reds = np.array([0.0]*3 + [0.38]*3 + [0.32]*3 + [0.0]*3, dtype=np.float64)
        order = []
        for r in range(3):
            blk = [t * 3 + r for t in range(4)]
            rng.shuffle(blk)
            order.extend(blk)
        return rng, errs, reds, order

    # 1. Zeigarnik + habituation (exact R9 logic)
    rng_z, errs_z, reds_z, order_z = _make_items(seed)
    tens = np.zeros(12); hab = np.zeros(12); last_e = np.zeros(12)
    for iid in order_z:
        tens *= 0.985
        obs = float(np.clip(errs_z[iid] + rng_z.normal(0.0, 0.03), 0.0, 1.0))
        tens[iid] = obs; last_e[iid] = obs
    for _ in range(20):
        tens *= 0.985
    rng_a = np.random.default_rng(seed * 23 + 1)
    actions_z = 0
    for _ in range(36):
        pull = tens * np.exp(-1.25 * hab)
        if float(np.max(pull)) < 0.09:
            continue
        p = np.exp(np.clip((pull - np.max(pull)) * 11.0, -40.0, 0.0)); p /= np.sum(p)
        ch = int(rng_a.choice(12, p=p))
        actions_z += 1
        if reds_z[ch] > 0:
            errs_z[ch] = max(0.0, errs_z[ch] - reds_z[ch])
            obs = float(np.clip(errs_z[ch] + rng_z.normal(0.0, 0.02), 0.0, 1.0))
        else:
            obs = float(np.clip(errs_z[ch] + rng_z.normal(0.0, 0.05), 0.0, 1.0))
        prog = last_e[ch] - obs
        last_e[ch] = obs; tens *= 0.99; tens[ch] = obs
        if obs > 0.12 and prog < 0.08:
            hab[ch] += 1.0
        elif prog >= 0.15:
            hab[ch] = max(0.0, hab[ch] - 0.5)
    z_closed = float(np.mean(errs_z[3:9] <= 1e-6))

    # 2. Round-Robin (full 36 actions)
    _, errs_rr36, reds_rr36, order_rr = _make_items(seed)
    for k in range(36):
        ch = order_rr[k % 12]
        if reds_rr36[ch] > 0:
            errs_rr36[ch] = max(0.0, errs_rr36[ch] - reds_rr36[ch])
    rr36_closed = float(np.mean(errs_rr36[3:9] <= 1e-6))

    # 3. Round-Robin (strictly matched to Zeigarnik's actual action count!)
    _, errs_rrm, reds_rrm, order_rrm = _make_items(seed)
    for k in range(actions_z):
        ch = order_rrm[k % 12]
        if reds_rrm[ch] > 0:
            errs_rrm[ch] = max(0.0, errs_rrm[ch] - reds_rrm[ch])
    rrm_closed = float(np.mean(errs_rrm[3:9] <= 1e-6))

    return {
        "zeigarnik_habituation": {"closed_rate": z_closed, "actions_used": float(actions_z)},
        "round_robin_full_36": {"closed_rate": rr36_closed, "actions_used": 36.0},
        "round_robin_matched_actions": {"closed_rate": rrm_closed, "actions_used": float(actions_z)},
    }


# ---------------------------------------------------------------------------
# Correction 5: Exp05 JSD bug demo (normalized-before-clip vs buggy clip-first)
# ---------------------------------------------------------------------------
def _buggy_r9_jsd(p_raw: np.ndarray, q_raw: np.ndarray) -> float:
    p = np.clip(p_raw, 1e-12, 1.0); p = p / np.sum(p)
    q = np.clip(q_raw, 1e-12, 1.0); q = q / np.sum(q)
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else round10_seeds(32, base=20000)
    tel = RunTelemetry()

    # 1. Exp01 fair check
    e1_rows = [_run_exp01_fair_seed(s) for s in seeds]
    tel.record_call("r9_corr_exp01_fair", len(seeds))
    e1_modes = list(e1_rows[0].keys())
    e1_summary = {
        m: {k: summarize_values([r[m][k] for r in e1_rows]) for k in e1_rows[0][m]}
        for m in e1_modes
    }
    e1_comps = apply_holm_bonferroni({
        "reachable_efe_dark_vs_naive_efe": paired_comparison(
            [r["naive_avg_efe"]["frac_dark_room"] for r in e1_rows],
            [r["reachable_state_efe"]["frac_dark_room"] for r in e1_rows],
        ),
        "reachable_efe_learnable_vs_random": paired_comparison(
            [r["reachable_state_efe"]["frac_learnable_total"] for r in e1_rows],
            [r["random_policy"]["frac_learnable_total"] for r in e1_rows],
        ),
        "lp_post_drift_shift_vs_no_learn": paired_comparison(
            [r["learning_progress"]["post_drift_shift"] for r in e1_rows],
            [r["no_learning_lp"]["post_drift_shift"] for r in e1_rows],
        ),
        "lp_learnable_vs_no_learn": paired_comparison(
            [r["learning_progress"]["frac_learnable_total"] for r in e1_rows],
            [r["no_learning_lp"]["frac_learnable_total"] for r in e1_rows],
        ),
    })

    # 2. Exp02 symmetric affordance & factorized swap
    e2_rows = [_run_exp02_factorized_seed(s) for s in seeds]
    tel.record_call("r9_corr_exp02_factorized", len(seeds))
    e2_modes = list(e2_rows[0].keys())
    e2_summary = {
        m: {k: summarize_values([r[m][k] for r in e2_rows]) for k in e2_rows[0][m]}
        for m in e2_modes
    }
    e2_comps = apply_holm_bonferroni({
        "dev_sym_p2_vs_birth": paired_comparison(
            [r["developed_symmetric"]["p2_tool_share"] for r in e2_rows],
            [r["birth_satiated"]["p2_tool_share"] for r in e2_rows],
        ),
        "swap_w_sec_only_vs_birth": paired_comparison(
            [r["swap_w_sec_only"]["p2_tool_share"] for r in e2_rows],
            [r["birth_satiated"]["p2_tool_share"] for r in e2_rows],
        ),
        "swap_aff_only_vs_birth": paired_comparison(
            [r["swap_aff_only"]["p2_tool_share"] for r in e2_rows],
            [r["birth_satiated"]["p2_tool_share"] for r in e2_rows],
        ),
    })

    # 3. Exp03 strict 0.0-input swap
    e3_rows = [_run_exp03_zero_input_seed(s) for s in seeds]
    tel.record_call("r9_corr_exp03_zero_input", len(seeds))
    e3_summary = {k: summarize_values([r[k] for r in e3_rows]) for k in e3_rows[0]}

    # 4. Exp04 matched round-robin
    e4_rows = [_run_exp04_matched_rr_seed(s) for s in seeds]
    tel.record_call("r9_corr_exp04_matched_rr", len(seeds))
    e4_summary = {
        m: {k: summarize_values([r[m][k] for r in e4_rows]) for k in e4_rows[0][m]}
        for m in e4_rows[0]
    }
    e4_comps = apply_holm_bonferroni({
        "zeig_vs_rr_matched_actions": paired_comparison(
            [r["zeigarnik_habituation"]["closed_rate"] for r in e4_rows],
            [r["round_robin_matched_actions"]["closed_rate"] for r in e4_rows],
        ),
        "zeig_vs_rr_full_36": paired_comparison(
            [r["zeigarnik_habituation"]["closed_rate"] for r in e4_rows],
            [r["round_robin_full_36"]["closed_rate"] for r in e4_rows],
        ),
        "zeig_actions_saved_vs_rr36": paired_comparison(
            [r["round_robin_full_36"]["actions_used"] for r in e4_rows],
            [r["zeigarnik_habituation"]["actions_used"] for r in e4_rows],
        ),
    })

    # 5. Exp05 JSD bug diagnostic verification
    demo_a = np.array([120.0, 80.0, 20.0, 5.0, 2.0, 1.0, 1.0, 1.0])
    demo_b = np.array([1.0, 1.0, 1.0, 2.0, 5.0, 20.0, 80.0, 120.0])
    jsd_check = {
        "buggy_clip_before_norm": round(_buggy_r9_jsd(demo_a, demo_b), 6),
        "corrected_norm_before_clip": round(js_divergence(demo_a, demo_b), 6),
    }

    return {
        "experiment": "expR9_corrections",
        "seeds": seeds,
        "telemetry": tel.to_dict(),
        "exp01_fair": {"summary": e1_summary, "comparisons": e1_comps},
        "exp02_factorized": {"summary": e2_summary, "comparisons": e2_comps},
        "exp03_zero_input_audit": {"summary": e3_summary},
        "exp04_matched_round_robin": {"summary": e4_summary, "comparisons": e4_comps},
        "exp05_jsd_bug_verification": jsd_check,
        "per_seed": {
            str(s): {
                "exp01": e1_rows[i],
                "exp02": e2_rows[i],
                "exp03": e3_rows[i],
                "exp04": e4_rows[i],
            }
            for i, s in enumerate(seeds)
        },
    }
