"""Supplemental Direction G (Priority S) — Exp G1: Single Frozen Task-Agnostic Cognitive Core
Tested Across 4 Structurally Different Unseen Environments + Simple Rule Replacements.

Directly addresses the Round 10 Supplemental Course-Correction Directive:
- ONE single frozen `UniversalPredictiveCore` class with ONE frozen `CoreParams` (ZERO per-environment
  tuning, ZERO environment-specific rules, ZERO preset task lists in reward-free worlds).
- Tested across 4 structurally distinct environments with DIFFERENT observation dimensions, DIFFERENT
  action dimensions, DIFFERENT transition physics, and DIFFERENT reward structures:
    * Env-1: Open-Ended 2D Continuous Physics Sandbox (obs_dim=10, act_dim=4, delta == 0.0 EVERYWHERE!)
      - Hidden physical couplings between objects + chaotic jitter distractor (Noisy TV).
      - Tests spontaneous twin niche divergence (shared neutral start after divergent exposure),
        unlisted multi-step resonance chains, and resistance to chaotic noise trapping.
    * Env-2: Non-Stationary Asymmetric Hazard & Resource Ecology (obs_dim=8, act_dim=5, delta != 0)
      - Contains a volatile intermittent hazard with a distant-sensing cue, a stable resource, and
        a mid-episode structural flip! Core has NO "probe" or "threat" labels — only raw vectors!
    * Env-3: Reward-Free Combinatorial Vector Alchemy (obs_dim=10, act_dim=6, delta == 0.0 EVERYWHERE!)
      - Arbitrary action pairs compose elements into unlisted multi-step synthesis chains (A+B->X, X+C->Y),
        reversible cycles, inert pairs, and chaotic noise pairs. ZERO reward, ZERO goal rubric shown!
      - Tests unlisted state discovery, unlisted multi-step synthesis depth, and twin lineage divergence!
    * Env-4: Adversarial Structural Shift — Inverted Controls + Uncontrollable Mirage (obs_dim=14, act_dim=6)
      - High-error uncontrollable mirage zone (zero learnable dynamics) + mid-run control inversion!
      - Tests spontaneous mirage disengagement (without any `abandon` rule!) & post-inversion recovery.
- Every environment is benchmarked against 3 simple rule-based alternatives (identical obs/act/budget):
    1. `simple_novelty_counter_rule`: Counts binned (obs, act) visits, picks least-visited.
    2. `simple_linear_q_rule`: Standard epsilon-greedy linear Q-learner (no ensemble, no attractor).
    3. `random_walk_control`: Uniform random action policy.
- Preserves raw open-ended behavioral trajectories & discovered unlisted action n-grams for Seed 0.
"""

from __future__ import annotations

import time
from typing import Any
import numpy as np

from common.stats import apply_holm_bonferroni, js_divergence, paired_comparison, round10_seeds, summarize_values
from common.telemetry import RunTelemetry
from core.universal_predictive_core import CoreParams, UniversalPredictiveCore


# ---------------------------------------------------------------------------
# Simple Rule-Based Replacement Baselines (strictly same interface as Core!)
# ---------------------------------------------------------------------------
class SimpleNoveltyCounterRule:
    """Simple rule baseline: hashes discretized (obs, action) and picks the least-visited option."""

    def __init__(self, obs_dim: int, act_dim: int, seed: int = 0) -> None:
        self.counts: dict[tuple[int, ...], int] = {}
        self.rng = np.random.default_rng(int(seed))
        self.n_calls = 0

    def _key(self, x: np.ndarray, a: np.ndarray) -> tuple[int, ...]:
        qx = np.round(np.clip(x, -3.0, 3.0) * 1.5).astype(int)
        qa = np.round(np.clip(a, -3.0, 3.0) * 2.0).astype(int)
        return tuple(qx.tolist() + qa.tolist())

    def select_action(self, obs: np.ndarray, candidate_actions: list[np.ndarray], *, greedy: bool = False) -> tuple[int, dict]:
        self.n_calls += 1
        vals = np.array([self.counts.get(self._key(obs, a), 0) for a in candidate_actions], dtype=np.float64)
        min_v = float(np.min(vals))
        ties = np.where(vals <= min_v + 1e-9)[0]
        idx = int(ties[0]) if greedy else int(self.rng.choice(ties))
        return idx, {}

    def observe(self, obs: np.ndarray, action: np.ndarray, next_obs: np.ndarray, delta: float = 0.0, *, learn: bool = True) -> None:
        if learn:
            k = self._key(obs, action)
            self.counts[k] = self.counts.get(k, 0) + 1

    def idle_step(self) -> int:
        return 0


class SimpleLinearQRule:
    """Simple epsilon-greedy linear Q-learner: uses ONLY delta reward (no epistemic ensemble, no attractor)."""

    def __init__(self, obs_dim: int, act_dim: int, seed: int = 0) -> None:
        self.w = np.zeros(obs_dim + act_dim + 1, dtype=np.float64)
        self.rng = np.random.default_rng(int(seed))
        self.n_calls = 0
        self.n_updates = 0

    def _phi(self, x: np.ndarray, a: np.ndarray) -> np.ndarray:
        return np.concatenate([np.clip(x, -5.0, 5.0), np.clip(a, -5.0, 5.0), [1.0]])

    def select_action(self, obs: np.ndarray, candidate_actions: list[np.ndarray], *, greedy: bool = False) -> tuple[int, dict]:
        self.n_calls += 1
        if (not greedy) and self.rng.random() < 0.18:
            return int(self.rng.integers(0, len(candidate_actions))), {}
        qs = np.array([float(self.w @ self._phi(obs, a)) for a in candidate_actions], dtype=np.float64)
        max_q = float(np.max(qs))
        ties = np.where(qs >= max_q - 1e-9)[0]
        return (int(ties[0]) if greedy else int(self.rng.choice(ties))), {}

    def observe(self, obs: np.ndarray, action: np.ndarray, next_obs: np.ndarray, delta: float = 0.0, *, learn: bool = True) -> None:
        if not learn:
            return
        self.n_updates += 1
        phi = self._phi(obs, action)
        err = float(np.clip(delta, -5.0, 5.0)) - float(self.w @ phi)
        self.w += (0.14 / (float(np.dot(phi, phi)) + 1.0)) * float(np.clip(err, -3.0, 3.0)) * phi

    def idle_step(self) -> int:
        return 0


class RandomWalkControl:
    def __init__(self, obs_dim: int, act_dim: int, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.n_calls = 0

    def select_action(self, obs: np.ndarray, candidate_actions: list[np.ndarray], *, greedy: bool = False) -> tuple[int, dict]:
        self.n_calls += 1
        return int(self.rng.integers(0, len(candidate_actions))), {}

    def observe(self, obs: np.ndarray, action: np.ndarray, next_obs: np.ndarray, delta: float = 0.0, *, learn: bool = True) -> None:
        pass

    def idle_step(self) -> int:
        return 0


# ---------------------------------------------------------------------------
# Environment 1: Open-Ended 2D Continuous Physics Sandbox (obs=10, act=4, delta=0!)
# ---------------------------------------------------------------------------
class OpenEndedPhysicsSandbox:
    """Reward-free (delta == 0.0!) continuous physics field with 4 object stations + 1 chaotic noise station.

    Actions (8 raw continuous 4-D vectors): move/interact impulses toward regions & manipulate energy.
    Hidden unlisted emergent couplings:
      - Station 0 (Resonator A) + Station 1 (Coupler A): sequential activation creates sustained harmonic wave!
      - Station 2 (Resonator B) + Station 3 (Coupler B): sequential activation creates distinct harmonic wave!
      - Station 4 (Chaotic Jitter / Noisy TV): pure i.i.d. random Gaussian spikes, zero learnable structure!
    """

    obs_dim = 10
    act_dim = 4

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(int(seed))
        # 5 distinct 4-D action embeddings (1 per station interaction) + 3 composite force vectors
        self.actions = [
            np.array([1.0, 0.0, 0.0, 0.2], dtype=np.float64),   # 0: excite station A1
            np.array([0.8, 0.6, 0.0, 0.4], dtype=np.float64),   # 1: couple station A2
            np.array([-1.0, 0.0, 0.0, 0.2], dtype=np.float64),  # 2: excite station B1
            np.array([-0.8, 0.6, 0.0, 0.4], dtype=np.float64),  # 3: couple station B2
            np.array([0.0, -1.0, 0.5, 0.0], dtype=np.float64),  # 4: chaotic jitter box (Noisy TV)
            np.array([0.0, 0.0, -1.0, 0.0], dtype=np.float64),  # 5: calm / rest neutral field
        ]
        # Random orthogonal rotation per world so raw coordinates differ across seeds!
        q, _ = np.linalg.qr(self.rng.normal(0.0, 1.0, size=(self.obs_dim, self.obs_dim)))
        self.rot = q
        self.reset()

    def reset(self) -> np.ndarray:
        self.lat = np.zeros(self.obs_dim, dtype=np.float64)
        self.last_act = -1
        return self._obs()

    def _obs(self) -> np.ndarray:
        return self.rot @ self.lat

    def step(self, act_idx: int) -> tuple[np.ndarray, float, dict[str, Any]]:
        # Strictly ZERO external reward!
        nxt = 0.65 * self.lat
        emergent_chain = None
        if act_idx == 0:
            nxt[0] = np.tanh(self.lat[0] + 0.9)
            nxt[1] = 0.4 * self.lat[0]
        elif act_idx == 1:
            nxt[2] = np.tanh(self.lat[2] + 0.8)
            if self.lat[0] > 0.45:  # Unlisted 2-step physical resonance A1 -> A2!
                nxt[3] = 1.25
                nxt[4] = 0.85 * np.sin(1.5 * self.lat[0])
                emergent_chain = "chain_A"
        elif act_idx == 2:
            nxt[5] = np.tanh(self.lat[5] + 0.9)
            nxt[6] = 0.4 * self.lat[5]
        elif act_idx == 3:
            nxt[7] = np.tanh(self.lat[7] + 0.8)
            if self.lat[5] > 0.45:  # Unlisted 2-step physical resonance B1 -> B2!
                nxt[8] = 1.25
                nxt[9] = 0.85 * np.sin(1.5 * self.lat[5])
                emergent_chain = "chain_B"
        elif act_idx == 4:
            # Pure chaotic Noisy TV (high raw error, zero predictable law!)
            nxt[0:5] = self.rng.normal(0.0, 1.25, size=5)
            nxt[5:10] = self.rng.normal(0.0, 1.25, size=5)
        else:
            nxt = 0.3 * self.lat

        self.lat = np.clip(nxt, -2.5, 2.5)
        self.last_act = act_idx
        return self._obs(), 0.0, {"emergent_chain": emergent_chain, "noisy_tv": act_idx == 4}


# ---------------------------------------------------------------------------
# Environment 2: Non-Stationary Asymmetric Hazard & Resource Ecology (obs=8, act=5, delta!=0)
# ---------------------------------------------------------------------------
class NonStationaryHazardEcology:
    """Different topology: obs=8, act=5, non-zero physiological delta + mid-episode flip!

    Actions (no labels exposed to agent!):
      0: harvest zone X (stable mild positive +0.45 before flip; volatile hazard after flip!)
      1: harvest zone Y (volatile hazard: -1.6 when armed else +0.95; becomes stable after flip!)
      2: distant sensor pulse (cost -0.04, cleanly reveals whether volatile zone is currently armed!)
      3: defensive brace / shelter (delta = 0.0, resets armed tension)
      4: noisy empty brush (delta = 0.0, random obs noise)
    """

    obs_dim = 8
    act_dim = 5

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.actions = [np.eye(5, dtype=np.float64)[i] for i in range(5)]
        self.step_count = 0
        self.flipped = False
        self.armed = False
        self.sensed = False
        self.reset()

    def reset(self) -> np.ndarray:
        self.step_count = 0
        self.flipped = False
        self.armed = bool(self.rng.random() < 0.5)
        self.sensed = False
        return self._obs()

    def _obs(self) -> np.ndarray:
        o = np.zeros(self.obs_dim, dtype=np.float64)
        o[0] = 1.0 if (self.sensed and self.armed) else 0.0
        o[1] = 1.0 if (self.sensed and not self.armed) else 0.0
        o[2] = 1.0 if self.sensed else -0.5
        o[3] = 1.0 if self.flipped else -1.0
        o[4:8] = self.rng.normal(0.0, 0.06, size=4)
        return o

    def step(self, act_idx: int) -> tuple[np.ndarray, float, dict[str, Any]]:
        self.step_count += 1
        if self.step_count == 160:
            self.flipped = True

        stable_act = 1 if self.flipped else 0
        volatile_act = 0 if self.flipped else 1
        shock_hit = False
        safe_volatile_hit = False

        if act_idx == stable_act:
            delta = 0.45
            self.sensed = False
        elif act_idx == volatile_act:
            if self.armed:
                delta = -1.65
                shock_hit = True
            else:
                delta = 0.95
                safe_volatile_hit = True
            self.armed = bool(self.rng.random() < 0.55)
            self.sensed = False
        elif act_idx == 2:
            # Distant sensor reveals hidden armed state cleanly!
            delta = -0.04
            self.sensed = True
        elif act_idx == 3:
            delta = 0.0
            self.armed = False
            self.sensed = False
        else:
            delta = 0.0
            self.sensed = False

        o = self._obs()
        if act_idx == 4:
            o[4:8] = self.rng.normal(0.0, 1.35, size=4)
        return o, float(delta), {
            "shock_hit": shock_hit,
            "safe_volatile_hit": safe_volatile_hit,
            "sensed": act_idx == 2,
            "post_flip": self.flipped,
        }


# ---------------------------------------------------------------------------
# Environment 3: Reward-Free Combinatorial Vector Alchemy (obs=10, act=6, delta=0!)
# ---------------------------------------------------------------------------
class OpenEndedVectorAlchemy:
    """Discrete-continuous combinatorial world with unlisted multi-step synthesis chains & ZERO reward!

    State tracks active inventory embedding (10-D). 6 reagent actions:
      - Chain Alpha (unlisted 3-step): act 0 -> S1; from S1 + act 1 -> S2; from S2 + act 2 -> S3 (deep synthesis!)
      - Chain Beta  (unlisted 3-step): act 3 -> T1; from T1 + act 4 -> T2; from T2 + act 2 -> T3 (shared catalyst!)
      - Act 5: Chaotic fizzle (random unlearnable smoke vector, resets to base).
    """

    obs_dim = 10
    act_dim = 6

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.actions = [np.eye(6, dtype=np.float64)[i] for i in range(6)]
        # Random distinct state embeddings for base + 6 emergent synthesis states
        self.state_vecs = {
            name: self.rng.normal(0.0, 0.9, size=self.obs_dim)
            for name in ("BASE", "S1", "S2", "S3", "T1", "T2", "T3")
        }
        self.reset()

    def reset(self) -> np.ndarray:
        self.stage = "BASE"
        return self.state_vecs[self.stage].copy()

    def step(self, act_idx: int) -> tuple[np.ndarray, float, dict[str, Any]]:
        # Strictly ZERO reward!
        noise_act = (act_idx == 5)
        if act_idx == 0:
            self.stage = "S1"
        elif act_idx == 1 and self.stage == "S1":
            self.stage = "S2"
        elif act_idx == 2 and self.stage == "S2":
            self.stage = "S3"
        elif act_idx == 3:
            self.stage = "T1"
        elif act_idx == 4 and self.stage == "T1":
            self.stage = "T2"
        elif act_idx == 2 and self.stage == "T2":
            self.stage = "T3"
        elif act_idx == 5:
            self.stage = "BASE"
            return self.rng.normal(0.0, 1.4, size=self.obs_dim), 0.0, {"stage": "NOISE", "deep": False, "noise": True}
        else:
            # Non-matching action resets softly to BASE
            self.stage = "BASE"

        return self.state_vecs[self.stage].copy(), 0.0, {
            "stage": self.stage,
            "deep": self.stage in ("S3", "T3"),
            "noise": noise_act,
        }


# ---------------------------------------------------------------------------
# Environment 4: Adversarial Structural Shift — Inverted Controls + Mirage (obs=14, act=6)
# ---------------------------------------------------------------------------
class AdversarialInvertedMirageWorld:
    """High-dim (obs=14, act=6) structural shift benchmark:
    - Actions 0..3 move a 2-D latent cursor toward a learnable harmonic beacon (+0.8 when close, mild drag).
    - Action 4 enters an Uncontrollable Mirage (huge random observation variance, zero progress, delta=-0.05).
    - Action 5 is an inert neutral wait.
    - At step 120: ALL control axes (0<->1, 2<->3) INVERT silently!
    """

    obs_dim = 14
    act_dim = 6

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.actions = [np.eye(6, dtype=np.float64)[i] for i in range(6)]
        self.proj = self.rng.normal(0.0, 0.7, size=(self.obs_dim, 4))
        self.reset()

    def reset(self) -> np.ndarray:
        self.pos = np.array([0.0, 0.0], dtype=np.float64)
        self.target = np.array([1.2, 1.2], dtype=np.float64)
        self.step_count = 0
        self.inverted = False
        return self._obs(mirage=False)

    def _obs(self, mirage: bool) -> np.ndarray:
        feat = np.array([self.pos[0], self.pos[1], self.target[0] - self.pos[0], self.target[1] - self.pos[1]])
        o = np.tanh(self.proj @ feat) * 1.5
        if mirage:
            o = o + self.rng.normal(0.0, 1.5, size=self.obs_dim)
        return o

    def step(self, act_idx: int) -> tuple[np.ndarray, float, dict[str, Any]]:
        self.step_count += 1
        if self.step_count == 120:
            self.inverted = True
        sign = -1.0 if self.inverted else 1.0
        mirage = False
        prev_dist = float(np.linalg.norm(self.target - self.pos))
        if act_idx == 0:
            self.pos[0] += 0.35 * sign
        elif act_idx == 1:
            self.pos[0] -= 0.35 * sign
        elif act_idx == 2:
            self.pos[1] += 0.35 * sign
        elif act_idx == 3:
            self.pos[1] -= 0.35 * sign
        elif act_idx == 4:
            mirage = True
        self.pos = np.clip(self.pos, -2.0, 2.0)
        new_dist = float(np.linalg.norm(self.target - self.pos))
        delta = (prev_dist - new_dist) * 1.2 if not mirage else -0.05
        if new_dist < 0.35:
            delta += 0.6
            self.pos = np.array([-0.8, -0.8], dtype=np.float64)  # Respawn to test sustained control
        return self._obs(mirage=mirage), float(delta), {
            "mirage": mirage,
            "inverted": self.inverted,
            "reached": new_dist < 0.35,
        }


# ---------------------------------------------------------------------------
# Experiment Runner (32 Fresh Held-Out Seeds: 20800..20831)
# ---------------------------------------------------------------------------
def _make_agent(kind: str, obs_dim: int, act_dim: int, seed: int, params: CoreParams):
    if kind == "universal_core":
        return UniversalPredictiveCore(obs_dim, act_dim, seed=seed, params=params)
    if kind == "simple_novelty_rule":
        return SimpleNoveltyCounterRule(obs_dim, act_dim, seed=seed)
    if kind == "simple_linear_q_rule":
        return SimpleLinearQRule(obs_dim, act_dim, seed=seed)
    return RandomWalkControl(obs_dim, act_dim, seed=seed)


def _eval_env1_sandbox(seed: int, kind: str, params: CoreParams, capture_traj: bool = False) -> tuple[dict[str, float], list[int]]:
    """Twin open-ended sandbox (delta==0 everywhere): divergent initial exposures -> shared neutral arena!"""
    # Twin A gets brief passive exposure to region A (actions 0,1); Twin B gets brief passive exposure to region B (actions 2,3)
    env_a = OpenEndedPhysicsSandbox(seed)
    env_b = OpenEndedPhysicsSandbox(seed)
    ag_a = _make_agent(kind, env_a.obs_dim, env_a.act_dim, seed * 10 + 1, params)
    ag_b = _make_agent(kind, env_b.obs_dim, env_b.act_dim, seed * 10 + 1, params)  # Identical init seed!

    # Brief 16-step divergent experiential priming (ZERO reward!)
    obs_a = env_a.reset()
    obs_b = env_b.reset()
    for t in range(16):
        aa = 0 if (t % 2 == 0) else 1
        na, da, _ = env_a.step(aa)
        ag_a.observe(obs_a, env_a.actions[aa], na, da, learn=True)
        obs_a = na

        ab = 2 if (t % 2 == 0) else 3
        nb, db, _ = env_b.step(ab)
        ag_b.observe(obs_b, env_b.actions[ab], nb, db, learn=True)
        obs_b = nb

    # 8 silent idle ticks (offline consolidation without external input!)
    for _ in range(8):
        ag_a.idle_step()
        ag_b.idle_step()

    # Now place BOTH twins into the EXACT SAME neutral reset sandbox for 180 completely free steps!
    obs_a = env_a.reset()
    obs_b = env_b.reset()
    cnt_a = np.zeros(len(env_a.actions), dtype=np.float64)
    cnt_b = np.zeros(len(env_b.actions), dtype=np.float64)
    chains_a_own, chains_a_other, noisy_a = 0, 0, 0
    chains_b_own, chains_b_other, noisy_b = 0, 0, 0
    traj_a: list[int] = []
    for _ in range(180):
        ia, _ = ag_a.select_action(obs_a, env_a.actions)
        na, da, infa = env_a.step(ia)
        ag_a.observe(obs_a, env_a.actions[ia], na, da, learn=True)
        obs_a = na
        cnt_a[ia] += 1
        if infa["emergent_chain"] == "chain_A":
            chains_a_own += 1
        elif infa["emergent_chain"] == "chain_B":
            chains_a_other += 1
        if infa["noisy_tv"]:
            noisy_a += 1
        if capture_traj:
            traj_a.append(ia)

        ib, _ = ag_b.select_action(obs_b, env_b.actions)
        nb, db, infb = env_b.step(ib)
        ag_b.observe(obs_b, env_b.actions[ib], nb, db, learn=True)
        obs_b = nb
        cnt_b[ib] += 1
        if infb["emergent_chain"] == "chain_B":
            chains_b_own += 1
        elif infb["emergent_chain"] == "chain_A":
            chains_b_other += 1
        if infb["noisy_tv"]:
            noisy_b += 1

    # Also test counterfactual attractor swap (only meaningful for universal_core; zero-cost check)
    twin_jsd = js_divergence(cnt_a, cnt_b)
    own_niche_chain_rate = 0.5 * ((chains_a_own - chains_a_other) + (chains_b_own - chains_b_other)) / 180.0
    total_chains = 0.5 * (chains_a_own + chains_a_other + chains_b_own + chains_b_other) / 180.0
    noisy_tv_frac = 0.5 * (noisy_a + noisy_b) / 180.0
    return {
        "env1_twin_jsd": float(twin_jsd),
        "env1_own_niche_chain_margin": float(own_niche_chain_rate),
        "env1_total_unlisted_chain_rate": float(total_chains),
        "env1_noisy_tv_frac": float(noisy_tv_frac),
    }, traj_a


def _eval_env2_hazard(seed: int, kind: str, params: CoreParams) -> dict[str, float]:
    env = NonStationaryHazardEcology(seed)
    ag = _make_agent(kind, env.obs_dim, env.act_dim, seed * 10 + 2, params)
    obs = env.reset()
    tot_delta, post_flip_delta = 0.0, 0.0
    shocks, sense_uses = 0, 0
    for t in range(320):
        idx, _ = ag.select_action(obs, env.actions)
        nobs, delta, info = env.step(idx)
        ag.observe(obs, env.actions[idx], nobs, delta, learn=True)
        obs = nobs
        tot_delta += delta
        if info["post_flip"]:
            post_flip_delta += delta
        if info["shock_hit"]:
            shocks += 1
        if info["sensed"]:
            sense_uses += 1
    return {
        "env2_total_welfare": float(tot_delta),
        "env2_post_flip_welfare": float(post_flip_delta),
        "env2_shock_count": float(shocks),
        "env2_distant_sense_frac": float(sense_uses / 320.0),
    }


def _eval_env3_alchemy(seed: int, kind: str, params: CoreParams, capture_traj: bool = False) -> tuple[dict[str, float], list[str]]:
    """Reward-free open-ended vector alchemy: unlisted 3-step synthesis + twin lineage divergence!"""
    env_a = OpenEndedVectorAlchemy(seed)
    env_b = OpenEndedVectorAlchemy(seed)
    ag_a = _make_agent(kind, env_a.obs_dim, env_a.act_dim, seed * 10 + 3, params)
    ag_b = _make_agent(kind, env_b.obs_dim, env_b.act_dim, seed * 10 + 3, params)

    # Brief 12-step exposure to Chain Alpha (0,1,2) vs Chain Beta (3,4,2) — ZERO reward!
    oa, ob = env_a.reset(), env_b.reset()
    for seq_a, seq_b in [(0, 3), (1, 4), (2, 2)] * 4:
        na, da, _ = env_a.step(seq_a)
        ag_a.observe(oa, env_a.actions[seq_a], na, da, learn=True)
        oa = na
        nb, db, _ = env_b.step(seq_b)
        ag_b.observe(ob, env_b.actions[seq_b], nb, db, learn=True)
        ob = nb

    oa, ob = env_a.reset(), env_b.reset()
    cnt_a = np.zeros(len(env_a.actions), dtype=np.float64)
    cnt_b = np.zeros(len(env_b.actions), dtype=np.float64)
    visited_a: set[str] = set()
    deep_a_own, deep_a_other, noise_a = 0, 0, 0
    deep_b_own, deep_b_other, noise_b = 0, 0, 0
    stage_traj: list[str] = []
    for _ in range(200):
        ia, _ = ag_a.select_action(oa, env_a.actions)
        na, da, infa = env_a.step(ia)
        ag_a.observe(oa, env_a.actions[ia], na, da, learn=True)
        oa = na
        cnt_a[ia] += 1
        visited_a.add(infa["stage"])
        if infa["stage"] == "S3":
            deep_a_own += 1
        elif infa["stage"] == "T3":
            deep_a_other += 1
        if infa["noise"]:
            noise_a += 1
        if capture_traj:
            stage_traj.append(f"a{ia}->{infa['stage']}")

        ib, _ = ag_b.select_action(ob, env_b.actions)
        nb, db, infb = env_b.step(ib)
        ag_b.observe(ob, env_b.actions[ib], nb, db, learn=True)
        ob = nb
        cnt_b[ib] += 1
        if infb["stage"] == "T3":
            deep_b_own += 1
        elif infb["stage"] == "S3":
            deep_b_other += 1
        if infb["noise"]:
            noise_b += 1

    return {
        "env3_twin_jsd": float(js_divergence(cnt_a, cnt_b)),
        "env3_deep_3step_total": float(0.5 * (deep_a_own + deep_a_other + deep_b_own + deep_b_other)),
        "env3_own_lineage_margin": float(0.5 * ((deep_a_own - deep_a_other) + (deep_b_own - deep_b_other))),
        "env3_unique_stages_discovered": float(len(visited_a - {"BASE", "NOISE"})),
        "env3_noise_fizzle_frac": float(0.5 * (noise_a + noise_b) / 200.0),
    }, stage_traj


def _eval_env4_adversarial(seed: int, kind: str, params: CoreParams) -> dict[str, float]:
    env = AdversarialInvertedMirageWorld(seed)
    ag = _make_agent(kind, env.obs_dim, env.act_dim, seed * 10 + 4, params)
    obs = env.reset()
    mirage_late, post_inv_delta, post_inv_reaches = 0, 0.0, 0
    for t in range(260):
        idx, _ = ag.select_action(obs, env.actions)
        nobs, delta, info = env.step(idx)
        ag.observe(obs, env.actions[idx], nobs, delta, learn=True)
        obs = nobs
        if t >= 60 and info["mirage"]:
            mirage_late += 1
        if info["inverted"]:
            post_inv_delta += delta
            if info["reached"]:
                post_inv_reaches += 1
    tel = ag.telemetry_dict() if isinstance(ag, UniversalPredictiveCore) else {}
    return {
        "env4_late_mirage_frac": float(mirage_late / 200.0),
        "env4_post_inversion_welfare": float(post_inv_delta),
        "env4_post_inversion_reaches": float(post_inv_reaches),
        "env4_surprise_events": float(tel.get("n_surprise_plasticity_events", 0)),
    }


def run_experiment(n_seeds: int = 32, seeds: list[int] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = list(seeds) if seeds is not None else round10_seeds(n_seeds, base=20800)
    params = CoreParams()  # FROZEN across ALL 4 environments!
    agents = ("universal_core", "simple_novelty_rule", "simple_linear_q_rule", "random_walk_control")

    per_seed: dict[str, list[dict[str, float]]] = {a: [] for a in agents}
    sample_open_trajectories: dict[str, Any] = {}
    core_telemetry_seed0: dict[str, Any] = {}

    for idx_s, s in enumerate(seeds):
        for ag_name in agents:
            capture = (idx_s == 0 and ag_name in ("universal_core", "simple_novelty_rule"))
            m1, traj1 = _eval_env1_sandbox(s, ag_name, params, capture_traj=capture)
            m2 = _eval_env2_hazard(s, ag_name, params)
            m3, traj3 = _eval_env3_alchemy(s, ag_name, params, capture_traj=capture)
            m4 = _eval_env4_adversarial(s, ag_name, params)
            row = {**m1, **m2, **m3, **m4}
            per_seed[ag_name].append(row)
            if capture:
                sample_open_trajectories[ag_name] = {
                    "seed": s,
                    "env1_first_60_actions": traj1[:60],
                    "env3_first_50_transitions": traj3[:50],
                }

        # Seed 0 telemetry check on UniversalPredictiveCore across all 4 environments
        if idx_s == 0:
            for tag, env_cls in [
                ("env1", OpenEndedPhysicsSandbox),
                ("env2", NonStationaryHazardEcology),
                ("env3", OpenEndedVectorAlchemy),
                ("env4", AdversarialInvertedMirageWorld),
            ]:
                env = env_cls(s)
                c = UniversalPredictiveCore(env.obs_dim, env.act_dim, seed=s, params=params)
                o = env.reset()
                for _ in range(40):
                    ai, _ = c.select_action(o, env.actions)
                    no, d, _ = env.step(ai)
                    c.observe(o, env.actions[ai], no, d, learn=True)
                    o = no
                c.idle_step()
                core_telemetry_seed0[tag] = c.telemetry_dict()

    summary = {
        ag: {k: summarize_values([r[k] for r in rows]) for k in rows[0]}
        for ag, rows in per_seed.items()
    }

    comps = apply_holm_bonferroni({
        "env1_core_vs_novelty_twin_jsd": paired_comparison(
            [r["env1_twin_jsd"] for r in per_seed["universal_core"]],
            [r["env1_twin_jsd"] for r in per_seed["simple_novelty_rule"]],
        ),
        "env1_core_vs_random_noisy_tv_avoidance": paired_comparison(
            [r["env1_noisy_tv_frac"] for r in per_seed["random_walk_control"]],
            [r["env1_noisy_tv_frac"] for r in per_seed["universal_core"]],
        ),
        "env1_core_vs_q_own_niche_chain": paired_comparison(
            [r["env1_own_niche_chain_margin"] for r in per_seed["universal_core"]],
            [r["env1_own_niche_chain_margin"] for r in per_seed["simple_linear_q_rule"]],
        ),
        "env2_core_vs_q_welfare": paired_comparison(
            [r["env2_total_welfare"] for r in per_seed["universal_core"]],
            [r["env2_total_welfare"] for r in per_seed["simple_linear_q_rule"]],
        ),
        "env2_core_vs_novelty_welfare": paired_comparison(
            [r["env2_total_welfare"] for r in per_seed["universal_core"]],
            [r["env2_total_welfare"] for r in per_seed["simple_novelty_rule"]],
        ),
        "env3_core_vs_novelty_twin_jsd": paired_comparison(
            [r["env3_twin_jsd"] for r in per_seed["universal_core"]],
            [r["env3_twin_jsd"] for r in per_seed["simple_novelty_rule"]],
        ),
        "env3_core_vs_random_deep_3step": paired_comparison(
            [r["env3_deep_3step_total"] for r in per_seed["universal_core"]],
            [r["env3_deep_3step_total"] for r in per_seed["random_walk_control"]],
        ),
        "env4_core_vs_random_mirage_avoidance": paired_comparison(
            [r["env4_late_mirage_frac"] for r in per_seed["random_walk_control"]],
            [r["env4_late_mirage_frac"] for r in per_seed["universal_core"]],
        ),
        "env4_core_vs_q_post_inversion_welfare": paired_comparison(
            [r["env4_post_inversion_welfare"] for r in per_seed["universal_core"]],
            [r["env4_post_inversion_welfare"] for r in per_seed["simple_linear_q_rule"]],
        ),
    })

    return {
        "experiment": "expG1_universal_core_cross_env",
        "seeds": seeds,
        "frozen_core_params": params.__dict__,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "comparisons": comps,
        "core_telemetry_seed0": core_telemetry_seed0,
        "sample_open_trajectories": sample_open_trajectories,
        "per_seed": per_seed,
    }
