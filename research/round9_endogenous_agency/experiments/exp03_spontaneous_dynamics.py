"""Experiment 3: Spontaneous continuous attractor dynamics vs LIF-SNN vs periodic cron vs FSM.

Addresses Core Question 2 (spontaneous cognition during silent intervals) and Candidate Exp G & N:
- Can continuous-time neural dynamics decide WHEN and WHAT to think without cron timers?
- How do we distinguish useful cognitive ignition from meaningless periodic/random cycling?
- Does a spiking LIF-SNN hold any advantage over a matched continuous-rate attractor network?

Architectures compared (32 independent silent-stream seeds):
1. continuous_attractor_net : Coupled Wilson-Cowan competitive attractors + slow adaptation + OU noise + LC-NE gain
2. lif_snn_adaptation       : 6 pools x 16 LIF spiking neurons (96 total) with adaptation & synaptic depression
3. periodic_cron            : Fixed-interval periodic wake-up (models ZeroBot V2.0 LifeLoop/45s loop)
4. threshold_fsm            : Explicit artificial threshold rule (disclosed hardcoded baseline)
5. poisson_noise_control    : Rate-matched random Poisson trigger (tests randomness masquerading as agency)
6. state_swap_control       : Counterfactual internal dynamical state swap between twin silent streams
"""

from __future__ import annotations

import time
from typing import Any
import numpy as np

from common.stats import apply_holm_bonferroni, default_seeds, paired_comparison, summarize_values

N_TOPICS = 6
TOTAL_STEPS = 600
IGNITION_COST = 0.25
SOLVE_REWARD = 1.0


class SilentCognitiveStream:
    """Long silent intervals punctuated by rare latent unresolved tensions or transient noise.

    Ground-truth `work_remaining[k]` is private; the engine only emits a weak observable
    prediction residual `observable_residual[k]` (plus occasional brief transient bumps from noise).
    """

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._t = 0
        # Private ground truth: remaining cognitive steps needed to resolve topic k (0 if settled)
        self._work_remaining = np.zeros(N_TOPICS, dtype=np.int64)
        self._transient_noise = np.zeros(N_TOPICS, dtype=np.float64)
        self._events_spawned = 0
        self._events_resolved = 0
        # Pre-generate sparse event schedule identically across arms for paired fairness
        self._schedule: list[tuple[int, bool]] = []
        for _ in range(TOTAL_STEPS):
            if self._rng.random() < 0.032:
                topic = int(self._rng.integers(0, N_TOPICS))
                is_real_problem = bool(self._rng.random() < 0.65)
                self._schedule.append((topic, is_real_problem))
            else:
                self._schedule.append((-1, False))

    def step_input(self) -> np.ndarray:
        """Advance environment by 1 silent step and emit weak subthreshold sensory residual."""
        topic, is_real = self._schedule[self._t]
        self._t += 1
        self._transient_noise *= 0.55

        if topic >= 0:
            if is_real:
                if self._work_remaining[topic] == 0:
                    self._events_spawned += 1
                self._work_remaining[topic] = 2  # requires 2 focused cognitive ignitions to close
            else:
                # Transient settled bump (decays quickly on its own, needs NO cognitive ignition)
                self._transient_noise[topic] = 0.42

        # Weak subthreshold cue: real unresolved topics emit persistent weak tension (0.34),
        # while noise emits brief decaying cue. Zero ground-truth labels exposed!
        cue = np.where(self._work_remaining > 0, 0.34, 0.0) + self._transient_noise
        return cue.astype(np.float64)

    def apply_ignition(self, topic: int) -> tuple[bool, bool]:
        """Process an autonomous thought ignition on `topic`. Returns (was_useful, newly_resolved)."""
        if self._work_remaining[topic] > 0:
            self._work_remaining[topic] -= 1
            newly_resolved = self._work_remaining[topic] == 0
            if newly_resolved:
                self._events_resolved += 1
            return True, newly_resolved
        return False, False


class ContinuousAttractorEngine:
    """Competitive Wilson-Cowan continuous-time neural dynamics with slow adaptation & LC-NE gain."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.u = np.full(N_TOPICS, -0.4, dtype=np.float64)
        self.a = np.zeros(N_TOPICS, dtype=np.float64)
        self.ou_noise = np.zeros(N_TOPICS, dtype=np.float64)
        self.prev_ignited = np.zeros(N_TOPICS, dtype=bool)
        self.ne_gain = 4.2  # Adaptive LC-NE gain

    def tick(self, sensory_cue: np.ndarray) -> int | None:
        dt = 0.12
        fired_topic: int | None = None
        best_r = 0.0
        for _ in range(5):
            # Ornstein-Uhlenbeck intrinsic neural fluctuation
            self.ou_noise += -0.35 * self.ou_noise * dt + 0.06 * np.sqrt(dt) * self.rng.normal(size=N_TOPICS)
            r = 1.0 / (1.0 + np.exp(-self.ne_gain * (self.u - 0.45)))
            total_r = float(np.sum(r))
            inhib = 1.15 * (total_r - r)
            # Bistable self-excitation + lateral inhibition - slow adaptation + sensory input
            du = -self.u + 1.45 * r - inhib - 1.35 * self.a + 1.55 * sensory_cue + self.ou_noise
            da = 0.14 * (-self.a + 1.30 * r)
            self.u += dt * du
            self.a += dt * da
            # Detect rising-edge population ignition crossing bifurcation threshold
            r_new = 1.0 / (1.0 + np.exp(-self.ne_gain * (self.u - 0.45)))
            active = r_new > 0.72
            rising = active & (~self.prev_ignited)
            if np.any(rising):
                cand = int(np.argmax(r_new * rising))
                if r_new[cand] > best_r:
                    best_r = float(r_new[cand])
                    fired_topic = cand
            self.prev_ignited = active
        return fired_topic


class LifSnnAdaptationEngine:
    """96-neuron (6 pools x 16) Leaky Integrate-and-Fire SNN with adaptation & short-term depression."""

    def __init__(self, seed: int, pool_size: int = 16) -> None:
        self.rng = np.random.default_rng(seed)
        self.pool_size = pool_size
        self.n_neurons = N_TOPICS * pool_size
        self.v = np.zeros(self.n_neurons, dtype=np.float64)
        self.adapt = np.zeros(self.n_neurons, dtype=np.float64)
        self.syn_x = np.ones(self.n_neurons, dtype=np.float64)  # short-term synaptic resource
        self.refractory = np.zeros(self.n_neurons, dtype=np.int64)
        self.prev_burst = np.zeros(N_TOPICS, dtype=bool)
        # Pool membership index
        self._pool_ids = np.repeat(np.arange(N_TOPICS), pool_size)

    def tick(self, sensory_cue: np.ndarray) -> int | None:
        dt = 0.12
        pool_spikes = np.zeros(N_TOPICS, dtype=np.float64)
        for _ in range(10):
            # Persistent unresolved cue (0.34) yields suprathreshold drive (~1.46); 0 cue stays quiet
            ext = np.repeat(sensory_cue, self.pool_size) * 4.30
            noise = self.rng.normal(0.0, 0.28, size=self.n_neurons)
            # Pool-level lateral inhibition & recurrent drive from recent pool activity
            pool_act = self.adapt.reshape(N_TOPICS, self.pool_size).mean(axis=1)
            inh = np.repeat(0.55 * (np.sum(pool_act) - pool_act), self.pool_size)
            rec = np.repeat(0.45 * pool_act, self.pool_size) * self.syn_x

            active_mask = self.refractory <= 0
            dv = (-self.v + ext + rec - inh - 1.15 * self.adapt + noise) * dt
            self.v = np.where(active_mask, self.v + dv, 0.0)
            self.refractory = np.maximum(0, self.refractory - 1)

            spikes = self.v >= 1.0
            if np.any(spikes):
                self.v[spikes] = 0.0
                self.refractory[spikes] = 2
                self.adapt[spikes] += 0.42
                self.syn_x[spikes] *= 0.78
                np.add.at(pool_spikes, self._pool_ids[spikes], 1.0)

            self.adapt *= 0.96
            self.syn_x += 0.05 * (1.0 - self.syn_x)

        # Normalize spike rate per pool over the 10 substeps
        rates = pool_spikes / (self.pool_size * 10.0)
        burst = rates > 0.08
        rising = burst & (~self.prev_burst)
        self.prev_burst = burst
        if np.any(rising):
            return int(np.argmax(rates * rising))
        return None


class ThresholdFsmEngine:
    """Explicit artificial threshold baseline (disclosed hardcoded rule)."""

    def __init__(self) -> None:
        self.acc = np.zeros(N_TOPICS, dtype=np.float64)
        self.cooldown = np.zeros(N_TOPICS, dtype=np.int64)

    def tick(self, sensory_cue: np.ndarray) -> int | None:
        self.acc = 0.82 * self.acc + sensory_cue
        self.cooldown = np.maximum(0, self.cooldown - 1)
        eligible = np.where(self.cooldown == 0, self.acc, -1.0)
        top = int(np.argmax(eligible))
        if eligible[top] > 0.95:
            self.acc[top] = 0.0
            self.cooldown[top] = 5
            return top
        return None


class PeriodicCronEngine:
    """Periodic fixed-interval wake-up (models ZeroBot V2.0 LifeLoop / 45s timer)."""

    def __init__(self, period: int = 16) -> None:
        self.period = period
        self.t = 0
        self.recent = np.zeros(N_TOPICS, dtype=np.float64)
        self.rr_idx = 0

    def tick(self, sensory_cue: np.ndarray) -> int | None:
        self.t += 1
        self.recent = 0.85 * self.recent + sensory_cue
        if self.t % self.period == 0:
            if float(np.max(self.recent)) > 0.05:
                return int(np.argmax(self.recent))
            topic = self.rr_idx % N_TOPICS
            self.rr_idx += 1
            return topic
        return None


class PoissonNoiseEngine:
    """Rate-matched random Poisson trigger (tests randomness masquerading as spontaneous thought)."""

    def __init__(self, rate: float, seed: int) -> None:
        self.rate = rate
        self.rng = np.random.default_rng(seed)

    def tick(self, sensory_cue: np.ndarray) -> int | None:
        if self.rng.random() < self.rate:
            return int(self.rng.integers(0, N_TOPICS))
        return None


def _eval_engine(stream: SilentCognitiveStream, engine: Any) -> dict[str, float]:
    t0 = time.perf_counter()
    total_ign = 0
    useful_ign = 0
    loop_ign = 0
    last_wasted_topic = -1
    ign_times: list[int] = []

    for t in range(TOTAL_STEPS):
        cue = stream.step_input()
        topic = engine.tick(cue)
        if topic is not None:
            total_ign += 1
            ign_times.append(t)
            was_useful, _ = stream.apply_ignition(topic)
            if was_useful:
                useful_ign += 1
                last_wasted_topic = -1
            else:
                if topic == last_wasted_topic:
                    loop_ign += 1
                last_wasted_topic = topic

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    precision = useful_ign / total_ign if total_ign > 0 else 0.0
    resolution_rate = (
        stream._events_resolved / stream._events_spawned if stream._events_spawned > 0 else 1.0
    )
    meaningless_loop_rate = loop_ign / total_ign if total_ign > 0 else 0.0
    net_utility = SOLVE_REWARD * stream._events_resolved - IGNITION_COST * total_ign
    utility_per_ign = net_utility / total_ign if total_ign > 0 else 0.0

    # Inter-ignition interval CV (coefficient of variation: 0 = rigid periodic clock, ~1 = Poisson)
    if len(ign_times) >= 3:
        isi = np.diff(ign_times).astype(np.float64)
        isi_cv = float(np.std(isi) / np.mean(isi)) if np.mean(isi) > 0 else 0.0
    else:
        isi_cv = 0.0

    return {
        "total_ignitions": float(total_ign),
        "useful_precision": float(precision),
        "resolution_rate": float(resolution_rate),
        "meaningless_loop_rate": float(meaningless_loop_rate),
        "net_utility": float(net_utility),
        "utility_per_ignition": float(utility_per_ign),
        "isi_cv": float(isi_cv),
        "wall_ms": float(elapsed_ms),
    }


def _run_state_swap_test(seed: int) -> dict[str, float]:
    """Counterfactual swap of ContinuousAttractorEngine (u, a) state between two silent contexts."""
    rng = np.random.default_rng(seed + 555)
    topic_a = int(rng.integers(0, N_TOPICS))
    topic_b = (topic_a + 1 + int(rng.integers(0, N_TOPICS - 1))) % N_TOPICS

    eng_a = ContinuousAttractorEngine(seed=seed * 11 + 1)
    eng_b = ContinuousAttractorEngine(seed=seed * 11 + 2)
    cue_a = np.zeros(N_TOPICS); cue_a[topic_a] = 0.34
    cue_b = np.zeros(N_TOPICS); cue_b[topic_b] = 0.34

    # Prime both engines briefly (below ignition) on opposite latent topics
    for _ in range(3):
        eng_a.tick(cue_a)
        eng_b.tick(cue_b)

    # Swap internal dynamical state (u, a, prev_ignited) while feeding ZERO external input!
    eng_a.u, eng_b.u = eng_b.u.copy(), eng_a.u.copy()
    eng_a.a, eng_b.a = eng_b.a.copy(), eng_a.a.copy()
    eng_a.prev_ignited, eng_b.prev_ignited = eng_b.prev_ignited.copy(), eng_a.prev_ignited.copy()

    # Check which topic spontaneously ignites first in pure silence (or boosted silent drift)
    zero_cue = np.full(N_TOPICS, 0.22, dtype=np.float64)  # uniform tonic baseline, zero topic cue!
    first_a = None
    first_b = None
    for _ in range(12):
        if first_a is None:
            first_a = eng_a.tick(zero_cue)
        if first_b is None:
            first_b = eng_b.tick(zero_cue)

    match_transplanted = 0.5 * (float(first_a == topic_b) + float(first_b == topic_a))
    match_original = 0.5 * (float(first_a == topic_a) + float(first_b == topic_b))
    return {
        "swap_matches_transplanted": match_transplanted,
        "swap_matches_original": match_original,
    }


def run_single_seed(seed: int) -> dict[str, dict[str, float]]:
    # 1. Continuous Attractor Network
    m_cont = _eval_engine(SilentCognitiveStream(seed), ContinuousAttractorEngine(seed * 19 + 1))
    # 2. LIF-SNN with Adaptation & Synaptic Depression
    m_snn = _eval_engine(SilentCognitiveStream(seed), LifSnnAdaptationEngine(seed * 19 + 2))
    # 3. Periodic Cron (ZeroBot V2.0 baseline)
    m_cron = _eval_engine(SilentCognitiveStream(seed), PeriodicCronEngine(period=16))
    # 4. Hardcoded Threshold FSM
    m_fsm = _eval_engine(SilentCognitiveStream(seed), ThresholdFsmEngine())
    # 5. Rate-matched Poisson Noise Control
    matched_rate = max(0.01, m_cont["total_ignitions"] / TOTAL_STEPS)
    m_pois = _eval_engine(SilentCognitiveStream(seed), PoissonNoiseEngine(matched_rate, seed * 19 + 5))
    # 6. Counterfactual State Swap
    m_swap = _run_state_swap_test(seed)

    return {
        "continuous_attractor_net": m_cont,
        "lif_snn_adaptation": m_snn,
        "periodic_cron": m_cron,
        "threshold_fsm": m_fsm,
        "poisson_noise_control": m_pois,
        "state_swap_control": m_swap,
    }


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else default_seeds(32, base=9300)
    per_seed = [run_single_seed(s) for s in seeds]
    modes = list(per_seed[0].keys())

    summary: dict[str, dict[str, Any]] = {}
    for mode in modes:
        metrics = list(per_seed[0][mode].keys())
        summary[mode] = {m: summarize_values([r[mode][m] for r in per_seed]) for m in metrics}

    raw_comps = {
        "cont_net_utility_vs_cron": paired_comparison(
            [r["continuous_attractor_net"]["net_utility"] for r in per_seed],
            [r["periodic_cron"]["net_utility"] for r in per_seed],
        ),
        "cont_net_utility_vs_poisson": paired_comparison(
            [r["continuous_attractor_net"]["net_utility"] for r in per_seed],
            [r["poisson_noise_control"]["net_utility"] for r in per_seed],
        ),
        "cont_precision_vs_cron": paired_comparison(
            [r["continuous_attractor_net"]["useful_precision"] for r in per_seed],
            [r["periodic_cron"]["useful_precision"] for r in per_seed],
        ),
        "cont_precision_vs_poisson": paired_comparison(
            [r["continuous_attractor_net"]["useful_precision"] for r in per_seed],
            [r["poisson_noise_control"]["useful_precision"] for r in per_seed],
        ),
        "cont_vs_snn_net_utility": paired_comparison(
            [r["continuous_attractor_net"]["net_utility"] for r in per_seed],
            [r["lif_snn_adaptation"]["net_utility"] for r in per_seed],
        ),
        "cont_vs_snn_wall_ms": paired_comparison(
            [r["continuous_attractor_net"]["wall_ms"] for r in per_seed],
            [r["lif_snn_adaptation"]["wall_ms"] for r in per_seed],
        ),
        "cont_vs_fsm_net_utility": paired_comparison(
            [r["continuous_attractor_net"]["net_utility"] for r in per_seed],
            [r["threshold_fsm"]["net_utility"] for r in per_seed],
        ),
        "snn_net_utility_vs_cron": paired_comparison(
            [r["lif_snn_adaptation"]["net_utility"] for r in per_seed],
            [r["periodic_cron"]["net_utility"] for r in per_seed],
        ),
        "swap_transplanted_vs_original": paired_comparison(
            [r["state_swap_control"]["swap_matches_transplanted"] for r in per_seed],
            [r["state_swap_control"]["swap_matches_original"] for r in per_seed],
        ),
    }
    comparisons = apply_holm_bonferroni(raw_comps)

    return {
        "experiment": "exp03_spontaneous_dynamics",
        "seeds": seeds,
        "config": {
            "n_topics": N_TOPICS,
            "total_steps": TOTAL_STEPS,
            "ignition_cost": IGNITION_COST,
            "solve_reward": SOLVE_REWARD,
        },
        "summary": summary,
        "comparisons": comparisons,
        "per_seed": {str(s): r for s, r in zip(seeds, per_seed)},
    }
