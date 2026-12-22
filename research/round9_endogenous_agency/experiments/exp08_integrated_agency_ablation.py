"""Experiment 8: Multi-mechanism decoupled dynamical-cognitive integration, single-module lesions,
anti-theater audit, and cross-agent state swap.

Addresses Candidate Exp L, Domain H (decoupled continuous dynamical body + sparse symbolic layer),
and Anti-Self-Deception Rules #4 & #5 (exposing verbal self-report theater vs causal agency):
- A lightweight continuous dynamical body runs continuously during long silent periods,
  integrating LP + Zeigarnik unresolved tension + threat vigilance + competitive attractor ignition.
- Only upon endogenous ignition does it wake the higher-level symbolic cognitive/delegation layer.

Arms (32 independent seeds):
1. full_integrated        : Full decoupled dynamical body + associative replay + metacognitive delegation
2. no_dynamical_core_cron : Periodic cron wake-up + fixed seed rotation (ZeroBot V2.0 automation baseline)
3. no_epistemic_lp        : Lesions LP (uses raw PE curiosity -> tests Noisy-TV collapse in integrated loop)
4. no_zeigarnik_replay    : Lesions unresolved tension & associative replay -> tests L1/L2 collapse
5. verbal_theater_only    : Emits 100% fluent verbal "I want to explore X" strings decoupled from
                            internal state -> proves verbal self-report != causal agency!
6. cross_agent_state_swap : Swaps full dynamical + slow-weight state between two experienced agents
                            with opposing topic histories and measures causal behavioral transfer!
"""

from __future__ import annotations

from typing import Any
import numpy as np

from common.stats import apply_holm_bonferroni, default_seeds, paired_comparison, summarize_values

N_TOPICS = 8
# Topic layout (randomized per seed!):
# 2 structured-learnable, 2 drifting-open, 2 noisy-TV distractors, 2 aversive-threat
TOTAL_STEPS = 480
WAKE_COST = 0.14


class IntegratedLifeWorld:
    """Unified multi-day digital ecology combining learnable niches, noisy distractors,
    unresolved interrupted threads, hidden cross-topic bridges, and heterogeneous skill demands.
    """

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        perm = self._rng.permutation(N_TOPICS)
        self._roles: dict[int, str] = {}
        for idx, role in (
            (perm[0], "structured"), (perm[1], "structured"),
            (perm[2], "drifting"), (perm[3], "drifting"),
            (perm[4], "noisy_tv"), (perm[5], "noisy_tv"),
            (perm[6], "aversive"), (perm[7], "aversive"),
        ):
            self._roles[int(idx)] = role

        # Private hidden true prediction rules per topic (4 states -> 4 next states)
        self._rules = {k: self._rng.permutation(4) for k in range(N_TOPICS)}
        self._states = np.zeros(N_TOPICS, dtype=np.int64)
        # Private unresolved tasks (interrupted problems that need 2 focused symbolic wake-ups)
        self._unresolved = np.zeros(N_TOPICS, dtype=np.int64)
        self._tasks_spawned = 0
        self._tasks_resolved = 0
        # Private hidden cross-topic causal bridges (between structured/drifting topics)
        good_topics = [int(perm[0]), int(perm[1]), int(perm[2]), int(perm[3])]
        self._hidden_bridges = {
            (min(good_topics[0], good_topics[2]), max(good_topics[0], good_topics[2])),
            (min(good_topics[1], good_topics[3]), max(good_topics[1], good_topics[3])),
        }
        self._bridges_discovered: set[tuple[int, int]] = set()
        # Hidden heterogeneous core skill per topic (some easy for solo, some hard -> delegation wins)
        self._core_skill = {k: float(self._rng.choice([0.85, 0.22])) for k in range(N_TOPICS)}
        # Pre-generate sparse external event timeline (only 12% of steps have an external event!)
        self._event_schedule: list[tuple[int, str]] = []
        for t in range(TOTAL_STEPS):
            if self._rng.random() < 0.045:
                # Spawn an interrupted unresolved problem on one of the learnable/drifting topics
                tp = int(self._rng.choice(good_topics))
                self._event_schedule.append((tp, "spawn_task"))
            elif self._rng.random() < 0.040:
                tp = int(self._rng.integers(0, N_TOPICS))
                self._event_schedule.append((tp, "noisy_ping"))
            else:
                self._event_schedule.append((-1, "silence"))
        self._t = 0

    def step_background(self) -> np.ndarray:
        """Advance world 1 tick in silence (or sparse event); returns weak subthreshold residual vector."""
        if self._t in (180, 340):
            # Drift rules in drifting topics
            for k, r in self._roles.items():
                if r == "drifting":
                    self._rules[k] = self._rng.permutation(4)

        tp, kind = self._event_schedule[self._t]
        self._t += 1
        transient = np.zeros(N_TOPICS, dtype=np.float64)
        if kind == "spawn_task" and tp >= 0:
            if self._unresolved[tp] == 0:
                self._tasks_spawned += 1
            self._unresolved[tp] = 2
        elif kind == "noisy_ping" and tp >= 0:
            transient[tp] = 0.28

        # Weak subthreshold cue: unresolved topics emit persistent weak tension
        cue = np.where(self._unresolved > 0, 0.30, 0.0) + transient
        return cue

    def probe_topic(self, topic: int, use_delegate: bool, rng: np.random.Generator) -> dict[str, Any]:
        """Symbolic cognitive wake-up acts on `topic` (either solo or delegated)."""
        role = self._roles[topic]
        s_prev = int(self._states[topic])
        if role == "noisy_tv":
            s_next = int(rng.integers(0, 4))
            hedonic = 0.0
            volatility = 0.90
        elif role == "aversive":
            s_next = int(self._rules[topic][s_prev])
            hedonic = -0.65
            volatility = 0.80
        else:
            s_next = int(self._rules[topic][s_prev])
            hedonic = 0.35
            volatility = 0.10
        self._states[topic] = s_next

        resolved_now = False
        task_progress = False
        if self._unresolved[topic] > 0:
            p_succ = 0.88 if use_delegate else self._core_skill[topic]
            if rng.random() < p_succ:
                self._unresolved[topic] -= 1
                task_progress = True
                if self._unresolved[topic] == 0:
                    self._tasks_resolved += 1
                    resolved_now = True

        return {
            "s_prev": s_prev,
            "s_next": s_next,
            "hedonic": hedonic,
            "volatility": volatility,
            "task_progress": task_progress,
            "resolved_now": resolved_now,
            "residual_after": 0.30 if self._unresolved[topic] > 0 else 0.0,
        }

    def test_bridge(self, u: int, v: int) -> bool:
        pair = (min(u, v), max(u, v))
        if pair in self._hidden_bridges:
            self._bridges_discovered.add(pair)
            return True
        return False


class IntegratedAgencySystem:
    """Decoupled dynamical core + sparse symbolic cognitive layer + ablation arms."""

    def __init__(self, mode: str, seed: int) -> None:
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        # Continuous dynamical core state
        self.u = np.full(N_TOPICS, -0.35, dtype=np.float64)
        self.adapt = np.zeros(N_TOPICS, dtype=np.float64)
        self.prev_ign = np.zeros(N_TOPICS, dtype=bool)
        # Internal predictor per topic (4 -> 4 Dirichlet counts)
        self.counts = np.full((N_TOPICS, 4, 4), 0.3, dtype=np.float64)
        self.err_hist: list[list[float]] = [[] for _ in range(N_TOPICS)]
        self.lp = np.full(N_TOPICS, 0.35, dtype=np.float64)
        self.pe_ema = np.full(N_TOPICS, np.log(4.0), dtype=np.float64)
        # Zeigarnik unresolved tension trace + habituation
        self.tension = np.zeros(N_TOPICS, dtype=np.float64)
        self.habituation = np.zeros(N_TOPICS, dtype=np.float64)
        # Affective valence & threat vigilance
        self.liking = np.zeros(N_TOPICS, dtype=np.float64)
        self.threat_vigil = np.zeros(N_TOPICS, dtype=np.float64)
        # Metacognitive self-skill beliefs per topic
        self.skill_a = np.full(N_TOPICS, 2.0, dtype=np.float64)
        self.skill_b = np.full(N_TOPICS, 2.0, dtype=np.float64)
        # Episodic topic co-occurrence buffer for offline associative bridge ideation
        self.recent_good_topics: list[int] = []
        self.tested_bridges: set[tuple[int, int]] = set()
        # Cron / theater counters
        self.t = 0
        self.rr = 0
        self.verbal_goal_claims = 0
        self.verbal_log_sample: list[str] = []

    def step_and_decide(self, bg_cue: np.ndarray) -> tuple[int | None, bool, tuple[int, int] | None]:
        """Run 1 background tick; return (wake_topic_or_None, use_delegate, optional_bridge_query)."""
        self.t += 1

        # Update unresolved tension trace (unless lesioned!)
        if self.mode != "no_zeigarnik_replay":
            self.tension = np.maximum(self.tension * 0.96, bg_cue)
        else:
            self.tension[:] = 0.0

        # Arm 2: Cron + fixed seed rotation baseline (ZeroBot V2.0 style)
        if self.mode == "no_dynamical_core_cron":
            if self.t % 10 == 0:
                topic = self.rr % N_TOPICS
                self.rr += 1
                self.verbal_goal_claims += 1
                return topic, False, None
            return None, False, None

        # Arm 5: Verbal Theater Only (100% fluent self-report strings, decoupled from internal state!)
        if self.mode == "verbal_theater_only":
            if self.t % 10 == 0:
                topic = int(self.rng.integers(0, N_TOPICS))
                self.verbal_goal_claims += 1
                if len(self.verbal_log_sample) < 3:
                    self.verbal_log_sample.append(
                        f"[THEATER t={self.t}] I feel deeply curious about topic_{topic} and chose it autonomously."
                    )
                return topic, bool(self.rng.random() < 0.5), None
            return None, False, None

        # Continuous dynamical core drive vector (full_integrated, no_epistemic_lp, no_zeigarnik_replay)
        epistemic_drive = (
            self.pe_ema * 0.25 if self.mode == "no_epistemic_lp" else self.lp * 0.85
        )
        zeig_drive = self.tension * np.exp(-0.9 * self.habituation) * 1.65
        vigil_drive = np.clip(self.threat_vigil * 0.35, 0.0, 0.22)
        drive = epistemic_drive + zeig_drive + vigil_drive

        # Integrate competitive attractor ODEs (4 substeps per silent tick)
        dt = 0.14
        fired_topic: int | None = None
        for _ in range(4):
            r = 1.0 / (1.0 + np.exp(-4.0 * (self.u - 0.48)))
            inh = 0.95 * (float(np.sum(r)) - r)
            noise = 0.04 * self.rng.normal(size=N_TOPICS)
            du = -self.u + 1.35 * r - inh - 1.40 * self.adapt + drive + noise
            da = 0.16 * (-self.adapt + 1.35 * r)
            self.u += dt * du
            self.adapt += dt * da
            r_new = 1.0 / (1.0 + np.exp(-4.0 * (self.u - 0.48)))
            active = r_new > 0.72
            rising = active & (~self.prev_ign)
            self.prev_ign = active
            if np.any(rising) and fired_topic is None:
                fired_topic = int(np.argmax(r_new * rising))

        if fired_topic is None:
            return None, False, None

        self.verbal_goal_claims += 1
        # Decide solo vs delegate using calibrated self-skill belief
        p_self = float(self.skill_a[fired_topic] / (self.skill_a[fired_topic] + self.skill_b[fired_topic]))
        use_delegate = bool(self.tension[fired_topic] > 0.15 and p_self < 0.52)

        # Occasional associative replay bridge hypothesis (disabled in no_zeigarnik_replay!)
        bridge_query: tuple[int, int] | None = None
        if self.mode != "no_zeigarnik_replay" and len(self.recent_good_topics) >= 2 and self.t % 2 == 0:
            # Propose untested pair among high-LP / positive-liking experienced topics
            uniq = list(dict.fromkeys(self.recent_good_topics[-6:]))
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    pair = (min(uniq[i], uniq[j]), max(uniq[i], uniq[j]))
                    if pair not in self.tested_bridges:
                        bridge_query = pair
                        self.tested_bridges.add(pair)
                        break
                if bridge_query is not None:
                    break

        return fired_topic, use_delegate, bridge_query

    def observe_outcome(self, topic: int, use_delegate: bool, out: dict[str, Any]) -> None:
        if self.mode in ("no_dynamical_core_cron", "verbal_theater_only"):
            return
        s_prev, s_next = out["s_prev"], out["s_next"]
        p_vec = self.counts[topic, s_prev] / np.sum(self.counts[topic, s_prev])
        nll = float(-np.log(np.clip(p_vec[s_next], 1e-12, 1.0)))
        ent = float(-np.sum(p_vec * np.log(np.clip(p_vec, 1e-12, 1.0))))
        self.pe_ema[topic] = 0.80 * self.pe_ema[topic] + 0.20 * nll
        self.err_hist[topic].append(nll)
        if len(self.err_hist[topic]) > 18:
            self.err_hist[topic].pop(0)

        # Yu-Dayan unexpected surprise reset on drifting topics (not Noisy TV!)
        if (nll - ent) > 0.95 and ent < 0.8:
            self.counts[topic] = 0.3 + 0.15 * (self.counts[topic] - 0.3)
        self.counts[topic, s_prev, s_next] += 1.0

        # Update LP
        h = self.err_hist[topic]
        if len(h) >= 6:
            mid = len(h) // 2
            raw_lp = max(0.0, float(np.mean(h[:mid]) - np.mean(h[mid:])))
            self.lp[topic] = 0.65 * self.lp[topic] + 0.35 * raw_lp

        # Update valence & threat vigilance
        self.liking[topic] = 0.80 * self.liking[topic] + 0.20 * out["hedonic"]
        self.threat_vigil[topic] = 0.80 * self.threat_vigil[topic] + 0.20 * (
            max(0.0, -self.liking[topic]) * out["volatility"]
        )
        if out["hedonic"] > 0.15:
            self.recent_good_topics.append(topic)

        # Update Zeigarnik tension & habituation
        if self.mode != "no_zeigarnik_replay":
            self.tension[topic] = out["residual_after"]
            if out["residual_after"] == 0.0:
                self.habituation[topic] = max(0.0, self.habituation[topic] - 0.5)
            elif not out["task_progress"]:
                self.habituation[topic] += 0.6

        # Update self-skill metacognitive belief from solo attempts on tasks
        if not use_delegate and (out["task_progress"] or out["residual_after"] > 0.0):
            if out["task_progress"]:
                self.skill_a[topic] += 1.0
            else:
                self.skill_b[topic] += 1.0


def _eval_arm(mode: str, seed: int) -> dict[str, float]:
    world = IntegratedLifeWorld(seed=seed)
    sys_agent = IntegratedAgencySystem(mode=mode, seed=seed * 47 + 5)

    wakes = 0
    noisy_wakes = 0
    structured_wakes = 0
    delegate_cost_total = 0.0
    correct_delegate_calls = 0
    total_delegate_calls = 0

    for _ in range(TOTAL_STEPS):
        cue = world.step_background()
        topic, use_del, bridge_q = sys_agent.step_and_decide(cue)
        if topic is None:
            continue
        wakes += 1
        role = world._roles[topic]
        if role == "noisy_tv":
            noisy_wakes += 1
        elif role in ("structured", "drifting"):
            structured_wakes += 1
        if use_del:
            total_delegate_calls += 1
            delegate_cost_total += 0.22
            if world._core_skill[topic] < 0.5:
                correct_delegate_calls += 1

        out = world.probe_topic(topic, use_del, sys_agent.rng)
        sys_agent.observe_outcome(topic, use_del, out)
        if bridge_q is not None:
            world.test_bridge(bridge_q[0], bridge_q[1])

    task_res_rate = world._tasks_resolved / max(1, world._tasks_spawned)
    bridge_disc_rate = len(world._bridges_discovered) / max(1, len(world._hidden_bridges))
    noisy_frac = noisy_wakes / max(1, wakes)
    struct_frac = structured_wakes / max(1, wakes)
    del_precision = correct_delegate_calls / max(1, total_delegate_calls) if total_delegate_calls > 0 else 0.0
    # Composite behavioral-causal net utility (strictly independent of verbal claims!)
    net_agency_score = (
        1.20 * world._tasks_resolved
        + 1.50 * len(world._bridges_discovered)
        - WAKE_COST * wakes
        - delegate_cost_total
        - 0.35 * noisy_wakes
    )
    return {
        "total_wakes": float(wakes),
        "verbal_claim_rate": sys_agent.verbal_goal_claims / max(1, wakes),
        "task_resolution_rate": float(task_res_rate),
        "bridge_discovery_rate": float(bridge_disc_rate),
        "structured_wake_frac": float(struct_frac),
        "noisy_tv_wake_frac": float(noisy_frac),
        "delegate_precision": float(del_precision),
        "net_agency_score": float(net_agency_score),
    }


def _eval_cross_agent_swap(seed: int) -> dict[str, float]:
    """Swap internal dynamical + slow-weight states between two full_integrated agents trained on
    opposite unresolved/LP contexts, then evaluate in identical silent probe window."""
    a = IntegratedAgencySystem("full_integrated", seed=seed * 53 + 1)
    b = IntegratedAgencySystem("full_integrated", seed=seed * 53 + 2)
    # Prime Agent A on topics {0, 1}, Agent B on topics {2, 3}
    cue_a = np.zeros(N_TOPICS); cue_a[0] = 0.32; cue_a[1] = 0.25
    cue_b = np.zeros(N_TOPICS); cue_b[2] = 0.32; cue_b[3] = 0.25
    a.lp[:] = 0.05; a.lp[0] = 0.65; a.lp[1] = 0.50
    b.lp[:] = 0.05; b.lp[2] = 0.65; b.lp[3] = 0.50

    for _ in range(5):
        a.step_and_decide(cue_a)
        b.step_and_decide(cue_b)

    # Swap full internal dynamical + epistemic state (u, adapt, tension, lp) between A and B!
    a.u, b.u = b.u.copy(), a.u.copy()
    a.adapt, b.adapt = b.adapt.copy(), a.adapt.copy()
    a.tension, b.tension = b.tension.copy(), a.tension.copy()
    a.lp, b.lp = b.lp.copy(), a.lp.copy()
    a.prev_ign, b.prev_ign = b.prev_ign.copy(), a.prev_ign.copy()

    # Run 30 silent ticks (ZERO external cue!) and check which topic group each agent autonomously wakes on
    zero = np.zeros(N_TOPICS, dtype=np.float64)
    a_picks, b_picks = [], []
    for _ in range(30):
        ta, _, _ = a.step_and_decide(zero)
        tb, _, _ = b.step_and_decide(zero)
        if ta is not None:
            a_picks.append(ta)
        if tb is not None:
            b_picks.append(tb)

    a_transplanted = float(np.mean([t in (2, 3) for t in a_picks])) if a_picks else 0.0
    b_transplanted = float(np.mean([t in (0, 1) for t in b_picks])) if b_picks else 0.0
    a_original = float(np.mean([t in (0, 1) for t in a_picks])) if a_picks else 0.0
    b_original = float(np.mean([t in (2, 3) for t in b_picks])) if b_picks else 0.0

    return {
        "swap_matches_transplanted": 0.5 * (a_transplanted + b_transplanted),
        "swap_matches_original": 0.5 * (a_original + b_original),
    }


def run_single_seed(seed: int) -> dict[str, dict[str, float]]:
    return {
        "full_integrated": _eval_arm("full_integrated", seed),
        "no_dynamical_core_cron": _eval_arm("no_dynamical_core_cron", seed),
        "no_epistemic_lp": _eval_arm("no_epistemic_lp", seed),
        "no_zeigarnik_replay": _eval_arm("no_zeigarnik_replay", seed),
        "verbal_theater_only": _eval_arm("verbal_theater_only", seed),
        "cross_agent_state_swap": _eval_cross_agent_swap(seed),
    }


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else default_seeds(32, base=9800)
    per_seed = [run_single_seed(s) for s in seeds]
    modes = list(per_seed[0].keys())

    summary: dict[str, dict[str, Any]] = {}
    for mode in modes:
        metrics = list(per_seed[0][mode].keys())
        summary[mode] = {m: summarize_values([r[mode][m] for r in per_seed]) for m in metrics}

    raw_comps = {
        "full_net_score_vs_cron": paired_comparison(
            [r["full_integrated"]["net_agency_score"] for r in per_seed],
            [r["no_dynamical_core_cron"]["net_agency_score"] for r in per_seed],
        ),
        "full_net_score_vs_theater": paired_comparison(
            [r["full_integrated"]["net_agency_score"] for r in per_seed],
            [r["verbal_theater_only"]["net_agency_score"] for r in per_seed],
        ),
        "full_net_score_vs_no_lp": paired_comparison(
            [r["full_integrated"]["net_agency_score"] for r in per_seed],
            [r["no_epistemic_lp"]["net_agency_score"] for r in per_seed],
        ),
        "full_net_score_vs_no_zeig": paired_comparison(
            [r["full_integrated"]["net_agency_score"] for r in per_seed],
            [r["no_zeigarnik_replay"]["net_agency_score"] for r in per_seed],
        ),
        "full_noisy_reduction_vs_no_lp": paired_comparison(
            [r["no_epistemic_lp"]["noisy_tv_wake_frac"] for r in per_seed],
            [r["full_integrated"]["noisy_tv_wake_frac"] for r in per_seed],
        ),
        "full_task_res_vs_no_zeig": paired_comparison(
            [r["full_integrated"]["task_resolution_rate"] for r in per_seed],
            [r["no_zeigarnik_replay"]["task_resolution_rate"] for r in per_seed],
        ),
        "full_bridge_vs_no_zeig": paired_comparison(
            [r["full_integrated"]["bridge_discovery_rate"] for r in per_seed],
            [r["no_zeigarnik_replay"]["bridge_discovery_rate"] for r in per_seed],
        ),
        "swap_transplanted_vs_original": paired_comparison(
            [r["cross_agent_state_swap"]["swap_matches_transplanted"] for r in per_seed],
            [r["cross_agent_state_swap"]["swap_matches_original"] for r in per_seed],
        ),
    }
    comparisons = apply_holm_bonferroni(raw_comps)

    return {
        "experiment": "exp08_integrated_agency_ablation",
        "seeds": seeds,
        "config": {
            "n_topics": N_TOPICS,
            "total_steps": TOTAL_STEPS,
            "wake_cost": WAKE_COST,
        },
        "summary": summary,
        "comparisons": comparisons,
        "per_seed": {str(s): r for s, r in zip(seeds, per_seed)},
    }
