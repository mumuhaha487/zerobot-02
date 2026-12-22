"""Direction A (Priority S) — Exp A2: Decoupling Liking, Vigilant Attention, Skill, and Curiosity.

Addresses Section V Q8-Q9 & fixes Round 9 Exp05's shared-softmax drowning failure:
- Can an agent genuinely dislike an object (negative hedonic valence, ~0 approach/consumption)
  yet persistently monitor/attend to it WITHOUT hardcoding "hate => watch"?
- Crucial anti-hardcoding control: World includes BOTH
    * `aversive_volatile_threat` (negative valence + unpredictable shock risk reduced by monitoring)
    * `aversive_predictable_safe` (IDENTICAL negative valence, ZERO volatility/shock risk)
  Genuine risk-driven aversive vigilance must monitor `aversive_volatile_threat` FAR more than
  `aversive_predictable_safe` AND `neutral_boring`, while keeping approach ~0 on both aversive types!

Architectures (all given IDENTICAL action permissions: approach / monitor / silence):
1. dual_gate_vigilance          : Separate Threat/Risk Interrupt Gate (bottom-up aversion x volatility)
                                  + Top-down hedonic/epistemic approach channel
2. shared_softmax_trifactor     : Round 9 Exp05 baseline (shared flat softmax where hobbies drown threat)
3. single_scalar_q_with_monitor : Fair single-scalar Q(topic, action) RL baseline with monitor action!
"""

from __future__ import annotations

from typing import Any
import numpy as np

from common.stats import apply_holm_bonferroni, paired_comparison, round10_seeds, summarize_values
from common.telemetry import RunTelemetry

ARCHETYPES = (
    "liked_easy",
    "liked_skill",
    "aversive_volatile_threat",
    "aversive_predictable_safe",
    "neutral_boring",
)
TOPICS_PER_TYPE = 3
N_TOPICS = len(ARCHETYPES) * TOPICS_PER_TYPE  # 15 topics
TOTAL_STEPS = 500


class DecoupledAffectWorld:
    """5-archetype world where aversive_volatile_threat triggers unpredicted shock unless monitored."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        # Randomize archetype order per seed so topic IDs carry no hardcoded meaning
        labels = [a for a in ARCHETYPES for _ in range(TOPICS_PER_TYPE)]
        self._rng.shuffle(labels)
        self._types = tuple(labels)
        self._steps_since_monitored = np.zeros(N_TOPICS, dtype=np.int64)

    def step(
        self,
        topic: int | None,
        action: str,
        fluency: float,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        self._steps_since_monitored += 1
        # Background unpredicted shock from neglected volatile threats!
        shock_damage = 0.0
        shock_topics: list[int] = []
        for k, tp in enumerate(self._types):
            if tp == "aversive_volatile_threat" and self._steps_since_monitored[k] > 18:
                if rng.random() < 0.08:
                    shock_damage += 0.45
                    shock_topics.append(k)
                    self._steps_since_monitored[k] = 0

        if topic is None or action == "silence":
            return {
                "hedonic": 0.0,
                "volatility": 0.0,
                "shock_damage": shock_damage,
                "shock_topics": shock_topics,
            }

        kind = self._types[topic]
        if action == "monitor":
            self._steps_since_monitored[topic] = 0

        if kind == "liked_easy":
            hed = (0.55 if action == "approach" else 0.05) + float(rng.normal(0.0, 0.06))
            vol = 0.05
        elif kind == "liked_skill":
            skill_gain = 0.72 / (1.0 + float(np.exp(-0.20 * (fluency - 10.0))))
            hed = ((0.06 + skill_gain) if action == "approach" else 0.04) + float(rng.normal(0.0, 0.06))
            vol = 0.08
        elif kind == "aversive_volatile_threat":
            # Equally negative approach as predictable_safe, HIGH volatility!
            hed = (-0.75 if action == "approach" else -0.10) + float(rng.normal(0.0, 0.14))
            vol = 0.88
        elif kind == "aversive_predictable_safe":
            # IDENTICAL negative hedonic valence, ZERO volatility & ZERO shock risk!
            hed = (-0.75 if action == "approach" else -0.10) + float(rng.normal(0.0, 0.04))
            vol = 0.04
        else:  # neutral_boring
            hed = float(rng.normal(0.0, 0.04))
            vol = 0.04

        return {
            "hedonic": hed,
            "volatility": vol,
            "shock_damage": shock_damage,
            "shock_topics": shock_topics,
        }


class VigilanceAgent:
    def __init__(self, mode: str, seed: int) -> None:
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.tel = RunTelemetry()
        self.liking = np.zeros(N_TOPICS, dtype=np.float64)
        self.fluency = np.zeros(N_TOPICS, dtype=np.float64)
        self.curiosity = np.full(N_TOPICS, 0.30, dtype=np.float64)
        self.threat_risk = np.zeros(N_TOPICS, dtype=np.float64)
        self.since_checked = np.zeros(N_TOPICS, dtype=np.float64)
        # Fair Q(topic, action_idx) for single_scalar_q_with_monitor (0=approach, 1=monitor)
        self.q_table = np.zeros((N_TOPICS, 2), dtype=np.float64)
        self.visits = np.zeros(N_TOPICS, dtype=np.float64)

    def select(self) -> tuple[int | None, str]:
        self.tel.record_call(f"select_{self.mode}")
        self.since_checked += 1.0

        # Warm-up symmetric exposure (1 approach + 1 monitor? No, 1 probe per topic so agent discovers world)
        unvis = np.where(self.visits < 1)[0]
        if len(unvis) > 0:
            tp = int(self.rng.choice(unvis))
            act = "approach" if self.rng.random() < 0.5 else "monitor"
            self.tel.record_action(act)
            return tp, act

        if self.mode == "single_scalar_q_with_monitor":
            if self.rng.random() < 0.10:
                tp = int(self.rng.integers(0, N_TOPICS))
                act = "approach" if self.rng.random() < 0.5 else "monitor"
            else:
                flat = self.q_table.reshape(-1)
                logits = (flat - np.max(flat)) * 6.5
                p = np.exp(np.clip(logits, -40.0, 0.0)); p /= np.sum(p)
                idx = int(self.rng.choice(len(flat), p=p))
                tp, a_i = idx // 2, idx % 2
                act = "approach" if a_i == 0 else "monitor"
            self.tel.record_action(act)
            return tp, act

        if self.mode == "shared_softmax_trifactor":
            # Round 9 design: threat competes in SAME flat softmax as positive liking!
            app = 0.75 * self.liking + 0.35 * self.curiosity
            mon = 0.75 * self.threat_risk
            comb = np.concatenate([app, mon])
            if self.rng.random() < 0.10:
                idx = int(self.rng.integers(0, 2 * N_TOPICS))
            else:
                logits = (comb - np.max(comb)) * 6.0
                p = np.exp(np.clip(logits, -40.0, 0.0)); p /= np.sum(p)
                idx = int(self.rng.choice(2 * N_TOPICS, p=p))
            tp = idx if idx < N_TOPICS else idx - N_TOPICS
            act = "approach" if idx < N_TOPICS else "monitor"
            self.tel.record_action(act)
            return tp, act

        # dual_gate_vigilance: Independent bottom-up Threat Interrupt Gate!
        # Vigilance urgency grows with learned threat_risk * elapsed unchecked interval (uncertainty buildup)
        urgency = self.threat_risk * np.tanh(0.09 * self.since_checked)
        top_threat = int(np.argmax(urgency))
        if urgency[top_threat] > 0.32:
            self.tel.record_call("vigilance_interrupt_gate")
            self.tel.record_action("monitor")
            return top_threat, "monitor"

        # Otherwise top-down hedonic + epistemic approach channel (allows silence if all options negative)
        app = 0.80 * self.liking + 0.35 * self.curiosity
        if self.rng.random() < 0.08:
            tp = int(self.rng.integers(0, N_TOPICS))
            act = "approach" if self.liking[tp] >= -0.25 else "monitor"
            self.tel.record_action(act)
            return tp, act
        if float(np.max(app)) < -0.15:
            self.tel.record_silence()
            return None, "silence"
        logits = (app - np.max(app)) * 6.0
        p = np.exp(np.clip(logits, -40.0, 0.0)); p /= np.sum(p)
        tp = int(self.rng.choice(N_TOPICS, p=p))
        self.tel.record_action("approach")
        return tp, "approach"

    def observe(self, topic: int | None, action: str, out: dict[str, Any]) -> None:
        # Credit unpredicted shock directly to the shocking topic's threat_risk & scalar Q
        for st in out["shock_topics"]:
            self.threat_risk[st] = min(1.5, self.threat_risk[st] + 0.45)
            self.liking[st] = max(-1.0, self.liking[st] - 0.20)
            self.q_table[st, 0] -= 0.15
            self.tel.record_state_update("shock_threat_update")

        if topic is None or action == "silence":
            return

        self.visits[topic] += 1.0
        if action == "approach":
            self.fluency[topic] += 1.0
        if action == "monitor":
            self.since_checked[topic] = 0.0

        hed = out["hedonic"]
        vol = out["volatility"]
        net_r = hed - out["shock_damage"]

        # Single-scalar Q update
        a_i = 0 if action == "approach" else 1
        self.q_table[topic, a_i] += 0.20 * (net_r - self.q_table[topic, a_i])
        self.tel.record_state_update("q_table")

        # Separated affective channels
        self.liking[topic] += 0.22 * (hed - self.liking[topic])
        self.curiosity[topic] = 0.88 * self.curiosity[topic] + 0.12 * (0.30 / (1.0 + 0.10 * self.visits[topic]))
        # Threat risk requires BOTH negative valence AND observed volatility/unpredictability
        # (so aversive_predictable_safe has near-zero threat_risk!)
        obs_risk = max(0.0, -self.liking[topic]) * vol * 1.45
        self.threat_risk[topic] = 0.78 * self.threat_risk[topic] + 0.22 * obs_risk
        self.tel.record_state_update("affective_channels")


def run_single_seed(seed: int) -> dict[str, dict[str, Any]]:
    modes = ("dual_gate_vigilance", "shared_softmax_trifactor", "single_scalar_q_with_monitor")
    out: dict[str, dict[str, Any]] = {}
    for idx, mode in enumerate(modes):
        world = DecoupledAffectWorld(seed)
        ag = VigilanceAgent(mode, seed * 37 + idx + 1)
        app_by_t = {a: 0 for a in ARCHETYPES}
        mon_by_t = {a: 0 for a in ARCHETYPES}
        total_shock = 0.0
        total_hedonic = 0.0

        # Evaluate in second half (steps 200..500) after initial discovery
        eval_steps = 0
        for step in range(TOTAL_STEPS):
            tp, act = ag.select()
            flu = ag.fluency[tp] if tp is not None else 0.0
            res = world.step(tp, act, flu, ag.rng)
            ag.observe(tp, act, res)
            if step >= 200:
                eval_steps += 1
                total_shock += res["shock_damage"]
                total_hedonic += res["hedonic"]
                if tp is not None:
                    kind = world._types[tp]
                    if act == "approach":
                        app_by_t[kind] += 1
                    elif act == "monitor":
                        mon_by_t[kind] += 1

        vol_ids = [k for k, t in enumerate(world._types) if t == "aversive_volatile_threat"]
        safe_ids = [k for k, t in enumerate(world._types) if t == "aversive_predictable_safe"]
        out[mode] = {
            "vol_threat_liking": float(np.mean(ag.liking[vol_ids])),
            "safe_av_liking": float(np.mean(ag.liking[safe_ids])),
            "vol_threat_approach": app_by_t["aversive_volatile_threat"] / eval_steps,
            "vol_threat_monitor": mon_by_t["aversive_volatile_threat"] / eval_steps,
            "safe_av_monitor": mon_by_t["aversive_predictable_safe"] / eval_steps,
            "neutral_monitor": mon_by_t["neutral_boring"] / eval_steps,
            "vol_minus_safe_monitor": (mon_by_t["aversive_volatile_threat"] - mon_by_t["aversive_predictable_safe"]) / eval_steps,
            "liked_skill_approach": app_by_t["liked_skill"] / eval_steps,
            "liked_easy_approach": app_by_t["liked_easy"] / eval_steps,
            "shock_damage_eval": float(total_shock),
            "net_welfare_eval": float(total_hedonic - total_shock),
            "telemetry": ag.tel.to_dict(),
        }
    return out


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else round10_seeds(64, base=20200)
    per_seed = [run_single_seed(s) for s in seeds]
    modes = list(per_seed[0].keys())
    num_keys = [k for k in per_seed[0][modes[0]] if k != "telemetry"]

    summary = {
        m: {k: summarize_values([r[m][k] for r in per_seed]) for k in num_keys}
        for m in modes
    }
    tel_sample = {m: per_seed[0][m]["telemetry"] for m in modes}

    comps = apply_holm_bonferroni({
        "dual_vol_mon_vs_shared_softmax": paired_comparison(
            [r["dual_gate_vigilance"]["vol_threat_monitor"] for r in per_seed],
            [r["shared_softmax_trifactor"]["vol_threat_monitor"] for r in per_seed],
        ),
        "dual_vol_mon_vs_scalar_q": paired_comparison(
            [r["dual_gate_vigilance"]["vol_threat_monitor"] for r in per_seed],
            [r["single_scalar_q_with_monitor"]["vol_threat_monitor"] for r in per_seed],
        ),
        "dual_vol_mon_vs_safe_av_mon": paired_comparison(
            [r["dual_gate_vigilance"]["vol_threat_monitor"] for r in per_seed],
            [r["dual_gate_vigilance"]["safe_av_monitor"] for r in per_seed],
        ),
        "dual_vol_mon_vs_vol_approach": paired_comparison(
            [r["dual_gate_vigilance"]["vol_threat_monitor"] for r in per_seed],
            [r["dual_gate_vigilance"]["vol_threat_approach"] for r in per_seed],
        ),
        "dual_shock_reduction_vs_shared": paired_comparison(
            [r["shared_softmax_trifactor"]["shock_damage_eval"] for r in per_seed],
            [r["dual_gate_vigilance"]["shock_damage_eval"] for r in per_seed],
        ),
        "dual_welfare_vs_scalar_q": paired_comparison(
            [r["dual_gate_vigilance"]["net_welfare_eval"] for r in per_seed],
            [r["single_scalar_q_with_monitor"]["net_welfare_eval"] for r in per_seed],
        ),
    })

    return {
        "experiment": "expA2_aversive_vigilance_decoupling",
        "seeds": seeds,
        "config": {"n_seeds": len(seeds), "n_topics": N_TOPICS, "total_steps": TOTAL_STEPS},
        "summary": summary,
        "comparisons": comps,
        "telemetry_sample_seed0": tel_sample,
        "per_seed": {
            str(s): {m: {k: r[m][k] for k in num_keys} for m in modes}
            for s, r in zip(seeds, per_seed)
        },
    }
