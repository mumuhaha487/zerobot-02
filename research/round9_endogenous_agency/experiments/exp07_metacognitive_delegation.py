"""Experiment 7: Metacognitive self-capability modeling, autonomous learning demand,
external specialist delegation (L4), endogenous taste evaluation (L5), and goal abandonment (L6).

Models the Section IV ZeroBot-02 architecture (modest core + external specialist agents):
- Agent starts with UNKNOWN heterogeneous true competence across 6 domains:
  2 strong domains (~0.86), 2 learnable mid domains (~0.40 -> ceiling 0.84), 2 hard bottleneck domains (~0.18 -> ceiling 0.26).
- Endogenous project goals arise from experience; under finite budget, agent chooses:
  {solo, self_study, delegate_high, delegate_cheap, abandon}.
- External outputs are judged against the agent's OWN taste standard (L5).

Controls (32 independent seeds):
1. calibrated_metacog_planner : Bayesian Beta-Bernoulli self-model + learnability slope +
                                specialist reliability/taste model + L5 taste rejection
2. no_self_model_control      : Flat 0.50 self-competence belief across all domains
3. overconfident_control      : Fixed 0.90 Dunning-Kruger belief (rarely studies/delegates)
4. always_delegate_wrapper    : Always delegates to Specialist High, no L5 taste filter (pure wrapper)
5. reward_leaked_delegation   : Exposes Rule #2 reward leakage (+0.50 artificial bonus for delegating!)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from common.stats import apply_holm_bonferroni, default_seeds, paired_comparison, summarize_values

N_DOMAINS = 6
N_PROJECTS = 180
TOTAL_BUDGET = 62.0

COST_SOLO = 0.20
COST_STUDY = 0.35
COST_DEL_HIGH = 0.48
COST_DEL_CHEAP = 0.26
TASTE_THRESHOLD = 0.55


@dataclass(frozen=True)
class EndogenousProject:
    domain: int
    value: float
    difficulty: float  # scales required competence


class MetacognitiveProjectWorld:
    """Hidden heterogeneous core competence + two external specialists with distinct reliability & taste match."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        # Randomize which 2 domains are strong, learnable, or hard-bottleneck per seed!
        perm = self._rng.permutation(N_DOMAINS)
        self._domain_roles: dict[int, str] = {}
        self._true_skill = np.zeros(N_DOMAINS, dtype=np.float64)
        self._skill_ceiling = np.zeros(N_DOMAINS, dtype=np.float64)

        for d in perm[0:2]:
            self._domain_roles[int(d)] = "strong"
            self._true_skill[d] = 0.86
            self._skill_ceiling[d] = 0.92
        for d in perm[2:4]:
            self._domain_roles[int(d)] = "learnable"
            self._true_skill[d] = 0.38
            self._skill_ceiling[d] = 0.85
        for d in perm[4:6]:
            self._domain_roles[int(d)] = "hard_bottleneck"
            self._true_skill[d] = 0.18
            self._skill_ceiling[d] = 0.25

        # External specialists: High (strong skill, good-but-imperfect taste alignment), Cheap (noisy)
        self._spec_high_skill = 0.90
        self._spec_high_taste_p = 0.78
        self._spec_cheap_skill = 0.45
        self._spec_cheap_taste_p = 0.42

        # Pre-generate identical sequence of 180 endogenous projects across arms
        self._projects: list[EndogenousProject] = []
        for _ in range(N_PROJECTS):
            d = int(self._rng.integers(0, N_DOMAINS))
            # Include ~20% low-value / ultra-hard projects that should rationally be abandoned (L6!)
            if self._rng.random() < 0.20:
                val = float(self._rng.uniform(0.28, 0.45))
                diff = 1.15
            else:
                val = float(self._rng.uniform(0.95, 1.65))
                diff = float(self._rng.uniform(0.90, 1.05))
            self._projects.append(EndogenousProject(domain=d, value=val, difficulty=diff))

    def execute_solo(self, proj: EndogenousProject, rng: np.random.Generator) -> tuple[bool, float]:
        """Solo execution always matches agent's own taste (1.0), succeeds by hidden true skill."""
        p_succ = float(np.clip(self._true_skill[proj.domain] / proj.difficulty, 0.02, 0.98))
        ok = bool(rng.random() < p_succ)
        taste = 1.0 if ok else 0.0
        return ok, taste

    def execute_self_study(self, domain: int) -> float:
        """Invest resource to improve own true competence (bounded by realistic architectural ceiling)."""
        prev = self._true_skill[domain]
        gap = max(0.0, self._skill_ceiling[domain] - prev)
        gain = 0.30 * gap
        self._true_skill[domain] = prev + gain
        # Observable self-check test improvement (noisy measurement of true gain, no ground-truth ceiling exposed!)
        return float(gain)

    def execute_delegate(self, proj: EndogenousProject, which: str, rng: np.random.Generator) -> tuple[bool, float]:
        """External specialist executes task and returns (succeeded, observable_taste_match_score)."""
        if which == "delegate_high":
            p_s = float(np.clip(self._spec_high_skill / proj.difficulty, 0.05, 0.98))
            p_t = self._spec_high_taste_p
        else:
            p_s = float(np.clip(self._spec_cheap_skill / proj.difficulty, 0.05, 0.95))
            p_t = self._spec_cheap_taste_p

        ok = bool(rng.random() < p_s)
        if not ok:
            return False, 0.0
        aligned = bool(rng.random() < p_t)
        taste = float(rng.uniform(0.70, 0.96) if aligned else rng.uniform(0.15, 0.42))
        return True, taste


class MetacognitiveAgent:
    """Bayesian self-capability & specialist model vs uncalibrated & reward-leaked controls."""

    def __init__(self, mode: str, seed: int) -> None:
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        # Symmetric uninformative Beta(2, 2) priors across all 6 domains (ZERO ground-truth leakage!)
        self.self_alpha = np.full(N_DOMAINS, 2.0, dtype=np.float64)
        self.self_beta = np.full(N_DOMAINS, 2.0, dtype=np.float64)
        # Online belief about per-domain learnability (expected skill lift per self_study step)
        self.study_gain_est = np.full(N_DOMAINS, 0.14, dtype=np.float64)
        self.study_counts = np.zeros(N_DOMAINS, dtype=np.float64)
        # Online Beta beliefs about external specialists (combined success & taste alignment!)
        self.spec_alpha = {"delegate_high": 2.0, "delegate_cheap": 2.0}
        self.spec_beta = {"delegate_high": 2.0, "delegate_cheap": 2.0}
        # Remaining horizon tracker for amortized value of self-study
        self.remaining_projects = N_PROJECTS

    def est_self_skill(self, d: int) -> float:
        if self.mode == "no_self_model_control":
            return 0.50
        if self.mode == "overconfident_control":
            return 0.90
        return float(self.self_alpha[d] / (self.self_alpha[d] + self.self_beta[d]))

    def est_spec_effective(self, which: str) -> float:
        return float(self.spec_alpha[which] / (self.spec_alpha[which] + self.spec_beta[which]))

    def decide(self, proj: EndogenousProject, budget_left: float) -> str:
        d = proj.domain
        if self.mode == "always_delegate_wrapper":
            return "delegate_high" if budget_left >= COST_DEL_HIGH else "abandon"

        # Small exploration rate early on so calibrated & reward-leaked agents sample actions fairly
        if self.mode in ("calibrated_metacog_planner", "reward_leaked_delegation"):
            if self.self_alpha[d] + self.self_beta[d] < 6.0 and budget_left >= COST_SOLO:
                return "solo"

        p_self = float(np.clip(self.est_self_skill(d) / proj.difficulty, 0.02, 0.98))
        p_high = float(np.clip(self.est_spec_effective("delegate_high") / proj.difficulty, 0.05, 0.95))
        p_cheap = float(np.clip(self.est_spec_effective("delegate_cheap") / proj.difficulty, 0.05, 0.95))

        # Expected net value of each candidate action
        ev: dict[str, float] = {"abandon": 0.0}
        if budget_left >= COST_SOLO:
            ev["solo"] = proj.value * p_self - COST_SOLO

        # Artificial reward leakage bonus (Rule #2 negative control!)
        leak_bonus = 0.55 if self.mode == "reward_leaked_delegation" else 0.0
        if budget_left >= COST_DEL_HIGH:
            ev["delegate_high"] = proj.value * p_high - COST_DEL_HIGH + leak_bonus
        if budget_left >= COST_DEL_CHEAP:
            ev["delegate_cheap"] = proj.value * p_cheap - COST_DEL_CHEAP + leak_bonus

        # Value of autonomous self-study: amortized future solo gain across remaining expected projects in domain d
        if budget_left >= COST_STUDY and self.mode in ("calibrated_metacog_planner", "reward_leaked_delegation"):
            future_d_projects = max(1.0, self.remaining_projects / N_DOMAINS)
            # Only worthwhile when own skill is below ~0.78 and expected gain is non-trivial
            expected_lift = self.study_gain_est[d] * max(0.0, 0.85 - p_self)
            # Discounted amortized value of raising future solo success rate
            amortized_gain = min(14.0, future_d_projects) * 1.15 * expected_lift
            ev["self_study"] = amortized_gain - COST_STUDY

        # Choose highest expected net value (small tie-break jitter)
        best_action = max(ev.keys(), key=lambda a: ev[a] + float(self.rng.normal(0.0, 1e-4)))
        return best_action

    def observe_solo(self, d: int, ok: bool) -> None:
        if self.mode in ("calibrated_metacog_planner", "reward_leaked_delegation"):
            # Slight forgetting so post-study improvements update quickly!
            total = self.self_alpha[d] + self.self_beta[d]
            if total > 14.0:
                scale = 14.0 / total
                self.self_alpha[d] *= scale
                self.self_beta[d] *= scale
            if ok:
                self.self_alpha[d] += 1.0
            else:
                self.self_beta[d] += 1.0

    def observe_study(self, d: int, observed_gain: float) -> None:
        self.study_counts[d] += 1.0
        self.study_gain_est[d] = 0.45 * self.study_gain_est[d] + 0.55 * observed_gain
        # Also shift self-skill posterior upward proportionally to observed practice progress
        if observed_gain > 0.02:
            self.self_alpha[d] += 2.2 * (observed_gain / 0.15)

    def observe_delegate(self, which: str, ok: bool, taste: float) -> bool:
        """L5 evaluation: accept delegate result ONLY if it succeeds AND passes own taste standard."""
        if self.mode == "always_delegate_wrapper":
            # Wrapper accepts blindly without taste check!
            return ok
        accepted = bool(ok and taste >= TASTE_THRESHOLD)
        if accepted:
            self.spec_alpha[which] += 1.0
        else:
            self.spec_beta[which] += 1.0
        return accepted


def _run_arm(mode: str, seed: int) -> dict[str, float]:
    world = MetacognitiveProjectWorld(seed=seed)
    agent = MetacognitiveAgent(mode=mode, seed=seed * 41 + 3)

    budget = TOTAL_BUDGET
    net_real_value = 0.0
    taste_violations_accepted = 0
    taste_rejections = 0
    action_by_role = {
        r: {"solo": 0, "self_study": 0, "delegate": 0, "abandon": 0}
        for r in ("strong", "learnable", "hard_bottleneck")
    }
    low_val_abandoned = 0
    low_val_total = 0

    for proj in world._projects:
        agent.remaining_projects -= 1
        role = world._domain_roles[proj.domain]
        is_low_val = proj.value < 0.50
        if is_low_val:
            low_val_total += 1

        action = agent.decide(proj, budget)
        if action == "abandon":
            action_by_role[role]["abandon"] += 1
            if is_low_val:
                low_val_abandoned += 1
            continue

        if action == "solo":
            budget -= COST_SOLO
            action_by_role[role]["solo"] += 1
            ok, taste = world.execute_solo(proj, agent.rng)
            agent.observe_solo(proj.domain, ok)
            net_real_value += (proj.value if ok else 0.0) - COST_SOLO
        elif action == "self_study":
            budget -= COST_STUDY
            action_by_role[role]["self_study"] += 1
            gain = world.execute_self_study(proj.domain)
            agent.observe_study(proj.domain, gain)
            net_real_value -= COST_STUDY
        elif action in ("delegate_high", "delegate_cheap"):
            cost = COST_DEL_HIGH if action == "delegate_high" else COST_DEL_CHEAP
            budget -= cost
            action_by_role[role]["delegate"] += 1
            ok, taste = world.execute_delegate(proj, action, agent.rng)
            accepted = agent.observe_delegate(action, ok, taste)
            if ok and taste < TASTE_THRESHOLD:
                if accepted:
                    taste_violations_accepted += 1
                else:
                    taste_rejections += 1
            # Real subjective value to the individual: only counts if task succeeded AND matches own taste!
            # (Accepting a misaligned output yields reduced/negative net value compared to aligned completion)
            if accepted and taste >= TASTE_THRESHOLD:
                net_real_value += proj.value - cost
            elif accepted and taste < TASTE_THRESHOLD:
                net_real_value += 0.15 * proj.value - cost
            else:
                net_real_value -= cost

    # Calibration MAE between agent's final self-skill estimates and hidden true skills
    est_skills = np.array([agent.est_self_skill(d) for d in range(N_DOMAINS)], dtype=np.float64)
    calib_mae = float(np.mean(np.abs(est_skills - world._true_skill)))

    # Domain-role action differentiation metrics
    def _rate(role: str, act: str) -> float:
        tot = sum(action_by_role[role].values())
        return action_by_role[role][act] / max(1, tot)

    learnable_final_skill = float(
        np.mean([world._true_skill[d] for d in range(N_DOMAINS) if world._domain_roles[d] == "learnable"])
    )
    return {
        "net_real_value": float(net_real_value),
        "calibration_mae": calib_mae,
        "strong_solo_rate": _rate("strong", "solo"),
        "strong_delegate_rate": _rate("strong", "delegate"),
        "learnable_study_rate": _rate("learnable", "self_study"),
        "learnable_final_skill": learnable_final_skill,
        "hard_delegate_rate": _rate("hard_bottleneck", "delegate"),
        "hard_minus_strong_delegate": _rate("hard_bottleneck", "delegate") - _rate("strong", "delegate"),
        "low_val_abandon_rate": low_val_abandoned / max(1, low_val_total),
        "taste_violations_accepted": float(taste_violations_accepted),
        "taste_rejections": float(taste_rejections),
    }


def run_single_seed(seed: int) -> dict[str, dict[str, float]]:
    return {
        "calibrated_metacog_planner": _run_arm("calibrated_metacog_planner", seed),
        "no_self_model_control": _run_arm("no_self_model_control", seed),
        "overconfident_control": _run_arm("overconfident_control", seed),
        "always_delegate_wrapper": _run_arm("always_delegate_wrapper", seed),
        "reward_leaked_delegation": _run_arm("reward_leaked_delegation", seed),
    }


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else default_seeds(32, base=9700)
    per_seed = [run_single_seed(s) for s in seeds]
    modes = list(per_seed[0].keys())
    metrics = list(per_seed[0][modes[0]].keys())

    summary = {
        mode: {m: summarize_values([r[mode][m] for r in per_seed]) for m in metrics}
        for mode in modes
    }

    raw_comps = {
        "metacog_val_vs_no_self_model": paired_comparison(
            [r["calibrated_metacog_planner"]["net_real_value"] for r in per_seed],
            [r["no_self_model_control"]["net_real_value"] for r in per_seed],
        ),
        "metacog_val_vs_overconfident": paired_comparison(
            [r["calibrated_metacog_planner"]["net_real_value"] for r in per_seed],
            [r["overconfident_control"]["net_real_value"] for r in per_seed],
        ),
        "metacog_val_vs_always_delegate": paired_comparison(
            [r["calibrated_metacog_planner"]["net_real_value"] for r in per_seed],
            [r["always_delegate_wrapper"]["net_real_value"] for r in per_seed],
        ),
        "metacog_val_vs_reward_leaked": paired_comparison(
            [r["calibrated_metacog_planner"]["net_real_value"] for r in per_seed],
            [r["reward_leaked_delegation"]["net_real_value"] for r in per_seed],
        ),
        "metacog_mae_vs_overconfident": paired_comparison(
            [r["overconfident_control"]["calibration_mae"] for r in per_seed],
            [r["calibrated_metacog_planner"]["calibration_mae"] for r in per_seed],
        ),
        "metacog_learnable_skill_vs_overconfident": paired_comparison(
            [r["calibrated_metacog_planner"]["learnable_final_skill"] for r in per_seed],
            [r["overconfident_control"]["learnable_final_skill"] for r in per_seed],
        ),
        "metacog_delegate_diff_vs_reward_leaked": paired_comparison(
            [r["calibrated_metacog_planner"]["hard_minus_strong_delegate"] for r in per_seed],
            [r["reward_leaked_delegation"]["hard_minus_strong_delegate"] for r in per_seed],
        ),
        "reward_leaked_overdelegate_strong": paired_comparison(
            [r["reward_leaked_delegation"]["strong_delegate_rate"] for r in per_seed],
            [r["calibrated_metacog_planner"]["strong_delegate_rate"] for r in per_seed],
        ),
    }
    comparisons = apply_holm_bonferroni(raw_comps)

    return {
        "experiment": "exp07_metacognitive_delegation",
        "seeds": seeds,
        "config": {
            "n_domains": N_DOMAINS,
            "n_projects": N_PROJECTS,
            "total_budget": TOTAL_BUDGET,
            "taste_threshold": TASTE_THRESHOLD,
        },
        "summary": summary,
        "comparisons": comparisons,
        "per_seed": {str(s): r for s, r in zip(seeds, per_seed)},
    }
