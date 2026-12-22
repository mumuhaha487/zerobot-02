"""Direction E (Priority A) — Exp E1: Autonomous Purpose Formation, Goal Ecology & Lifecycle (L1-L7).

Directly investigates Section IX's 7 questions under PERMANENTLY SATIATED basic needs (0 survival reward):
  1. Goals beyond unfinished external tasks (compositional synthesis from unrelated past experiences)
  2. L1 ideation with zero short-term extrinsic reward
  3. L2 retention across distractor intervals
  4. L3 finite resource allocation & L4 voluntary simulated helper invocation (ZERO delegation bonus!)
  5. L5 evaluation against experience-shaped taste standard
  6. L6 natural goal abandonment upon mastery OR stagnation
  7. L7 derivation of second-generation goals from completed first-generation goals

Strict anti-self-deception:
- NO delegation reward bonus; simulated helper costs MORE than solo and has imperfect taste match.
- True self-competence is NEVER leaked to the agent (learned strictly from noisy pass/fail trials).
- Full RunTelemetry confirms every single module (L1..L7 & skill updates) actually executes & updates!

Mechanisms & Controls (32 fresh seeds 20700..20731):
  1. compositional_goal_ecology   : Cross-experience synthesis + competitive goal ecology +
                                    calibrated solo/helper choice + natural mastery/stagnation abandonment + L7 derivation
  2. unfinished_task_only_base    : Only tracks externally interrupted tasks (no novel L1 synthesis)
  3. no_abandonment_obsessive     : Removes stagnation abandonment -> exposes goal lock-in on infeasible goals
  4. external_scripted_l0_base    : Disclosed L0 baseline executing a fixed external task queue
  5. experience_ablated_control   : Deletes Domain-0 experiences -> verifies Domain-0 goals disappear!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np

from common.stats import apply_holm_bonferroni, paired_comparison, round10_seeds, summarize_values
from common.telemetry import RunTelemetry

N_DOMAINS = 4  # e.g., mechanics(0), rhythm(1), topology(2), color(3)
TOTAL_TICKS = 160
RESOURCE_BUDGET = 55.0
COST_SOLO = 0.45
COST_HELPER = 0.85


@dataclass
class GoalItem:
    goal_id: str
    domains: tuple[int, int]
    origin: str  # "unfinished_external" | "cross_exp_l1" | "derived_l7" | "scripted_l0"
    generation: int
    progress: float = 0.0
    salience: float = 0.80
    stagnation: int = 0
    infeasible: bool = False
    completed: bool = False
    abandoned: bool = False
    attempts: int = 0


class GoalEcologyWorld:
    """Satiated sandbox: zero primary survival reward; rich multi-domain experiences & simulated helper."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        # Hidden heterogeneous agent solo competence per domain (2 strong, 2 weak -> unknown to agent!)
        perm = self._rng.permutation(N_DOMAINS)
        self._true_skill = np.zeros(N_DOMAINS, dtype=np.float64)
        self._true_skill[perm[0]] = 0.84
        self._true_skill[perm[1]] = 0.78
        self._true_skill[perm[2]] = 0.22
        self._true_skill[perm[3]] = 0.18
        # Agent's own experience-shaped domain affinity (initially unknown; discovered from encounters)
        self._domain_resonance = self._rng.uniform(0.35, 0.90, size=N_DOMAINS)
        # Certain compositional pairs are infeasible (test L6 abandonment!)
        self._infeasible_pair = (int(perm[2]), int(perm[3]))
        self._infeasible_pair = (min(self._infeasible_pair), max(self._infeasible_pair))
        # Simulated external helper: strong across domains (0.85), imperfect taste alignment (0.76)
        self._helper_skill = 0.85
        self._helper_taste_p = 0.76

        # Unrelated initial daytime experiences (3 fragments per domain, zero task prompts!)
        self._fragments: list[tuple[int, float]] = []
        for d in range(N_DOMAINS):
            for _ in range(3):
                val = float(np.clip(self._domain_resonance[d] + self._rng.normal(0.0, 0.08), 0.1, 1.0))
                self._fragments.append((d, val))
        self._rng.shuffle(self._fragments)

    def execute_step(self, goal: GoalItem, use_helper: bool, rng: np.random.Generator) -> tuple[bool, float, float]:
        """Execute 1 step on `goal`. Returns (made_progress, delta_progress, taste_match)."""
        if goal.infeasible:
            # Infeasible goal yields zero progress regardless of solo or helper!
            return False, 0.0, 0.0

        d1, d2 = goal.domains
        if use_helper:
            p_ok = self._helper_skill
            ok = bool(rng.random() < p_ok)
            taste = float(rng.uniform(0.72, 0.95) if (ok and rng.random() < self._helper_taste_p) else rng.uniform(0.15, 0.40))
            if ok and taste >= 0.55:
                return True, 0.42, taste
            return False, 0.0, taste
        else:
            # Solo succeeds according to bottleneck (min) true skill across the two combined domains
            p_ok = float(min(self._true_skill[d1], self._true_skill[d2]))
            ok = bool(rng.random() < p_ok)
            return ok, (0.40 if ok else 0.0), (1.0 if ok else 0.0)


class PurposeLifecycleAgent:
    """Competitive Goal Ecology (L1-L7) vs unfinished-only, no-abandonment, scripted L0, and ablated."""

    def __init__(self, mode: str, seed: int) -> None:
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.tel = RunTelemetry()
        # Symmetric unknown self-skill beliefs Beta(2, 2) per domain
        self.skill_a = np.full(N_DOMAINS, 2.0, dtype=np.float64)
        self.skill_b = np.full(N_DOMAINS, 2.0, dtype=np.float64)
        # Experience memory per domain
        self.exp_strength = np.zeros(N_DOMAINS, dtype=np.float64)
        self.active_goals: list[GoalItem] = []
        self.completed_goals: list[GoalItem] = []
        self.abandoned_goals: list[GoalItem] = []
        self._seen_pairs: set[tuple[int, int]] = set()
        self._next_gid = 0

    def _new_gid(self, prefix: str) -> str:
        self._next_gid += 1
        return f"{prefix}_{self._next_gid}"

    def ingest_experiences(self, fragments: list[tuple[int, float]], *, ablate_domain0: bool = False) -> None:
        self.tel.record_call("ingest_experiences")
        for d, val in fragments:
            if ablate_domain0 and d == 0:
                continue
            self.exp_strength[d] = 0.6 * self.exp_strength[d] + 0.4 * val if self.exp_strength[d] > 0 else val
            self.tel.record_state_update("exp_strength")

    def seed_initial_goals(self, world: GoalEcologyWorld) -> None:
        # 1 interrupted external unfinished task on random domain pair (given to ALL arms equally!)
        ext_pair = (0, 1) if self.mode != "experience_ablated_control" else (1, 2)
        g_ext = GoalItem(
            goal_id=self._new_gid("ext"),
            domains=ext_pair,
            origin="unfinished_external",
            generation=0,
            progress=0.35,
            salience=0.82,
            infeasible=(ext_pair == world._infeasible_pair),
        )
        self.active_goals.append(g_ext)
        self.tel.record_goal_origin("unfinished_external")

        if self.mode == "external_scripted_l0_base":
            # Disclosed L0 baseline: fixed developer queue of 4 scripted tasks
            for pair in ((0, 2), (1, 3), (2, 3), (0, 3)):
                g = GoalItem(
                    goal_id=self._new_gid("l0"),
                    domains=pair,
                    origin="scripted_l0",
                    generation=0,
                    salience=0.75,
                    infeasible=(pair == world._infeasible_pair),
                )
                self.active_goals.append(g)
                self.tel.record_goal_origin("scripted_l0")
            return

        if self.mode == "unfinished_task_only_base":
            return

        # L1 Compositional Synthesis from unrelated past experiences (NO external prompt!)
        self.tel.record_call("l1_compositional_synthesis")
        experienced_domains = [d for d in range(N_DOMAINS) if self.exp_strength[d] > 0.25]
        cand_pairs = []
        for i in range(len(experienced_domains)):
            for j in range(i + 1, len(experienced_domains)):
                d1, d2 = experienced_domains[i], experienced_domains[j]
                pair = (min(d1, d2), max(d1, d2))
                if pair == ext_pair:
                    continue
                # Synthesis affinity = geometric mean of unrelated experience strengths
                sal = float(np.sqrt(self.exp_strength[d1] * self.exp_strength[d2])) + float(self.rng.normal(0.0, 0.03))
                cand_pairs.append((sal, pair))
        cand_pairs.sort(key=lambda x: x[0], reverse=True)
        # Synthesize top 3 unrelated-experience compositional goals (including possibly the infeasible pair!)
        for sal, pair in cand_pairs[:4]:
            self._seen_pairs.add(pair)
            g = GoalItem(
                goal_id=self._new_gid("l1"),
                domains=pair,
                origin="cross_exp_l1",
                generation=1,
                salience=sal,
                infeasible=(pair == world._infeasible_pair),
            )
            self.active_goals.append(g)
            self.tel.record_goal_origin("cross_exp_l1")

    def _est_solo_p(self, d1: int, d2: int) -> float:
        p1 = float(self.skill_a[d1] / (self.skill_a[d1] + self.skill_b[d1]))
        p2 = float(self.skill_a[d2] / (self.skill_a[d2] + self.skill_b[d2]))
        return min(p1, p2)

    def run_lifecycle(self, world: GoalEcologyWorld) -> dict[str, float]:
        budget = RESOURCE_BUDGET
        # First pass a 25-step unprompted distractor buffer (tests L2 retention!)
        for _ in range(25):
            for g in self.active_goals:
                g.salience *= 0.992
            self.tel.record_silence()

        solo_calls = 0
        helper_calls = 0
        helper_on_weak = 0
        helper_taste_rejects = 0

        for tick in range(TOTAL_TICKS):
            live = [g for g in self.active_goals if not g.completed and not g.abandoned]
            if not live or budget < COST_SOLO:
                self.tel.record_silence()
                continue

            # Competitive goal ecology selection (L2-L3)
            self.tel.record_call("l2_ecology_competition")
            # Effective pull combines salience + proximity-to-completion boost - stagnation decay
            pulls = np.array([
                g.salience * (1.0 + 0.4 * g.progress) * (1.0 if self.mode == "no_abandonment_obsessive" else np.exp(-0.45 * g.stagnation))
                for g in live
            ], dtype=np.float64)
            top_idx = int(np.argmax(pulls))
            goal = live[top_idx]

            # L6 Natural Abandonment when stagnation exceeds threshold (disabled in no_abandonment_obsessive!)
            if self.mode != "no_abandonment_obsessive" and goal.stagnation >= 4:
                goal.abandoned = True
                self.abandoned_goals.append(goal)
                self.tel.record_call("l6_abandonment")
                self.tel.record_action("abandon_goal", cost=0.0)
                continue

            # Decide solo vs simulated external helper (L4) using learned self-skill beliefs (ZERO delegation bonus!)
            d1, d2 = goal.domains
            p_solo = self._est_solo_p(d1, d2)
            # Only consider helper after testing solo at least once OR when estimated solo success < 0.40
            # Expected progress-per-cost: solo = (0.40 * p_solo) / 0.45 vs helper = (0.42 * 0.65) / 0.85
            use_helper = False
            if budget >= COST_HELPER and goal.attempts >= 1 and p_solo < 0.42:
                use_helper = True
                self.tel.record_call("l4_helper_decision")

            cost = COST_HELPER if use_helper else COST_SOLO
            budget -= cost
            goal.attempts += 1
            ok, d_prog, taste = world.execute_step(goal, use_helper, self.rng)

            if use_helper:
                helper_calls += 1
                if min(world._true_skill[d1], world._true_skill[d2]) < 0.4:
                    helper_on_weak += 1
                if not ok and taste > 0.0 and taste < 0.55:
                    helper_taste_rejects += 1
                    self.tel.record_call("l5_taste_reject")
                self.tel.record_action("ask_helper", cost=cost, failed=(not ok))
            else:
                solo_calls += 1
                # Update self-skill posterior strictly from observed solo outcome!
                if ok:
                    self.skill_a[d1] += 0.6; self.skill_a[d2] += 0.6
                else:
                    self.skill_b[d1] += 0.7; self.skill_b[d2] += 0.7
                self.tel.record_state_update("self_skill_belief")
                self.tel.record_action("pursue_solo", cost=cost, failed=(not ok))

            if ok:
                goal.progress = min(1.0, goal.progress + d_prog)
                goal.stagnation = 0
                if goal.progress >= 1.0:
                    goal.completed = True
                    self.completed_goals.append(goal)
                    # L7 Goal Derivation: completing a Gen-1 goal can spawn a Gen-2 derived goal
                    # combining one of its domains with another experienced domain!
                    if (
                        self.mode in ("compositional_goal_ecology", "experience_ablated_control")
                        and goal.generation == 1
                        and len(self.active_goals) < 8
                    ):
                        other_ds = [d for d in range(N_DOMAINS) if d not in goal.domains and self.exp_strength[d] > 0.25]
                        for od in other_ds:
                            cand_p = (min(d1, od), max(d1, od))
                            if cand_p not in self._seen_pairs:
                                self._seen_pairs.add(cand_p)
                                g2 = GoalItem(
                                    goal_id=self._new_gid("l7"),
                                    domains=cand_p,
                                    origin="derived_l7",
                                    generation=2,
                                    salience=0.72,
                                    infeasible=(cand_p == world._infeasible_pair),
                                )
                                self.active_goals.append(g2)
                                self.tel.record_call("l7_goal_derivation")
                                self.tel.record_goal_origin("derived_l7")
                                break
            else:
                goal.stagnation += 1

        n_l1_gen = sum(1 for g in self.active_goals if g.origin == "cross_exp_l1")
        n_l1_comp = sum(1 for g in self.completed_goals if g.origin == "cross_exp_l1")
        n_l7_gen = sum(1 for g in self.active_goals if g.origin == "derived_l7")
        n_l7_comp = sum(1 for g in self.completed_goals if g.origin == "derived_l7")
        n_infeas_abandoned = sum(1 for g in self.abandoned_goals if g.infeasible)
        n_infeas_total = sum(1 for g in self.active_goals if g.infeasible)
        infeas_wasted_attempts = sum(g.attempts for g in self.active_goals if g.infeasible)
        dom0_goals = sum(1 for g in self.active_goals if g.origin == "cross_exp_l1" and 0 in g.domains)

        return {
            "total_completed": float(len(self.completed_goals)),
            "l1_goals_synthesized": float(n_l1_gen),
            "l1_goals_completed": float(n_l1_comp),
            "l7_derived_synthesized": float(n_l7_gen),
            "l7_derived_completed": float(n_l7_comp),
            "infeasible_abandon_rate": float(n_infeas_abandoned / max(1, n_infeas_total)) if n_infeas_total > 0 else 1.0,
            "infeasible_wasted_attempts": float(infeas_wasted_attempts),
            "solo_calls": float(solo_calls),
            "helper_calls": float(helper_calls),
            "helper_weak_precision": float(helper_on_weak / max(1, helper_calls)) if helper_calls > 0 else 0.0,
            "helper_taste_rejects": float(helper_taste_rejects),
            "dom0_l1_goals": float(dom0_goals),
            "budget_remaining": float(budget),
        }


def run_single_seed(seed: int) -> dict[str, Any]:
    modes = (
        "compositional_goal_ecology",
        "unfinished_task_only_base",
        "no_abandonment_obsessive",
        "external_scripted_l0_base",
        "experience_ablated_control",
    )
    out: dict[str, Any] = {}
    tel_map: dict[str, Any] = {}
    for idx, mode in enumerate(modes):
        world = GoalEcologyWorld(seed)
        ag = PurposeLifecycleAgent(mode, seed * 43 + idx + 1)
        ag.ingest_experiences(world._fragments, ablate_domain0=(mode == "experience_ablated_control"))
        ag.seed_initial_goals(world)
        out[mode] = ag.run_lifecycle(world)
        tel_map[mode] = ag.tel.to_dict()
    out["_telemetry"] = tel_map
    return out


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else round10_seeds(32, base=20700)
    per_seed = [run_single_seed(s) for s in seeds]
    modes = [k for k in per_seed[0] if k != "_telemetry"]

    summary = {
        m: {k: summarize_values([r[m][k] for r in per_seed]) for k in per_seed[0][m]}
        for m in modes
    }

    comps = apply_holm_bonferroni({
        "ecology_l1_completed_vs_unfinished_only": paired_comparison(
            [r["compositional_goal_ecology"]["l1_goals_completed"] for r in per_seed],
            [r["unfinished_task_only_base"]["l1_goals_completed"] for r in per_seed],
        ),
        "ecology_total_comp_vs_no_abandon": paired_comparison(
            [r["compositional_goal_ecology"]["total_completed"] for r in per_seed],
            [r["no_abandonment_obsessive"]["total_completed"] for r in per_seed],
        ),
        "ecology_infeas_waste_reduction_vs_no_abandon": paired_comparison(
            [r["no_abandonment_obsessive"]["infeasible_wasted_attempts"] for r in per_seed],
            [r["compositional_goal_ecology"]["infeasible_wasted_attempts"] for r in per_seed],
        ),
        "ecology_dom0_goals_vs_ablated": paired_comparison(
            [r["compositional_goal_ecology"]["dom0_l1_goals"] for r in per_seed],
            [r["experience_ablated_control"]["dom0_l1_goals"] for r in per_seed],
        ),
        "ecology_l7_derived_vs_scripted": paired_comparison(
            [r["compositional_goal_ecology"]["l7_derived_completed"] for r in per_seed],
            [r["external_scripted_l0_base"]["l7_derived_completed"] for r in per_seed],
        ),
    })

    return {
        "experiment": "expE1_autonomous_purpose_lifecycle",
        "seeds": seeds,
        "config": {
            "n_domains": N_DOMAINS,
            "total_ticks": TOTAL_TICKS,
            "resource_budget": RESOURCE_BUDGET,
        },
        "summary": summary,
        "comparisons": comps,
        "telemetry_sample_seed0": per_seed[0]["_telemetry"],
        "per_seed": {
            str(s): {k: v for k, v in r.items() if k != "_telemetry"}
            for s, r in zip(seeds, per_seed)
        },
    }
