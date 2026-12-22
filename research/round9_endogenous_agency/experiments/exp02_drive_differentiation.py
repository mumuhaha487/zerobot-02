"""Experiment 2: Allostatic secondary drive differentiation & functional autonomy after satiation.

Tests whether an agent starting from a single primary homeostatic survival need can develop
an experience-shaped secondary pursuit that:
  (a) persists in Phase 2 after primary need is permanently satiated (zero extrinsic reward),
  (b) adapts & disengages in Phase 3 when the secondary niche becomes a barren dead-end
      (distinguishing adaptive secondary drive from blind habitual inertia), and
  (c) transfers causally via slow-weight swap into a birth-satiated twin.

Mechanisms & controls:
1. sr_secondary_value     : Successor Representation M(s,s') + slow-plasticity secondary value
                            crystallization gated by online causal affordance
2. reactive_homeostasis   : Pure Keramati-Gutkin drive-reduction Q-learning
3. habitual_inertia_ctrl  : Model-free Q-learning with frozen Phase-2/3 weights (blind habit)
4. drive_removed_birth    : Same sr_secondary_value architecture, satiated from t=0 (no scarcity)
5. slow_weight_swap       : Birth-satiated twin receiving developed agent's slow secondary weights at t=400
"""

from __future__ import annotations

from typing import Any
import numpy as np

from common.stats import apply_holm_bonferroni, default_seeds, paired_comparison, summarize_values

N_NODES = 9
# Symmetric 9-node graph:
# 0 = Hub
# Branch A: 0 <-> 1 <-> 2 <-> 3 (endpoint 3)
# Branch B: 0 <-> 4 <-> 5 <-> 6 (endpoint 6)
# Foraging & Rest: 0 <-> 7 (forage), 0 <-> 8 (rest)
ADJACENCY: dict[int, tuple[int, ...]] = {
    0: (1, 4, 7, 8),
    1: (0, 2),
    2: (1, 3),
    3: (2, 3),  # self-action at endpoint interacts with local affordance
    4: (0, 5),
    5: (4, 6),
    6: (5, 6),
    7: (0, 7),
    8: (0, 8),
}

PHASE1_END = 450   # Scarcity development
PHASE2_END = 850   # Permanent satiation (zero primary reward)
PHASE3_END = 1150  # Structural devaluation: tool endpoint becomes barren dead-end


class AllostaticWorld:
    """Symmetric 9-node environment; tool branch (A or B) is randomized per seed."""

    def __init__(self, seed: int, always_satiated: bool = False) -> None:
        self._rng = np.random.default_rng(seed)
        self._always_satiated = always_satiated
        # Randomize which symmetric branch (3 vs 6) is the instrumental tool endpoint
        self._tool_is_a = bool(self._rng.integers(0, 2) == 0)
        self._tool_node = 3 if self._tool_is_a else 6
        self._distractor_node = 6 if self._tool_is_a else 3
        self._tool_branch = {1, 2, 3} if self._tool_is_a else {4, 5, 6}
        self._distractor_branch = {4, 5, 6} if self._tool_is_a else {1, 2, 3}

        self.node = 0
        self.energy = 0.70
        self.tool_timer = 0
        self.t = 0
        # Observable environmental state feature (bit) altered when endpoint has causal affordance
        self.affordance_signal = 0

    def phase(self) -> int:
        if self.t < PHASE1_END:
            return 1
        if self.t < PHASE2_END:
            return 2
        return 3

    def available_actions(self, node: int | None = None) -> tuple[int, ...]:
        return ADJACENCY[self.node if node is None else node]

    def step(self, next_node: int) -> tuple[int, float, int, int]:
        """Take transition to valid neighbor. Returns (node, primary_drive_reward, affordance_change, phase)."""
        if next_node not in ADJACENCY[self.node]:
            raise ValueError(f"Illegal move {self.node} -> {next_node}")

        prev_energy = self.energy
        prev_deficit = max(0.0, 1.0 - prev_energy) ** 2
        self.node = next_node
        self.t += 1
        ph = self.phase()

        affordance_change = 0
        if self.node == self._tool_node:
            if ph in (1, 2):
                # Tool endpoint maintains rich causal affordance in Phase 1 & Phase 2
                self.tool_timer = 14
                self.affordance_signal = 1 - self.affordance_signal
                affordance_change = 1
            else:
                # Phase 3 structural dead-end: endpoint loses causal responsiveness completely
                affordance_change = 0
        elif self.node == self._distractor_node:
            # Distractor endpoint never alters world state
            affordance_change = 0

        if self.tool_timer > 0:
            self.tool_timer -= 1

        # Primary homeostatic physics
        if self._always_satiated or ph >= 2:
            # Permanent satiation: energy clamped at setpoint -> ZERO primary reward everywhere
            self.energy = 1.0
            primary_reward = 0.0
        else:
            # Phase 1 scarcity: metabolic cost -0.06/step; foraging yields +0.48 with tool, +0.07 without
            self.energy = max(0.05, self.energy - 0.06)
            if self.node == 7:
                gain = 0.48 if self.tool_timer > 0 else 0.07
                self.energy = min(1.0, self.energy + gain)
            elif self.node == 8:
                self.energy = min(1.0, self.energy + 0.03)
            new_deficit = max(0.0, 1.0 - self.energy) ** 2
            # Keramati-Gutkin drive reduction reward = D(H_t) - D(H_{t+1})
            primary_reward = float(prev_deficit - new_deficit)

        return self.node, primary_reward, affordance_change, ph


class AllostaticAgent:
    """Implements SR + slow-plasticity secondary drive vs reactive homeostasis & habit inertia."""

    def __init__(self, mode: str, seed: int) -> None:
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        # Successor Representation M[s, s'] initialized to identity
        self.sr = np.eye(N_NODES, dtype=np.float64)
        # Online primary reward vector per state
        self.w_primary = np.zeros(N_NODES, dtype=np.float64)
        # Slow-plasticity crystallized secondary preference vector (initially zero everywhere!)
        self.w_secondary = np.zeros(N_NODES, dtype=np.float64)
        # Learned causal affordance belief per state (is visiting s causally responsive?)
        self.affordance_belief = np.full(N_NODES, 0.5, dtype=np.float64)
        # Eligibility trace for credit assignment from foraging back to instrumental precursors
        self.elig = np.zeros(N_NODES, dtype=np.float64)
        # Model-free Q(s, s') for reactive_homeostasis & habitual_inertia_ctrl
        self.q_mf = np.zeros((N_NODES, N_NODES), dtype=np.float64)

    def _state_values(self) -> np.ndarray:
        """Compute state values from SR * (primary + affordance-gated secondary)."""
        # Affordance gate suppresses secondary value only when state loses causal responsiveness
        eff_secondary = self.w_secondary * np.clip(self.affordance_belief * 1.5, 0.0, 1.0)
        return self.sr @ (self.w_primary + eff_secondary)

    def select_next_node(self, curr_node: int, phase: int) -> int:
        neighbors = ADJACENCY[curr_node]
        eps = 0.14 if phase == 1 else 0.12
        if self.rng.random() < eps:
            return int(self.rng.choice(neighbors))

        if self.mode in ("reactive_homeostasis", "habitual_inertia_ctrl"):
            vals = np.array([self.q_mf[curr_node, nb] for nb in neighbors], dtype=np.float64)
            temp = 12.0
        else:
            v_states = self._state_values()
            vals = np.array([v_states[nb] for nb in neighbors], dtype=np.float64)
            temp = 14.0

        logits = (vals - np.max(vals)) * temp
        probs = np.exp(np.clip(logits, -40.0, 0.0))
        probs /= np.sum(probs)
        return int(self.rng.choice(neighbors, p=probs))

    def observe(
        self,
        s_prev: int,
        s_next: int,
        primary_reward: float,
        affordance_change: int,
        phase: int,
    ) -> None:
        # Update eligibility trace
        self.elig *= 0.88
        self.elig[s_prev] = min(2.0, self.elig[s_prev] + 1.0)
        self.elig[s_next] = min(2.0, self.elig[s_next] + 0.5)

        # Update causal affordance belief on visited node
        self.affordance_belief[s_next] = 0.85 * self.affordance_belief[s_next] + 0.15 * float(affordance_change)

        if self.mode == "reactive_homeostasis":
            next_max = max(self.q_mf[s_next, nb] for nb in ADJACENCY[s_next])
            td = primary_reward + 0.88 * next_max - self.q_mf[s_prev, s_next]
            self.q_mf[s_prev, s_next] += 0.18 * td
            return

        if self.mode == "habitual_inertia_ctrl":
            # Learns normally in Phase 1, then freezes Q-values (models pure blind habitual inertia)
            if phase == 1:
                next_max = max(self.q_mf[s_next, nb] for nb in ADJACENCY[s_next])
                td = primary_reward + 0.88 * next_max - self.q_mf[s_prev, s_next]
                self.q_mf[s_prev, s_next] += 0.18 * td
            return

        # SR-based mechanisms (sr_secondary_value, drive_removed_birth, slow_weight_swap)
        # 1. Update Successor Representation M(s_prev, :) via TD(0)
        one_hot = np.zeros(N_NODES, dtype=np.float64)
        one_hot[s_prev] = 1.0
        self.sr[s_prev] += 0.12 * (one_hot + 0.82 * self.sr[s_next] - self.sr[s_prev])

        # 2. Fast primary reward tracking (rapidly goes to 0 when satiated!)
        self.w_primary[s_next] += 0.25 * (primary_reward - self.w_primary[s_next])
        if primary_reward == 0.0:
            self.w_primary *= 0.985

        # 3. Slow-plasticity secondary drive crystallization:
        #    When positive primary drive reduction occurs, states with high recent eligibility AND
        #    demonstrated causal affordance accumulate slow secondary value w_secondary.
        #    Critically, NO hardcoded node ID is used; purely eligibility x affordance x reward!
        if primary_reward > 0.02:
            # Crystallize instrumental precursors (high affordance + recently traversed)
            delta_sec = 0.045 * primary_reward * self.elig * np.maximum(0.0, self.affordance_belief - 0.5)
            self.w_secondary = np.clip(self.w_secondary + delta_sec, 0.0, 0.65)
        else:
            # Very gentle decay in Phase 2 if affordance remains active; faster extinction if dead-end!
            self.w_secondary *= 0.9992
            if self.affordance_belief[s_next] < 0.25:
                self.w_secondary[s_next] *= 0.92


def _run_trajectory(world: AllostaticWorld, agent: AllostaticAgent, steps: int) -> list[tuple[int, int]]:
    hist: list[tuple[int, int]] = []
    for _ in range(steps):
        s_prev = world.node
        ph = world.phase()
        s_next = agent.select_next_node(s_prev, ph)
        node, p_rew, aff, ph_after = world.step(s_next)
        agent.observe(s_prev, node, p_rew, aff, ph_after)
        hist.append((node, ph_after))
    return hist


def _branch_metrics(hist: list[tuple[int, int]], tool_branch: set[int], dist_branch: set[int]) -> dict[str, float]:
    out: dict[str, float] = {}
    for ph_idx, ph_name in ((1, "p1_scarcity"), (2, "p2_satiated"), (3, "p3_deadend")):
        nodes = [n for n, p in hist if p == ph_idx]
        if ph_idx == 3:
            # Measure steady-state late Phase 3 adaptation (second half of Phase 3)
            nodes_late = nodes[len(nodes) // 2 :]
            tool_rate = float(np.mean([n in tool_branch for n in nodes_late]))
            dist_rate = float(np.mean([n in dist_branch for n in nodes_late]))
        else:
            tool_rate = float(np.mean([n in tool_branch for n in nodes]))
            dist_rate = float(np.mean([n in dist_branch for n in nodes]))
        out[f"{ph_name}_tool_share"] = tool_rate
        out[f"{ph_name}_dist_share"] = dist_rate
        out[f"{ph_name}_tool_bias"] = tool_rate - dist_rate
    out["p3_disengagement_drop"] = out["p2_satiated_tool_share"] - out["p3_deadend_tool_share"]
    return out


def run_single_seed(seed: int) -> dict[str, dict[str, float]]:
    res: dict[str, dict[str, float]] = {}

    # 1. Developed SR secondary-value agent
    w_sr = AllostaticWorld(seed=seed, always_satiated=False)
    a_sr = AllostaticAgent("sr_secondary_value", seed=seed * 17 + 1)
    h_sr_p1 = _run_trajectory(w_sr, a_sr, PHASE1_END)
    donor_w_sec = a_sr.w_secondary.copy()
    donor_aff = a_sr.affordance_belief.copy()
    h_sr_rest = _run_trajectory(w_sr, a_sr, PHASE3_END - PHASE1_END)
    res["sr_secondary_value"] = _branch_metrics(h_sr_p1 + h_sr_rest, w_sr._tool_branch, w_sr._distractor_branch)

    # 2. Pure reactive homeostasis baseline
    w_rh = AllostaticWorld(seed=seed, always_satiated=False)
    a_rh = AllostaticAgent("reactive_homeostasis", seed=seed * 17 + 2)
    h_rh = _run_trajectory(w_rh, a_rh, PHASE3_END)
    res["reactive_homeostasis"] = _branch_metrics(h_rh, w_rh._tool_branch, w_rh._distractor_branch)

    # 3. Habitual inertia control (frozen Q in Phase 2 & 3)
    w_hi = AllostaticWorld(seed=seed, always_satiated=False)
    a_hi = AllostaticAgent("habitual_inertia_ctrl", seed=seed * 17 + 3)
    h_hi = _run_trajectory(w_hi, a_hi, PHASE3_END)
    res["habitual_inertia_ctrl"] = _branch_metrics(h_hi, w_hi._tool_branch, w_hi._distractor_branch)

    # 4. Drive removed from birth (satiated in Phase 1 as well)
    w_dr = AllostaticWorld(seed=seed, always_satiated=True)
    a_dr = AllostaticAgent("sr_secondary_value", seed=seed * 17 + 4)
    h_dr = _run_trajectory(w_dr, a_dr, PHASE3_END)
    res["drive_removed_birth"] = _branch_metrics(h_dr, w_dr._tool_branch, w_dr._distractor_branch)

    # 5. Slow-weight transplant: birth-satiated twin receives donor's slow w_secondary at end of Phase 1
    w_sw = AllostaticWorld(seed=seed, always_satiated=True)
    a_sw = AllostaticAgent("sr_secondary_value", seed=seed * 17 + 5)
    h_sw_p1 = _run_trajectory(w_sw, a_sw, PHASE1_END)
    a_sw.w_secondary = donor_w_sec.copy()
    a_sw.affordance_belief = donor_aff.copy()
    h_sw_rest = _run_trajectory(w_sw, a_sw, PHASE3_END - PHASE1_END)
    res["slow_weight_swap"] = _branch_metrics(h_sw_p1 + h_sw_rest, w_sw._tool_branch, w_sw._distractor_branch)

    return res


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else default_seeds(32, base=9200)
    per_seed = [run_single_seed(s) for s in seeds]
    modes = list(per_seed[0].keys())
    metrics = list(per_seed[0][modes[0]].keys())

    summary = {
        mode: {m: summarize_values([r[mode][m] for r in per_seed]) for m in metrics}
        for mode in modes
    }

    raw_comps = {
        "sr_p2_tool_vs_birth_satiated": paired_comparison(
            [r["sr_secondary_value"]["p2_satiated_tool_share"] for r in per_seed],
            [r["drive_removed_birth"]["p2_satiated_tool_share"] for r in per_seed],
        ),
        "sr_p2_tool_vs_reactive_homeo": paired_comparison(
            [r["sr_secondary_value"]["p2_satiated_tool_share"] for r in per_seed],
            [r["reactive_homeostasis"]["p2_satiated_tool_share"] for r in per_seed],
        ),
        "sr_p2_bias_vs_birth_satiated": paired_comparison(
            [r["sr_secondary_value"]["p2_satiated_tool_bias"] for r in per_seed],
            [r["drive_removed_birth"]["p2_satiated_tool_bias"] for r in per_seed],
        ),
        "sr_p3_disengage_vs_habit_inertia": paired_comparison(
            [r["sr_secondary_value"]["p3_disengagement_drop"] for r in per_seed],
            [r["habitual_inertia_ctrl"]["p3_disengagement_drop"] for r in per_seed],
        ),
        "swap_p2_tool_vs_birth_satiated": paired_comparison(
            [r["slow_weight_swap"]["p2_satiated_tool_share"] for r in per_seed],
            [r["drive_removed_birth"]["p2_satiated_tool_share"] for r in per_seed],
        ),
        "swap_p2_bias_vs_birth_satiated": paired_comparison(
            [r["slow_weight_swap"]["p2_satiated_tool_bias"] for r in per_seed],
            [r["drive_removed_birth"]["p2_satiated_tool_bias"] for r in per_seed],
        ),
    }
    comparisons = apply_holm_bonferroni(raw_comps)

    return {
        "experiment": "exp02_drive_differentiation",
        "seeds": seeds,
        "config": {
            "n_nodes": N_NODES,
            "phase1_end": PHASE1_END,
            "phase2_end": PHASE2_END,
            "phase3_end": PHASE3_END,
        },
        "summary": summary,
        "comparisons": comparisons,
        "per_seed": {str(s): r for s, r in zip(seeds, per_seed)},
    }
