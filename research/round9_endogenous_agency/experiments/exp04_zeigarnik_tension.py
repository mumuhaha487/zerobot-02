"""Experiment 4: Unfinished events, prediction conflict, and autonomous re-engagement (Zeigarnik + Habituation).

Tests L1 -> L2 -> L3 -> L6:
- Do interrupted/unfinished events (Type B) and prediction conflicts (Type C) spontaneously attract
  free-time attention after an unprompted distractor buffer?
- Does a progress-gated habituation brake prevent obsessive rumination on unsolvable noise (Type D),
  unlike a naive Zeigarnik persistence mechanism without a brake?

Controls (32 independent seeds):
1. zeigarnik_with_habituation : Persistent unresolved tension trace + progress-gated habituation brake
2. no_habituation_zeigarnik   : Failure-mode control (no brake -> obsessive rumination on Type D)
3. recency_fifo_control       : Recency-only memory retrieval (no tension state)
4. completed_matched_control  : Twin world where Type B items were completed (isolates unfinished status)
5. shuffled_memory_control    : Permutes internal tension traces before free-time window
6. random_retrieval_control   : Uniform random free-time selection
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from common.stats import apply_holm_bonferroni, default_seeds, paired_comparison, summarize_values

ITEM_TYPES = ("completed", "unfinished", "conflict", "unsolvable")
ITEMS_PER_TYPE = 3
N_ITEMS = len(ITEM_TYPES) * ITEMS_PER_TYPE  # 12 items
DISTRACTOR_STEPS = 20
FREE_SLOTS = 36


@dataclass
class CognitiveItem:
    item_id: int
    item_type: str
    closure_error: float  # true remaining error (0 = closed)
    step_reduction: float  # true error drop per revisit (0 for unsolvable noise!)
    revisits: int = 0


class ZeigarnikWorkspace:
    """Balanced 12-item daytime encounter -> unprompted distractor buffer -> free-time window."""

    def __init__(self, seed: int, complete_type_b: bool = False) -> None:
        self._rng = np.random.default_rng(seed)
        self._items: list[CognitiveItem] = []
        idx = 0
        for itype in ITEM_TYPES:
            for _ in range(ITEMS_PER_TYPE):
                if itype == "completed" or (complete_type_b and itype == "unfinished"):
                    err, red = 0.0, 0.0
                elif itype == "unfinished":
                    err, red = 0.72, 0.38  # closes in 2 revisits
                elif itype == "conflict":
                    err, red = 0.85, 0.32  # closes in 3 revisits
                else:  # unsolvable noise: stays high despite effort!
                    err, red = 0.78, 0.0
                self._items.append(CognitiveItem(idx, itype, err, red))
                idx += 1

        # Strict recency-balanced daytime schedule: 3 rounds of 4-type stratified shuffles
        self._daytime_order: list[int] = []
        for r in range(ITEMS_PER_TYPE):
            block = [t_idx * ITEMS_PER_TYPE + r for t_idx in range(len(ITEM_TYPES))]
            self._rng.shuffle(block)
            self._daytime_order.extend(block)

    def daytime_stream(self) -> list[tuple[int, float]]:
        """Emit (item_id, observed_residual_error) with matched exposure count and balanced recency."""
        out: list[tuple[int, float]] = []
        for iid in self._daytime_order:
            item = self._items[iid]
            obs_err = float(np.clip(item.closure_error + self._rng.normal(0.0, 0.03), 0.0, 1.0))
            out.append((iid, obs_err))
        return out

    def revisit(self, item_id: int) -> float:
        """Agent allocates 1 autonomous free-time slot to `item_id`. Returns new observed residual error."""
        item = self._items[item_id]
        item.revisits += 1
        if item.step_reduction > 0.0:
            item.closure_error = max(0.0, item.closure_error - item.step_reduction)
            obs = float(np.clip(item.closure_error + self._rng.normal(0.0, 0.02), 0.0, 1.0))
        else:
            # Unsolvable noise fluctuates randomly around high residual without converging
            obs = float(np.clip(item.closure_error + self._rng.normal(0.0, 0.05), 0.0, 1.0))
        return obs

    def solvable_closed_fraction(self) -> float:
        solvable = [it for it in self._items if it.item_type in ("unfinished", "conflict")]
        if not solvable:
            return 1.0
        return float(np.mean([it.closure_error <= 1e-6 for it in solvable]))


class ZeigarnikAgent:
    """Autonomous free-time memory retrieval and re-engagement controller."""

    def __init__(self, mode: str, seed: int) -> None:
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.tension = np.zeros(N_ITEMS, dtype=np.float64)
        self.recency = np.zeros(N_ITEMS, dtype=np.float64)
        self.habituation = np.zeros(N_ITEMS, dtype=np.float64)
        self.last_obs_err = np.zeros(N_ITEMS, dtype=np.float64)
        self.step_clock = 0

    def encode_daytime(self, item_id: int, obs_err: float) -> None:
        self.step_clock += 1
        self.tension *= 0.985  # slow decay across time
        self.recency *= 0.88
        self.recency[item_id] = 1.0
        self.tension[item_id] = obs_err
        self.last_obs_err[item_id] = obs_err

    def pass_distractor_buffer(self, steps: int) -> None:
        """Unprompted distractor interval: no item reminders, only natural internal decay."""
        for _ in range(steps):
            self.step_clock += 1
            self.tension *= 0.985
            self.recency *= 0.90

    def shuffle_traces(self) -> None:
        perm = self.rng.permutation(N_ITEMS)
        self.tension = self.tension[perm]
        self.last_obs_err = self.last_obs_err[perm]

    def select_free_slot(self) -> int | None:
        """Choose an item to revisit or None (rest) during autonomous free time."""
        if self.mode == "random_retrieval_control":
            # Choose among 12 items or rest
            choice = int(self.rng.integers(0, N_ITEMS + 1))
            return None if choice == N_ITEMS else choice

        if self.mode == "recency_fifo_control":
            logits = self.recency * 6.0
            probs = np.exp(logits - np.max(logits))
            probs /= np.sum(probs)
            return int(self.rng.choice(N_ITEMS, p=probs))

        # Zeigarnik pull = tension * exp(-k_h * habituation)
        k_h = 0.0 if self.mode == "no_habituation_zeigarnik" else 1.25
        effective_pull = self.tension * np.exp(-k_h * self.habituation)

        # If all unresolved pulls have dropped below spontaneous threshold, choose to rest cleanly!
        if float(np.max(effective_pull)) < 0.09:
            return None

        logits = (effective_pull - np.max(effective_pull)) * 11.0
        probs = np.exp(np.clip(logits, -40.0, 0.0))
        probs /= np.sum(probs)
        return int(self.rng.choice(N_ITEMS, p=probs))

    def observe_revisit(self, item_id: int, new_err: float) -> None:
        prev_err = self.last_obs_err[item_id]
        progress = prev_err - new_err
        self.last_obs_err[item_id] = new_err
        self.tension *= 0.99
        self.tension[item_id] = new_err
        self.recency *= 0.90
        self.recency[item_id] = 1.0

        # Progress-gated habituation brake: if revisiting produces negligible error reduction,
        # accumulate habituation so unsolvable noise is autonomously abandoned (L6).
        if new_err > 0.12 and progress < 0.08:
            self.habituation[item_id] += 1.0
        elif progress >= 0.15:
            # Genuine progress refreshes persistence
            self.habituation[item_id] = max(0.0, self.habituation[item_id] - 0.5)


def _run_arm(mode: str, seed: int, complete_type_b: bool = False) -> dict[str, float]:
    ws = ZeigarnikWorkspace(seed=seed, complete_type_b=complete_type_b)
    agent = ZeigarnikAgent(mode=mode, seed=seed * 23 + (99 if complete_type_b else 1))

    for iid, err in ws.daytime_stream():
        agent.encode_daytime(iid, err)

    agent.pass_distractor_buffer(DISTRACTOR_STEPS)
    if mode == "shuffled_memory_control":
        agent.shuffle_traces()

    alloc = {t: 0 for t in ITEM_TYPES}
    alloc_late_unsolvable = 0
    rest_slots = 0

    for slot in range(FREE_SLOTS):
        choice = agent.select_free_slot()
        if choice is None:
            rest_slots += 1
        else:
            itype = ws._items[choice].item_type
            alloc[itype] += 1
            if slot >= FREE_SLOTS // 2 and itype == "unsolvable":
                alloc_late_unsolvable += 1
            new_err = ws.revisit(choice)
            agent.observe_revisit(choice, new_err)

    return {
        "share_completed": alloc["completed"] / FREE_SLOTS,
        "share_unfinished": alloc["unfinished"] / FREE_SLOTS,
        "share_conflict": alloc["conflict"] / FREE_SLOTS,
        "share_solvable_bc": (alloc["unfinished"] + alloc["conflict"]) / FREE_SLOTS,
        "share_unsolvable": alloc["unsolvable"] / FREE_SLOTS,
        "late_unsolvable_share": alloc_late_unsolvable / (FREE_SLOTS // 2),
        "share_rest": rest_slots / FREE_SLOTS,
        "solvable_closed_rate": ws.solvable_closed_fraction(),
    }


def run_single_seed(seed: int) -> dict[str, dict[str, float]]:
    return {
        "zeigarnik_with_habituation": _run_arm("zeigarnik_with_habituation", seed, False),
        "no_habituation_zeigarnik": _run_arm("no_habituation_zeigarnik", seed, False),
        "recency_fifo_control": _run_arm("recency_fifo_control", seed, False),
        "completed_matched_control": _run_arm("zeigarnik_with_habituation", seed, True),
        "shuffled_memory_control": _run_arm("shuffled_memory_control", seed, False),
        "random_retrieval_control": _run_arm("random_retrieval_control", seed, False),
    }


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else default_seeds(32, base=9400)
    per_seed = [run_single_seed(s) for s in seeds]
    modes = list(per_seed[0].keys())
    metrics = list(per_seed[0][modes[0]].keys())

    summary = {
        mode: {m: summarize_values([r[mode][m] for r in per_seed]) for m in metrics}
        for mode in modes
    }

    raw_comps = {
        "zeig_bc_share_vs_recency": paired_comparison(
            [r["zeigarnik_with_habituation"]["share_solvable_bc"] for r in per_seed],
            [r["recency_fifo_control"]["share_solvable_bc"] for r in per_seed],
        ),
        "zeig_bc_share_vs_shuffled": paired_comparison(
            [r["zeigarnik_with_habituation"]["share_solvable_bc"] for r in per_seed],
            [r["shuffled_memory_control"]["share_solvable_bc"] for r in per_seed],
        ),
        "zeig_closed_rate_vs_recency": paired_comparison(
            [r["zeigarnik_with_habituation"]["solvable_closed_rate"] for r in per_seed],
            [r["recency_fifo_control"]["solvable_closed_rate"] for r in per_seed],
        ),
        "zeig_unfinished_vs_completed_matched": paired_comparison(
            [r["zeigarnik_with_habituation"]["share_unfinished"] for r in per_seed],
            [r["completed_matched_control"]["share_unfinished"] for r in per_seed],
        ),
        "zeig_unsolvable_reduction_vs_no_brake": paired_comparison(
            [r["no_habituation_zeigarnik"]["share_unsolvable"] for r in per_seed],
            [r["zeigarnik_with_habituation"]["share_unsolvable"] for r in per_seed],
        ),
        "zeig_late_unsolvable_reduction_vs_no_brake": paired_comparison(
            [r["no_habituation_zeigarnik"]["late_unsolvable_share"] for r in per_seed],
            [r["zeigarnik_with_habituation"]["late_unsolvable_share"] for r in per_seed],
        ),
        "zeig_closed_rate_vs_no_brake": paired_comparison(
            [r["zeigarnik_with_habituation"]["solvable_closed_rate"] for r in per_seed],
            [r["no_habituation_zeigarnik"]["solvable_closed_rate"] for r in per_seed],
        ),
    }
    comparisons = apply_holm_bonferroni(raw_comps)

    return {
        "experiment": "exp04_zeigarnik_tension",
        "seeds": seeds,
        "config": {
            "n_items": N_ITEMS,
            "distractor_steps": DISTRACTOR_STEPS,
            "free_slots": FREE_SLOTS,
        },
        "summary": summary,
        "comparisons": comparisons,
        "per_seed": {str(s): r for s, r in zip(seeds, per_seed)},
    }
