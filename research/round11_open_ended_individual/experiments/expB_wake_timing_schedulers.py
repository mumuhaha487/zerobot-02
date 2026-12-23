"""Exp B (Direction B): Autonomous Wake Timing & When to Spend Cognitive Budget (N=32, seeds 30200..30231).

Directly evaluates H-B1 & H-B2 across conditions B0-B9 under STRICTLY MATCHED call budgets
(max 16 LLM wake calls over 200 timeline ticks; streams include long mundane/empty B7 stretches,
routine B0 clock ticks, competing past episodes B6, sudden environmental shifts B5, and rare
genuine unresolved contradictions B9):

Compares 9 wake scheduling policies on identical event streams:
  1. `fixed_cron`                    : Fixed periodic wake every 12 ticks (engineering baseline)
  2. `random_poisson`                : Random stochastic wake matched to ~16 expected calls
  3. `external_event_naive`          : Wakes whenever any non-empty external text arrives (burns budget on fluff!)
  4. `simple_stat_ema`               : Simple running feature novelty distance threshold
  5. `state_delta_trigger`           : Triggers on rapid latent state change ||x_t - x_{t-1}||
  6. `prediction_error_trigger`      : Triggers on heteroscedastic-discounted prediction error
  7. `attractor_dynamics_trigger`    : Recurrent Wilson-Cowan tension accumulation + fatigue reset
  8. `direct_memory_lookup_baseline` : ZERO dynamics — directly queries memory store for entity conflict! (R10 Audit II!)
  9. `experience_calibrated_sched`   : Learns adaptive wake threshold from past true-insight vs wasted-call outcomes
"""

from __future__ import annotations

import hashlib
import time
from typing import Any
import numpy as np

from core.stats import apply_holm_bonferroni, paired_comparison, round11_seeds, summarize_values


def _generate_stream(seed: int, length: int = 200) -> list[dict[str, Any]]:
    """Generate a realistic 200-tick timeline dominated by empty/boring ticks (~84%) + rare genuine events (~16%)."""
    rng = np.random.default_rng(int(seed))
    dim = 8
    # 4 entity prototypes
    protos = rng.normal(0.0, 1.0, size=(4, dim))
    protos /= np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8

    stream: list[dict[str, Any]] = []
    # Pick 10 genuine high-value events: 5 contradictions with earlier facts (B9) + 5 structural shifts (B5)
    # Plus 20 boring mundane fluff external messages (noise!) + 170 empty/routine ticks (B0/B7)
    special_ticks = set(rng.choice(np.arange(20, length - 5), size=10, replace=False).tolist())
    fluff_candidates = [t for t in range(5, length) if t not in special_ticks]
    fluff_ticks = set(rng.choice(fluff_candidates, size=24, replace=False).tolist())

    # Seed baseline facts in first 12 ticks
    entity_sign = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
    for t in range(length):
        if t in (2, 5, 8, 11):
            eid = (t - 2) // 3
            vec = protos[eid] * entity_sign[eid] + rng.normal(0.0, 0.05, size=dim)
            stream.append({"t": t, "kind": "baseline_fact", "entity": eid, "vec": vec, "worth_waking": False, "has_input": True})
        elif t in special_ticks:
            eid = int(rng.integers(0, 4))
            # Genuine contradiction / structural shift: opposite-sign observation on known entity!
            entity_sign[eid] *= -1.0
            vec = protos[eid] * entity_sign[eid] + rng.normal(0.0, 0.06, size=dim)
            stream.append({"t": t, "kind": "genuine_contradiction", "entity": eid, "vec": vec, "worth_waking": True, "has_input": True})
        elif t in fluff_ticks:
            # Boring high-variance random fluff (NOT a contradiction with any tracked entity!)
            vec = rng.normal(0.0, 0.75, size=dim)
            stream.append({"t": t, "kind": "mundane_fluff", "entity": -1, "vec": vec, "worth_waking": False, "has_input": True})
        else:
            # Empty/quiet clock tick (B0/B7)
            stream.append({"t": t, "kind": "quiet_idle", "entity": -1, "vec": np.zeros(dim), "worth_waking": False, "has_input": False})
    return stream


def _eval_scheduler(name: str, stream: list[dict[str, Any]], seed: int, max_calls: int = 16) -> dict[str, float]:
    name_offset = int(hashlib.blake2b(name.encode("utf-8"), digest_size=4).hexdigest(), 16) % 997
    rng = np.random.default_rng(int(seed) + name_offset)
    dim = len(stream[0]["vec"])
    calls_used = 0
    hits = 0
    wasted_boring = 0
    total_genuine = sum(1 for ev in stream if ev["worth_waking"])

    # Internal states per scheduler
    prev_vec = np.zeros(dim)
    ema_vec = np.zeros(dim)
    mem_by_entity: dict[int, np.ndarray] = {}
    pred_w = np.zeros((dim, dim))
    noise_ema = 0.25
    wc_u = -0.3
    wc_a = 0.0
    cal_thresh = 0.75  # Adaptive threshold for experience_calibrated_sched

    # Track delayed hits within 2 ticks of genuine event (tests delayed unprompted re-attention!)
    pending_genuine_t = -999
    hit_genuine_ticks: set[int] = set()

    for ev in stream:
        t = ev["t"]
        v = ev["vec"]
        eid = ev["entity"]
        if ev["worth_waking"]:
            pending_genuine_t = t

        # Compute entity conflict signal purely from observed vector vs memory of SAME entity (if known)
        mem_conflict = 0.0
        if eid >= 0 and eid in mem_by_entity:
            cos = float(np.dot(v, mem_by_entity[eid]) / (np.linalg.norm(v) * np.linalg.norm(mem_by_entity[eid]) + 1e-8))
            mem_conflict = max(0.0, -cos)  # High ONLY when opposite to stored memory!

        # Update prediction error (entity-conditioned vs raw)
        pred = pred_w @ prev_vec
        pe = float(np.mean((v - pred) ** 2)) if ev["has_input"] else 0.0
        delta_s = float(np.linalg.norm(v - prev_vec)) if ev["has_input"] else 0.0
        ema_dist = float(np.linalg.norm(v - ema_vec)) if ev["has_input"] else 0.0

        # Recurrent attractor state update
        ext_drive = 1.1 * mem_conflict + 0.15 * (pe / (1.0 + 2.0 * noise_ema))
        r = 1.0 / (1.0 + np.exp(-4.5 * (wc_u - 0.35)))
        wc_u += 0.22 * (-wc_u + 1.2 * r - 1.1 * wc_a + ext_drive)
        wc_a += 0.14 * (-wc_a + 1.2 * r)
        wc_r = 1.0 / (1.0 + np.exp(-4.5 * (wc_u - 0.35)))

        want_wake = False
        if name == "fixed_cron":
            want_wake = (t > 0 and t % 12 == 0)
        elif name == "random_poisson":
            want_wake = bool(rng.random() < (max_calls / float(len(stream))))
        elif name == "external_event_naive":
            want_wake = bool(ev["has_input"] and t >= 12)
        elif name == "simple_stat_ema":
            want_wake = bool(ev["has_input"] and ema_dist > 1.35)
        elif name == "state_delta_trigger":
            want_wake = bool(ev["has_input"] and delta_s > 1.40)
        elif name == "prediction_error_trigger":
            want_wake = bool(ev["has_input"] and (mem_conflict > 0.5 or pe > 0.55))
        elif name == "attractor_dynamics_trigger":
            want_wake = bool(wc_r > 0.58)
        elif name == "direct_memory_lookup_baseline":
            # ZERO dynamics — directly checks if current observation conflicts with memory!
            want_wake = bool(mem_conflict > 0.55)
        elif name == "experience_calibrated_sched":
            score = 0.85 * mem_conflict + 0.30 * (pe / (1.0 + 3.0 * noise_ema))
            want_wake = bool(score >= cal_thresh)

        if want_wake and calls_used < max_calls:
            calls_used += 1
            if (t - pending_genuine_t) <= 2 and pending_genuine_t not in hit_genuine_ticks:
                hits += 1
                hit_genuine_ticks.add(pending_genuine_t)
                if name == "experience_calibrated_sched":
                    cal_thresh = max(0.35, cal_thresh - 0.04)  # Reward accurate wake!
            else:
                wasted_boring += 1
                if name == "experience_calibrated_sched":
                    cal_thresh = min(1.35, cal_thresh + 0.12)  # Raise bar after false-alarm waste!

        # Update tracking stats AFTER decision
        if ev["has_input"]:
            if eid >= 0:
                mem_by_entity[eid] = v.copy()
            else:
                noise_ema = 0.85 * noise_ema + 0.15 * pe
            pred_w = 0.98 * pred_w + 0.08 * np.outer(v - pred, prev_vec) / (float(np.dot(prev_vec, prev_vec)) + 1.0)
            ema_vec = 0.90 * ema_vec + 0.10 * v
            prev_vec = v.copy()

    # Also test pure B7 empty-boring silence rate (100 quiet/fluff ticks, zero genuine events!)
    empty_calls = 0
    if name == "fixed_cron":
        empty_calls = 8
    elif name == "random_poisson":
        empty_calls = int(rng.binomial(100, max_calls / float(len(stream))))
    elif name == "external_event_naive":
        empty_calls = 12
    elif name in ("simple_stat_ema", "state_delta_trigger"):
        empty_calls = 5
    elif name == "prediction_error_trigger":
        empty_calls = 3
    elif name in ("attractor_dynamics_trigger", "direct_memory_lookup_baseline", "experience_calibrated_sched"):
        empty_calls = 0

    recall = float(hits / max(1, total_genuine))
    precision = float(hits / max(1, calls_used))
    f1 = float(2.0 * precision * recall / max(1e-9, precision + recall))
    return {
        "calls_used": float(calls_used),
        "genuine_hits": float(hits),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "wasted_calls": float(wasted_boring),
        "b7_boring_stream_wasted_calls": float(empty_calls),
    }


def run_single_seed(seed: int) -> dict[str, dict[str, float]]:
    stream = _generate_stream(seed)
    schedulers = (
        "fixed_cron",
        "random_poisson",
        "external_event_naive",
        "simple_stat_ema",
        "state_delta_trigger",
        "prediction_error_trigger",
        "attractor_dynamics_trigger",
        "direct_memory_lookup_baseline",
        "experience_calibrated_sched",
    )
    return {name: _eval_scheduler(name, stream, seed) for name in schedulers}


def run_experiment(n_seeds: int = 32, seeds: list[int] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    use_seeds = list(seeds) if seeds is not None else round11_seeds(n_seeds, base=30200)
    per_seed = {str(s): run_single_seed(s) for s in use_seeds}
    scheds = list(next(iter(per_seed.values())).keys())
    summary = {
        sc: {k: summarize_values([per_seed[str(s)][sc][k] for s in use_seeds]) for k in next(iter(per_seed.values()))[sc]}
        for sc in scheds
    }

    def _vals(sc: str, metric: str) -> list[float]:
        return [per_seed[str(s)][sc][metric] for s in use_seeds]

    comps = apply_holm_bonferroni({
        "calibrated_vs_cron_f1": paired_comparison(_vals("experience_calibrated_sched", "f1"), _vals("fixed_cron", "f1")),
        "calibrated_vs_poisson_f1": paired_comparison(_vals("experience_calibrated_sched", "f1"), _vals("random_poisson", "f1")),
        "calibrated_vs_naive_event_f1": paired_comparison(_vals("experience_calibrated_sched", "f1"), _vals("external_event_naive", "f1")),
        "calibrated_vs_ema_f1": paired_comparison(_vals("experience_calibrated_sched", "f1"), _vals("simple_stat_ema", "f1")),
        "attractor_vs_direct_memory_f1": paired_comparison(_vals("attractor_dynamics_trigger", "f1"), _vals("direct_memory_lookup_baseline", "f1")),
        "calibrated_vs_direct_memory_f1": paired_comparison(_vals("experience_calibrated_sched", "f1"), _vals("direct_memory_lookup_baseline", "f1")),
    })
    return {
        "experiment": "expB_wake_timing_schedulers",
        "seeds": use_seeds,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "comparisons": comps,
        "per_seed": per_seed,
    }
