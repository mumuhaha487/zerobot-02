"""Read-only pre-registered analysis for exp04_activity_screen.

Reads raw trajectories/manifest and writes only analysis.json.  No new run,
parameter sweep, threshold tuning, or cognitive interpretation.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .model import load_config, sha256_bytes


def _bits_to_vec(bits: str) -> np.ndarray:
    return np.fromiter((1.0 if ch == "1" else 0.0 for ch in bits), dtype=np.float64, count=len(bits))


def _segment_slice(rm: dict[str, Any], segment: str) -> tuple[int, int]:
    timing = rm["timing"]
    q = int(timing["quiet_steps"])
    a = int(timing["aftereffect_steps"])
    if segment == "aftereffect":
        return 0, a
    if segment == "late":
        return a, q
    if segment == "full":
        return 0, q
    raise ValueError(segment)


def _activity_for_trial(
    rec: dict[str, Any],
    linear_arr: np.ndarray | None,
    timing: dict[str, Any],
    quiet_condition: str,
    segment: str,
) -> dict[str, Any]:
    lo, hi = _segment_slice({"timing": timing}, segment)
    if rec["is_linear"]:
        if linear_arr is None:
            raise ValueError(f"missing linear state array for {rec['trial_id']}")
        start_q0 = int(timing["scene_steps"]) + int(timing["early_steps"]) + int(timing["interference_steps"])
        q = int(timing["quiet_steps"])
        if linear_arr.shape[0] != start_q0 + 2 * q:
            raise ValueError(f"unexpected linear trace length for {rec['trial_id']}: {linear_arr.shape}")
        base = start_q0 if quiet_condition == "quiet_zero" else start_q0 + q
        states = linear_arr[base + lo : base + hi]
        vec = np.mean(states * states, axis=0)
        return {"activity_vector": vec, "strength": float(vec.sum()), "event": bool(float(vec.sum()) > 0.0), "linear": True}
    rows = rec["phases"][quiet_condition][lo:hi]
    vec = np.zeros(len(rows[0]["spike_bits"]), dtype=np.float64) if rows else np.zeros(0, dtype=np.float64)
    nonzero_bits: list[str] = []
    first_spike_step: int | None = None
    for r in rows:
        if r["spike_bits"] is None:
            raise ValueError("spiking trial missing spike_bits")
        if r["spike_count"] > 0:
            vec += _bits_to_vec(r["spike_bits"])
            nonzero_bits.append(r["spike_bits"])
            if first_spike_step is None:
                first_spike_step = int(r["phase_step"])
    strength = float(vec.sum())
    return {
        "activity_vector": vec,
        "strength": strength,
        "event": bool(strength >= 1.0),
        "linear": False,
        "nonzero_step_patterns": nonzero_bits,
        "first_spike_step": first_spike_step,
    }


def _pattern_stats(act: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "strength": act["strength"],
        "event": act["event"],
        "active_neurons": int(np.sum(act["activity_vector"] > 0)),
        "first_spike_step": act.get("first_spike_step"),
        "dominant_nonempty_pattern_fraction": None,
        "distinct_nonempty_patterns": None,
    }
    pats = act.get("nonzero_step_patterns") if not act["linear"] else None
    if pats:
        counts: dict[str, int] = {}
        for p in pats:
            counts[p] = counts.get(p, 0) + 1
        out["distinct_nonempty_patterns"] = len(counts)
        out["dominant_nonempty_pattern_fraction"] = max(counts.values()) / len(pats)
    return out


def _pattern_distance(vec_i: np.ndarray, s_i: float, vec_j: np.ndarray, s_j: float) -> float | None:
    if s_i <= 0.0 or s_j <= 0.0:
        return None
    q_i = vec_i / s_i
    q_j = vec_j / s_j
    return float(0.5 * np.sum(np.abs(q_i - q_j)))


def _strength_equal(s_i: float, s_j: float, linear: bool, rel_tol: float) -> bool:
    if linear:
        return abs(s_i - s_j) <= rel_tol * max(1e-12, max(abs(s_i), abs(s_j)))
    return int(round(s_i)) == int(round(s_j))


def analyze(raw_dir: str | Path, config_path: str | Path) -> dict[str, Any]:
    raw = Path(raw_dir)
    cfg = load_config(config_path)
    cfg_path = Path(config_path)
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    cfg_sha = sha256_bytes(cfg_path.read_bytes())
    if manifest.get("config_sha256") != cfg_sha:
        raise ValueError("raw manifest config hash does not match config file")
    timing = cfg["timing"]
    mechanisms = list(cfg["mechanisms"])
    stimuli = list(cfg["stimuli"])
    seeds = [int(x) for x in cfg["seeds"]["network_seeds"]]
    crit = cfg["analysis"]
    dist_thr = float(crit["pattern_distance_threshold"])
    linear_tol = float(crit["linear_strength_rel_tol"])
    fixed_dom_thr = float(crit["fixed_pattern_dominant_fraction"])
    min_diff_pairs = int(crit["min_strength_matched_pattern_diff_pairs"])
    min_diff_seeds = int(crit["min_seeds_with_pattern_diff"])
    quiet_conditions = ("quiet_zero", "quiet_noise")
    segments = ("aftereffect", "late")

    npz = np.load(raw / "raw_linear_states.npz")
    linear_maps = {k: np.asarray(npz[k], dtype=np.float64) for k in npz.files}
    records: dict[tuple[str, int, str], dict[str, Any]] = {}
    with (raw / "raw_trajectories.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (rec["mechanism"], int(rec["seed_index"]), rec["stimulus"])
            if key in records:
                raise ValueError(f"duplicate trial key {key}")
            records[key] = rec
    expected_records = len(mechanisms) * len(seeds) * len(stimuli)
    if len(records) != expected_records:
        raise ValueError(f"expected {expected_records} trials, got {len(records)}")

    # trial_summary[mech][quiet][segment]
    trial_summary: dict[str, Any] = {
        m: {q: {s: {"trials_total": 0, "trials_with_event": 0, "no_event_trials": 0,
                    "strengths": [], "active_neurons": [], "first_spike_steps": [],
                    "dominant_fractions_event_trials": [], "distinct_patterns_event_trials": [],
                    "linear_late_to_aftereffect_ratio": []}
                for s in segments} for q in quiet_conditions}
        for m in mechanisms
    }
    pair_summary: dict[str, Any] = {
        m: {q: {s: {
            "pairs_total": 0, "pairs_both_event": 0,
            "strength_equal_both_event": 0,
            "strength_equal_pattern_diff": 0,
            "strength_equal_pattern_same": 0,
            "strength_equal_pattern_exact_same": 0,
            "strength_equal_pattern_diff_and_same_last_interference_bits": 0,
            "strength_equal_pattern_diff_seeds": [],
            "pattern_distances_both_event": [],
            "pattern_distances_strength_equal": [],
            "same_last_interference_bits_available_pairs": 0,
            "same_last_interference_bits_both_event": 0,
        } for s in segments} for q in quiet_conditions}
        for m in mechanisms
    }

    # Build activity cache.
    acts: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
    for m in mechanisms:
        for q in quiet_conditions:
            for s in segments:
                for idx, _net_seed in enumerate(seeds):
                    for stim in stimuli:
                        rec = records[(m, idx, stim)]
                        linear_arr = linear_maps.get(rec["trial_id"]) if rec["is_linear"] else None
                        act = _activity_for_trial(rec, linear_arr, timing, q, s)
                        acts[(m, q, s, idx, stim)] = act
                        st = _pattern_stats(act)
                        ts = trial_summary[m][q][s]
                        ts["trials_total"] += 1
                        ts["strengths"].append(round(st["strength"], 8))
                        ts["active_neurons"].append(st["active_neurons"])
                        if st["event"]:
                            ts["trials_with_event"] += 1
                            if st["first_spike_step"] is not None:
                                ts["first_spike_steps"].append(st["first_spike_step"])
                            if st["dominant_nonempty_pattern_fraction"] is not None:
                                ts["dominant_fractions_event_trials"].append(round(st["dominant_nonempty_pattern_fraction"], 8))
                            if st["distinct_nonempty_patterns"] is not None:
                                ts["distinct_patterns_event_trials"].append(st["distinct_nonempty_patterns"])
                        else:
                            ts["no_event_trials"] += 1

    # Pair-level analysis (within seed, across distinct stimuli; complete denominator 12*6=72).
    for m in mechanisms:
        for q in quiet_conditions:
            for s in segments:
                ps = pair_summary[m][q][s]
                for idx in range(len(seeds)):
                    seed_diff_pairs = 0
                    for stim_i, stim_j in itertools.combinations(stimuli, 2):
                        ps["pairs_total"] += 1
                        ai = acts[(m, q, s, idx, stim_i)]
                        aj = acts[(m, q, s, idx, stim_j)]
                        si, sj = ai["strength"], aj["strength"]
                        if not (ai["event"] and aj["event"]):
                            continue
                        ps["pairs_both_event"] += 1
                        d = _pattern_distance(ai["activity_vector"], si, aj["activity_vector"], sj)
                        if d is not None:
                            ps["pattern_distances_both_event"].append(round(d, 8))
                        rec_i = records[(m, idx, stim_i)]
                        rec_j = records[(m, idx, stim_j)]
                        bits_i = rec_i.get("post_interference_spike_bits")
                        bits_j = rec_j.get("post_interference_spike_bits")
                        same_bits = None if (bits_i is None or bits_j is None) else bool(bits_i == bits_j)
                        if same_bits is not None:
                            ps["same_last_interference_bits_available_pairs"] += 1
                            if same_bits:
                                ps["same_last_interference_bits_both_event"] += 1
                        if _strength_equal(si, sj, bool(ai["linear"]), linear_tol):
                            ps["strength_equal_both_event"] += 1
                            if d is not None:
                                ps["pattern_distances_strength_equal"].append(round(d, 8))
                                if d > dist_thr:
                                    ps["strength_equal_pattern_diff"] += 1
                                    seed_diff_pairs += 1
                                    if same_bits is True:
                                        ps["strength_equal_pattern_diff_and_same_last_interference_bits"] += 1
                                else:
                                    ps["strength_equal_pattern_same"] += 1
                                    if d <= 1e-12:
                                        ps["strength_equal_pattern_exact_same"] += 1
                    if seed_diff_pairs > 0:
                        ps["strength_equal_pattern_diff_seeds"].append(int(idx))

    # Linear decay late/aftereffect strength retention ratio (same quiet condition).
    for q in quiet_conditions:
        for idx in range(len(seeds)):
            for stim in stimuli:
                early_s = acts[("linear_decay", q, "aftereffect", idx, stim)]["strength"]
                late_s = acts[("linear_decay", q, "late", idx, stim)]["strength"]
                if early_s > 0.0:
                    trial_summary["linear_decay"][q]["late"]["linear_late_to_aftereffect_ratio"].append(
                        round(late_s / early_s, 10)
                    )
    for q in quiet_conditions:
        for s in segments:
            ts = trial_summary["linear_decay"][q][s]
            ts["strengths_median"] = round(float(np.median(ts["strengths"])), 8) if ts["strengths"] else None
            ts["strengths_max"] = round(float(np.max(ts["strengths"])), 8) if ts["strengths"] else None

    # Simplify trial summaries: distribution fields.
    for m in mechanisms:
        for q in quiet_conditions:
            for s in segments:
                ts = trial_summary[m][q][s]
                strengths = ts.pop("strengths")
                ts["strength_median"] = round(float(np.median(strengths)), 8) if strengths else None
                ts["strength_min"] = round(float(np.min(strengths)), 8) if strengths else None
                ts["strength_max"] = round(float(np.max(strengths)), 8) if strengths else None
                ts["activity_neurons_median"] = round(float(np.median(ts.pop("active_neurons"))), 4)
                fs = ts.pop("first_spike_steps")
                ts["first_spike_step_median"] = round(float(np.median(fs)), 4) if fs else None
                ts["first_spike_step_min"] = int(np.min(fs)) if fs else None
                ts["first_spike_step_max"] = int(np.max(fs)) if fs else None
                dom = ts.pop("dominant_fractions_event_trials")
                ts["dominant_fraction_median_event_trials"] = round(float(np.median(dom)), 8) if dom else None
                ts["dominant_fraction_max_event_trials"] = round(float(np.max(dom)), 8) if dom else None
                ts["event_trials_dominant_ge_threshold"] = int(sum(1 for x in dom if x >= fixed_dom_thr))
                dist = ts.pop("distinct_patterns_event_trials")
                ts["distinct_patterns_median_event_trials"] = round(float(np.median(dist)), 4) if dist else None
                ratios = ts.pop("linear_late_to_aftereffect_ratio")
                if ratios:
                    ts["linear_late_to_aftereffect_ratio_median"] = round(float(np.median(ratios)), 10)
                    ts["linear_late_to_aftereffect_ratio_max"] = round(float(np.max(ratios)), 10)

    # Pair summary distribution fields.
    for m in mechanisms:
        for q in quiet_conditions:
            for s in segments:
                ps = pair_summary[m][q][s]
                for key in ("pattern_distances_both_event", "pattern_distances_strength_equal"):
                    vals = ps.pop(key)
                    ps[key.replace("pattern_distances", "pattern_distance") + "_median"] = (
                        round(float(np.median(vals)), 8) if vals else None
                    )
                    ps[key.replace("pattern_distances", "pattern_distance") + "_max"] = (
                        round(float(np.max(vals)), 8) if vals else None
                    )
                ps["strength_equal_pattern_diff_seed_count"] = len(ps["strength_equal_pattern_diff_seeds"])

    # Pre-registered decision flags based on candidate late_zero and late_noise.
    def _cand(m: str, q: str, s: str = "late") -> dict[str, Any]:
        return pair_summary[m][q][s]

    cand_zero = _cand("plastic_ei", "quiet_zero")
    fixed_zero = _cand("fixed_ei", "quiet_zero")
    norec_zero = _cand("no_recurrence", "quiet_zero")
    plastic_late_zero_trials = trial_summary["plastic_ei"]["quiet_zero"]["late"]
    linear_ratio = trial_summary["linear_decay"]["quiet_zero"]["late"].get("linear_late_to_aftereffect_ratio_median")

    flags = {
        "no_late_zero_events": bool(plastic_late_zero_trials["trials_with_event"] == 0),
        "candidate_strength_matched_pattern_diff_pairs": int(cand_zero["strength_equal_pattern_diff"]),
        "candidate_strength_matched_pattern_diff_seeds": int(cand_zero["strength_equal_pattern_diff_seed_count"]),
        "fixed_ei_strength_matched_pattern_diff_pairs": int(fixed_zero["strength_equal_pattern_diff"]),
        "no_recurrence_strength_matched_pattern_diff_pairs": int(norec_zero["strength_equal_pattern_diff"]),
        "candidate_strength_equal_both_event_pairs": int(cand_zero["strength_equal_both_event"]),
        "candidate_strength_matched_pattern_diff_and_same_last_interference_bits": int(
            cand_zero["strength_equal_pattern_diff_and_same_last_interference_bits"]
        ),
        "candidate_late_zero_dominant_fraction_median": plastic_late_zero_trials.get("dominant_fraction_median_event_trials"),
        "candidate_late_zero_both_event_pairs": int(cand_zero["pairs_both_event"]),
        "fixed_pattern_or_settling_sufficient": bool(
            plastic_late_zero_trials.get("dominant_fraction_median_event_trials") is not None
            and plastic_late_zero_trials["dominant_fraction_median_event_trials"] >= fixed_dom_thr
        ),
        "linear_decay_late_to_aftereffect_strength_ratio_median": linear_ratio,
    }
    flags["fixed_ei_not_less_pattern_diff"] = bool(
        fixed_zero["strength_equal_pattern_diff"] >= cand_zero["strength_equal_pattern_diff"]
    )
    flags["no_recurrence_not_less_pattern_diff"] = bool(
        norec_zero["strength_equal_pattern_diff"] >= cand_zero["strength_equal_pattern_diff"]
    )

    if flags["no_late_zero_events"]:
        classification = "simple_decay_or_no_late_zero_activity"
    elif flags["candidate_strength_matched_pattern_diff_pairs"] == 0:
        classification = "strength_only_or_fixed_pattern_sufficient"
    elif flags["fixed_ei_not_less_pattern_diff"]:
        classification = "nonplastic_fixed_ei_sufficient"
    elif flags["no_recurrence_not_less_pattern_diff"]:
        classification = "residual_no_recurrence_sufficient"
    elif (
        flags["candidate_strength_matched_pattern_diff_pairs"] < min_diff_pairs
        or flags["candidate_strength_matched_pattern_diff_seeds"] < min_diff_seeds
    ):
        classification = "unresolved_insufficient_strength_matched_evidence"
    elif flags["fixed_pattern_or_settling_sufficient"]:
        classification = "fixed_oscillation_or_settling_sufficient"
    else:
        classification = "physical_pathway_candidate_unresolved_not_cognition"

    # Also report noise-condition flags without changing classification rule.
    noise_flags = {
        "candidate_late_noise_trials_with_event": int(trial_summary["plastic_ei"]["quiet_noise"]["late"]["trials_with_event"]),
        "candidate_late_noise_strength_matched_pattern_diff_pairs": int(_cand("plastic_ei", "quiet_noise")["strength_equal_pattern_diff"]),
        "fixed_ei_late_noise_strength_matched_pattern_diff_pairs": int(_cand("fixed_ei", "quiet_noise")["strength_equal_pattern_diff"]),
        "no_recurrence_late_noise_strength_matched_pattern_diff_pairs": int(_cand("no_recurrence", "quiet_noise")["strength_equal_pattern_diff"]),
        "linear_decay_late_noise_to_aftereffect_ratio_median": trial_summary["linear_decay"]["quiet_noise"]["late"].get(
            "linear_late_to_aftereffect_ratio_median"
        ),
    }

    return {
        "analysis_id": "exp04_activity_screen_v1_analysis",
        "screen_id": cfg["screen_id"],
        "config_sha256": cfg_sha,
        "raw_manifest_sha256": sha256_bytes((raw / "manifest.json").read_bytes()),
        "raw_trial_count": len(records),
        "denominators": {
            "seeds": len(seeds),
            "stimuli": len(stimuli),
            "mechanisms": len(mechanisms),
            "trials_total": len(records),
            "quiet_condition_trials_total": len(records) * 2,
            "pairs_total_per_mechanism_condition_segment": len(seeds) * len(list(itertools.combinations(stimuli, 2))),
        },
        "criteria": {
            "pattern_distance_threshold": dist_thr,
            "linear_strength_rel_tol": linear_tol,
            "fixed_pattern_dominant_fraction": fixed_dom_thr,
            "min_strength_matched_pattern_diff_pairs": min_diff_pairs,
            "min_seeds_with_pattern_diff": min_diff_seeds,
            "quiet_segments": {"aftereffect": "steps 0..7", "late": "steps 8..63", "full": "steps 0..63"},
        },
        "trial_summary": trial_summary,
        "pair_summary": pair_summary,
        "candidate_vs_controls": {
            "focus": "quiet_zero / late (zero new input, zero noise, after aftereffect_steps)",
            "flags": flags,
            "late_noise_flags": noise_flags,
            "screen_classification": classification,
            "interpretation_limit": (
                "Descriptive physical-pathway screen only. No 9B was run; no cognitive, memory, "
                "interest, or autonomy claim. If simpler decay/fixed oscillation/no-plasticity/no-recurrence "
                "controls suffice, the screen stops there."
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only analysis of exp04_activity_screen raw output")
    parser.add_argument("--raw-dir", default=str(Path(__file__).resolve().parents[1] / "raw"))
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "screen_config.json"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "analysis.json"))
    args = parser.parse_args(argv)
    result = analyze(args.raw_dir, args.config)
    out = Path(args.out).resolve()
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "analysis_out": str(out),
        "screen_classification": result["candidate_vs_controls"]["screen_classification"],
        "flags": result["candidate_vs_controls"]["flags"],
        "late_noise_flags": result["candidate_vs_controls"]["late_noise_flags"],
        "denominators": result["denominators"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
