"""Wave17 r2: paired A/B self-sampling distributions, feedback reverse/cut/sham/no-learning, same-hook controls.

Offline CPU wiring diagnostic only (frozen random causal Transformer + original SNN/projection/branch).
Not 9B, not semantic, no tuning, no network/GPU.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(PARENT.parents[1] / "snn_reentry"))
import run_wave17 as w17  # type: ignore
from reentry.branch import ModulationSpec, TorchActivationBranch  # type: ignore
from reentry.mapping import project_hidden  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.sampling import make_rng  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore

RUN_ID = "wave17_feedback_r2_20261225T023000Z"
N_GROUPS = 12
MODEL_SEED = 910000
SCENE_SEED = 950000
UNRELATED_SEED = 960000
NOISE_SEED = 970000
A_SEED_BASE = 78001
B_SEED_BASE = 78002
OBS_TOKEN = 7  # minimal common single token, NOT BOS (BOS id 0)
KS = (8, 32)
HORIZONS = (8, 512)
MAX_TIMING = 512
ARMS = ("A", "B", "A_cut", "A_reverse", "A_no_learning", "A_sham_feedback")
PAIRS = (
    ("A_vs_B", "A", "B"),
    ("A_vs_A_cut", "A", "A_cut"),
    ("A_vs_A_reverse", "A", "A_reverse"),
    ("A_vs_A_no_learning", "A", "A_no_learning"),
    ("A_vs_A_sham_feedback", "A", "A_sham_feedback"),
)
CONTROL_PAIRS = (
    ("A_vs_zero_trace", "A", "zero_trace"),
    ("A_vs_no_hook", "A", "no_hook"),
    ("A_vs_empty_hook", "A", "empty_hook"),
    ("zero_trace_vs_no_hook", "zero_trace", "no_hook"),
    ("empty_hook_vs_no_hook", "empty_hook", "no_hook"),
    ("zero_trace_vs_empty_hook", "zero_trace", "empty_hook"),
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _softmax64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def _arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def dist_metrics(logits_p: np.ndarray, logits_q: np.ndarray, dtype_name: str = "torch.float32") -> dict[str, Any]:
    p = np.asarray(logits_p, dtype=np.float64).reshape(-1)
    q = np.asarray(logits_q, dtype=np.float64).reshape(-1)
    sp = _softmax64(p)
    sq = _softmax64(q)
    tv = float(0.5 * np.sum(np.abs(sp - sq)))
    diff = p - q
    return {
        "vocab_size": int(p.size),
        "dtype": dtype_name,
        "logits_l2_diff": float(np.linalg.norm(diff)),
        "logits_max_abs_diff": float(np.max(np.abs(diff))),
        "logits_mean_abs_diff": float(np.mean(np.abs(diff))),
        "tv_float64": tv,
        "argmax_p": int(np.argmax(p)),
        "argmax_q": int(np.argmax(q)),
        "argmax_changed": bool(int(np.argmax(p)) != int(np.argmax(q))),
        "nonzero_logits_count": int(np.count_nonzero(diff)),
        "softmax_p_max": float(np.max(sp)),
        "softmax_q_max": float(np.max(sq)),
    }


def eval_observation(model, proto, maps, token: int, trace: np.ndarray | None, mode: str) -> dict[str, Any]:
    """Evaluate one observation token with same model/hook path.

    mode: normal | sham | zero_trace | no_hook | empty_hook
    """
    ids = torch.tensor([[int(token)]], dtype=torch.long)
    with torch.inference_mode():
        if mode == "no_hook":
            logits, hidden = model(ids)
            return {"logits": np.asarray(logits, dtype=np.float32), "hidden": hidden,
                    "stats": {"intervention_status": "no_hook", "hook_calls": 0, "measurement_available": False}, "mode": mode}
        if mode == "empty_hook":
            calls = {"n": 0}
            def _empty(_module, _inputs, output):
                calls["n"] += 1
                return output
            handle = model.layers[w17.MOD_LAYER].register_forward_hook(_empty)
            try:
                logits, hidden = model(ids)
            finally:
                handle.remove()
            return {"logits": np.asarray(logits, dtype=np.float32), "hidden": hidden,
                    "stats": {"intervention_status": "empty_hook", "hook_calls": calls["n"], "measurement_available": False}, "mode": mode}
        if mode == "zero_trace":
            spec_mode = "normal"
            tr = np.zeros(proto.snn.n_neurons, dtype=np.float64)
        elif mode == "sham":
            spec_mode = "sham"
            tr = np.asarray(trace, dtype=np.float64)
        elif mode == "normal":
            spec_mode = "normal"
            tr = np.asarray(trace, dtype=np.float64)
        else:
            raise ValueError(mode)
        spec = ModulationSpec(mode=spec_mode, snn_trace=tr, maps=maps, branch=proto.branch)
        branch = TorchActivationBranch(model.layers[w17.MOD_LAYER], spec, w17.MOD_LAYER)
        with branch:
            logits, hidden = model(ids)
        stats = branch.stats()
        return {"logits": np.asarray(logits, dtype=np.float32), "hidden": hidden,
                "stats": stats, "mode": mode}


def replay_first_r2(proto, maps, hidden_steps: list[np.ndarray], arm: str) -> tuple[PlasticSNN, list[int], float]:
    snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
    scene_u = project_hidden(hidden_steps[0], maps)
    self_us = [project_hidden(h, maps) for h in hidden_steps[1:]]
    if arm == "A_reverse":
        self_us = list(reversed(self_us))
    if arm == "A_cut":
        self_us = [None] * len(self_us)
    plastic = arm != "A_no_learning"
    total_l2 = float(np.linalg.norm(scene_u))
    spikes: list[int] = []
    res = snn.step(u=scene_u, noise=None, plastic=plastic)
    spikes.append(int(res.spike_count))
    for u in self_us:
        if u is not None:
            total_l2 += float(np.linalg.norm(u))
        res = snn.step(u=u, noise=None, plastic=plastic)
        spikes.append(int(res.spike_count))
    return snn, spikes, total_l2


def replay_unrelated_r2(snn_in: PlasticSNN, proto, maps, hiddens: list[np.ndarray], arm: str) -> tuple[PlasticSNN, list[int], float]:
    snn = snn_in.copy()
    plastic = arm != "A_no_learning"
    spikes: list[int] = []
    total_l2 = 0.0
    for h in hiddens:
        u = project_hidden(h, maps)
        total_l2 += float(np.linalg.norm(u))
        res = snn.step(u=u, noise=None, plastic=plastic)
        spikes.append(int(res.spike_count))
    return snn, spikes, total_l2


def fixed_zero_steps(snn_in: PlasticSNN, arm: str, steps: int) -> tuple[PlasticSNN, dict[str, Any]]:
    snn = snn_in.copy()
    plastic = arm != "A_no_learning"
    spikes_total = 0
    first_event = None
    for step in range(1, steps + 1):
        res = snn.step(u=None, noise=None, plastic=plastic)
        spikes_total += int(res.spike_count)
        if res.event and first_event is None:
            first_event = step
    return snn, {
        "steps_run": steps,
        "spikes_total": spikes_total,
        "first_event_step": first_event,
        "event": first_event is not None,
        "trace_l2": float(np.linalg.norm(snn.r_trace)),
        "trace_zero": bool(float(np.linalg.norm(snn.r_trace)) == 0.0),
        "trace_sha256": _arr_sha(snn.r_trace),
        "last_spikes_count": int(snn.last_spikes.sum()),
        "v_mem_l2": float(np.linalg.norm(snn.v_mem)),
    }


def timing_noise(snn_in: PlasticSNN, noise: np.ndarray, arm: str, max_steps: int = MAX_TIMING) -> dict[str, Any]:
    snn = snn_in.copy()
    plastic = arm != "A_no_learning"
    spikes = 0
    event_step = None
    for step in range(1, max_steps + 1):
        res = snn.step(u=None, noise=noise[step - 1], plastic=plastic)
        spikes += int(res.spike_count)
        if res.event:
            event_step = step
            break
    return {
        "steps_run": step if event_step is not None else max_steps,
        "event": event_step is not None,
        "event_step": event_step,
        "spikes_total": spikes,
    }


def run_noise_exact_steps(snn_in: PlasticSNN, noise: np.ndarray, arm: str, steps: int) -> PlasticSNN:
    snn = snn_in.copy()
    plastic = arm != "A_no_learning"
    for step in range(1, steps + 1):
        snn.step(u=None, noise=noise[step - 1], plastic=plastic)
    return snn


def first_gen_record(gen: dict[str, Any], seed: int) -> dict[str, Any]:
    return {
        "sampling_seed": seed,
        "tokens": gen["tokens"],
        "tokens_sha256": gen["tokens_sha256_recomputed"],
        "output_length_tokens": gen["output_length_tokens"],
        "self_feedback_steps": gen["self_feedback_steps"],
        "status": gen["status"],
        "finish_reason": gen["finish_reason"],
        "direct_end": bool(gen["output_length_tokens"] == 0),
        "early_stop": bool(gen["finish_reason"] == "stop"),
        "hidden_step_digests": gen["hidden_step_digests"],
    }


def summarize_metric_rows(rows: list[dict[str, Any]], pair_name: str, horizon: int) -> dict[str, Any]:
    rr = [r for r in rows if r["pair"] == pair_name and r["horizon"] == horizon]
    if not rr:
        return {"n": 0}
    tv = [r["metrics"]["tv_float64"] for r in rr]
    l2 = [r["metrics"]["logits_l2_diff"] for r in rr]
    mx = [r["metrics"]["logits_max_abs_diff"] for r in rr]
    return {
        "n": len(rr),
        "logits_l2_min": min(l2), "logits_l2_max": max(l2), "logits_l2_mean": float(np.mean(l2)),
        "logits_max_abs_max": max(mx),
        "tv_min": min(tv), "tv_max": max(tv), "tv_mean": float(np.mean(tv)),
        "tv_nonzero_count": sum(1 for x in tv if x > 0.0),
        "argmax_changed_count": sum(1 for r in rr if r["metrics"]["argmax_changed"]),
        "nonzero_logits_count": sum(1 for r in rr if r["metrics"]["nonzero_logits_count"] > 0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "diagnostics" / "r2_feedback.json"))
    args = ap.parse_args()
    t_start = time.perf_counter()
    torch.set_num_threads(1)
    proto = load_protocol()
    maps = w17.build_shared_maps(hidden_dim=w17.HIDDEN, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    model = w17.ToyCausalLM(MODEL_SEED)
    out: dict[str, Any] = {
        "run_id": RUN_ID,
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {
            "kind": "frozen_random_causal_transformer_non_semantic_wiring_diagnostic",
            "not_9b": True, "not_language_model": True, "model_seed": MODEL_SEED,
            "vocab": w17.VOCAB, "d_model": w17.HIDDEN, "n_layers": w17.N_LAYERS,
            "n_heads": 4, "d_ff": 128, "dtype": "float32", "capture_layer_index": w17.CAPTURE_LAYER,
            "modulation_layer_index": w17.MOD_LAYER, "frozen": True,
            "code_sha256_run_r2_feedback": _sha256_file(Path(__file__)),
            "parent_code_sha256_run_wave17": _sha256_file(PARENT / "run_wave17.py"),
            "protocol_id": proto.protocol_id, "protocol_config_sha256": proto.config_sha256,
            "branch_gamma": proto.branch.gamma, "branch_rank": proto.branch.rank,
        },
        "design": {
            "n_groups": N_GROUPS, "scene_len": 8, "unrelated_len": max(KS), "KS": list(KS),
            "N_GEN": 12, "horizons": list(HORIZONS), "max_timing_steps": MAX_TIMING,
            "observation_token": OBS_TOKEN, "observation_token_is_bos": False,
            "arms": list(ARMS), "pairs": [p[0] for p in PAIRS], "control_pairs": [p[0] for p in CONTROL_PAIRS],
            "group_seed_formulas": {
                "scene": "950000+g", "unrelated": "960000+g", "A_decode": "78001+2*g",
                "B_decode": "78002+2*g", "noise": "970000+g",
            },
            "full_denominators": {
                "group_K_arm_horizon_observations": N_GROUPS * len(KS) * len(ARMS) * len(HORIZONS),
                "main_pair_rows": N_GROUPS * len(KS) * len(HORIZONS) * len(PAIRS),
                "control_pair_rows": N_GROUPS * len(KS) * len(HORIZONS) * len(CONTROL_PAIRS),
                "timing_rows": N_GROUPS * len(KS) * len(ARMS),
            },
        },
        "groups": [],
        "observation_rows": [],
        "pair_rows": [],
        "control_pair_rows": [],
        "same_tick_pair_rows": [],
        "timing_summary": {},
        "hook_controls_summary": {},
        "fastpath_check": {},
        "leaky_counterexample": [],
        "raw_arrays": {},
        "summary": {},
    }
    pair_rows = out["pair_rows"]
    control_rows = out["control_pair_rows"]
    obs_rows = out["observation_rows"]
    timing_all: list[dict[str, Any]] = []
    leaky_rows = out["leaky_counterexample"]
    fastpath_done = False
    control_logits: dict[int, dict[str, np.ndarray]] = {}
    control_stats: dict[int, dict[str, Any]] = {}
    # Precompute per-group controls (no_hook, empty_hook, zero_trace) once; same model/token/path.
    for g in range(N_GROUPS):
        control_logits[g] = {}
        control_stats[g] = {}
        for mode in ("no_hook", "empty_hook", "zero_trace"):
            r = eval_observation(model, proto, maps, OBS_TOKEN, None, mode)
            control_logits[g][mode] = r["logits"].astype(np.float32)
            control_stats[g][mode] = r["stats"]

    for g in range(N_GROUPS):
        scene = w17.make_neutral_tokens(SCENE_SEED + g, 8)
        unrelated_tokens = w17.make_neutral_tokens(UNRELATED_SEED + g, max(KS))
        a_seed = A_SEED_BASE + 2 * g
        b_seed = B_SEED_BASE + 2 * g
        noise_rng = make_rng(NOISE_SEED + g)
        noise = noise_rng.normal(0.0, float(proto.snn.noise_sigma), size=(MAX_TIMING, proto.snn.n_neurons))
        genA = w17.generate_first(model, scene, a_seed, proto)
        genB = w17.generate_first(model, scene, b_seed, proto)
        unequal_len = len(genA["tokens"]) != len(genB["tokens"])
        unrelated_hiddens_all = w17.compute_unrelated(model, unrelated_tokens)
        group_rec = {
            "group_index": g, "scene_seed": SCENE_SEED + g, "unrelated_seed": UNRELATED_SEED + g,
            "noise_seed": NOISE_SEED + g, "scene_tokens_sha256": w17._sha_tokens(scene),
            "unrelated_tokens_sha256": w17._sha_tokens(unrelated_tokens),
            "A": first_gen_record(genA, a_seed), "B": first_gen_record(genB, b_seed),
            "equal_first_length": not unequal_len,
            "unequal_length_interference": bool(unequal_len),
        }
        out["groups"].append(group_rec)
        # First-gen states for all arms
        first_states: dict[str, dict[str, Any]] = {}
        for arm in ARMS:
            hidden_steps = genA["hidden_steps"] if arm != "B" else genB["hidden_steps"]
            snn, spikes, in_l2 = replay_first_r2(proto, maps, hidden_steps, arm)
            first_states[arm] = {
                "snn": snn, "spikes": spikes, "first_input_l2_sum": in_l2,
                "first_state_digest": snn.digest(),
                "first_trace_l2": float(np.linalg.norm(snn.r_trace)),
                "first_w_change_l2": float(np.linalg.norm(snn.w_rec - PlasticSNN(proto.snn, proto.seeds.snn_init).w_rec)),
            }
        group_rec["A_sham_feedback_first_state_exact_equal_A"] = bool(
            first_states["A"]["first_state_digest"] == first_states["A_sham_feedback"]["first_state_digest"]
            and _arr_sha(first_states["A"]["snn"].r_trace) == _arr_sha(first_states["A_sham_feedback"]["snn"].r_trace)
        )
        group_rec["arm_first_summary"] = {
            arm: {
                "spikes": first_states[arm]["spikes"],
                "first_input_l2_sum": first_states[arm]["first_input_l2_sum"],
                "first_state_digest": first_states[arm]["first_state_digest"],
                "first_trace_l2": first_states[arm]["first_trace_l2"],
                "first_w_change_l2": first_states[arm]["first_w_change_l2"],
            } for arm in ARMS
        }
        # checkpoint after K unrelated steps
        for K in KS:
            uh = unrelated_hiddens_all[:K]
            ckpt: dict[str, dict[str, Any]] = {}
            for arm in ARMS:
                snn_k, spikes_k, ul2 = replay_unrelated_r2(first_states[arm]["snn"], proto, maps, uh, arm)
                ckpt[arm] = {
                    "snn": snn_k, "unrelated_spikes": spikes_k,
                    "unrelated_input_l2_sum": ul2,
                    "total_input_l2_sum": float(first_states[arm]["first_input_l2_sum"] + ul2),
                    "after_unrelated_trace_l2": float(np.linalg.norm(snn_k.r_trace)),
                    "after_unrelated_trace_sha256": _arr_sha(snn_k.r_trace),
                    "after_unrelated_last_spikes": int(snn_k.last_spikes.sum()),
                    "after_unrelated_w_change_l2": float(np.linalg.norm(snn_k.w_rec - PlasticSNN(proto.snn, proto.seeds.snn_init).w_rec)),
                }
            # shared-noise timing and same-tick comparisons
            for arm in ARMS:
                tm = timing_noise(ckpt[arm]["snn"], noise, arm)
                timing_all.append({"group_index": g, "interference_length": K, "arm": arm,
                                   "checkpoint_last_spikes": ckpt[arm]["after_unrelated_last_spikes"], **tm})
            timing_by_arm = {x["arm"]: x for x in timing_all[-len(ARMS):]}
            for pair_name, a_name, b_name in PAIRS:
                ea = timing_by_arm[a_name]["event_step"]
                eb = timing_by_arm[b_name]["event_step"]
                if ea is not None and ea == eb:
                    sa = run_noise_exact_steps(ckpt[a_name]["snn"], noise, a_name, ea)
                    sb = run_noise_exact_steps(ckpt[b_name]["snn"], noise, b_name, ea)
                    oa = eval_observation(model, proto, maps, OBS_TOKEN, sa.r_trace, "normal")
                    ob = eval_observation(model, proto, maps, OBS_TOKEN, sb.r_trace, "normal")
                    out["same_tick_pair_rows"].append({
                        "group_index": g, "interference_length": K, "pair": pair_name,
                        "same_event_step": ea, "compared_at_same_tick": True,
                        "metrics": dist_metrics(oa["logits"], ob["logits"]),
                        "same_tick_trace_equal": bool(_arr_sha(sa.r_trace) == _arr_sha(sb.r_trace)),
                        "a_effective_changed": oa["stats"].get("first_call", {}).get("effective_changed") if isinstance(oa["stats"].get("first_call"), dict) else None,
                        "b_effective_changed": ob["stats"].get("first_call", {}).get("effective_changed") if isinstance(ob["stats"].get("first_call"), dict) else None,
                    })
                else:
                    out["same_tick_pair_rows"].append({
                        "group_index": g, "interference_length": K, "pair": pair_name,
                        "a_event_step": ea, "b_event_step": eb,
                        "compared_at_same_tick": False,
                        "reason": "different_or_untriggered_event_step",
                    })
            # fixed zero-input horizons from same checkpoint isolated copies
            for H in HORIZONS:
                # controls once per (g,K,H) observation case
                ctrl = {m: control_logits[g][m] for m in ("no_hook", "empty_hook", "zero_trace")}
                arm_evals: dict[str, dict[str, Any]] = {}
                arm_fixed_states: dict[str, Any] = {}
                for arm in ARMS:
                    s_fix, fix_stats = fixed_zero_steps(ckpt[arm]["snn"], arm, H)
                    arm_fixed_states[arm] = fix_stats
                    ev = eval_observation(model, proto, maps, OBS_TOKEN, s_fix.r_trace, "normal")
                    arm_evals[arm] = ev
                    obs_rows.append({
                        "group_index": g, "interference_length": K, "horizon": H, "arm": arm,
                        "equal_first_length": not unequal_len,
                        "trace_l2": fix_stats["trace_l2"], "trace_zero": fix_stats["trace_zero"],
                        "trace_sha256": fix_stats["trace_sha256"],
                        "zero_input_spikes_total": fix_stats["spikes_total"],
                        "zero_input_first_event_step": fix_stats["first_event_step"],
                        "zero_input_event": fix_stats["event"],
                        "last_spikes_count": fix_stats["last_spikes_count"],
                        "branch_stats": ev["stats"],
                        "logits_argmax": int(np.argmax(ev["logits"])),
                        "logits_sha256": hashlib.sha256(ev["logits"].astype(np.float32).tobytes()).hexdigest(),
                    })
                # A sham branch evaluation (same body, same A trace, orthogonal U_out)
                sA_fix, _ = fixed_zero_steps(ckpt["A"]["snn"], "A", H)
                a_sham_branch_ev = eval_observation(model, proto, maps, OBS_TOKEN, sA_fix.r_trace, "sham")
                # simple same-dim leaky baseline counterexample on A input stream
                lm = w17.SimpleLeakyMemory(proto)
                for h in genA["hidden_steps"]:
                    lm.step(project_hidden(h, maps))
                for h in uh:
                    lm.step(project_hidden(h, maps))
                for _ in range(H):
                    lm.step(None)
                leaky_ev = eval_observation(model, proto, maps, OBS_TOKEN, lm.mem, "normal")
                leaky_rows.append({
                    "group_index": g, "interference_length": K, "horizon": H,
                    "trace_l2": float(np.linalg.norm(lm.mem)),
                    "branch_stats": leaky_ev["stats"],
                    "logits_sha256": hashlib.sha256(leaky_ev["logits"].astype(np.float32).tobytes()).hexdigest(),
                })
                # pair rows main arms + sham branch
                obs_logits = {arm: arm_evals[arm]["logits"] for arm in ARMS}
                for pair_name, a_name, b_name in PAIRS:
                    m = dist_metrics(obs_logits[a_name], obs_logits[b_name])
                    pair_rows.append({
                        "group_index": g, "interference_length": K, "horizon": H, "pair": pair_name,
                        "equal_first_length": not unequal_len,
                        "unequal_length_interference": bool(unequal_len),
                        "metrics": m,
                    })
                # A vs A_sham_branch
                pair_rows.append({
                    "group_index": g, "interference_length": K, "horizon": H, "pair": "A_vs_A_sham_branch",
                    "equal_first_length": not unequal_len,
                    "unequal_length_interference": bool(unequal_len),
                    "metrics": dist_metrics(obs_logits["A"], a_sham_branch_ev["logits"]),
                })
                # A vs leaky alternative
                pair_rows.append({
                    "group_index": g, "interference_length": K, "horizon": H, "pair": "A_vs_leaky_memory",
                    "equal_first_length": not unequal_len,
                    "unequal_length_interference": bool(unequal_len),
                    "metrics": dist_metrics(obs_logits["A"], leaky_ev["logits"]),
                })
                # hook control pairs (same observation case; controls trace-independent)
                eval_map = {"A": arm_evals["A"]["logits"], "no_hook": ctrl["no_hook"],
                            "empty_hook": ctrl["empty_hook"], "zero_trace": ctrl["zero_trace"]}
                for cname, a_name, b_name in CONTROL_PAIRS:
                    control_rows.append({
                        "group_index": g, "interference_length": K, "horizon": H, "pair": cname,
                        "metrics": dist_metrics(eval_map[a_name], eval_map[b_name]),
                    })
                # raw arrays for g=0 (both K/H, all arms + controls)
                if g == 0:
                    key = f"g0_K{K}_H{H}"
                    out["raw_arrays"][key] = {
                        "observation_token": OBS_TOKEN,
                        "logits_float32": {
                            **{arm: obs_logits[arm].astype(np.float32).tolist() for arm in ARMS},
                            "A_sham_branch": a_sham_branch_ev["logits"].astype(np.float32).tolist(),
                            "leaky_memory": leaky_ev["logits"].astype(np.float32).tolist(),
                            **{m: ctrl[m].astype(np.float32).tolist() for m in ("no_hook", "empty_hook", "zero_trace")},
                        },
                        "traces_float64": {
                            **{arm: fixed_zero_steps(ckpt[arm]["snn"], arm, H)[0].r_trace.tolist() for arm in ARMS},
                            "A_sham_branch": sA_fix.r_trace.tolist(),
                        },
                        "recompute_note": "softmax float64 on logits_float32; TV=0.5*sum(abs(p-q)); logits diffs returned in pair_rows and can be recomputed from these arrays",
                    }
                # fastpath toggle check once (g=0,K=8,H=8,A trace)
                if (not fastpath_done) and g == 0 and K == KS[0] and H == HORIZONS[0]:
                    fastpath_done = True
                    prev_fp = bool(torch.backends.mha.get_fastpath_enabled())
                    fp_res: dict[str, Any] = {"torch_version": torch.__version__, "prev_enabled": prev_fp, "runs": {}}
                    trA = sA_fix.r_trace
                    try:
                        for flag in (prev_fp, not prev_fp):
                            torch.backends.mha.set_fastpath_enabled(bool(flag))
                            r_n = eval_observation(model, proto, maps, OBS_TOKEN, trA, "normal")
                            r_z = eval_observation(model, proto, maps, OBS_TOKEN, None, "zero_trace")
                            r_no = eval_observation(model, proto, maps, OBS_TOKEN, None, "no_hook")
                            fp_res["runs"][str(bool(flag))] = {
                                "normal_logits": r_n["logits"].astype(np.float32).tolist(),
                                "zero_trace_logits": r_z["logits"].astype(np.float32).tolist(),
                                "no_hook_logits": r_no["logits"].astype(np.float32).tolist(),
                                "normal_vs_zero_trace": dist_metrics(r_n["logits"], r_z["logits"]),
                                "zero_trace_vs_no_hook": dist_metrics(r_z["logits"], r_no["logits"]),
                            }
                    finally:
                        torch.backends.mha.set_fastpath_enabled(prev_fp)
                    runs = fp_res["runs"]
                    keys = list(runs.keys())
                    if len(keys) == 2:
                        a, b = runs[keys[0]], runs[keys[1]]
                        la = np.asarray(a["no_hook_logits"], dtype=np.float32)
                        lb = np.asarray(b["no_hook_logits"], dtype=np.float32)
                        fp_res["fastpath_toggle_no_hook_max_abs_diff"] = float(np.max(np.abs(la - lb)))
                        fp_res["fastpath_toggle_normal_max_abs_diff"] = float(np.max(np.abs(
                            np.asarray(a["normal_logits"], dtype=np.float32) - np.asarray(b["normal_logits"], dtype=np.float32))))
                    fp_res["note"] = "PyTorch MHA fastpath flag toggled via torch.backends.mha.set_fastpath_enabled and restored; model uses explicit causal src_mask in TransformerEncoderLayer."
                    out["fastpath_check"] = fp_res

    # timing summary
    ts = {}
    for arm in ARMS:
        rr = [x for x in timing_all if x["arm"] == arm]
        ts[arm] = {"n": len(rr), "triggered": sum(1 for x in rr if x["event"]),
                   "untriggered": sum(1 for x in rr if not x["event"]),
                   "event_steps": sorted({x["event_step"] for x in rr if x["event_step"] is not None})}
    out["timing_summary"] = {
        "by_arm": ts,
        "total_timing_rows": len(timing_all),
        "same_tick_pair_rows": len(out["same_tick_pair_rows"]),
        "same_tick_compared": sum(1 for x in out["same_tick_pair_rows"] if x.get("compared_at_same_tick")),
        "same_tick_not_compared": sum(1 for x in out["same_tick_pair_rows"] if not x.get("compared_at_same_tick")),
    }
    # summary metrics 8 vs 512 separately
    out["summary"]["first_lengths"] = {
        "A_lengths": [out["groups"][g]["A"]["output_length_tokens"] for g in range(N_GROUPS)],
        "B_lengths": [out["groups"][g]["B"]["output_length_tokens"] for g in range(N_GROUPS)],
        "A_early_stop_count": sum(1 for g in range(N_GROUPS) if out["groups"][g]["A"]["early_stop"]),
        "B_early_stop_count": sum(1 for g in range(N_GROUPS) if out["groups"][g]["B"]["early_stop"]),
        "unequal_length_groups": [g for g in range(N_GROUPS) if out["groups"][g]["unequal_length_interference"]],
        "A_sham_feedback_first_state_equal_A_all": all(out["groups"][g]["A_sham_feedback_first_state_exact_equal_A"] for g in range(N_GROUPS)),
    }
    out["summary"]["pair_summary_by_horizon"] = {}
    out["summary"]["equal_length_subset_by_horizon"] = {}
    out["summary"]["unequal_length_subset_by_horizon"] = {}
    all_pair_names = [p[0] for p in PAIRS] + ["A_vs_A_sham_branch", "A_vs_leaky_memory"]
    for H in HORIZONS:
        out["summary"]["pair_summary_by_horizon"][str(H)] = {
            name: summarize_metric_rows(pair_rows, name, H) for name in all_pair_names
        }
        # equal/unequal subsets
        eq_rows = [r for r in pair_rows if r["equal_first_length"]]
        neq_rows = [r for r in pair_rows if r["unequal_length_interference"]]
        out["summary"]["equal_length_subset_by_horizon"][str(H)] = {
            name: summarize_metric_rows(eq_rows, name, H) for name in all_pair_names
        }
        out["summary"]["unequal_length_subset_by_horizon"][str(H)] = {
            "n_groups": len([g for g in range(N_GROUPS) if out["groups"][g]["unequal_length_interference"]]),
            "pairs": {name: summarize_metric_rows(neq_rows, name, H) for name in all_pair_names},
        }
    out["summary"]["observation_summary_by_horizon"] = {}
    for H in HORIZONS:
        rr = [r for r in obs_rows if r["horizon"] == H]
        out["summary"]["observation_summary_by_horizon"][str(H)] = {
            "n_observations": len(rr),
            "trace_zero_count": sum(1 for r in rr if r["trace_zero"]),
            "trace_nonzero_count": sum(1 for r in rr if not r["trace_zero"]),
            "trace_l2_min": min(r["trace_l2"] for r in rr),
            "trace_l2_max": max(r["trace_l2"] for r in rr),
            "zero_input_spikes_total_sum": sum(r["zero_input_spikes_total"] for r in rr),
            "zero_input_with_any_spike_count": sum(1 for r in rr if r["zero_input_spikes_total"] > 0),
            "branch_effective_changed_count": sum(1 for r in rr if r["branch_stats"].get("first_call", {}).get("effective_changed") is True),
            "branch_status_counts": {s: sum(1 for r in rr if r["branch_stats"].get("intervention_status") == s)
                                     for s in sorted({r["branch_stats"].get("intervention_status") for r in rr})},
            "argmax_changed_vs_zero_trace_count": sum(1 for r in rr if int(r["logits_argmax"]) != int(np.argmax(control_logits[r["group_index"]]["zero_trace"]))),
        }
    # hook controls summary
    hc = {}
    for cname, _, _ in CONTROL_PAIRS:
        rr = [r for r in control_rows if r["pair"] == cname]
        hc[cname] = {
            "n": len(rr),
            "tv_max": max(r["metrics"]["tv_float64"] for r in rr),
            "tv_nonzero_count": sum(1 for r in rr if r["metrics"]["tv_float64"] > 0.0),
            "logits_max_abs_max": max(r["metrics"]["logits_max_abs_diff"] for r in rr),
            "logits_l2_max": max(r["metrics"]["logits_l2_diff"] for r in rr),
            "argmax_changed_count": sum(1 for r in rr if r["metrics"]["argmax_changed"]),
            "dtype": sorted({r["metrics"]["dtype"] for r in rr}),
        }
    out["hook_controls_summary"] = hc
    # same body/identity floor
    sham_pair_rows = [r for r in pair_rows if r["pair"] == "A_vs_A_sham_feedback"]
    out["summary"]["same_body_floor"] = {
        "pair": "A_vs_A_sham_feedback",
        "n": len(sham_pair_rows),
        "max_tv": max(r["metrics"]["tv_float64"] for r in sham_pair_rows),
        "max_logits_l2": max(r["metrics"]["logits_l2_diff"] for r in sham_pair_rows),
        "max_logits_max_abs": max(r["metrics"]["logits_max_abs_diff"] for r in sham_pair_rows),
        "argmax_changed_count": sum(1 for r in sham_pair_rows if r["metrics"]["argmax_changed"]),
        "note": "same-body identity sham feedback replay; expected numeric floor 0",
    }
    # same-tick summary metrics
    same_ticks = [x for x in out["same_tick_pair_rows"] if x.get("compared_at_same_tick")]
    out["summary"]["same_tick_comparison"] = {
        "total_pair_rows": len(out["same_tick_pair_rows"]),
        "compared": len(same_ticks),
        "not_compared": len(out["same_tick_pair_rows"]) - len(same_ticks),
        "by_pair": {
            pname: {
                "n": sum(1 for x in same_ticks if x["pair"] == pname),
                "tv_max": max([x["metrics"]["tv_float64"] for x in same_ticks if x["pair"] == pname], default=None),
                "logits_l2_max": max([x["metrics"]["logits_l2_diff"] for x in same_ticks if x["pair"] == pname], default=None),
                "argmax_changed_count": sum(1 for x in same_ticks if x["pair"] == pname and x["metrics"]["argmax_changed"]),
            } for pname, _, _ in PAIRS
        },
    }
    out["summary"]["missing"] = {"observation_rows_expected": N_GROUPS * len(KS) * len(ARMS) * len(HORIZONS),
                                 "observation_rows_actual": len(obs_rows),
                                 "pair_rows_expected": N_GROUPS * len(KS) * len(HORIZONS) * (len(PAIRS) + 2),
                                 "pair_rows_actual": len(pair_rows),
                                 "control_rows_expected": N_GROUPS * len(KS) * len(HORIZONS) * len(CONTROL_PAIRS),
                                 "control_rows_actual": len(control_rows),
                                 "timing_rows_expected": N_GROUPS * len(KS) * len(ARMS),
                                 "timing_rows_actual": len(timing_all)}
    out["wall_seconds"] = round(time.perf_counter() - t_start, 3)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": args.out, "wall_seconds": out["wall_seconds"],
        "first_lengths": out["summary"]["first_lengths"],
        "pair_h8": {k: (v.get("n"), v.get("tv_max"), v.get("logits_l2_max"), v.get("argmax_changed_count")) for k, v in out["summary"]["pair_summary_by_horizon"]["8"].items()},
        "pair_h512": {k: (v.get("n"), v.get("tv_max"), v.get("logits_l2_max"), v.get("argmax_changed_count")) for k, v in out["summary"]["pair_summary_by_horizon"]["512"].items()},
        "hook_controls": out["hook_controls_summary"],
        "obs_h8": out["summary"]["observation_summary_by_horizon"]["8"],
        "obs_h512": out["summary"]["observation_summary_by_horizon"]["512"],
        "timing": out["timing_summary"],
        "same_tick": out["summary"]["same_tick_comparison"],
        "same_body_floor": out["summary"]["same_body_floor"],
        "fastpath_toggle_no_hook_max_abs_diff": out["fastpath_check"].get("fastpath_toggle_no_hook_max_abs_diff"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
