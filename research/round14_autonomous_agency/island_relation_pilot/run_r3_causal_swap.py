"""Causal swap isolation probe (r3): freeze fast state, theta, and ALL learning during observation.

Alters the observation rule relative to natural evolution (obs_plastic=False throughout
the 256-step x 64-stream common-noise observation window) to answer strictly:
  Does swapping ONLY the learned recurrent matrix W (ordered <-> reversed <-> initial)
  suffice to change subsequent spontaneous spike activity (bit-for-bit, first-spike step,
  and directional readout)?

All paths are passed via CLI arguments. Forces CPU-only, offline, <=3 threads.
Refuses overwriting non-empty --out-dir.
"""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
sys.dont_write_bytecode = True

import argparse
import datetime as dt
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ISOLATED_DIR = R14_ROOT / "isolated_life_v1"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(ISOLATED_DIR), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backends import DevQwenBackend, discover_complete_qwen_snapshot  # type: ignore
from envs_zh import ENVS, FWD_PAIRS, REV_PAIRS, build_core_sequences, verify_sequence_invariants
from reentry.mapping import build_shared_maps, project_hidden  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from relation_proto import (
    HomeostaticSNN,
    _center_and_unit_rows,
    eval_surface_markov_and_recency,
    make_variants,
    probe_evoked_responses,
)
from run_relation_pilot import _encode_sentence_hidden, _feed_event_stream

BRANCH_NAMES: tuple[str, ...] = (
    "keep_ord_W_ord_theta",
    "swap_rev_W_ord_theta",
    "swap_init_W_ord_theta",
    "keep_ord_W_rev_theta",
    "keep_rev_W_rev_theta",
    "always_no_learning",
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _with_swapped_w_theta(base_fast: HomeostaticSNN, w_src: np.ndarray, theta_src: np.ndarray) -> HomeostaticSNN:
    out = base_fast.copy()
    out.snn.w_rec = np.array(w_src, dtype=np.float64, copy=True)
    out.theta = np.array(theta_src, dtype=np.float64, copy=True)
    return out


def _observe_frozen_spikes(
    snn_branch: HomeostaticSNN,
    r_cen: np.ndarray,
    noise_bank: np.ndarray,  # [n_streams, n_steps, n_neurons]
) -> dict[str, Any]:
    """Run all paired noise streams with W and theta strictly FROZEN (plastic=False)."""
    n_streams, n_steps, n_neurons = noise_bank.shape
    w_before = snn_branch.snn.w_rec.copy()
    t_before = snn_branch.theta.copy()
    bits = np.zeros((n_streams, n_steps, n_neurons), dtype=np.uint8)
    first_steps = np.full(n_streams, -1, dtype=np.int32)
    stream_spikes = np.zeros(n_streams, dtype=np.int32)
    stream_lag1 = np.zeros(n_streams, dtype=np.float64)
    stream_pairs = np.zeros(n_streams, dtype=np.int32)

    for s_idx in range(n_streams):
        work = snn_branch.copy()
        prev_s: np.ndarray | None = None
        bias_sum = 0.0
        pair_cnt = 0
        for t in range(n_steps):
            res = work.step(u=None, noise=noise_bank[s_idx, t], plastic=False)
            spk_b = res.spikes
            spk_c = int(res.spike_count)
            if spk_c > 0:
                bits[s_idx, t] = spk_b.astype(np.uint8)
                stream_spikes[s_idx] += spk_c
                if first_steps[s_idx] < 0:
                    first_steps[s_idx] = t + 1  # 1-indexed step
            spk_f = spk_b.astype(np.float64)
            if prev_s is not None and (spk_c > 0 or np.any(prev_s > 0.0)):
                p_prev = r_cen @ prev_s
                p_curr = r_cen @ spk_f
                fwd = float(np.mean([p_curr[j] * p_prev[i] for i, j in FWD_PAIRS]))
                rev = float(np.mean([p_curr[j] * p_prev[i] for i, j in REV_PAIRS]))
                bias_sum += (fwd - rev)
                pair_cnt += 1
            prev_s = spk_f
        stream_pairs[s_idx] = pair_cnt
        stream_lag1[s_idx] = (bias_sum / pair_cnt) if pair_cnt > 0 else 0.0
        if not np.array_equal(work.snn.w_rec, w_before) or not np.array_equal(work.theta, t_before):
            raise AssertionError("frozen observation mutated W or theta!")

    return {
        "bits": bits,
        "first_steps": first_steps,
        "stream_spikes": stream_spikes,
        "stream_lag1": stream_lag1,
        "stream_pairs": stream_pairs,
    }


def _compare_pair(res_a: dict[str, Any], res_b: dict[str, Any]) -> dict[str, Any]:
    ba, bb = res_a["bits"], res_b["bits"]
    n_streams = ba.shape[0]
    diff_mask = ba != bb
    any_diff_per_stream = np.any(diff_mask, axis=(1, 2))
    first_diff_steps = []
    for i in range(n_streams):
        if any_diff_per_stream[i]:
            ts = np.flatnonzero(np.any(diff_mask[i], axis=1))
            first_diff_steps.append(int(ts[0]) + 1)
    fa, fb = res_a["first_steps"], res_b["first_steps"]
    trig_a = fa > 0
    trig_b = fb > 0
    both = trig_a & trig_b
    only_a = trig_a & ~trig_b
    only_b = ~trig_a & trig_b
    neither = ~trig_a & ~trig_b
    first_step_diff = int(np.sum(fa[both] != fb[both]))
    return {
        "n_streams": int(n_streams),
        "any_bit_diff_streams": int(np.sum(any_diff_per_stream)),
        "exact_identical_streams": int(n_streams - int(np.sum(any_diff_per_stream))),
        "total_bit_diffs": int(np.sum(diff_mask)),
        "earliest_diff_step": int(min(first_diff_steps)) if first_diff_steps else None,
        "median_first_diff_step": float(np.median(first_diff_steps)) if first_diff_steps else None,
        "both_triggered": int(np.sum(both)),
        "only_a_triggered": int(np.sum(only_a)),
        "only_b_triggered": int(np.sum(only_b)),
        "neither_triggered": int(np.sum(neither)),
        "first_spike_step_diff_among_both": first_step_diff,
        "total_spikes_a": int(np.sum(res_a["stream_spikes"])),
        "total_spikes_b": int(np.sum(res_b["stream_spikes"])),
        "mean_lag1_a": float(np.mean(res_a["stream_lag1"])),
        "mean_lag1_b": float(np.mean(res_b["stream_lag1"])),
        "streams_lag1_a_gt_b": int(np.sum(res_a["stream_lag1"] > res_b["stream_lag1"])),
        "streams_lag1_a_lt_b": int(np.sum(res_a["stream_lag1"] < res_b["stream_lag1"])),
        "streams_lag1_equal": int(np.sum(res_a["stream_lag1"] == res_b["stream_lag1"])),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Causal W/theta swap isolation probe (r3, obs_plastic=False)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--gap-steps", type=int, default=4)
    ap.add_argument("--post-tail-silence", type=int, default=128)
    ap.add_argument("--n-streams", type=int, default=64)
    ap.add_argument("--obs-steps", type=int, default=256)
    ap.add_argument("--noise-seed-base", type=int, default=130000)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    threads = max(1, min(3, int(args.threads)))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)

    out_dir = Path(args.out_dir).resolve()
    for fname in ("r3_summary.json", "r3_env_branch_rows.jsonl", "r3_per_stream_rows.jsonl", "spike_bit_arrays.npz"):
        if (out_dir / fname).exists():
            raise FileExistsError(f"拒绝覆盖既有 r3 输出：{out_dir / fname}")
    out_dir.mkdir(parents=True, exist_ok=True)

    proto = load_protocol()
    snap = discover_complete_qwen_snapshot(args.model_path)
    backend = DevQwenBackend(snap, threads=threads, hf_cache_dir=out_dir / "_hf_offline_env", device="cpu")
    maps = build_shared_maps(hidden_dim=backend.hidden_size, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    layer_idx = int(proto.model.capture_layer_index)
    sigma = float(proto.snn.noise_sigma)
    n_neurons = int(proto.snn.n_neurons)

    # Pre-generate the exact shared paired noise bank [n_streams, obs_steps, n_neurons]
    n_streams = int(args.n_streams)
    obs_steps = int(args.obs_steps)
    noise_bank = np.empty((n_streams, obs_steps, n_neurons), dtype=np.float64)
    for s_idx in range(n_streams):
        rng = np.random.Generator(np.random.PCG64(int(args.noise_seed_base) + s_idx))
        noise_bank[s_idx] = rng.normal(0.0, sigma, size=(obs_steps, n_neurons))

    # Encode 96 unique objective sentences once (frozen layer 18, zero shared mutable state)
    unique_texts: list[str] = []
    seen: set[str] = set()
    for env in ENVS:
        for txt in list(env.core) + list(env.tail) + list(env.isomorphic):
            if txt not in seen:
                seen.add(txt)
                unique_texts.append(txt)
    u_cache: dict[str, list[np.ndarray]] = {}
    for txt in unique_texts:
        hseq = _encode_sentence_hidden(backend, layer_idx, txt)
        u_cache[txt] = [project_hidden(hseq[pos], maps) for pos in range(hseq.shape[0])]
    print(f"[r3] encoded {len(unique_texts)} unique sentences in {time.monotonic() - t0:.1f}s", flush=True)

    variants = make_variants(float(proto.snn.a_plus), float(proto.snn.a_minus))
    base_snn_proto = PlasticSNN(proto.snn, int(proto.seeds.snn_init))

    packed_bits: dict[str, np.ndarray] = {}
    env_rows: list[dict[str, Any]] = []
    stream_rows: list[dict[str, Any]] = []
    empirical_baselines: list[dict[str, Any]] = []

    for env in ENVS:
        seqs = build_core_sequences(cycles=int(args.cycles), shuffle_seed=env.shuffle_seed)
        inv = verify_sequence_invariants(env, seqs)
        core_u = [u_cache[t] for t in env.core]
        tail_list = list(env.tail)
        emp_b = {
            cond: eval_surface_markov_and_recency(
                [env.core[i] for i in seqs[cond]], tail_list, env.core, env.isomorphic
            )
            for cond in ("ordered", "reversed", "shuffled")
        }
        empirical_baselines.append({"env_id": env.env_id, "baselines": emp_b})

        for var in variants:
            snn0 = HomeostaticSNN(base_snn_proto, var)
            w0 = snn0.snn.w_rec.copy()
            t0_theta = snn0.theta.copy()
            r_core_init = probe_evoked_responses(snn0, core_u)
            r_cen = _center_and_unit_rows(r_core_init)

            snn_ord, _info_ord = _feed_event_stream(
                snn0, inv["texts"]["ordered"], u_cache,
                plastic=True, gap_steps=int(args.gap_steps), post_tail_silent_steps=int(args.post_tail_silence),
            )
            snn_rev, _info_rev = _feed_event_stream(
                snn0, inv["texts"]["reversed"], u_cache,
                plastic=True, gap_steps=int(args.gap_steps), post_tail_silent_steps=int(args.post_tail_silence),
            )
            snn_nl, _info_nl = _feed_event_stream(
                snn0, inv["texts"]["ordered"], u_cache,
                plastic=False, gap_steps=int(args.gap_steps), post_tail_silent_steps=int(args.post_tail_silence),
            )

            fast_ref_diff_v_rev = float(np.max(np.abs(snn_ord.snn.v_mem - snn_rev.snn.v_mem)))
            fast_ref_diff_r_rev = float(np.max(np.abs(snn_ord.snn.r_trace - snn_rev.snn.r_trace)))

            branches = {
                "keep_ord_W_ord_theta": _with_swapped_w_theta(snn_ord, snn_ord.snn.w_rec, snn_ord.theta),
                "swap_rev_W_ord_theta": _with_swapped_w_theta(snn_ord, snn_rev.snn.w_rec, snn_ord.theta),
                "swap_init_W_ord_theta": _with_swapped_w_theta(snn_ord, w0, snn_ord.theta),
                "keep_ord_W_rev_theta": _with_swapped_w_theta(snn_ord, snn_ord.snn.w_rec, snn_rev.theta),
                "keep_rev_W_rev_theta": _with_swapped_w_theta(snn_ord, snn_rev.snn.w_rec, snn_rev.theta),
                "always_no_learning": _with_swapped_w_theta(snn_nl, w0, t0_theta),
            }

            results: dict[str, dict[str, Any]] = {}
            for bname, bsnn in branches.items():
                res = _observe_frozen_spikes(bsnn, r_cen, noise_bank)
                results[bname] = res
                packed_bits[f"e{env.env_id}__{var.name}__{bname}"] = np.packbits(res["bits"], axis=None)
                for s_idx in range(n_streams):
                    stream_rows.append({
                        "env_id": env.env_id,
                        "variant": var.name,
                        "branch": bname,
                        "stream_idx": s_idx,
                        "noise_seed": int(args.noise_seed_base) + s_idx,
                        "first_step": int(res["first_steps"][s_idx]) if res["first_steps"][s_idx] > 0 else None,
                        "total_spikes": int(res["stream_spikes"][s_idx]),
                        "lag1_dir_bias": float(res["stream_lag1"][s_idx]),
                        "active_lag1_pairs": int(res["stream_pairs"][s_idx]),
                    })

            comparisons = {
                "ordW_vs_revW_same_theta": _compare_pair(results["keep_ord_W_ord_theta"], results["swap_rev_W_ord_theta"]),
                "ordW_vs_initW_same_theta": _compare_pair(results["keep_ord_W_ord_theta"], results["swap_init_W_ord_theta"]),
                "revW_vs_initW_same_theta": _compare_pair(results["swap_rev_W_ord_theta"], results["swap_init_W_ord_theta"]),
                "ordTheta_vs_revTheta_same_W": _compare_pair(results["keep_ord_W_ord_theta"], results["keep_ord_W_rev_theta"]),
                "ord_full_vs_rev_full_same_fast": _compare_pair(results["keep_ord_W_ord_theta"], results["keep_rev_W_rev_theta"]),
                "ord_full_vs_always_no_learning": _compare_pair(results["keep_ord_W_ord_theta"], results["always_no_learning"]),
                "initW_ordTheta_vs_always_no_learning": _compare_pair(results["swap_init_W_ord_theta"], results["always_no_learning"]),
            }
            branch_stats = {
                bname: {
                    "triggered_streams": int(np.sum(r["first_steps"] > 0)),
                    "untriggered_streams": int(np.sum(r["first_steps"] <= 0)),
                    "total_spikes": int(np.sum(r["stream_spikes"])),
                    "mean_lag1_dir_bias": float(np.mean(r["stream_lag1"])),
                    "mean_first_step_triggered": (
                        float(np.mean(r["first_steps"][r["first_steps"] > 0]))
                        if np.any(r["first_steps"] > 0) else None
                    ),
                }
                for bname, r in results.items()
            }
            env_rows.append({
                "env_id": env.env_id,
                "variant": var.name,
                "w_ord_vs_rev_fro": float(np.linalg.norm(snn_ord.snn.w_rec - snn_rev.snn.w_rec)),
                "w_ord_vs_init_fro": float(np.linalg.norm(snn_ord.snn.w_rec - w0)),
                "theta_ord_vs_rev_l2": float(np.linalg.norm(snn_ord.theta - snn_rev.theta)),
                "theta_ord_l2": float(np.linalg.norm(snn_ord.theta)),
                "fast_ref_v_diff_ord_vs_rev": fast_ref_diff_v_rev,
                "fast_ref_r_diff_ord_vs_rev": fast_ref_diff_r_rev,
                "branch_stats": branch_stats,
                "comparisons": comparisons,
            })
        print(f"[r3] env {env.env_id} done ({time.monotonic() - t0:.1f}s)", flush=True)

    with (out_dir / "r3_env_branch_rows.jsonl").open("w", encoding="utf-8") as f:
        for r in env_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "r3_per_stream_rows.jsonl").open("w", encoding="utf-8") as f:
        for r in stream_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.savez_compressed(out_dir / "spike_bit_arrays.npz", **packed_bits)

    # Aggregate across the 8 surface-text sets
    agg: dict[str, Any] = {}
    for var in variants:
        sub = [r for r in env_rows if r["variant"] == var.name]
        b_agg = {
            bname: {
                "mean_triggered_streams": float(np.mean([r["branch_stats"][bname]["triggered_streams"] for r in sub])),
                "total_untriggered_over_512": int(sum(r["branch_stats"][bname]["untriggered_streams"] for r in sub)),
                "mean_total_spikes": float(np.mean([r["branch_stats"][bname]["total_spikes"] for r in sub])),
                "mean_lag1_dir_bias": float(np.mean([r["branch_stats"][bname]["mean_lag1_dir_bias"] for r in sub])),
            }
            for bname in BRANCH_NAMES
        }
        c_keys = list(sub[0]["comparisons"].keys())
        c_agg = {}
        for ck in c_keys:
            c_agg[ck] = {
                "total_streams": int(sum(r["comparisons"][ck]["n_streams"] for r in sub)),
                "sum_any_bit_diff_streams": int(sum(r["comparisons"][ck]["any_bit_diff_streams"] for r in sub)),
                "sum_exact_identical_streams": int(sum(r["comparisons"][ck]["exact_identical_streams"] for r in sub)),
                "sum_both_triggered": int(sum(r["comparisons"][ck]["both_triggered"] for r in sub)),
                "sum_only_a_triggered": int(sum(r["comparisons"][ck]["only_a_triggered"] for r in sub)),
                "sum_only_b_triggered": int(sum(r["comparisons"][ck]["only_b_triggered"] for r in sub)),
                "sum_neither_triggered": int(sum(r["comparisons"][ck]["neither_triggered"] for r in sub)),
                "sum_first_spike_step_diff_among_both": int(sum(r["comparisons"][ck]["first_spike_step_diff_among_both"] for r in sub)),
                "envs_with_any_bit_diff": int(sum(1 for r in sub if r["comparisons"][ck]["any_bit_diff_streams"] > 0)),
                "envs_lag1_a_gt_b": int(sum(1 for r in sub if r["comparisons"][ck]["mean_lag1_a"] > r["comparisons"][ck]["mean_lag1_b"])),
                "envs_lag1_a_lt_b": int(sum(1 for r in sub if r["comparisons"][ck]["mean_lag1_a"] < r["comparisons"][ck]["mean_lag1_b"])),
                "envs_lag1_equal": int(sum(1 for r in sub if r["comparisons"][ck]["mean_lag1_a"] == r["comparisons"][ck]["mean_lag1_b"])),
                "mean_lag1_a": float(np.mean([r["comparisons"][ck]["mean_lag1_a"] for r in sub])),
                "mean_lag1_b": float(np.mean([r["comparisons"][ck]["mean_lag1_b"] for r in sub])),
            }
        agg[var.name] = {
            "mean_w_ord_vs_rev_fro": float(np.mean([r["w_ord_vs_rev_fro"] for r in sub])),
            "mean_theta_ord_vs_rev_l2": float(np.mean([r["theta_ord_vs_rev_l2"] for r in sub])),
            "branch_agg": b_agg,
            "comparison_agg": c_agg,
        }

    emp_agg = {
        cond: {
            "mean_markov_dir_seen": float(np.mean([e["baselines"][cond]["markov_dir_score_seen"] for e in empirical_baselines])),
            "sum_markov_unseen_hits": int(sum(e["baselines"][cond]["markov_unseen_lookup_hits"] for e in empirical_baselines)),
            "mean_markov_dir_unseen_renamed": float(np.mean([e["baselines"][cond]["markov_dir_score_unseen_renamed"] for e in empirical_baselines])),
            "mean_recency_seen_dir_score": float(np.mean([e["baselines"][cond]["recency_seen_dir_score"] for e in empirical_baselines])),
            "mean_recency_unseen_dir_score": float(np.mean([e["baselines"][cond]["recency_unseen_dir_score"] for e in empirical_baselines])),
            "mean_recency_online_next_accuracy": float(np.mean([e["baselines"][cond]["recency_online_next_accuracy"] for e in empirical_baselines])),
        }
        for cond in ("ordered", "reversed", "shuffled")
    }

    wall_sec = round(time.monotonic() - t0, 3)
    summary = {
        "created_utc": _utc_now(),
        "wall_seconds": wall_sec,
        "device": "cpu",
        "threads": threads,
        "rule_change_note": "Observation period forces plastic=False and frozen theta across ALL 6 branches (causal isolation diagnostic; NOT the original natural plastic path).",
        "structure_note": "8 objective Chinese surface-text sets instantiating ONE 4-state cyclic ring (ordered vs reversed), NOT 8 distinct graph topologies. Shared SNN seed (73501) and shared noise bank (130000..); NOT independent individuals.",
        "model_identity": backend.identity(),
        "frozen_params": {
            "n_surface_sets": len(ENVS),
            "cycles": int(args.cycles),
            "gap_steps": int(args.gap_steps),
            "post_tail_silence": int(args.post_tail_silence),
            "n_streams": n_streams,
            "obs_steps": obs_steps,
            "noise_seed_base": int(args.noise_seed_base),
            "noise_sigma": sigma,
            "obs_plastic": False,
            "variants": [v.__dict__ for v in variants],
        },
        "bit_array_shape_per_key": [n_streams, obs_steps, n_neurons],
        "empirical_baselines_aggregate": emp_agg,
        "empirical_baselines_per_env": empirical_baselines,
        "aggregate_by_variant": agg,
        "files": ["r3_summary.json", "r3_env_branch_rows.jsonl", "r3_per_stream_rows.jsonl", "spike_bit_arrays.npz"],
    }
    (out_dir / "r3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[r3] done in {wall_sec}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(
        "[POLICY BLOCK] 历史 Qwen2.5-0.5B 探针已停用，只保留历史存档供只读审计。"
        " 活动入口仅允许 01-ai/Yi-1.5-9B Base (80d5471b1eae28beae33e06eadbd4b48e74d4ce1)+NF4+核验 v18。"
    )
