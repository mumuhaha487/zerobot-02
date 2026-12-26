"""Offline CPU pilot: do identical events in different temporal order yield
distinct post-silence relational traces (without rewards, labels, or replay)?

All paths are strictly passed via CLI arguments. Forces CPU-only, offline, <=3 threads.
No LLM generation feedback loop is wired in this pilot (purely encoding -> SNN -> silence & readout).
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
from envs_zh import ENVS, build_core_sequences, verify_sequence_invariants
from reentry.mapping import build_shared_maps, project_hidden  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from relation_proto import (
    HomeostaticSNN,
    make_variants,
    markov_and_recency_baselines,
    probe_evoked_responses,
    spontaneous_transition_bias,
    weight_directional_score,
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _encode_sentence_hidden(backend: DevQwenBackend, layer_idx: int, text: str) -> np.ndarray:
    """Single template-free forward pass returning [seq_len, hidden_dim] float64 hidden states."""
    torch = backend.torch
    enc = backend.tokenizer(text, add_special_tokens=False, return_attention_mask=False)
    ids = [int(x) for x in enc["input_ids"]]
    if not ids:
        raise ValueError(f"empty tokenization: {text!r}")
    cap: dict[str, np.ndarray] = {}

    def _hook(_m: Any, _inp: Any, out: Any) -> Any:
        hs = out[0] if isinstance(out, tuple) else out
        cap["h"] = hs[0, :, :].detach().to(dtype=torch.float32, device="cpu").numpy().astype(np.float64)
        return out

    h = backend.layers[int(layer_idx)].register_forward_hook(_hook)
    try:
        with torch.inference_mode():
            dev = next(backend.model.parameters()).device
            t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
            backend.model(input_ids=t_ids, use_cache=False, return_dict=True)
    finally:
        h.remove()
    return cap["h"]


def _feed_event_stream(
    snn_init: HomeostaticSNN,
    event_texts: list[str],
    u_cache: dict[str, list[np.ndarray]],
    *,
    plastic: bool,
    gap_steps: int,
    post_tail_silent_steps: int,
) -> tuple[HomeostaticSNN, dict[str, Any]]:
    work = snn_init.copy()
    w0 = work.snn.w_rec.copy()
    total_spikes = 0
    for txt in event_texts:
        for u in u_cache[txt]:
            r = work.step(u=u, noise=None, plastic=plastic)
            total_spikes += int(r.spike_count)
        for _ in range(int(gap_steps)):
            r = work.step(u=None, noise=None, plastic=plastic)
            total_spikes += int(r.spike_count)
    w_post_tail = work.snn.w_rec.copy()
    silent_spikes = 0
    for _ in range(int(post_tail_silent_steps)):
        r = work.step(u=None, noise=None, plastic=plastic)
        silent_spikes += int(r.spike_count)
    return work, {
        "total_spikes_during_stream": total_spikes,
        "silent_zero_noise_spikes": silent_spikes,
        "delta_w_post_tail_fro": float(np.linalg.norm(w_post_tail - w0)),
        "delta_w_post_silence_fro": float(np.linalg.norm(work.snn.w_rec - w0)),
        "theta_l2_end": float(np.linalg.norm(work.theta)),
        "w_post_tail": w_post_tail,
        "w_post_silence": work.snn.w_rec.copy(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Isolated temporal-order relation pilot (CPU offline)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--gap-steps", type=int, default=4)
    ap.add_argument("--post-tail-silence", type=int, default=128)
    ap.add_argument("--spont-noise-streams", type=int, default=64)
    ap.add_argument("--spont-steps", type=int, default=256)
    ap.add_argument("--obs-plastic", action="store_true", help="Legacy r2 behavior only; default False freezes W/theta during observation")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    threads = max(1, min(3, int(args.threads)))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)

    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"拒绝覆盖非空输出目录：{out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    proto = load_protocol()
    snap = discover_complete_qwen_snapshot(args.model_path)
    backend = DevQwenBackend(snap, threads=threads, hf_cache_dir=out_dir / "_hf_offline_env", device="cpu")
    maps = build_shared_maps(hidden_dim=backend.hidden_size, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    layer_idx = int(proto.model.capture_layer_index)
    sigma = float(proto.snn.noise_sigma)

    # Cache frozen layer-18 representations once per unique sentence (zero mutable state shared).
    unique_texts: list[str] = []
    seen: set[str] = set()
    for env in ENVS:
        for txt in list(env.core) + list(env.tail) + list(env.isomorphic):
            if txt not in seen:
                seen.add(txt)
                unique_texts.append(txt)
    h_mean_cache: dict[str, np.ndarray] = {}
    u_cache: dict[str, list[np.ndarray]] = {}
    for txt in unique_texts:
        hseq = _encode_sentence_hidden(backend, layer_idx, txt)
        h_mean_cache[txt] = np.mean(hseq, axis=0)
        u_cache[txt] = [project_hidden(hseq[pos], maps) for pos in range(hseq.shape[0])]
    print(f"[pilot] encoded {len(unique_texts)} unique objective sentences in {time.monotonic() - t0:.1f}s", flush=True)

    variants = make_variants(float(proto.snn.a_plus), float(proto.snn.a_minus))
    base_snn_proto = PlasticSNN(proto.snn, int(proto.seeds.snn_init))
    noise_seeds = [130000 + i for i in range(int(args.spont_noise_streams))]

    all_rows: list[dict[str, Any]] = []
    iso_geom_rows: list[dict[str, Any]] = []
    env_invariants: list[dict[str, Any]] = []

    for env in ENVS:
        core_seqs = build_core_sequences(cycles=int(args.cycles), shuffle_seed=env.shuffle_seed)
        inv = verify_sequence_invariants(env, core_seqs)
        env_invariants.append({k: v for k, v in inv.items() if k != "texts"})

        # Check raw Qwen surface overlap between core and isomorphic renamed sentences!
        h_core = [h_mean_cache[t] for t in env.core]
        h_iso = [h_mean_cache[t] for t in env.isomorphic]
        same_role_cos = [_cosine(h_core[i], h_iso[i]) for i in range(4)]
        diff_role_cos = [_cosine(h_core[i], h_iso[j]) for i in range(4) for j in range(4) if i != j]
        iso_geom_rows.append({
            "env_id": env.env_id,
            "same_role_h_cos_mean": float(np.mean(same_role_cos)),
            "diff_role_h_cos_mean": float(np.mean(diff_role_cos)),
            "same_minus_diff_h_cos": float(np.mean(same_role_cos) - np.mean(diff_role_cos)),
        })

        # Markov & recency baselines per sequence
        baselines = {cond: markov_and_recency_baselines(seq) for cond, seq in core_seqs.items()}
        core_u = [u_cache[t] for t in env.core]
        iso_u = [u_cache[t] for t in env.isomorphic]

        for var in variants:
            # Isolated initial SNN copy (shared seed noted; NOT independent individuals across conditions!)
            snn0 = HomeostaticSNN(base_snn_proto, var)
            w0 = snn0.snn.w_rec.copy()
            r_core_init = probe_evoked_responses(snn0, core_u)
            r_iso_init = probe_evoked_responses(snn0, iso_u)

            cond_specs = [
                ("ordered", inv["texts"]["ordered"], True),
                ("reversed", inv["texts"]["reversed"], True),
                ("shuffled", inv["texts"]["shuffled"], True),
                ("no_learning", inv["texts"]["ordered"], False),
            ]
            w_by_cond: dict[str, np.ndarray] = {}
            for cond_name, seq_texts, do_plastic in cond_specs:
                snn_end, info = _feed_event_stream(
                    snn0,
                    seq_texts,
                    u_cache,
                    plastic=do_plastic,
                    gap_steps=int(args.gap_steps),
                    post_tail_silent_steps=int(args.post_tail_silence),
                )
                dw_tail = info["w_post_tail"] - w0
                dw_sil = info["w_post_silence"] - w0
                w_by_cond[cond_name] = info["w_post_silence"]

                ro_core_tail = weight_directional_score(dw_tail, r_core_init)
                ro_core_sil = weight_directional_score(dw_sil, r_core_init)
                ro_iso_sil = weight_directional_score(dw_sil, r_iso_init)

                # Spontaneous activity after silence (explicit obs_plastic flag; r2 legacy used True, r3 uses False)
                spont = spontaneous_transition_bias(
                    snn_end, r_core_init, noise_seeds, int(args.spont_steps), sigma, obs_plastic=bool(args.obs_plastic)
                )
                rec = {
                    "env_id": env.env_id,
                    "variant": var.name,
                    "condition": cond_name,
                    "plastic": do_plastic,
                    "total_spikes_stream": info["total_spikes_during_stream"],
                    "silent_zero_noise_spikes": info["silent_zero_noise_spikes"],
                    "delta_w_post_tail_fro": info["delta_w_post_tail_fro"],
                    "delta_w_post_silence_fro": info["delta_w_post_silence_fro"],
                    "theta_l2_end": info["theta_l2_end"],
                    "readout_core_post_tail": ro_core_tail,
                    "readout_core_post_silence": ro_core_sil,
                    "readout_iso_renamed_post_silence": ro_iso_sil,
                    "spontaneous": spont,
                    "baseline": baselines.get(cond_name, baselines["ordered"]),
                }
                all_rows.append(rec)

            # Record weight matrix separation across conditions for this env & variant
            w_sep = {
                "ord_vs_shuf_fro": float(np.linalg.norm(w_by_cond["ordered"] - w_by_cond["shuffled"])),
                "ord_vs_rev_fro": float(np.linalg.norm(w_by_cond["ordered"] - w_by_cond["reversed"])),
                "shuf_vs_rev_fro": float(np.linalg.norm(w_by_cond["shuffled"] - w_by_cond["reversed"])),
            }
            for r in all_rows[-4:]:
                r["w_sep"] = w_sep

        print(f"[pilot] env {env.env_id} done ({time.monotonic() - t0:.1f}s)", flush=True)

    with (out_dir / "env_condition_rows.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Aggregate across the 8 environments
    agg: dict[str, Any] = {}
    for var in variants:
        v_agg: dict[str, Any] = {}
        for cond in ("ordered", "reversed", "shuffled", "no_learning"):
            sub = [r for r in all_rows if r["variant"] == var.name and r["condition"] == cond]
            v_agg[cond] = {
                "n_envs": len(sub),
                "mean_delta_w_fro": float(np.mean([r["delta_w_post_silence_fro"] for r in sub])),
                "mean_core_cen_dir_score": float(np.mean([r["readout_core_post_silence"]["centered_dir_score"] for r in sub])),
                "pos_core_cen_dir_envs": sum(1 for r in sub if r["readout_core_post_silence"]["centered_dir_score"] > 0.0),
                "neg_core_cen_dir_envs": sum(1 for r in sub if r["readout_core_post_silence"]["centered_dir_score"] < 0.0),
                "mean_core_raw_dir_score": float(np.mean([r["readout_core_post_silence"]["raw_dir_score"] for r in sub])),
                "mean_iso_cen_dir_score": float(np.mean([r["readout_iso_renamed_post_silence"]["centered_dir_score"] for r in sub])),
                "pos_iso_cen_dir_envs": sum(1 for r in sub if r["readout_iso_renamed_post_silence"]["centered_dir_score"] > 0.0),
                "mean_spont_lag1_bias": float(np.mean([r["spontaneous"]["mean_lag1_dir_bias"] for r in sub])),
                "pos_spont_envs": sum(1 for r in sub if r["spontaneous"]["mean_lag1_dir_bias"] > 0.0),
                "mean_spont_total_spikes": float(np.mean([r["spontaneous"]["total_spikes"] for r in sub])),
                "mean_markov_dir_seen": float(np.mean([r["baseline"]["markov_dir_score_seen"] for r in sub])),
            }
        # Paired across-env sign tests: ordered > shuffled, ordered > reversed
        ord_sub = sorted([r for r in all_rows if r["variant"] == var.name and r["condition"] == "ordered"], key=lambda x: x["env_id"])
        rev_sub = sorted([r for r in all_rows if r["variant"] == var.name and r["condition"] == "reversed"], key=lambda x: x["env_id"])
        shu_sub = sorted([r for r in all_rows if r["variant"] == var.name and r["condition"] == "shuffled"], key=lambda x: x["env_id"])
        v_agg["paired_checks"] = {
            "core_cen_ord_gt_shuf": sum(1 for a, b in zip(ord_sub, shu_sub) if a["readout_core_post_silence"]["centered_dir_score"] > b["readout_core_post_silence"]["centered_dir_score"]),
            "core_cen_ord_gt_rev": sum(1 for a, b in zip(ord_sub, rev_sub) if a["readout_core_post_silence"]["centered_dir_score"] > b["readout_core_post_silence"]["centered_dir_score"]),
            "iso_cen_ord_gt_shuf": sum(1 for a, b in zip(ord_sub, shu_sub) if a["readout_iso_renamed_post_silence"]["centered_dir_score"] > b["readout_iso_renamed_post_silence"]["centered_dir_score"]),
            "iso_cen_ord_gt_rev": sum(1 for a, b in zip(ord_sub, rev_sub) if a["readout_iso_renamed_post_silence"]["centered_dir_score"] > b["readout_iso_renamed_post_silence"]["centered_dir_score"]),
            "spont_ord_gt_shuf": sum(1 for a, b in zip(ord_sub, shu_sub) if a["spontaneous"]["mean_lag1_dir_bias"] > b["spontaneous"]["mean_lag1_dir_bias"]),
            "spont_ord_gt_rev": sum(1 for a, b in zip(ord_sub, rev_sub) if a["spontaneous"]["mean_lag1_dir_bias"] > b["spontaneous"]["mean_lag1_dir_bias"]),
            "n_envs": len(ord_sub),
            "mean_w_ord_vs_shuf_fro": float(np.mean([r["w_sep"]["ord_vs_shuf_fro"] for r in ord_sub])),
            "mean_w_ord_vs_rev_fro": float(np.mean([r["w_sep"]["ord_vs_rev_fro"] for r in ord_sub])),
        }
        agg[var.name] = v_agg

    wall_sec = round(time.monotonic() - t0, 3)
    summary = {
        "created_utc": _utc_now(),
        "wall_seconds": wall_sec,
        "device": "cpu",
        "threads": threads,
        "llm_generation_wired": False,
        "llm_note": "No LLM generation feedback loop wired in this pilot; isolates frozen layer-18 encoding -> SNN STDP/homeostasis -> silence & readout.",
        "shared_seed_note": "Conditions share initial PlasticSNN seed (73501) and common noise seeds (130000..); NOT independent individuals across conditions or noise streams.",
        "model_identity": backend.identity(),
        "frozen_params": {
            "n_envs": len(ENVS),
            "cycles": int(args.cycles),
            "gap_steps": int(args.gap_steps),
            "post_tail_silence": int(args.post_tail_silence),
            "spont_noise_streams": int(args.spont_noise_streams),
            "spont_steps": int(args.spont_steps),
            "noise_sigma": sigma,
            "variants": [v.__dict__ for v in variants],
        },
        "env_invariants": env_invariants,
        "iso_surface_hidden_overlap": {
            "per_env": iso_geom_rows,
            "mean_same_role_h_cos": float(np.mean([r["same_role_h_cos_mean"] for r in iso_geom_rows])),
            "mean_diff_role_h_cos": float(np.mean([r["diff_role_h_cos_mean"] for r in iso_geom_rows])),
            "mean_same_minus_diff_h_cos": float(np.mean([r["same_minus_diff_h_cos"] for r in iso_geom_rows])),
        },
        "aggregate_by_variant": agg,
    }
    (out_dir / "pilot_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[pilot] done in {wall_sec}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(
        "[POLICY BLOCK] 历史 Qwen2.5-0.5B 探针已停用，只保留历史存档供只读审计。"
        " 活动入口仅允许 01-ai/Yi-1.5-9B Base (80d5471b1eae28beae33e06eadbd4b48e74d4ce1)+NF4+核验 v18。"
    )
