"""Offline CPU falsification probe for activity-silent memory and weak feedback.

All paths are passed strictly via CLI arguments (no hardcoded private paths,
run IDs, or external endpoints). Forces CPU-only offline execution with <=3 threads.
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
import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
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

from backends import DevQwenBackend, _generate_single_step_intervention, discover_complete_qwen_snapshot  # type: ignore
from engine import (  # type: ignore
    ASSOC_STEP_DECAY,
    _EpisodeAccumulator,
    load_snn_from_arrays,
    read_episode_memory,
    write_episode_memory,
)
from feedback_proto import (
    DEFAULT_ACTIVITY_MAX_NORM,
    DEFAULT_DELTA_ETA,
    DEFAULT_FEEDBACK_GAIN,
    DEFAULT_MEAN_LR,
    DEFAULT_STEP_DECAY,
    CenteredDeltaState,
    CenteredEpisodeAccumulator,
    compute_silent_feedback_u,
    make_orthogonal_row_transform,
    read_centered_delta,
    spatial_center_and_bound,
    step_silence_with_optional_feedback,
    svd_spectrum,
    write_centered_delta,
)
from reentry.mapping import build_shared_maps, project_hidden  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _load_audit_snapshot(db_path: Path) -> dict[str, Any]:
    import io

    uri = db_path.resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        meta = dict(con.execute("SELECT key, value_text FROM meta WHERE value_text IS NOT NULL").fetchall())
        snn_blob = con.execute("SELECT value_blob FROM meta WHERE key='snn_arrays_blob'").fetchone()[0]
        m_blob = con.execute("SELECT value_blob FROM meta WHERE key='assoc_matrix_blob'").fetchone()[0]
        npz = np.load(io.BytesIO(snn_blob), allow_pickle=False)
        snn_arrays = {k: np.array(npz[k], copy=True) for k in npz.files}
        m_mat = np.frombuffer(m_blob, dtype=np.float64).reshape(
            int(meta["assoc_rows"]), int(meta["assoc_cols"])
        ).copy()
        ev_rows = con.execute(
            "SELECT seq, step_at, status, output_text, output_token_ids_json, writeback_count, meta_json "
            "FROM events ORDER BY seq"
        ).fetchall()
        events = [
            {
                "seq": int(r[0]),
                "step_at": int(r[1]),
                "status": r[2],
                "output_text": r[3],
                "output_token_ids": json.loads(r[4]),
                "writeback_count": int(r[5]),
                "meta": json.loads(r[6]),
            }
            for r in ev_rows
        ]
    finally:
        con.close()
    return {
        "step_count": int(meta["step_count"]),
        "assoc_matrix": m_mat,
        "assoc_mass": float(meta["assoc_mass"]),
        "assoc_nbar": float(meta["assoc_nbar"]),
        "assoc_episodes_written": int(meta["assoc_episodes_written"]),
        "rng_state": json.loads(meta["rng_state_json"]),
        "snn_arrays": snn_arrays,
        "events": events,
    }


def _evolve_plain_silence(
    snn_init: PlasticSNN,
    rng_init: np.random.Generator,
    max_steps: int,
    sigma: float,
) -> dict[str, Any]:
    snn = snn_init.copy()
    bg = np.random.PCG64()
    bg.state = json.loads(json.dumps(rng_init.bit_generator.state))
    rng = np.random.Generator(bg)
    n = int(snn.cfg.n_neurons)
    first_step: int | None = None
    first_neurons: list[int] = []
    post7_spikes = 0
    for t in range(1, int(max_steps) + 1):
        noise = rng.normal(0.0, sigma, size=n)
        res = snn.step(u=None, noise=noise, plastic=True)
        if res.event:
            first_step = t
            first_neurons = [int(i) for i in np.flatnonzero(res.spikes)]
            for _ in range(7):
                noise2 = rng.normal(0.0, sigma, size=n)
                r2 = snn.step(u=None, noise=noise2, plastic=True)
                post7_spikes += int(r2.spike_count)
            break
    return {
        "event": first_step is not None,
        "event_step": first_step,
        "first_neurons": first_neurons,
        "post7_spikes": post7_spikes,
    }


def _run_part1_checkpoint_audit(
    proto: Any,
    db16_path: Path,
    db116_path: Path,
    seed_start: int,
    seed_count: int,
    max_steps: int,
) -> tuple[dict[str, Any], PlasticSNN]:
    snap16 = _load_audit_snapshot(db16_path)
    snap116 = _load_audit_snapshot(db116_path)
    sigma = float(proto.snn.noise_sigma)
    n = int(proto.snn.n_neurons)

    # 1) Rebuild pre-writeback step-16 state from empty history
    snn_pre16 = PlasticSNN(proto.snn, int(proto.seeds.snn_init))
    rng_pre16 = np.random.Generator(np.random.PCG64(int(proto.seeds.snn_noise)))
    rebuilt_spike_step = None
    for t in range(1, 513):
        noise = rng_pre16.normal(0.0, sigma, size=n)
        res = snn_pre16.step(u=None, noise=noise, plastic=True)
        if res.event:
            rebuilt_spike_step = t
            break
    rng_match_16 = rng_pre16.bit_generator.state == snap16["rng_state"]

    # 2) Forward replay snap16 -> snap116 (100 silent steps)
    snn_rp = load_snn_from_arrays(proto.snn, int(proto.seeds.snn_init), snap16["snn_arrays"])
    bg16 = np.random.PCG64()
    bg16.state = snap16["rng_state"]
    rng_rp = np.random.Generator(bg16)
    m_rp = snap16["assoc_matrix"].copy()
    mass_rp = float(snap16["assoc_mass"])
    rp_spikes = 0
    for _ in range(100):
        m_rp = m_rp * ASSOC_STEP_DECAY
        mass_rp = mass_rp * ASSOC_STEP_DECAY
        noise = rng_rp.normal(0.0, sigma, size=n)
        r = snn_rp.step(u=None, noise=noise, plastic=True)
        if r.event:
            rp_spikes += 1

    array_diffs: dict[str, float] = {}
    for k, arr_ref in snap116["snn_arrays"].items():
        arr_got = snn_rp.state_arrays()[k]
        array_diffs[k] = float(np.max(np.abs(arr_got.astype(np.float64) - arr_ref.astype(np.float64))))
    m_diff_116 = float(np.max(np.abs(m_rp - snap116["assoc_matrix"])))
    mass_diff_116 = abs(mass_rp - float(snap116["assoc_mass"]))
    rng_match_116 = rng_rp.bit_generator.state == snap116["rng_state"]

    # 3) Inspect difference between pre-writeback step-16 and post-writeback step-16
    snn_post16 = load_snn_from_arrays(proto.snn, int(proto.seeds.snn_init), snap16["snn_arrays"])
    pre_vs_post_diff = {
        "w_rec_fro": float(np.linalg.norm(snn_post16.w_rec - snn_pre16.w_rec)),
        "w_rec_max_abs": float(np.max(np.abs(snn_post16.w_rec - snn_pre16.w_rec))),
        "v_mem_l2": float(np.linalg.norm(snn_post16.v_mem - snn_pre16.v_mem)),
        "r_trace_l2": float(np.linalg.norm(snn_post16.r_trace - snn_pre16.r_trace)),
        "pre_trace_l2": float(np.linalg.norm(snn_post16.pre_trace - snn_pre16.pre_trace)),
        "post_trace_l2": float(np.linalg.norm(snn_post16.post_trace - snn_pre16.post_trace)),
        "last_spikes_diff_count": int(np.sum(snn_post16.last_spikes != snn_pre16.last_spikes)),
        "refractory_diff_count": int(np.sum(snn_post16.refractory != snn_pre16.refractory)),
        "pre16_r_trace_l2": float(np.linalg.norm(snn_pre16.r_trace)),
        "post16_r_trace_l2": float(np.linalg.norm(snn_post16.r_trace)),
        "pre16_v_mem_l2": float(np.linalg.norm(snn_pre16.v_mem)),
        "post16_v_mem_l2": float(np.linalg.norm(snn_post16.v_mem)),
    }

    # 4) Four isolated branches at step 16
    snn_only_w = snn_pre16.copy()
    snn_only_w.w_rec = snn_post16.w_rec.copy()
    snn_only_fast = snn_post16.copy()
    snn_only_fast.w_rec = snn_pre16.w_rec.copy()
    branches = {
        "orig_writeback": snn_post16,
        "no_writeback": snn_pre16,
        "only_gen_w_rec": snn_only_w,
        "only_fast_vars": snn_only_fast,
    }

    # Original RNG continuation
    orig_cont = {name: _evolve_plain_silence(b_snn, rng_pre16, max_steps, sigma) for name, b_snn in branches.items()}

    # Paired noise seeds 110000..110255
    paired: dict[str, list[dict[str, Any]]] = {k: [] for k in branches}
    for sd in range(seed_start, seed_start + seed_count):
        for name, b_snn in branches.items():
            r_sd = np.random.Generator(np.random.PCG64(int(sd)))
            paired[name].append(_evolve_plain_silence(b_snn, r_sd, max_steps, sigma))

    def _pair_stats(a_name: str, b_name: str) -> dict[str, Any]:
        la, lb = paired[a_name], paired[b_name]
        both_trig = 0
        diff_step = 0
        exact_same_step_and_neurons = 0
        only_a = 0
        only_b = 0
        neither = 0
        deltas: list[int] = []
        a_steps: list[int] = []
        b_steps: list[int] = []
        for ra, rb in zip(la, lb):
            if ra["event"] and rb["event"]:
                both_trig += 1
                sa, sb = int(ra["event_step"]), int(rb["event_step"])
                a_steps.append(sa)
                b_steps.append(sb)
                if sa != sb:
                    diff_step += 1
                    deltas.append(sa - sb)
                elif ra["first_neurons"] == rb["first_neurons"]:
                    exact_same_step_and_neurons += 1
            elif ra["event"]:
                only_a += 1
            elif rb["event"]:
                only_b += 1
            else:
                neither += 1
        return {
            "n_noise_seeds": len(la),
            "both_triggered": both_trig,
            "only_a": only_a,
            "only_b": only_b,
            "neither": neither,
            "diff_first_step_count": diff_step,
            "exact_same_step_and_neurons": exact_same_step_and_neurons,
            "mean_step_a": float(np.mean(a_steps)) if a_steps else None,
            "mean_step_b": float(np.mean(b_steps)) if b_steps else None,
            "mean_delta_a_minus_b": float(np.mean(deltas)) if deltas else 0.0,
            "abs_delta_max": int(max(abs(x) for x in deltas)) if deltas else 0,
        }

    branch_summary = {
        name: {
            "triggered": sum(1 for r in rows if r["event"]),
            "not_triggered": sum(1 for r in rows if not r["event"]),
            "mean_step_triggered": (
                float(np.mean([r["event_step"] for r in rows if r["event"]]))
                if any(r["event"] for r in rows) else None
            ),
            "median_step_triggered": (
                float(np.median([r["event_step"] for r in rows if r["event"]]))
                if any(r["event"] for r in rows) else None
            ),
        }
        for name, rows in paired.items()
    }

    # 5) Rank-1 readout counterexample on snap16['assoc_matrix']
    m16 = snap16["assoc_matrix"]
    u_svd, svals, vt_svd = np.linalg.svd(m16, full_matrices=False)
    hbar_dir = vt_svd[0]
    a_dir = u_svd[:, 0]
    rng_dir = np.random.Generator(np.random.PCG64(119999))
    rand_abs_cos: list[float] = []
    rand_pos_cos: list[float] = []
    rand_norms: list[float] = []
    for _ in range(64):
        g = rng_dir.standard_normal(n)
        g /= np.linalg.norm(g)
        v_g = m16.T @ g
        rand_abs_cos.append(abs(_cosine(v_g, hbar_dir)))
        rand_norms.append(float(np.linalg.norm(v_g)))
        gp = np.abs(rng_dir.standard_normal(n))
        gp /= np.linalg.norm(gp)
        v_gp = m16.T @ gp
        rand_pos_cos.append(_cosine(v_gp, hbar_dir))

    v16_actual, _ = read_episode_memory(m16, snn_post16)
    snn116_ref = load_snn_from_arrays(proto.snn, int(proto.seeds.snn_init), snap116["snn_arrays"])
    v116_actual, _ = read_episode_memory(snap116["assoc_matrix"], snn116_ref)
    orth_vec = rng_dir.standard_normal(n)
    orth_vec = orth_vec - float(np.dot(orth_vec, a_dir)) * a_dir
    orth_vec /= np.linalg.norm(orth_vec)

    report = {
        "note": "Single archived run (NOT 256 independent individuals); paired noise seeds 110000..110255.",
        "rebuilt_step16_spike_step": rebuilt_spike_step,
        "step16_rng_exact_match": rng_match_16,
        "replay_16_to_116": {
            "replay_spike_events": rp_spikes,
            "rng_exact_match": rng_match_116,
            "snn_array_max_abs_diff": array_diffs,
            "assoc_matrix_max_abs_diff": m_diff_116,
            "assoc_mass_abs_diff": mass_diff_116,
        },
        "pre16_vs_post16_diff": pre_vs_post_diff,
        "orig_rng_continuation": orig_cont,
        "paired_noise_branch_summary": branch_summary,
        "paired_noise_comparisons": {
            "orig_vs_no_writeback": _pair_stats("orig_writeback", "no_writeback"),
            "only_fast_vs_no_writeback": _pair_stats("only_fast_vars", "no_writeback"),
            "only_w_vs_no_writeback": _pair_stats("only_gen_w_rec", "no_writeback"),
            "orig_vs_only_fast": _pair_stats("orig_writeback", "only_fast_vars"),
            "orig_vs_only_w": _pair_stats("orig_writeback", "only_gen_w_rec"),
        },
        "rank1_readout_counterexample": {
            "svd": svd_spectrum(m16, top_k=5),
            "actual_s16_read_norm": float(np.linalg.norm(v16_actual)),
            "actual_s16_abs_cos_to_top_vh": abs(_cosine(v16_actual, hbar_dir)),
            "actual_s116_read_norm": float(np.linalg.norm(v116_actual)),
            "actual_s116_abs_cos_to_top_vh": abs(_cosine(v116_actual, hbar_dir)),
            "rand_unit_64_abs_cos_min": float(min(rand_abs_cos)),
            "rand_unit_64_abs_cos_mean": float(np.mean(rand_abs_cos)),
            "rand_unit_64_norm_mean": float(np.mean(rand_norms)),
            "rand_positive_64_cos_min": float(min(rand_pos_cos)),
            "rand_positive_64_cos_mean": float(np.mean(rand_pos_cos)),
            "orth_to_key_read_norm": float(np.linalg.norm(m16.T @ orth_vec)),
        },
    }
    return report, snn_pre16


def _forward_step0_logits(
    backend: DevQwenBackend,
    proto: Any,
    read_v: np.ndarray,
    nbar: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Isolated single-step measurement probe (NOT autonomous trigger)."""
    torch = backend.torch
    device = next(backend.model.parameters()).device
    emb_dtype = backend.model.get_input_embeddings().weight.dtype
    hidden_size = backend.hidden_size
    v_vec = np.asarray(read_v, dtype=np.float64).reshape(-1)
    v_norm = float(np.linalg.norm(v_vec))
    nbar_f = max(0.0, float(nbar))
    alpha_t = float(0.5 * np.tanh(v_norm / (nbar_f + 1e-8))) if (v_norm > 1e-12 and nbar_f > 1e-12) else 0.0
    info: dict[str, Any] = {"alpha": 0.0, "h0_norm": 0.0, "effective_delta_norm": 0.0, "changed_values": 0, "dtype": str(emb_dtype)}

    def _hook(_m: Any, _inp: Any, out: Any) -> Any:
        hs = out[0] if isinstance(out, tuple) else out
        rest = out[1:] if isinstance(out, tuple) else None
        before = hs[0, -1, :]
        info["dtype"] = str(hs.dtype)
        h0_np = before.detach().to(dtype=torch.float32, device="cpu").numpy().astype(np.float64)
        h0_norm = float(np.linalg.norm(h0_np))
        info["h0_norm"] = h0_norm
        if alpha_t <= 0.0 or h0_norm <= 1e-12:
            return out
        info["alpha"] = alpha_t
        h0_new = (1.0 - alpha_t) * h0_np + alpha_t * h0_norm * (v_vec / (v_norm + 1e-8))
        new_hs = hs.clone()
        new_hs[0, -1, :] = torch.as_tensor(h0_new, dtype=hs.dtype, device=hs.device)
        after = new_hs[0, -1, :]
        info["changed_values"] = int((after != before).sum().item())
        info["effective_delta_norm"] = float(
            torch.linalg.norm((after - before).detach().to(dtype=torch.float64, device="cpu")).item()
        )
        return new_hs if rest is None else (new_hs,) + rest

    h = backend.layers[int(proto.model.modulation_layer_index)].register_forward_hook(_hook)
    try:
        with torch.inference_mode():
            zero_emb = torch.zeros((1, 1, hidden_size), dtype=emb_dtype, device=device)
            attn = torch.ones((1, 1), dtype=torch.long, device=device)
            out = backend.model(inputs_embeds=zero_emb, attention_mask=attn, past_key_values=None, use_cache=False, return_dict=True)
            logits = out.logits[0, -1, :].detach().to(dtype=torch.float32, device="cpu").numpy().astype(np.float64)
    finally:
        h.remove()
    return logits, info


def _softmax_tv(logits_a: np.ndarray, logits_b: np.ndarray) -> float:
    la = logits_a - float(np.max(logits_a))
    lb = logits_b - float(np.max(logits_b))
    pa = np.exp(la)
    pa /= float(np.sum(pa))
    pb = np.exp(lb)
    pb /= float(np.sum(pb))
    return 0.5 * float(np.sum(np.abs(pa - pb)))


def _evolve_matched_silence(
    snn_base: PlasticSNN,
    m_mat: np.ndarray | None,
    nbar: float,
    bn_input: np.ndarray,
    noise_seed: int,
    max_steps: int,
    sigma: float,
    feedback_gain: float,
) -> dict[str, Any]:
    snn = snn_base.copy()
    m_work = m_mat.copy() if m_mat is not None else None
    rng = np.random.Generator(np.random.PCG64(int(noise_seed)))
    n = int(snn.cfg.n_neurons)
    u_norms: list[float] = []
    v_norms: list[float] = []
    first_step: int | None = None
    first_neurons: list[int] = []
    post7_spikes = 0
    post7_neuron_union: set[int] = set()
    snn_ev: PlasticSNN | None = None
    m_ev: np.ndarray | None = None
    u_norm_ev = 0.0
    v_norm_ev = 0.0
    for t in range(1, int(max_steps) + 1):
        noise = rng.normal(0.0, sigma, size=n) if sigma > 0.0 else None
        res, m_work, un, vn = step_silence_with_optional_feedback(
            snn, m_work, nbar, bn_input, noise, feedback_gain=feedback_gain, step_decay=DEFAULT_STEP_DECAY
        )
        u_norms.append(un)
        v_norms.append(vn)
        if res.event:
            first_step = t
            first_neurons = [int(i) for i in np.flatnonzero(res.spikes)]
            u_norm_ev = float(un)
            v_norm_ev = float(vn)
            # Snapshot EXACT first-event state and memory BEFORE the 7-step follow-up observation.
            snn_ev = snn.copy()
            m_ev = m_work.copy() if m_work is not None else None
            snn_post = snn_ev.copy()
            m_post = m_ev.copy() if m_ev is not None else None
            for _ in range(7):
                n2 = rng.normal(0.0, sigma, size=n) if sigma > 0.0 else None
                r2, m_post, _un2, _vn2 = step_silence_with_optional_feedback(
                    snn_post, m_post, nbar, bn_input, n2, feedback_gain=feedback_gain, step_decay=DEFAULT_STEP_DECAY
                )
                post7_spikes += int(r2.spike_count)
                post7_neuron_union.update(int(i) for i in np.flatnonzero(r2.spikes))
            snn = snn_post
            m_work = m_post
            break
    return {
        "event": first_step is not None,
        "event_step": first_step,
        "first_neurons": first_neurons,
        "post7_spikes": post7_spikes,
        "post7_neuron_count": len(post7_neuron_union),
        "u_norm_mean_pre": float(np.mean(u_norms)) if u_norms else 0.0,
        "u_norm_max_pre": float(np.max(u_norms)) if u_norms else 0.0,
        "v_norm_max_pre": float(np.max(v_norms)) if v_norms else 0.0,
        "u_norm_at_event": u_norm_ev,
        "v_norm_at_event": v_norm_ev,
        "snn_at_event": snn_ev,
        "m_at_event": m_ev,
        "snn_plus7": snn if first_step is not None else None,
        "m_plus7": m_work if (first_step is not None and m_work is not None) else None,
        "v_mem_max_end": float(np.max(np.abs(snn.v_mem))),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Activity-silent memory & weak feedback CPU falsification probe")
    ap.add_argument("--db-step16", required=True)
    ap.add_argument("--db-step116", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--part1-seeds", type=int, default=256)
    ap.add_argument("--part2-seeds", type=int, default=64)
    ap.add_argument("--n-episodes", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--feedback-gain", type=float, default=DEFAULT_FEEDBACK_GAIN)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    threads = max(1, min(3, int(args.threads)))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)

    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"拒绝覆盖非空输出目录，请指定全新目录：{out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    proto = load_protocol()

    print(f"[probe] start {_utc_now()} | threads={threads} | n_ep={args.n_episodes} | fb_gain={args.feedback_gain}", flush=True)

    # ---- PART 1: Checkpoint audit ----
    p1_report, snn_pre16 = _run_part1_checkpoint_audit(
        proto,
        Path(args.db_step16),
        Path(args.db_step116),
        seed_start=110000,
        seed_count=int(args.part1_seeds),
        max_steps=512,
    )
    (out_dir / "part1_checkpoint_audit.json").write_text(
        json.dumps(p1_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[part1] rebuilt_step={p1_report['rebuilt_step16_spike_step']} rng16={p1_report['step16_rng_exact_match']} "
        f"rng116={p1_report['replay_16_to_116']['rng_exact_match']} "
        f"orig_vs_no_wb_diff={p1_report['paired_noise_comparisons']['orig_vs_no_writeback']['diff_first_step_count']} "
        f"only_w_diff={p1_report['paired_noise_comparisons']['only_w_vs_no_writeback']['diff_first_step_count']}",
        flush=True,
    )

    # ---- PART 2: Load CPU Qwen2.5-0.5B & collect N real autonomous zero-text episodes ----
    snap = discover_complete_qwen_snapshot(args.model_path)
    backend = DevQwenBackend(snap, threads=threads, hf_cache_dir=out_dir / "_hf_offline_env", device="cpu")
    maps = build_shared_maps(
        hidden_dim=backend.hidden_size,
        seeds=proto.seeds,
        snn=proto.snn,
        branch=proto.branch,
    )
    n_neurons = int(proto.snn.n_neurons)
    hidden_dim = int(backend.hidden_size)
    sigma = float(proto.snn.noise_sigma)
    q_sham = make_orthogonal_row_transform(n_neurons, seed=73701)

    ep_records: list[dict[str, Any]] = []
    ep_leg_m: list[np.ndarray] = []
    ep_leg_nbar: list[float] = []
    ep_cand: list[CenteredDeltaState] = []
    ep_a_raw: list[np.ndarray] = []
    ep_a_centered: list[np.ndarray] = []
    ep_hbar: list[np.ndarray] = []

    zero_v = np.zeros(hidden_dim, dtype=np.float64)
    for idx in range(int(args.n_episodes)):
        dec_seed = int(proto.seeds.later_decode) + idx
        snn_leg = snn_pre16.copy()
        acc_leg = _EpisodeAccumulator(n_neurons, hidden_dim)
        acc_cen = CenteredEpisodeAccumulator(n_neurons, hidden_dim)
        h_list: list[np.ndarray] = []

        def _on_h(h: np.ndarray, _step_i: int, _tok: int) -> None:
            u = project_hidden(h, maps)
            r = snn_leg.step(u=u, noise=None, plastic=True)
            acc_leg.add(h, snn_leg, r.spike_count)
            acc_cen.add(h, snn_leg, r.spike_count)
            h_list.append(h.copy())

        gen = _generate_single_step_intervention(
            torch_mod=backend.torch,
            model=backend.model,
            layers=backend.layers,
            tokenizer=backend.tokenizer,
            stop_ids=backend.stop_ids,
            confirmed_bos_id=backend.confirmed_bos_id,
            hidden_size=hidden_dim,
            capture_layer_index=int(proto.model.capture_layer_index),
            modulation_layer_index=int(proto.model.modulation_layer_index),
            max_new_tokens=int(args.max_new_tokens),
            decode_seed=dec_seed,
            temperature=float(proto.generation.temperature),
            top_p=float(proto.generation.top_p),
            repetition_penalty=float(proto.generation.repetition_penalty),
            read_v=zero_v,
            nbar=0.0,
            on_generated_hidden=_on_h,
        )
        a_leg, hbar_leg = acc_leg.finalize()
        m_leg, mass_leg, nbar_leg, ep_cnt_leg, wrote_leg = write_episode_memory(
            np.zeros((n_neurons, hidden_dim), dtype=np.float64), 0.0, 0.0, 0, a_leg, hbar_leg
        )
        a_raw, hbar_cen = acc_cen.finalize_raw()
        st_cen, cen_info = write_centered_delta(
            CenteredDeltaState.zeros(n_neurons, hidden_dim),
            a_raw,
            hbar_cen,
            delta_eta=DEFAULT_DELTA_ETA,
            mean_lr=DEFAULT_MEAN_LR,
            max_norm=DEFAULT_ACTIVITY_MAX_NORM,
        )
        a_cen = spatial_center_and_bound(a_raw, max_norm=DEFAULT_ACTIVITY_MAX_NORM)
        ep_leg_m.append(m_leg)
        ep_leg_nbar.append(nbar_leg)
        ep_cand.append(st_cen)
        ep_a_raw.append(a_raw)
        ep_a_centered.append(a_cen)
        ep_hbar.append(hbar_cen)

        ep_records.append({
            "ep_idx": idx,
            "decode_seed": dec_seed,
            "status": gen.status,
            "finish_reason": gen.finish_reason,
            "start_kind": gen.start_kind,
            "output_len": len(gen.output_token_ids),
            "output_token_ids": gen.output_token_ids,
            "output_text": gen.output_text,
            "writeback_count": gen.writeback_count,
            "spikes_during_writeback": acc_leg.spikes,
            "error": gen.error,
            "dtype": gen.dtype,
            "legacy_wrote_m": wrote_leg,
            "legacy_m_fro": float(np.linalg.norm(m_leg)),
            "cand_info": cen_info,
            "a_raw_l2": float(np.linalg.norm(a_raw)),
            "a_centered_l2": float(np.linalg.norm(a_cen)),
            "hbar_l2": float(np.linalg.norm(hbar_cen)),
        })
        print(f"[ep {idx}] seed={dec_seed} status={gen.status} tok={len(gen.output_token_ids)} wb={gen.writeback_count} spk={acc_leg.spikes}", flush=True)

    with (out_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for rec in ep_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    valid_eps = [i for i, r in enumerate(ep_records) if r["cand_info"]["wrote"]]
    if len(valid_eps) >= 2:
        h_mean_all = np.mean(np.stack([ep_hbar[i] for i in valid_eps], axis=0), axis=0)
    elif len(valid_eps) == 1:
        h_mean_all = ep_hbar[valid_eps[0]].copy()
    else:
        h_mean_all = np.zeros(hidden_dim, dtype=np.float64)

    # Pairwise geometry of keys and hbars across real episodes
    n_ep = len(ep_records)
    key_raw_cos = np.zeros((n_ep, n_ep), dtype=np.float64)
    key_cen_cos = np.zeros((n_ep, n_ep), dtype=np.float64)
    hbar_cos = np.zeros((n_ep, n_ep), dtype=np.float64)
    for i in range(n_ep):
        for j in range(n_ep):
            key_raw_cos[i, j] = _cosine(ep_a_raw[i], ep_a_raw[j])
            key_cen_cos[i, j] = _cosine(ep_a_centered[i], ep_a_centered[j])
            hbar_cos[i, j] = _cosine(ep_hbar[i], ep_hbar[j])

    # Multi-episode competing sequences (without retuning)
    def _build_seq_memories(order: list[int]) -> tuple[np.ndarray, float, CenteredDeltaState]:
        ml = np.zeros((n_neurons, hidden_dim), dtype=np.float64)
        mass_l = 0.0
        nbar_l = 0.0
        cnt_l = 0
        st_c = CenteredDeltaState.zeros(n_neurons, hidden_dim)
        for ei in order:
            if not ep_records[ei]["cand_info"]["wrote"]:
                continue
            al = ep_a_raw[ei]
            norm_r = float(np.linalg.norm(al))
            al_b = (al / norm_r) if norm_r > 1.0 else al
            ml, mass_l, nbar_l, cnt_l, _ = write_episode_memory(ml, mass_l, nbar_l, cnt_l, al_b, ep_hbar[ei])
            st_c, _ = write_centered_delta(st_c, ep_a_raw[ei], ep_hbar[ei], delta_eta=DEFAULT_DELTA_ETA, mean_lr=DEFAULT_MEAN_LR)
        return ml, nbar_l, st_c

    seq_fwd = valid_eps[:4]
    seq_rev = list(reversed(seq_fwd))
    seq_rep = [valid_eps[0], valid_eps[0]] if valid_eps else []
    seq_ab = valid_eps[:2]
    seq_ba = list(reversed(seq_ab))

    ml_fwd, nbar_l_fwd, st_fwd = _build_seq_memories(seq_fwd)
    ml_rev, nbar_l_rev, st_rev = _build_seq_memories(seq_rev)
    ml_rep, nbar_l_rep, st_rep = _build_seq_memories(seq_rep)
    ml_ab, nbar_l_ab, st_ab = _build_seq_memories(seq_ab)
    ml_ba, nbar_l_ba, st_ba = _build_seq_memories(seq_ba)

    # Check whether query by episode k recovers episode k better than plain mean or wrong episode
    def _query_probe(m_mat: np.ndarray, keys: list[np.ndarray], targets: list[np.ndarray], name: str) -> dict[str, Any]:
        rows = []
        for idx_k, (ak, hk) in enumerate(zip(keys, targets)):
            rk = m_mat.T @ ak
            rows.append({
                "query_ep": idx_k,
                "read_l2": float(np.linalg.norm(rk)),
                "cos_to_own_hbar": _cosine(rk, hk),
                "cos_to_mean_hbar": _cosine(rk, h_mean_all),
                "cos_to_own_residual": _cosine(rk, hk - h_mean_all),
                "cos_to_all_targets": [_cosine(rk, ht) for ht in targets],
            })
        return {"name": name, "svd": svd_spectrum(m_mat, top_k=5), "queries": rows}

    comp_report = {
        "seq_fwd_indices": seq_fwd,
        "seq_rev_indices": seq_rev,
        "seq_rep_indices": seq_rep,
        "legacy_fwd": _query_probe(ml_fwd, [ep_a_raw[i] / max(1.0, float(np.linalg.norm(ep_a_raw[i]))) for i in seq_fwd], [ep_hbar[i] for i in seq_fwd], "legacy_fwd"),
        "cand_fwd": _query_probe(st_fwd.m_mat, [ep_a_centered[i] for i in seq_fwd], [ep_hbar[i] for i in seq_fwd], "cand_fwd"),
        "cand_rev": _query_probe(st_rev.m_mat, [ep_a_centered[i] for i in seq_rev], [ep_hbar[i] for i in seq_rev], "cand_rev"),
        "cand_ab": _query_probe(st_ab.m_mat, [ep_a_centered[i] for i in seq_ab], [ep_hbar[i] for i in seq_ab], "cand_ab"),
        "cand_ba": _query_probe(st_ba.m_mat, [ep_a_centered[i] for i in seq_ba], [ep_hbar[i] for i in seq_ba], "cand_ba"),
        "legacy_ab_svd": svd_spectrum(ml_ab, top_k=4),
        "legacy_ba_svd": svd_spectrum(ml_ba, top_k=4),
        "cand_repeat_same_svd": svd_spectrum(st_rep.m_mat, top_k=4),
        "cand_repeat_same_vs_single_fro_ratio": (
            float(np.linalg.norm(st_rep.m_mat) / (np.linalg.norm(ep_cand[valid_eps[0]].m_mat) + 1e-12))
            if valid_eps else 0.0
        ),
        "legacy_repeat_same_vs_single_fro_ratio": (
            float(np.linalg.norm(ml_rep) / (np.linalg.norm(ep_leg_m[valid_eps[0]]) + 1e-12))
            if valid_eps else 0.0
        ),
    }

    # ---- Stability check: ZERO-NOISE self-lock test (512 silent steps) ----
    snn_neutral = PlasticSNN(proto.snn, int(proto.seeds.snn_init))
    # Fast-state matched to pure rest (v_mem=0, traces=0, refractory=0), same w_rec as pre16.
    snn_neutral.w_rec = snn_pre16.w_rec.copy()
    snn_impulse = snn_neutral.copy()
    snn_impulse.r_trace = snn_pre16.r_trace.copy()
    snn_impulse.v_mem = snn_pre16.v_mem.copy()

    stability: dict[str, Any] = {}
    for label, m_mat, nbar_v in [
        ("ep0_cand", ep_cand[0].m_mat, ep_cand[0].nbar),
        ("seq_fwd_cand", st_fwd.m_mat, st_fwd.nbar),
        ("seq_rev_cand", st_rev.m_mat, st_rev.nbar),
    ]:
        r_rest = _evolve_matched_silence(snn_neutral, m_mat, nbar_v, maps.bn_input, 0, 512, 0.0, float(args.feedback_gain))
        r_imp = _evolve_matched_silence(snn_impulse, m_mat, nbar_v, maps.bn_input, 0, 512, 0.0, float(args.feedback_gain))
        stability[label] = {
            "from_rest_event": r_rest["event"],
            "from_rest_event_step": r_rest["event_step"],
            "from_rest_v_mem_max_end": r_rest["v_mem_max_end"],
            "from_rest_u_max": r_rest["u_norm_max_pre"],
            "from_pre16_impulse_event": r_imp["event"],
            "from_pre16_impulse_event_step": r_imp["event_step"],
            "from_pre16_impulse_v_mem_max_end": r_imp["v_mem_max_end"],
            "from_pre16_impulse_u_max": r_imp["u_norm_max_pre"],
        }

    # ---- PART 3A: Fast-state-matched common-noise silence specificity tests ----
    # Exact identical neutral fast state for ALL histories (zero residual aftershock!).
    n_p2 = int(args.part2_seeds)
    p2_seeds = list(range(120000, 120000 + n_p2))
    fb_g = float(args.feedback_gain)

    # Prebuild mean-only matched-norm matrix for each episode i: replace hbar_i with h_mean_all scaled to ||hbar_i||
    def _make_mean_only(i: int) -> np.ndarray:
        a = ep_a_centered[i]
        hm_n = float(np.linalg.norm(h_mean_all))
        hi_n = float(np.linalg.norm(ep_hbar[i]))
        h_scaled = h_mean_all * (hi_n / (hm_n + 1e-12)) if hm_n > 1e-12 else np.zeros_like(h_mean_all)
        return DEFAULT_DELTA_ETA * np.outer(a, h_scaled)

    zero_rows = [
        _evolve_matched_silence(snn_neutral, None, 0.0, maps.bn_input, sd, 512, sigma, 0.0)
        for sd in p2_seeds
    ]

    # Run all arms across the first 4 valid episodes (fixed pre-registered slice)
    test_eps = valid_eps[:4]
    silence_arm_rows: dict[str, dict[int, list[dict[str, Any]]]] = {
        "cand_fb_on": {},
        "cand_fb_off": {},
        "cand_sham_perm_fb": {},
        "cand_mean_only_fb": {},
        "legacy_v2": {},
    }
    for ei in test_eps:
        m_c = ep_cand[ei].m_mat
        nb_c = ep_cand[ei].nbar
        m_sham = q_sham @ m_c
        m_mean = _make_mean_only(ei)
        silence_arm_rows["cand_fb_on"][ei] = [
            _evolve_matched_silence(snn_neutral, m_c, nb_c, maps.bn_input, sd, 512, sigma, fb_g) for sd in p2_seeds
        ]
        silence_arm_rows["cand_fb_off"][ei] = [
            _evolve_matched_silence(snn_neutral, m_c, nb_c, maps.bn_input, sd, 512, sigma, 0.0) for sd in p2_seeds
        ]
        silence_arm_rows["cand_sham_perm_fb"][ei] = [
            _evolve_matched_silence(snn_neutral, m_sham, nb_c, maps.bn_input, sd, 512, sigma, fb_g) for sd in p2_seeds
        ]
        silence_arm_rows["cand_mean_only_fb"][ei] = [
            _evolve_matched_silence(snn_neutral, m_mean, nb_c, maps.bn_input, sd, 512, sigma, fb_g) for sd in p2_seeds
        ]
        silence_arm_rows["legacy_v2"][ei] = [
            _evolve_matched_silence(snn_neutral, ep_leg_m[ei], ep_leg_nbar[ei], maps.bn_input, sd, 512, sigma, 0.0) for sd in p2_seeds
        ]

    # Also test competing order A->B->C->D vs D->C->B->A on same noise seeds
    seq_fwd_rows = [_evolve_matched_silence(snn_neutral, st_fwd.m_mat, st_fwd.nbar, maps.bn_input, sd, 512, sigma, fb_g) for sd in p2_seeds]
    seq_rev_rows = [_evolve_matched_silence(snn_neutral, st_rev.m_mat, st_rev.nbar, maps.bn_input, sd, 512, sigma, fb_g) for sd in p2_seeds]
    seq_fwd_sham_rows = [_evolve_matched_silence(snn_neutral, q_sham @ st_fwd.m_mat, st_fwd.nbar, maps.bn_input, sd, 512, sigma, fb_g) for sd in p2_seeds]

    def _cmp_lists(la: list[dict[str, Any]], lb: list[dict[str, Any]]) -> dict[str, Any]:
        both = 0
        diff_step = 0
        diff_neuron = 0
        same_step_diff_post7 = 0
        deltas: list[int] = []
        only_a = 0
        only_b = 0
        for ra, rb in zip(la, lb):
            if ra["event"] and rb["event"]:
                both += 1
                if ra["event_step"] != rb["event_step"]:
                    diff_step += 1
                    deltas.append(int(ra["event_step"]) - int(rb["event_step"]))
                else:
                    if ra["post7_spikes"] != rb["post7_spikes"]:
                        same_step_diff_post7 += 1
                if ra["first_neurons"] != rb["first_neurons"]:
                    diff_neuron += 1
            elif ra["event"]:
                only_a += 1
            elif rb["event"]:
                only_b += 1
        return {
            "n": len(la),
            "both_triggered": both,
            "only_a": only_a,
            "only_b": only_b,
            "diff_first_step": diff_step,
            "diff_first_neurons": diff_neuron,
            "same_step_diff_post7": same_step_diff_post7,
            "mean_step_a": float(np.mean([r["event_step"] for r in la if r["event"]])) if any(r["event"] for r in la) else None,
            "mean_step_b": float(np.mean([r["event_step"] for r in lb if r["event"]])) if any(r["event"] for r in lb) else None,
            "mean_abs_delta_step": float(np.mean([abs(x) for x in deltas])) if deltas else 0.0,
            "u_norm_mean_a": float(np.mean([r["u_norm_mean_pre"] for r in la])),
            "u_norm_max_a": float(np.max([r["u_norm_max_pre"] for r in la])),
            "v_norm_max_a": float(np.max([r["v_norm_max_pre"] for r in la])),
        }

    silence_comparisons: dict[str, Any] = {
        "zero_history_triggered": sum(1 for r in zero_rows if r["event"]),
        "zero_history_mean_step": float(np.mean([r["event_step"] for r in zero_rows if r["event"]])) if any(r["event"] for r in zero_rows) else None,
        "by_episode": {},
        "seq_fwd_vs_rev": _cmp_lists(seq_fwd_rows, seq_rev_rows),
        "seq_fwd_vs_zero": _cmp_lists(seq_fwd_rows, zero_rows),
        "seq_fwd_vs_sham": _cmp_lists(seq_fwd_rows, seq_fwd_sham_rows),
        "seq_rev_vs_zero": _cmp_lists(seq_rev_rows, zero_rows),
    }
    for idx_pos, ei in enumerate(test_eps):
        other_ei = test_eps[(idx_pos + 1) % len(test_eps)]
        silence_comparisons["by_episode"][str(ei)] = {
            "cand_fb_on_vs_zero": _cmp_lists(silence_arm_rows["cand_fb_on"][ei], zero_rows),
            "cand_fb_off_vs_zero": _cmp_lists(silence_arm_rows["cand_fb_off"][ei], zero_rows),
            "cand_fb_on_vs_fb_off": _cmp_lists(silence_arm_rows["cand_fb_on"][ei], silence_arm_rows["cand_fb_off"][ei]),
            "cand_fb_on_vs_sham_perm": _cmp_lists(silence_arm_rows["cand_fb_on"][ei], silence_arm_rows["cand_sham_perm_fb"][ei]),
            "cand_fb_on_vs_mean_only": _cmp_lists(silence_arm_rows["cand_fb_on"][ei], silence_arm_rows["cand_mean_only_fb"][ei]),
            "cand_fb_on_vs_other_ep": _cmp_lists(silence_arm_rows["cand_fb_on"][ei], silence_arm_rows["cand_fb_on"][other_ei]),
            "sham_perm_vs_zero": _cmp_lists(silence_arm_rows["cand_sham_perm_fb"][ei], zero_rows),
            "mean_only_vs_zero": _cmp_lists(silence_arm_rows["cand_mean_only_fb"][ei], zero_rows),
            "legacy_v2_vs_zero": _cmp_lists(silence_arm_rows["legacy_v2"][ei], zero_rows),
        }

    # ---- PART 3B: Real CPU downstream generation from actual triggered spikes (fixed noise seed 120000) ----
    # Pre-registered fixed indices (test_eps[:2], NOT cherry-picked by outputs) + competing seq_fwd vs seq_rev.
    downstream_rows: list[dict[str, Any]] = []

    def _run_downstream(label: str, ep_tag: str, row_ev: dict[str, Any] | None, nbar_val: float, dec_seed: int, read_override: np.ndarray | None = None) -> None:
        if row_ev is None or not row_ev["event"]:
            downstream_rows.append({
                "label": label, "ep_tag": ep_tag, "triggered": False, "event_step": None,
                "decode_seed": dec_seed, "status": "not_triggered", "output_text": "",
            })
            return
        snn_ev = row_ev["snn_at_event"]
        m_ev = row_ev["m_at_event"]
        if read_override is not None:
            rv = read_override
        elif m_ev is not None:
            if label.startswith("legacy"):
                rv, _ = read_episode_memory(m_ev, snn_ev)
            else:
                rv, _ = read_centered_delta(m_ev, snn_ev)
        else:
            rv = zero_v
        gen = _generate_single_step_intervention(
            torch_mod=backend.torch,
            model=backend.model,
            layers=backend.layers,
            tokenizer=backend.tokenizer,
            stop_ids=backend.stop_ids,
            confirmed_bos_id=backend.confirmed_bos_id,
            hidden_size=hidden_dim,
            capture_layer_index=int(proto.model.capture_layer_index),
            modulation_layer_index=int(proto.model.modulation_layer_index),
            max_new_tokens=int(args.max_new_tokens),
            decode_seed=dec_seed,
            temperature=float(proto.generation.temperature),
            top_p=float(proto.generation.top_p),
            repetition_penalty=float(proto.generation.repetition_penalty),
            read_v=rv,
            nbar=nbar_val,
            on_generated_hidden=lambda _h, _i, _t: None,
        )
        downstream_rows.append({
            "label": label,
            "ep_tag": ep_tag,
            "triggered": True,
            "event_step": row_ev["event_step"],
            "first_neurons": row_ev["first_neurons"],
            "post7_spikes": row_ev["post7_spikes"],
            "u_norm_mean_pre": row_ev["u_norm_mean_pre"],
            "u_norm_max_pre": row_ev["u_norm_max_pre"],
            "decode_seed": dec_seed,
            "status": gen.status,
            "finish_reason": gen.finish_reason,
            "start_kind": gen.start_kind,
            "output_len": len(gen.output_token_ids),
            "output_token_ids": gen.output_token_ids,
            "output_text": gen.output_text,
            "dtype": gen.dtype,
            "h0_norm": gen.h0_norm,
            "v_norm": gen.v_norm,
            "alpha": gen.alpha,
            "effective_delta_norm": gen.effective_delta_norm,
            "changed_values": gen.changed_values,
            "error": gen.error,
        })

    # Choose first noise seed index where zero_rows triggered (pre-registered rule, zero output peeking)
    trig_idx = next((k for k, r in enumerate(zero_rows) if r["event"]), 0)
    trig_seed = p2_seeds[trig_idx]
    for pos, ei in enumerate(test_eps[:2]):
        dseed = 73150 + pos
        other_ei = test_eps[(pos + 1) % len(test_eps)]
        _run_downstream("zero_history", f"ep{ei}", zero_rows[trig_idx], 0.0, dseed)
        _run_downstream("legacy_v2", f"ep{ei}", silence_arm_rows["legacy_v2"][ei][trig_idx], ep_leg_nbar[ei], dseed)
        _run_downstream("cand_fb_on", f"ep{ei}", silence_arm_rows["cand_fb_on"][ei][trig_idx], ep_cand[ei].nbar, dseed)
        _run_downstream("cand_fb_off", f"ep{ei}", silence_arm_rows["cand_fb_off"][ei][trig_idx], ep_cand[ei].nbar, dseed)
        _run_downstream("cand_sham_perm_fb", f"ep{ei}", silence_arm_rows["cand_sham_perm_fb"][ei][trig_idx], ep_cand[ei].nbar, dseed)
        _run_downstream("cand_mean_only_fb", f"ep{ei}", silence_arm_rows["cand_mean_only_fb"][ei][trig_idx], ep_cand[ei].nbar, dseed)
        _run_downstream("mismatched_other_ep", f"ep{ei}_uses_ep{other_ei}", silence_arm_rows["cand_fb_on"][other_ei][trig_idx], ep_cand[other_ei].nbar, dseed)

    # Also test competing multi-episode orders on fixed decode seed 73160
    _run_downstream("zero_history", "seq_cmp", zero_rows[trig_idx], 0.0, 73160)
    _run_downstream("cand_seq_fwd", f"seq_{seq_fwd}", seq_fwd_rows[trig_idx], st_fwd.nbar, 73160)
    _run_downstream("cand_seq_rev", f"seq_{seq_rev}", seq_rev_rows[trig_idx], st_rev.nbar, 73160)
    _run_downstream("cand_seq_fwd_sham", f"seq_{seq_fwd}_sham", seq_fwd_sham_rows[trig_idx], st_fwd.nbar, 73160)

    with (out_dir / "downstream_real_cpu.jsonl").open("w", encoding="utf-8") as f:
        for row in downstream_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Save anonymous blind pack (CSPRNG shuffle; key and shuffle seed isolated separately)
    blind_shuffle_seed = int(secrets.randbelow(2**31))
    rng_blind = np.random.Generator(np.random.PCG64(blind_shuffle_seed))
    perm_idx = rng_blind.permutation(len(downstream_rows))
    blind_pack = []
    blind_items = []
    for bi, orig_i in enumerate(perm_idx):
        r = downstream_rows[int(orig_i)]
        bid = f"item_{bi + 1:02d}"
        blind_pack.append({
            "id": bid,
            "triggered": r["triggered"],
            "status": r["status"],
            "output_text": r["output_text"],
            "output_len": r.get("output_len", 0),
        })
        blind_items.append({
            "id": bid,
            "label": r["label"],
            "ep_tag": r["ep_tag"],
            "decode_seed": r["decode_seed"],
            "event_step": r.get("event_step"),
            "alpha": r.get("alpha"),
        })
    (out_dir / "blind_text_pack.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in blind_pack) + "\n", encoding="utf-8"
    )
    (out_dir / "blind_key_isolated.json").write_text(
        json.dumps({"blind_shuffle_seed": blind_shuffle_seed, "items": blind_items}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # ---- PART 3C: Isolated FORCED step-0 logits probe (NOT autonomous trigger!) ----
    # Fixed common query vector: snn_ev from zero_rows[trig_idx] (if triggered, else snn_impulse).
    probe_snn = zero_rows[trig_idx]["snn_at_event"] if zero_rows[trig_idx]["event"] else snn_impulse
    logits_zero, info_zero = _forward_step0_logits(backend, proto, zero_v, 0.0)
    top_zero = int(np.argmax(logits_zero))
    forced_rows: list[dict[str, Any]] = []
    ep_cand_logits: dict[int, np.ndarray] = {}
    ep_leg_logits: dict[int, np.ndarray] = {}
    for ei in valid_eps:
        v_leg, _ = read_episode_memory(ep_leg_m[ei], probe_snn)
        l_leg, i_leg = _forward_step0_logits(backend, proto, v_leg, ep_leg_nbar[ei])
        ep_leg_logits[ei] = l_leg

        v_c, _ = read_centered_delta(ep_cand[ei].m_mat, probe_snn)
        l_c, i_c = _forward_step0_logits(backend, proto, v_c, ep_cand[ei].nbar)
        ep_cand_logits[ei] = l_c

        v_sh, _ = read_centered_delta(q_sham @ ep_cand[ei].m_mat, probe_snn)
        l_sh, i_sh = _forward_step0_logits(backend, proto, v_sh, ep_cand[ei].nbar)

        v_mn, _ = read_centered_delta(_make_mean_only(ei), probe_snn)
        l_mn, i_mn = _forward_step0_logits(backend, proto, v_mn, ep_cand[ei].nbar)

        forced_rows.append({
            "ep_idx": ei,
            "legacy_tv_vs_zero": _softmax_tv(l_leg, logits_zero),
            "legacy_alpha": i_leg["alpha"],
            "legacy_eff_delta": i_leg["effective_delta_norm"],
            "legacy_top1": backend.tokenizer.decode([int(np.argmax(l_leg))]),
            "cand_tv_vs_zero": _softmax_tv(l_c, logits_zero),
            "cand_alpha": i_c["alpha"],
            "cand_eff_delta": i_c["effective_delta_norm"],
            "cand_top1": backend.tokenizer.decode([int(np.argmax(l_c))]),
            "sham_tv_vs_zero": _softmax_tv(l_sh, logits_zero),
            "sham_vs_cand_tv": _softmax_tv(l_sh, l_c),
            "sham_top1": backend.tokenizer.decode([int(np.argmax(l_sh))]),
            "mean_only_tv_vs_zero": _softmax_tv(l_mn, logits_zero),
            "mean_only_vs_cand_tv": _softmax_tv(l_mn, l_c),
            "mean_only_top1": backend.tokenizer.decode([int(np.argmax(l_mn))]),
        })

    pair_tv_cand: list[float] = []
    pair_tv_leg: list[float] = []
    for i_pos in range(len(valid_eps)):
        for j_pos in range(i_pos + 1, len(valid_eps)):
            ei, ej = valid_eps[i_pos], valid_eps[j_pos]
            pair_tv_cand.append(_softmax_tv(ep_cand_logits[ei], ep_cand_logits[ej]))
            pair_tv_leg.append(_softmax_tv(ep_leg_logits[ei], ep_leg_logits[ej]))

    # Multi-episode forced logits check: fwd vs rev vs zero
    vf, _ = read_centered_delta(st_fwd.m_mat, probe_snn)
    vr, _ = read_centered_delta(st_rev.m_mat, probe_snn)
    lf, _ = _forward_step0_logits(backend, proto, vf, st_fwd.nbar)
    lr, _ = _forward_step0_logits(backend, proto, vr, st_rev.nbar)

    forced_probe = {
        "note": "ISOLATED FORCED fixed-query step-0 logits measurement; NOT autonomous trigger or semantic evidence.",
        "probe_query_seed": trig_seed,
        "zero_top1": backend.tokenizer.decode([top_zero]),
        "zero_h0_norm": info_zero["h0_norm"],
        "per_episode": forced_rows,
        "pairwise_cand_tv_min": float(min(pair_tv_cand)) if pair_tv_cand else 0.0,
        "pairwise_cand_tv_mean": float(np.mean(pair_tv_cand)) if pair_tv_cand else 0.0,
        "pairwise_cand_tv_max": float(max(pair_tv_cand)) if pair_tv_cand else 0.0,
        "pairwise_legacy_tv_min": float(min(pair_tv_leg)) if pair_tv_leg else 0.0,
        "pairwise_legacy_tv_mean": float(np.mean(pair_tv_leg)) if pair_tv_leg else 0.0,
        "pairwise_legacy_tv_max": float(max(pair_tv_leg)) if pair_tv_leg else 0.0,
        "seq_fwd_vs_rev_tv": _softmax_tv(lf, lr),
        "seq_fwd_vs_zero_tv": _softmax_tv(lf, logits_zero),
        "seq_rev_vs_zero_tv": _softmax_tv(lr, logits_zero),
        "seq_fwd_top1": backend.tokenizer.decode([int(np.argmax(lf))]),
        "seq_rev_top1": backend.tokenizer.decode([int(np.argmax(lr))]),
    }

    np.savez_compressed(
        out_dir / "geometry_arrays.npz",
        key_raw_cos=key_raw_cos,
        key_cen_cos=key_cen_cos,
        hbar_cos=hbar_cos,
        ep_a_raw=np.stack(ep_a_raw, axis=0),
        ep_a_centered=np.stack(ep_a_centered, axis=0),
        ep_hbar=np.stack(ep_hbar, axis=0),
    )

    wall_sec = round(time.monotonic() - t0, 3)
    summary = {
        "created_utc": _utc_now(),
        "wall_seconds": wall_sec,
        "device": "cpu",
        "threads": threads,
        "model_identity": backend.identity(),
        "frozen_params": {
            "n_episodes": int(args.n_episodes),
            "valid_episodes": valid_eps,
            "max_new_tokens": int(args.max_new_tokens),
            "part1_noise_seeds": [110000, 110000 + int(args.part1_seeds) - 1],
            "part2_noise_seeds": [120000, 120000 + int(args.part2_seeds) - 1],
            "downstream_trigger_noise_seed": trig_seed,
            "step_decay": DEFAULT_STEP_DECAY,
            "delta_eta": DEFAULT_DELTA_ETA,
            "mean_lr": DEFAULT_MEAN_LR,
            "activity_max_norm": DEFAULT_ACTIVITY_MAX_NORM,
            "feedback_gain": float(args.feedback_gain),
            "sham_seed": 73701,
        },
        "episode_geometry_summary": {
            "key_raw_offdiag_cos_mean": float(np.mean(key_raw_cos[~np.eye(n_ep, dtype=bool)])) if n_ep > 1 else 0.0,
            "key_cen_offdiag_cos_mean": float(np.mean(key_cen_cos[~np.eye(n_ep, dtype=bool)])) if n_ep > 1 else 0.0,
            "hbar_offdiag_cos_mean": float(np.mean(hbar_cos[~np.eye(n_ep, dtype=bool)])) if n_ep > 1 else 0.0,
        },
        "competition_and_svd": comp_report,
        "zero_noise_stability": stability,
        "silence_specificity": silence_comparisons,
        "forced_step0_logits_probe": forced_probe,
        "downstream_count": len(downstream_rows),
        "downstream_triggered_count": sum(1 for r in downstream_rows if r["triggered"]),
        "files": [
            "part1_checkpoint_audit.json",
            "episodes.jsonl",
            "downstream_real_cpu.jsonl",
            "blind_text_pack.jsonl",
            "blind_key_isolated.json",
            "geometry_arrays.npz",
            "probe_summary.json",
        ],
    }
    (out_dir / "probe_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[probe] done in {wall_sec}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(
        "[POLICY BLOCK] 历史 Qwen2.5-0.5B 探针已停用，只保留历史存档供只读审计。"
        " 活动入口仅允许 01-ai/Yi-1.5-9B Base (80d5471b1eae28beae33e06eadbd4b48e74d4ce1)+NF4+核验 v18。"
    )
