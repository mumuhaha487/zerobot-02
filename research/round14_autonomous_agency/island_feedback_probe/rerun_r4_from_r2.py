"""Correction pass re-running ONLY the affected exact first-event downstream batch
and forced step-0 logits probe from an archived r2 probe directory (read-only).

Does NOT re-run the 8 episode generations, 256-seed audit, or 64-seed silence sweep.
No hardcoded private paths, run IDs, or blind-key mappings.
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
import secrets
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
from engine import read_episode_memory, write_episode_memory  # type: ignore
from feedback_proto import (
    DEFAULT_ACTIVITY_MAX_NORM,
    DEFAULT_DELTA_ETA,
    DEFAULT_MEAN_LR,
    CenteredDeltaState,
    make_orthogonal_row_transform,
    read_centered_delta,
    write_centered_delta,
)
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from run_probe import _evolve_matched_silence, _forward_step0_logits, _softmax_tv

_OUTPUT_FILES = (
    "downstream_r4_at_event.jsonl",
    "r4_summary.json",
    "blind_text_pack_r4.jsonl",
    "blind_key_isolated_r4.json",
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rebuild_neutral_snn(proto: Any) -> PlasticSNN:
    snn_pre16 = PlasticSNN(proto.snn, int(proto.seeds.snn_init))
    rng_pre16 = np.random.Generator(np.random.PCG64(int(proto.seeds.snn_noise)))
    sigma = float(proto.snn.noise_sigma)
    n = int(proto.snn.n_neurons)
    for _ in range(512):
        noise = rng_pre16.normal(0.0, sigma, size=n)
        res = snn_pre16.step(u=None, noise=noise, plastic=True)
        if res.event:
            break
    snn_neutral = PlasticSNN(proto.snn, int(proto.seeds.snn_init))
    snn_neutral.w_rec = snn_pre16.w_rec.copy()
    return snn_neutral


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Re-run exact first-event downstream + forced logits from r2 archive")
    ap.add_argument("--r2-dir", required=True, help="Read-only r2 output directory")
    ap.add_argument("--out-dir", required=True, help="Fresh r4 output directory (refuses overwriting result files)")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--blind-seed", type=int, default=None, help="Optional shuffle seed; default CSPRNG")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    threads = max(1, min(3, int(args.threads)))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)

    r2_dir = Path(args.r2_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    for name in _OUTPUT_FILES:
        if (out_dir / name).exists():
            raise FileExistsError(f"拒绝覆盖既有 r4 输出文件：{out_dir / name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    r2_summary = json.loads((r2_dir / "probe_summary.json").read_text(encoding="utf-8"))
    r2_eps = [json.loads(line) for line in (r2_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    r2_down = [json.loads(line) for line in (r2_dir / "downstream_real_cpu.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    geom = np.load(r2_dir / "geometry_arrays.npz", allow_pickle=False)
    ep_a_raw = np.array(geom["ep_a_raw"], dtype=np.float64)
    ep_a_centered = np.array(geom["ep_a_centered"], dtype=np.float64)
    ep_hbar = np.array(geom["ep_hbar"], dtype=np.float64)

    fp = r2_summary["frozen_params"]
    valid_eps = [int(x) for x in fp["valid_episodes"]]
    test_eps = valid_eps[:4]
    seq_fwd = valid_eps[:4]
    seq_rev = list(reversed(seq_fwd))
    trig_seed = int(fp["downstream_trigger_noise_seed"])
    fb_g = float(fp["feedback_gain"])
    delta_eta = float(fp["delta_eta"])
    mean_lr = float(fp["mean_lr"])
    act_cap = float(fp["activity_max_norm"])
    max_new_tokens = int(fp["max_new_tokens"])
    sham_seed = int(fp["sham_seed"])

    proto = load_protocol()
    n_neurons = int(proto.snn.n_neurons)
    hidden_dim = int(ep_hbar.shape[1])
    sigma = float(proto.snn.noise_sigma)

    # Rebuild exact single-episode memories & verify exact norm match against r2 episodes.jsonl
    ep_leg_m: list[np.ndarray] = []
    ep_leg_nbar: list[float] = []
    ep_cand: list[CenteredDeltaState] = []
    max_m_norm_diff = 0.0
    for rec in r2_eps:
        ei = int(rec["ep_idx"])
        al = ep_a_raw[ei]
        nr = float(np.linalg.norm(al))
        al_b = (al / nr) if nr > act_cap else al
        ml, _mass_l, nbar_l, _cnt_l, _wrote_l = write_episode_memory(
            np.zeros((n_neurons, hidden_dim), dtype=np.float64), 0.0, 0.0, 0, al_b, ep_hbar[ei]
        )
        st_c, _cinfo = write_centered_delta(
            CenteredDeltaState.zeros(n_neurons, hidden_dim),
            ep_a_raw[ei],
            ep_hbar[ei],
            delta_eta=delta_eta,
            mean_lr=mean_lr,
            max_norm=act_cap,
        )
        ep_leg_m.append(ml)
        ep_leg_nbar.append(nbar_l)
        ep_cand.append(st_c)
        max_m_norm_diff = max(
            max_m_norm_diff,
            abs(float(np.linalg.norm(ml)) - float(rec["legacy_m_fro"])),
            abs(float(np.linalg.norm(st_c.m_mat)) - float(rec["cand_info"]["m_fro_after"])),
        )
    if max_m_norm_diff > 1e-10:
        raise RuntimeError(f"重建记忆矩阵与 r2 范数不一致：{max_m_norm_diff}")

    h_mean_all = np.mean(np.stack([ep_hbar[i] for i in valid_eps], axis=0), axis=0)
    hm_n = float(np.linalg.norm(h_mean_all))

    def _make_mean_only(i: int) -> np.ndarray:
        hi_n = float(np.linalg.norm(ep_hbar[i]))
        h_scaled = h_mean_all * (hi_n / (hm_n + 1e-12)) if hm_n > 1e-12 else np.zeros_like(h_mean_all)
        return delta_eta * np.outer(ep_a_centered[i], h_scaled)

    def _build_seq_cand(order: list[int]) -> CenteredDeltaState:
        st_s = CenteredDeltaState.zeros(n_neurons, hidden_dim)
        for ei in order:
            st_s, _ = write_centered_delta(
                st_s, ep_a_raw[ei], ep_hbar[ei], delta_eta=delta_eta, mean_lr=mean_lr, max_norm=act_cap
            )
        return st_s

    st_fwd = _build_seq_cand(seq_fwd)
    st_rev = _build_seq_cand(seq_rev)
    q_sham = make_orthogonal_row_transform(n_neurons, seed=sham_seed)

    # Load offline CPU Qwen2.5-0.5B
    snap = discover_complete_qwen_snapshot(args.model_path)
    backend = DevQwenBackend(snap, threads=threads, hf_cache_dir=out_dir / "_hf_offline_env", device="cpu")
    maps = build_shared_maps(hidden_dim=backend.hidden_size, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    snn_neutral = _rebuild_neutral_snn(proto)

    # Run fixed-seed silent evolution using FIXED _evolve_matched_silence (returns exact t AND t+7)
    def _ev(m_mat: np.ndarray | None, nbar_v: float, gain: float) -> dict[str, Any]:
        return _evolve_matched_silence(snn_neutral, m_mat, nbar_v, maps.bn_input, trig_seed, 512, sigma, gain)

    ev_zero = _ev(None, 0.0, 0.0)
    ev_map: dict[tuple[str, int | str], tuple[dict[str, Any], float, bool]] = {}
    for ei in test_eps[:2]:
        ev_map[("zero_history", ei)] = (ev_zero, 0.0, False)
        ev_map[("legacy_v2", ei)] = (_ev(ep_leg_m[ei], ep_leg_nbar[ei], 0.0), ep_leg_nbar[ei], True)
        ev_map[("cand_fb_on", ei)] = (_ev(ep_cand[ei].m_mat, ep_cand[ei].nbar, fb_g), ep_cand[ei].nbar, False)
        ev_map[("cand_fb_off", ei)] = (_ev(ep_cand[ei].m_mat, ep_cand[ei].nbar, 0.0), ep_cand[ei].nbar, False)
        ev_map[("cand_sham_perm_fb", ei)] = (_ev(q_sham @ ep_cand[ei].m_mat, ep_cand[ei].nbar, fb_g), ep_cand[ei].nbar, False)
        ev_map[("cand_mean_only_fb", ei)] = (_ev(_make_mean_only(ei), ep_cand[ei].nbar, fb_g), ep_cand[ei].nbar, False)
    ev_fwd = _ev(st_fwd.m_mat, st_fwd.nbar, fb_g)
    ev_rev = _ev(st_rev.m_mat, st_rev.nbar, fb_g)
    ev_fwd_sham = _ev(q_sham @ st_fwd.m_mat, st_fwd.nbar, fb_g)

    zero_v = np.zeros(hidden_dim, dtype=np.float64)

    # Exact 18 rows in the same order as r2/downstream_real_cpu.jsonl
    specs: list[tuple[str, str, dict[str, Any], float, bool, int]] = []
    for pos, ei in enumerate(test_eps[:2]):
        dseed = 73150 + pos
        other_ei = test_eps[(pos + 1) % len(test_eps)]
        if ("cand_fb_on", other_ei) not in ev_map:
            ev_map[("cand_fb_on", other_ei)] = (_ev(ep_cand[other_ei].m_mat, ep_cand[other_ei].nbar, fb_g), ep_cand[other_ei].nbar, False)
        for lbl in ("zero_history", "legacy_v2", "cand_fb_on", "cand_fb_off", "cand_sham_perm_fb", "cand_mean_only_fb"):
            row_e, nb_v, is_leg = ev_map[(lbl, ei)]
            specs.append((lbl, f"ep{ei}", row_e, nb_v, is_leg, dseed))
        row_o, nb_o, _ = ev_map[("cand_fb_on", other_ei)]
        specs.append(("mismatched_other_ep", f"ep{ei}_uses_ep{other_ei}", row_o, nb_o, False, dseed))
    specs.extend([
        ("zero_history", "seq_cmp", ev_zero, 0.0, False, 73160),
        ("cand_seq_fwd", f"seq_{seq_fwd}", ev_fwd, st_fwd.nbar, False, 73160),
        ("cand_seq_rev", f"seq_{seq_rev}", ev_rev, st_rev.nbar, False, 73160),
        ("cand_seq_fwd_sham", f"seq_{seq_fwd}_sham", ev_fwd_sham, st_fwd.nbar, False, 73160),
    ])
    if len(specs) != len(r2_down):
        raise RuntimeError(f"specs len {len(specs)} != r2 downstream len {len(r2_down)}")

    r4_rows: list[dict[str, Any]] = []
    max_r2_plus7_vnorm_diff = 0.0
    max_r2_plus7_alpha_diff = 0.0
    for idx_row, ((lbl, ep_tag, row_ev, nbar_v, is_leg, dseed), r2_row) in enumerate(zip(specs, r2_down)):
        if r2_row["label"] != lbl or r2_row["ep_tag"] != ep_tag or int(r2_row["decode_seed"]) != dseed:
            raise RuntimeError(f"row {idx_row} spec mismatch vs r2: {(lbl, ep_tag, dseed)} vs {r2_row}")
        if not row_ev["event"]:
            r4_rows.append({
                "row_idx": idx_row,
                "label": lbl,
                "ep_tag": ep_tag,
                "noise_seed": trig_seed,
                "decode_seed": dseed,
                "triggered": False,
                "r4_trigger_step": None,
                "r4_read_step": None,
                "r2_read_step_delayed7": (int(r2_row["event_step"]) + 7) if r2_row.get("event_step") is not None else None,
                "status": "not_triggered",
                "output_text": "",
                "writeback_applied": False,
            })
            continue

        # Cross-verify that r2's recorded v_norm/alpha actually came from t+7 (snn_plus7, m_plus7)
        if row_ev["m_plus7"] is not None:
            rv_p7, _ = (read_episode_memory if is_leg else read_centered_delta)(row_ev["m_plus7"], row_ev["snn_plus7"])
        else:
            rv_p7 = zero_v
        p7_vn = float(np.linalg.norm(rv_p7))
        p7_alpha = float(0.5 * np.tanh(p7_vn / (nbar_v + 1e-8))) if (p7_vn > 1e-12 and nbar_v > 1e-12) else 0.0
        max_r2_plus7_vnorm_diff = max(max_r2_plus7_vnorm_diff, abs(p7_vn - float(r2_row["v_norm"])))
        max_r2_plus7_alpha_diff = max(max_r2_plus7_alpha_diff, abs(p7_alpha - float(r2_row["alpha"])))

        # Now read EXACT first-event state (snn_at_event, m_at_event)
        if row_ev["m_at_event"] is not None:
            rv_t0, _ = (read_episode_memory if is_leg else read_centered_delta)(row_ev["m_at_event"], row_ev["snn_at_event"])
        else:
            rv_t0 = zero_v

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
            max_new_tokens=max_new_tokens,
            decode_seed=dseed,
            temperature=float(proto.generation.temperature),
            top_p=float(proto.generation.top_p),
            repetition_penalty=float(proto.generation.repetition_penalty),
            read_v=rv_t0,
            nbar=nbar_v,
            on_generated_hidden=lambda _h, _i, _t: None,
        )
        ev_step = int(row_ev["event_step"])
        r4_rows.append({
            "row_idx": idx_row,
            "label": lbl,
            "ep_tag": ep_tag,
            "noise_seed": trig_seed,
            "decode_seed": dseed,
            "triggered": True,
            "r4_trigger_step": ev_step,
            "r4_read_step": ev_step,
            "r2_read_step_delayed7": ev_step + 7,
            "first_neurons": row_ev["first_neurons"],
            "post7_spikes": row_ev["post7_spikes"],
            "input_source": gen.start_kind,
            "input_token_ids": gen.start_input_ids,
            "writeback_applied": False,
            "writeback_count": 0,
            "status": gen.status,
            "finish_reason": gen.finish_reason,
            "dtype": gen.dtype,
            "h0_norm": gen.h0_norm,
            "v_norm": gen.v_norm,
            "alpha": gen.alpha,
            "effective_delta_norm": gen.effective_delta_norm,
            "changed_values": gen.changed_values,
            "output_len": len(gen.output_token_ids),
            "output_token_ids": gen.output_token_ids,
            "output_text": gen.output_text,
            "error": gen.error,
            "r2_delayed7_ref": {
                "v_norm": float(r2_row["v_norm"]),
                "alpha": float(r2_row["alpha"]),
                "effective_delta_norm": float(r2_row["effective_delta_norm"]),
                "output_len": int(r2_row["output_len"]),
                "output_token_ids": r2_row["output_token_ids"],
                "output_text": r2_row["output_text"],
                "same_tokens_as_r4": gen.output_token_ids == r2_row["output_token_ids"],
                "same_text_as_r4": gen.output_text == r2_row["output_text"],
            },
        })
        print(
            f"[r4 {idx_row:02d}] {lbl} ({ep_tag}) t={ev_step} (vs r2 t+7={ev_step+7}) "
            f"alpha={gen.alpha:.5f} (r2={r2_row['alpha']:.5f}) same_tok={gen.output_token_ids == r2_row['output_token_ids']}",
            flush=True,
        )

    with (out_dir / "downstream_r4_at_event.jsonl").open("w", encoding="utf-8") as f:
        for row in r4_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Mechanistic pairwise exact-equality checks (NO semantic judgment!)
    by_key = {(r["label"], r["ep_tag"]): r for r in r4_rows}
    pair_checks: dict[str, Any] = {}
    for ei in test_eps[:2]:
        tag = f"ep{ei}"
        other_ei = test_eps[(test_eps.index(ei) + 1) % len(test_eps)]
        on_r = by_key[("cand_fb_on", tag)]
        off_r = by_key[("cand_fb_off", tag)]
        mn_r = by_key[("cand_mean_only_fb", tag)]
        sh_r = by_key[("cand_sham_perm_fb", tag)]
        mm_r = by_key[("mismatched_other_ep", f"ep{ei}_uses_ep{other_ei}")]
        z_r = by_key[("zero_history", tag)]
        pair_checks[tag] = {
            "fb_on_vs_fb_off_exact_text": on_r["output_text"] == off_r["output_text"],
            "fb_on_vs_fb_off_exact_tokens": on_r["output_token_ids"] == off_r["output_token_ids"],
            "fb_on_vs_fb_off_alpha_diff": abs(float(on_r["alpha"]) - float(off_r["alpha"])),
            "fb_on_vs_mean_only_exact_text": on_r["output_text"] == mn_r["output_text"],
            "fb_on_vs_sham_perm_exact_text": on_r["output_text"] == sh_r["output_text"],
            "fb_on_vs_mismatched_exact_text": on_r["output_text"] == mm_r["output_text"],
            "fb_on_vs_zero_exact_text": on_r["output_text"] == z_r["output_text"],
            "mean_only_vs_zero_exact_text": mn_r["output_text"] == z_r["output_text"],
            "sham_perm_vs_zero_exact_text": sh_r["output_text"] == z_r["output_text"],
            "fb_off_vs_zero_exact_text": off_r["output_text"] == z_r["output_text"],
        }

    # New independent anonymous blind pack (CSPRNG shuffle, NOT hardcoded in public code)
    blind_seed = int(secrets.randbelow(2**31)) if args.blind_seed is None else int(args.blind_seed)
    rng_b = np.random.Generator(np.random.PCG64(blind_seed))
    perm = rng_b.permutation(len(r4_rows))
    blind_pack = []
    blind_key = {"blind_shuffle_seed": blind_seed, "items": []}
    for bi, orig_i in enumerate(perm):
        r = r4_rows[int(orig_i)]
        bid = f"r4_item_{bi + 1:02d}"
        blind_pack.append({
            "id": bid,
            "triggered": r["triggered"],
            "status": r["status"],
            "output_len": r.get("output_len", 0),
            "output_text": r["output_text"],
        })
        blind_key["items"].append({
            "id": bid,
            "row_idx": r["row_idx"],
            "label": r["label"],
            "ep_tag": r["ep_tag"],
            "noise_seed": r["noise_seed"],
            "decode_seed": r["decode_seed"],
            "r4_read_step": r["r4_read_step"],
            "alpha": r.get("alpha"),
        })
    (out_dir / "blind_text_pack_r4.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in blind_pack) + "\n", encoding="utf-8"
    )
    (out_dir / "blind_key_isolated_r4.json").write_text(
        json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Re-run isolated FORCED fixed-query step-0 logits probe at exact t=first_step
    probe_snn = ev_zero["snn_at_event"]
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
        l_sh, _i_sh = _forward_step0_logits(backend, proto, v_sh, ep_cand[ei].nbar)

        v_mn, _ = read_centered_delta(_make_mean_only(ei), probe_snn)
        l_mn, _i_mn = _forward_step0_logits(backend, proto, v_mn, ep_cand[ei].nbar)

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
    for i_p in range(len(valid_eps)):
        for j_p in range(i_p + 1, len(valid_eps)):
            ei, ej = valid_eps[i_p], valid_eps[j_p]
            pair_tv_cand.append(_softmax_tv(ep_cand_logits[ei], ep_cand_logits[ej]))
            pair_tv_leg.append(_softmax_tv(ep_leg_logits[ei], ep_leg_logits[ej]))

    vf, _ = read_centered_delta(st_fwd.m_mat, probe_snn)
    vr, _ = read_centered_delta(st_rev.m_mat, probe_snn)
    lf, _ = _forward_step0_logits(backend, proto, vf, st_fwd.nbar)
    lr, _ = _forward_step0_logits(backend, proto, vr, st_rev.nbar)

    forced_probe = {
        "note": "ISOLATED FORCED fixed-query step-0 logits at exact t=first_step (replaces r2's t+7 delayed measurement).",
        "probe_query_seed": trig_seed,
        "probe_read_step": int(ev_zero["event_step"]),
        "r2_probe_read_step_delayed7": int(ev_zero["event_step"]) + 7,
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

    wall_sec = round(time.monotonic() - t0, 3)
    summary = {
        "created_utc": _utc_now(),
        "wall_seconds": wall_sec,
        "correction_note": "r2 downstream 18 rows and forced logits probe read t+7 (delayed 7 steps); r4 fixes snapshot to exact t=first_step without changing seeds, model, thresholds, gain, or episodes.",
        "device": "cpu",
        "threads": threads,
        "model_identity": backend.identity(),
        "reused_params_from_r2": fp,
        "verification": {
            "max_rebuilt_m_norm_diff_vs_r2": max_m_norm_diff,
            "max_r2_plus7_vnorm_diff": max_r2_plus7_vnorm_diff,
            "max_r2_plus7_alpha_diff": max_r2_plus7_alpha_diff,
            "downstream_total": len(r4_rows),
            "downstream_triggered": sum(1 for r in r4_rows if r["triggered"]),
            "same_tokens_as_r2_delayed7_count": sum(1 for r in r4_rows if r.get("r2_delayed7_ref", {}).get("same_tokens_as_r4")),
        },
        "pairwise_exact_equality_checks": pair_checks,
        "forced_step0_logits_probe_at_event": forced_probe,
        "files": list(_OUTPUT_FILES),
    }
    (out_dir / "r4_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[r4] done in {wall_sec}s | max_m_diff={max_m_norm_diff:.2e} "
        f"| max_r2_p7_vnorm_diff={max_r2_plus7_vnorm_diff:.2e} "
        f"| same_tok_as_r2_p7={summary['verification']['same_tokens_as_r2_delayed7_count']}/{len(r4_rows)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(
        "[POLICY BLOCK] 历史 Qwen2.5-0.5B 探针已停用，只保留历史存档供只读审计。"
        " 活动入口仅允许 01-ai/Yi-1.5-9B Base (80d5471b1eae28beae33e06eadbd4b48e74d4ce1)+NF4+核验 v18。"
    )
