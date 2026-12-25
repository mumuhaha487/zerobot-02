"""Isolated Yi-1.5-9B Base NF4 diagnostic: cross-interference trace transfer into novel N.

Reuses published modules read-only (ZERO edits to prior code):
- island_scene_trace/run_scene_trace.py: YiBaseBackend
- island_scene_trace/scene_memory.py: PlasticSNN, CenteredDeltaState, write_centered_delta, etc.
- snn_reentry/reentry/sampling.py: make_rng, sample_next_token

No BOS-only wakes, no multi-layer edits, no history/KV reuse, no reward or prompt templates.
Explicitly marked is_formal=False (Base model only, no v18 adapter).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ST_ROOT = R14_ROOT / "island_scene_trace"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(ST_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from envs_11_zh import TRANSFER_ENVS  # type: ignore
from run_scene_trace import HookStats, YiBaseBackend, _append_jsonl, _utc_now, _write_json  # type: ignore
from scene_memory import (  # type: ignore
    CenteredDeltaState,
    CenteredEpisodeAccumulator,
    DEFAULT_ACTIVITY_MAX_NORM,
    DEFAULT_DELTA_ETA,
    DEFAULT_MEAN_LR,
    DEFAULT_STEP_DECAY,
    PlasticSNN,
    cosine_sim,
    evolve_silent_steps,
    keyfree_mean_hres_readout,
    make_matched_readout,
    make_shared_context,
    matrix_spectrum_stats,
    project_hidden,
    read_centered_delta,
    shuffled_key_readout,
    spatial_center_and_bound,
    step0_distribution_metrics,
    token_bias_alignment,
    write_centered_delta,
)
from reentry.sampling import make_rng, sample_next_token  # type: ignore
from trace_analysis import build_dual_paired_blind_pack, offline_cross_key_audit  # type: ignore

# Frozen schedule & seeds (do NOT tune on outputs).
SILENCE_BETWEEN_U = 8
MAX_SILENCE_WAIT = 512
MAX_NEW_TOKENS_SELF = 32
MAX_NEW_TOKENS_NOVEL = 32

SEED_Y_BASE = 81000
SEED_YP_BASE = 82000
SEED_SILENCE_NOISE_BASE = 85000
SEED_NOVEL_DECODE_BASE = 86000
SEED_SHUF_PERM_BASE = 87000

EXPRESSION_ARMS = (
    "main_Y",
    "swap_Yp_mem_only",
    "drop_Y_mem_only",
    "shuffled_query_same_M",
    "keyfree_mean_same_M",
    "zero_injection",
)


def generate_from_novel_prefix_hooked(
    backend: YiBaseBackend,
    prefix_text: str,
    *,
    max_new_tokens: int,
    decode_seed: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    v_read: np.ndarray | None,
    nbar: float,
    match_delta_norm: float | None = None,
) -> dict[str, Any]:
    """Fresh no-history call on objective observation N; single-step layer-18 hook at N[-1]."""
    torch = backend.torch
    prefix_ids = backend.tokenize_raw(prefix_text)
    if not prefix_ids:
        raise RuntimeError("Novel observation N encoded to 0 tokens")
    stats = HookStats()
    hook_fn = backend._make_single_step_hook(
        v_read=v_read,
        nbar=nbar,
        match_delta_norm=match_delta_norm,
        stats=stats,
        capture_buf=None,
    )
    rng = make_rng(decode_seed)
    gen_ids: list[int] = []
    finish_reason = "length"
    handle = backend.layers[backend.layer_index].register_forward_hook(hook_fn)
    try:
        with torch.inference_mode():
            inp = torch.tensor([prefix_ids], dtype=torch.long, device=backend.device)
            out = backend.model(input_ids=inp, use_cache=True)
            if not stats.dtype:
                stats.dtype = str(out.logits.dtype)
            past_kv = out.past_key_values
            step0_t = out.logits[0, -1, :].to(torch.float32)
            step0_logp = torch.log_softmax(step0_t, dim=-1).cpu().numpy()
            next_logits = step0_t.cpu().numpy()

            for step_idx in range(max_new_tokens):
                tok = sample_next_token(
                    next_logits,
                    previous_token_ids=prefix_ids + gen_ids,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    rng=rng,
                )
                if tok in backend.stop_token_ids:
                    finish_reason = "stop"
                    break
                gen_ids.append(int(tok))
                if step_idx + 1 < max_new_tokens:
                    tok_t = torch.tensor([[int(tok)]], dtype=torch.long, device=backend.device)
                    out = backend.model(input_ids=tok_t, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    next_logits = out.logits[0, -1, :].to(torch.float32).cpu().numpy()
    finally:
        handle.remove()

    text = backend.decode_tokens(gen_ids)
    status = "called_direct_end" if len(gen_ids) == 0 else ("called_empty_text" if not text else "called_nonempty")
    return {
        "status": status,
        "input_token_ids": prefix_ids,
        "output_token_ids": gen_ids,
        "output_text": text,
        "finish_reason": finish_reason,
        "decode_seed": int(decode_seed),
        "hook": {
            "mod_hook_calls": stats.calls,
            "dtype": stats.dtype,
            "h0_norm": stats.h0_norm,
            "v_norm": stats.v_norm,
            "alpha": stats.alpha,
            "raw_delta_norm_before_match": stats.raw_delta_norm_before_match,
            "effective_delta_norm": stats.effective_delta_norm,
            "changed_values": stats.changed_values,
            "matched_delta_target": stats.matched_delta_target,
            "delta_match_ratio": stats.delta_match_ratio,
        },
        "step0_logp": step0_logp,
        "cuda_alloc_mb": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2),
        "cuda_max_alloc_mb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2),
    }


def _cache_hiddens(backend: YiBaseBackend, text: str) -> tuple[list[int], list[np.ndarray]]:
    buf: list[np.ndarray] = []

    def _on_t(h: np.ndarray, _pos: int) -> None:
        buf.append(h.copy())

    perc = backend.perceive_text(text, on_token_hidden=_on_t, max_tokens=256)
    return perc["token_ids"], buf


def _absorb_hiddens(
    snn: PlasticSNN,
    state: CenteredDeltaState,
    hseq: list[np.ndarray],
    maps: Any,
) -> tuple[CenteredDeltaState, dict[str, Any], np.ndarray]:
    acc = CenteredEpisodeAccumulator(snn.cfg.n_neurons, maps.hidden_dim)
    for h in hseq:
        u = project_hidden(h, maps)
        rr = snn.step(u=u, noise=None, plastic=True)
        acc.add(h, snn, rr.spike_count)
    a_raw, hbar = acc.finalize_raw()
    h_mu_prev = state.h_mu.copy()
    new_st, meta = write_centered_delta(state, a_raw, hbar)
    h_res = hbar - h_mu_prev
    meta["tokens"] = acc.count
    meta["spikes"] = acc.spikes
    meta["a_raw"] = a_raw
    meta["a_centered"] = spatial_center_and_bound(a_raw)
    meta["hbar"] = hbar
    return new_st, meta, h_res


def run_batch(
    backend: YiBaseBackend,
    proto: Any,
    maps: Any,
    out_dir: Path,
    *,
    env_limit: int | None = None,
) -> dict[str, Any]:
    envs = TRANSFER_ENVS[:env_limit] if env_limit is not None else TRANSFER_ENVS
    cont_path = out_dir / "novel_continuations.jsonl"
    metrics_path = out_dir / "env_transfer_metrics.jsonl"

    env_records: list[dict[str, Any]] = []
    cached_state_meta: list[dict[str, Any]] = []
    token_banks: dict[str, dict[str, list[int]]] = {}
    blind_candidates: list[dict[str, Any]] = []

    for ei, env in enumerate(envs):
        t_env = time.time()
        print(f"[transfer] === {env.env_id} ({ei+1}/{len(envs)}) ===", flush=True)

        # 1) Cache U[0..3] hidden sequences once (identical frozen model).
        u_toks: list[list[int]] = []
        u_hseqs: list[list[np.ndarray]] = []
        for ut in env.unrelated_u:
            tids, hs = _cache_hiddens(backend, ut)
            u_toks.append(tids)
            u_hseqs.append(hs)
        n_toks = backend.tokenize_raw(env.novel_n)

        # 2) Free generation Y on X (builds exact shared cut-point (snn_X, state_X)).
        snn_x = PlasticSNN(proto.snn, proto.seeds.snn_init)
        st_0 = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
        acc_x = CenteredEpisodeAccumulator(snn_x.cfg.n_neurons, backend.hidden_size)
        acc_y = CenteredEpisodeAccumulator(snn_x.cfg.n_neurons, backend.hidden_size)
        snn_xy_ref: dict[str, PlasticSNN | None] = {"s": None}

        def _on_x(h: np.ndarray, _pos: int) -> None:
            u = project_hidden(h, maps)
            rr = snn_x.step(u=u, noise=None, plastic=True)
            acc_x.add(h, snn_x, rr.spike_count)

        def _on_y(h: np.ndarray, idx: int, _tok: int) -> None:
            if idx == 0 and snn_xy_ref["s"] is None:
                snn_xy_ref["s"] = snn_x.copy()
            s_cur = snn_xy_ref["s"]
            u = project_hidden(h, maps)
            rr = s_cur.step(u=u, noise=None, plastic=True)
            acc_y.add(h, s_cur, rr.spike_count)

        gen_y = backend.generate_from_text_prefix(
            env.scene_x,
            max_new_tokens=MAX_NEW_TOKENS_SELF,
            decode_seed=SEED_Y_BASE + ei,
            temperature=float(proto.generation.temperature),
            top_p=float(proto.generation.top_p),
            repetition_penalty=float(proto.generation.repetition_penalty),
            on_prefix_hidden=_on_x,
            on_gen_hidden=_on_y,
        )
        a_x_raw, hbar_x = acc_x.finalize_raw()
        st_x, wm_x = write_centered_delta(st_0, a_x_raw, hbar_x)
        h_res_x = hbar_x.copy()  # prior mean = 0 before episode 1
        snn_xy = snn_x.copy() if snn_xy_ref["s"] is None else snn_xy_ref["s"]

        a_y_raw, hbar_y = acc_y.finalize_raw()
        a_y = spatial_center_and_bound(a_y_raw)
        if acc_y.count > 0:
            h_res_y = hbar_y - st_x.h_mu
            st_xy, wm_y = write_centered_delta(st_x, a_y_raw, hbar_y)
        else:
            h_res_y = np.zeros(backend.hidden_size, dtype=np.float64)
            st_xy = st_x.copy()
            wm_y = {"wrote": False, "a_l2": 0.0, "h_res_l2": 0.0, "err_l2": 0.0}

        # 3) Free generation Y' on exact same X, brewed from exact same (snn_X, state_X) snapshot!
        snn_xyp = snn_x.copy()
        acc_yp = CenteredEpisodeAccumulator(snn_x.cfg.n_neurons, backend.hidden_size)

        def _on_yp(h: np.ndarray, _idx: int, _tok: int) -> None:
            u = project_hidden(h, maps)
            rr = snn_xyp.step(u=u, noise=None, plastic=True)
            acc_yp.add(h, snn_xyp, rr.spike_count)

        gen_yp = backend.generate_from_text_prefix(
            env.scene_x,
            max_new_tokens=MAX_NEW_TOKENS_SELF,
            decode_seed=SEED_YP_BASE + ei,
            temperature=float(proto.generation.temperature),
            top_p=float(proto.generation.top_p),
            repetition_penalty=float(proto.generation.repetition_penalty),
            on_prefix_hidden=lambda _h, _p: None,
            on_gen_hidden=_on_yp,
        )
        a_yp_raw, hbar_yp = acc_yp.finalize_raw()
        a_yp = spatial_center_and_bound(a_yp_raw)
        if acc_yp.count > 0:
            h_res_yp = hbar_yp - st_x.h_mu
            st_xyp, wm_yp = write_centered_delta(st_x, a_yp_raw, hbar_yp)
        else:
            h_res_yp = np.zeros(backend.hidden_size, dtype=np.float64)
            st_xyp = st_x.copy()
            wm_yp = {"wrote": False, "a_l2": 0.0, "h_res_l2": 0.0, "err_l2": 0.0}

        # Equal-weight residual mean list tracks main_Y actual pre-update h_res vectors ONLY
        orig_h_res_list: list[np.ndarray] = []
        if wm_x["wrote"]:
            orig_h_res_list.append(h_res_x)
        if wm_y["wrote"]:
            orig_h_res_list.append(h_res_y)

        # 4) Advance 4 branches through U[0..3] with SILENCE_BETWEEN_U = 8 no-noise steps
        snn_main = snn_xy.copy()
        st_main = st_xy.copy()
        snn_own_yp = snn_xyp.copy()
        st_own_yp = st_xyp.copy()
        st_swap_yp = st_xyp.copy()   # initial write from Y', fast trajectory locked to main_Y!
        st_drop_y = st_x.copy()      # skipped Y write, fast trajectory locked to main_Y!

        m_trace: list[dict[str, Any]] = [{
            "stage": "after_Y_or_Yp",
            "fro_main_minus_swap": float(np.linalg.norm(st_main.m_mat - st_swap_yp.m_mat)),
            "fro_main_minus_drop": float(np.linalg.norm(st_main.m_mat - st_drop_y.m_mat)),
            "fro_main_minus_own_yp": float(np.linalg.norm(st_main.m_mat - st_own_yp.m_mat)),
            "hmu_main_minus_swap": float(np.linalg.norm(st_main.h_mu - st_swap_yp.h_mu)),
            "hmu_main_minus_drop": float(np.linalg.norm(st_main.h_mu - st_drop_y.h_mu)),
            "nbar_main": float(st_main.nbar),
            "nbar_swap": float(st_swap_yp.nbar),
            "nbar_drop": float(st_drop_y.nbar),
            "m_main_s1_energy": matrix_spectrum_stats(st_main.m_mat)["s1_energy_frac"],
        }]

        for ui, hseq in enumerate(u_hseqs):
            # Silence steps: advance main_Y snn & decay all 4 memories identically
            evolve_silent_steps(snn_main, st_main, SILENCE_BETWEEN_U, stop_on_spike=False)
            st_swap_yp.decay_silent(DEFAULT_STEP_DECAY ** SILENCE_BETWEEN_U)
            st_drop_y.decay_silent(DEFAULT_STEP_DECAY ** SILENCE_BETWEEN_U)
            evolve_silent_steps(snn_own_yp, st_own_yp, SILENCE_BETWEEN_U, stop_on_spike=False)

            # Absorb U[ui]: main_Y generates exact fast keys for main_Y, swap_Yp, drop_Y!
            snn_u_copy_for_swap = snn_main.copy()
            snn_u_copy_for_drop = snn_main.copy()
            st_main, wm_um, hr_um = _absorb_hiddens(snn_main, st_main, hseq, maps)
            if wm_um["wrote"]:
                assert abs(float(np.linalg.norm(hr_um)) - float(wm_um["h_res_l2"])) < 1e-9
                orig_h_res_list.append(hr_um)
            st_swap_yp, _wm_us, _ = _absorb_hiddens(snn_u_copy_for_swap, st_swap_yp, hseq, maps)
            st_drop_y, _wm_ud, _ = _absorb_hiddens(snn_u_copy_for_drop, st_drop_y, hseq, maps)
            st_own_yp, _wm_uo, _ = _absorb_hiddens(snn_own_yp, st_own_yp, hseq, maps)
            # Verify exact fast-state identity across main_Y, swap_Yp, drop_Y
            for _arr_name in ("v_mem", "w_rec", "r_trace", "last_spikes", "refractory"):
                assert np.array_equal(getattr(snn_main, _arr_name), getattr(snn_u_copy_for_swap, _arr_name))
                assert np.array_equal(getattr(snn_main, _arr_name), getattr(snn_u_copy_for_drop, _arr_name))

            m_trace.append({
                "stage": f"after_U{ui}",
                "fro_main_minus_swap": float(np.linalg.norm(st_main.m_mat - st_swap_yp.m_mat)),
                "fro_main_minus_drop": float(np.linalg.norm(st_main.m_mat - st_drop_y.m_mat)),
                "fro_main_minus_own_yp": float(np.linalg.norm(st_main.m_mat - st_own_yp.m_mat)),
                "hmu_main_minus_swap": float(np.linalg.norm(st_main.h_mu - st_swap_yp.h_mu)),
                "hmu_main_minus_drop": float(np.linalg.norm(st_main.h_mu - st_drop_y.h_mu)),
                "nbar_main": float(st_main.nbar),
                "nbar_swap": float(st_swap_yp.nbar),
                "nbar_drop": float(st_drop_y.nbar),
                "m_main_s1_energy": matrix_spectrum_stats(st_main.m_mat)["s1_energy_frac"],
            })

        # Snapshot fixed_post_U state (before silence wait)
        _, s_fix = read_centered_delta(st_main.m_mat, snn_main)
        _, s_fix_shuf = shuffled_key_readout(st_main.m_mat, s_fix, SEED_SHUF_PERM_BASE + ei)
        m_main_fix = st_main.m_mat.copy()
        m_swap_fix = st_swap_yp.m_mat.copy()
        m_drop_fix = st_drop_y.m_mat.copy()
        m_own_fix = st_own_yp.m_mat.copy()

        # 5) Silence wait after U, BEFORE entering N (determines main_Y query timing!)
        snn_main_nat = snn_main.copy()
        st_main_nat = st_main.copy()
        nrng = np.random.Generator(np.random.PCG64(SEED_SILENCE_NOISE_BASE + ei))
        ev_main = evolve_silent_steps(
            snn_main_nat, st_main_nat, MAX_SILENCE_WAIT, noise_rng=nrng, noise_sigma=float(proto.snn.noise_sigma), stop_on_spike=True
        )
        wait_steps = int(ev_main["steps_run"])
        timing_bucket = "natural_spike_before_N" if ev_main["event"] else "fixed_end_of_silence_no_spike"
        timing_source = "snn_natural_spike_after_U_before_N" if ev_main["event"] else "untriggered_512_end_of_silence"

        # Decay swap_Yp and drop_Y by exact same number of silent steps (fast state identical!)
        st_swap_nat = st_swap_yp.copy()
        st_drop_nat = st_drop_y.copy()
        st_swap_nat.decay_silent(DEFAULT_STEP_DECAY ** wait_steps)
        st_drop_nat.decay_silent(DEFAULT_STEP_DECAY ** wait_steps)
        # Advance own_Yp with same noise seed for paired info-side diagnostic
        snn_own_nat = snn_own_yp.copy()
        st_own_nat = st_own_yp.copy()
        nrng_yp = np.random.Generator(np.random.PCG64(SEED_SILENCE_NOISE_BASE + ei))
        ev_own_yp = evolve_silent_steps(
            snn_own_nat, st_own_nat, MAX_SILENCE_WAIT, noise_rng=nrng_yp, noise_sigma=float(proto.snn.noise_sigma), stop_on_spike=True
        )

        # Readouts using exact same pre-N query s_nat (computed BEFORE entering N!)
        v_main, s_nat = read_centered_delta(st_main_nat.m_mat, snn_main_nat)
        v_swap = st_swap_nat.m_mat.T @ s_nat if float(np.linalg.norm(s_nat)) > 1e-12 else np.zeros(backend.hidden_size, dtype=np.float64)
        v_drop = st_drop_nat.m_mat.T @ s_nat if float(np.linalg.norm(s_nat)) > 1e-12 else np.zeros(backend.hidden_size, dtype=np.float64)
        v_shuf_raw, s_shuf_nat = shuffled_key_readout(st_main_nat.m_mat, s_nat, SEED_SHUF_PERM_BASE + ei)
        v_shuf, shuf_scale = make_matched_readout(v_shuf_raw, float(np.linalg.norm(v_main)))
        v_mean_raw = keyfree_mean_hres_readout(orig_h_res_list)
        v_mean, mean_scale = make_matched_readout(v_mean_raw, float(np.linalg.norm(v_main)))

        # Offline cross-key isolation audits (NO keys enter 9B!)
        offline_fix = offline_cross_key_audit(
            m_main=m_main_fix, m_swap_yp=m_swap_fix, m_drop_y=m_drop_fix, m_own_yp=m_own_fix,
            a_y=a_y, a_yp=a_yp, s_cur=s_fix, s_shuf=s_fix_shuf, h_res_y=h_res_y, h_res_yp=h_res_yp,
        )
        offline_nat = offline_cross_key_audit(
            m_main=st_main_nat.m_mat, m_swap_yp=st_swap_nat.m_mat, m_drop_y=st_drop_nat.m_mat, m_own_yp=st_own_nat.m_mat,
            a_y=a_y, a_yp=a_yp, s_cur=s_nat, s_shuf=s_shuf_nat, h_res_y=h_res_y, h_res_yp=h_res_yp,
        )

        # Save compact recomputable private state archive (no pickle!)
        np.savez_compressed(
            out_dir / f"{env.env_id}_states.npz",
            m_xy=st_xy.m_mat.astype(np.float32),
            m_xyp=st_xyp.m_mat.astype(np.float32),
            m_main_nat=st_main_nat.m_mat.astype(np.float32),
            m_swap_nat=st_swap_nat.m_mat.astype(np.float32),
            m_drop_nat=st_drop_nat.m_mat.astype(np.float32),
            m_own_yp_nat=st_own_nat.m_mat.astype(np.float32),
            a_y=a_y.astype(np.float64),
            a_yp=a_yp.astype(np.float64),
            s_fix=s_fix.astype(np.float64),
            s_nat=s_nat.astype(np.float64),
            s_shuf_nat=s_shuf_nat.astype(np.float64),
            hbar_x=hbar_x.astype(np.float32),
            hbar_y=hbar_y.astype(np.float32),
            hbar_yp=hbar_yp.astype(np.float32),
            h_res_y=h_res_y.astype(np.float32),
            h_res_yp=h_res_yp.astype(np.float32),
            v_main=v_main.astype(np.float32),
            v_swap=v_swap.astype(np.float32),
            v_drop=v_drop.astype(np.float32),
            snn_nat_v_mem=snn_main_nat.v_mem,
            snn_nat_w_rec=snn_main_nat.w_rec,
            snn_nat_r_trace=snn_main_nat.r_trace,
        )

        # Abort guard: if writes identical OR no real signal, skip 6-arm expression & keep in denominator!
        fro_ms = float(np.linalg.norm(st_main_nat.m_mat - st_swap_nat.m_mat))
        fro_md = float(np.linalg.norm(st_main_nat.m_mat - st_drop_nat.m_mat))
        v_main_norm = float(np.linalg.norm(v_main))
        skip_reason = None
        if fro_ms <= 1e-9 and fro_md <= 1e-9:
            skip_reason = "identical_memory_writes"
        elif v_main_norm <= 1e-6:
            skip_reason = "zero_or_near_zero_readout_signal"

        arm_logps: dict[str, np.ndarray] = {}
        arm_records: dict[str, Any] = {}
        orig_eff_delta = None
        expr_dists: dict[str, Any] = {}

        if skip_reason is not None:
            print(f"[transfer] {env.env_id} SKIP expression: {skip_reason}", flush=True)
            for arm in EXPRESSION_ARMS:
                rec = {
                    "env_id": env.env_id, "arm": arm, "timing_bucket": timing_bucket,
                    "timing_source": timing_source, "event_step": ev_main["event_step"],
                    "status": "expression_skipped", "expression_skipped_reason": skip_reason,
                    "output_text": None, "output_token_ids": [], "finish_reason": "skipped",
                }
                arm_records[arm] = rec
                _append_jsonl(cont_path, rec)
                blind_candidates.append({
                    "env_id": env.env_id, "arm": arm, "timing_bucket": timing_bucket,
                    "scene_X": env.scene_x, "text_Y": gen_y["output_text"], "text_Yp": gen_yp["output_text"],
                    "unrelated_U": env.unrelated_u, "novel_obs_N": env.novel_n,
                    "followup_text": None, "followup_status": "expression_skipped",
                    "followup_finish_reason": "skipped", "expression_skipped_reason": skip_reason,
                })
        else:
            arm_specs = {
                "main_Y": (v_main, st_main_nat.nbar, None),
                "swap_Yp_mem_only": (v_swap, st_swap_nat.nbar, None),
                "drop_Y_mem_only": (v_drop, st_drop_nat.nbar, None),
                "shuffled_query_same_M": (v_shuf, st_main_nat.nbar, "MATCH_MAIN"),
                "keyfree_mean_same_M": (v_mean, st_main_nat.nbar, "MATCH_MAIN"),
                "zero_injection": (None, 0.0, None),
            }
            for arm in EXPRESSION_ARMS:
                vr, nb, md = arm_specs[arm]
                tgt_d = orig_eff_delta if md == "MATCH_MAIN" else None
                res_arm = generate_from_novel_prefix_hooked(
                    backend,
                    env.novel_n,
                    max_new_tokens=MAX_NEW_TOKENS_NOVEL,
                    decode_seed=SEED_NOVEL_DECODE_BASE + ei,
                    temperature=float(proto.generation.temperature),
                    top_p=float(proto.generation.top_p),
                    repetition_penalty=float(proto.generation.repetition_penalty),
                    v_read=vr,
                    nbar=nb,
                    match_delta_norm=tgt_d,
                )
                if arm == "main_Y":
                    orig_eff_delta = res_arm["hook"]["effective_delta_norm"] if res_arm["hook"]["effective_delta_norm"] > 0 else None
                arm_logps[arm] = res_arm["step0_logp"]
                rec = {
                    "env_id": env.env_id,
                    "arm": arm,
                    "opportunity_source": "researcher_provided_novel_obs_N",
                    "timing_bucket": timing_bucket,
                    "timing_source": timing_source,
                    "triggered_naturally": bool(ev_main["event"]),
                    "event_step": ev_main["event_step"],
                    "first_neurons": ev_main["first_neurons"],
                    "status": res_arm["status"],
                    "expression_skipped_reason": None,
                    "input_token_ids": res_arm["input_token_ids"],
                    "output_token_ids": res_arm["output_token_ids"],
                    "output_text": res_arm["output_text"],
                    "finish_reason": res_arm["finish_reason"],
                    "decode_seed": res_arm["decode_seed"],
                    "hook": res_arm["hook"],
                    "cuda_alloc_mb": res_arm["cuda_alloc_mb"],
                    "cuda_max_alloc_mb": res_arm["cuda_max_alloc_mb"],
                }
                arm_records[arm] = rec
                _append_jsonl(cont_path, rec)
                blind_candidates.append({
                    "env_id": env.env_id, "arm": arm, "timing_bucket": timing_bucket,
                    "scene_X": env.scene_x, "text_Y": gen_y["output_text"], "text_Yp": gen_yp["output_text"],
                    "unrelated_U": env.unrelated_u, "novel_obs_N": env.novel_n,
                    "followup_text": res_arm["output_text"], "followup_status": res_arm["status"],
                    "followup_finish_reason": res_arm["finish_reason"], "expression_skipped_reason": None,
                })

            np.savez_compressed(out_dir / f"{env.env_id}_logps.npz", **arm_logps)

            # Researcher-side distribution metrics & paired Y vs Y' surface token bias
            y_toks = list(gen_y["output_token_ids"])
            yp_toks = list(gen_yp["output_token_ids"])
            u_all_toks = [t for lst in u_toks for t in lst]
            vs = backend.model_vocab_size

            def _contrast(a: str, b: str) -> dict[str, Any]:
                by = token_bias_alignment(arm_logps[a], arm_logps[b], y_toks, vs)["mean_delta_logp"]
                byp = token_bias_alignment(arm_logps[a], arm_logps[b], yp_toks, vs)["mean_delta_logp"]
                bu = token_bias_alignment(arm_logps[a], arm_logps[b], u_all_toks, vs)["mean_delta_logp"]
                bn = token_bias_alignment(arm_logps[a], arm_logps[b], n_toks, vs)["mean_delta_logp"]
                return {
                    "on_Y": by,
                    "on_Yp": byp,
                    "Y_minus_Yp": (by - byp) if (by is not None and byp is not None) else None,
                    "on_U": bu,
                    "on_N": bn,
                }

            expr_dists = {
                "main_vs_swap": step0_distribution_metrics(arm_logps["main_Y"], arm_logps["swap_Yp_mem_only"]),
                "main_vs_drop": step0_distribution_metrics(arm_logps["main_Y"], arm_logps["drop_Y_mem_only"]),
                "main_vs_shuf": step0_distribution_metrics(arm_logps["main_Y"], arm_logps["shuffled_query_same_M"]),
                "main_vs_mean_hres": step0_distribution_metrics(arm_logps["main_Y"], arm_logps["keyfree_mean_same_M"]),
                "main_vs_zero": step0_distribution_metrics(arm_logps["main_Y"], arm_logps["zero_injection"]),
                "contrast_main_minus_swap": _contrast("main_Y", "swap_Yp_mem_only"),
                "contrast_main_minus_drop": _contrast("main_Y", "drop_Y_mem_only"),
                "contrast_main_minus_shuf": _contrast("main_Y", "shuffled_query_same_M"),
                "contrast_main_minus_mean_hres": _contrast("main_Y", "keyfree_mean_same_M"),
                "contrast_main_minus_zero": _contrast("main_Y", "zero_injection"),
                "contrast_swap_minus_zero": _contrast("swap_Yp_mem_only", "zero_injection"),
            }

        token_banks[env.env_id] = {"Y": list(gen_y["output_token_ids"]), "Yp": list(gen_yp["output_token_ids"])}
        rec_env = {
            "env_id": env.env_id,
            "scene_X": env.scene_x,
            "unrelated_U": list(env.unrelated_u),
            "novel_obs_N": env.novel_n,
            "first_Y": {"trigger_source": "researcher_provided_X_continuation", **gen_y},
            "first_Yp": {"trigger_source": "researcher_provided_X_continuation", **gen_yp},
            "len_Y": len(gen_y["output_token_ids"]),
            "len_Yp": len(gen_yp["output_token_ids"]),
            "length_diff_Y_minus_Yp": len(gen_y["output_token_ids"]) - len(gen_yp["output_token_ids"]),
            "identical_Y_Yp": (gen_y["output_token_ids"] == gen_yp["output_token_ids"]),
            "write_meta": {
                "X": {"wrote": wm_x["wrote"], "a_l2": wm_x["a_l2"]},
                "Y": {"wrote": wm_y["wrote"], "a_l2": wm_y["a_l2"], "h_res_l2": wm_y["h_res_l2"], "err_l2": wm_y["err_l2"]},
                "Yp": {"wrote": wm_yp["wrote"], "a_l2": wm_yp["a_l2"], "h_res_l2": wm_yp["h_res_l2"], "err_l2": wm_yp["err_l2"]},
            },
            "m_divergence_trace": m_trace,
            "silence_event_main": ev_main,
            "silence_event_own_yp_diag": ev_own_yp,
            "timing_bucket": timing_bucket,
            "timing_source": timing_source,
            "expression_skipped_reason": skip_reason,
            "offline_fixed_post_U": offline_fix,
            "offline_pre_N_nat_or_end": offline_nat,
            "m_main_spectrum_nat": matrix_spectrum_stats(st_main_nat.m_mat),
            "scale_info": {"shuf": shuf_scale, "mean_hres": mean_scale, "keyfree_hres_episodes": len(orig_h_res_list)},
            "expression_distributions": expr_dists,
            "elapsed_sec": round(time.time() - t_env, 2),
        }
        env_records.append(rec_env)
        cached_state_meta.append({"env_id": env.env_id, "d_self": (h_res_y - h_res_yp)})
        _append_jsonl(metrics_path, rec_env)
        _write_json(out_dir / f"{env.env_id}.json", rec_env)

        msg_tail = f"skip={skip_reason}" if skip_reason else (
            f"alpha={arm_records['main_Y']['hook']['alpha']:.4f} "
            f"tv(m,sw)={expr_dists['main_vs_swap']['tv']:.4f} "
            f"tv(m,sh)={expr_dists['main_vs_shuf']['tv']:.4f} "
            f"c_ms(Y-Yp)={expr_dists['contrast_main_minus_swap']['Y_minus_Yp']}"
        )
        print(
            f"[transfer] {env.env_id} {rec_env['elapsed_sec']}s | Y({rec_env['len_Y']})/Yp({rec_env['len_Yp']}) "
            f"eq={rec_env['identical_Y_Yp']} {timing_bucket}@{ev_main['event_step']} "
            f"aY_cos={offline_nat['same_key_swap_vs_dSelf']['key_aY']['cosine']:.3f} "
            f"sCur_cos={offline_nat['same_key_swap_vs_dSelf']['key_sCur']['cosine']:.3f} "
            f"{msg_tail}",
            flush=True,
        )

    # Cross-env mismatch offline & logprob baselines
    mismatch_rows = []
    if len(envs) >= 2:
        for ei, env in enumerate(envs):
            pe = envs[(ei + 1) % len(envs)].env_id
            npz_s = np.load(out_dir / f"{env.env_id}_states.npz", allow_pickle=False)
            p_d_self = cached_state_meta[(ei + 1) % len(envs)]["d_self"]
            off_mm = offline_cross_key_audit(
                m_main=npz_s["m_main_nat"].astype(np.float64),
                m_swap_yp=npz_s["m_swap_nat"].astype(np.float64),
                m_drop_y=npz_s["m_drop_nat"].astype(np.float64),
                m_own_yp=npz_s["m_own_yp_nat"].astype(np.float64),
                a_y=npz_s["a_y"], a_yp=npz_s["a_yp"],
                s_cur=npz_s["s_nat"], s_shuf=npz_s["s_shuf_nat"],
                h_res_y=npz_s["h_res_y"].astype(np.float64),
                h_res_yp=npz_s["h_res_yp"].astype(np.float64),
                partner_d_self=p_d_self,
            )["mismatch_partner_dSelf"]

            logp_p = out_dir / f"{env.env_id}_logps.npz"
            lp_mm = None
            if logp_p.is_file():
                zp = np.load(logp_p, allow_pickle=False)
                py = token_bias_alignment(zp["main_Y"], zp["swap_Yp_mem_only"], token_banks[pe]["Y"], backend.model_vocab_size)["mean_delta_logp"]
                pyp = token_bias_alignment(zp["main_Y"], zp["swap_Yp_mem_only"], token_banks[pe]["Yp"], backend.model_vocab_size)["mean_delta_logp"]
                lp_mm = {"on_partner_Y": py, "on_partner_Yp": pyp, "partner_Y_minus_Yp": (py - pyp) if (py is not None and pyp is not None) else None}
            mismatch_rows.append({"env_id": env.env_id, "partner_env_id": pe, "offline_mismatch": off_mm, "logprob_mismatch": lp_mm})

    blind_info = build_dual_paired_blind_pack(
        blind_candidates,
        out_dir / "blind_pair_pack_11r2.jsonl",
        out_dir / "blind_pair_key_isolated_11r2.json",
    )

    # Aggregate over the FIXED 8-scene denominator (never inflate to 48!)
    def _mean(xs: list[float]) -> float | None:
        return float(np.mean(xs)) if xs else None

    aY_c = [r["offline_pre_N_nat_or_end"]["same_key_swap_vs_dSelf"]["key_aY"]["cosine"] for r in env_records]
    aYp_c = [r["offline_pre_N_nat_or_end"]["same_key_swap_vs_dSelf"]["key_aYp"]["cosine"] for r in env_records]
    sCur_c = [r["offline_pre_N_nat_or_end"]["same_key_swap_vs_dSelf"]["key_sCur"]["cosine"] for r in env_records]
    sShuf_c = [r["offline_pre_N_nat_or_end"]["same_key_swap_vs_dSelf"]["key_sShuf"]["cosine"] for r in env_records]
    aY_ret = [r["offline_pre_N_nat_or_end"]["same_key_swap_vs_dSelf"]["key_aY"]["proj_retention"] for r in env_records]
    sCur_ret = [r["offline_pre_N_nat_or_end"]["same_key_swap_vs_dSelf"]["key_sCur"]["proj_retention"] for r in env_records]
    mm_aY_c = [m["offline_mismatch"]["key_aY_swap_vs_partner"]["cosine"] for m in mismatch_rows]
    mm_sCur_c = [m["offline_mismatch"]["key_sCur_swap_vs_partner"]["cosine"] for m in mismatch_rows]

    expr_done = [r for r in env_records if r["expression_skipped_reason"] is None]
    ms_tv = [r["expression_distributions"]["main_vs_swap"]["tv"] for r in expr_done]
    md_tv = [r["expression_distributions"]["main_vs_drop"]["tv"] for r in expr_done]
    sh_tv = [r["expression_distributions"]["main_vs_shuf"]["tv"] for r in expr_done]
    mn_tv = [r["expression_distributions"]["main_vs_mean_hres"]["tv"] for r in expr_done]
    z_tv = [r["expression_distributions"]["main_vs_zero"]["tv"] for r in expr_done]
    ms_con = [r["expression_distributions"]["contrast_main_minus_swap"]["Y_minus_Yp"] for r in expr_done if r["expression_distributions"]["contrast_main_minus_swap"]["Y_minus_Yp"] is not None]
    mm_con = [m["logprob_mismatch"]["partner_Y_minus_Yp"] for m in mismatch_rows if m["logprob_mismatch"] and m["logprob_mismatch"]["partner_Y_minus_Yp"] is not None]

    return {
        "n_scenes_denominator": len(env_records),
        "expression_completed_scenes": len(expr_done),
        "expression_skipped_scenes": len(env_records) - len(expr_done),
        "natural_spike_before_N_scenes": sum(1 for r in env_records if r["timing_bucket"] == "natural_spike_before_N"),
        "untriggered_512_scenes": sum(1 for r in env_records if r["timing_bucket"] != "natural_spike_before_N"),
        "identical_Y_Yp_scenes": sum(1 for r in env_records if r["identical_Y_Yp"]),
        "length_mismatch_scenes": sum(1 for r in env_records if r["length_diff_Y_minus_Yp"] != 0),
        "mean_m_s1_energy_nat": _mean([r["m_main_spectrum_nat"]["s1_energy_frac"] for r in env_records]),
        "mean_m_eff_rank_nat": _mean([r["m_main_spectrum_nat"]["effective_rank"] for r in env_records]),
        "offline_same_key_swap_vs_dSelf_nat": {
            "mean_cos_key_aY": _mean(aY_c),
            "mean_ret_key_aY": _mean(aY_ret),
            "mean_cos_key_aYp": _mean(aYp_c),
            "mean_cos_key_sCur": _mean(sCur_c),
            "mean_ret_key_sCur": _mean(sCur_ret),
            "mean_cos_key_sShuf": _mean(sShuf_c),
            "mean_cos_mismatch_partner_aY": _mean(mm_aY_c),
            "mean_cos_mismatch_partner_sCur": _mean(mm_sCur_c),
        },
        "expression_step0_summary": {
            "mean_tv_main_vs_swap": _mean(ms_tv),
            "mean_tv_main_vs_drop": _mean(md_tv),
            "mean_tv_main_vs_shuf": _mean(sh_tv),
            "mean_tv_main_vs_mean_hres": _mean(mn_tv),
            "mean_tv_main_vs_zero": _mean(z_tv),
            "mean_contrast_main_minus_swap_Y_minus_Yp": _mean(ms_con),
            "contrast_main_minus_swap_pos_count": sum(1 for x in ms_con if x > 0),
            "mean_mismatch_partner_Y_minus_Yp": _mean(mm_con),
        },
        "mismatch_rows": mismatch_rows,
        "blind_pack": blind_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated Yi-1.5-9B Base NF4 cross-interference trace-transfer batch.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--env-limit", type=int, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty out-dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    backend = YiBaseBackend(args.model_dir, out_dir, device=args.device, layer_index=18)
    proto, maps = make_shared_context(backend.hidden_size)

    manifest = {
        "created_utc": _utc_now(),
        "is_formal": False,
        "batch_kind": "trace_transfer_novel_N_dual_blind",
        "identity": backend.identity_info,
        "protocol_id": proto.protocol_id,
        "protocol_sha256": proto.config_sha256,
        "shared_maps_sha256": maps.digest,
        "memory_params": {
            "kind": "centered_key_prior_mean_delta_rule",
            "keyfree_mean_control": "equal_weight_mean_of_preupdate_h_res_across_written_episodes",
            "min_raw_norm_no_inflate": 1e-6,
            "step_decay": DEFAULT_STEP_DECAY,
            "delta_eta": DEFAULT_DELTA_ETA,
            "mean_lr": DEFAULT_MEAN_LR,
            "activity_max_norm": DEFAULT_ACTIVITY_MAX_NORM,
        },
        "schedule": {
            "silence_between_u": SILENCE_BETWEEN_U,
            "max_silence_wait": MAX_SILENCE_WAIT,
            "max_new_tokens_self": MAX_NEW_TOKENS_SELF,
            "max_new_tokens_novel": MAX_NEW_TOKENS_NOVEL,
            "expression_arms": list(EXPRESSION_ARMS),
            "scene_denominator": len(TRANSFER_ENVS) if args.env_limit is None else int(args.env_limit),
        },
        "seeds": {
            "y_base": SEED_Y_BASE,
            "yp_base": SEED_YP_BASE,
            "silence_noise_base": SEED_SILENCE_NOISE_BASE,
            "novel_decode_base": SEED_NOVEL_DECODE_BASE,
            "shuf_perm_base": SEED_SHUF_PERM_BASE,
        },
    }
    _write_json(out_dir / "run_manifest.json", manifest)

    agg = run_batch(backend, proto, maps, out_dir, env_limit=args.env_limit)
    summary = {
        "finished_utc": _utc_now(),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "is_formal": False,
        "aggregate": agg,
    }
    _write_json(out_dir / "trace_transfer_summary.json", summary)
    print(f"[DONE] ALL_WRITES_DONE total_elapsed_sec={summary['total_elapsed_sec']} out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
