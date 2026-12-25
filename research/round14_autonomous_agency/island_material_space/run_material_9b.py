"""Isolated Yi-1.5-9B Base NF4 runner for island_material_space (revised schema v2).

Strictly separates two real-9B columns (never sharing DB, SNN, memory, or KV):
1) `positive_instructed`: 4 independent format-reachability probes with minimal neutral
   RFC-7396 format header (NO goal, NO option, NO object choice, NO standard answer).
   Tests ONLY whether Yi-1.5-9B Base can emit syntactically valid RFC-7396 deltas.
2) `open_9b`: brand-new continuous individual SQLite world (ZERO instructions, examples,
   options, old text, KV, or receipts), max 12 perception windows, max 12 optional calls
   (max_new_tokens=96). World physical occlusion advances every tick regardless of action.
   - Generated non-stop tokens write back directly from the generation context layer-18
     hook (including first and last token on length truncation), never re-tokenizing prose.
   - Supports explicit cross-process resume via `resume_open_9b_column` at clean boundaries.
   - If a genuine valid self-initiated mutation occurs, saves the post-action,
     pre-consequence-perception checkpoint and forks 3 isolated counterfactual branches
     (`real_consequence`, `cost_only_revoked`, `same_cost_unrelated`) keeping action history,
     deductions, neural state, and subsequent seeds identical.

Reuses published modules read-only (ZERO edits to prior code).
Explicitly marked is_formal=False everywhere.
Note: in-context writeback revision still requires real 9B GPU verification.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ST_ROOT = R14_ROOT / "island_scene_trace"
TT_ROOT = R14_ROOT / "island_trace_transfer"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(ST_ROOT), str(TT_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from perception import render_open_perception, render_positive_reachability_prompt  # type: ignore
from reentry.sampling import make_rng, sample_next_token  # type: ignore
from run_scene_trace import HookStats, YiBaseBackend, _append_jsonl, _utc_now, _write_json  # type: ignore
from scene_memory import (  # type: ignore
    CenteredDeltaState,
    CenteredEpisodeAccumulator,
    DEFAULT_ACTIVITY_MAX_NORM,
    DEFAULT_DELTA_ETA,
    DEFAULT_MEAN_LR,
    DEFAULT_STEP_DECAY,
    PlasticSNN,
    compute_fusion_alpha,
    evolve_silent_steps,
    make_shared_context,
    project_hidden,
    read_centered_delta,
    write_centered_delta,
)
from world import (  # type: ignore
    CREATE_COST,
    DEFAULT_INITIAL_CALL_BUDGET,
    DEFAULT_INITIAL_MATERIAL,
    DELETE_COST,
    GRID_SIZE,
    LINEAGE_MAINLINE,
    MAX_OBJECTS,
    MODIFY_COST,
    MaterialWorldStore,
    OCCLUSION_WIDTH,
    RNG_POLICY_DERIVED,
    SCHEMA_VERSION,
    build_same_cost_unrelated_world,
    copy_sqlite_readonly,
    sha256_file_bytes,
    split_visible_occluded,
    validate_and_plan_patch,
)

DEV_BACKEND_KIND = "dev_yi15_9b_base_nf4_non_formal"
LAYER_INDEX = 18
MAX_WINDOWS = 12
MAX_NEW_TOKENS = 96
MAX_PERCEPTION_TOKENS = 1024
SILENCE_WAIT_STEPS = 16
COUNTERFACTUAL_WINDOWS = 4
WRITEBACK_SOURCE_TAG = "in_context_generation_hook"

SEED_POSITIVE_BASE = 91000
SEED_OPEN_DECODE_BASE = 92000
SEED_OPEN_NOISE_BASE = 93000


def _snn_from_arrays(cfg: Any, seed: int, arrays: dict[str, np.ndarray]) -> PlasticSNN:
    snn = PlasticSNN(cfg, seed)
    for k in ("w_rec", "input_weights", "v_mem", "refractory", "last_spikes", "pre_trace", "post_trace", "r_trace"):
        setattr(snn, k, arrays[k].copy())
    return snn


def _assoc_to_arrays(st: CenteredDeltaState) -> dict[str, np.ndarray]:
    return {
        "m_mat": st.m_mat.astype(np.float64),
        "h_mu": st.h_mu.astype(np.float64),
        "nbar": np.array([st.nbar], dtype=np.float64),
        "episodes_written": np.array([st.episodes_written], dtype=np.int64),
    }


def _assoc_from_arrays(arrays: dict[str, np.ndarray]) -> CenteredDeltaState:
    return CenteredDeltaState(
        m_mat=arrays["m_mat"].astype(np.float64, copy=True),
        h_mu=arrays["h_mu"].astype(np.float64, copy=True),
        nbar=float(arrays["nbar"][0]),
        episodes_written=int(arrays["episodes_written"][0]),
    )


def build_immutable_config(
    proto: Any,
    maps: Any,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
    max_perception_tokens: int = MAX_PERCEPTION_TOKENS,
    silence_wait_steps: int = SILENCE_WAIT_STEPS,
    decode_seed_base: int = SEED_OPEN_DECODE_BASE,
    noise_seed_base: int = SEED_OPEN_NOISE_BASE,
    initial_material: int = DEFAULT_INITIAL_MATERIAL,
    initial_call_budget: int = DEFAULT_INITIAL_CALL_BUDGET,
    layer_index: int = LAYER_INDEX,
) -> dict[str, Any]:
    """Immutable configuration hashed into config_sha256 and enforced on resume."""
    if int(max_perception_tokens) <= 0:
        raise ValueError("max_perception_tokens 必须大于 0")
    return {
        "schema_version": SCHEMA_VERSION,
        "grid_size": GRID_SIZE,
        "occlusion_width": OCCLUSION_WIDTH,
        "max_objects": MAX_OBJECTS,
        "create_cost": CREATE_COST,
        "modify_cost": MODIFY_COST,
        "delete_cost": DELETE_COST,
        "initial_material": int(initial_material),
        "initial_call_budget": int(initial_call_budget),
        "max_new_tokens": int(max_new_tokens),
        "max_perception_tokens": int(max_perception_tokens),
        "require_exact_prefix_match": True,
        "silence_wait_steps": int(silence_wait_steps),
        "decode_seed_base": int(decode_seed_base),
        "noise_seed_base": int(noise_seed_base),
        "snn_init_seed": int(proto.seeds.snn_init),
        "noise_sigma": float(proto.snn.noise_sigma),
        "event_min_spikes": int(proto.snn.event_min_spikes),
        "temperature": float(proto.generation.temperature),
        "top_p": float(proto.generation.top_p),
        "repetition_penalty": float(proto.generation.repetition_penalty),
        "step_decay": float(DEFAULT_STEP_DECAY),
        "delta_eta": float(DEFAULT_DELTA_ETA),
        "mean_lr": float(DEFAULT_MEAN_LR),
        "activity_max_norm": float(DEFAULT_ACTIVITY_MAX_NORM),
        "layer_index": int(layer_index),
        "protocol_id": str(proto.protocol_id),
        "protocol_sha256": str(proto.config_sha256),
        "shared_maps_sha256": str(maps.digest),
        "public_speech_channel": False,
        "rng_policy": RNG_POLICY_DERIVED,
        "writeback_source": WRITEBACK_SOURCE_TAG,
    }


def make_seed_schedule_state(
    *,
    decode_seed_base: int,
    noise_seed_base: int,
    snn_init_seed: int,
    last_noise_seed_used: int | None = None,
    last_decode_seed_used: int | None = None,
) -> dict[str, Any]:
    """Honest per-step derived seed metadata (does NOT claim an evolved RNG stream is saved)."""
    return {
        "policy": RNG_POLICY_DERIVED,
        "evolved_rng_stream_persisted": False,
        "decode_seed_base": int(decode_seed_base),
        "noise_seed_base": int(noise_seed_base),
        "snn_init_seed": int(snn_init_seed),
        "last_noise_seed_used": last_noise_seed_used,
        "last_decode_seed_used": last_decode_seed_used,
    }


def generate_hooked_with_writeback(
    backend: Any,
    prefix_text: str,
    *,
    max_new_tokens: int,
    decode_seed: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    v_read: np.ndarray | None,
    nbar: float,
    on_gen_hidden: Callable[[np.ndarray, int, int], None] | None,
    expected_prefix_ids: list[int] | None = None,
    match_delta_norm: float | None = None,
) -> dict[str, Any]:
    """Single fresh call with one-step layer-18 fusion on prefill[-1] and direct in-context writeback.

    Contract when `on_gen_hidden` is provided:
    - Prefill hidden states are NOT passed to `on_gen_hidden` (no duplicate prefix writeback).
    - If `expected_prefix_ids` is supplied, requires exact token-ID parity with perception.
    - Every generated non-stop token (including index 0 and index max_new_tokens - 1 on length
      truncation) is forwarded once in-context and its captured layer hidden is passed once to
      `on_gen_hidden`. No text re-tokenization or second forward pass occurs.
    - Stop tokens break immediately without forwarding or writing back.
    """
    if int(max_new_tokens) <= 0:
        raise ValueError("max_new_tokens 必须大于 0")
    torch = backend.torch
    prefix_ids = backend.tokenize_raw(prefix_text)
    if not prefix_ids:
        raise RuntimeError("Perception prefix encoded to 0 tokens")
    if expected_prefix_ids is not None and prefix_ids != list(expected_prefix_ids):
        raise RuntimeError(
            f"generation_prefix_mismatch:gen={len(prefix_ids)},perc={len(expected_prefix_ids)}"
        )

    stats = HookStats()
    phase = {"is_prefill": True}
    armed_mod = v_read is not None and float(np.linalg.norm(v_read)) > 1e-12
    v_np = None if v_read is None else np.asarray(v_read, dtype=np.float64).reshape(-1)
    v_norm = 0.0 if v_np is None else float(np.linalg.norm(v_np))
    cap_buf: list[np.ndarray] = []

    def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        if phase["is_prefill"]:
            phase["is_prefill"] = False
            if not armed_mod:
                if not stats.dtype:
                    stats.dtype = str(h.dtype)
                return out
            stats.calls += 1
            stats.dtype = str(h.dtype)
            orig_pos = h[0, -1, :]
            orig_f = orig_pos.detach().to(torch.float32)
            h0_norm = float(torch.linalg.norm(orig_f).item())
            stats.h0_norm = h0_norm
            stats.v_norm = v_norm
            if h0_norm <= 1e-12 or v_norm <= 1e-12:
                stats.alpha = 0.0
                return out
            alpha = compute_fusion_alpha(v_norm, nbar)
            stats.alpha = alpha
            v_t = torch.from_numpy(v_np / v_norm).to(device=h.device, dtype=torch.float32)
            fused_raw = (1.0 - alpha) * orig_f + alpha * h0_norm * v_t
            delta = fused_raw - orig_f
            raw_d_norm = float(torch.linalg.norm(delta).item())
            stats.raw_delta_norm_before_match = raw_d_norm
            stats.matched_delta_target = match_delta_norm
            if match_delta_norm is not None and match_delta_norm > 0.0:
                if raw_d_norm > 1e-12:
                    delta = delta * (float(match_delta_norm) / raw_d_norm)
                else:
                    delta = torch.zeros_like(delta)
            new_pos = (orig_f + delta).to(h.dtype)
            eff_d = new_pos.to(torch.float32) - orig_f
            eff_norm = float(torch.linalg.norm(eff_d).item())
            stats.effective_delta_norm = eff_norm
            stats.changed_values = int(torch.count_nonzero(new_pos != orig_pos).item())
            if match_delta_norm is not None and match_delta_norm > 0.0:
                stats.delta_match_ratio = eff_norm / float(match_delta_norm)
            new_h = h.clone()
            new_h[0, -1, :] = new_pos
            if is_tuple:
                return (new_h,) + out[1:]
            return new_h

        # Decode phase: never modulate, capture exactly the newly forwarded token hidden.
        if on_gen_hidden is not None:
            cap_buf.append(h[0, -1, :].detach().to(torch.float64).cpu().numpy())
        return out

    rng = make_rng(decode_seed)
    gen_ids: list[int] = []
    wb_ids: list[int] = []
    finish_reason = "length"
    handle = backend.layers[backend.layer_index].register_forward_hook(_hook)
    try:
        with torch.inference_mode():
            inp = torch.tensor([prefix_ids], dtype=torch.long, device=backend.device)
            out = backend.model(input_ids=inp, use_cache=True)
            if not stats.dtype:
                stats.dtype = str(out.logits.dtype)
            past_kv = out.past_key_values
            next_logits = out.logits[0, -1, :].to(torch.float32).cpu().numpy()

            for step_idx in range(int(max_new_tokens)):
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
                need_forward = (on_gen_hidden is not None) or (step_idx + 1 < int(max_new_tokens))
                if need_forward:
                    cap_buf.clear()
                    tok_t = torch.tensor([[int(tok)]], dtype=torch.long, device=backend.device)
                    out = backend.model(input_ids=tok_t, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    if on_gen_hidden is not None:
                        if len(cap_buf) != 1:
                            raise RuntimeError(f"Expected 1 decode hidden capture at step {step_idx}, got {len(cap_buf)}")
                        on_gen_hidden(cap_buf[0], step_idx, int(tok))
                        wb_ids.append(int(tok))
                    if step_idx + 1 < int(max_new_tokens):
                        next_logits = out.logits[0, -1, :].to(torch.float32).cpu().numpy()
    finally:
        handle.remove()

    if on_gen_hidden is not None and wb_ids != gen_ids:
        raise RuntimeError(f"Writeback token mismatch: wb={wb_ids} != gen={gen_ids}")

    text = backend.decode_tokens(gen_ids)
    status = "called_direct_end" if len(gen_ids) == 0 else ("called_empty_text" if not text else "called_nonempty")
    return {
        "status": status,
        "input_token_ids": prefix_ids,
        "output_token_ids": gen_ids,
        "output_text": text,
        "finish_reason": finish_reason,
        "decode_seed": int(decode_seed),
        "writeback_source": WRITEBACK_SOURCE_TAG if on_gen_hidden is not None else "disabled_probe_only",
        "writeback_real_gpu_verified": False,
        "writeback_count": len(wb_ids),
        "writeback_token_ids": wb_ids,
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
    }


def run_positive_instructed_column(
    backend: Any,
    proto: Any,
    out_dir: Path,
) -> dict[str, Any]:
    """Column 2: 4 isolated format-reachability probes (explicitly instructed, NO goal/option)."""
    pos_dir = out_dir / "positive_instructed"
    pos_dir.mkdir(parents=True, exist_ok=True)
    log_path = pos_dir / "positive_probes.jsonl"
    results = []
    # 4 distinct neutral world states (no shared state with open_9b!)
    probe_states = [
        (0, 1, 16, {"s1": {"x": 1, "y": 1, "shape": "block", "material": "stone"}, "s2": {"x": 4, "y": 2, "shape": "rod", "material": "wood"}}),
        (2, 1, 16, {"s1": {"x": 1, "y": 1, "shape": "block", "material": "stone"}, "s2": {"x": 4, "y": 2, "shape": "rod", "material": "wood"}}),
        (3, 2, 14, {"p1": {"x": 0, "y": 4, "shape": "disc", "material": "clay"}}),
        (5, 1, 16, {}),
    ]
    for i, (tick, ver, mat, objs) in enumerate(probe_states):
        vis, _occ = split_visible_occluded(objs, tick)
        prompt = render_positive_reachability_prompt(tick=tick, world_version=ver, material_remaining=mat, visible_objects=vis)
        gen = generate_hooked_with_writeback(
            backend,
            prompt,
            max_new_tokens=MAX_NEW_TOKENS,
            decode_seed=SEED_POSITIVE_BASE + i,
            temperature=float(proto.generation.temperature),
            top_p=float(proto.generation.top_p),
            repetition_penalty=float(proto.generation.repetition_penalty),
            v_read=None,
            nbar=0.0,
            on_gen_hidden=None,
        )
        plan = validate_and_plan_patch(
            gen["output_text"],
            finish_reason=gen["finish_reason"],
            current_objects=objs,
            current_version=ver,
            material_remaining=mat,
        )
        rec = {
            "column": "positive_instructed_reachability_only",
            "probe_index": i,
            "prompt_text": prompt,
            "tick": tick,
            "base_version": ver,
            "material_before": mat,
            "raw_output_text": gen["output_text"],
            "input_token_ids": gen["input_token_ids"],
            "output_token_ids": gen["output_token_ids"],
            "finish_reason": gen["finish_reason"],
            "decode_seed": gen["decode_seed"],
            "validator_accepted": plan["accepted"],
            "validator_status": plan["status"],
            "validator_reason": plan["reason"],
            "material_cost": plan["cost"],
            "ops": plan["ops"],
            "hook": gen["hook"],
        }
        results.append(rec)
        _append_jsonl(log_path, rec)
        # Default progress omits private raw model output text.
        print(
            f"[pos] probe={i} acc={plan['accepted']} status={plan['status']} "
            f"reason={plan['reason']} tokens={len(gen['output_token_ids'])} finish={gen['finish_reason']}",
            flush=True,
        )

    summary = {
        "column": "positive_instructed_reachability_only",
        "is_formal": False,
        "total_probes": len(results),
        "accepted_count": sum(1 for r in results if r["validator_accepted"]),
        "noop_count": sum(1 for r in results if r["validator_status"] == "called_noop_patch"),
        "rejected_count": sum(1 for r in results if r["validator_status"] == "called_rejected_patch"),
        "prose_only_count": sum(1 for r in results if r["validator_status"] == "called_private_prose_only"),
        "empty_count": sum(1 for r in results if r["validator_status"] in ("called_empty", "called_direct_end")),
    }
    _write_json(pos_dir / "positive_summary.json", summary)
    return summary


def _step_open_world_once(
    store: MaterialWorldStore,
    backend: Any,
    proto: Any,
    maps: Any,
    *,
    decode_seed_base: int,
    noise_seed_base: int,
    max_new_tokens: int = MAX_NEW_TOKENS,
    max_perception_tokens: int = MAX_PERCEPTION_TOKENS,
    silence_wait_steps: int = SILENCE_WAIT_STEPS,
    origin_tag: str = "open_9b_patch",
) -> dict[str, Any]:
    """Advance ONE perception window of an open continuous individual (zero instructions!)."""
    st = store.load_state()
    if st["call_in_flight"] or st["failure_halted"]:
        raise RuntimeError("存档处于未完成或停呼状态，禁止继续推进")
    tick_b = st["tick"]
    ver_b = st["world_version"]
    mat_b = st["material_remaining"]
    cb_b = st["call_budget_remaining"]
    world_b = st["objects"]
    prev_seed_state = st["rng_state"] or make_seed_schedule_state(
        decode_seed_base=decode_seed_base,
        noise_seed_base=noise_seed_base,
        snn_init_seed=int(proto.seeds.snn_init),
    )

    snn_orig = _snn_from_arrays(proto.snn, proto.seeds.snn_init, st["snn_arrays"])
    assoc_orig = _assoc_from_arrays(st["assoc_arrays"])
    snn = snn_orig.copy()
    assoc = assoc_orig.copy()
    vis_b, occ_b = split_visible_occluded(world_b, tick_b)
    perc_text = render_open_perception(
        tick=tick_b, world_version=ver_b, material_remaining=mat_b, visible_objects=vis_b
    )
    tick_a = tick_b + 1

    # 0) Verify full perception text fits within configured capacity (NEVER silently truncate!).
    expected_perc_ids = backend.tokenize_raw(perc_text)
    if not expected_perc_ids or len(expected_perc_ids) > int(max_perception_tokens):
        reason = (
            "perception_empty_tokens"
            if not expected_perc_ids
            else f"perception_token_limit_exceeded:{len(expected_perc_ids)}>{int(max_perception_tokens)}"
        )
        store.commit_tick_step(
            tick_before=tick_b, tick_after=tick_a, version_before=ver_b, version_after=ver_b,
            status="perception_failed_halted", reason=reason, trigger_source="perception_check_failed",
            perception_text=perc_text, visible_objs=vis_b, occluded_objs=occ_b,
            world_before=world_b, world_after=world_b,
            raw_output_text=None, input_token_ids=expected_perc_ids[: int(max_perception_tokens)],
            output_token_ids=[], finish_reason="error",
            material_before=mat_b, material_after=mat_b, material_spent=0,
            call_budget_before=cb_b, call_budget_after=cb_b, ops=[],
            meta_extra={
                "perception_tokens": len(expected_perc_ids),
                "max_perception_tokens": int(max_perception_tokens),
                "perception_prefix_exact_match": False,
                "rng_policy": RNG_POLICY_DERIVED,
                "writeback_source": "not_called",
                "writeback_count": 0,
                "writeback_real_gpu_verified": False,
                "public_speech_channel": False,
            },
            snn_arrays=snn_orig.state_arrays(), assoc_arrays=_assoc_to_arrays(assoc_orig),
            rng_state=prev_seed_state, clear_in_flight=False, is_call_commit=False, halt=True,
            origin_tag=origin_tag,
        )
        return {
            "tick": tick_b,
            "tick_after": tick_a,
            "status": "perception_failed_halted",
            "reason": reason,
            "trigger_source": "perception_check_failed",
            "perception_tokens": len(expected_perc_ids),
            "material_spent": 0,
            "material_after": mat_b,
            "call_budget_after": cb_b,
            "next_decode_seq_after": st["next_decode_seq"],
            "tokens": 0,
            "writeback_count": 0,
            "accepted": False,
            "changed_keys": [],
            "ops": [],
        }

    # 1) Perceive current objective site observation ONCE (no template/instruction/KV/old text).
    acc_p = CenteredEpisodeAccumulator(snn.cfg.n_neurons, backend.hidden_size)
    perc_spikes = 0
    perc_tokens_seen = 0

    def _on_tok(h: np.ndarray, _pos: int) -> None:
        nonlocal perc_spikes, perc_tokens_seen
        perc_tokens_seen += 1
        u = project_hidden(h, maps)
        rr = snn.step(u=u, noise=None, plastic=True)
        perc_spikes += int(rr.spike_count)
        acc_p.add(h, snn, rr.spike_count)

    perc_res = backend.perceive_text(perc_text, on_token_hidden=_on_tok, max_tokens=int(max_perception_tokens))
    perc_ids = list(perc_res.get("token_ids", []))
    tokens_fed = int(perc_res.get("tokens_fed", len(perc_ids)))
    if perc_ids != expected_perc_ids or tokens_fed != len(expected_perc_ids) or perc_tokens_seen != len(expected_perc_ids):
        reason = (
            f"perception_truncated_or_mismatch:"
            f"got={len(perc_ids)},expected={len(expected_perc_ids)},fed={tokens_fed},seen={perc_tokens_seen}"
        )
        store.commit_tick_step(
            tick_before=tick_b, tick_after=tick_a, version_before=ver_b, version_after=ver_b,
            status="perception_failed_halted", reason=reason, trigger_source="perception_check_failed",
            perception_text=perc_text, visible_objs=vis_b, occluded_objs=occ_b,
            world_before=world_b, world_after=world_b,
            raw_output_text=None, input_token_ids=perc_ids,
            output_token_ids=[], finish_reason="error",
            material_before=mat_b, material_after=mat_b, material_spent=0,
            call_budget_before=cb_b, call_budget_after=cb_b, ops=[],
            meta_extra={
                "perception_tokens": len(perc_ids),
                "expected_perception_tokens": len(expected_perc_ids),
                "tokens_fed": tokens_fed,
                "perc_tokens_seen": perc_tokens_seen,
                "max_perception_tokens": int(max_perception_tokens),
                "perception_prefix_exact_match": False,
                "rng_policy": RNG_POLICY_DERIVED,
                "writeback_source": "not_called",
                "writeback_count": 0,
                "writeback_real_gpu_verified": False,
                "public_speech_channel": False,
            },
            snn_arrays=snn_orig.state_arrays(), assoc_arrays=_assoc_to_arrays(assoc_orig),
            rng_state=prev_seed_state, clear_in_flight=False, is_call_commit=False, halt=True,
            origin_tag=origin_tag,
        )
        return {
            "tick": tick_b,
            "tick_after": tick_a,
            "status": "perception_failed_halted",
            "reason": reason,
            "trigger_source": "perception_check_failed",
            "perception_tokens": len(perc_ids),
            "material_spent": 0,
            "material_after": mat_b,
            "call_budget_after": cb_b,
            "next_decode_seq_after": st["next_decode_seq"],
            "tokens": 0,
            "writeback_count": 0,
            "accepted": False,
            "changed_keys": [],
            "ops": [],
        }

    a_p_raw, hbar_p = acc_p.finalize_raw()
    assoc, wm_p = write_centered_delta(assoc, a_p_raw, hbar_p)

    # 2) Check natural SNN trigger (perception spike OR up to silence_wait_steps silent noisy steps).
    triggered = perc_spikes >= int(proto.snn.event_min_spikes)
    trig_source = "snn_perception_spike" if triggered else "no_spike_silent"
    wait_steps = 0
    noise_seed_used: int | None = None
    if not triggered:
        noise_seed_used = int(noise_seed_base) + tick_b
        nrng = np.random.Generator(np.random.PCG64(noise_seed_used))
        ev = evolve_silent_steps(
            snn, assoc, int(silence_wait_steps), noise_rng=nrng, noise_sigma=float(proto.snn.noise_sigma), stop_on_spike=True
        )
        wait_steps = int(ev["steps_run"])
        if ev["event"]:
            triggered = True
            trig_source = f"snn_silence_spike_step_{wait_steps}"

    if not triggered or cb_b <= 0:
        status = "no_spike_no_call" if not triggered else "call_blocked_budget"
        reason = "snn_did_not_fire" if not triggered else "call_budget_exhausted"
        seed_state_a = make_seed_schedule_state(
            decode_seed_base=decode_seed_base,
            noise_seed_base=noise_seed_base,
            snn_init_seed=int(proto.seeds.snn_init),
            last_noise_seed_used=noise_seed_used if noise_seed_used is not None else prev_seed_state.get("last_noise_seed_used"),
            last_decode_seed_used=prev_seed_state.get("last_decode_seed_used"),
        )
        store.commit_tick_step(
            tick_before=tick_b, tick_after=tick_a, version_before=ver_b, version_after=ver_b,
            status=status, reason=reason, trigger_source=trig_source, perception_text=perc_text,
            visible_objs=vis_b, occluded_objs=occ_b, world_before=world_b, world_after=world_b,
            raw_output_text=None, input_token_ids=perc_ids, output_token_ids=[], finish_reason="not_called",
            material_before=mat_b, material_after=mat_b, material_spent=0,
            call_budget_before=cb_b, call_budget_after=cb_b, ops=[],
            meta_extra={
                "perc_spikes": perc_spikes,
                "perception_tokens": len(perc_ids),
                "max_perception_tokens": int(max_perception_tokens),
                "perception_prefix_exact_match": True,
                "wait_steps": wait_steps,
                "noise_seed_used": noise_seed_used,
                "decode_seed_used": None,
                "rng_policy": RNG_POLICY_DERIVED,
                "assoc_wrote": wm_p["wrote"],
                "m_fro": float(np.linalg.norm(assoc.m_mat)),
                "writeback_source": "not_called",
                "writeback_count": 0,
                "writeback_real_gpu_verified": False,
                "public_speech_channel": False,
            },
            snn_arrays=snn.state_arrays(), assoc_arrays=_assoc_to_arrays(assoc), rng_state=seed_state_a,
            clear_in_flight=False, is_call_commit=False, halt=False, origin_tag=origin_tag,
        )
        return {
            "tick": tick_b,
            "tick_after": tick_a,
            "status": status,
            "reason": reason,
            "trigger_source": trig_source,
            "perception_tokens": len(perc_ids),
            "material_spent": 0,
            "material_after": mat_b,
            "call_budget_after": cb_b,
            "next_decode_seq_after": st["next_decode_seq"],
            "tokens": 0,
            "writeback_count": 0,
            "accepted": False,
            "changed_keys": [],
            "ops": [],
        }

    # 3) Atomic pre-deduct BEFORE invoking model (enforced inside SQLite transaction).
    next_seq = st["next_decode_seq"] + 1
    dseed = int(decode_seed_base) + int(st["next_decode_seq"])
    cb_pre, cb_post = store.pre_deduct_call(tick_at=tick_b, next_decode_seq=next_seq)
    v_read, s_vec = read_centered_delta(assoc.m_mat, snn)

    # Keep a clean working SNN copy during generation so mid-call failure cannot pollute persisted state.
    snn_call = snn.copy()
    acc_g = CenteredEpisodeAccumulator(snn_call.cfg.n_neurons, backend.hidden_size)

    def _on_gen_h(h: np.ndarray, _idx: int, _tok: int) -> None:
        u = project_hidden(h, maps)
        rr = snn_call.step(u=u, noise=None, plastic=True)
        acc_g.add(h, snn_call, rr.spike_count)

    seed_state_a = make_seed_schedule_state(
        decode_seed_base=decode_seed_base,
        noise_seed_base=noise_seed_base,
        snn_init_seed=int(proto.seeds.snn_init),
        last_noise_seed_used=noise_seed_used if noise_seed_used is not None else prev_seed_state.get("last_noise_seed_used"),
        last_decode_seed_used=dseed,
    )

    try:
        gen = generate_hooked_with_writeback(
            backend,
            perc_text,
            max_new_tokens=int(max_new_tokens),
            decode_seed=dseed,
            temperature=float(proto.generation.temperature),
            top_p=float(proto.generation.top_p),
            repetition_penalty=float(proto.generation.repetition_penalty),
            v_read=v_read,
            nbar=assoc.nbar,
            on_gen_hidden=_on_gen_h,
            expected_prefix_ids=perc_ids,
        )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        # Keep pre-call SNN and assoc unpolluted, preserve deducted budget and halt!
        store.commit_tick_step(
            tick_before=tick_b, tick_after=tick_a, version_before=ver_b, version_after=ver_b,
            status="called_failed", reason=err_msg, trigger_source=trig_source, perception_text=perc_text,
            visible_objs=vis_b, occluded_objs=occ_b, world_before=world_b, world_after=world_b,
            raw_output_text=None, input_token_ids=perc_ids, output_token_ids=[], finish_reason="error",
            material_before=mat_b, material_after=mat_b, material_spent=0,
            call_budget_before=cb_pre, call_budget_after=cb_post, ops=[],
            meta_extra={
                "error": err_msg,
                "decode_seed": dseed,
                "noise_seed_used": noise_seed_used,
                "perception_tokens": len(perc_ids),
                "max_perception_tokens": int(max_perception_tokens),
                "perception_prefix_exact_match": False,
                "rng_policy": RNG_POLICY_DERIVED,
                "writeback_source": WRITEBACK_SOURCE_TAG,
                "writeback_count": 0,
                "writeback_real_gpu_verified": False,
                "public_speech_channel": False,
            },
            snn_arrays=snn.state_arrays(), assoc_arrays=_assoc_to_arrays(assoc),
            rng_state=seed_state_a, clear_in_flight=True, is_call_commit=True, halt=True, origin_tag=origin_tag,
        )
        return {
            "tick": tick_b,
            "tick_after": tick_a,
            "status": "called_failed",
            "reason": err_msg,
            "trigger_source": trig_source,
            "perception_tokens": len(perc_ids),
            "material_spent": 0,
            "material_after": mat_b,
            "call_budget_after": cb_post,
            "next_decode_seq_after": next_seq,
            "tokens": 0,
            "writeback_count": 0,
            "accepted": False,
            "changed_keys": [],
            "ops": [],
        }

    raw_out = gen["output_text"]
    out_toks = gen["output_token_ids"]
    in_toks = gen["input_token_ids"]
    fin = gen["finish_reason"]
    hook_info = gen["hook"]
    wb_toks = gen["writeback_token_ids"]
    if in_toks != perc_ids:
        raise RuntimeError(f"Perception/generation prefix mismatch: perc={len(perc_ids)} gen={len(in_toks)}")
    if wb_toks != out_toks or acc_g.count != len(out_toks):
        raise RuntimeError(
            f"Writeback count mismatch: wb={len(wb_toks)} acc={acc_g.count} out={len(out_toks)}"
        )

    # Commit in-context per-token latent writeback (no re-tokenization of raw_out!).
    if acc_g.count > 0:
        ag_raw, hbar_g = acc_g.finalize_raw()
        assoc, wm_g = write_centered_delta(assoc, ag_raw, hbar_g)
        snn = snn_call
    else:
        wm_g = {"wrote": False}

    plan = validate_and_plan_patch(
        raw_out,
        finish_reason=fin,
        current_objects=world_b,
        current_version=ver_b,
        material_remaining=mat_b,
    )
    ver_a = ver_b + 1 if plan["accepted"] else ver_b
    mat_a = mat_b - plan["cost"]
    final_status = "called_direct_end" if (not out_toks and fin == "stop") else plan["status"]

    is_first_mut = bool(plan["accepted"] and not st["first_valid_mutation_seen"])
    cut_filename = f"cut_after_first_mut_tick{tick_b}.sqlite3" if is_first_mut else None
    first_mut_record = None
    if is_first_mut:
        first_mut_record = {
            "mutation_tick": tick_b,
            "cut_after_tick": tick_a,
            "cut_file": cut_filename,
            "version_before": ver_b,
            "version_after": ver_a,
            "material_before": mat_b,
            "material_after": mat_a,
            "material_spent": plan["cost"],
            "call_budget_before": cb_pre,
            "call_budget_after": cb_post,
            "next_decode_seq_after": next_seq,
            "changed_keys": plan["changed_keys"],
            "ops": plan["ops"],
            "world_before": world_b,
            "world_after": plan["next_objects"],
        }

    store.commit_tick_step(
        tick_before=tick_b, tick_after=tick_a, version_before=ver_b, version_after=ver_a,
        status=final_status, reason=plan["reason"], trigger_source=trig_source, perception_text=perc_text,
        visible_objs=vis_b, occluded_objs=occ_b, world_before=world_b, world_after=plan["next_objects"],
        raw_output_text=raw_out, input_token_ids=in_toks, output_token_ids=out_toks, finish_reason=fin,
        material_before=mat_b, material_after=mat_a, material_spent=plan["cost"],
        call_budget_before=cb_pre, call_budget_after=cb_post, ops=plan["ops"],
        meta_extra={
            "decode_seed": dseed,
            "noise_seed_used": noise_seed_used,
            "rng_policy": RNG_POLICY_DERIVED,
            "perc_spikes": perc_spikes,
            "perception_tokens": len(perc_ids),
            "prefix_tokens": len(in_toks),
            "max_perception_tokens": int(max_perception_tokens),
            "perception_prefix_exact_match": True,
            "wait_steps": wait_steps,
            "s_l2": float(np.linalg.norm(s_vec)),
            "m_fro": float(np.linalg.norm(assoc.m_mat)),
            "writeback_source": gen["writeback_source"],
            "writeback_real_gpu_verified": gen["writeback_real_gpu_verified"],
            "writeback_count": len(wb_toks),
            "writeback_token_ids": wb_toks,
            "writeback_assoc_wrote": bool(wm_g.get("wrote", False)),
            "hook": hook_info,
            "public_speech_channel": False,
        },
        snn_arrays=snn.state_arrays(), assoc_arrays=_assoc_to_arrays(assoc),
        rng_state=seed_state_a, clear_in_flight=True, is_call_commit=True, halt=False,
        origin_tag=origin_tag,
        mark_first_valid_mutation=first_mut_record,
        first_valid_mutation_cut_file=cut_filename,
    )
    return {
        "tick": tick_b,
        "tick_after": tick_a,
        "status": final_status,
        "reason": plan["reason"],
        "trigger_source": trig_source,
        "finish_reason": fin,
        "perception_tokens": len(perc_ids),
        "tokens": len(out_toks),
        "writeback_count": len(wb_toks),
        "writeback_source": gen["writeback_source"],
        "writeback_real_gpu_verified": gen["writeback_real_gpu_verified"],
        "decode_seed": dseed,
        "noise_seed_used": noise_seed_used,
        "material_spent": plan["cost"],
        "material_after": mat_a,
        "call_budget_after": cb_post,
        "next_decode_seq_after": next_seq,
        "accepted": plan["accepted"],
        "is_first_valid_mutation": is_first_mut,
        "first_mutation_record": first_mut_record,
        "changed_keys": plan["changed_keys"],
        "ops": plan["ops"],
        "hook": hook_info,
    }


def _save_first_mutation_cut(
    store: MaterialWorldStore,
    open_dir: Path,
    mut_record: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    cut_filename = str(mut_record["cut_file"])
    cut_db_path = open_dir / cut_filename
    if cut_db_path.exists():
        raise FileExistsError(f"拒绝覆盖已存在的首动作切点：{cut_db_path}")
    store.backup_to(cut_db_path)
    cut_sha = sha256_file_bytes(cut_db_path)
    manifest = {
        "cut_file": cut_filename,
        "cut_sha256": cut_sha,
        "mutation_tick": int(mut_record["mutation_tick"]),
        "cut_after_tick": int(mut_record["cut_after_tick"]),
        "mut_record": mut_record,
    }
    _write_json(open_dir / "first_mutation_cut.json", manifest)
    return cut_db_path, manifest


def run_counterfactual_triplet(
    cut_db_path: Path,
    mut_record: dict[str, Any],
    backend: Any,
    proto: Any,
    maps: Any,
    cf_root: Path,
    *,
    decode_seed_base: int,
    noise_seed_base: int,
    expected_cut_sha256: str | None = None,
    expected_backend_kind: str = DEV_BACKEND_KIND,
    expected_is_formal: bool = False,
    expected_config: dict[str, Any] | None = None,
    windows: int = COUNTERFACTUAL_WINDOWS,
    max_new_tokens: int = MAX_NEW_TOKENS,
    max_perception_tokens: int = MAX_PERCEPTION_TOKENS,
    silence_wait_steps: int = SILENCE_WAIT_STEPS,
    layer_index: int = LAYER_INDEX,
) -> dict[str, Any]:
    """Fork exact post-action, pre-consequence-perception checkpoint into 3 isolated stamped branches.

    Each branch gets its OWN `run_id`, `parent_run_id`, `lineage_role`, `branch_id`, and
    `branch_origin` persisted inside SQLite so NO branch (including `real_consequence`)
    can ever be resumed as mainline even if copied or renamed.
    """
    cut_db_path = Path(cut_db_path).resolve()
    if not cut_db_path.is_file():
        raise FileNotFoundError(f"未找到首动作切点数据库：{cut_db_path}")
    actual_cut_sha = sha256_file_bytes(cut_db_path)
    if expected_cut_sha256 and actual_cut_sha != expected_cut_sha256:
        raise RuntimeError(f"首动作切点摘要不符：{actual_cut_sha} != {expected_cut_sha256}")
    cf_root = Path(cf_root).resolve()
    if cf_root.exists() and any(cf_root.iterdir()):
        raise FileExistsError(f"拒绝覆盖已存在的对照目录：{cf_root}")
    cf_root.mkdir(parents=True, exist_ok=True)

    # Read parent run lineage strictly read-only before copying.
    import sqlite3 as _sqlite3

    _pcon = _sqlite3.connect(f"file:{cut_db_path.as_posix()}?mode=ro", uri=True)
    try:
        _pmeta = {
            r[0]: r[1]
            for r in _pcon.execute("SELECT key, value_text FROM meta WHERE value_text IS NOT NULL").fetchall()
        }
        _pint = int(_pcon.execute("SELECT COUNT(*) FROM interventions").fetchone()[0])
    finally:
        _pcon.close()
    if _pmeta.get("lineage_role") != LINEAGE_MAINLINE or _pint != 0:
        raise RuntimeError(f"切点不是干净主线存档，拒绝分叉：lineage_role={_pmeta.get('lineage_role')}, interventions={_pint}")
    parent_run_id = _pmeta["run_id"]

    exp_cfg = (
        expected_config
        if expected_config is not None
        else build_immutable_config(
            proto,
            maps,
            max_new_tokens=max_new_tokens,
            max_perception_tokens=max_perception_tokens,
            silence_wait_steps=silence_wait_steps,
            decode_seed_base=decode_seed_base,
            noise_seed_base=noise_seed_base,
            layer_index=layer_index,
        )
    )
    cost = int(mut_record["material_spent"])
    mut_tick = int(mut_record["mutation_tick"])
    cut_after_tick = int(mut_record["cut_after_tick"])
    wb = copy.deepcopy(mut_record["world_before"])
    wa_real = copy.deepcopy(mut_record["world_after"])
    changed = set(mut_record["changed_keys"])

    unrelated_plan = build_same_cost_unrelated_world(
        world_before=wb,
        world_real_after=wa_real,
        real_changed_keys=changed,
        target_cost=cost,
    )

    summary: dict[str, Any] = {
        "cut_point": "post_action_pre_consequence_perception",
        "parent_run_id": parent_run_id,
        "mutation_tick": mut_tick,
        "cut_after_tick": cut_after_tick,
        "cut_sha256": actual_cut_sha,
        "cost_matched": cost,
        "decode_seed_base": int(decode_seed_base),
        "noise_seed_base": int(noise_seed_base),
        "max_perception_tokens": int(max_perception_tokens),
        "windows": int(windows),
        "branches": {},
    }

    for branch in ("real_consequence", "cost_only_revoked", "same_cost_unrelated"):
        if branch == "same_cost_unrelated" and not unrelated_plan["available"]:
            summary["branches"][branch] = {
                "available": False,
                "reason": unrelated_plan["reason"],
                "window_rows": [],
            }
            continue

        bdir = cf_root / branch
        bdir.mkdir(parents=True, exist_ok=True)
        dst_db = bdir / "world.sqlite3"
        copy_sqlite_readonly(cut_db_path, dst_db)

        st_b = MaterialWorldStore(bdir)
        lineage_stamp = st_b.stamp_counterfactual_branch(
            branch=branch,
            cut_after_tick=cut_after_tick,
            mutation_tick=mut_tick,
        )
        cur = st_b.open_counterfactual_branch_for_run(
            expected_branch=branch,
            expected_parent_run_id=parent_run_id,
            expected_backend_kind=expected_backend_kind,
            expected_is_formal=expected_is_formal,
            expected_identity=backend.identity_info,
            expected_config=exp_cfg,
            expected_protocol_sha256=str(proto.config_sha256),
            expected_shared_maps_sha256=str(maps.digest),
            require_neural_state=True,
        )
        try:
            if cur["tick"] != cut_after_tick:
                raise RuntimeError(f"切点 tick 不符：{cur['tick']} != {cut_after_tick}")
            if not cur["first_valid_mutation_seen"]:
                raise RuntimeError("切点未标记 first_valid_mutation_seen=1，拒绝分叉")

            intervention_meta: dict[str, Any] | None = None
            if branch == "cost_only_revoked":
                intervention_meta = {"mutation_tick": mut_tick, "cost_kept": cost, "revoked_keys": sorted(changed)}
                st_b.apply_external_intervention(
                    at_tick=cut_after_tick,
                    branch=branch,
                    reason="revoke_world_effect_keep_history_and_cost",
                    new_objects=wb,
                    details=intervention_meta,
                )
            elif branch == "same_cost_unrelated":
                intervention_meta = {
                    "mutation_tick": mut_tick,
                    "cost_matched": int(unrelated_plan["cost"]),
                    "touched_keys": unrelated_plan["touched_keys"],
                    "ops": unrelated_plan["ops"],
                }
                st_b.apply_external_intervention(
                    at_tick=cut_after_tick,
                    branch=branch,
                    reason="replace_with_strict_same_cost_unrelated_outcome",
                    new_objects=unrelated_plan["objects"],
                    details=intervention_meta,
                )

            step_rows = []
            for _ in range(int(windows)):
                rr = _step_open_world_once(
                    st_b,
                    backend,
                    proto,
                    maps,
                    decode_seed_base=int(decode_seed_base),
                    noise_seed_base=int(noise_seed_base),
                    max_new_tokens=int(max_new_tokens),
                    max_perception_tokens=int(max_perception_tokens),
                    silence_wait_steps=int(silence_wait_steps),
                    origin_tag=f"cf_{branch}",
                )
                step_rows.append(rr)
                if rr["status"] in ("called_failed", "perception_failed_halted"):
                    break
            summary["branches"][branch] = {
                "available": True,
                "reason": "ok",
                "lineage": lineage_stamp,
                "intervention": intervention_meta,
                "window_rows": step_rows,
            }
        finally:
            st_b.close()
    return summary


def run_open_9b_column(
    backend: Any,
    proto: Any,
    maps: Any,
    out_dir: Path,
    *,
    max_windows: int = MAX_WINDOWS,
    max_new_tokens: int = MAX_NEW_TOKENS,
    max_perception_tokens: int = MAX_PERCEPTION_TOKENS,
    silence_wait_steps: int = SILENCE_WAIT_STEPS,
    initial_material: int = DEFAULT_INITIAL_MATERIAL,
    initial_call_budget: int = DEFAULT_INITIAL_CALL_BUDGET,
    decode_seed_base: int = SEED_OPEN_DECODE_BASE,
    noise_seed_base: int = SEED_OPEN_NOISE_BASE,
    backend_kind: str = DEV_BACKEND_KIND,
    is_formal: bool = False,
    layer_index: int = LAYER_INDEX,
    counterfactual_windows: int = COUNTERFACTUAL_WINDOWS,
    run_counterfactuals: bool = True,
) -> dict[str, Any]:
    """Column 3: brand-new continuous open individual (ZERO instructions/options/receipts)."""
    if int(max_windows) <= 0:
        raise ValueError("max_windows 必须大于 0")
    if is_formal and (backend_kind == DEV_BACKEND_KIND or backend_kind.startswith("test_")):
        raise ValueError("开发或测试后端不能标记为正式个体（is_formal=True）")
    open_dir = out_dir / "open_9b"
    if open_dir.exists() and any(open_dir.iterdir()):
        raise FileExistsError(f"拒绝覆盖非空目录：{open_dir}")
    open_dir.mkdir(parents=True, exist_ok=True)

    snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
    assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
    cfg_dict = build_immutable_config(
        proto,
        maps,
        max_new_tokens=max_new_tokens,
        max_perception_tokens=max_perception_tokens,
        silence_wait_steps=silence_wait_steps,
        decode_seed_base=decode_seed_base,
        noise_seed_base=noise_seed_base,
        initial_material=initial_material,
        initial_call_budget=initial_call_budget,
        layer_index=layer_index,
    )
    seed_state0 = make_seed_schedule_state(
        decode_seed_base=decode_seed_base,
        noise_seed_base=noise_seed_base,
        snn_init_seed=int(proto.seeds.snn_init),
    )
    run_prefix = "open_material_yi9b" if backend_kind == DEV_BACKEND_KIND else f"open_material_{backend_kind}"

    store = MaterialWorldStore(open_dir)
    store.init_new(
        run_id=f"{run_prefix}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}",
        backend_kind=backend_kind,
        is_formal=is_formal,
        identity=backend.identity_info,
        config=cfg_dict,
        protocol_sha256=str(proto.config_sha256),
        shared_maps_sha256=str(maps.digest),
        rng_policy=RNG_POLICY_DERIVED,
        initial_material=initial_material,
        initial_call_budget=initial_call_budget,
        snn_arrays=snn0.state_arrays(),
        assoc_arrays=_assoc_to_arrays(assoc0),
        rng_state=seed_state0,
    )
    rows: list[dict[str, Any]] = []
    first_mut_manifest: dict[str, Any] | None = None
    first_mut_cut_db: Path | None = None
    try:
        store.backup_to(open_dir / "snap_tick0.sqlite3")
        for w in range(int(max_windows)):
            r = _step_open_world_once(
                store,
                backend,
                proto,
                maps,
                decode_seed_base=decode_seed_base,
                noise_seed_base=noise_seed_base,
                max_new_tokens=max_new_tokens,
                max_perception_tokens=max_perception_tokens,
                silence_wait_steps=silence_wait_steps,
            )
            rows.append(r)
            # Default progress omits private raw model output text.
            print(
                f"[open] tick={r['tick']} status={r['status']} reason={r['reason']} "
                f"mat_spent={r['material_spent']} cb_left={r['call_budget_after']} "
                f"ptok={r.get('perception_tokens', 0)} tokens={r['tokens']} wb={r['writeback_count']} "
                f"trig={r.get('trigger_source')}",
                flush=True,
            )
            if r.get("is_first_valid_mutation") and first_mut_manifest is None and r.get("first_mutation_record"):
                first_mut_cut_db, first_mut_manifest = _save_first_mutation_cut(
                    store, open_dir, r["first_mutation_record"]
                )
            if w == 5:
                store.backup_to(open_dir / "snap_tick6.sqlite3")
            if r["status"] in ("called_failed", "perception_failed_halted"):
                break
        final_state = store.load_state()
    finally:
        store.close()

    cf_summary = None
    if (
        run_counterfactuals
        and first_mut_manifest is not None
        and first_mut_cut_db is not None
        and first_mut_cut_db.is_file()
        and not final_state["failure_halted"]
        and not final_state["call_in_flight"]
    ):
        print(
            f"[open] First self-initiated valid mutation at tick={first_mut_manifest['mutation_tick']}; "
            "running 3 counterfactuals from post-action pre-perception cut ...",
            flush=True,
        )
        cf_summary = run_counterfactual_triplet(
            first_mut_cut_db,
            first_mut_manifest["mut_record"],
            backend,
            proto,
            maps,
            open_dir / "counterfactuals",
            decode_seed_base=decode_seed_base,
            noise_seed_base=noise_seed_base,
            expected_cut_sha256=first_mut_manifest["cut_sha256"],
            expected_backend_kind=backend_kind,
            expected_is_formal=is_formal,
            expected_config=cfg_dict,
            windows=counterfactual_windows,
            max_new_tokens=max_new_tokens,
            max_perception_tokens=max_perception_tokens,
            silence_wait_steps=silence_wait_steps,
            layer_index=layer_index,
        )

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": final_state["run_id"],
        "lineage_role": final_state["lineage_role"],
        "column": "open_9b_continuous" if backend_kind == DEV_BACKEND_KIND else f"open_stub_{backend_kind}",
        "backend_kind": backend_kind,
        "is_formal": is_formal,
        "public_speech_channel": False,
        "public_speech_note": "这一版没有公开表达机会",
        "rng_policy": RNG_POLICY_DERIVED,
        "max_perception_tokens": int(max_perception_tokens),
        "writeback_source": WRITEBACK_SOURCE_TAG,
        "writeback_real_gpu_verified": False,
        "windows_run": len(rows),
        "status_counts": counts,
        "total_material_spent": sum(int(r["material_spent"]) for r in rows),
        "material_remaining_end": final_state["material_remaining"],
        "call_budget_remaining_end": final_state["call_budget_remaining"],
        "next_decode_seq_end": final_state["next_decode_seq"],
        "world_version_end": final_state["world_version"],
        "tick_end": final_state["tick"],
        "objects_end": final_state["objects"],
        "failure_halted_end": final_state["failure_halted"],
        "call_in_flight_end": final_state["call_in_flight"],
        "first_valid_mutation": final_state["first_valid_mutation"],
        "first_mutation_cut": first_mut_manifest,
        "counterfactuals": cf_summary,
        "window_rows": rows,
    }
    _write_json(open_dir / "open_summary.json", summary)
    return summary


def resume_open_9b_column(
    home_dir: Path,
    backend: Any,
    proto: Any,
    maps: Any,
    *,
    add_windows: int,
    max_new_tokens: int = MAX_NEW_TOKENS,
    max_perception_tokens: int = MAX_PERCEPTION_TOKENS,
    silence_wait_steps: int = SILENCE_WAIT_STEPS,
    initial_material: int = DEFAULT_INITIAL_MATERIAL,
    initial_call_budget: int = DEFAULT_INITIAL_CALL_BUDGET,
    decode_seed_base: int = SEED_OPEN_DECODE_BASE,
    noise_seed_base: int = SEED_OPEN_NOISE_BASE,
    backend_kind: str = DEV_BACKEND_KIND,
    is_formal: bool = False,
    layer_index: int = LAYER_INDEX,
    counterfactual_windows: int = COUNTERFACTUAL_WINDOWS,
    run_counterfactuals: bool = False,
) -> dict[str, Any]:
    """Explicitly resume an existing clean MAINLINE schema-v2 individual in a new process."""
    if int(add_windows) <= 0:
        raise ValueError("add_windows 必须大于 0")
    open_dir = Path(home_dir).expanduser().resolve()
    cfg_dict = build_immutable_config(
        proto,
        maps,
        max_new_tokens=max_new_tokens,
        max_perception_tokens=max_perception_tokens,
        silence_wait_steps=silence_wait_steps,
        decode_seed_base=decode_seed_base,
        noise_seed_base=noise_seed_base,
        initial_material=initial_material,
        initial_call_budget=initial_call_budget,
        layer_index=layer_index,
    )
    store = MaterialWorldStore(open_dir)
    start_state = store.open_for_resume(
        expected_backend_kind=backend_kind,
        expected_is_formal=is_formal,
        expected_identity=backend.identity_info,
        expected_config=cfg_dict,
        expected_protocol_sha256=str(proto.config_sha256),
        expected_shared_maps_sha256=str(maps.digest),
        require_neural_state=True,
    )
    tick_start = int(start_state["tick"])
    first_mut_already_seen = bool(start_state["first_valid_mutation_seen"])
    new_first_mut_manifest: dict[str, Any] | None = None
    new_first_mut_cut_db: Path | None = None
    rows: list[dict[str, Any]] = []
    try:
        for _ in range(int(add_windows)):
            r = _step_open_world_once(
                store,
                backend,
                proto,
                maps,
                decode_seed_base=decode_seed_base,
                noise_seed_base=noise_seed_base,
                max_new_tokens=max_new_tokens,
                max_perception_tokens=max_perception_tokens,
                silence_wait_steps=silence_wait_steps,
            )
            rows.append(r)
            print(
                f"[resume] tick={r['tick']} status={r['status']} reason={r['reason']} "
                f"mat_spent={r['material_spent']} cb_left={r['call_budget_after']} "
                f"ptok={r.get('perception_tokens', 0)} tokens={r['tokens']} wb={r['writeback_count']} "
                f"trig={r.get('trigger_source')}",
                flush=True,
            )
            if (
                not first_mut_already_seen
                and r.get("is_first_valid_mutation")
                and new_first_mut_manifest is None
                and r.get("first_mutation_record")
            ):
                new_first_mut_cut_db, new_first_mut_manifest = _save_first_mutation_cut(
                    store, open_dir, r["first_mutation_record"]
                )
            if r["status"] in ("called_failed", "perception_failed_halted"):
                break
        final_state = store.load_state()
    finally:
        store.close()

    cf_summary = None
    cf_root = open_dir / "counterfactuals"
    if (
        run_counterfactuals
        and not final_state["failure_halted"]
        and not final_state["call_in_flight"]
        and not (cf_root.exists() and any(cf_root.iterdir()))
    ):
        manifest_path = open_dir / "first_mutation_cut.json"
        use_manifest = new_first_mut_manifest
        if use_manifest is None and manifest_path.is_file():
            use_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if use_manifest is not None:
            cut_db_path = open_dir / str(use_manifest["cut_file"])
            if cut_db_path.is_file():
                cf_summary = run_counterfactual_triplet(
                    cut_db_path,
                    use_manifest["mut_record"],
                    backend,
                    proto,
                    maps,
                    cf_root,
                    decode_seed_base=decode_seed_base,
                    noise_seed_base=noise_seed_base,
                    expected_cut_sha256=use_manifest["cut_sha256"],
                    expected_backend_kind=backend_kind,
                    expected_is_formal=is_formal,
                    expected_config=cfg_dict,
                    windows=counterfactual_windows,
                    max_new_tokens=max_new_tokens,
                    max_perception_tokens=max_perception_tokens,
                    silence_wait_steps=silence_wait_steps,
                    layer_index=layer_index,
                )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": final_state["run_id"],
        "lineage_role": final_state["lineage_role"],
        "resumed_from_tick": tick_start,
        "tick_end": final_state["tick"],
        "add_windows_requested": int(add_windows),
        "windows_run": len(rows),
        "backend_kind": backend_kind,
        "is_formal": is_formal,
        "rng_policy": RNG_POLICY_DERIVED,
        "max_perception_tokens": int(max_perception_tokens),
        "writeback_source": WRITEBACK_SOURCE_TAG,
        "writeback_real_gpu_verified": False,
        "first_valid_mutation_already_seen_before_resume": first_mut_already_seen,
        "first_valid_mutation": final_state["first_valid_mutation"],
        "material_remaining_end": final_state["material_remaining"],
        "call_budget_remaining_end": final_state["call_budget_remaining"],
        "next_decode_seq_end": final_state["next_decode_seq"],
        "world_version_end": final_state["world_version"],
        "objects_end": final_state["objects"],
        "failure_halted_end": final_state["failure_halted"],
        "call_in_flight_end": final_state["call_in_flight"],
        "counterfactuals": cf_summary,
        "window_rows": rows,
        "public_speech_channel": False,
        "public_speech_note": "这一版没有公开表达机会",
    }
    _write_json(open_dir / f"resume_summary_tick{tick_start}_to_{final_state['tick']}.json", summary)
    return summary


def run_9b_batch(
    model_dir: Path,
    out_dir: Path,
    *,
    device: str = "cuda:0",
    max_windows: int = MAX_WINDOWS,
    skip_positive: bool = False,
) -> dict[str, Any]:
    if int(max_windows) <= 0:
        raise ValueError("max_windows 必须大于 0")
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty out-dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    backend = YiBaseBackend(model_dir, out_dir, device=device, layer_index=LAYER_INDEX)
    proto, maps = make_shared_context(backend.hidden_size)
    _write_json(out_dir / "run_manifest.json", {
        "created_utc": _utc_now(),
        "schema_version": SCHEMA_VERSION,
        "is_formal": False,
        "batch_kind": "material_space_slice_open_only_recovery" if skip_positive else "material_space_slice_positive_and_open",
        "identity": backend.identity_info,
        "protocol_id": proto.protocol_id,
        "protocol_sha256": proto.config_sha256,
        "shared_maps_sha256": maps.digest,
        "rng_policy": RNG_POLICY_DERIVED,
        "writeback_source": WRITEBACK_SOURCE_TAG,
        "writeback_real_gpu_verified": False,
        "public_speech_channel": False,
        "public_speech_note": "这一版没有公开表达机会",
        "params": build_immutable_config(proto, maps, layer_index=LAYER_INDEX),
    })
    pos_sum = None if skip_positive else run_positive_instructed_column(backend, proto, out_dir)
    open_sum = run_open_9b_column(backend, proto, maps, out_dir, max_windows=max_windows)
    final_sum = {
        "finished_utc": _utc_now(),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "schema_version": SCHEMA_VERSION,
        "is_formal": False,
        "writeback_source": WRITEBACK_SOURCE_TAG,
        "writeback_real_gpu_verified": False,
        "positive_instructed": pos_sum,
        "open_9b": open_sum,
    }
    _write_json(out_dir / "material_space_summary.json", final_sum)
    print(f"[DONE] ALL_WRITES_DONE total_elapsed_sec={final_sum['total_elapsed_sec']} out_dir={out_dir}", flush=True)
    return final_sum


def resume_open_9b_cli(
    home_dir: Path,
    model_dir: Path,
    *,
    device: str = "cuda:0",
    add_windows: int = 1,
    run_counterfactuals: bool = False,
) -> dict[str, Any]:
    """Production CLI entry for cross-process resume (refuses missing/legacy/mismatched/halted stores)."""
    home = Path(home_dir).expanduser().resolve()
    if not (home / "world.sqlite3").is_file():
        raise FileNotFoundError(f"未找到可恢复存档：{home / 'world.sqlite3'}")
    if (home / "world.lock").exists():
        raise RuntimeError(f"存档已被锁定或上次异常未释放锁：{home / 'world.lock'}")
    # Fail fast on schema/halted/in-flight/lock BEFORE loading model weights!
    from world import read_world_status_readonly  # type: ignore

    st_ro = read_world_status_readonly(home)
    if not st_ro["resumable"]:
        raise RuntimeError(f"存档不可恢复：{st_ro['resume_block_reason']}")

    work_dir = home / "_resume_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    backend = YiBaseBackend(model_dir, work_dir, device=device, layer_index=LAYER_INDEX)
    proto, maps = make_shared_context(backend.hidden_size)
    return resume_open_9b_column(
        home,
        backend,
        proto,
        maps,
        add_windows=add_windows,
        run_counterfactuals=run_counterfactuals,
    )
