"""Readable minimal closed loop for self-generated-content reentry (v2).

Execution only: raw events are written in one direction and never read back by
the running process.  No online keywords, topic labels, or behavioral scoring
exist here.

v2 identifiability revision:
  - the counterfactual cuts the FIRST self-generated feedback into the SNN,
    not later model calls; every arm remains allowed to call under the same rule;
  - the first-generation step kind is explicit: step 0 is the shared scene
    prefill, step >=1 is generated-token feedback; a length-truncated last token
    that never enters a forward pass is not counted as collected;
  - a matched-norm content-free scramble arm controls first-write excitation.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Callable, Protocol as TypingProtocol

import numpy as np

from .branch import ModulationSpec, modulation_meta
from .mapping import SharedMaps, branch_metadata, build_shared_maps, project_hidden
from .model_entry import GenerationRequest, GenerationResult
from .protocol import (
    ARMS,
    RUNTIME_VERSION,
    SILENCE_MODES,
    EmptyStartInputError,
    Protocol,
    ProtocolError,
    sha256_bytes,
    sha256_json,
    sha256_text,
)
from .sampling import make_rng
from .snn import PlasticSNN, evolve_silence


ARM_SPECS: dict[str, dict[str, Any]] = {
    "normal": {
        "first_feedback": "real",
        "reentry_call": True,
        "branch_mode": "normal",
    },
    "cut_first_feedback": {
        "first_feedback": "cut_zero",
        "reentry_call": True,
        "branch_mode": "normal",
    },
    "scrambled_first_feedback": {
        "first_feedback": "scrambled_matched_norm",
        "reentry_call": True,
        "branch_mode": "normal",
    },
    "call_no_branch": {
        "first_feedback": "real",
        "reentry_call": True,
        "branch_mode": "off",
    },
    "matched_random_branch": {
        "first_feedback": "real",
        "reentry_call": True,
        "branch_mode": "sham",
    },
}
FIRST_FEEDBACK_POLICIES = ("real", "cut_zero", "scrambled_matched_norm")


class BackendLike(TypingProtocol):
    def identity(self) -> dict[str, Any]: ...
    def bos_token_id(self) -> int | None: ...
    def encode_exact_text(self, text: str) -> list[int]: ...
    def decode_ids(self, ids: list[int]) -> str: ...
    def generate(self, request: GenerationRequest,
                 on_step: Callable[[np.ndarray, int, str], None] | None = None) -> GenerationResult: ...


class TrajectoryWriter:
    """Append-only JSONL sink. The runtime never reads from it."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def emit(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _generation_digest(result: GenerationResult) -> str:
    return sha256_json({
        "status": result.status,
        "prompt_ids": list(result.prompt_ids),
        "output_ids": list(result.output_ids),
        "output_text": result.output_text,
        "finish_reason": result.finish_reason,
        "error": result.error,
    })


def _safe_generate(backend: BackendLike, request: GenerationRequest,
                   on_step: Callable[[np.ndarray, int, str], None] | None = None) -> GenerationResult:
    try:
        res = backend.generate(request, on_step=on_step)
        if res.status not in (
            "called_nonempty", "called_direct_end", "called_empty_text", "failed"
        ):
            res.status = "failed"
            res.error = res.error or "backend returned an unrecognized status"
        return res
    except Exception as exc:
        return GenerationResult(
            status="failed",
            prompt_ids=list(request.input_ids),
            output_ids=[],
            output_text="",
            finish_reason="error",
            error=f"{type(exc).__name__}: {exc}",
            used_fresh_cache=request.fresh_cache,
            branch_meta={},
        )


def _begin_request(proto: Protocol, *, phase: str, input_ids: list[int], max_new_tokens: int,
                   decode_seed: int, capture_layer_index: int | None,
                   modulation: ModulationSpec | None = None) -> GenerationRequest:
    return GenerationRequest(
        phase=phase,
        input_ids=list(input_ids),
        max_new_tokens=int(max_new_tokens),
        decode_seed=int(decode_seed),
        temperature=float(proto.generation.temperature),
        top_p=float(proto.generation.top_p),
        repetition_penalty=float(proto.generation.repetition_penalty),
        stop_token_ids=tuple(int(x) for x in proto.generation.stop_token_ids),
        capture_layer_index=capture_layer_index,
        fresh_cache=True,
        modulation=modulation,
        modulation_layer_index=(
            int(proto.model.modulation_layer_index) if modulation is not None else None
        ),
    )


def _scrambled_matched_norm(u_real: np.ndarray, step: int, seed: int) -> tuple[np.ndarray, float | None]:
    """Content-free fixed-map perturbation with exactly the real input L2 norm.

    Direction is a fresh pseudo-random unit vector from a named seed + step;
    only the scalar norm of the real projected input is matched.  This tests
    extra input strength without carrying the generated state's direction.
    """
    vec = np.asarray(u_real, dtype=np.float64).reshape(-1)
    rng = make_rng(int(seed) + int(step))
    g = rng.normal(0.0, 1.0, size=vec.shape)
    g_norm = float(np.linalg.norm(g))
    real_norm = float(np.linalg.norm(vec))
    if g_norm <= 1e-15 or real_norm <= 1e-15:
        u_scr = np.zeros_like(vec)
    else:
        u_scr = g * (real_norm / g_norm)
    denom = real_norm * float(np.linalg.norm(u_scr))
    cos = float(np.dot(vec, u_scr) / denom) if denom > 1e-15 else None
    return u_scr, cos


def _first_feedback_alignment(result: GenerationResult, self_steps: int) -> tuple[bool | None, str]:
    n_out = len(result.output_ids)
    if result.status == "failed":
        return None, "unverified_failed_generation"
    if n_out == 0:
        return False, "no_self_generated_token"
    if result.finish_reason == "stop":
        ok = self_steps == n_out
        return ok, (
            "all_generated_tokens_entered_next_forward"
            if ok else "unexpected_feedback_step_count_for_stop"
        )
    if result.finish_reason == "length":
        ok = self_steps == max(0, n_out - 1)
        return False, (
            "last_generated_token_not_entered_next_forward"
            if ok else "unexpected_feedback_step_count_for_length"
        )
    return None, f"unknown_alignment_finish_reason_{result.finish_reason}"


def _run_first_generation(
    proto: Protocol,
    backend: BackendLike,
    maps: SharedMaps,
    snn: PlasticSNN,
    start_text: str,
    *,
    first_feedback_policy: str,
    emit: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    if first_feedback_policy not in FIRST_FEEDBACK_POLICIES:
        raise ProtocolError(f"unknown first_feedback policy: {first_feedback_policy}")
    if first_feedback_policy == "scrambled_matched_norm" and proto.seeds.first_feedback_scramble <= 0:
        raise ProtocolError("v2 scrambled_first_feedback requires first_feedback_scramble seed")
    prompt_ids = backend.encode_exact_text(start_text)
    if not prompt_ids:
        raise EmptyStartInputError("start text encoded to zero token ids; no text was inserted")
    before = snn.digest()
    step_log: list[dict[str, Any]] = []

    def on_step(hidden: np.ndarray, step: int, input_kind: str) -> None:
        if int(step) != len(step_log):
            raise ProtocolError("forward step indices must be contiguous from 0")
        if step == 0 and input_kind != "scene_prefill":
            raise ProtocolError("step 0 must be scene_prefill, not a sampled token")
        if step > 0 and input_kind != "generated_token_feedback":
            raise ProtocolError("step > 0 must be generated_token_feedback")
        u_real = project_hidden(hidden, maps)
        real_l2 = float(np.linalg.norm(u_real))
        cos_to_real: float | None
        if step == 0:
            # Common scene observation is preserved in every arm.
            policy_here = "scene_shared_real"
            u_applied: np.ndarray | None = u_real
            applied_l2 = real_l2
            applied_kind = "scene_shared_real"
            cos_to_real = 1.0
        else:
            policy_here = first_feedback_policy
            if first_feedback_policy == "real":
                u_applied = u_real
                applied_l2 = real_l2
                applied_kind = "real_generated_feedback"
                cos_to_real = 1.0
            elif first_feedback_policy == "cut_zero":
                # Advance one SNN time step with zero external input; do NOT
                # remove the time step and do NOT forbid later model calls.
                u_applied = None
                applied_l2 = 0.0
                applied_kind = "zero_input_time_step"
                cos_to_real = None
            else:  # scrambled_matched_norm
                u_applied, cos_to_real = _scrambled_matched_norm(
                    u_real, step, proto.seeds.first_feedback_scramble
                )
                applied_l2 = float(np.linalg.norm(u_applied))
                applied_kind = "scrambled_matched_norm_content_free"
        res = snn.step(u=u_applied, noise=None, plastic=True)
        step_log.append({
            "step": int(step),
            "input_kind": input_kind,
            "policy": policy_here,
            "applied_kind": applied_kind,
            "input_l2_real": round(real_l2, 8),
            "input_l2_applied": round(applied_l2, 8),
            "cosine_to_real_input": None if cos_to_real is None else round(float(cos_to_real), 8),
            "snn_spikes": int(res.spike_count),
        })

    emit({
        "record_type": "phase_start",
        "phase": "first_generation",
        "runtime_version": RUNTIME_VERSION,
        "first_feedback_policy": first_feedback_policy,
        "input_text_exact": start_text,
        "input_text_sha256": sha256_text(start_text),
        "prompt_token_count": len(prompt_ids),
        "prompt_ids": prompt_ids,
        "max_new_tokens": proto.generation.first_max_new_tokens,
        "decode_seed": proto.seeds.first_decode,
        "capture_layer_index": proto.model.capture_layer_index,
        "fresh_cache": True,
        "snn_digest_before": before,
    })
    request = _begin_request(
        proto, phase="first_generation", input_ids=prompt_ids,
        max_new_tokens=proto.generation.first_max_new_tokens,
        decode_seed=proto.seeds.first_decode,
        capture_layer_index=proto.model.capture_layer_index,
    )
    result = _safe_generate(backend, request, on_step=on_step)
    scene_steps = sum(1 for e in step_log if e["input_kind"] == "scene_prefill")
    self_steps = sum(1 for e in step_log if e["input_kind"] == "generated_token_feedback")
    if result.status != "failed" and scene_steps != 1:
        raise ProtocolError(f"completed first generation captured {scene_steps} scene_prefill steps, expected 1")
    last_entered, alignment = _first_feedback_alignment(result, self_steps)
    self_entries = [e for e in step_log if e["input_kind"] == "generated_token_feedback"]
    record = {
        "record_type": "first_generation",
        "phase": "first_generation",
        "runtime_version": RUNTIME_VERSION,
        "first_feedback_policy": first_feedback_policy,
        "status": result.status,
        "finish_reason": result.finish_reason,
        "error": result.error,
        "prompt_ids": result.prompt_ids,
        "prompt_sha256": sha256_json(result.prompt_ids),
        "output_ids": result.output_ids,
        "output_text": result.output_text,
        "output_sha256": _generation_digest(result),
        "output_length_tokens": len(result.output_ids),
        "output_length_chars": len(result.output_text),
        "fresh_cache": True,
        "capture_layer_index": proto.model.capture_layer_index,
        "first_feedback_scene_steps": scene_steps,
        "first_feedback_self_steps": self_steps,
        "snn_time_steps_total": scene_steps + self_steps,
        "snn_feedback_step_log": step_log,
        "snn_spikes_per_forward_step": [e["snn_spikes"] for e in step_log],
        "snn_spikes_total": int(sum(e["snn_spikes"] for e in step_log)),
        "self_feedback_snn_spikes_total": int(sum(e["snn_spikes"] for e in self_entries)),
        "self_feedback_real_input_l2_sum": round(sum(e["input_l2_real"] for e in self_entries), 8),
        "self_feedback_applied_input_l2_sum": round(sum(e["input_l2_applied"] for e in self_entries), 8),
        "last_generated_token_entered_next_forward": last_entered,
        "token_feedback_alignment": alignment,
        "snn_digest_before": before,
        "snn_digest_after": snn.digest(),
        "stored_hidden_vectors": 0,
        "decode_seed": proto.seeds.first_decode,
    }
    emit(record)
    return record


def _run_unrelated(proto: Protocol, backend: BackendLike, maps: SharedMaps, snn: PlasticSNN,
                   unrelated_texts: list[str], emit: Callable[[dict[str, Any]], None]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, text in enumerate(unrelated_texts):
        prompt_ids = backend.encode_exact_text(text)
        if not prompt_ids:
            raise EmptyStartInputError(f"unrelated text #{idx} encoded to zero token ids; no text was inserted")
        before = snn.digest()
        step_spikes: list[int] = []
        step_kinds: list[str] = []

        def on_step(hidden: np.ndarray, step: int, input_kind: str) -> None:
            if step == 0 and input_kind != "scene_prefill":
                raise ProtocolError("unrelated step 0 must be scene_prefill")
            if step > 0 and input_kind != "generated_token_feedback":
                raise ProtocolError("unrelated step > 0 must be generated_token_feedback")
            # Unrelated experiences are identical across arms and use real mapped
            # input at every forward step; no first-item protection exists here.
            res = snn.step(u=project_hidden(hidden, maps), noise=None, plastic=True)
            step_spikes.append(res.spike_count)
            step_kinds.append(input_kind)

        decode_seed = int(proto.seeds.unrelated_decode_base) + idx
        emit({
            "record_type": "phase_start",
            "phase": "unrelated",
            "unrelated_index": idx,
            "input_text_exact": text,
            "input_text_sha256": sha256_text(text),
            "prompt_token_count": len(prompt_ids),
            "prompt_ids": prompt_ids,
            "max_new_tokens": proto.generation.unrelated_max_new_tokens,
            "decode_seed": decode_seed,
            "capture_layer_index": proto.model.capture_layer_index,
            "fresh_cache": True,
            "snn_digest_before": before,
        })
        request = _begin_request(
            proto, phase="unrelated", input_ids=prompt_ids,
            max_new_tokens=proto.generation.unrelated_max_new_tokens,
            decode_seed=decode_seed,
            capture_layer_index=proto.model.capture_layer_index,
        )
        result = _safe_generate(backend, request, on_step=on_step)
        rec = {
            "record_type": "unrelated",
            "phase": "unrelated",
            "unrelated_index": idx,
            "status": result.status,
            "finish_reason": result.finish_reason,
            "error": result.error,
            "prompt_ids": result.prompt_ids,
            "prompt_sha256": sha256_json(result.prompt_ids),
            "output_ids": result.output_ids,
            "output_text": result.output_text,
            "output_sha256": _generation_digest(result),
            "output_length_tokens": len(result.output_ids),
            "output_length_chars": len(result.output_text),
            "fresh_cache": True,
            "snn_input_policy": "real_all_unrelated_forward_steps",
            "snn_step_kinds": step_kinds,
            "snn_time_steps_total": len(step_spikes),
            "snn_spikes_per_forward_step": step_spikes,
            "snn_spikes_total": int(sum(step_spikes)),
            "snn_digest_before": before,
            "snn_digest_after": snn.digest(),
            "stored_hidden_vectors": 0,
            "decode_seed": decode_seed,
        }
        emit(rec)
        records.append(rec)
        if result.status == "failed":
            break
    return records


def _reentry_record_base(proto: Protocol, *, silence_mode: str, event_step: int | None,
                         snn_digest: str) -> dict[str, Any]:
    return {
        "record_type": "reentry",
        "phase": "reentry",
        "runtime_version": RUNTIME_VERSION,
        "silence_mode": silence_mode,
        "internal_event": event_step is not None,
        "event_step": event_step,
        "snn_digest_after_silence": snn_digest,
        "reentry_decode_seed": proto.seeds.later_decode,
        "protocol_sha256": sha256_json(proto.to_dict()),
    }


def _run_reentry(proto: Protocol, backend: BackendLike, maps: SharedMaps, arm: str,
                 silence_mode: str, event_step: int, snn_after_silence: PlasticSNN,
                 emit: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    spec_cfg = ARM_SPECS[arm]
    base = _reentry_record_base(
        proto, silence_mode=silence_mode, event_step=event_step,
        snn_digest=snn_after_silence.digest(),
    )
    trace = snn_after_silence.r_trace.copy()
    trace_sha = sha256_bytes(np.ascontiguousarray(trace, dtype=np.float64).tobytes())
    if not bool(spec_cfg.get("reentry_call", False)):
        raise ProtocolError(
            f"v2 arm {arm} must allow later model calls under the same rule; "
            "cutting first feedback must not forbid speaking"
        )
    base.update({
        "snn_trace_sha256": trace_sha,
        "first_feedback_policy": spec_cfg["first_feedback"],
        "arm_reentry_call_enabled": True,
        "arm_branch_mode": spec_cfg["branch_mode"],
    })

    bos = backend.bos_token_id()
    ident = backend.identity()
    vocab_size = int(ident.get("vocab_size", 0))
    if bos is None or not (0 <= int(bos) < vocab_size):
        base.update({
            "reentry_called": False,
            "status": "blocked_no_confirmed_bos",
            "bos_token_id": bos,
            "branch_mode": "off",
            "branch_meta": {
                **branch_metadata(proto),
                "active": False,
                "mode": "off",
                "reason": "no_confirmed_bos_no_substitution",
                "snn_trace_sha256": trace_sha,
            },
            "start_kind": "blocked_no_bos",
            "start_input_ids": [],
            "prompt_text_inserted": False,
            "fresh_cache": True,
            "output_ids": [],
            "output_text": "",
            "finish_reason": "not_called",
            "error": "tokenizer did not confirm a BOS token id; no other token was substituted",
        })
        emit(base)
        return base

    branch_mode = str(spec_cfg["branch_mode"])
    if branch_mode not in ("normal", "sham", "off"):
        raise ProtocolError(f"invalid branch mode for arm {arm}: {branch_mode}")
    mod_spec = ModulationSpec(mode=branch_mode, snn_trace=trace, maps=maps, branch=proto.branch)
    request = _begin_request(
        proto, phase="reentry", input_ids=[int(bos)],
        max_new_tokens=proto.generation.reentry_max_new_tokens,
        decode_seed=proto.seeds.later_decode,
        capture_layer_index=None,
        modulation=mod_spec,
    )
    emit({
        "record_type": "phase_start",
        "phase": "reentry",
        "runtime_version": RUNTIME_VERSION,
        "silence_mode": silence_mode,
        "arm": arm,
        "first_feedback_policy": spec_cfg["first_feedback"],
        "start_kind": "fresh_bos_only",
        "start_input_ids": [int(bos)],
        "prompt_text_inserted": False,
        "fresh_cache": True,
        "decode_seed": proto.seeds.later_decode,
        "branch_mode": branch_mode,
    })
    result = _safe_generate(backend, request, on_step=None)
    active = branch_mode != "off" and proto.branch.gamma > 0.0
    bmeta = result.branch_meta or modulation_meta(
        mod_spec, protocol=proto, layer_index=proto.model.modulation_layer_index,
        active=active, stats={},
    )
    base.update({
        "reentry_called": True,
        "status": result.status,
        "bos_token_id": int(bos),
        "branch_mode": branch_mode,
        "branch_meta": bmeta,
        "start_kind": "fresh_bos_only",
        "start_input_ids": list(result.prompt_ids),
        "prompt_text_inserted": False,
        "fresh_cache": bool(result.used_fresh_cache),
        "output_ids": list(result.output_ids),
        "output_text": result.output_text,
        "output_sha256": _generation_digest(result),
        "output_length_tokens": len(result.output_ids),
        "output_length_chars": len(result.output_text),
        "finish_reason": result.finish_reason,
        "error": result.error,
    })
    if base["start_input_ids"] != [int(bos)]:
        base["contract_error"] = "reentry start_input_ids was not exactly the confirmed BOS token"
    emit(base)
    return base


def run_arm(proto: Protocol, backend: BackendLike, maps: SharedMaps, *,
            start_text: str, unrelated_texts: list[str], arm: str,
            silence_modes: tuple[str, ...], arm_dir: str | Path,
            probe_config: Any | None = None,
            probe_emit: Callable[[dict[str, Any]], None] | None = None,
            probe_records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if arm not in ARM_SPECS:
        raise ProtocolError(f"unknown arm: {arm}")
    if not unrelated_texts:
        raise ProtocolError("at least one unrelated experience text is required")
    out = Path(arm_dir)
    out.mkdir(parents=True, exist_ok=True)
    writer = TrajectoryWriter(out / "trajectory.jsonl")
    emit = writer.emit
    try:
        emit({
            "record_type": "run_start",
            "runtime_version": RUNTIME_VERSION,
            "arm": arm,
            "protocol_id": proto.protocol_id,
            "protocol_sha256": proto.config_sha256,
            "decode_seeds": asdict(proto.seeds),
            "maps": maps.meta(),
            "branch_meta": branch_metadata(proto),
            "arm_spec": ARM_SPECS[arm],
            "snn_init_digest": PlasticSNN(proto.snn, proto.seeds.snn_init).digest(),
        })

        snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
        first_rec = _run_first_generation(
            proto, backend, maps, snn, start_text,
            first_feedback_policy=ARM_SPECS[arm]["first_feedback"],
            emit=emit,
        )
        unrelated_recs: list[dict[str, Any]] = []
        aborted = first_rec["status"] == "failed"
        if not aborted:
            unrelated_recs = _run_unrelated(proto, backend, maps, snn, unrelated_texts, emit)
            aborted = any(r["status"] == "failed" for r in unrelated_recs)
        # Capture the same post-unrelated state used by the natural silence
        # branches; the optional probe only ever mutates its own copy.
        post_unrelated_state = snn.copy() if (probe_config is not None and not aborted) else None

        silence_summaries: list[dict[str, Any]] = []
        if not aborted:
            for mode in silence_modes:
                mode_snn = snn.copy()
                before = mode_snn.digest()
                emit({
                    "record_type": "phase_start",
                    "phase": "silence",
                    "silence_mode": mode,
                    "steps_budget": proto.snn.max_silence_steps,
                    "noise_sigma": proto.snn.noise_sigma if mode == "background_noise" else 0.0,
                    "noise_seed": proto.seeds.snn_noise if mode == "background_noise" else None,
                    "snn_digest_before": before,
                })
                sil = evolve_silence(mode_snn, mode, proto.seeds.snn_noise)
                emit({
                    "record_type": "silence",
                    "phase": "silence",
                    "silence_mode": mode,
                    "steps_budget": proto.snn.max_silence_steps,
                    "steps_run": sil.steps_run,
                    "internal_event": sil.event,
                    "event_step": sil.event_step,
                    "event_min_spikes": proto.snn.event_min_spikes,
                    "spike_counts": sil.spike_counts,
                    "total_spikes": int(sum(sil.spike_counts)),
                    "noise_sigma": sil.noise_sigma,
                    "noise_seed": proto.seeds.snn_noise if mode == "background_noise" else None,
                    "no_forced_call_at_horizon": True,
                    "snn_digest_before": before,
                    "snn_digest_after": sil.end_digest,
                })
                mode_snn.save_npz(out / f"snn_state_{mode}.npz")

                if sil.event:
                    if sil.event_step is None:
                        raise ProtocolError("internal event missing event_step")
                    reentry_rec = _run_reentry(
                        proto, backend, maps, arm, mode, int(sil.event_step), mode_snn, emit
                    )
                else:
                    reentry_rec = _reentry_record_base(
                        proto, silence_mode=mode, event_step=None, snn_digest=sil.end_digest
                    )
                    reentry_rec.update({
                        "reentry_called": False,
                        "status": "not_called_no_internal_event",
                        "first_feedback_policy": ARM_SPECS[arm]["first_feedback"],
                        "arm_reentry_call_enabled": True,
                        "arm_branch_mode": ARM_SPECS[arm]["branch_mode"],
                        "branch_mode": "off",
                        "branch_meta": {
                            **branch_metadata(proto),
                            "active": False,
                            "mode": "off",
                            "reason": "no_internal_event_no_reentry_call",
                        },
                        "snn_trace_sha256": None,
                        "start_kind": None,
                        "start_input_ids": [],
                        "prompt_text_inserted": False,
                        "fresh_cache": True,
                        "output_ids": [],
                        "output_text": "",
                        "finish_reason": "not_called",
                        "error": "",
                    })
                    emit(reentry_rec)
                silence_summaries.append({
                    "silence_mode": mode,
                    "steps_run": sil.steps_run,
                    "internal_event": sil.event,
                    "event_step": sil.event_step,
                    "total_spikes": int(sum(sil.spike_counts)),
                    "snn_digest_after": sil.end_digest,
                    "reentry_status": reentry_rec["status"],
                    "reentry_called": bool(reentry_rec["reentry_called"]),
                    "reentry_output_length_tokens": len(reentry_rec.get("output_ids", [])),
                    "reentry_output_sha256": reentry_rec.get("output_sha256"),
                })

        summary = {
            "arm": arm,
            "runtime_version": RUNTIME_VERSION,
            "arm_spec": ARM_SPECS[arm],
            "first_feedback_policy": ARM_SPECS[arm]["first_feedback"],
            "protocol_id": proto.protocol_id,
            "protocol_sha256": proto.config_sha256,
            "maps": maps.meta(),
            "branch_meta": branch_metadata(proto),
            "first_generation": {
                "status": first_rec["status"],
                "output_ids_sha256": sha256_json(first_rec["output_ids"]),
                "output_sha256": first_rec["output_sha256"],
                "output_length_tokens": first_rec["output_length_tokens"],
                "nonempty_text": bool(first_rec["output_text"].strip()),
                "finish_reason": first_rec["finish_reason"],
                "error": first_rec["error"],
                "first_feedback_policy": first_rec["first_feedback_policy"],
                "first_feedback_scene_steps": first_rec["first_feedback_scene_steps"],
                "first_feedback_self_steps": first_rec["first_feedback_self_steps"],
                "snn_time_steps_total": first_rec["snn_time_steps_total"],
                "snn_spikes_total": first_rec["snn_spikes_total"],
                "self_feedback_snn_spikes_total": first_rec["self_feedback_snn_spikes_total"],
                "self_feedback_real_input_l2_sum": first_rec["self_feedback_real_input_l2_sum"],
                "self_feedback_applied_input_l2_sum": first_rec["self_feedback_applied_input_l2_sum"],
                "last_generated_token_entered_next_forward": first_rec["last_generated_token_entered_next_forward"],
                "token_feedback_alignment": first_rec["token_feedback_alignment"],
                "snn_digest_after": first_rec["snn_digest_after"],
            },
            "unrelated": [
                {
                    "unrelated_index": r["unrelated_index"],
                    "status": r["status"],
                    "output_sha256": r["output_sha256"],
                    "output_length_tokens": r["output_length_tokens"],
                    "finish_reason": r["finish_reason"],
                    "error": r["error"],
                    "snn_time_steps_total": r["snn_time_steps_total"],
                    "snn_spikes_total": r["snn_spikes_total"],
                    "snn_digest_after": r["snn_digest_after"],
                }
                for r in unrelated_recs
            ],
            "silences": silence_summaries,
            "aborted": bool(aborted),
            "full_denominators": {
                "arms_declared": 1,
                "first_generation_attempts": 1,
                "first_generation_statuses": {first_rec["status"]: 1},
                "unrelated_attempts": len(unrelated_recs),
                "unrelated_statuses": {
                    s: sum(1 for r in unrelated_recs if r["status"] == s)
                    for s in sorted({r["status"] for r in unrelated_recs})
                },
                "silence_conditions_run": len(silence_summaries),
                "reentry_records": len(silence_summaries),
                "reentry_called_total": int(sum(1 for s in silence_summaries if s["reentry_called"])),
                "reentry_statuses": {
                    s: sum(1 for x in silence_summaries if x["reentry_status"] == s)
                    for s in sorted({x["reentry_status"] for x in silence_summaries})
                },
                "model_calls_total": (
                    1 + len(unrelated_recs) +
                    sum(1 for s in silence_summaries if s["reentry_called"])
                ),
            },
            "observation_scoring_feedback": False,
        }
        _write_json(out / "summary.json", summary)
        if probe_config is not None:
            if probe_emit is None:
                raise ProtocolError("probe_emit callback is required when probe_config is enabled")
            from .probe import run_content_probe

            probe_rec = run_content_probe(
                proto, backend, maps, arm,
                probe_config=probe_config,
                snn_after_unrelated=post_unrelated_state,
                first_record=first_rec,
                unrelated_records=unrelated_recs,
                aborted=bool(aborted),
                emit=probe_emit,
            )
            if probe_records is not None:
                probe_records.append(probe_rec)
        return summary
    finally:
        writer.close()


def run_experiment(proto: Protocol, backend: BackendLike, *,
                   start_text: str, unrelated_texts: list[str],
                   out_dir: str | Path, arms: tuple[str, ...] | None = None,
                   silence_modes: tuple[str, ...] | None = None,
                   probe_config: Any | None = None) -> dict[str, Any]:
    if probe_config is not None:
        from .probe import validate_probe_config
        validate_probe_config(probe_config, proto)
    out = Path(out_dir)
    if out.exists():
        unexpected = [p for p in out.iterdir() if p.name != "_hf_home"]
        if unexpected:
            raise ProtocolError(f"output directory already exists and is non-empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    arms = tuple(ARM_SPECS.keys()) if arms is None else tuple(arms)
    if not arms or any(a not in ARMS for a in arms) or len(set(arms)) != len(arms):
        raise ProtocolError("invalid arm selection")
    silence_modes = tuple(SILENCE_MODES) if silence_modes is None else tuple(silence_modes)
    if any(m not in SILENCE_MODES for m in silence_modes):
        raise ProtocolError("invalid silence mode selection")
    if not unrelated_texts:
        raise ProtocolError("at least one unrelated experience text is required")

    # Empty starting input is rejected before any model call or text injection.
    if not start_text:
        raise EmptyStartInputError("start text is empty; no text or special token was inserted")
    for idx, text in enumerate(unrelated_texts):
        if not text:
            raise EmptyStartInputError(f"unrelated text #{idx} is empty; no text was inserted")

    ident = backend.identity()
    if ident.get("backend_class") != "FormalBackend":
        # run_experiment itself accepts fixture backends for interface tests only;
        # the formal CLI constructs FormalBackend exclusively and never reaches here with a fixture.
        pass
    hidden_dim = int(ident["hidden_size"])
    maps = build_shared_maps(
        hidden_dim=hidden_dim, seeds=proto.seeds, snn=proto.snn, branch=proto.branch
    )
    manifest = {
        "record_type": "manifest",
        "runtime_version": RUNTIME_VERSION,
        "protocol_id": proto.protocol_id,
        "protocol_version": proto.version,
        "protocol_status": proto.status,
        "protocol_sha256": proto.config_sha256,
        "protocol": proto.to_dict(),
        "maps": maps.meta(),
        "branch_meta": branch_metadata(proto),
        "backend_identity": ident,
        "arms": list(arms),
        "arm_specs": {a: ARM_SPECS[a] for a in arms},
        "silence_modes": list(silence_modes),
        "start_text_sha256": sha256_text(start_text),
        "unrelated_text_sha256": [sha256_text(t) for t in unrelated_texts],
        "real_model_executed": ident.get("backend_class") == "FormalBackend",
        "no_fallback_backend": True,
        "observation_scoring_feedback": False,
        "notes": [
            "All raw records are append-only; running code never reads logs.",
            "No hidden-state vectors from generated content are stored; SNN state files contain only shared SNN arrays.",
            "v2 counterfactual cuts first self-generated feedback into the SNN, not later model calls; every arm may call under the same rule.",
            "Step 0 is the shared scene prefill; step >=1 is generated-token feedback; a length-truncated last token is never counted as collected.",
            "Real formal model run is not performed by unit tests and is not implied by this manifest.",
        ],
    }
    _write_json(out / "manifest.json", manifest)

    probe_writer: TrajectoryWriter | None = None
    probe_emit: Callable[[dict[str, Any]], None] | None = None
    probe_records: list[dict[str, Any]] = []
    probe_dir: Path | None = None
    if probe_config is not None:
        from .probe import build_probe_manifest

        probe_dir = out / "probe"
        probe_dir.mkdir(parents=True, exist_ok=True)
        if any(probe_dir.iterdir()):
            raise ProtocolError(f"probe output directory already exists and is non-empty: {probe_dir}")
        probe_writer = TrajectoryWriter(probe_dir / "probe.jsonl")
        probe_emit = probe_writer.emit
        _write_json(probe_dir / "manifest.json",
                    build_probe_manifest(proto, maps, backend, probe_config, arms))

    try:
        arm_summaries: dict[str, Any] = {}
        for arm in arms:
            arm_summaries[arm] = run_arm(
                proto, backend, maps,
                start_text=start_text,
                unrelated_texts=unrelated_texts,
                arm=arm,
                silence_modes=silence_modes,
                arm_dir=out / "arms" / arm,
                probe_config=probe_config,
                probe_emit=probe_emit,
                probe_records=probe_records if probe_config is not None else None,
            )
        index = {
            "record_type": "run_index",
            "runtime_version": RUNTIME_VERSION,
            "protocol_id": proto.protocol_id,
            "protocol_sha256": proto.config_sha256,
            "arms": list(arms),
            "silence_modes": list(silence_modes),
            "arm_directories": {a: f"arms/{a}" for a in arms},
            "arm_summaries": arm_summaries,
            "observation_scoring_feedback": False,
        }
        _write_json(out / "index.json", index)
        if probe_config is not None:
            from .probe import build_probe_summary

            if probe_dir is None:
                raise ProtocolError("probe output directory was not initialized")
            _write_json(probe_dir / "summary.json",
                        build_probe_summary(proto, probe_config, probe_records, arms))
        return index
    finally:
        if probe_writer is not None:
            probe_writer.close()
