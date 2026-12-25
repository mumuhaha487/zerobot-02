"""Default-off external content probe on a copy of post-unrelated SNN state.

This is NOT part of the natural autonomous loop.  It is an explicit external
opportunity: copy the post-unrelated SNN state, evolve it for a fixed number of
unobserved steps with no early stop, then make one fresh BOS-only call using the
SNN trace at that probe time.  Nothing is written back to the natural trajectory
or SNN; the probe has its own records and denominators.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .branch import ModulationSpec, modulation_meta
from .mapping import branch_metadata
from .protocol import Protocol, ProtocolError, RUNTIME_VERSION, sha256_bytes
from .snn import PlasticSNN


PROBE_ID = "ZeroBot02_ExternalContentProbe_Minimal_v1"
PROBE_VERSION = "1.0.0"
PROBE_RUNTIME_VERSION = "content-probe-v1"
PROBE_SILENCE_MODE = "silent_exact_fixed_steps"
PROBE_TRACE_SOURCE = "current_probe_snn_r_trace_after_fixed_steps"
PROBE_TRIGGER = "fixed_external_probe_time_after_fixed_silence_not_internal_event"
PROBE_KIND = "external_detection_call_not_autonomous_activity"
DEFAULT_PROBE_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "content_probe_v1.json"
MEASURED_INTERVENTION_STATUSES = (
    "effective_change",
    "theoretical_zero",
    "nonzero_but_rounded_to_zero",
)
NON_MEASUREMENT_INTERVENTION_STATUSES = (
    "off",
    "not_executed",
)


@dataclass(frozen=True)
class ProbeConfig:
    probe_id: str
    version: str
    status: str
    default_enabled: bool
    silence_steps: int
    silence_mode: str
    decode_seed: int
    max_new_tokens_source: str = "protocol.generation.reentry_max_new_tokens"
    start_kind: str = "fresh_bos_only"
    fresh_cache: bool = True
    probe_kind: str = PROBE_KIND
    config_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_probe_config(cfg: ProbeConfig, proto: Protocol | None = None) -> None:
    if not isinstance(cfg, ProbeConfig):
        raise ProtocolError("probe_config must be a ProbeConfig")
    if cfg.probe_id != PROBE_ID:
        raise ProtocolError(f"unexpected probe_id: {cfg.probe_id}")
    if cfg.version != PROBE_VERSION:
        raise ProtocolError(f"unexpected probe version: {cfg.version}")
    if cfg.default_enabled is not False:
        raise ProtocolError("content probe must be default-off; use explicit opt-in")
    if not isinstance(cfg.silence_steps, int) or cfg.silence_steps < 1:
        raise ProtocolError("probe silence_steps must be a positive integer")
    if cfg.silence_mode != PROBE_SILENCE_MODE:
        raise ProtocolError(f"probe silence_mode must be {PROBE_SILENCE_MODE}")
    if not isinstance(cfg.decode_seed, int) or cfg.decode_seed <= 0:
        raise ProtocolError("probe decode_seed must be a positive integer")
    if cfg.start_kind != "fresh_bos_only" or cfg.fresh_cache is not True:
        raise ProtocolError("probe must use fresh_bos_only with fresh_cache=True")
    if cfg.probe_kind != PROBE_KIND:
        raise ProtocolError(f"probe_kind must be {PROBE_KIND}")
    if proto is not None:
        natural_seeds = set(int(v) for v in vars(proto.seeds).values())
        if int(cfg.decode_seed) in natural_seeds:
            raise ProtocolError("probe decode_seed must be distinct from all natural phase seeds")


def load_probe_config(path: str | Path | None = None) -> ProbeConfig:
    p = Path(path) if path is not None else DEFAULT_PROBE_CONFIG_PATH
    if not p.is_file():
        raise ProtocolError(f"probe config file missing: {p}")
    raw = p.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    cfg = ProbeConfig(
        probe_id=str(data["probe_id"]),
        version=str(data["version"]),
        status=str(data["status"]),
        default_enabled=bool(data["default_enabled"]),
        silence_steps=int(data["silence_steps"]),
        silence_mode=str(data["silence_mode"]),
        decode_seed=int(data["decode_seed"]),
        max_new_tokens_source=str(data.get("max_new_tokens_source", "protocol.generation.reentry_max_new_tokens")),
        start_kind=str(data.get("start_kind", "fresh_bos_only")),
        fresh_cache=bool(data.get("fresh_cache", True)),
        probe_kind=str(data.get("probe_kind", PROBE_KIND)),
        config_sha256=sha256_bytes(raw),
    )
    validate_probe_config(cfg)
    return cfg


def evolve_fixed_silence(snn: PlasticSNN, steps: int) -> dict[str, Any]:
    """Evolve zero-input/zero-noise for exactly `steps`; never stop early."""
    if not isinstance(steps, int) or steps < 1:
        raise ProtocolError("fixed probe silence steps must be a positive integer")
    counts: list[int] = []
    event_steps: list[int] = []
    first_event_step: int | None = None
    for step in range(1, steps + 1):
        res = snn.step(u=None, noise=None, plastic=True)
        counts.append(int(res.spike_count))
        if res.event:
            event_steps.append(step)
            if first_event_step is None:
                first_event_step = step
    return {
        "steps_run": len(counts),
        "spike_counts": counts,
        "total_spikes": int(sum(counts)),
        "event_min_spikes": int(snn.cfg.event_min_spikes),
        "event_steps": event_steps,
        "first_event_step": first_event_step,
        "truncated_early": False,
        "end_digest": snn.digest(),
    }


def _trace_sha(trace: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(trace, dtype=np.float64).tobytes())


def classify_probe_intervention(record: dict[str, Any]) -> dict[str, Any]:
    """Classify one probe record's effective intervention without assuming active=delivered."""
    status = record.get("probe_status")
    base = {
        "category": "unmeasured",
        "reason": "",
        "measurement_available": False,
        "effective_changed_calls": None,
        "first_call_effective_changed": None,
        "max_effective_delta_norm": None,
    }
    if status == "not_run_arm_aborted":
        base.update({"category": "not_run_arm_aborted", "reason": "arm_aborted_no_probe"})
        return base
    if not record.get("external_probe_called"):
        if status == "blocked_no_confirmed_bos":
            base.update({"category": "blocked_no_confirmed_bos", "reason": "no_confirmed_bos_no_call"})
        else:
            base.update({"category": "not_called", "reason": str(status)})
        return base
    if status == "failed":
        base.update({"category": "unmeasured", "reason": "probe_call_failed"})
        return base
    bmeta = record.get("branch_meta") or {}
    stats = bmeta.get("stats") or {}
    istatus = stats.get("intervention_status")
    if istatus in NON_MEASUREMENT_INTERVENTION_STATUSES:
        return {
            "category": istatus,
            "reason": str(stats.get("intervention_reason", "")),
            "measurement_available": False,
            "effective_changed_calls": None,
            "first_call_effective_changed": None,
            "max_effective_delta_norm": None,
        }
    if stats.get("measurement_available") is True and istatus in MEASURED_INTERVENTION_STATUSES:
        first = stats.get("first_call")
        first_changed = first.get("effective_changed") if isinstance(first, dict) else None
        return {
            "category": istatus,
            "reason": str(stats.get("intervention_reason", "")),
            "measurement_available": True,
            "effective_changed_calls": stats.get("effective_changed_calls"),
            "first_call_effective_changed": first_changed,
            "max_effective_delta_norm": stats.get("max_effective_delta_norm"),
        }
    base.update({
        "category": "unmeasured",
        "reason": str(stats.get("intervention_reason") or "backend_did_not_report_hook_measurement"),
    })
    return base


def _probe_branch_meta(proto: Protocol, *, mode: str, trace_sha: str | None, active: bool,
                       reason: str | None = None, stats: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = branch_metadata(proto)
    meta.update({
        "active": bool(active),
        "mode": mode if active else "off",
        "u_in_sha256": None,
        "u_out_sha256": None,
        "snn_trace_sha256": trace_sha,
        "stats": stats or {},
    })
    if reason is not None:
        meta["reason"] = reason
    return meta


def _record_base(proto: Protocol, arm: str, arm_spec: dict[str, Any], cfg: ProbeConfig,
                 first_record: dict[str, Any] | None, unrelated_records: list[dict[str, Any]] | None) -> dict[str, Any]:
    first = first_record or {}
    unrel = unrelated_records or []
    return {
        "record_type": "external_content_probe",
        "phase": "content_probe",
        "probe_runtime_version": PROBE_RUNTIME_VERSION,
        "probe_id": cfg.probe_id,
        "probe_config_sha256": cfg.config_sha256,
        "probe_kind": PROBE_KIND,
        "probe_trigger": PROBE_TRIGGER,
        "external_probe": True,
        "autonomous_activity": False,
        "counts_as_natural_reentry": False,
        "writes_back_to_snn": False,
        "changes_natural_trajectory": False,
        "arm": arm,
        "first_feedback_policy": arm_spec["first_feedback"],
        "arm_branch_mode": arm_spec["branch_mode"],
        "protocol_sha256": proto.config_sha256,
        "probe_silence_mode": cfg.silence_mode,
        "probe_fixed_silence_steps": int(cfg.silence_steps),
        "probe_decode_seed": int(cfg.decode_seed),
        "probe_max_new_tokens": int(proto.generation.reentry_max_new_tokens),
        "probe_trace_source": PROBE_TRACE_SOURCE,
        "probe_uses_original_event_step": False,
        "probe_truncated_early": False,
        "first_generation_status": first.get("status"),
        "first_generation_finish_reason": first.get("finish_reason"),
        "first_generation_output_length_tokens": first.get("output_length_tokens"),
        "first_generation_direct_end": bool(first.get("status") == "called_direct_end"),
        "prefix_first_output_sha256": first.get("output_sha256"),
        "prefix_unrelated_output_sha256": [r.get("output_sha256") for r in unrel],
    }


def _not_run_record(proto: Protocol, arm: str, arm_spec: dict[str, Any], cfg: ProbeConfig,
                    first_record: dict[str, Any] | None,
                    unrelated_records: list[dict[str, Any]] | None) -> dict[str, Any]:
    rec = _record_base(proto, arm, arm_spec, cfg, first_record, unrelated_records)
    rec.update({
        "probe_attempted": False,
        "external_probe_attempted": False,
        "probe_called": False,
        "external_probe_called": False,
        "status": "not_run_arm_aborted",
        "probe_status": "not_run_arm_aborted",
        "bos_token_id": None,
        "branch_mode": "off",
        "branch_meta": _probe_branch_meta(
            proto, mode="off", trace_sha=None, active=False, reason="arm_aborted_no_probe",
            stats={
                "intervention_status": "not_executed",
                "intervention_reason": "arm_aborted_no_probe",
                "measurement_available": False,
                "hook_calls": 0,
            },
        ),
        "start_kind": None,
        "start_input_ids": [],
        "prompt_text_inserted": False,
        "fresh_cache": True,
        "output_ids": [],
        "output_text": "",
        "output_sha256": None,
        "output_length_tokens": 0,
        "output_length_chars": 0,
        "finish_reason": "not_called",
        "error": "",
        "probe_steps_run": 0,
        "probe_spike_counts": [],
        "probe_total_spikes": 0,
        "probe_event_min_spikes": int(proto.snn.event_min_spikes),
        "probe_event_steps": [],
        "probe_first_event_step": None,
        "snn_digest_after_unrelated": None,
        "snn_digest_after_probe_evolution": None,
        "probe_base_trace_sha256": None,
        "probe_trace_sha256": None,
        "probe_trace_changed_from_base": False,
    })
    return rec


def run_content_probe(
    proto: Protocol,
    backend: Any,
    maps: Any,
    arm: str,
    *,
    probe_config: ProbeConfig,
    snn_after_unrelated: PlasticSNN | None,
    first_record: dict[str, Any] | None,
    unrelated_records: list[dict[str, Any]] | None,
    aborted: bool,
    emit: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """Run the one external probe call on a copy; emit and return its record."""
    validate_probe_config(probe_config, proto)
    # Imported lazily to reuse existing small runtime helpers without a cycle.
    from .runtime import ARM_SPECS, _begin_request, _generation_digest, _safe_generate

    if arm not in ARM_SPECS:
        raise ProtocolError(f"unknown arm for content probe: {arm}")
    arm_spec = ARM_SPECS[arm]
    if aborted or snn_after_unrelated is None:
        rec = _not_run_record(proto, arm, arm_spec, probe_config, first_record, unrelated_records)
        emit(rec)
        return rec

    base_digest = snn_after_unrelated.digest()
    base_trace = snn_after_unrelated.r_trace.copy()
    base_trace_sha = _trace_sha(base_trace)
    probe_snn = snn_after_unrelated.copy()
    evol = evolve_fixed_silence(probe_snn, int(probe_config.silence_steps))
    current_trace = probe_snn.r_trace.copy()
    trace_sha = _trace_sha(current_trace)

    rec = _record_base(proto, arm, arm_spec, probe_config, first_record, unrelated_records)
    rec.update({
        "probe_attempted": True,
        "external_probe_attempted": True,
        "probe_steps_run": int(evol["steps_run"]),
        "probe_spike_counts": evol["spike_counts"],
        "probe_total_spikes": int(evol["total_spikes"]),
        "probe_event_min_spikes": int(evol["event_min_spikes"]),
        "probe_event_steps": evol["event_steps"],
        "probe_first_event_step": evol["first_event_step"],
        "probe_truncated_early": False,
        "snn_digest_after_unrelated": base_digest,
        "snn_digest_after_probe_evolution": evol["end_digest"],
        "probe_base_trace_sha256": base_trace_sha,
        "probe_trace_sha256": trace_sha,
        "probe_trace_changed_from_base": bool(trace_sha != base_trace_sha),
    })

    bos = backend.bos_token_id()
    ident = backend.identity()
    vocab_size = int(ident.get("vocab_size", 0))
    if bos is None or not (0 <= int(bos) < vocab_size):
        rec.update({
            "probe_called": False,
            "external_probe_called": False,
            "status": "blocked_no_confirmed_bos",
            "probe_status": "blocked_no_confirmed_bos",
            "bos_token_id": bos,
            "branch_mode": "off",
            "branch_meta": _probe_branch_meta(
                proto, mode="off", trace_sha=trace_sha, active=False,
                reason="no_confirmed_bos_no_substitution",
                stats={
                    "intervention_status": "not_executed",
                    "intervention_reason": "blocked_no_confirmed_bos_no_call",
                    "measurement_available": False,
                    "hook_calls": 0,
                },
            ),
            "start_kind": "blocked_no_bos",
            "start_input_ids": [],
            "prompt_text_inserted": False,
            "fresh_cache": True,
            "output_ids": [],
            "output_text": "",
            "output_sha256": None,
            "output_length_tokens": 0,
            "output_length_chars": 0,
            "finish_reason": "not_called",
            "error": "tokenizer did not confirm a BOS token id; no other token was substituted",
        })
        emit(rec)
        return rec

    branch_mode = str(arm_spec["branch_mode"])
    if branch_mode not in ("normal", "sham", "off"):
        raise ProtocolError(f"invalid branch mode for arm {arm}: {branch_mode}")
    mod_spec = ModulationSpec(mode=branch_mode, snn_trace=current_trace, maps=maps, branch=proto.branch)
    request = _begin_request(
        proto, phase="content_probe", input_ids=[int(bos)],
        max_new_tokens=proto.generation.reentry_max_new_tokens,
        decode_seed=probe_config.decode_seed,
        capture_layer_index=None,
        modulation=mod_spec,
    )
    result = _safe_generate(backend, request, on_step=None)
    active = branch_mode != "off" and proto.branch.gamma > 0.0
    if result.branch_meta:
        bmeta = result.branch_meta
    else:
        fallback_stats: dict[str, Any] = {}
        if result.status == "failed":
            fallback_stats = {
                "intervention_status": "unmeasured",
                "intervention_reason": "probe_call_failed",
                "measurement_available": False,
                "hook_calls": 0,
            }
        bmeta = modulation_meta(
            mod_spec, protocol=proto, layer_index=proto.model.modulation_layer_index,
            active=active, stats=fallback_stats,
        )
    rec.update({
        "probe_called": True,
        "external_probe_called": True,
        "status": result.status,
        "probe_status": result.status,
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
    if rec["start_input_ids"] != [int(bos)]:
        rec["contract_error"] = "probe start_input_ids was not exactly the confirmed BOS token"
    emit(rec)
    return rec


def build_probe_manifest(proto: Protocol, maps: Any, backend: Any,
                         probe_config: ProbeConfig, arms: tuple[str, ...] | list[str]) -> dict[str, Any]:
    from .runtime import ARM_SPECS

    ident = backend.identity()
    return {
        "record_type": "probe_manifest",
        "probe_runtime_version": PROBE_RUNTIME_VERSION,
        "probe_id": probe_config.probe_id,
        "probe_config": probe_config.to_dict(),
        "probe_config_sha256": probe_config.config_sha256,
        "probe_enabled_by_default": False,
        "probe_opt_in_cli_flag": "--content-probe",
        "external_probe_only": True,
        "autonomous_activity": False,
        "counts_as_natural_reentry": False,
        "probe_kind": PROBE_KIND,
        "probe_trigger": PROBE_TRIGGER,
        "probe_trace_source": PROBE_TRACE_SOURCE,
        "probe_silence_mode": probe_config.silence_mode,
        "probe_fixed_silence_steps": int(probe_config.silence_steps),
        "probe_decode_seed": int(probe_config.decode_seed),
        "start_kind": "fresh_bos_only",
        "fresh_cache": True,
        "prompt_text_inserted": False,
        "no_prompt_text_or_template": True,
        "no_preset_topic_or_scoring": True,
        "no_memory_retrieval": True,
        "natural_runtime_version": RUNTIME_VERSION,
        "protocol_id": proto.protocol_id,
        "protocol_sha256": proto.config_sha256,
        "maps": maps.meta(),
        "branch_meta": branch_metadata(proto),
        "backend_identity": ident,
        "arms": list(arms),
        "arm_specs": {a: ARM_SPECS[a] for a in arms},
        "real_model_executed": ident.get("backend_class") == "FormalBackend",
        "no_fallback_backend": True,
        "observation_scoring_feedback": False,
        "notes": [
            "Default-off external probe; natural mode does not enable it unless explicitly requested.",
            "Probe evolves a copy of post-unrelated SNN state for the fixed silence_steps with no early stop.",
            "Probe modulation uses current probe-time r_trace, not a natural early event-step snapshot.",
            "Probe records and denominators are separate from natural trajectory/summary; no writeback.",
            "Probe calls are external detection opportunities, not autonomous activity or natural reentry.",
            "Raw probe outputs are preserved without semantic scoring or self-evaluation.",
        ],
    }


def build_probe_summary(proto: Protocol, probe_config: ProbeConfig,
                        records: list[dict[str, Any]], arms: tuple[str, ...] | list[str]) -> dict[str, Any]:
    statuses: dict[str, int] = {}
    for r in records:
        s = str(r.get("probe_status"))
        statuses[s] = statuses.get(s, 0) + 1
    called = [r for r in records if r.get("external_probe_called")]
    blocked = [r for r in records if r.get("probe_status") == "blocked_no_confirmed_bos"]
    skipped = [r for r in records if r.get("probe_status") == "not_run_arm_aborted"]

    classifications: dict[str, dict[str, Any]] = {}
    record_status_counts: dict[str, int] = {}
    unmeasured_reasons: dict[str, int] = {}
    measured_effective_change = 0
    measured_no_effective_change = 0
    off_records = 0
    not_executed_records = 0
    unmeasured_called = 0
    measured_changed_hook_calls = 0
    first_true = 0
    first_false = 0
    first_none = 0
    measured_max_effective_delta_norm: float | None = None
    for r in records:
        arm = str(r.get("arm"))
        c = classify_probe_intervention(r)
        classifications[arm] = c
        cat = str(c["category"])
        record_status_counts[cat] = int(record_status_counts.get(cat, 0)) + 1
        if cat == "unmeasured":
            unmeasured_called += 1
            reason = str(c["reason"])
            unmeasured_reasons[reason] = int(unmeasured_reasons.get(reason, 0)) + 1
        elif cat == "effective_change":
            measured_effective_change += 1
        elif cat == "off":
            off_records += 1
        elif cat == "not_executed":
            not_executed_records += 1
        elif cat in ("theoretical_zero", "nonzero_but_rounded_to_zero"):
            measured_no_effective_change += 1
        if c["measurement_available"]:
            eh = c.get("effective_changed_calls")
            if isinstance(eh, int):
                measured_changed_hook_calls += eh
            fc = c.get("first_call_effective_changed")
            if fc is True:
                first_true += 1
            elif fc is False:
                first_false += 1
            else:
                first_none += 1
            me = c.get("max_effective_delta_norm")
            if isinstance(me, (int, float)):
                measured_max_effective_delta_norm = (
                    float(me) if measured_max_effective_delta_norm is None
                    else max(measured_max_effective_delta_norm, float(me))
                )

    arm_summaries: dict[str, Any] = {}
    for r in records:
        arm = str(r.get("arm"))
        c = classifications[arm]
        arm_summaries[arm] = {
            "probe_status": r.get("probe_status"),
            "external_probe_attempted": bool(r.get("external_probe_attempted")),
            "external_probe_called": bool(r.get("external_probe_called")),
            "probe_steps_run": r.get("probe_steps_run"),
            "probe_total_spikes": r.get("probe_total_spikes"),
            "probe_first_event_step": r.get("probe_first_event_step"),
            "probe_trace_sha256": r.get("probe_trace_sha256"),
            "branch_mode": r.get("branch_mode"),
            "probe_decode_seed": r.get("probe_decode_seed"),
            "start_input_ids": r.get("start_input_ids"),
            "output_ids": r.get("output_ids"),
            "output_text": r.get("output_text"),
            "output_sha256": r.get("output_sha256"),
            "output_length_tokens": r.get("output_length_tokens"),
            "finish_reason": r.get("finish_reason"),
            "error": r.get("error"),
            "first_generation_status": r.get("first_generation_status"),
            "first_generation_direct_end": r.get("first_generation_direct_end"),
            "intervention_status": c["category"],
            "intervention_reason": c["reason"],
        }
    return {
        "record_type": "probe_summary",
        "probe_runtime_version": PROBE_RUNTIME_VERSION,
        "probe_id": probe_config.probe_id,
        "probe_config": probe_config.to_dict(),
        "probe_config_sha256": probe_config.config_sha256,
        "probe_enabled_by_default": False,
        "external_probe_only": True,
        "autonomous_activity": False,
        "counts_as_natural_reentry": False,
        "probe_kind": PROBE_KIND,
        "probe_trigger": PROBE_TRIGGER,
        "probe_trace_source": PROBE_TRACE_SOURCE,
        "probe_silence_mode": probe_config.silence_mode,
        "probe_fixed_silence_steps": int(probe_config.silence_steps),
        "probe_decode_seed": int(probe_config.decode_seed),
        "protocol_id": proto.protocol_id,
        "protocol_sha256": proto.config_sha256,
        "arms": list(arms),
        "arm_summaries": arm_summaries,
        "effective_intervention": {
            "measurement_note": (
                "Only measurement_available=true records count as measured; off and not_executed are "
                "separate non-measurement categories excluded from measured change/no-change, measured "
                "first-call and measured-max denominators/values; fixture/failed calls are unmeasured, "
                "not zero impact; blocked/aborted calls were not made; hook active does not imply the "
                "perturbation survived fp16/bf16 conversion or addition."
            ),
            "probe_records_total": len(records),
            "probe_calls_total": len(called),
            "record_status_counts": {k: record_status_counts[k] for k in sorted(record_status_counts)},
            "measured_effective_change_records": measured_effective_change,
            "measured_no_effective_change_records": measured_no_effective_change,
            "measured_effective_changed_hook_calls_total": measured_changed_hook_calls,
            "measured_first_call_effective_changed": {
                "true": first_true,
                "false": first_false,
                "not_applicable_or_unknown": first_none,
            },
            "measured_max_effective_delta_norm": measured_max_effective_delta_norm,
            "off_records": off_records,
            "not_executed_records": not_executed_records,
            "unmeasured_called_records": unmeasured_called,
            "unmeasured_reasons": {k: unmeasured_reasons[k] for k in sorted(unmeasured_reasons)},
            "blocked_no_confirmed_bos_records": len(blocked),
            "not_run_arm_aborted_records": len(skipped),
        },
        "full_denominators": {
            "arms_declared": len(arms),
            "probe_records_total": len(records),
            "external_probe_attempted_total": int(sum(1 for r in records if r.get("external_probe_attempted"))),
            "external_probe_called_total": len(called),
            "external_probe_blocked_bos_total": len(blocked),
            "external_probe_skipped_aborted_total": len(skipped),
            "external_probe_statuses": {s: statuses[s] for s in sorted(statuses)},
            "autonomous_activity_count": int(sum(1 for r in records if r.get("autonomous_activity") is True)),
        },
        "natural_branch_denominators_not_merged": True,
        "observation_scoring_feedback": False,
    }
