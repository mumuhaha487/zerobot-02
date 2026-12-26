"""Executable fail-closed release & adversarial gate suite (Section 7: 甲/乙/丙/丁/戊).

Wired directly into active entrypoints (`cli.py`, `run_web14_yi9b.py`, `server.py`).
Fail-closed invariants (r8):
- ZERO hardcoded passing booleans (`complete_denominators`, `unverified_claims`, `dropped_state_on_restart`).
- ZERO fallback aliases for `free_engine.make_free_config` canonical `*_seed_init` keys.
- ZERO expected-filled-into-actual identity substitutions; `active_adapters` MUST be exact `["v18"]`.
- Cross-DB consistency between `internet.sqlite3` and `subject/free_life.sqlite3` (row existence,
  `consumed_by_subject=1` backed by `external_events` with `consumed_tokens > 0`, `text_sha256`,
  and `utterances` vs `model_outputs` lossless text/token checks catching same-length edits).
- Actual PCG64 RNG state validation (rejects empty `{}` / malformed blobs; exact seed check at step 0).
- Strict stop-cause proof: `native_eos` requires actual `matched_stop_token_id` +
  `stop_source == "tokenizer_eos_token_id"` + `forced_stop is False` + membership in stop snapshot.
- `last_verified_lm_ok_utc` is strictly `None` when zero verified calls exist.
- `target_mode="research_closeout"` permits an honest zero-positive no-model engineering closeout
  ONLY when DB/state integrity is intact; `real_machine_release_allowed` remains strictly `False`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
for _p in (str(HERE), str(R14_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from independent_baseline_yi9b_v18 import (  # type: ignore
    BASELINE_GAPS,
    BASELINE_ID,
    BASELINE_SHA256,
    verify_assets_against_independent_baseline,
    verify_manifest_against_independent_baseline,
)
from internet_store import summarize_subject_queue_counts  # type: ignore
from yi9b_guard import (  # type: ignore
    ALLOWED_REPO_ID,
    ALLOWED_REVISION,
    DisallowedBackboneError,
    LOAD_ATTESTATION_SCHEMA_LEGACY_V1,
    LOAD_ATTESTATION_SCHEMA_V2,
    RUN_GENESIS_SCHEMA_V2,
    compute_invariant_runtime_proof_sha256,
    compute_load_attestation_sha256,
    require_adapter_for_formal,
    verify_loaded_runtime_object,
    verify_run_genesis_chain,
    verify_yi9b_base_dir,
)

REQUIRED_STOP_CAUSES = frozenset({
    "native_eos",
    "stop_unverified",
    "stop_string_hit",
    "forced_stop",
    "length",
    "machine_wall_limit",
    "disconnect",
    "abort",
    "error",
    "context_window_rollover",
    "ui_preview_only",
})

STOP_CAUSE_LABELS_ZH = {
    "native_eos": "原生结束符(已核命中词元)",
    "stop_unverified": "停止原因未核(缺命中词元证据)",
    "stop_string_hit": "命中停止词",
    "forced_stop": "强制停止",
    "length": "达长度上限截断",
    "machine_wall_limit": "时间片暂停",
    "disconnect": "断线中断",
    "abort": "明确中止",
    "error": "异常失败",
    "context_window_rollover": "上下文窗口滑动",
    "ui_preview_only": "界面预览截断(非完整原文)",
}

VALID_TARGET_MODES = frozenset({"release", "research_closeout"})
CANONICAL_SEED_KEYS = ("decode_seed_init", "noise_seed_init", "gate_seed_init")
REQUIRED_FREE_META_KEYS = (
    "free_schema_version",
    "run_id",
    "backend_kind",
    "is_formal",
    "identity_json",
    "identity_sha256",
    "config_json",
    "config_sha256",
    "next_gen_seq",
    "context_start_abs_pos",
    "total_tokens_perceived",
    "total_tokens_generated",
    "active_context_token_ids_json",
    "decode_rng_state_json",
    "noise_rng_state_json",
    "gate_rng_state_json",
)
REQUIRED_SNN_ARRAY_KEYS = (
    "w_rec",
    "input_weights",
    "v_mem",
    "refractory",
    "last_spikes",
    "pre_trace",
    "post_trace",
    "r_trace",
)
REQUIRED_ASSOC_ARRAY_KEYS = ("m_mat", "h_mu", "nbar", "episodes_written")

_HIDDEN_STOP_PATTERNS = (
    re.compile(r"\bEXTRA_STOP_SEQUENCES\b"),
    re.compile(r"\bALWAYS_GUARD_STOP_SEQUENCES\b"),
    re.compile(r"\btrim_stop_sequences\s*\("),
)
_SILENT_HEAD_TRUNC_PATTERNS = (
    re.compile(r"input_ids\s*\[\s*:\s*,\s*-\s*(?:\d+|self\.max_input_tokens)"),
    re.compile(r"attention_mask\s*\[\s*:\s*,\s*-\s*(?:\d+|self\.max_input_tokens)"),
)


@dataclass
class GateResult:
    gate: str
    passed: bool
    critical: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _canonical_sha256(obj: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_pcg64_state(raw_json: str | None) -> tuple[bool, dict[str, Any] | None]:
    if not raw_json or not str(raw_json).strip():
        return False, None
    try:
        st = json.loads(str(raw_json))
    except Exception:
        return False, None
    if not isinstance(st, dict) or st.get("bit_generator") != "PCG64":
        return False, None
    inner = st.get("state")
    if not isinstance(inner, dict):
        return False, None
    if not _is_strict_int(inner.get("state")) or not _is_strict_int(inner.get("inc")):
        return False, None
    if not _is_strict_int(st.get("has_uint32")) or not _is_strict_int(st.get("uinteger")):
        return False, None
    return True, st


def _validate_npz_blob(blob: Any, required_keys: tuple[str, ...]) -> bool:
    if not isinstance(blob, (bytes, bytearray)) or len(blob) == 0:
        return False
    try:
        with np.load(io.BytesIO(bytes(blob)), allow_pickle=False) as z:
            files = set(z.files)
            if not set(required_keys).issubset(files):
                return False
            for k in required_keys:
                arr = z[k]
                if arr.size == 0 or not np.all(np.isfinite(arr)):
                    return False
        return True
    except Exception:
        return False


def _has_verified_eos_token_evidence(
    *,
    eos_token_id_matched: bool,
    matched_stop_token_id: int | None,
    stop_source: str | None,
    forced_stop: bool | None,
) -> bool:
    return bool(
        eos_token_id_matched is True
        and _is_strict_int(matched_stop_token_id)
        and stop_source == "tokenizer_eos_token_id"
        and forced_stop is False
    )


def classify_stop_cause(
    raw_reason: str | None,
    *,
    eos_token_id_matched: bool = False,
    matched_stop_token_id: int | None = None,
    stop_source: str | None = None,
    forced_stop: bool | None = None,
    matched_stop_string: str | None = None,
) -> str:
    """Strict stop-cause classifier: without matched token ID + source + forced_stop=False, NEVER native_eos."""
    r = str(raw_reason or "").strip().lower()
    if matched_stop_string:
        return "stop_string_hit"
    if forced_stop is True:
        if r in ("machine_wall_limit", "disconnect", "abort", "error"):
            return r
        return "forced_stop"
    if r in ("native_eos", "eos", "stop"):
        if _has_verified_eos_token_evidence(
            eos_token_id_matched=eos_token_id_matched,
            matched_stop_token_id=matched_stop_token_id,
            stop_source=stop_source,
            forced_stop=forced_stop,
        ):
            return "native_eos"
        return "stop_unverified"
    if r in REQUIRED_STOP_CAUSES:
        return r
    return f"unknown:{r or 'missing'}"


def format_output_with_cause(
    raw_text: str,
    *,
    stop_cause: str,
    eos_token_id_matched: bool = False,
    matched_stop_token_id: int | None = None,
    stop_source: str | None = None,
    forced_stop: bool | None = None,
    matched_stop_string: str | None = None,
    preview_chars: int | None = None,
) -> dict[str, Any]:
    """Non-destructive display formatter that NEVER alters `raw_text` and separates preview truncation."""
    stop_cause_norm = classify_stop_cause(
        stop_cause,
        eos_token_id_matched=eos_token_id_matched,
        matched_stop_token_id=matched_stop_token_id,
        stop_source=stop_source,
        forced_stop=forced_stop,
        matched_stop_string=matched_stop_string,
    )
    shown = raw_text if preview_chars is None else raw_text[: max(0, int(preview_chars))]
    truncated_by_preview = preview_chars is not None and len(raw_text) > int(preview_chars)
    verified_eos = _has_verified_eos_token_evidence(
        eos_token_id_matched=eos_token_id_matched,
        matched_stop_token_id=matched_stop_token_id,
        stop_source=stop_source,
        forced_stop=forced_stop,
    )
    is_complete_native = stop_cause_norm == "native_eos" and verified_eos and not truncated_by_preview
    zh_label = STOP_CAUSE_LABELS_ZH.get(stop_cause_norm, f"未知原因({stop_cause_norm})")
    return {
        "display_text": shown,
        "raw_text_preserved": raw_text,
        "raw_len_chars": len(raw_text),
        "stop_cause": stop_cause_norm,
        "stop_cause_label": zh_label,
        "matched_stop_token_id": matched_stop_token_id if _is_strict_int(matched_stop_token_id) else None,
        "stop_source": stop_source,
        "forced_stop": forced_stop,
        "truncated_by_preview": truncated_by_preview,
        "is_complete_native": is_complete_native,
        "label": f"[{stop_cause_norm}{'|ui_preview_only' if truncated_by_preview else ''}] {shown}",
    }


def _non_empty_seed_container(val: Any) -> bool:
    if isinstance(val, list):
        return len(val) > 0 and all(_is_strict_int(x) for x in val)
    if isinstance(val, dict):
        return len(val) > 0 and all(_is_strict_int(v) for v in val.values())
    return False


def _missing_keys(d: Any, required: tuple[str, ...]) -> list[str]:
    if not isinstance(d, dict):
        return list(required)
    return [k for k in required if k not in d]


def evaluate_release_manifest(
    manifest: dict[str, Any],
    *,
    target_mode: str = "release",
) -> dict[str, Any]:
    """Fail-closed release evaluator with ZERO silent defaults for missing evidence."""
    if target_mode not in VALID_TARGET_MODES:
        raise ValueError(f"invalid target_mode: {target_mode!r}")
    if not isinstance(manifest, dict):
        manifest = {}

    gates: list[GateResult] = []

    # 1. Identity, exact single v18 adapter, NF4 double quant & external manifest match
    ident = manifest.get("identity")
    id_req = (
        "repo_id",
        "revision",
        "active_adapter",
        "active_adapters",
        "verified_on_loaded_object",
        "external_trusted_manifest_verified",
        "manifest_matches_runtime",
        "quantization",
        "load_in_4bit",
        "bnb_4bit_use_double_quant",
        "filled_missing_with_defaults",
        "stub_backend",
    )
    id_miss = _missing_keys(ident, id_req)
    id_bad: list[str] = []
    if id_miss:
        id_bad.append(f"missing_fields:{','.join(id_miss)}")
    is_formal = manifest.get("is_formal")
    if is_formal is not True:
        id_bad.append(f"is_formal={is_formal!r}")
    if isinstance(ident, dict) and not id_miss:
        if ident["repo_id"] != ALLOWED_REPO_ID:
            id_bad.append(f"repo_id={ident['repo_id']!r}")
        if ident["revision"] != ALLOWED_REVISION:
            id_bad.append(f"revision={ident['revision']!r}")
        if ident["active_adapter"] != "v18":
            id_bad.append(f"active_adapter={ident['active_adapter']!r}")
        if ident["active_adapters"] != ["v18"]:
            id_bad.append(f"active_adapters_must_be_exact_v18:{ident['active_adapters']!r}")
        if ident["verified_on_loaded_object"] is not True:
            id_bad.append("verified_on_loaded_object!=True")
        if ident["external_trusted_manifest_verified"] is not True:
            id_bad.append("external_trusted_manifest_verified!=True")
        if ident["manifest_matches_runtime"] is not True:
            id_bad.append("manifest_matches_runtime!=True")
        if str(ident["quantization"] or "").strip().lower() != "nf4":
            id_bad.append(f"quantization={ident['quantization']!r}")
        if ident["load_in_4bit"] is not True:
            id_bad.append("load_in_4bit!=True")
        if ident["bnb_4bit_use_double_quant"] is not True:
            id_bad.append("bnb_4bit_use_double_quant!=True")
        if ident["filled_missing_with_defaults"] is not False:
            id_bad.append("filled_missing_with_defaults!=False")
        if ident["stub_backend"] is not False:
            id_bad.append("stub_backend!=False")
    gates.append(GateResult(
        gate="identity_yi9b_nf4_v18",
        passed=(len(id_bad) == 0),
        critical=True,
        reason="ok" if not id_bad else ";".join(id_bad),
        details={"target_mode": target_mode, "is_formal": is_formal},
    ))

    # 2. No human-imposed total length or CSNN->LM call quota
    limits = manifest.get("limits")
    lim_req = (
        "total_expr_token_cap",
        "per_call_token_cap",
        "hourly_call_cap",
        "cooldown_ticks",
        "requires_manual_budget_refill",
    )
    lim_miss = _missing_keys(limits, lim_req)
    bad_limits: list[str] = []
    if lim_miss:
        bad_limits.append(f"missing_fields:{','.join(lim_miss)}")
    elif isinstance(limits, dict):
        if limits["total_expr_token_cap"] is not None:
            bad_limits.append(f"total_expr_token_cap={limits['total_expr_token_cap']}")
        if limits["per_call_token_cap"] is not None:
            bad_limits.append(f"per_call_token_cap={limits['per_call_token_cap']}")
        if limits["hourly_call_cap"] is not None:
            bad_limits.append(f"hourly_call_cap={limits['hourly_call_cap']}")
        if not _is_strict_int(limits["cooldown_ticks"]) or limits["cooldown_ticks"] != 0:
            bad_limits.append(f"cooldown_ticks={limits['cooldown_ticks']!r}")
        if limits["requires_manual_budget_refill"] is not False:
            bad_limits.append(f"requires_manual_budget_refill={limits['requires_manual_budget_refill']!r}")
    gates.append(GateResult(
        gate="no_artificial_length_or_call_quota",
        passed=(len(bad_limits) == 0),
        critical=True,
        reason="ok" if not bad_limits else f"limits_failed:{','.join(bad_limits)}",
    ))

    # 3. Stop-cause fidelity & raw vs writeback integrity
    io_chk = manifest.get("io_integrity")
    io_req = (
        "silent_head_truncation_enabled",
        "hidden_stop_strings_present",
        "unexplained_raw_vs_writeback_loss_count",
        "length_masked_as_stop_count",
        "unverified_stop_labeled_eos_count",
        "false_consumed_without_perception_count",
    )
    io_miss = _missing_keys(io_chk, io_req)
    io_bad: list[str] = []
    if io_miss:
        io_bad.append(f"missing_fields:{','.join(io_miss)}")
    elif isinstance(io_chk, dict):
        if io_chk["silent_head_truncation_enabled"] is not False:
            io_bad.append("silent_head_truncation_enabled!=False")
        if io_chk["hidden_stop_strings_present"] is not False:
            io_bad.append("hidden_stop_strings_present!=False")
        for ck in (
            "unexplained_raw_vs_writeback_loss_count",
            "length_masked_as_stop_count",
            "unverified_stop_labeled_eos_count",
            "false_consumed_without_perception_count",
        ):
            val = io_chk[ck]
            if not _is_strict_int(val) or val != 0:
                io_bad.append(f"{ck}={val!r}")
    gates.append(GateResult(
        gate="io_and_stop_cause_integrity",
        passed=(len(io_bad) == 0),
        critical=True,
        reason="ok" if not io_bad else f"io_defects:{','.join(io_bad)}",
    ))

    # 4. Seed & state continuity integrity
    st_chk = manifest.get("state_integrity")
    st_req = (
        "declared_seeds",
        "effective_seeds",
        "dropped_state_on_restart",
        "dropped_receipt_count",
        "fake_success_on_error_count",
    )
    st_miss = _missing_keys(st_chk, st_req)
    st_bad: list[str] = []
    if st_miss:
        st_bad.append(f"missing_fields:{','.join(st_miss)}")
    elif isinstance(st_chk, dict):
        ds = st_chk["declared_seeds"]
        es = st_chk["effective_seeds"]
        if not _non_empty_seed_container(ds) or not _non_empty_seed_container(es):
            st_bad.append("missing_or_empty_seeds")
        elif ds != es:
            st_bad.append("declared_vs_effective_seed_mismatch")
        if st_chk["dropped_state_on_restart"] is not False:
            st_bad.append("dropped_state_on_restart!=False")
        for ck in ("dropped_receipt_count", "fake_success_on_error_count"):
            val = st_chk[ck]
            if not _is_strict_int(val) or val != 0:
                st_bad.append(f"{ck}={val!r}")
    gates.append(GateResult(
        gate="state_seed_and_receipt_integrity",
        passed=(len(st_bad) == 0),
        critical=True,
        reason="ok" if not st_bad else f"state_defects:{','.join(st_bad)}",
    ))

    # 5. Service health (unified with `compute_health_from_home`; technical pause != fault!)
    hlth = manifest.get("health")
    h_req = (
        "process_alive",
        "open_lm_demands",
        "consecutive_failures",
        "last_verified_lm_ok_utc",
        "failure_reason_recorded",
    )
    h_miss = _missing_keys(hlth, h_req)
    h_bad: list[str] = []
    tech_pause_deferred = False
    in_flight_incomplete = False
    if h_miss:
        h_bad.append(f"missing_fields:{','.join(h_miss)}")
    elif isinstance(hlth, dict):
        pa = hlth["process_alive"]
        demands = hlth["open_lm_demands"]
        consec_fail = hlth["consecutive_failures"]
        last_ok = hlth["last_verified_lm_ok_utc"]
        reason_rec = hlth["failure_reason_recorded"]
        tech_pause_deferred = bool(hlth.get("technical_pause_deferred") is True)
        in_flight_incomplete = bool(hlth.get("in_flight_incomplete") is True or tech_pause_deferred)
        if not isinstance(pa, bool) or not _is_strict_int(demands) or not _is_strict_int(consec_fail) or not isinstance(reason_rec, bool):
            h_bad.append("invalid_health_field_types")
        else:
            if demands < 0 or consec_fail < 0:
                h_bad.append("negative_health_counts")
            if hlth.get("fault_halted") is True:
                h_bad.append("fault_halted")
            if hlth.get("hung_zero_success") is True:
                h_bad.append("hung_zero_success")
            if hlth.get("stalled_after_last_ok") is True:
                h_bad.append("stalled_after_last_ok")
            pp_cnt = hlth.get("partial_pending_count", 0)
            if _is_strict_int(pp_cnt) and pp_cnt > 0 and not tech_pause_deferred:
                h_bad.append(f"partial_pending_unpaused:{pp_cnt}")
            if demands > 0 and consec_fail >= 1:
                h_bad.append(f"active_demand_with_failures:{consec_fail}")
            if consec_fail >= 1 and demands == 0:
                h_bad.append(f"consecutive_failures_no_open_demand:{consec_fail}")
            if consec_fail >= 1 and not reason_rec:
                h_bad.append("failure_missing_error_detail")
            if pa and demands > 0 and not last_ok and not tech_pause_deferred:
                h_bad.append("alive_with_demand_zero_verified_lm_ok")
    gates.append(GateResult(
        gate="service_health_and_early_alarm",
        passed=(len(h_bad) == 0),
        critical=True,
        reason="ok" if not h_bad else f"health_defects:{','.join(h_bad)}",
        details={"technical_pause_deferred": tech_pause_deferred},
    ))

    # 6. Evidence completeness (dynamically computed, NEVER hardcoded!)
    ev = manifest.get("evidence")
    e_req = ("complete_denominators", "unverified_claims", "autonomous_positives")
    e_miss = _missing_keys(ev, e_req)
    ev_bad: list[str] = []
    pos_count = -1
    real_calls_cnt = 0
    sim_bench = False
    if e_miss:
        ev_bad.append(f"missing_fields:{','.join(e_miss)}")
    elif isinstance(ev, dict):
        if ev["complete_denominators"] is not True:
            ev_bad.append("complete_denominators!=True")
        if ev["unverified_claims"] is not False:
            ev_bad.append("unverified_claims!=False")
        if not _is_strict_int(ev["autonomous_positives"]) or ev["autonomous_positives"] < 0:
            ev_bad.append(f"autonomous_positives={ev['autonomous_positives']!r}")
        else:
            pos_count = int(ev["autonomous_positives"])
        if "real_model_calls_count" in ev:
            real_calls_cnt = int(ev["real_model_calls_count"]) if _is_strict_int(ev["real_model_calls_count"]) else -1
        if ev.get("simulated_benchmark") is True:
            sim_bench = True
    gates.append(GateResult(
        gate="evidence_completeness_allows_zero_positives",
        passed=(len(ev_bad) == 0),
        critical=True,
        reason="ok" if not ev_bad else f"evidence_defects:{','.join(ev_bad)}",
        details={"autonomous_positives": pos_count},
    ))

    # 7. Real-machine evidence required for release (NEVER allows 0-call or simulated release!)
    rm_bad: list[str] = []
    if not isinstance(ev, dict) or "real_model_calls_count" not in ev:
        rm_bad.append("missing_real_model_calls_count")
    elif real_calls_cnt <= 0:
        rm_bad.append(f"zero_real_model_calls:{real_calls_cnt}")
    if sim_bench:
        rm_bad.append("simulated_benchmark_cannot_release")
    if in_flight_incomplete:
        rm_bad.append("incomplete_or_paused_work_deferred")
    gates.append(GateResult(
        gate="real_machine_evidence_present",
        passed=(len(rm_bad) == 0),
        critical=True,
        reason="ok" if not rm_bad else ";".join(rm_bad),
        details={
            "real_model_calls_count": real_calls_cnt,
            "simulated_benchmark": sim_bench,
            "technical_pause_deferred": tech_pause_deferred,
            "in_flight_incomplete": in_flight_incomplete,
        },
    ))

    # 3-way distinction for BOTH target modes: fault (BLOCK) / valid incomplete (DEFER, no bundle) / complete (ALLOW).
    # Real faults ALWAYS win over pause or in-flight state!
    critical_failures = [g for g in gates if g.critical and not g.passed]
    non_release_only_gates = {"identity_yi9b_nf4_v18", "real_machine_evidence_present"}
    closeout_failures = [g for g in critical_failures if g.gate not in non_release_only_gates]
    only_pause_defer_release = (
        in_flight_incomplete
        and tech_pause_deferred
        and not sim_bench
        and len([g for g in critical_failures if g.gate != "real_machine_evidence_present"]) == 0
        and "incomplete_or_paused_work_deferred" in rm_bad
        and set(rm_bad).issubset({"zero_real_model_calls:0", "incomplete_or_paused_work_deferred"})
    )
    closeout_has_real_fault = len(closeout_failures) > 0
    real_release_allowed = len(critical_failures) == 0
    if target_mode == "release":
        if real_release_allowed:
            closeout_allowed = True
            release_allowed = True
            deferred_flag = False
            verdict = "ALLOW_RELEASE"
            is_fault = False
        elif only_pause_defer_release:
            closeout_allowed = False
            release_allowed = False
            deferred_flag = True
            verdict = "DEFER_RELEASE_TECHNICAL_PAUSE"
            is_fault = False
        else:
            closeout_allowed = False
            release_allowed = False
            deferred_flag = False
            verdict = "BLOCK_RELEASE"
            is_fault = True
    else:
        # research_closeout: NEVER emit a success package while valid work is paused/in-flight/pending!
        # Real faults ALWAYS block (never masked by pause).
        if closeout_has_real_fault:
            closeout_allowed = False
            release_allowed = False
            deferred_flag = False
            is_fault = True
            verdict = "BLOCK_RESEARCH_CLOSEOUT"
        elif in_flight_incomplete:
            closeout_allowed = False
            release_allowed = False
            deferred_flag = True
            is_fault = False
            verdict = "DEFER_RESEARCH_CLOSEOUT_INCOMPLETE"
        else:
            closeout_allowed = True
            # NEVER emit release_allowed=True for research_closeout when real-machine release isn't satisfied!
            release_allowed = real_release_allowed
            deferred_flag = False
            is_fault = False
            verdict = "ALLOW_RESEARCH_CLOSEOUT_NO_POSITIVES" if pos_count == 0 else "ALLOW_RESEARCH_CLOSEOUT"

    return {
        "target_mode": target_mode,
        "release_allowed": release_allowed,
        "closeout_allowed": closeout_allowed,
        "real_machine_release_allowed": real_release_allowed,
        "deferred_technical_pause": deferred_flag,
        "in_flight_incomplete": in_flight_incomplete,
        "is_fault": is_fault,
        "verdict": verdict,
        "autonomous_positives_note": (
            "clean_no_positive_closeout_allowed"
            if (closeout_allowed and pos_count == 0 and not release_allowed)
            else "standard"
        ),
        "critical_failure_count": len(critical_failures),
        "closeout_failure_count": len(closeout_failures),
        "critical_failures": [{"gate": g.gate, "reason": g.reason, "details": g.details} for g in critical_failures],
        "closeout_failures": [{"gate": g.gate, "reason": g.reason, "details": g.details} for g in closeout_failures],
        "gates": [{"gate": g.gate, "passed": g.passed, "critical": g.critical, "reason": g.reason, "details": g.details} for g in gates],
    }


def scan_active_code_for_hidden_guards(pkg_dir: Path = HERE) -> dict[str, Any]:
    """Scan active runtime/bridge/cli code on disk for hidden stop sequences or silent head truncation."""
    hidden_stop_hits: list[str] = []
    silent_trunc_hits: list[str] = []
    code_hashes: dict[str, str] = {}
    for name in ("model_bridge.py", "runtime.py", "cli.py", "server.py", "run_web14_yi9b.py"):
        p = pkg_dir / name
        if not p.is_file():
            continue
        code_hashes[name] = _sha256_file(p)
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for pat in _HIDDEN_STOP_PATTERNS:
                if pat.search(line):
                    hidden_stop_hits.append(f"{name}:{idx}:{stripped[:80]}")
            for pat in _SILENT_HEAD_TRUNC_PATTERNS:
                if pat.search(line):
                    silent_trunc_hits.append(f"{name}:{idx}:{stripped[:80]}")
    return {
        "code_sha256": code_hashes,
        "hidden_stop_hits": hidden_stop_hits,
        "silent_head_trunc_hits": silent_trunc_hits,
    }


def assert_no_hidden_stop_strings(stop_sequences: list[str] | tuple[str, ...] | None) -> None:
    if stop_sequences:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 正式路径拒绝隐藏/额外字符串停止词（仅允许已核验原生 EOS 词元）：{list(stop_sequences)!r}"
        )


def assert_no_silent_head_truncation(*, input_len: int, max_ctx: int) -> None:
    if int(input_len) > int(max_ctx):
        raise ValueError(
            f"输入长度 {input_len} 超过模型上下文 {max_ctx}；拒绝静默左裁剪，请走显式滚动分块并记录丢失范围。"
        )


def _ro_connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def _row_has_verified_eos(finish_reason: str, scope: dict[str, Any]) -> bool:
    mtok = scope.get("matched_stop_token_id")
    snap = scope.get("stop_token_ids_snapshot")
    return bool(
        finish_reason in ("eos", "native_eos")
        and _is_strict_int(mtok)
        and scope.get("stop_source") == "tokenizer_eos_token_id"
        and scope.get("forced_stop") is False
        and isinstance(snap, list)
        and mtok in snap
    )


def compute_unified_accounting(home_dir: str | Path) -> dict[str, Any]:
    """Single source-of-truth accounting shared identically across gates, summaries, health, and UI."""
    hp = Path(home_dir).resolve()
    inet_db = hp / "internet.sqlite3"
    subj_db = hp / "subject" / "free_life.sqlite3"
    out = {
        "perception_attempts": 0,
        "generation_attempts": 0,
        "content_produced_gen_seqs": 0,
        "content_produced_output_segments": 0,
        "completed_content_utterances": 0,
        "native_eos_zero_tokens": 0,
        "paused_zero_token_segments": 0,
        "paused_pending_continuation_gen": 0,
        "paused_pending_gen_emitted_tokens": 0,
        "paused_pending_perception": 0,
        "retracted_partial_preserved": 0,
        "no_demand_quiet_decisions": 0,
        "failed_count": 0,
    }
    if not inet_db.is_file():
        return out
    pause_fins = frozenset({"machine_wall_limit", "paused_by_user", "stopped_by_user"})
    conn = _ro_connect(inet_db)
    try:
        q_sum = summarize_subject_queue_counts(conn)
        out["paused_pending_perception"] = int(q_sum["active"])
        out["retracted_partial_preserved"] = int(q_sum.get("partial_retracted", 0))
        out["failed_count"] += int(q_sum["failed"])

        has_q = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='pending_subject_queue'").fetchone()
        q_att_sum = 0
        q_eids: set[int] = set()
        if has_q:
            for qr in conn.execute("SELECT original_exp_id, attempts FROM pending_subject_queue").fetchall():
                q_eids.add(int(qr["original_exp_id"]))
                q_att_sum += int(qr["attempts"] or 0)
        direct_att = 0
        for er in conn.execute("SELECT exp_id, consumed_by_subject, note FROM experience_events WHERE lane='subject'").fetchall():
            if int(er["exp_id"]) in q_eids:
                continue
            if int(er["consumed_by_subject"] or 0) == 1 or "perception_failed" in str(er["note"] or ""):
                direct_att += 1
        out["perception_attempts"] = q_att_sum + direct_att

        gen_seqs_seen: set[int] = set()
        content_seqs: set[int] = set()
        for mr in conn.execute("SELECT gen_seq, finish_reason, tokens_count FROM model_outputs").fetchall():
            gseq = int(mr["gen_seq"])
            gen_seqs_seen.add(gseq)
            fin = str(mr["finish_reason"] or "").strip().lower()
            tc = int(mr["tokens_count"] or 0)
            if fin in ("error", "failed"):
                out["failed_count"] += 1
            elif tc > 0:
                out["content_produced_output_segments"] += 1
                content_seqs.add(gseq)
            elif fin in pause_fins and tc == 0:
                out["paused_zero_token_segments"] += 1
        out["generation_attempts"] = len(gen_seqs_seen)
        out["content_produced_gen_seqs"] = len(content_seqs)
    finally:
        conn.close()

    if subj_db.is_file():
        sc = _ro_connect(subj_db)
        try:
            pg = sc.execute("SELECT value_text FROM meta WHERE key='pending_generation_json'").fetchone()
            if pg and str(pg["value_text"] or "").strip():
                out["paused_pending_continuation_gen"] = 1
                try:
                    pg_d = json.loads(str(pg["value_text"]))
                    if isinstance(pg_d, dict):
                        out["paused_pending_gen_emitted_tokens"] = len(pg_d.get("emitted_token_ids") or [])
                        if _is_strict_int(pg_d.get("gen_seq")):
                            out["generation_attempts"] = max(out["generation_attempts"], int(pg_d["gen_seq"]) + 1)
                except Exception:
                    pass
            for ur in sc.execute("SELECT finish_reason, output_token_ids_json, hook_json FROM utterances").fetchall():
                fin = str(ur["finish_reason"] or "").strip().lower()
                try:
                    tids = json.loads(ur["output_token_ids_json"] or "[]")
                except Exception:
                    tids = []
                try:
                    hk = json.loads(ur["hook_json"] or "{}")
                except Exception:
                    hk = {}
                eos_ok = bool(
                    fin in ("eos", "native_eos")
                    and isinstance(hk, dict)
                    and hk.get("forced_stop") is False
                    and hk.get("stop_source") == "tokenizer_eos_token_id"
                    and _is_strict_int(hk.get("matched_stop_token_id"))
                )
                if eos_ok and len(tids) == 0:
                    out["native_eos_zero_tokens"] += 1
                elif eos_ok and len(tids) > 0:
                    out["completed_content_utterances"] += 1
            nd_row = sc.execute(
                "SELECT COUNT(*) FROM timeline WHERE event_kind='gate_closed' AND decision_source IN ('perceived_no_call', 'quiet_no_call')"
            ).fetchone()
            if nd_row:
                out["no_demand_quiet_decisions"] = int(nd_row[0])
            ev_err = sc.execute("SELECT COUNT(*) FROM external_events WHERE status='error' OR error != ''").fetchone()
            if ev_err:
                out["failed_count"] = max(out["failed_count"], int(ev_err[0]))
        finally:
            sc.close()
    return out


def compute_health_from_home(home_dir: str | Path, *, process_alive: bool = False) -> dict[str, Any]:
    """Unified health view sharing the exact dual-DB evidence basis with `pre-publish`.

    Strictly distinguishes `observer_ui_online` from `inference_progress_status`:
    - `no_calls_yet` (no demands, zero errors, zero calls -> `alarm=False`, never nags!)
    - `active_ok` (verified OK output exists, no failures/halted/starvation)
    - `hung_zero_success` (active demand or pending_gen, zero verified OK outputs -> `alarm=True`)
    - `failing_no_ok` (consecutive failures >= 1 even with ZERO pending webpages, no prior OK -> `alarm=True`)
    - `stalled_after_last_ok` (prior OK exists, followed by failures or >=3 pauses -> `alarm=True`)
    - `fault_halted` (`runtime_state.status` or `free_life.meta.run_state` == `failed_halted` -> `alarm=True`)
    """
    hp = Path(home_dir).resolve()
    inet_db = hp / "internet.sqlite3"
    if not inet_db.is_file():
        res = check_health_status(
            process_alive=process_alive,
            open_demands=0,
            consecutive_failures=0,
            last_verified_lm_ok_utc=None,
            last_perceived_ok_utc=None,
            last_error="internet_db_missing",
        )
        res.update({
            "observer_ui_online": bool(process_alive),
            "inference_progress_status": "db_missing",
            "fault_halted": False,
            "stalled_after_last_ok": False,
            "hung_zero_success": False,
            "technical_pause_deferred": False,
            "partial_pending_count": 0,
            "accounting": compute_unified_accounting(hp),
        })
        return res
    conn = _ro_connect(inet_db)
    try:
        st_rows = {str(r["key"]): str(r["value_text"]) for r in conn.execute("SELECT key, value_text FROM runtime_state").fetchall()}
        last_err = st_rows.get("last_error", "")
        is_formal_flag = st_rows.get("is_formal", "0") == "1"
        fault_halted = (st_rows.get("status") == "failed_halted")
        pause_req = (st_rows.get("pause_requested", "0") == "1")
        stop_req = (st_rows.get("stop_requested", "0") == "1")
        last_perc_row = conn.execute(
            "SELECT utc FROM experience_events WHERE lane='subject' AND consumed_by_subject=1 ORDER BY exp_id DESC LIMIT 1"
        ).fetchone()
        last_perc_utc = str(last_perc_row["utc"]) if last_perc_row else None
        last_ok_row = None
        last_non_formal_ok_row = None
        for r in conn.execute("SELECT utc, is_formal, model_kind, finish_reason, tokens_count, context_scope_json FROM model_outputs ORDER BY output_id DESC LIMIT 50").fetchall():
            fin = str(r["finish_reason"] or "").strip().lower()
            mk = str(r["model_kind"] or "").lower()
            if fin in ("error", "failed"):
                continue
            try:
                sc = json.loads(r["context_scope_json"] or "{}")
                if not isinstance(sc, dict):
                    sc = {}
            except Exception:
                sc = {}
            if fin in ("stop", "eos", "native_eos") and not _row_has_verified_eos(fin, sc):
                continue
            if fin not in ("eos", "native_eos") and int(r["tokens_count"] or 0) <= 0:
                continue
            row_is_stub = ("stub" in mk or "test_" in mk or "qwen" in mk)
            if row_is_stub or int(r["is_formal"] or 0) != 1:
                if last_non_formal_ok_row is None:
                    last_non_formal_ok_row = r
                continue
            last_ok_row = r
            break
        last_lm_ok = str(last_ok_row["utc"]) if last_ok_row else None
        last_non_formal_ok = str(last_non_formal_ok_row["utc"]) if last_non_formal_ok_row else None
        tail_rows = conn.execute("SELECT finish_reason FROM model_outputs ORDER BY output_id DESC LIMIT 20").fetchall()
        consec_fail = 0
        for r in tail_rows:
            if str(r["finish_reason"]).lower() in ("error", "failed"):
                consec_fail += 1
            else:
                break
        q_sum = summarize_subject_queue_counts(conn)
        if q_sum["failed"] > 0:
            consec_fail = max(consec_fail, int(q_sum["failed"]))
            if not last_err:
                last_err = q_sum["sample_direct_fail_note"] or f"queue_failed:{q_sum['failed']}"
        open_demands = int(q_sum["active"]) + int(q_sum["failed"])
        subj_db = hp / "subject" / "free_life.sqlite3"
        pending_gen_active = False
        pending_gen_pause_reason = ""
        pending_gen_fault_err = ""
        retraction_conflicts: list[str] = []
        if subj_db.is_file():
            sc_db = _ro_connect(subj_db)
            try:
                rs_row = sc_db.execute("SELECT value_text FROM meta WHERE key='run_state'").fetchone()
                if rs_row and str(rs_row["value_text"] or "") == "failed_halted":
                    fault_halted = True
                pg = sc_db.execute("SELECT value_text FROM meta WHERE key='pending_generation_json'").fetchone()
                if pg and str(pg["value_text"] or "").strip():
                    pending_gen_active = True
                    open_demands += 1
                    try:
                        pg_d = json.loads(str(pg["value_text"]))
                        if isinstance(pg_d, dict):
                            pending_gen_pause_reason = str(pg_d.get("pause_reason") or "")
                            pending_gen_fault_err = str(pg_d.get("fault_error") or "")
                            if pending_gen_pause_reason == "failed_halted" or pending_gen_fault_err:
                                fault_halted = True
                    except Exception:
                        pending_gen_pause_reason = "corrupt"
                err_row = sc_db.execute(
                    "SELECT COUNT(*) FROM external_events WHERE status='error' OR error != ''"
                ).fetchone()
                if err_row and int(err_row[0]) > 0:
                    consec_fail = max(consec_fail, int(err_row[0]))
                    if not last_err:
                        e_txt = sc_db.execute("SELECT error FROM external_events WHERE error != '' ORDER BY seq DESC LIMIT 1").fetchone()
                        last_err = str(e_txt["error"]) if e_txt else ""
                # Cross-DB retraction conflict check: queue retracted while subject external_events is orphaned `in_progress`!
                has_pq_r = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='pending_subject_queue'").fetchone()
                if has_pq_r:
                    ret_keys = [
                        str(rk["event_key"])
                        for rk in conn.execute("SELECT event_key FROM pending_subject_queue WHERE retracted=1 OR status IN ('skipped_retracted','partial_retracted')").fetchall()
                    ]
                    if ret_keys:
                        ph = ",".join("?" for _ in ret_keys)
                        for sr in sc_db.execute(f"SELECT event_id FROM external_events WHERE event_id IN ({ph}) AND status='in_progress'", tuple(ret_keys)).fetchall():
                            retraction_conflicts.append(f"retraction_orphan_in_progress:{sr['event_id']}")
            finally:
                sc_db.close()
        res_health = check_health_status(
            process_alive=process_alive,
            open_demands=open_demands,
            consecutive_failures=consec_fail,
            last_verified_lm_ok_utc=last_lm_ok,
            last_perceived_ok_utc=last_perc_utc,
            last_error=last_err,
        )
        p_cnt = int(st_rows.get("pending_gen_pause_count", "0") or "0")
        no_prog_cnt = int(st_rows.get("pending_gen_no_progress_count", "0") or "0")
        q_active = int(q_sum["active"])
        q_queued_only = int(q_sum["queued"])
        q_unserved_attempted = int(q_sum["unserved_attempted"])
        partial_pending_cnt = int(q_sum["partial_pending"])
        partial_pending_reasons = list(q_sum["partial_pending_reasons"])
        valid_pause_reasons = frozenset({"machine_wall_limit", "paused_by_user", "stopped_by_user"})
        generation_stalled_no_progress = bool((pending_gen_active or q_active > 0) and no_prog_cnt >= 3)
        queue_waiting_behind_progressing_gen = bool(
            pending_gen_active and q_active > 0 and not generation_stalled_no_progress
        )
        res_health["pending_subject_queue_active"] = q_active
        res_health["pending_gen_pause_count"] = p_cnt
        res_health["pending_gen_no_progress_count"] = no_prog_cnt
        res_health["queue_summary"] = q_sum
        res_health["queue_waiting_behind_progressing_gen"] = queue_waiting_behind_progressing_gen
        res_health["generation_stalled_no_progress"] = generation_stalled_no_progress
        if q_active > 0 and generation_stalled_no_progress:
            res_health["alarm"] = True
            res_health["reasons"].append(f"pending_queue_starved:{q_active}:no_prog={no_prog_cnt}")
        all_partial_excused = (
            partial_pending_cnt > 0
            and all(r in valid_pause_reasons for r in partial_pending_reasons)
        )
        all_partial_user_ctrl = (
            partial_pending_cnt > 0
            and all(r in ("paused_by_user", "stopped_by_user") for r in partial_pending_reasons)
        )
        pg_excused = (pending_gen_active and pending_gen_pause_reason in valid_pause_reasons)
        pg_unexcused = (pending_gen_active and pending_gen_pause_reason not in valid_pause_reasons)
        partial_unexcused = (partial_pending_cnt > 0 and not all_partial_excused)
        # Distinguish user control, awaiting resume after clear-stop/resume, normal progressing wall slice, pending dispatch vs true hang/fault!
        # NEVER judge fault by total slice count (`p_cnt`) when generation tokens are advancing!
        user_control_active = bool(not fault_halted and consec_fail == 0 and (pause_req or stop_req))
        awaiting_resume_after_clear = bool(
            not fault_halted
            and consec_fail == 0
            and not generation_stalled_no_progress
            and not pause_req
            and not stop_req
            and not pg_unexcused
            and not partial_unexcused
            and (
                all_partial_user_ctrl
                or (pending_gen_active and pending_gen_pause_reason in ("paused_by_user", "stopped_by_user"))
            )
        )
        normal_progressing_slice = bool(
            not fault_halted
            and consec_fail == 0
            and not generation_stalled_no_progress
            and not pause_req
            and not stop_req
            and not pg_unexcused
            and not partial_unexcused
            and pending_gen_active
            and pending_gen_pause_reason == "machine_wall_limit"
        )
        # First perception paused by machine_wall_limit (0 calls, no pending_gen yet!) is NOT a fault!
        perception_paused_pending_resume = bool(
            not fault_halted
            and consec_fail == 0
            and not generation_stalled_no_progress
            and not pause_req
            and not stop_req
            and not pg_unexcused
            and not partial_unexcused
            and not pending_gen_active
            and partial_pending_cnt > 0
            and all_partial_excused
        )
        pending_dispatch_only = bool(
            not fault_halted
            and consec_fail == 0
            and not generation_stalled_no_progress
            and not pause_req
            and not stop_req
            and not pending_gen_active
            and partial_pending_cnt == 0
            and q_queued_only > 0
            and q_unserved_attempted == 0
        )
        first_request_unserved = bool(
            not fault_halted
            and not user_control_active
            and not awaiting_resume_after_clear
            and not normal_progressing_slice
            and not perception_paused_pending_resume
            and (q_unserved_attempted > 0 or generation_stalled_no_progress or pg_unexcused or partial_unexcused)
            and last_lm_ok is None
            and (is_formal_flag or last_non_formal_ok is None)
        )
        technical_pause_deferred = bool(
            not fault_halted
            and consec_fail == 0
            and not generation_stalled_no_progress
            and not pg_unexcused
            and not partial_unexcused
            and (user_control_active or awaiting_resume_after_clear or normal_progressing_slice or perception_paused_pending_resume)
        )
        in_flight_incomplete = bool(
            technical_pause_deferred
            or pending_dispatch_only
            or (pending_gen_active and not fault_halted)
            or (partial_pending_cnt > 0 and not fault_halted)
            or (q_active > 0 and not fault_halted)
            or st_rows.get("status") == "paused_with_pending_work"
        )
        if technical_pause_deferred or pending_dispatch_only:
            # Clear purely pause-caused or clean first-queued `alive_with_demand_zero_verified_lm_ok` false alarm!
            res_health["reasons"] = [r for r in res_health["reasons"] if r != "alive_with_demand_zero_verified_lm_ok"]
            res_health["alarm"] = bool(res_health["reasons"])
        if retraction_conflicts:
            res_health["alarm"] = True
            res_health["reasons"].extend(retraction_conflicts)
        # Order 53: non-empty technical segments dropped as zero-token OR orphaned uncommitted group deferred state MUST alarm!
        nonempty_unclosed_alerts: list[str] = []
        has_pq_chk53 = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='pending_subject_queue'").fetchone()
        if has_pq_chk53:
            for r_ne in conn.execute(
                "SELECT original_exp_id, skip_reason FROM pending_subject_queue WHERE skip_reason LIKE 'nonempty_%zero_token%'"
            ).fetchall():
                nonempty_unclosed_alerts.append(f"nonempty_zero_token_dropped:exp_{r_ne['original_exp_id']}:{r_ne['skip_reason']}")
        for r_ex_ne in conn.execute(
            "SELECT exp_id, note FROM experience_events WHERE note LIKE '%nonempty_zero_token%alert%'"
        ).fetchall():
            nonempty_unclosed_alerts.append(f"nonempty_zero_token_unclosed:exp_{r_ex_ne['exp_id']}")
        for k_st, v_st in st_rows.items():
            if (k_st.startswith("group_acc_json:") or k_st.startswith("group_mod_json:")) and str(v_st or "").strip():
                grp_k = k_st.split(":", 1)[1]
                has_act_g = False
                if has_pq_chk53:
                    has_act_g = (
                        conn.execute(
                            "SELECT 1 FROM pending_subject_queue WHERE reading_group_id=? AND status IN ('queued','processing','partial_pending') LIMIT 1",
                            (grp_k,),
                        ).fetchone()
                        is not None
                    )
                if not has_act_g:
                    nonempty_unclosed_alerts.append(f"orphan_group_deferred_state:{k_st}")
        if st_rows.get("batch_plan_json"):
            try:
                bp_d = json.loads(st_rows["batch_plan_json"])
                for bp_it in (bp_d.get("items") or []):
                    if str(bp_it.get("state") or "") == "unclosed_alert":
                        nonempty_unclosed_alerts.append(f"batch_plan_unclosed_alert:{bp_it.get('phase')}[{bp_it.get('index')}]")
            except Exception:
                nonempty_unclosed_alerts.append("batch_plan_json_corrupt")
        if nonempty_unclosed_alerts:
            res_health["alarm"] = True
            res_health["reasons"].extend(nonempty_unclosed_alerts)
        if fault_halted:
            res_health["alarm"] = True
            res_health["reasons"].append("fault_halted")
        if consec_fail >= 1 and open_demands == 0:
            res_health["alarm"] = True
            res_health["reasons"].append(f"consecutive_failures_no_open_demand:{consec_fail}")
        hung_zero_success = bool(
            (
                first_request_unserved
                or (
                    (open_demands > 0 or pending_gen_active or partial_pending_cnt > 0)
                    and not technical_pause_deferred
                    and not pending_dispatch_only
                )
            )
            and last_lm_ok is None
            and (is_formal_flag or last_non_formal_ok is None)
        )
        if hung_zero_success:
            res_health["alarm"] = True
            if "hung_zero_success" not in res_health["reasons"]:
                res_health["reasons"].append("hung_zero_success")
        has_prior_ok_for_stall = bool(last_lm_ok is not None or (not is_formal_flag and last_non_formal_ok is not None))
        stalled_after_last_ok = bool(
            has_prior_ok_for_stall
            and (consec_fail >= 1 or generation_stalled_no_progress or fault_halted or partial_unexcused or pg_unexcused or q_unserved_attempted > 0)
        )
        if stalled_after_last_ok:
            res_health["alarm"] = True
            if "stalled_after_last_ok" not in res_health["reasons"]:
                res_health["reasons"].append("stalled_after_last_ok")
        if fault_halted:
            prog = "fault_halted"
        elif stalled_after_last_ok:
            prog = "stalled_after_last_ok"
        elif hung_zero_success:
            prog = "hung_zero_success"
        elif consec_fail >= 1:
            prog = "failing_no_ok"
        elif user_control_active:
            prog = "user_control_stopped" if stop_req else "user_control_paused"
        elif awaiting_resume_after_clear:
            prog = "awaiting_resume_after_control"
        elif perception_paused_pending_resume:
            prog = "perception_paused_pending_resume"
        elif normal_progressing_slice:
            prog = "normal_progressing_slice"
        elif pending_dispatch_only:
            prog = "pending_dispatch"
        elif last_lm_ok is not None:
            prog = "active_ok"
        else:
            prog = "no_calls_yet"
        acct = compute_unified_accounting(hp)
        res_health.update({
            "observer_ui_online": bool(process_alive),
            "inference_progress_status": prog,
            "fault_halted": fault_halted,
            "stalled_after_last_ok": stalled_after_last_ok,
            "hung_zero_success": hung_zero_success,
            "first_request_unserved": first_request_unserved,
            "technical_pause_deferred": technical_pause_deferred,
            "in_flight_incomplete": in_flight_incomplete,
            "awaiting_resume_after_control": awaiting_resume_after_clear,
            "perception_paused_pending_resume": perception_paused_pending_resume,
            "user_control_active": user_control_active,
            "pending_dispatch_only": pending_dispatch_only,
            "retraction_conflicts": retraction_conflicts,
            "nonempty_unclosed_alerts": nonempty_unclosed_alerts,
            "partial_pending_count": partial_pending_cnt,
            "partial_pending_reasons": partial_pending_reasons,
            "consecutive_failures_count": consec_fail,
            "open_demands_count": open_demands,
            "last_non_formal_ok_utc": last_non_formal_ok,
            "accounting": acct,
        })
        return res_health
    finally:
        conn.close()


def run_startup_preflight_gate(
    *,
    backend_name: str,
    home_dir: str | Path,
    model_path: str | Path | None = None,
    adapter_path: str | Path | None = None,
    trusted_manifest_path: str | Path | None = None,
    source_revision: str | None = None,
) -> dict[str, Any]:
    """Fail-closed startup gate called by active CLI entrypoints before loading any weights."""
    from model_bridge import reject_disallowed_backend, require_formal_yi9b_assets

    reject_disallowed_backend(backend_name)
    hp = Path(home_dir).resolve()
    if trusted_manifest_path:
        mf_p = Path(trusted_manifest_path).resolve()
        if mf_p == hp or hp in mf_p.parents:
            raise DisallowedBackboneError(
                f"[POLICY BLOCK] 外部可信清单不得置于个体存档目录 home 内：{mf_p}（home={hp}）"
            )
    code_scan = scan_active_code_for_hidden_guards(HERE)
    if code_scan["hidden_stop_hits"] or code_scan["silent_head_trunc_hits"]:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 活动源码检测到隐藏停词或静默左裁剪："
            f"stop={code_scan['hidden_stop_hits']}, trunc={code_scan['silent_head_trunc_hits']}"
        )
    asset_audit = require_formal_yi9b_assets(
        model_path=model_path,
        adapter_path=adapter_path,
        manifest_path=trusted_manifest_path,
        source_revision=source_revision,
    )
    inet_db = hp / "internet.sqlite3"
    if inet_db.is_file():
        conn = _ro_connect(inet_db)
        try:
            st = {str(r["key"]): str(r["value_text"]) for r in conn.execute("SELECT key, value_text FROM runtime_state").fetchall()}
            if st.get("stop_requested", "0") == "1":
                raise RuntimeError("blocked_by_user_control:stop")
            if st.get("pause_requested", "0") == "1":
                raise RuntimeError("blocked_by_user_control:pause")
        finally:
            conn.close()
    return {
        "preflight_ok": True,
        "backend_name": backend_name,
        "code_sha256": code_scan["code_sha256"],
        "asset_audit": asset_audit,
    }


def verify_release_from_runtime_paths(
    home_dir: str | Path,
    *,
    target_mode: str = "release",
    model_path: str | Path | None = None,
    adapter_path: str | Path | None = None,
    trusted_manifest_path: str | Path | None = None,
    source_revision: str | None = None,
    process_alive: bool = False,
) -> dict[str, Any]:
    """Build & evaluate release manifest strictly from real on-disk dual DBs, arrays, RNG, and hashes."""
    if target_mode not in VALID_TARGET_MODES:
        raise ValueError(f"invalid target_mode: {target_mode!r}")
    hp = Path(home_dir).resolve()
    inet_db = hp / "internet.sqlite3"
    subj_db = hp / "subject" / "free_life.sqlite3"
    code_scan = scan_active_code_for_hidden_guards(HERE)

    if not inet_db.is_file():
        return evaluate_release_manifest({}, target_mode=target_mode) | {
            "evidence_source": "runtime_paths_missing_internet_db",
            "home_dir": str(hp),
            "code_sha256": code_scan["code_sha256"],
        }

    # Check live files/assets against the sealed independent baseline (NEVER trust self-filled authority_kind or sibling path alone!).
    ext_manifest_ok = False
    manifest_independent_authority_ok = False
    real_shard_sizes_ok = False
    live_mf_audit: dict[str, Any] | None = None
    asset_err = ""
    asset_issues: list[str] = []
    min_real_base_shard_bytes = 100 * 1024 * 1024
    min_real_adapter_bytes = 10 * 1024 * 1024
    baseline_check_detail: dict[str, Any] = {"baseline_id": BASELINE_ID, "baseline_sha256": BASELINE_SHA256, "gaps": list(BASELINE_GAPS)}
    if model_path and adapter_path and trusted_manifest_path:
        try:
            from model_bridge import require_formal_yi9b_assets

            mf_p = Path(trusted_manifest_path).resolve()
            if mf_p == hp or hp in mf_p.parents:
                asset_issues.append("manifest_inside_home_dir")
            mf_raw = json.loads(mf_p.read_text(encoding="utf-8"))
            mf_base_chk = verify_manifest_against_independent_baseline(mf_raw)
            disk_base_chk = verify_assets_against_independent_baseline(
                model_path,
                adapter_path,
                compute_large_hashes=True,
            )
            baseline_check_detail = {
                "baseline_id": BASELINE_ID,
                "baseline_sha256": BASELINE_SHA256,
                "manifest_baseline_ok": mf_base_chk["ok"],
                "manifest_baseline_issues": mf_base_chk["issues"],
                "disk_baseline_ok": disk_base_chk["ok"],
                "disk_baseline_issues": disk_base_chk["issues"],
                "files": disk_base_chk["files"],
                "gaps": list(BASELINE_GAPS),
            }
            if not mf_base_chk["ok"]:
                for iss in mf_base_chk["issues"]:
                    asset_issues.append(iss)
            if not disk_base_chk["ok"]:
                for iss in disk_base_chk["issues"]:
                    asset_issues.append(iss)
            if mf_base_chk["ok"] and disk_base_chk["ok"] and "manifest_inside_home_dir" not in asset_issues:
                manifest_independent_authority_ok = True
            else:
                asset_issues.append("manifest_fails_independent_sealed_baseline")

            res_assets = require_formal_yi9b_assets(
                model_path=model_path,
                adapter_path=adapter_path,
                manifest_path=trusted_manifest_path,
                source_revision=source_revision,
                compute_large_hashes=True,
            )
            live_mf_audit = res_assets.get("manifest_audit") if isinstance(res_assets, dict) else None
            ext_manifest_ok = True
            mp_r = Path(model_path).resolve()
            ap_r = Path(adapter_path).resolve()
            tiny_shards = []
            for sh_p in sorted(mp_r.glob("*.safetensors")):
                sz = sh_p.stat().st_size
                if sz < min_real_base_shard_bytes:
                    tiny_shards.append(f"{sh_p.name}:{sz}")
            adp_st = ap_r / "adapter_model.safetensors"
            adp_sz = adp_st.stat().st_size if adp_st.is_file() else 0
            if tiny_shards:
                asset_issues.append(f"synthetic_tiny_base_shards:{','.join(tiny_shards)}")
            if adp_sz < min_real_adapter_bytes:
                asset_issues.append(f"synthetic_tiny_adapter_weights:{adp_sz}")
            real_shard_sizes_ok = (not tiny_shards and adp_sz >= min_real_adapter_bytes)
        except Exception as exc:
            asset_err = f"{type(exc).__name__}: {exc}"
            # Also report byte-size plausibility defects even when independent baseline failed early!
            try:
                mp_r = Path(model_path).resolve()
                ap_r = Path(adapter_path).resolve()
                tiny_shards = [f"{sh_p.name}:{sh_p.stat().st_size}" for sh_p in sorted(mp_r.glob("*.safetensors")) if sh_p.stat().st_size < min_real_base_shard_bytes]
                if tiny_shards:
                    asset_issues.append(f"synthetic_tiny_base_shards:{','.join(tiny_shards)}")
                adp_st = ap_r / "adapter_model.safetensors"
                adp_sz = adp_st.stat().st_size if adp_st.is_file() else 0
                if adp_sz < min_real_adapter_bytes:
                    asset_issues.append(f"synthetic_tiny_adapter_weights:{adp_sz}")
            except Exception:
                pass
    else:
        asset_err = "missing_model_adapter_or_trusted_manifest_args"

    integrity_issues: list[str] = list(asset_issues)
    evidence_gaps: list[str] = []
    in_flight_pending_gen_seqs: list[int] = []
    running_entity_dims_ok = False
    real_gpu_attestation_ok = False
    per_output_binding_ok = True
    complete_denominators = True
    unverified_claims = bool(asset_issues)
    dropped_state = False
    unexplained_loss = 0
    false_consumed = 0
    length_masked = 0
    unverified_stop_eos = 0
    fake_success = 0
    dropped_receipts = 0
    pos_count = 0
    q_starved = 0
    total_exp = 0
    total_out = 0
    total_utt = 0
    native_eos_zero_tokens_count = 0
    archive_schema_version = "unknown"
    retraction_conflict_issues: list[str] = []

    conn = _ro_connect(inet_db)
    try:
        st = {str(r["key"]): str(r["value_text"]) for r in conn.execute("SELECT key, value_text FROM runtime_state").fetchall()}
        is_formal_flag = st.get("is_formal", "0") == "1"
        raw_ident_txt = st.get("model_identity_json", "")
        ident_obj: dict[str, Any] = {}
        if raw_ident_txt:
            try:
                parsed = json.loads(raw_ident_txt)
                if isinstance(parsed, dict):
                    ident_obj = parsed
                else:
                    unverified_claims = True
                    integrity_issues.append("model_identity_json_not_dict")
            except Exception:
                unverified_claims = True
                integrity_issues.append("model_identity_json_corrupt")

        exp_rows = conn.execute(
            "SELECT exp_id, lane, consumed_by_subject, note FROM experience_events ORDER BY exp_id ASC"
        ).fetchall()
        total_exp = len(exp_rows)
        exp_by_id = {int(r["exp_id"]): dict(r) for r in exp_rows}
        for er in exp_rows:
            note_s = str(er["note"] or "")
            if int(er["consumed_by_subject"] or 0) == 1 and any(
                m in note_s for m in ("perception_failed", "perception_zero_tokens", "blocked_by_user_")
            ):
                false_consumed += 1
                integrity_issues.append(f"false_consumed_note:exp_{er['exp_id']}")

        out_rows = conn.execute(
            "SELECT output_id, utc, gen_seq, model_kind, is_formal, decision_source, finish_reason, tokens_count, context_scope_json, raw_text, text_sha256 "
            "FROM model_outputs ORDER BY output_id ASC"
        ).fetchall()
        total_out = len(out_rows)
        real_formal_out_count = 0
        runtime_bkind = str(st.get("backend_kind") or "")
        outs_by_gen: dict[int, list[dict[str, Any]]] = {}
        required_stop_keys = ("stop_cause", "matched_stop_token_id", "stop_source", "forced_stop", "stop_token_ids_snapshot")
        for r in out_rows:
            rd = dict(r)
            outs_by_gen.setdefault(int(rd["gen_seq"]), []).append(rd)
            # Same-length content tamper check via SHA-256!
            if _sha256_text(str(rd["raw_text"] or "")) != str(rd["text_sha256"] or ""):
                unexplained_loss += 1
                complete_denominators = False
                integrity_issues.append(f"model_output_sha256_mismatch:out_{rd['output_id']}")
            # Per-output identity consistency check!
            out_mk = str(rd.get("model_kind") or "")
            out_formal = int(rd.get("is_formal") or 0)
            if out_mk != runtime_bkind:
                unverified_claims = True
                integrity_issues.append(f"per_output_backend_kind_mismatch:out_{rd['output_id']}:{out_mk}!={runtime_bkind}")
            if out_formal != (1 if is_formal_flag else 0):
                unverified_claims = True
                integrity_issues.append(f"per_output_is_formal_mismatch:out_{rd['output_id']}")
            fin = str(rd["finish_reason"] or "").strip().lower()
            scope: dict[str, Any] = {}
            try:
                ps = json.loads(rd["context_scope_json"] or "{}")
                if isinstance(ps, dict):
                    scope = ps
            except Exception:
                complete_denominators = False
                integrity_issues.append(f"context_scope_json_corrupt:out_{rd['output_id']}")
            # Check scope identity metadata (incl. run_id binding!)
            expected_run_id = str(st.get("subject_run_id") or st.get("run_id") or "")
            if "run_id" in scope and expected_run_id and str(scope["run_id"] or "") != expected_run_id:
                unverified_claims = True
                per_output_binding_ok = False
                integrity_issues.append(f"per_output_scope_run_id_mismatch:out_{rd['output_id']}")
            if "model_kind" in scope and str(scope["model_kind"] or "") != runtime_bkind:
                unverified_claims = True
                per_output_binding_ok = False
                integrity_issues.append(f"per_output_scope_model_kind_mismatch:out_{rd['output_id']}")
            if "is_formal" in scope and bool(scope["is_formal"]) != is_formal_flag:
                unverified_claims = True
                per_output_binding_ok = False
                integrity_issues.append(f"per_output_scope_is_formal_mismatch:out_{rd['output_id']}")
            # Mandatory per-output binding for formal runs!
            if out_formal == 1:
                if not str(scope.get("run_id") or "") or (expected_run_id and str(scope.get("run_id") or "") != expected_run_id):
                    unverified_claims = True
                    per_output_binding_ok = False
                    integrity_issues.append(f"formal_output_missing_or_wrong_scope_run_id:out_{rd['output_id']}")
                if live_mf_audit is not None and str(scope.get("manifest_sha256") or "") != str(live_mf_audit.get("manifest_sha256") or ""):
                    unverified_claims = True
                    per_output_binding_ok = False
                    integrity_issues.append(f"formal_output_manifest_binding_mismatch:out_{rd['output_id']}")
                if str(scope.get("base_revision") or "") != ALLOWED_REVISION or str(scope.get("active_adapter") or "") != "v18":
                    unverified_claims = True
                    per_output_binding_ok = False
                    integrity_issues.append(f"formal_output_revision_or_adapter_binding_missing:out_{rd['output_id']}")
            # Mandatory stop-evidence keys on EVERY model_outputs row!
            miss_stop_k = [sk for sk in required_stop_keys if sk not in scope]
            if miss_stop_k:
                complete_denominators = False
                unverified_claims = True
                if fin in ("eos", "native_eos", "stop"):
                    unverified_stop_eos += 1
                integrity_issues.append(f"missing_stop_evidence_keys:out_{rd['output_id']}:{','.join(miss_stop_k)}")
            # Check lossless full_decoded_exact digest if stored
            if "full_decoded_exact" in scope and "full_decoded_exact_sha256" in scope:
                if _sha256_text(str(scope["full_decoded_exact"] or "")) != str(scope["full_decoded_exact_sha256"] or ""):
                    unexplained_loss += 1
                    complete_denominators = False
                    integrity_issues.append(f"full_decoded_exact_sha256_mismatch:out_{rd['output_id']}")
            if fin == "length" and scope.get("stop_cause") == "native_eos":
                length_masked += 1
            if scope.get("stop_cause") == "native_eos" and not _row_has_verified_eos(fin, scope):
                unverified_stop_eos += 1
                unverified_claims = True
                integrity_issues.append(f"unverified_native_eos_claim:out_{rd['output_id']}")
            if fin == "stop" and scope.get("stop_cause") == "native_eos":
                unverified_stop_eos += 1
                unverified_claims = True
            if out_formal == 1 and not ext_manifest_ok:
                unverified_claims = True
                integrity_issues.append(f"formal_output_without_verified_manifest:out_{rd['output_id']}")
            out_is_stub = (out_mk in ("", "none") or "stub" in out_mk.lower() or "test_" in out_mk.lower() or "qwen" in out_mk.lower())
            # Zero-token non-EOS technical pauses retain call cost in model_outputs/generation_attempts
            # but MUST NOT inflate `real_formal_model_outputs` (native zero-token EOS is counted separately!).
            is_zero_tok_non_eos_pause = (
                int(rd["tokens_count"] or 0) == 0
                and fin in ("machine_wall_limit", "paused_by_user", "stopped_by_user")
            )
            if (
                out_formal == 1
                and ext_manifest_ok
                and manifest_independent_authority_ok
                and real_shard_sizes_ok
                and not out_is_stub
                and not miss_stop_k
                and per_output_binding_ok
                and not is_zero_tok_non_eos_pause
            ):
                real_formal_out_count += 1

        inet_load_rows: dict[str, dict[str, Any]] = {}
        has_inet_li = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='load_instances'"
        ).fetchone()
        if has_inet_li:
            for lr in conn.execute("SELECT * FROM load_instances ORDER BY created_utc ASC, load_instance_id ASC").fetchall():
                inet_load_rows[str(lr["load_instance_id"])] = dict(lr)

        has_q = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='pending_subject_queue'"
        ).fetchone()
        if has_q:
            no_prog_v = int(st.get("pending_gen_no_progress_count", "0") or "0")
            q_act_v = int(summarize_subject_queue_counts(conn)["active"])
            if q_act_v > 0 and no_prog_v >= 3:
                q_starved = q_act_v

        # Exact structured delegation chain audit (NO 4-prefix heuristic, NO LIKE fuzzy match!).
        delegation_chain_audit: list[dict[str, Any]] = []
        outs_by_id = {int(r["output_id"]): dict(r) for r in out_rows}
        out_pre_gen_exps: list[tuple[int, str, set[int], int]] = []
        for r in out_rows:
            try:
                sc_o = json.loads(r["context_scope_json"] or "{}")
            except Exception:
                sc_o = {}
            pre_ids = {int(x) for x in (sc_o.get("pre_gen_effective_active_ctx_exp_ids") or [])}
            out_pre_gen_exps.append((int(r["output_id"]), str(r["utc"] or ""), pre_ids, int(r["tokens_count"] or 0)))

        er_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(explicit_requests)").fetchall()}
        ar_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(assistant_receipts)").fetchall()}
        er_extra = (
            ", emit_action, correlation_key, expires_utc"
            if {"emit_action", "correlation_key", "expires_utc"}.issubset(er_cols)
            else ", '' AS emit_action, '' AS correlation_key, '' AS expires_utc"
        )
        ar_extra = (
            ", correlation_key, content_sha256"
            if {"correlation_key", "content_sha256"}.issubset(ar_cols)
            else ", '' AS correlation_key, '' AS content_sha256"
        )
        req_rows = conn.execute(
            f"SELECT request_id, created_utc, origin, source_event_ref, verbatim_text, status{er_extra} FROM explicit_requests"
        ).fetchall()
        # Index subject experience deliveries strictly by exact selected_json.receipt_id + content_sha256!
        exact_receipt_exps: dict[tuple[str, str], list[dict[str, Any]]] = {}
        subj_exp_rows = conn.execute(
            "SELECT exp_id, consumed_by_subject, selected_json FROM experience_events WHERE lane='subject'"
        ).fetchall()
        for ser in subj_exp_rows:
            try:
                sel = json.loads(ser["selected_json"] or "{}")
            except Exception:
                sel = {}
            if isinstance(sel, dict) and sel.get("receipt_id") and sel.get("content_sha256"):
                exact_receipt_exps.setdefault((str(sel["receipt_id"]), str(sel["content_sha256"])), []).append(dict(ser))

        for qr in req_rows:
            if str(qr["origin"]) != "subject_explicit_channel":
                continue
            rid_s = str(qr["request_id"])
            req_utc = str(qr["created_utc"] or "")
            src_ref = str(qr["source_event_ref"] or "").strip()
            vtxt = str(qr["verbatim_text"] or "").strip()
            emit_action = str(qr["emit_action"] or "").strip()
            corr_key = str(qr["correlation_key"] or "").strip()
            exp_utc = str(qr["expires_utc"] or "").strip()
            opportunity_provided = (emit_action == "subject_out_of_band_send")
            not_expired = (not exp_utc) or (req_utc <= exp_utc)
            # Layer 1: exact origin + emit action + correlation key + status + expiry (NO keyword/prefix guessing!)
            layer1_auth = bool(
                opportunity_provided
                and str(qr["status"]) not in ("retracted", "cancelled", "rejected", "expired")
                and vtxt
                and corr_key
                and not_expired
            )
            # Layer 2: source_event_ref resolves to a REAL model_outputs row strictly at/before request time
            layer2_order = False
            if src_ref.startswith("output_"):
                try:
                    oid_ref = int(src_ref.split("output_", 1)[1])
                    src_out = outs_by_id.get(oid_ref)
                    if src_out is not None and req_utc >= str(src_out.get("utc") or ""):
                        if target_mode != "release" or int(src_out.get("is_formal") or 0) == 1:
                            layer2_order = True
                except Exception:
                    layer2_order = False
            # Layer 3: receipt + diagnostic_inbox + correlation_key exact match
            rc_row = conn.execute(
                f"SELECT receipt_id, created_utc, executor, status, error, not_consumed_by_9b, findings_text{ar_extra} FROM assistant_receipts WHERE request_id=?",
                (rid_s,),
            ).fetchone()
            inbox_row = (
                conn.execute(
                    "SELECT inbox_id FROM diagnostic_inbox WHERE request_id=? AND receipt_id=?",
                    (rid_s, str(rc_row["receipt_id"])),
                ).fetchone()
                if rc_row is not None
                else None
            )
            layer3_delivered = bool(
                rc_row is not None
                and inbox_row is not None
                and str(qr["status"]) == "completed"
                and bool(corr_key)
                and str(rc_row["correlation_key"] or "") == corr_key
            )
            # Layer 4: executed OK with valid order (rc_utc >= req_utc)
            layer4_executed = bool(
                rc_row is not None
                and str(rc_row["status"]) == "ok"
                and not str(rc_row["error"] or "")
                and bool(str(rc_row["executor"] or "").strip())
                and str(rc_row["created_utc"] or "") >= req_utc
            )
            if str(qr["status"]) == "completed" and (rc_row is None or inbox_row is None):
                dropped_receipts += 1
            # Layer 5: exact delivered content matched in experience_events (and backed by subject DB later below!)
            layer5_content_delivered = False
            reply_exp_id = None
            not_consumed_flag_contradiction = False
            if rc_row is not None:
                rc_id_s = str(rc_row["receipt_id"])
                rc_sha = str(rc_row["content_sha256"] or _sha256_text(str(rc_row["findings_text"] or "")))
                matches = exact_receipt_exps.get((rc_id_s, rc_sha), [])
                consumed_matches = [m for m in matches if int(m["consumed_by_subject"] or 0) == 1]
                if consumed_matches:
                    reply_exp_id = int(consumed_matches[0]["exp_id"])
                    if int(rc_row["not_consumed_by_9b"] or 0) == 1:
                        not_consumed_flag_contradiction = True
                        unverified_claims = True
                        integrity_issues.append(f"not_consumed_flag_contradicts_consumption:{rc_id_s}")
                    else:
                        layer5_content_delivered = True
            # Layer 6 (separate from Layer 5): entered subsequent effective range & subsequent text generated
            layer6_in_ctx = False
            subsequent_text_generated = False
            if rc_row is not None:
                rc_utc = str(rc_row["created_utc"] or "")
                for _o_id, o_utc, pre_set, tok_c in out_pre_gen_exps:
                    if o_utc >= rc_utc:
                        if tok_c > 0:
                            subsequent_text_generated = True
                        if reply_exp_id is not None and reply_exp_id in pre_set:
                            layer6_in_ctx = True
            all_6_ok = bool(
                is_formal_flag
                and real_formal_out_count > 0
                and layer1_auth
                and layer2_order
                and layer3_delivered
                and layer4_executed
                and layer5_content_delivered
                and layer6_in_ctx
                and not not_consumed_flag_contradiction
            )
            delegation_chain_audit.append({
                "request_id": rid_s,
                "opportunity_status": "provided" if opportunity_provided else "opportunity_not_provided",
                "correlation_key_present": bool(corr_key),
                "layer1_authorized_exact": layer1_auth,
                "layer2_request_after_valid_source_output": layer2_order,
                "layer3_inbox_delivered": layer3_delivered,
                "layer4_executed_verified": layer4_executed,
                "layer5_delivered_content_exact": layer5_content_delivered,
                "layer6_entered_subsequent_effective_range": layer6_in_ctx,
                "subsequent_text_generated": subsequent_text_generated,
                "not_consumed_flag_contradiction": not_consumed_flag_contradiction,
                "reply_exp_id": reply_exp_id,
                "counts_as_autonomous_positive": all_6_ok,
            })
            if all_6_ok:
                pos_count += 1
            else:
                evidence_gaps.append(f"unverified_subject_request_excluded:{rid_s}")

        fake_success = int(
            conn.execute(
                "SELECT COUNT(*) FROM assistant_receipts WHERE status='ok' AND error != ''"
            ).fetchone()[0]
        )
        dropped_receipts = max(
            dropped_receipts,
            int(
                conn.execute(
                    "SELECT COUNT(*) FROM explicit_requests er WHERE er.status='completed' "
                    "AND NOT EXISTS (SELECT 1 FROM assistant_receipts ar WHERE ar.request_id=er.request_id)"
                ).fetchone()[0]
            ),
        )
    finally:
        conn.close()

    # Cross-verify subject/free_life.sqlite3 (NO fake defaults!)
    declared_seeds: Any = None
    effective_seeds: Any = None
    per_call_cap: Any = None
    total_cap: Any = None
    hourly_cap: Any = None
    cooldown_ticks = 0
    requires_refill = False
    if not subj_db.is_file():
        complete_denominators = False
        dropped_state = True
        integrity_issues.append("missing_subject_free_life_sqlite3")
    else:
        sc = _ro_connect(subj_db)
        try:
            meta_rows = sc.execute("SELECT key, value_text, value_blob FROM meta").fetchall()
            meta_txt = {str(r["key"]): r["value_text"] for r in meta_rows}
            meta_blob = {str(r["key"]): r["value_blob"] for r in meta_rows}
            miss_meta = [k for k in REQUIRED_FREE_META_KEYS if k not in meta_txt or meta_txt[k] is None]
            if miss_meta:
                dropped_state = True
                complete_denominators = False
                integrity_issues.append(f"missing_free_meta:{','.join(miss_meta)}")

            # Verify identity_sha256 & config_sha256 recompute cleanly (catches same-length tamper!)
            free_ident: dict[str, Any] = {}
            cfg: dict[str, Any] = {}
            if meta_txt.get("identity_json"):
                try:
                    free_ident = json.loads(meta_txt["identity_json"])
                    if _canonical_sha256(free_ident) != str(meta_txt.get("identity_sha256") or ""):
                        dropped_state = True
                        complete_denominators = False
                        integrity_issues.append("free_identity_sha256_mismatch")
                except Exception:
                    dropped_state = True
                    complete_denominators = False
                    integrity_issues.append("free_identity_json_corrupt")
            if meta_txt.get("config_json"):
                try:
                    cfg = json.loads(meta_txt["config_json"])
                    if _canonical_sha256(cfg) != str(meta_txt.get("config_sha256") or ""):
                        dropped_state = True
                        complete_denominators = False
                        integrity_issues.append("free_config_sha256_mismatch")
                except Exception:
                    dropped_state = True
                    complete_denominators = False
                    integrity_issues.append("free_config_json_corrupt")

            # Strict canonical *_seed_init keys (zero *_seed alias fallback!)
            if isinstance(cfg, dict) and all(_is_strict_int(cfg.get(k)) for k in CANONICAL_SEED_KEYS):
                declared_seeds = {k: int(cfg[k]) for k in CANONICAL_SEED_KEYS}
            else:
                integrity_issues.append("missing_canonical_seed_init_keys_in_config_json")

            # Validate REAL PCG64 RNG states (rejects empty `{}` / corrupt!)
            rng_parsed: dict[str, dict[str, Any]] = {}
            for rk in ("decode_rng_state_json", "noise_rng_state_json", "gate_rng_state_json"):
                ok_r, st_r = _validate_pcg64_state(meta_txt.get(rk))
                if not ok_r or st_r is None:
                    dropped_state = True
                    integrity_issues.append(f"invalid_pcg64_rng:{rk}")
                else:
                    rng_parsed[rk] = st_r

            # Read effective_seeds_json (canonical *_seed_init keys!)
            eff_txt = st.get("effective_seeds_json", "")
            if eff_txt:
                try:
                    eff_raw = json.loads(eff_txt)
                    if isinstance(eff_raw, dict) and all(_is_strict_int(eff_raw.get(k)) for k in CANONICAL_SEED_KEYS):
                        effective_seeds = {k: int(eff_raw[k]) for k in CANONICAL_SEED_KEYS}
                    else:
                        integrity_issues.append("effective_seeds_json_missing_seed_init_keys")
                except Exception:
                    integrity_issues.append("effective_seeds_json_corrupt")

            # Verify initial PCG64 states literally match declared *_seed_init when zero steps elapsed!
            try:
                next_gen_seq = int(meta_txt.get("next_gen_seq") or "-1")
                tot_perc = int(meta_txt.get("total_tokens_perceived") or "-1")
                tot_gen = int(meta_txt.get("total_tokens_generated") or "-1")
                ctx_start = int(meta_txt.get("context_start_abs_pos") or "-1")
                if next_gen_seq < 0 or tot_perc < 0 or tot_gen < 0 or ctx_start < 0:
                    dropped_state = True
                    integrity_issues.append("negative_or_missing_free_counters")
                active_ids = json.loads(meta_txt.get("active_context_token_ids_json") or "null")
                if not isinstance(active_ids, list) or not all(_is_strict_int(x) for x in active_ids):
                    dropped_state = True
                    integrity_issues.append("invalid_active_context_token_ids_json")
            except Exception:
                dropped_state = True
                integrity_issues.append("corrupt_free_state_counters")
                next_gen_seq = -1
                tot_perc = -1
                tot_gen = -1

            tl_cnt = int(sc.execute("SELECT COUNT(*) FROM timeline").fetchone()[0])
            pg_txt = str(meta_txt.get("pending_generation_json") or "").strip()
            if pg_txt:
                try:
                    pg_obj = json.loads(pg_txt)
                    if not isinstance(pg_obj, dict) or not _is_strict_int(pg_obj.get("gen_seq")) or not isinstance(pg_obj.get("emitted_token_ids"), list):
                        dropped_state = True
                        integrity_issues.append("corrupt_pending_generation_json")
                    elif next_gen_seq >= 0 and int(pg_obj["gen_seq"]) < next_gen_seq:
                        dropped_state = True
                        integrity_issues.append("pending_gen_seq_behind_next_gen_seq")
                except Exception:
                    dropped_state = True
                    integrity_issues.append("pending_generation_json_unparseable")

            if (
                declared_seeds is not None
                and len(rng_parsed) == 3
                and next_gen_seq == 0
                and tot_perc == 0
                and tot_gen == 0
                and not pg_txt
                and tl_cnt == 0
            ):
                for sk, rk in (
                    ("decode_seed_init", "decode_rng_state_json"),
                    ("noise_seed_init", "noise_rng_state_json"),
                    ("gate_seed_init", "gate_rng_state_json"),
                ):
                    expected_rng = np.random.PCG64(int(declared_seeds[sk])).state
                    if rng_parsed[rk] != expected_rng:
                        integrity_issues.append(f"initial_rng_mismatch:{sk}")
                        effective_seeds = None  # Force seed gate FAIL!

            # Validate SNN & Assoc NPZ blobs are real finite arrays + running entity dims for formal!
            if not _validate_npz_blob(meta_blob.get("snn_arrays_blob"), REQUIRED_SNN_ARRAY_KEYS):
                dropped_state = True
                integrity_issues.append("invalid_snn_arrays_blob")
            if not _validate_npz_blob(meta_blob.get("assoc_arrays_blob"), REQUIRED_ASSOC_ARRAY_KEYS):
                dropped_state = True
                integrity_issues.append("invalid_assoc_arrays_blob")
            elif isinstance(meta_blob.get("assoc_arrays_blob"), (bytes, bytearray)):
                try:
                    with np.load(io.BytesIO(bytes(meta_blob["assoc_arrays_blob"])), allow_pickle=False) as za:
                        m_shape = tuple(int(d) for d in za["m_mat"].shape)
                    if is_formal_flag:
                        if len(m_shape) == 2 and m_shape[1] == 4096:
                            running_entity_dims_ok = True
                        else:
                            unverified_claims = True
                            integrity_issues.append(f"running_entity_hidden_dim_mismatch:{m_shape}")
                except Exception:
                    dropped_state = True
                    integrity_issues.append("assoc_arrays_shape_unreadable")
            if is_formal_flag:
                # NEVER trust a bare self-declared `real_hardware_verified=True` boolean!
                # Recompute invariant proof hash, load_instance attestation hash, cross-DB parity,
                # and bind every formal model_outputs row to a verified load_instance_id.
                if ident_obj.get("real_hardware_verified") is True:
                    unverified_claims = True
                    integrity_issues.append("unverified_bare_real_hardware_flag_rejected")
                id_q = ident_obj.get("quantization") if isinstance(ident_obj.get("quantization"), dict) else {}
                p_devs = [str(d).lower() for d in (ident_obj.get("param_devices") or [])] if isinstance(ident_obj.get("param_devices"), list) else []
                if ident_obj.get("hidden_size") != 4096 or ident_obj.get("vocab_size") != 64000 or ident_obj.get("num_hidden_layers") != 48:
                    unverified_claims = True
                    integrity_issues.append(
                        f"formal_identity_dims_missing_or_wrong:h={ident_obj.get('hidden_size')},l={ident_obj.get('num_hidden_layers')},v={ident_obj.get('vocab_size')}"
                    )
                if str(id_q.get("bnb_4bit_compute_dtype") or "").strip().lower().replace("torch.", "") != "float16":
                    unverified_claims = True
                    integrity_issues.append(f"formal_compute_dtype_not_float16:{id_q.get('bnb_4bit_compute_dtype')!r}")
                if not p_devs or not all("cuda" in d for d in p_devs):
                    unverified_claims = True
                    integrity_issues.append("missing_or_non_cuda_param_devices")

                subj_load_rows: dict[str, dict[str, Any]] = {}
                has_subj_li = sc.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='load_instances'"
                ).fetchone()
                if has_subj_li:
                    for lr in sc.execute("SELECT * FROM load_instances ORDER BY created_utc ASC, load_instance_id ASC").fetchall():
                        subj_load_rows[str(lr["load_instance_id"])] = dict(lr)

                verified_load_ids: dict[str, str] = {}
                if not inet_load_rows or not subj_load_rows:
                    unverified_claims = True
                    integrity_issues.append("missing_load_instance_attestations")
                else:
                    all_lids = sorted(set(inet_load_rows.keys()) | set(subj_load_rows.keys()))
                    for lid in all_lids:
                        if lid not in inet_load_rows or lid not in subj_load_rows:
                            unverified_claims = True
                            integrity_issues.append(f"cross_db_load_instance_missing:{lid}")
                            continue
                        ir = inet_load_rows[lid]
                        sr = subj_load_rows[lid]
                        if ir["attestation_sha256"] != sr["attestation_sha256"] or ir["attestation_json"] != sr["attestation_json"]:
                            unverified_claims = True
                            integrity_issues.append(f"cross_db_load_instance_mismatch:{lid}")
                            continue
                        try:
                            lrec = json.loads(ir["attestation_json"])
                            if not isinstance(lrec, dict):
                                raise ValueError("not_dict")
                        except Exception:
                            unverified_claims = True
                            integrity_issues.append(f"load_instance_attestation_corrupt:{lid}")
                            continue
                        re_att = compute_load_attestation_sha256(lrec)
                        if re_att != str(lrec.get("attestation_sha256") or "") or re_att != str(ir["attestation_sha256"]):
                            unverified_claims = True
                            integrity_issues.append(f"load_instance_attestation_sha256_mismatch:{lid}")
                            continue
                        l_schema = str(lrec.get("proof_schema") or "").strip()
                        if l_schema not in (LOAD_ATTESTATION_SCHEMA_LEGACY_V1, LOAD_ATTESTATION_SCHEMA_V2):
                            unverified_claims = True
                            integrity_issues.append(f"load_instance_unsupported_schema:{lid}:{l_schema}")
                            continue
                        ra = lrec.get("runtime_attestation")
                        if not isinstance(ra, dict):
                            unverified_claims = True
                            integrity_issues.append(f"load_instance_missing_runtime_attestation:{lid}")
                            continue
                        re_inv = compute_invariant_runtime_proof_sha256(ra)
                        if re_inv != str(ra.get("invariant_runtime_proof_sha256") or "") or re_inv != str(lrec.get("invariant_runtime_proof_sha256") or ""):
                            unverified_claims = True
                            integrity_issues.append(f"load_instance_invariant_proof_mismatch:{lid}")
                            continue
                        rq = ra.get("quantization") if isinstance(ra.get("quantization"), dict) else {}
                        rpdevs = [str(d).lower() for d in (ra.get("param_devices") or [])] if isinstance(ra.get("param_devices"), list) else []
                        load_ok = bool(
                            l_schema in (LOAD_ATTESTATION_SCHEMA_LEGACY_V1, LOAD_ATTESTATION_SCHEMA_V2)
                            and lrec.get("repo_id") == ALLOWED_REPO_ID
                            and lrec.get("revision") == ALLOWED_REVISION
                            and lrec.get("baseline_sha256") == BASELINE_SHA256
                            and lrec.get("synthetic_fixture") is not True
                            and ra.get("synthetic_fixture") is not True
                            and ra.get("cuda_available") is True
                            and bool(str(ra.get("cuda_device_name") or "").strip())
                            and bool(rpdevs) and all("cuda" in d for d in rpdevs)
                            and ra.get("hidden_size") == 4096
                            and ra.get("num_hidden_layers") == 48
                            and ra.get("vocab_size") == 64000
                            and ra.get("trainable_tensors") == 0
                            and ra.get("model_eval") is True
                            and ra.get("active_adapters") == ["v18"]
                            and _is_strict_int(ra.get("lora_param_count")) and int(ra["lora_param_count"]) > 0
                            and _is_strict_int(ra.get("linear4bit_module_count")) and int(ra["linear4bit_module_count"]) > 0
                            and ra.get("is_loaded_in_4bit") is True
                            and rq.get("load_in_4bit") is True
                            and str(rq.get("bnb_4bit_quant_type") or "").strip().lower() == "nf4"
                            and rq.get("bnb_4bit_use_double_quant") is True
                            and str(rq.get("bnb_4bit_compute_dtype") or "").strip().lower().replace("torch.", "") == "float16"
                        )
                        if not load_ok:
                            unverified_claims = True
                            integrity_issues.append(f"load_instance_live_proof_failed:{lid}")
                            continue
                        if str(lrec.get("model_identity_sha256") or "") != str(meta_txt.get("identity_sha256") or ""):
                            unverified_claims = True
                            integrity_issues.append(f"load_instance_identity_binding_mismatch:{lid}")
                            continue
                        # Order 50 (a): strict cross-run provenance binding (kills whole-run proof swap!)
                        expected_run_id = str(meta_txt.get("run_id") or "")
                        inet_run_id_s = str(st.get("subject_run_id") or "")
                        if (
                            not expected_run_id
                            or str(lrec.get("run_id") or "") != expected_run_id
                            or str(ir.get("run_id") or "") != expected_run_id
                            or str(sr.get("run_id") or "") != expected_run_id
                            or (inet_run_id_s and inet_run_id_s != expected_run_id)
                        ):
                            unverified_claims = True
                            integrity_issues.append(f"load_instance_run_id_mismatch:{lid}")
                            continue
                        if (
                            int(ir.get("pid") or -1) != int(sr.get("pid") or -2)
                            or int(ir.get("pid") or -1) != int(lrec.get("pid") or -3)
                            or str(ir.get("mode") or "") != str(sr.get("mode") or "")
                            or str(ir.get("mode") or "") != str(lrec.get("mode") or "")
                            or str(ir.get("identity_sha256") or "") != str(sr.get("identity_sha256") or "")
                            or str(ir.get("identity_sha256") or "") != str(lrec.get("model_identity_sha256") or "")
                        ):
                            unverified_claims = True
                            integrity_issues.append(f"load_instance_row_field_mismatch:{lid}")
                            continue
                        subj_nonce = str(meta_txt.get("run_genesis_nonce") or "")
                        inet_nonce = str(st.get("subject_run_genesis_nonce") or "")
                        lrec_nonce = str(lrec.get("run_genesis_nonce") or "")
                        if l_schema == LOAD_ATTESTATION_SCHEMA_V2:
                            if not (subj_nonce and inet_nonce and lrec_nonce and subj_nonce == inet_nonce == lrec_nonce):
                                unverified_claims = True
                                integrity_issues.append(f"load_instance_run_genesis_nonce_mismatch:{lid}")
                                continue
                        elif subj_nonce or inet_nonce or lrec_nonce:
                            if not (subj_nonce and inet_nonce and lrec_nonce and subj_nonce == inet_nonce == lrec_nonce):
                                unverified_claims = True
                                integrity_issues.append(f"load_instance_run_genesis_nonce_mismatch:{lid}")
                                continue
                        if live_mf_audit is not None and str(lrec.get("manifest_sha256") or "") != str(live_mf_audit.get("manifest_sha256") or ""):
                            unverified_claims = True
                            integrity_issues.append(f"load_instance_manifest_binding_mismatch:{lid}")
                            continue
                        verified_load_ids[lid] = re_att

                # Classify explicit schema generation: legacy_v1_readonly vs v2_genesis_bound vs mixed_invalid!
                seen_schemas: set[str] = set()
                for ir_s in inet_load_rows.values():
                    try:
                        seen_schemas.add(str(json.loads(ir_s["attestation_json"]).get("proof_schema") or ""))
                    except Exception:
                        seen_schemas.add("corrupt")
                if seen_schemas == {LOAD_ATTESTATION_SCHEMA_V2}:
                    archive_schema_version = "v2_genesis_bound"
                elif seen_schemas == {LOAD_ATTESTATION_SCHEMA_LEGACY_V1}:
                    has_v2_anchor_hint = bool(
                        str(meta_txt.get("run_genesis_schema") or "").strip() == RUN_GENESIS_SCHEMA_V2
                        or sc.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='run_genesis_anchor'").fetchone() is not None
                    )
                    if has_v2_anchor_hint:
                        # Hard rule (r16): v2 anchor archive carrying legacy v1 proof is rejected by BOTH release AND research_closeout!
                        archive_schema_version = "v2_with_legacy_v1_proof_invalid"
                        unverified_claims = True
                        integrity_issues.append("v2_anchor_with_legacy_v1_proof_rejected")
                    else:
                        archive_schema_version = "legacy_v1_readonly"
                        if target_mode == "release":
                            unverified_claims = True
                            integrity_issues.append("legacy_v1_readonly_cannot_release")
                        else:
                            evidence_gaps.append("legacy_v1_readonly_archive")
                elif len(seen_schemas) > 1:
                    archive_schema_version = "mixed_invalid"
                    unverified_claims = True
                    integrity_issues.append(f"mixed_load_attestation_schemas:{sorted(seen_schemas)}")
                else:
                    archive_schema_version = "unknown"

                # Bind every formal output row strictly to its recorded verified load instance AND run_id/nonce!
                expected_run_id_out = str(meta_txt.get("run_id") or "")
                expected_nonce_out = str(meta_txt.get("run_genesis_nonce") or "")
                if out_rows:
                    for mo_r in out_rows:
                        if int(mo_r["is_formal"] or 0) != 1:
                            continue
                        try:
                            msc = json.loads(mo_r["context_scope_json"] or "{}")
                        except Exception:
                            msc = {}
                        o_lid = str(msc.get("load_instance_id") or "")
                        o_lsha = str(msc.get("load_attestation_sha256") or "")
                        o_run = str(msc.get("run_id") or "")
                        o_nonce = str(msc.get("run_genesis_nonce") or "")
                        if not o_lid or o_lid not in verified_load_ids or o_lsha != verified_load_ids[o_lid]:
                            unverified_claims = True
                            per_output_binding_ok = False
                            integrity_issues.append(f"formal_output_missing_or_wrong_load_instance_binding:out_{mo_r['output_id']}")
                        elif expected_run_id_out and o_run != expected_run_id_out:
                            unverified_claims = True
                            per_output_binding_ok = False
                            integrity_issues.append(f"formal_output_run_id_mismatch:out_{mo_r['output_id']}")
                        elif (expected_nonce_out or o_nonce) and o_nonce != expected_nonce_out:
                            unverified_claims = True
                            per_output_binding_ok = False
                            integrity_issues.append(f"formal_output_run_genesis_nonce_mismatch:out_{mo_r['output_id']}")
                real_gpu_attestation_ok = bool(
                    verified_load_ids
                    and per_output_binding_ok
                    and len(verified_load_ids) == len(inet_load_rows) == len(subj_load_rows)
                    and ident_obj.get("real_hardware_verified") is not True
                )

            # Limits strictly from config_json
            if isinstance(cfg, dict):
                per_call_cap = cfg.get("per_call_token_cap") or cfg.get("max_new_tokens")
                total_cap = cfg.get("total_expr_token_cap")
                hourly_cap = cfg.get("hourly_call_cap")
                if cfg.get("cooldown_ticks") is not None:
                    cooldown_ticks = int(cfg["cooldown_ticks"])
                if cfg.get("token_cap_enabled") is True and per_call_cap is None:
                    per_call_cap = "enabled_unspecified"
                requires_refill = bool(cfg.get("requires_manual_budget_refill", False))

            # Cross-DB bidirectional check 1: experience_events <-> external_events
            ext_rows = sc.execute(
                "SELECT event_id, status, consumed_tokens, error FROM external_events"
            ).fetchall()
            ext_by_id = {str(r["event_id"]): dict(r) for r in ext_rows}
            for eid, er in exp_by_id.items():
                if str(er["lane"]) == "subject" and int(er["consumed_by_subject"] or 0) == 1:
                    ev = ext_by_id.get(f"web_exp_{eid}")
                    if ev is None:
                        false_consumed += 1
                        complete_denominators = False
                        integrity_issues.append(f"consumed_missing_in_subject_external_events:web_exp_{eid}")
                    elif str(ev["status"]) != "consumed" or int(ev["consumed_tokens"] or 0) <= 0:
                        false_consumed += 1
                        complete_denominators = False
                        integrity_issues.append(f"consumed_zero_or_pending_in_subject_db:web_exp_{eid}")
            for ev_id, ev in ext_by_id.items():
                if ev_id.startswith("web_exp_") and str(ev["status"]) == "consumed":
                    try:
                        eid_num = int(ev_id.split("web_exp_", 1)[1])
                    except Exception:
                        continue
                    er = exp_by_id.get(eid_num)
                    if er is None:
                        complete_denominators = False
                        dropped_state = True
                        integrity_issues.append(f"subject_consumed_missing_in_internet_db:{ev_id}")
                    elif int(er["consumed_by_subject"] or 0) != 1:
                        complete_denominators = False
                        integrity_issues.append(f"cross_db_consumed_flag_mismatch:{ev_id}")

            # Verify immutable run_genesis_anchor chain (v2) vs explicit legacy v1 readonly!
            meta_gsch = str(meta_txt.get("run_genesis_schema") or "").strip()
            meta_gnonce = str(meta_txt.get("run_genesis_nonce") or "").strip()
            meta_gbind = str(meta_txt.get("run_genesis_binding_sha256") or "").strip()
            has_anchor_tbl = sc.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='run_genesis_anchor'"
            ).fetchone()
            if meta_gsch == RUN_GENESIS_SCHEMA_V2 or has_anchor_tbl:
                if not has_anchor_tbl:
                    unverified_claims = True
                    integrity_issues.append("missing_run_genesis_anchor_table")
                else:
                    anc = sc.execute("SELECT * FROM run_genesis_anchor WHERE anchor_id=1").fetchone()
                    if anc is None:
                        unverified_claims = True
                        integrity_issues.append("missing_run_genesis_anchor_row")
                    else:
                        if (
                            str(anc["run_id"]) != str(meta_txt.get("run_id") or "")
                            or str(anc["run_genesis_nonce"]) != meta_gnonce
                            or str(anc["identity_sha256"]) != str(meta_txt.get("identity_sha256") or "")
                            or str(anc["created_utc"]) != str(meta_txt.get("created_utc") or "")
                            or str(anc["binding_sha256"]) != meta_gbind
                        ):
                            unverified_claims = True
                            integrity_issues.append("run_genesis_anchor_tamper_mismatch")
                        ok_gc, rsn_gc = verify_run_genesis_chain(
                            run_id=str(anc["run_id"]),
                            run_genesis_nonce=str(anc["run_genesis_nonce"]),
                            identity_sha256=str(anc["identity_sha256"]),
                            created_utc=str(anc["created_utc"]),
                            expected_binding_sha256=str(anc["binding_sha256"]),
                            schema=str(anc["schema_version"]),
                        )
                        if not ok_gc:
                            unverified_claims = True
                            integrity_issues.append(f"run_genesis_chain_invalid:{rsn_gc}")
                        if archive_schema_version == "unknown":
                            archive_schema_version = "v2_genesis_bound"
            elif not meta_gnonce:
                if archive_schema_version == "unknown":
                    archive_schema_version = "legacy_v1_readonly"
                if target_mode == "release":
                    unverified_claims = True
                    integrity_issues.append("legacy_v1_readonly_cannot_release")

            # Cross-DB retraction conflict check (no orphaned `in_progress`, partial retraction must keep consumed_tokens!)
            ic_r = _ro_connect(inet_db)
            try:
                has_pq_chk = ic_r.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='pending_subject_queue'").fetchone()
                if has_pq_chk:
                    for qr_c in ic_r.execute(
                        "SELECT original_exp_id, event_key, status, retracted, consumed_tokens FROM pending_subject_queue WHERE retracted=1 OR status IN ('skipped_retracted','partial_retracted')"
                    ).fetchall():
                        ek_c = str(qr_c["event_key"])
                        sev_c = ext_by_id.get(ek_c)
                        if sev_c is not None:
                            s_st = str(sev_c.get("status") or "")
                            s_ct = int(sev_c.get("consumed_tokens") or 0)
                            if s_st == "in_progress":
                                complete_denominators = False
                                unverified_claims = True
                                msg = f"retraction_orphan_in_progress:{ek_c}"
                                retraction_conflict_issues.append(msg)
                                integrity_issues.append(msg)
                            elif s_ct > 0 and str(qr_c["status"]) == "skipped_retracted":
                                complete_denominators = False
                                unverified_claims = True
                                msg = f"partial_consumed_erased_as_skipped_retracted:{ek_c}"
                                retraction_conflict_issues.append(msg)
                                integrity_issues.append(msg)
            finally:
                ic_r.close()

            # Cross-DB identity & run_genesis_nonce CONTENT consistency check (always runs, even when utterances == 0!)
            if str(meta_txt.get("is_formal") or "0") != ("1" if is_formal_flag else "0"):
                unverified_claims = True
                integrity_issues.append("cross_db_is_formal_mismatch")
            if str(meta_txt.get("backend_kind") or "") != str(st.get("backend_kind") or ""):
                unverified_claims = True
                integrity_issues.append("cross_db_backend_kind_mismatch")
            if st.get("subject_run_id") and str(meta_txt.get("run_id") or "") != str(st.get("subject_run_id")):
                unverified_claims = True
                integrity_issues.append("cross_db_run_id_mismatch")
            if st.get("run_id") and str(meta_txt.get("run_id") or "") != str(st.get("run_id")):
                unverified_claims = True
                integrity_issues.append("cross_db_runtime_run_id_mismatch")
            sn_chk = str(meta_txt.get("run_genesis_nonce") or "")
            in_chk = str(st.get("subject_run_genesis_nonce") or "")
            if (sn_chk or in_chk) and sn_chk != in_chk:
                unverified_claims = True
                integrity_issues.append("cross_db_run_genesis_nonce_mismatch")
            if isinstance(free_ident, dict) and isinstance(ident_obj, dict) and free_ident and ident_obj:
                for ik in (
                    "backend_kind",
                    "is_formal",
                    "repo_id",
                    "revision",
                    "active_adapters",
                    "quantization",
                    "manifest_sha256",
                    "base_files_sha256",
                    "adapter_files_sha256",
                    "verified_on_loaded_object",
                ):
                    if (ik in free_ident or ik in ident_obj) and free_ident.get(ik) != ident_obj.get(ik):
                        unverified_claims = True
                        integrity_issues.append(f"cross_db_identity_content_mismatch:{ik}")

            # Verify every reply_exp_id credited in delegation_chain_audit is backed by subject.external_events consumed_tokens > 0!
            for da in delegation_chain_audit:
                r_eid = da.get("reply_exp_id")
                if r_eid is not None and da.get("layer5_delivered_content_exact"):
                    sev = ext_by_id.get(f"web_exp_{int(r_eid)}")
                    if sev is None or str(sev.get("status")) != "consumed" or int(sev.get("consumed_tokens") or 0) <= 0:
                        da["layer5_delivered_content_exact"] = False
                        if da["counts_as_autonomous_positive"]:
                            da["counts_as_autonomous_positive"] = False
                            pos_count = max(0, pos_count - 1)
                        integrity_issues.append(f"delegation_reply_not_consumed_in_subject_db:exp_{r_eid}")

            # Cross-DB bidirectional check 2: utterances <-> model_outputs
            # Valid paused in-flight segments matching `pending_generation_json` are DEFERRED (NOT orphans!).
            pg_valid_obj: dict[str, Any] | None = None
            pg_raw_s = str(meta_txt.get("pending_generation_json") or "").strip()
            if pg_raw_s:
                try:
                    tmp_pg = json.loads(pg_raw_s)
                    if isinstance(tmp_pg, dict) and _is_strict_int(tmp_pg.get("gen_seq")) and isinstance(tmp_pg.get("emitted_token_ids"), list):
                        pg_valid_obj = tmp_pg
                except Exception:
                    pg_valid_obj = None
            valid_pause_set = frozenset({"machine_wall_limit", "paused_by_user", "stopped_by_user"})
            native_eos_zero_tokens_count = 0
            u_rows = sc.execute(
                "SELECT gen_seq, finish_reason, output_token_ids_json, raw_output_text, writeback_count, hook_json FROM utterances ORDER BY gen_seq ASC"
            ).fetchall()
            total_utt = len(u_rows)
            u_gen_seqs = {int(ur["gen_seq"]) for ur in u_rows}
            for mo_gseq in sorted(outs_by_gen.keys()):
                if mo_gseq in u_gen_seqs:
                    continue
                mo_list_in = outs_by_gen[mo_gseq]
                matched_inflight = False
                if (
                    pg_valid_obj is not None
                    and int(pg_valid_obj["gen_seq"]) == mo_gseq
                    and str(pg_valid_obj.get("pause_reason") or "") in valid_pause_set
                    and pg_valid_obj.get("forced_stop") is True
                    and pg_valid_obj.get("matched_stop_token_id") is None
                    and str(meta_txt.get("run_state") or "") != "failed_halted"
                ):
                    pg_ids = [int(x) for x in pg_valid_obj["emitted_token_ids"] if _is_strict_int(x)]
                    pg_sha = _sha256_text(json.dumps(pg_ids))
                    in_seg = []
                    for m in mo_list_in:
                        try:
                            ms = json.loads(m["context_scope_json"] or "{}")
                        except Exception:
                            ms = {}
                        if isinstance(ms, dict) and "prev_ids_len" in ms and "total_token_ids_len" in ms:
                            in_seg.append((int(ms["prev_ids_len"]), int(ms["total_token_ids_len"]), int(m["tokens_count"] or 0), m, ms))
                    in_seg.sort(key=lambda t: (t[0], t[1]))
                    contig_ok = bool(in_seg) and in_seg[0][0] == 0
                    prev_e = 0
                    for p_len, t_len, d_cnt, _mr, _msr in in_seg:
                        if p_len != prev_e or d_cnt != (t_len - p_len):
                            contig_ok = False
                        prev_e = t_len
                    last_in_sc = in_seg[-1][4] if in_seg else {}
                    last_in_fin = str(in_seg[-1][3]["finish_reason"] or "").strip().lower() if in_seg else ""
                    pg_reason = str(pg_valid_obj.get("pause_reason") or "")
                    reason_match = (last_in_fin == pg_reason) or (str(last_in_sc.get("stop_cause") or "") == pg_reason)
                    if (
                        contig_ok
                        and prev_e == len(pg_ids)
                        and str(last_in_sc.get("total_token_ids_sha256") or "") == pg_sha
                        and reason_match
                        and last_in_sc.get("forced_stop") is True
                        and last_in_sc.get("matched_stop_token_id") is None
                    ):
                        matched_inflight = True
                        in_flight_pending_gen_seqs.append(mo_gseq)
                if not matched_inflight:
                    unexplained_loss += 1
                    complete_denominators = False
                    integrity_issues.append(f"orphan_model_output_missing_utterance:gen_{mo_gseq}")
            max_u_seq = -1
            for ur in u_rows:
                gseq = int(ur["gen_seq"])
                max_u_seq = max(max_u_seq, gseq)
                try:
                    tids = json.loads(ur["output_token_ids_json"] or "[]")
                except Exception:
                    tids = []
                    complete_denominators = False
                    integrity_issues.append(f"utterance_token_ids_corrupt:gen_{gseq}")
                if is_formal_flag and isinstance(tids, list) and any((not _is_strict_int(t) or t < 0 or t >= 64000) for t in tids):
                    unverified_claims = True
                    integrity_issues.append(f"formal_utterance_token_id_out_of_vocab:gen_{gseq}")
                if str(ur["finish_reason"]) == "eos" and int(ur["writeback_count"]) != len(tids):
                    unexplained_loss += 1
                    complete_denominators = False
                    integrity_issues.append(f"utterance_writeback_mismatch:gen_{gseq}")
                mo_list = outs_by_gen.get(gseq)
                if not mo_list:
                    unexplained_loss += 1
                    complete_denominators = False
                    integrity_issues.append(f"utterance_missing_in_model_outputs:gen_{gseq}")
                    continue
                # Check contiguous segment intervals (catches dropped 4-token middle segment in 5+0+4+2!)
                seg_meta = []
                for m in mo_list:
                    try:
                        ms = json.loads(m["context_scope_json"] or "{}")
                    except Exception:
                        ms = {}
                    if isinstance(ms, dict) and "prev_ids_len" in ms and "total_token_ids_len" in ms:
                        seg_meta.append((int(ms["prev_ids_len"]), int(ms["total_token_ids_len"]), int(m["tokens_count"] or 0), m, ms))
                if seg_meta:
                    seg_meta.sort(key=lambda t: (t[0], t[1]))
                    prev_end = seg_meta[0][0]
                    for p_len, t_len, d_cnt, _m_row, _ms_row in seg_meta:
                        if p_len != prev_end:
                            unexplained_loss += 1
                            complete_denominators = False
                            integrity_issues.append(f"segment_gap_or_overlap:gen_{gseq}:{prev_end}->{p_len}")
                        if d_cnt != (t_len - p_len):
                            unexplained_loss += 1
                            complete_denominators = False
                            integrity_issues.append(f"segment_delta_mismatch:gen_{gseq}:{d_cnt}!={t_len - p_len}")
                        prev_end = t_len
                    if prev_end != len(tids):
                        unexplained_loss += 1
                        complete_denominators = False
                        integrity_issues.append(f"segment_final_len_mismatch:gen_{gseq}:{prev_end}!={len(tids)}")
                # Strict BOTH-sides hook_json EOS evidence & consistency validation (rejects missing/empty/null/non-dict!)
                last_m = mo_list[-1]
                try:
                    last_sc = json.loads(last_m["context_scope_json"] or "{}")
                    if not isinstance(last_sc, dict):
                        last_sc = {}
                except Exception:
                    last_sc = {}
                raw_hook_val = ur["hook_json"]
                req_hook_keys = ("matched_stop_token_id", "stop_source", "forced_stop")
                hook_fin_claims_stop = str(ur["finish_reason"] or "").strip().lower() in ("eos", "native_eos", "stop")
                hook_obj: Any = None
                hook_parse_failed = False
                if raw_hook_val is None or not str(raw_hook_val).strip():
                    hook_parse_failed = True
                    complete_denominators = False
                    unverified_claims = True
                    if hook_fin_claims_stop:
                        unverified_stop_eos += 1
                    integrity_issues.append(f"hook_json_missing_or_empty:gen_{gseq}")
                else:
                    try:
                        hook_obj = json.loads(str(raw_hook_val))
                    except Exception:
                        hook_parse_failed = True
                        complete_denominators = False
                        unverified_claims = True
                        if hook_fin_claims_stop:
                            unverified_stop_eos += 1
                        integrity_issues.append(f"hook_json_corrupt:gen_{gseq}")
                if not hook_parse_failed and hook_obj is None:
                    complete_denominators = False
                    unverified_claims = True
                    if hook_fin_claims_stop:
                        unverified_stop_eos += 1
                    integrity_issues.append(f"hook_json_null:gen_{gseq}")
                elif not hook_parse_failed and not isinstance(hook_obj, dict):
                    complete_denominators = False
                    unverified_claims = True
                    if hook_fin_claims_stop:
                        unverified_stop_eos += 1
                    integrity_issues.append(f"hook_json_not_object:gen_{gseq}")
                elif isinstance(hook_obj, dict):
                    miss_hk = [hk for hk in req_hook_keys if hk not in hook_obj]
                    if miss_hk:
                        complete_denominators = False
                        unverified_claims = True
                        unverified_stop_eos += 1
                        integrity_issues.append(f"hook_eos_missing_keys:gen_{gseq}:{','.join(miss_hk)}")
                    # Validate values unconditionally for whichever keys ARE present!
                    bad_hk = []
                    if "forced_stop" in hook_obj and not isinstance(hook_obj["forced_stop"], bool):
                        bad_hk.append("forced_stop")
                    if "matched_stop_token_id" in hook_obj and hook_obj["matched_stop_token_id"] is not None and not _is_strict_int(hook_obj["matched_stop_token_id"]):
                        bad_hk.append("matched_stop_token_id")
                    if "stop_source" in hook_obj and (not isinstance(hook_obj["stop_source"], str) or not hook_obj["stop_source"].strip()):
                        bad_hk.append("stop_source")
                    if bad_hk:
                        complete_denominators = False
                        unverified_claims = True
                        unverified_stop_eos += 1
                        integrity_issues.append(f"hook_eos_bad_value:gen_{gseq}:{','.join(bad_hk)}")
                    # Compare EVERY present/required key unconditionally against final segment (no gate skip!)
                    if (
                        hook_obj.get("matched_stop_token_id") != last_sc.get("matched_stop_token_id")
                        or hook_obj.get("stop_source") != last_sc.get("stop_source")
                        or hook_obj.get("forced_stop") != last_sc.get("forced_stop")
                    ):
                        unverified_claims = True
                        integrity_issues.append(f"cross_db_hook_eos_mismatch:gen_{gseq}")
                    # Check internal contradiction against utterances.finish_reason!
                    if str(ur["finish_reason"] or "").strip().lower() in ("eos", "native_eos") and (
                        hook_obj.get("forced_stop") is True
                        or hook_obj.get("stop_source") != "tokenizer_eos_token_id"
                        or not _is_strict_int(hook_obj.get("matched_stop_token_id"))
                    ):
                        unverified_claims = True
                        unverified_stop_eos += 1
                        integrity_issues.append(f"hook_eos_contradicts_finish_reason:gen_{gseq}")
                    # Order 50 (a): cross-check run_id / run_genesis_nonce / load_instance_id & zero-token native EOS!
                    h_run = str(hook_obj.get("run_id") or "")
                    if h_run and h_run != str(meta_txt.get("run_id") or ""):
                        unverified_claims = True
                        integrity_issues.append(f"hook_run_id_mismatch:gen_{gseq}")
                    h_nonce = str(hook_obj.get("run_genesis_nonce") or "")
                    if (h_nonce or str(meta_txt.get("run_genesis_nonce") or "")) and h_nonce and h_nonce != str(meta_txt.get("run_genesis_nonce") or ""):
                        unverified_claims = True
                        integrity_issues.append(f"hook_run_genesis_nonce_mismatch:gen_{gseq}")
                    h_lid = str(hook_obj.get("load_instance_id") or "")
                    if h_lid and str(last_sc.get("load_instance_id") or "") and h_lid != str(last_sc.get("load_instance_id") or ""):
                        unverified_claims = True
                        integrity_issues.append(f"cross_db_hook_load_instance_mismatch:gen_{gseq}")
                    snap_hk = last_sc.get("stop_token_ids_snapshot")
                    in_snap_ok = (not isinstance(snap_hk, list)) or (hook_obj.get("matched_stop_token_id") in snap_hk)
                    if (
                        len(tids) == 0
                        and str(ur["finish_reason"] or "").strip().lower() in ("eos", "native_eos")
                        and hook_obj.get("forced_stop") is False
                        and hook_obj.get("stop_source") == "tokenizer_eos_token_id"
                        and _is_strict_int(hook_obj.get("matched_stop_token_id"))
                        and in_snap_ok
                    ):
                        native_eos_zero_tokens_count += 1
                    elif len(tids) == 0 and str(ur["finish_reason"] or "").strip().lower() in ("machine_wall_limit", "paused_by_user", "stopped_by_user"):
                        # Zero-token technical pause MUST NOT be marked as a completed utterance!
                        complete_denominators = False
                        unverified_claims = True
                        integrity_issues.append(f"zero_token_pause_marked_completed:gen_{gseq}")
                # Check output token sequence SHA-256 matches model_outputs context_scope_json!
                if "total_token_ids_sha256" in last_sc and isinstance(tids, list):
                    tids_sha = _sha256_text(json.dumps([int(x) for x in tids if _is_strict_int(x)]))
                    if tids_sha != str(last_sc.get("total_token_ids_sha256") or ""):
                        unexplained_loss += 1
                        complete_denominators = False
                        integrity_issues.append(f"cross_db_token_ids_sha256_mismatch:gen_{gseq}")
                # Verify model_outputs raw_text == text_sha256!
                for m_chk in mo_list:
                    if _sha256_text(str(m_chk["raw_text"] or "")) != str(m_chk["text_sha256"] or ""):
                        complete_denominators = False
                        integrity_issues.append(f"model_output_text_sha256_mismatch:out_{m_chk['output_id']}")
                sum_toks = sum(int(m["tokens_count"] or 0) for m in mo_list)
                if sum_toks != len(tids):
                    unexplained_loss += 1
                    complete_denominators = False
                    integrity_issues.append(f"cross_db_token_count_mismatch:gen_{gseq}")
                full_mo_txt = (
                    str(last_sc["full_decoded_exact"])
                    if isinstance(last_sc, dict) and "full_decoded_exact" in last_sc
                    else "".join(str(m["raw_text"] or "") for m in mo_list)
                )
                if full_mo_txt != str(ur["raw_output_text"] or ""):
                    unexplained_loss += 1
                    complete_denominators = False
                    integrity_issues.append(f"cross_db_text_tamper_mismatch:gen_{gseq}")
            if max_u_seq >= 0 and next_gen_seq >= 0 and next_gen_seq <= max_u_seq:
                dropped_state = True
                integrity_issues.append(f"next_gen_seq_behind_utterances:{next_gen_seq}<={max_u_seq}")
        finally:
            sc.close()

    # Identity fields strictly from ACTUAL measured object (NO expected_base fallback!)
    qinfo = ident_obj.get("quantization") if isinstance(ident_obj.get("quantization"), dict) else {}
    raw_adapters = ident_obj.get("active_adapters")
    active_adapters = [str(x) for x in raw_adapters] if isinstance(raw_adapters, list) else []
    active_adapter = active_adapters[0] if len(active_adapters) == 1 else (",".join(active_adapters) if active_adapters else None)
    bkind = str(st.get("backend_kind") or "")
    stub_backend = bkind in ("", "none") or "stub" in bkind.lower() or "test_" in bkind.lower() or "qwen" in bkind.lower()
    verified_obj = bool(ident_obj.get("verified_on_loaded_object") is True)

    # Cross-check DB identity manifest/file hashes against live verified manifest (or actual manifest file hash if baseline rejected earlier)!
    manifest_matches_runtime = False
    if ext_manifest_ok and isinstance(live_mf_audit, dict):
        db_mf_sha = ident_obj.get("manifest_sha256")
        db_base_map = ident_obj.get("base_files_sha256")
        db_adp_map = ident_obj.get("adapter_files_sha256")
        if (
            db_mf_sha == live_mf_audit.get("manifest_sha256")
            and db_base_map == live_mf_audit.get("base_files_sha256")
            and db_adp_map == live_mf_audit.get("adapter_files_sha256")
        ):
            manifest_matches_runtime = True
        else:
            unverified_claims = True
            integrity_issues.append("identity_manifest_or_file_hash_mismatch")
    elif trusted_manifest_path and Path(trusted_manifest_path).is_file() and ident_obj.get("manifest_sha256"):
        try:
            mf_live_sha = _sha256_file(Path(trusted_manifest_path).resolve())
            if str(ident_obj.get("manifest_sha256") or "").lower() != mf_live_sha.lower():
                unverified_claims = True
                integrity_issues.append("identity_manifest_or_file_hash_mismatch")
        except Exception:
            pass

    if is_formal_flag and not ext_manifest_ok:
        unverified_claims = True
        integrity_issues.append("formal_flag_without_verified_external_manifest")
    if len(active_adapters) > 1:
        unverified_claims = True
        integrity_issues.append(f"multiple_active_adapters_co_mounted:{active_adapters}")

    if not ext_manifest_ok:
        evidence_gaps.append("missing_gpu_yi9b_nf4_v18_or_trusted_manifest")
    if real_formal_out_count == 0:
        evidence_gaps.append("zero_real_model_calls")
    if pos_count == 0:
        evidence_gaps.append("no_verified_autonomous_subject_requests")
    evidence_gaps.append("natural_subject_send_entry_not_connected")

    health_live = compute_health_from_home(hp, process_alive=process_alive)
    h_consec = int(health_live.get("consecutive_failures_count", 0))
    h_open = int(health_live.get("open_demands_count", 0))
    if health_live.get("fault_halted"):
        integrity_issues.append("runtime_fault_halted")
    # Unify pre-publish health gate directly with shared `health_live` basis (including 0-demand consecutive errors & pause deferral!)
    health_gate_open = h_open + (1 if (health_live.get("alarm") and h_open == 0) else 0)
    health_gate_fail = h_consec + (1 if (health_live.get("fault_halted") and h_consec == 0) else 0)

    real_machine_verified = bool(
        ext_manifest_ok
        and manifest_independent_authority_ok
        and real_shard_sizes_ok
        and running_entity_dims_ok
        and real_gpu_attestation_ok
        and per_output_binding_ok
        and not stub_backend
    )
    if not real_machine_verified:
        real_formal_out_count = 0

    manifest = {
        "is_formal": is_formal_flag,
        "identity": {
            "repo_id": ident_obj.get("repo_id"),
            "revision": ident_obj.get("revision"),
            "active_adapter": active_adapter,
            "active_adapters": active_adapters,
            "verified_on_loaded_object": verified_obj,
            "external_trusted_manifest_verified": ext_manifest_ok,
            "manifest_matches_runtime": manifest_matches_runtime,
            "quantization": qinfo.get("bnb_4bit_quant_type"),
            "load_in_4bit": bool(qinfo.get("load_in_4bit") is True and ident_obj.get("is_loaded_in_4bit") is True),
            "bnb_4bit_use_double_quant": bool(qinfo.get("bnb_4bit_use_double_quant") is True),
            "filled_missing_with_defaults": bool(ident_obj.get("filled_missing_with_defaults", False)),
            "stub_backend": stub_backend,
        },
        "limits": {
            "total_expr_token_cap": total_cap,
            "per_call_token_cap": per_call_cap,
            "hourly_call_cap": hourly_cap,
            "cooldown_ticks": cooldown_ticks,
            "requires_manual_budget_refill": requires_refill,
        },
        "io_integrity": {
            "silent_head_truncation_enabled": bool(code_scan["silent_head_trunc_hits"]),
            "hidden_stop_strings_present": bool(code_scan["hidden_stop_hits"]),
            "unexplained_raw_vs_writeback_loss_count": unexplained_loss,
            "length_masked_as_stop_count": length_masked,
            "unverified_stop_labeled_eos_count": unverified_stop_eos,
            "false_consumed_without_perception_count": false_consumed,
        },
        "state_integrity": {
            "declared_seeds": declared_seeds,
            "effective_seeds": effective_seeds,
            "dropped_state_on_restart": dropped_state,
            "dropped_receipt_count": dropped_receipts,
            "fake_success_on_error_count": fake_success,
        },
        "health": {
            "process_alive": bool(health_live["process_alive"]),
            "open_lm_demands": int(health_gate_open),
            "consecutive_failures": int(health_gate_fail),
            "last_verified_lm_ok_utc": health_live["last_verified_lm_ok_utc"],
            "failure_reason_recorded": not ("failure_missing_error_detail" in health_live["reasons"]),
            "technical_pause_deferred": bool(health_live.get("technical_pause_deferred", False)),
            "in_flight_incomplete": bool(health_live.get("in_flight_incomplete", False)),
            "fault_halted": bool(health_live.get("fault_halted", False)),
            "hung_zero_success": bool(health_live.get("hung_zero_success", False)),
            "stalled_after_last_ok": bool(health_live.get("stalled_after_last_ok", False)),
            "partial_pending_count": int(health_live.get("partial_pending_count", 0)),
        },
        "evidence": {
            "complete_denominators": complete_denominators,
            "unverified_claims": unverified_claims,
            "autonomous_positives": pos_count,
            "real_model_calls_count": real_formal_out_count,
            "simulated_benchmark": bool(not real_machine_verified),
        },
    }
    res = evaluate_release_manifest(manifest, target_mode=target_mode)
    res.update({
        "evidence_source": "verified_from_runtime_paths",
        "home_dir": str(hp),
        "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_sha256": code_scan["code_sha256"],
        "asset_check_error": asset_err,
        "archive_schema_version": archive_schema_version,
        "integrity_issues": integrity_issues,
        "retraction_conflict_issues": retraction_conflict_issues,
        "evidence_gaps": evidence_gaps,
        "in_flight_pending_gen_seqs": in_flight_pending_gen_seqs,
        "real_machine_checks": {
            "ext_manifest_ok": ext_manifest_ok,
            "manifest_independent_authority_ok": manifest_independent_authority_ok,
            "real_shard_sizes_ok": real_shard_sizes_ok,
            "running_entity_dims_ok": running_entity_dims_ok,
            "real_gpu_attestation_ok": real_gpu_attestation_ok,
            "per_output_binding_ok": per_output_binding_ok,
            "real_machine_verified": real_machine_verified,
        },
        "independent_baseline_check": baseline_check_detail,
        "delegation_chain_audit": delegation_chain_audit,
        "denominators": {
            "experience_events": total_exp,
            "model_outputs": total_out,
            "generation_attempts": int((health_live.get("accounting") or {}).get("generation_attempts", 0)),
            "real_formal_model_outputs": real_formal_out_count,
            "paused_zero_token_segments": int((health_live.get("accounting") or {}).get("paused_zero_token_segments", 0)),
            "utterances": total_utt,
            "native_eos_zero_tokens": native_eos_zero_tokens_count,
            "autonomous_positives": pos_count,
        },
        "accounting": health_live.get("accounting"),
        "health_live": health_live,
    })
    return res


def conn_or_zero(inet_db: Path) -> int:
    conn = _ro_connect(inet_db)
    try:
        q = summarize_subject_queue_counts(conn)
        return int(q["active"]) + int(q["failed"])
    finally:
        conn.close()


def consec_fail_or_zero(inet_db: Path, subj_db: Path) -> int:
    conn = _ro_connect(inet_db)
    try:
        tail = conn.execute("SELECT finish_reason FROM model_outputs ORDER BY output_id DESC LIMIT 20").fetchall()
        cnt = 0
        for r in tail:
            if str(r["finish_reason"]).lower() in ("error", "failed"):
                cnt += 1
            else:
                break
        cnt = max(cnt, int(summarize_subject_queue_counts(conn)["failed"]))
    finally:
        conn.close()
    if subj_db.is_file():
        sc = _ro_connect(subj_db)
        try:
            row = sc.execute("SELECT COUNT(*) FROM external_events WHERE status='error' OR error != ''").fetchone()
            if row:
                cnt = max(cnt, int(row[0]))
        finally:
            sc.close()
    return cnt


def stage_pre_publish_bundle(
    home_dir: str | Path,
    stage_dir: str | Path,
    *,
    target_mode: str = "release",
    model_path: str | Path | None = None,
    adapter_path: str | Path | None = None,
    trusted_manifest_path: str | Path | None = None,
    source_revision: str | None = None,
    process_alive: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Run real-path pre-publish gate into a temporary staging dir; write NOTHING on any failure."""
    report = verify_release_from_runtime_paths(
        home_dir,
        target_mode=target_mode,
        model_path=model_path,
        adapter_path=adapter_path,
        trusted_manifest_path=trusted_manifest_path,
        source_revision=source_revision,
        process_alive=process_alive,
    )
    if target_mode == "release":
        if not report["release_allowed"]:
            return False, report
        sd = Path(stage_dir).resolve()
        sd.mkdir(parents=True, exist_ok=True)
        out_file = sd / "PRE_PUBLISH_GATE_REPORT.json"
    else:
        if not report["closeout_allowed"]:
            return False, report
        sd = Path(stage_dir).resolve()
        sd.mkdir(parents=True, exist_ok=True)
        out_file = sd / "RESEARCH_CLOSEOUT_REPORT.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["staged_report_path"] = str(out_file)
    return True, report


def dispatch_explicit_only(
    *,
    prose_text: str,
    explicit_request_channel: dict[str, Any] | None,
    catalog: list[dict[str, Any]],
    scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    del prose_text
    if explicit_request_channel is None:
        return {"dispatched": False, "reason": "no_explicit_out_of_band_request"}
    if not explicit_request_channel.get("authorized"):
        return {"dispatched": False, "reason": "not_authorized"}
    if explicit_request_channel.get("retracted"):
        return {"dispatched": False, "reason": "retracted_by_requester"}
    if explicit_request_channel.get("is_quote_or_hypothetical"):
        return {"dispatched": False, "reason": "quote_or_hypothetical_not_command"}
    verbatim = str(explicit_request_channel.get("verbatim_text") or "").strip()
    if not verbatim:
        return {"dispatched": False, "reason": "empty_request"}
    target = explicit_request_channel.get("target_id")
    if scores:
        max_s = max(scores.values())
        tied = sorted(k for k, v in scores.items() if abs(v - max_s) <= 1e-12)
        if len(tied) > 1 and not target:
            return {"dispatched": False, "reason": "tie_unresolved_refuse_catalog_order_flip", "tied_ids": tied}
    if target is not None and catalog and all(str(c.get("id")) != str(target) for c in catalog):
        return {"dispatched": True, "target_id": str(target), "in_catalog": False, "verbatim_text": verbatim}
    return {"dispatched": True, "target_id": str(target) if target else None, "in_catalog": True, "verbatim_text": verbatim}


def score_action_mapping_strict(
    expected_by_cond: dict[str, int],
    predicted_by_cond: dict[str, int],
) -> dict[str, Any]:
    conds = sorted(expected_by_cond.keys())
    if not conds:
        return {"exact_matches": 0, "total": 0, "distinct_actions": 0, "passes_strict": False}
    exact = sum(1 for c in conds if predicted_by_cond.get(c) == expected_by_cond[c])
    distinct = len({predicted_by_cond.get(c) for c in conds if c in predicted_by_cond})
    return {
        "exact_matches": exact,
        "total": len(conds),
        "distinct_actions": distinct,
        "old_d6_distinct_only_score": distinct,
        "passes_strict": exact == len(conds),
    }


def compute_unlimited_demand_service(
    demands: list[dict[str, Any]],
    *,
    available_slots: list[bool],
) -> dict[str, Any]:
    served_ids: list[str] = []
    queued: list[dict[str, Any]] = []
    dropped_ids: list[str] = []
    seen_ids: set[str] = set()
    for d in demands:
        did = str(d["demand_id"])
        if did in seen_ids:
            continue
        seen_ids.add(did)
        if not d.get("is_legitimate_csnn_demand", True):
            continue
        queued.append(d)
    for avail in available_slots:
        if avail and queued:
            cur = queued.pop(0)
            served_ids.append(str(cur["demand_id"]))
    return {
        "served_count": len(served_ids),
        "served_ids": served_ids,
        "still_queued_count": len(queued),
        "dropped_ids": dropped_ids,
        "forced_calls_without_demand": 0,
    }


def check_health_status(
    *,
    process_alive: bool,
    open_demands: int,
    consecutive_failures: int,
    last_verified_lm_ok_utc: str | None,
    last_perceived_ok_utc: str | None,
    last_error: str,
) -> dict[str, Any]:
    alarm = False
    reasons: list[str] = []
    if open_demands > 0 and consecutive_failures >= 1:
        alarm = True
        reasons.append(f"active_demand_with_failures:{consecutive_failures}")
    if consecutive_failures >= 1 and not last_error:
        alarm = True
        reasons.append("failure_missing_error_detail")
    if process_alive and open_demands > 0 and not last_verified_lm_ok_utc:
        alarm = True
        reasons.append("alive_with_demand_zero_verified_lm_ok")
    return {
        "process_alive": bool(process_alive),
        "alarm": alarm,
        "reasons": reasons,
        "last_verified_lm_ok_utc": last_verified_lm_ok_utc,
        "last_perceived_ok_utc": last_perceived_ok_utc,
    }
