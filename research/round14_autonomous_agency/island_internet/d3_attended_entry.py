"""Attended D3 Windows control-plane entrypoint (all real external calls default OFF).

Reuses frozen `deploy_control.py` (`RemoteVerificationGuard`, `verify_deploy_bundle_preflight`)
without modifying Order 53's reading/model core.

Strict ordered chain:
  1. freeze_and_bundle_preflight
  2. driver_and_config_validate
  3. ssh_and_stage_preflight
  4. vm_allocate_and_bind_owner
  5. direct_transfer_relay_start
  6. remote_compute_run
  7. stop_gate_verify_on_remote_disk   (BEFORE VM stop — fixes D2 ordering defect!)
  8. relay_cleanup_verified_owner      (exact argv + exe + uid + start_ticks!)
  9. owned_vm_stop_decision            (only stops VM with verified ownership!)
 10. post_stop_reclaim_and_usage_verify (explicit alert if unverifiable!)

Explicitly separates:
- `no_driver_preflight`
- `driver_wired_simulated_io`
- `blocked_before_launch`
- `failed_with_checkpoint`
- `paused_with_checkpoint`
- `attended_live_verified` (only reachable with real non-simulated driver + full verify!)
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from d3_driver_contract import (
    DriverUnavailableError,
    NullNoDriver,
    SESSION_MARKER_RE,
    evaluate_dual_gate_entry,
    load_driver_adapter,
    reconcile_tech_control_probe_evidence,
    sanitize_receipt_obj,
    sha256_file,
    validate_control_cmd_file,
    validate_driver_interface_and_provenance,
    validate_public_payload_dir,
)
import math
import os
from deploy_control import RemoteVerificationGuard, verify_deploy_bundle_preflight
from web_fetcher import parse_html_page, parse_rss_or_atom
import urllib.parse
import xml.etree.ElementTree as ET

DEFAULT_REMOTE_RUNNER = HERE / "d3_remote_runner.py"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_loopback_rss_items(raw_b: bytes, source_url: str) -> list[dict[str, str]]:
    """Minimal loopback-only RSS parser used strictly in `synthetic_offline_loopback` drills."""
    root = ET.fromstring(raw_b.decode("utf-8", errors="replace"))
    out: list[dict[str, str]] = []
    for it in root.findall("./channel/item")[:20]:
        link = (it.findtext("link") or "").strip()
        sp = urllib.parse.urlsplit(link)
        if sp.scheme.lower() == "http" and sp.hostname in ("127.0.0.1", "localhost"):
            out.append({"title": (it.findtext("title") or "").strip(), "url": link})
    return out


def write_d3_control_command(
    *,
    preserve_dir: str | Path,
    session_marker: str,
    action: str,
    ttl_sec: float = 300.0,
) -> dict[str, Any]:
    """Atomically write an operator pause/stop command for an active attended D3 session.

    Enforces strict `stop > pause` priority and NEVER auto-clears a persisted stop/pause.
    """
    act = str(action or "").strip().lower()
    if act not in ("pause", "stop"):
        raise ValueError(f"invalid_control_action:{act}")
    if not SESSION_MARKER_RE.match(str(session_marker or "")):
        raise ValueError("invalid_session_marker")
    pres = Path(preserve_dir).resolve()
    pres.mkdir(parents=True, exist_ok=True)
    cmd_p = pres / "d3_control_cmd.json"
    seq = 1
    prev_act = "none"
    if cmd_p.is_file():
        try:
            prev = json.loads(cmd_p.read_text(encoding="utf-8"))
            if isinstance(prev, dict):
                prev_sid = str(prev.get("session_marker") or "").strip()
                if prev_sid and prev_sid != session_marker:
                    raise ValueError(f"control_file_belongs_to_other_session:{prev_sid}!={session_marker}")
                if prev_sid == session_marker:
                    seq = int(prev.get("seq") or 0) + 1
                    prev_act = str(prev.get("action") or "none").lower()
        except ValueError:
            raise
        except Exception:
            seq = 1
    # Never downgrade stop to pause!
    eff_act = "stop" if (prev_act == "stop" or act == "stop") else "pause"
    now_dt = datetime.datetime.now(datetime.timezone.utc)
    exp_dt = now_dt + datetime.timedelta(seconds=max(1.0, float(ttl_sec)))
    rec = {
        "session_marker": session_marker,
        "seq": seq,
        "command_id": f"ctrl_{session_marker}_{seq}_{eff_act}",
        "requested_action": act,
        "action": eff_act,
        "issued_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expires_utc": exp_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    tmp_p = cmd_p.with_suffix(".tmp")
    with tmp_p.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, indent=2))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_p, cmd_p)
    return rec


def read_d3_control_status(preserve_dir: str | Path, *, expected_session_marker: str | None = None) -> dict[str, Any]:
    """Read honest requested/dispatched/received/applied/checkpointed control status."""
    pres = Path(preserve_dir).resolve()
    cmd_p = pres / "d3_control_cmd.json"
    st_p = pres / "d3_control_status.json"
    cmd_obj = json.loads(cmd_p.read_text(encoding="utf-8")) if cmd_p.is_file() else None
    val_info = None
    if expected_session_marker and cmd_p.is_file():
        val_info = validate_control_cmd_file(cmd_p, expected_session_marker=expected_session_marker, now_utc=_utc_now())
    return {
        "command": cmd_obj,
        "validation": val_info,
        "status": json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else None,
    }


def prepare_public_payload_from_fetcher(
    *,
    out_dir: str | Path,
    feed_urls: list[tuple[str, str]],
    fetch_fn: Callable[[str], dict[str, Any]],
    acquisition_kind: str = "windows_live_fetched_then_pushed",
    max_articles_per_source: int = 1,
    allow_live_network: bool = False,
    phase1_split_count: int = 1,
) -> dict[str, Any]:
    """Windows-side minimal public Chinese payload builder (splits fresh non-replay articles across phase1 & phase2!).

    `fetch_fn(url)` returns `{"raw_bytes": bytes, "final_url": str, "http_status": int, "content_type": str, "fetched_utc": str}`.
    Strictly excludes historical replay, assistant receipts, team notices, and never claims subject autonomous access.
    When fewer than 2 distinct fresh articles exist, honestly marks `phase2_new_material_untested=True` (never duplicates/refeeds!).
    """
    if acquisition_kind not in ("windows_live_fetched_then_pushed", "synthetic_offline_loopback"):
        raise ValueError(f"invalid_acquisition_kind_for_fresh_fetch:{acquisition_kind}")
    if acquisition_kind == "windows_live_fetched_then_pushed" and not allow_live_network:
        raise RuntimeError("live_public_fetch_disabled_by_default")
    pd = Path(out_dir).resolve()
    raw_dir = pd / "raw_files"
    raw_dir.mkdir(parents=True, exist_ok=True)
    fresh_feeds: list[dict[str, Any]] = []
    fresh_articles: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for source_id, feed_url in feed_urls:
        try:
            fres = fetch_fn(feed_url)
            raw_b = bytes(fres["raw_bytes"])
            sha = hashlib.sha256(raw_b).hexdigest()
            fn = f"fresh_{sha[:16]}.xml"
            (raw_dir / fn).write_bytes(raw_b)
            final_url = str(fres.get("final_url") or feed_url)
            ctype = str(fres.get("content_type") or "application/rss+xml; charset=utf-8")
            items = (
                _parse_loopback_rss_items(raw_b, final_url)
                if acquisition_kind == "synthetic_offline_loopback"
                else parse_rss_or_atom(raw_b, content_type=ctype, source_url=final_url)
            )
            fresh_feeds.append({
                "source_id": source_id,
                "url": final_url,
                "raw_file": fn,
                "raw_sha256": sha,
                "content_type": ctype,
                "http_status": int(fres.get("http_status", 200)),
                "fetched_utc": str(fres.get("fetched_utc") or _utc_now()),
                "items_count": len(items),
                "acquisition_kind": acquisition_kind,
                "subject_autonomous_access": False,
            })
            picked = 0
            for it in items:
                if picked >= max_articles_per_source:
                    break
                art_url = str(it.get("url") or "")
                if not art_url or art_url in seen_urls or "#" in art_url:
                    continue
                ares = fetch_fn(art_url)
                araw = bytes(ares["raw_bytes"])
                actype = str(ares.get("content_type") or "text/html; charset=utf-8")
                afinal = str(ares.get("final_url") or art_url)
                parsed = parse_html_page(araw, content_type=actype, final_url=afinal)
                if len(parsed["text"].strip()) < 10:
                    continue
                asha = hashlib.sha256(araw).hexdigest()
                afn = f"fresh_{asha[:16]}.html"
                (raw_dir / afn).write_bytes(araw)
                seen_urls.add(afinal)
                fresh_articles.append({
                    "role": "fresh_public_web",
                    "action_kind": "program_snapshot_presentation",
                    "source_id": source_id,
                    "url": afinal,
                    "raw_file": afn,
                    "raw_sha256": asha,
                    "content_type": actype,
                    "http_status": int(ares.get("http_status", 200)),
                    "fetched_utc": str(ares.get("fetched_utc") or _utc_now()),
                    "title_preview": parsed["title"][:120],
                    "text_chars": len(parsed["text"]),
                    "scroll_offset": 0,
                    "acquisition_kind": acquisition_kind,
                    "subject_autonomous_access": False,
                })
                picked += 1
        except Exception as exc:
            fresh_feeds.append({"source_id": source_id, "error": f"{type(exc).__name__}:{exc}"})

    # Split fresh non-replay articles in original order WITHOUT duplicating or fabricating!
    p1_n = max(1, int(phase1_split_count))
    if len(fresh_articles) >= 2:
        p1_fresh = fresh_articles[: min(p1_n, len(fresh_articles) - 1)]
        p2_fresh = fresh_articles[len(p1_fresh) :]
        insufficient = False
        p2_untested = False
    elif len(fresh_articles) == 1:
        p1_fresh = fresh_articles[:1]
        p2_fresh = []
        insufficient = True
        p2_untested = True
    else:
        p1_fresh = []
        p2_fresh = []
        insufficient = True
        p2_untested = True

    manifest = {
        "schema": "zb02_d3_public_payload_manifest_v2",
        "zero_old_state_or_goals": True,
        "subject_autonomous_access": False,
        "delegation_test_enabled": False,
        "replay_items": [],
        "fresh_phase1_articles": p1_fresh,
        "fresh_articles": p2_fresh,
        "insufficient_fresh_articles_for_both_phases": insufficient,
        "phase2_new_material_untested": p2_untested,
    }
    mf_p = pd / "payload_manifest.json"
    mf_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "ok": len(fresh_articles) > 0,
        "payload_dir": str(pd),
        "manifest_path": str(mf_p),
        "manifest_sha256": sha256_file(mf_p),
        "fresh_feeds_ok": sum(1 for f in fresh_feeds if "raw_file" in f),
        "fresh_phase1_articles_count": len(p1_fresh),
        "fresh_articles_count": len(p2_fresh),
        "total_fresh_articles_count": len(fresh_articles),
        "insufficient_fresh_articles_for_both_phases": insufficient,
        "phase2_new_material_untested": p2_untested,
        "acquisition_kind": acquisition_kind,
        "subject_autonomous_access": False,
    }


def run_d3_attended_pipeline(
    *,
    mode: str = "offline_preflight",
    bundle_tar: str | Path,
    expected_bundle_sha256: str,
    preserve_dir: str | Path,
    session_marker: str,
    remote_runner_path: str | Path = DEFAULT_REMOTE_RUNNER,
    expected_remote_runner_sha256: str | None = None,
    public_payload_dir: str | Path | None = None,
    expected_payload_acquisition_kind: str | None = None,
    forbid_payload_replay: bool = True,
    host_key_policy: str = "RejectPolicy",
    known_hosts_path: str | Path | None = None,
    allow_local_relay_fallback: bool = False,
    confirm_attended_live: bool = False,
    confirm_daytime_authorized: bool = False,
    keepalive_sec: int = 30,
    max_reconnect_attempts: int = 3,
    max_hold_sec: float = 300.0,
    retry_backoff_base_sec: float = 0.2,
    retry_backoff_cap_sec: float = 5.0,
    driver: Any = None,
    driver_provenance_override: dict[str, Any] | None = None,
    control_callback: Callable[[], str | None] | None = None,
    preflight_runner_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    extra_plan: dict[str, Any] | None = None,
    tech_probe_max_wait_sec: float = 30.0,
    expected_control_action: str = "any",
) -> dict[str, Any]:
    """Execute the complete attended D3 control-plane pipeline with checkpointing & fail-closed guards."""
    valid_modes = (
        "offline_preflight",
        "offline_simulated_io",
        "attended_live",
        "offline_tech_control_sim",
        "attended_tech_control_live",
    )
    if mode not in valid_modes:
        raise ValueError(f"invalid_d3_mode:{mode}")
    is_tech_probe = mode in ("offline_tech_control_sim", "attended_tech_control_live")
    is_sim_mode = mode in ("offline_simulated_io", "offline_tech_control_sim")
    is_live_mode = mode in ("attended_live", "attended_tech_control_live")
    pres = Path(preserve_dir).resolve()
    pres.mkdir(parents=True, exist_ok=True)
    ckpt_p = pres / "d3_checkpoint.json"
    rc_p = pres / "d3_orchestration_receipt.json"
    trace: list[dict[str, Any]] = []
    alerts: list[str] = []
    issues: list[str] = []

    receipt: dict[str, Any] = {
        "schema": "zb02_d3_attended_orchestration_receipt_v1",
        "created_utc": _utc_now(),
        "execution_mode": mode,
        "status_bucket": "blocked_before_launch",
        "session_marker": str(session_marker or ""),
        "direct_raksmart_to_compute_only": True,
        "fallback_to_local_relay": False,
        "is_simulated_io": False,
        "real_machine_executed": False,
        "real_run_succeeded": False,
        "real_9b_delegation_verified": False,
        "preflight_ok": False,
        "remote_runner_sha256": None,
        "bundle_sha256": None,
        "payload_validation": None,
        "driver_provenance": None,
        "stage_check": None,
        "pre_usage": None,
        "vm_allocated_by_this_run": False,
        "vm_owner_verified": False,
        "vm_stop_called": False,
        "vm_stop_result": None,
        "relay_cleanup": None,
        "stop_gate": None,
        "stop_gate_verify_attempts": 0,
        "stop_gate_attempt_history": [],
        "remote_disk_fallback_audit": None,
        "remote_audit_summary": None,
        "exec_layer_status": None,
        "reconnect_info": None,
        "dual_gate_verdicts": {},
        "dual_db_backup_status": "none_created_yet",
        "archive_state": "no_archive_yet",
        "control_db_state": "absent",
        "subject_archive_state": "no_archive_yet",
        "is_technical_probe_only": is_tech_probe,
        "record_kind": "technical_control_probe_only" if is_tech_probe else "formal_d3_session",
        "weights_fetched": None,
        "model_loaded": None,
        "web_fetched": None,
        "subject_archive_created": None,
        "control_db_created": None,
        "natural_memory_written": None,
        "tech_control_probe": None,
        "tech_probe_reconciliation": None,
        "exit_classification": None,
        "db_checkpoint_meta": None,
        "inference_called": None,
        "phase_counters": {},
        "control_receipt": {
            "requested": None,
            "dispatched": None,
            "received": None,
            "applied": None,
            "checkpointed": None,
            "resumed_verified": False,
            "expired_count": 0,
            "session_mismatch_count": 0,
            "poll_errors": 0,
            "control_channel_lost": False,
            "db_write_errors": 0,
            "late_signal_after_exit": False,
            "late_command_resumable_from_snapshot": None,
            "forced_reap_on_control": False,
            "exit_classification": None,
        },
        "pause_masked_error": False,
        "diagnostic_status": "not_run",
        "diagnostic_run_completed": False,
        "clean_zero_positive_closeout": False,
        "research_closeout_allowed": False,
        "formal_release_allowed": False,
        "transfer_status": "not_run",
        "release_status": "not_run",
        "research_closeout_status": "not_run",
        "publish_status_release": "not_run",
        "publish_status_research_closeout": "not_run",
        "reclaim_status": "not_applicable",
        "post_usage": None,
        "usage_delta_units": None,
        "failed_stage": None,
        "primary_error": None,
        "checkpoint_stage": "init",
        "shutdown_decision": None,
        "alerts": alerts,
        "issues": issues,
        "execution_trace": trace,
        "ok": False,
    }

    def _record_stage(stage: str, status: str, **detail: Any) -> None:
        receipt["checkpoint_stage"] = stage
        entry = {"stage": stage, "status": status, "utc": _utc_now()}
        if detail:
            entry["detail"] = sanitize_receipt_obj(detail)
        trace.append(entry)
        ckpt_p.write_text(json.dumps(sanitize_receipt_obj(receipt), ensure_ascii=False, indent=2), encoding="utf-8")

    def _finish() -> dict[str, Any]:
        receipt["finished_utc"] = _utc_now()
        clean = sanitize_receipt_obj(receipt)
        ckpt_p.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        rc_p.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        return clean

    # Hard pre-stage policy checks
    if allow_local_relay_fallback:
        issues.append("local_relay_fallback_forbidden")
        receipt["failed_stage"] = "policy_guard"
        _record_stage("policy_guard", "rejected", reason="local_relay_fallback_forbidden")
        return _finish()
    if not SESSION_MARKER_RE.match(str(session_marker or "")):
        issues.append("invalid_session_marker")
        receipt["failed_stage"] = "policy_guard"
        _record_stage("policy_guard", "rejected", reason="invalid_session_marker")
        return _finish()
    if is_live_mode and (not confirm_attended_live or not confirm_daytime_authorized):
        issues.append("attended_live_missing_explicit_confirmation_flags")
        receipt["failed_stage"] = "policy_guard"
        _record_stage("policy_guard", "rejected", reason="missing_attended_or_daytime_confirmation")
        return _finish()
    if is_tech_probe and public_payload_dir is not None:
        issues.append("tech_control_probe_forbids_public_payload_dir")
        receipt["failed_stage"] = "policy_guard"
        _record_stage("policy_guard", "rejected", reason="tech_control_probe_forbids_payload")
        return _finish()
    if is_tech_probe and (not math.isfinite(float(tech_probe_max_wait_sec)) or float(tech_probe_max_wait_sec) <= 0.0 or float(tech_probe_max_wait_sec) > 300.0):
        issues.append("invalid_tech_probe_max_wait_sec")
        receipt["failed_stage"] = "policy_guard"
        _record_stage("policy_guard", "rejected", reason="invalid_tech_probe_max_wait_sec")
        return _finish()
    if is_tech_probe and str(expected_control_action or "any").strip().lower() not in ("any", "pause", "stop"):
        issues.append("invalid_expected_control_action")
        receipt["failed_stage"] = "policy_guard"
        _record_stage("policy_guard", "rejected", reason="invalid_expected_control_action")
        return _finish()

    # Stage 1: freeze_and_bundle_preflight
    bt = Path(bundle_tar).resolve()
    rr = Path(remote_runner_path).resolve()
    if not bt.is_file():
        issues.append("bundle_tar_missing")
        receipt["failed_stage"] = "freeze_and_bundle_preflight"
        _record_stage("freeze_and_bundle_preflight", "failed", reason="bundle_tar_missing")
        return _finish()
    actual_bundle_sha = sha256_file(bt)
    receipt["bundle_sha256"] = actual_bundle_sha
    if not expected_bundle_sha256 or actual_bundle_sha != str(expected_bundle_sha256).strip().lower():
        issues.append("bundle_sha256_mismatch")
        receipt["failed_stage"] = "freeze_and_bundle_preflight"
        _record_stage("freeze_and_bundle_preflight", "failed", reason="bundle_sha256_mismatch")
        return _finish()
    if not rr.is_file():
        issues.append("remote_runner_missing")
        receipt["failed_stage"] = "freeze_and_bundle_preflight"
        _record_stage("freeze_and_bundle_preflight", "failed", reason="remote_runner_missing")
        return _finish()
    actual_rr_sha = sha256_file(rr)
    receipt["remote_runner_sha256"] = actual_rr_sha
    if expected_remote_runner_sha256 is not None and actual_rr_sha != str(expected_remote_runner_sha256).strip().lower():
        issues.append("remote_runner_sha256_mismatch")
        receipt["failed_stage"] = "freeze_and_bundle_preflight"
        _record_stage("freeze_and_bundle_preflight", "failed", reason="remote_runner_sha256_mismatch")
        return _finish()

    if public_payload_dir is not None:
        pv = validate_public_payload_dir(
            public_payload_dir,
            expected_acquisition_kind=expected_payload_acquisition_kind,
            forbid_replay=forbid_payload_replay,
        )
        receipt["payload_validation"] = pv
        if not pv["ok"]:
            issues.extend(pv["issues"])
            receipt["failed_stage"] = "freeze_and_bundle_preflight"
            _record_stage("freeze_and_bundle_preflight", "failed", reason="payload_validation_failed")
            return _finish()

    pf = verify_deploy_bundle_preflight(bt, preserve_dir=pres, runner_fn=preflight_runner_fn)
    receipt["preflight_ok"] = bool(pf.get("ok"))
    modes_pf = pf.get("modes") or {}
    receipt["publish_status_release"] = str((modes_pf.get("release") or {}).get("publish_status") or "not_run")
    receipt["publish_status_research_closeout"] = str((modes_pf.get("research_closeout") or {}).get("publish_status") or "not_run")
    if not pf.get("ok"):
        issues.append("bundle_preflight_failed_artifacts_preserved")
        receipt["failed_stage"] = "freeze_and_bundle_preflight"
        _record_stage("freeze_and_bundle_preflight", "failed", reason="bundle_preflight_failed")
        return _finish()
    _record_stage("freeze_and_bundle_preflight", "passed", bundle_sha256=actual_bundle_sha, remote_runner_sha256=actual_rr_sha)

    # Stage 2: driver_and_config_validate
    eff_driver = driver if driver is not None else NullNoDriver()
    try:
        dprov = validate_driver_interface_and_provenance(eff_driver)
        if driver_provenance_override:
            for k in ("loaded_adapter_file_name", "loaded_adapter_sha256", "driver_source_sha256"):
                if k in driver_provenance_override:
                    dprov[k] = driver_provenance_override[k]
    except Exception as exc:
        issues.append(f"driver_contract_invalid:{type(exc).__name__}:{exc}")
        receipt["failed_stage"] = "driver_and_config_validate"
        _record_stage("driver_and_config_validate", "failed", reason=str(exc)[:160])
        return _finish()

    receipt["driver_provenance"] = dprov
    receipt["is_simulated_io"] = bool(dprov["is_simulated_io"])

    # Clean honest exit for offline preflight with no driver!
    if mode == "offline_preflight" and dprov["driver_kind"] == "none":
        receipt["status_bucket"] = "no_driver_preflight"
        receipt["issues"].append("no_driver_attached_offline_preflight_only")
        receipt["ok"] = True
        _record_stage("driver_and_config_validate", "no_driver_preflight_only")
        return _finish()

    if dprov["driver_kind"] == "none":
        issues.append("driver_unavailable_cannot_launch")
        receipt["failed_stage"] = "driver_and_config_validate"
        _record_stage("driver_and_config_validate", "failed", reason="null_no_driver")
        return _finish()
    if is_sim_mode and not dprov["is_simulated_io"]:
        issues.append("offline_sim_mode_rejects_non_simulated_driver")
        receipt["failed_stage"] = "driver_and_config_validate"
        _record_stage("driver_and_config_validate", "failed", reason="non_sim_driver_in_sim_mode")
        return _finish()
    if is_live_mode and (dprov["is_simulated_io"] or not dprov["real_external_capable"]):
        issues.append("attended_live_rejects_simulated_or_incapable_driver")
        receipt["failed_stage"] = "driver_and_config_validate"
        _record_stage("driver_and_config_validate", "failed", reason="sim_driver_in_live_mode")
        return _finish()
    if host_key_policy != "RejectPolicy":
        issues.append("host_key_policy_must_be_RejectPolicy")
        receipt["failed_stage"] = "driver_and_config_validate"
        _record_stage("driver_and_config_validate", "failed", reason="insecure_host_key_policy")
        return _finish()
    kh_str = str(known_hosts_path or "")
    kh_ok = bool(kh_str and Path(kh_str).is_file() and Path(kh_str).stat().st_size > 0)
    if not kh_ok:
        issues.append("known_hosts_missing_or_empty")
        receipt["failed_stage"] = "driver_and_config_validate"
        _record_stage("driver_and_config_validate", "failed", reason="known_hosts_missing_or_empty")
        return _finish()

    plan: dict[str, Any] = {
        "session_marker": session_marker,
        "preserve_dir": str(pres),
        "bundle_tar": str(bt),
        "bundle_sha256": actual_bundle_sha,
        "remote_runner_path": str(rr),
        "remote_runner_sha256": actual_rr_sha,
        "public_payload_dir": str(Path(public_payload_dir).resolve()) if public_payload_dir else None,
        "payload_provenance": (receipt["payload_validation"] or {}).get("provenance_items", []),
        "keepalive_sec": int(keepalive_sec),
        "max_reconnect_attempts": int(max_reconnect_attempts),
        "max_hold_sec": float(max_hold_sec),
        "known_hosts_path": str(Path(kh_str).resolve()),
        "tech_control_probe": is_tech_probe,
        "tech_probe_max_wait_sec": float(tech_probe_max_wait_sec),
        "expected_control_action": str(expected_control_action or "any").strip().lower(),
    }
    if extra_plan:
        plan.update(extra_plan)

    cfg_chk = eff_driver.validate_runtime_config(plan)
    if not cfg_chk.get("ok"):
        issues.extend(list(cfg_chk.get("issues") or ["driver_config_invalid"]))
        receipt["failed_stage"] = "driver_and_config_validate"
        _record_stage("driver_and_config_validate", "failed", reason="driver_config_invalid")
        return _finish()
    _record_stage("driver_and_config_validate", "passed", driver_id=dprov["driver_id"], is_simulated_io=dprov["is_simulated_io"])

    # Honor offline_preflight when driver is wired just to confirm real-machine NOT run!
    if mode == "offline_preflight":
        receipt["status_bucket"] = "real_machine_not_run"
        receipt["issues"].append("offline_preflight_driver_validated_but_not_executed")
        receipt["ok"] = True
        _record_stage("preflight_complete_not_executed", "passed")
        return _finish()

    guard = RemoteVerificationGuard(keepalive_sec=keepalive_sec, max_reconnect_attempts=max_reconnect_attempts)
    ssh_cli: Any = None
    vm_info: dict[str, Any] | None = None
    relay_info: dict[str, Any] | None = None
    sess_res: dict[str, Any] = {}
    rec_ok = False
    stop_gate_ok = False
    t_start = time.monotonic()
    deadline_mono = t_start + max(0.0, float(max_hold_sec))

    def _note_primary_error(stage_lbl: str, msg: str) -> None:
        if receipt["primary_error"] is None:
            receipt["primary_error"] = {"stage": stage_lbl, "error": str(msg)[:260]}
        if receipt["failed_stage"] is None:
            receipt["failed_stage"] = stage_lbl

    # Helper to check operator pause/stop request (callback + CLI d3_control_cmd.json; stop > pause, session & expiry checked!)
    ctrl_seen_memo: dict[str, Any] = {"action": None, "mismatch_alerted": False, "expired_counted": False}

    def _poll_ctrl() -> str | None:
        cmd_p = pres / "d3_control_cmd.json"
        file_act = None
        cmd_file_present = cmd_p.is_file()
        cmd_file_invalid = False
        if cmd_file_present:
            val = validate_control_cmd_file(cmd_p, expected_session_marker=session_marker, now_utc=_utc_now())
            if val.get("valid") and val.get("action") in ("pause", "stop"):
                file_act = str(val["action"])
                receipt["control_receipt"]["requested"] = sanitize_receipt_obj(val)
            else:
                cmd_file_invalid = True
                if val.get("expired"):
                    if not ctrl_seen_memo["expired_counted"]:
                        ctrl_seen_memo["expired_counted"] = True
                        receipt["control_receipt"]["expired_count"] = int(receipt["control_receipt"]["expired_count"]) + 1
                elif val.get("reason") == "session_mismatch":
                    if not ctrl_seen_memo["mismatch_alerted"]:
                        ctrl_seen_memo["mismatch_alerted"] = True
                        receipt["control_receipt"]["session_mismatch_count"] = int(receipt["control_receipt"]["session_mismatch_count"]) + 1
                        alerts.append("control_cmd_session_marker_mismatch_rejected")
                elif val.get("reason") and str(val["reason"]).startswith("unparseable"):
                    alerts.append(f"control_cmd_{val['reason']}")
        # NEVER let bare control_callback synthesize or elevate an unissued/expired/invalid command
        # in tech_control_probe mode, or override an invalid d3_control_cmd.json in formal mode!
        cb_act = None
        if (not is_tech_probe) and (not cmd_file_invalid) and (not cmd_file_present) and control_callback is not None:
            raw_cb = control_callback()
            if raw_cb in ("pause", "stop"):
                cb_act = raw_cb
        acts = [a for a in (ctrl_seen_memo["action"], cb_act, file_act) if a in ("pause", "stop")]
        if not acts:
            return None
        eff = "stop" if "stop" in acts else "pause"
        ctrl_seen_memo["action"] = eff
        return eff

    try:
        # Operator stop/pause persisted BEFORE SSH preflight -> zero SSH, zero VM cost!
        c_pre0 = _poll_ctrl()
        if c_pre0 in ("pause", "stop"):
            if is_tech_probe:
                receipt["status_bucket"] = "tech_probe_not_started"
                receipt["exit_classification"] = "tech_probe_pre_ssh_stopped"
                receipt["control_receipt"]["exit_classification"] = "tech_probe_pre_ssh_stopped"
                receipt["control_db_state"] = "absent"
                receipt["subject_archive_state"] = "no_archive_yet"
                receipt["archive_state"] = "no_archive_yet"
                receipt["control_signal"] = c_pre0
                receipt["vm_allocated_by_this_run"] = False
                _record_stage("tech_probe_pre_ssh_stopped", "not_started", signal=c_pre0)
                return _finish()
            receipt["status_bucket"] = "paused_with_checkpoint"
            receipt["control_signal"] = c_pre0
            receipt["archive_state"] = "no_archive_yet"
            receipt["exit_classification"] = "pre_ssh_control_stop"
            receipt["control_receipt"]["exit_classification"] = "pre_ssh_control_stop"
            _record_stage("pre_ssh_control_stop", "paused", signal=c_pre0)
            return _finish()

        # Stage 3: ssh_and_stage_preflight
        ok_c, ssh_cli, r_info = guard.reconnect_with_pin(
            lambda keepalive_sec, host_key_policy: eff_driver.connect_ssh_pinned(
                keepalive_sec=keepalive_sec,
                host_key_policy=host_key_policy,
                known_hosts_path=plan["known_hosts_path"],
            ),
            host_key_policy=host_key_policy,
            known_hosts_present=True,
            deadline_mono=deadline_mono,
        )
        receipt["reconnect_info"] = r_info
        if not ok_c or ssh_cli is None:
            issues.append(f"ssh_preflight_failed:{r_info.get('reason')}")
            receipt["failed_stage"] = "ssh_and_stage_preflight"
            _record_stage("ssh_and_stage_preflight", "failed", reason=r_info.get("reason"))
            return _finish()
        rec_ok = True
        st_chk = eff_driver.check_remote_stage_and_direct_ready(ssh_cli, plan)
        receipt["stage_check"] = sanitize_receipt_obj(st_chk)
        if not st_chk.get("ok") or not st_chk.get("direct_transfer_ready"):
            issues.extend(list(st_chk.get("issues") or ["remote_stage_not_ready"]))
            receipt["failed_stage"] = "ssh_and_stage_preflight"
            _record_stage("ssh_and_stage_preflight", "failed", reason="remote_stage_not_ready")
            return _finish()
        _record_stage("ssh_and_stage_preflight", "passed", direct_transfer_ready=True)
        plan["ssh_client"] = ssh_cli

        # Re-check operator stop/pause right before allocating any VM (closes SSH-window race!) -> zero VM cost!
        c_pre = _poll_ctrl()
        if c_pre in ("pause", "stop"):
            if is_tech_probe:
                receipt["status_bucket"] = "tech_probe_not_started"
                receipt["exit_classification"] = "tech_probe_pre_vm_stopped"
                receipt["control_receipt"]["exit_classification"] = "tech_probe_pre_vm_stopped"
                receipt["control_db_state"] = "absent"
                receipt["subject_archive_state"] = "no_archive_yet"
                receipt["archive_state"] = "no_archive_yet"
                receipt["control_signal"] = c_pre
                receipt["vm_allocated_by_this_run"] = False
                _record_stage("tech_probe_pre_vm_stopped", "not_started", signal=c_pre)
                return _finish()
            receipt["status_bucket"] = "paused_with_checkpoint"
            receipt["control_signal"] = c_pre
            receipt["archive_state"] = "no_archive_yet"
            receipt["exit_classification"] = "pre_vm_control_stop"
            receipt["control_receipt"]["exit_classification"] = "pre_vm_control_stop"
            _record_stage("pre_vm_control_stop", "paused", signal=c_pre)
            return _finish()

        # Stage 4: vm_allocate_and_bind_owner
        pre_u = eff_driver.snapshot_compute_usage()
        receipt["pre_usage"] = sanitize_receipt_obj(pre_u)
        vm_info = eff_driver.allocate_single_owned_vm(plan, session_marker)
        owner_ok = (
            isinstance(vm_info, dict)
            and vm_info.get("allocated_by_this_run") is True
            and str(vm_info.get("owner_marker") or "") == session_marker
            and bool(str(vm_info.get("vm_session_id") or "").strip())
        )
        receipt["vm_allocated_by_this_run"] = bool(isinstance(vm_info, dict) and vm_info.get("allocated_by_this_run") is True)
        receipt["vm_owner_verified"] = owner_ok
        if not owner_ok:
            receipt["reclaim_status"] = "alert_unowned_vm_not_stopped"
            issues.append("vm_allocation_missing_independent_ownership_proof")
            alerts.append("vm_ownership_unverified_refusing_blind_stop")
            receipt["failed_stage"] = "vm_allocate_and_bind_owner"
            receipt["status_bucket"] = "failed_with_checkpoint"
            _record_stage("vm_allocate_and_bind_owner", "failed", owner_ok=False)
            return _finish()
        _record_stage("vm_allocate_and_bind_owner", "passed", vm_session_id=vm_info["vm_session_id"], owner_marker=vm_info["owner_marker"])

        # Mark real execution ONLY when non-simulated driver actually entered live compute path!
        if is_live_mode and not dprov["is_simulated_io"]:
            receipt["real_machine_executed"] = True

        # Stage 5: direct_transfer_relay_start (any exception jumps to guaranteed cleanup finally!)
        cert_info = eff_driver.exchange_public_cert_pin(vm_info, session_marker)
        if not isinstance(cert_info, dict) or not cert_info.get("client_cert_sha256") or "private_key" in cert_info or "client_key_pem" in cert_info:
            issues.append("cert_exchange_invalid_or_leaked_private_key")
            _note_primary_error("direct_transfer_relay_start", "cert_exchange_invalid_or_leaked_private_key")
            receipt["status_bucket"] = "failed_with_checkpoint"
            _record_stage("direct_transfer_relay_start", "failed", reason="cert_exchange_invalid")
        else:
            relay_info = eff_driver.start_ephemeral_relay(ssh_cli, plan, cert_info, session_marker)
            if not isinstance(relay_info, dict) or not relay_info.get("ok"):
                issues.append("ephemeral_relay_start_failed")
                _note_primary_error("direct_transfer_relay_start", "ephemeral_relay_start_failed")
                receipt["status_bucket"] = "failed_with_checkpoint"
                _record_stage("direct_transfer_relay_start", "failed", reason="relay_start_failed")
            else:
                _record_stage(
                    "direct_transfer_relay_start",
                    "passed",
                    relay_pid=relay_info.get("relay_pid"),
                    relay_uid=relay_info.get("relay_uid"),
                    server_cert_sha256=relay_info.get("server_cert_sha256"),
                )

                # Stage 6: remote_compute_run
                try:
                    run_started_utc = _utc_now()
                    sess_res = eff_driver.run_remote_compute(vm_info, relay_info, plan, control_callback=_poll_ctrl) or {}
                    run_finished_utc = _utc_now()
                    receipt["diagnostic_status"] = str(sess_res.get("diagnostic_status") or "failed")
                    receipt["dual_db_backup_status"] = str(sess_res.get("dual_db_backup_status") or "none_created_yet")
                    cmd_disk = pres / "d3_control_cmd.json"
                    st_disk = pres / "d3_control_status.json"
                    req_disk: Any = None
                    disp_disk: Any = None
                    if cmd_disk.is_file():
                        try:
                            req_disk = json.loads(cmd_disk.read_text(encoding="utf-8"))
                        except Exception as exc_cd:
                            alerts.append(f"control_cmd_disk_unparseable:{type(exc_cd).__name__}")
                    if st_disk.is_file():
                        try:
                            disp_disk = json.loads(st_disk.read_text(encoding="utf-8"))
                        except Exception as exc_sd:
                            alerts.append(f"control_status_disk_unparseable:{type(exc_sd).__name__}")
                    diag_disk = pres / "colab_exec_diag.json"
                    exec_layer_raw = sess_res.get("exec_layer_status")
                    if not isinstance(exec_layer_raw, dict) and diag_disk.is_file():
                        try:
                            exec_layer_raw = json.loads(diag_disk.read_text(encoding="utf-8"))
                        except Exception as exc_dd:
                            alerts.append(f"colab_exec_diag_unparseable:{type(exc_dd).__name__}")
                    if isinstance(exec_layer_raw, dict):
                        receipt["exec_layer_status"] = sanitize_receipt_obj(exec_layer_raw)
                    remote_sum_present = bool(
                        isinstance(sess_res, dict)
                        and sess_res.get("record_kind") == "technical_control_probe_only"
                        and str(sess_res.get("session_marker") or "").strip() != ""
                    ) if is_tech_probe else bool(sess_res.get("diagnostic_status") not in ("", None))
                    if is_tech_probe:
                        # Copy remote self-reported flags VERBATIM (NEVER hard-fill False when omitted or True!).
                        receipt["weights_fetched"] = sess_res.get("weights_fetched") if isinstance(sess_res.get("weights_fetched"), bool) else None
                        receipt["model_loaded"] = sess_res.get("model_loaded") if isinstance(sess_res.get("model_loaded"), bool) else None
                        receipt["inference_called"] = sess_res.get("inference_called") if isinstance(sess_res.get("inference_called"), bool) else None
                        receipt["web_fetched"] = sess_res.get("web_fetched") if isinstance(sess_res.get("web_fetched"), bool) else None
                        receipt["subject_archive_created"] = sess_res.get("subject_archive_created") if isinstance(sess_res.get("subject_archive_created"), bool) else None
                        receipt["control_db_created"] = sess_res.get("control_db_created") if isinstance(sess_res.get("control_db_created"), bool) else None
                        receipt["natural_memory_written"] = sess_res.get("natural_memory_written") if isinstance(sess_res.get("natural_memory_written"), bool) else None
                        if receipt["control_db_created"] is False:
                            receipt["control_db_state"] = "absent"
                        elif receipt["control_db_created"] is True:
                            receipt["control_db_state"] = "created_unexpectedly"
                        else:
                            receipt["control_db_state"] = "unknown_unreported"
                        if receipt["subject_archive_created"] is False:
                            receipt["subject_archive_state"] = "no_archive_yet"
                            receipt["archive_state"] = "no_archive_yet"
                        elif receipt["subject_archive_created"] is True:
                            receipt["subject_archive_state"] = "created_unexpectedly"
                            receipt["archive_state"] = "created_unexpectedly"
                        else:
                            receipt["subject_archive_state"] = "unknown_unreported"
                            receipt["archive_state"] = "unknown_unreported"
                        if sess_res.get("status_bucket") == "tech_probe_not_started":
                            receipt["status_bucket"] = "tech_probe_not_started"
                        receipt["tech_control_probe"] = sanitize_receipt_obj({
                            "record_kind": sess_res.get("record_kind"),
                            "is_technical_probe_only": sess_res.get("is_technical_probe_only"),
                            "remote_session_marker": sess_res.get("session_marker"),
                            "control_probe_received_ok": sess_res.get("control_probe_received_ok"),
                            "control_probe_ack_ok": sess_res.get("control_probe_ack_ok"),
                            "running_ack_ok": sess_res.get("running_ack_ok"),
                            "received_ack_ok": sess_res.get("received_ack_ok"),
                            "applied_ack_ok": sess_res.get("applied_ack_ok"),
                            "counts_as_subject_pause": sess_res.get("counts_as_subject_pause"),
                            "counts_as_subject_checkpoint": sess_res.get("counts_as_subject_checkpoint"),
                            "counts_as_release_or_closeout": sess_res.get("counts_as_release_or_closeout"),
                            "elapsed_sec": sess_res.get("elapsed_sec"),
                        })
                        adp_ev = sess_res.get("adapter_control_evidence")
                        recon = reconcile_tech_control_probe_evidence(
                            expected_session_marker=session_marker,
                            expected_control_action=plan["expected_control_action"],
                            windows_cmd_disk=req_disk,
                            windows_status_disk=disp_disk,
                            adapter_control_evidence=adp_ev,
                            remote_summary=sess_res,
                            run_started_utc=(disp_disk or {}).get("run_started_utc") if isinstance(disp_disk, dict) else run_started_utc,
                            run_finished_utc=run_finished_utc,
                        )
                        receipt["tech_probe_reconciliation"] = sanitize_receipt_obj(recon)
                    else:
                        if "control_db_state" in sess_res:
                            receipt["control_db_state"] = str(sess_res["control_db_state"])
                        else:
                            receipt["control_db_state"] = (
                                "backup_failed" if "internet_" in receipt["dual_db_backup_status"]
                                else ("backed_up" if receipt["dual_db_backup_status"] in ("internet_only", "both_backed_up") else "absent")
                            )
                        if "subject_archive_state" in sess_res:
                            receipt["subject_archive_state"] = str(sess_res["subject_archive_state"])
                        elif receipt["dual_db_backup_status"].startswith("backup_failed:"):
                            receipt["subject_archive_state"] = "backup_failed"
                        elif receipt["dual_db_backup_status"] in ("none_created_yet", "internet_only"):
                            receipt["subject_archive_state"] = "no_archive_yet"
                        else:
                            receipt["subject_archive_state"] = "backed_up"
                        if sess_res.get("archive_state") is not None:
                            receipt["archive_state"] = str(sess_res["archive_state"])
                        else:
                            receipt["archive_state"] = receipt["subject_archive_state"]
                        receipt["inference_called"] = sess_res.get("inference_called") if isinstance(sess_res.get("inference_called"), bool) else None
                    receipt["exit_classification"] = sess_res.get("exit_classification") or ("tech_control_probe" if is_tech_probe else None)
                    receipt["db_checkpoint_meta"] = None if is_tech_probe else sanitize_receipt_obj(sess_res.get("db_checkpoint_meta"))
                    receipt["phase_counters"] = sanitize_receipt_obj(sess_res.get("phase_counters") or {})
                    c_st = sess_res.get("control_state") if isinstance(sess_res.get("control_state"), dict) else {}
                    ctrl_lost = bool(c_st.get("control_channel_lost", False))
                    receipt["control_receipt"] = sanitize_receipt_obj({
                        "requested": req_disk or ({"action": c_st.get("active_action"), "command_id": c_st.get("active_command_id")} if c_st.get("active_action") in ("pause", "stop") else None),
                        "dispatched": disp_disk,
                        "issued_utc": c_st.get("issued_utc"),
                        "received": c_st.get("received_utc"),
                        "applied": c_st.get("applied_utc"),
                        "ack_received_utc": c_st.get("ack_received_utc"),
                        "ack_applied_utc": c_st.get("ack_applied_utc"),
                        "checkpointed": c_st.get("checkpointed_utc"),
                        "issued_to_received_sec": c_st.get("issued_to_received_sec"),
                        "received_to_applied_ms": c_st.get("received_to_applied_ms"),
                        "ctrl_polls_total": c_st.get("ctrl_polls_total"),
                        "ctrl_polls_ok": c_st.get("ctrl_polls_ok"),
                        "ack_ok_count": c_st.get("ack_ok_count"),
                        "ack_fail_count": c_st.get("ack_fail_count"),
                        "poll_latency_ms_summary": c_st.get("poll_latency_ms_summary"),
                        "ack_latency_ms_summary": c_st.get("ack_latency_ms_summary"),
                        "resumed_verified": False,
                        "expired_count": int(receipt["control_receipt"]["expired_count"]) + int(c_st.get("expired_count") or 0),
                        "session_mismatch_count": int(receipt["control_receipt"]["session_mismatch_count"]) + int(c_st.get("session_mismatch_count") or 0),
                        "poll_errors": int(c_st.get("poll_errors") or 0),
                        "control_channel_lost": ctrl_lost,
                        "db_write_errors": int(c_st.get("db_write_errors") or 0),
                        "late_signal_after_exit": bool(c_st.get("late_signal_after_exit", False)),
                        "late_command_resumable_from_snapshot": c_st.get("late_command_resumable_from_snapshot"),
                        "forced_reap_on_control": bool(c_st.get("forced_reap_on_control", False)),
                        "exit_classification": c_st.get("exit_classification") or sess_res.get("exit_classification"),
                        "events": c_st.get("events") or [],
                        "windows_observed": {
                            "remote_summary_received": remote_sum_present,
                            "exec_diag_ref": "colab_exec_diag.json" if diag_disk.is_file() else None,
                            "dispatched_utc": disp_disk.get("dispatched_utc") if isinstance(disp_disk, dict) else None,
                            "remote_running_ack_utc": disp_disk.get("remote_running_ack_utc") if isinstance(disp_disk, dict) else None,
                            "first_response_ack_utc": disp_disk.get("first_response_ack_utc") if isinstance(disp_disk, dict) else None,
                            "applied_ack_seen_utc": disp_disk.get("applied_ack_seen_utc") if isinstance(disp_disk, dict) else None,
                            "response_roundtrip_ms": disp_disk.get("response_roundtrip_ms") if isinstance(disp_disk, dict) else None,
                            "final_ack_terminal_seen": disp_disk.get("final_ack_terminal_seen") if isinstance(disp_disk, dict) else None,
                            "final_ack_drain_attempts": disp_disk.get("final_ack_drain_attempts") if isinstance(disp_disk, dict) else None,
                            "final_ack_drain_elapsed_ms": disp_disk.get("final_ack_drain_elapsed_ms") if isinstance(disp_disk, dict) else None,
                            "final_ack_drain_timed_out": disp_disk.get("final_ack_drain_timed_out") if isinstance(disp_disk, dict) else None,
                            "final_ack_drain_error": disp_disk.get("final_ack_drain_error") if isinstance(disp_disk, dict) else None,
                            "duplicate_dispatch_skipped": disp_disk.get("duplicate_dispatch_skipped") if isinstance(disp_disk, dict) else None,
                            "downgrade_rejected_count": disp_disk.get("downgrade_rejected_count") if isinstance(disp_disk, dict) else None,
                            "conflicting_same_seq_count": disp_disk.get("conflicting_same_seq_count") if isinstance(disp_disk, dict) else None,
                            "dispatch_errors": disp_disk.get("dispatch_errors") if isinstance(disp_disk, dict) else None,
                            "late_unissued_after_exit": disp_disk.get("late_unissued_after_exit") if isinstance(disp_disk, dict) else None,
                            "relay_acks_observed": (disp_disk.get("relay_acks_observed") if isinstance(disp_disk, dict) else None) or [],
                        },
                    })
                    if ctrl_lost:
                        alerts.append("control_channel_lost_bounded_protect")
                        _note_primary_error("control_channel_lost", "control_channel_lost_bounded_protect")
                    if int(c_st.get("db_write_errors") or 0) > 0:
                        alerts.append(f"control_db_write_errors:{int(c_st['db_write_errors'])}")
                    raw_dg = sanitize_receipt_obj(sess_res.get("dual_gate_verdicts") or {})
                    receipt["dual_gate_verdicts"] = {} if is_tech_probe else raw_dg
                    if is_tech_probe:
                        receipt["release_status"] = "not_applicable_tech_probe"
                        receipt["research_closeout_status"] = "not_applicable_tech_probe"
                        receipt["publish_status_release"] = "not_applicable_tech_probe"
                        receipt["publish_status_research_closeout"] = "not_applicable_tech_probe"
                    else:
                        if "release" in raw_dg:
                            ev_r = evaluate_dual_gate_entry("release", raw_dg["release"])
                            raw_dg["release"]["valid"] = ev_r["valid"]
                            raw_dg["release"]["semantic_status"] = ev_r["semantic_status"]
                            receipt["release_status"] = ev_r["semantic_status"]
                            receipt["publish_status_release"] = str(ev_r["verdict"] or ev_r["semantic_status"])
                        if "research_closeout" in raw_dg:
                            ev_c = evaluate_dual_gate_entry("research_closeout", raw_dg["research_closeout"])
                            raw_dg["research_closeout"]["valid"] = ev_c["valid"]
                            raw_dg["research_closeout"]["semantic_status"] = ev_c["semantic_status"]
                            receipt["research_closeout_status"] = ev_c["semantic_status"]
                            receipt["publish_status_research_closeout"] = str(ev_c["verdict"] or ev_c["semantic_status"])
                    _record_stage(
                        "remote_compute_run",
                        receipt["diagnostic_status"],
                        checkpoint_state=sess_res.get("checkpoint_state"),
                        expected_objects_count=len(sess_res.get("expected_objects") or []),
                        failed_stage=sess_res.get("failed_stage"),
                    )
                    if is_tech_probe:
                        if receipt["diagnostic_status"] != "tech_control_probe_ok":
                            _note_primary_error(str(sess_res.get("failed_stage") or "tech_control_probe"), str(sess_res.get("error") or receipt["diagnostic_status"]))
                            if sess_res.get("error"):
                                issues.append(str(sess_res["error"]))
                        recon_cur = receipt.get("tech_probe_reconciliation") or {}
                        if recon_cur.get("ok") is not True:
                            fm = str(recon_cur.get("first_mismatch") or "reconciliation_failed")
                            alerts.append(f"tech_probe_reconcile_failed:{fm}")
                            _note_primary_error("tech_probe_reconciliation", fm)
                            issues.append(f"tech_probe_reconcile_failed:{fm}")
                    elif receipt["diagnostic_status"] not in ("ok", "paused_by_control"):
                        _note_primary_error(str(sess_res.get("failed_stage") or "remote_compute_run"), str(sess_res.get("error") or receipt["diagnostic_status"]))
                        if sess_res.get("error"):
                            issues.append(str(sess_res["error"]))
                except Exception as exc:
                    receipt["diagnostic_status"] = "failed"
                    _note_primary_error("remote_compute_run", f"{type(exc).__name__}:{exc}")
                    issues.append(f"remote_compute_exception:{type(exc).__name__}:{exc}")
                    _record_stage("remote_compute_run", "failed", error=f"{type(exc).__name__}")
    except DriverUnavailableError as exc:
        issues.append(str(exc))
        _note_primary_error("driver_unavailable", str(exc))
        receipt["status_bucket"] = "blocked_before_launch"
    except Exception as exc:
        fail_stg = receipt["checkpoint_stage"]
        if fail_stg == "vm_allocate_and_bind_owner":
            fail_stg = "direct_transfer_relay_start"
        _note_primary_error(fail_stg, f"{type(exc).__name__}:{exc}")
        issues.append(f"pipeline_exception:{type(exc).__name__}:{exc}")
        receipt["status_bucket"] = "failed_with_checkpoint"
        _record_stage("pipeline_exception", "failed", error=f"{type(exc).__name__}")
    finally:
        # Guaranteed independent cleanup & post-billing exit whenever this run holds a relay or owned VM!
        # Primary error is NEVER overwritten; relay cleanup failure NEVER skips VM stop; stop failure NEVER skips post-usage!
        if vm_info is not None or relay_info is not None:
            # Stage 7: stop_gate_verify_on_remote_disk (STRICTLY BEFORE relay stop / VM stop!)
            verify_attempts = 0
            rec_attempts = int((receipt["reconnect_info"] or {}).get("attempts", 0))
            last_stat_err = ""
            last_gate_issues: list[str] = []
            exp_objs = list(sess_res.get("expected_objects") or [])
            up_rcs = list(sess_res.get("upload_receipts") or [])
            if exp_objs or up_rcs:
                max_tries = max(1, int(max_reconnect_attempts))
                for retry_i in range(1, max_tries + 1):
                    if time.monotonic() >= deadline_mono:
                        last_stat_err = last_stat_err or "max_hold_deadline_exceeded"
                        break
                    if ssh_cli is None or not rec_ok:
                        ok_c2, cli_c2, r2_info = guard.reconnect_with_pin(
                            lambda keepalive_sec, host_key_policy: eff_driver.connect_ssh_pinned(
                                keepalive_sec=keepalive_sec,
                                host_key_policy=host_key_policy,
                                known_hosts_path=plan["known_hosts_path"],
                            ),
                            host_key_policy=host_key_policy,
                            known_hosts_present=True,
                            deadline_mono=deadline_mono,
                        )
                        rec_attempts += int(r2_info.get("attempts", 0))
                        receipt["reconnect_info"] = {**r2_info, "total_attempts": rec_attempts}
                        if not ok_c2 or cli_c2 is None:
                            rec_ok = False
                            last_stat_err = str(r2_info.get("reason") or "reconnect_failed")
                            break
                        rec_ok = True
                        ssh_cli = cli_c2
                    verify_attempts += 1
                    try:
                        remote_files = eff_driver.stat_remote_artifacts(ssh_cli, plan, session_marker)
                        sg = guard.evaluate_stop_gate(
                            expected_objects=exp_objs,
                            upload_receipts=up_rcs,
                            remote_files=remote_files,
                        )
                        sg["verify_attempt"] = verify_attempts
                        receipt["stop_gate"] = sg
                        receipt["transfer_status"] = str(sg["transfer_status"])
                        stop_gate_ok = bool(sg["allow_normal_stop"])
                        receipt["stop_gate_attempt_history"].append({
                            "attempt": verify_attempts,
                            "ok": stop_gate_ok,
                            "elapsed_sec": round(time.monotonic() - t_start, 3),
                            "issues": list(sg.get("issues") or []),
                            "backoff_sec": 0.0,
                        })
                        if stop_gate_ok:
                            last_gate_issues = []
                            last_stat_err = ""
                            break
                        last_gate_issues = list(sg.get("issues") or [])
                        if retry_i >= max_tries or time.monotonic() >= deadline_mono:
                            break
                        wait_s = min(
                            float(retry_backoff_cap_sec),
                            float(retry_backoff_base_sec) * (2 ** (retry_i - 1)),
                            max(0.0, deadline_mono - time.monotonic()),
                        )
                        receipt["stop_gate_attempt_history"][-1]["backoff_sec"] = round(wait_s, 3)
                        if wait_s > 0:
                            time.sleep(wait_s)
                    except (ConnectionResetError, EOFError, TimeoutError, OSError) as exc:
                        rec_ok = False
                        try:
                            eff_driver.close_ssh(ssh_cli)
                        except Exception:
                            pass
                        ssh_cli = None
                        last_stat_err = f"remote_stat_transient:{type(exc).__name__}:{exc}"
                        receipt["stop_gate_attempt_history"].append({
                            "attempt": verify_attempts,
                            "ok": False,
                            "elapsed_sec": round(time.monotonic() - t_start, 3),
                            "issues": [last_stat_err],
                            "backoff_sec": 0.0,
                        })
                        if retry_i >= max_tries:
                            break
                        wait_s = min(
                            float(retry_backoff_cap_sec),
                            float(retry_backoff_base_sec) * (2 ** (retry_i - 1)),
                            max(0.0, deadline_mono - time.monotonic()),
                        )
                        receipt["stop_gate_attempt_history"][-1]["backoff_sec"] = round(wait_s, 3)
                        if wait_s > 0:
                            time.sleep(wait_s)
                    except Exception as exc:
                        receipt["transfer_status"] = "failed"
                        last_stat_err = f"remote_stat_exception:{type(exc).__name__}:{exc}"
                        break
                receipt["stop_gate_verify_attempts"] = verify_attempts
                if is_tech_probe and stop_gate_ok and ssh_cli is not None and rec_ok and hasattr(eff_driver, "read_remote_audit_summary"):
                    try:
                        ra_norm = eff_driver.read_remote_audit_summary(ssh_cli, plan, session_marker)
                        receipt["remote_audit_summary"] = sanitize_receipt_obj(ra_norm)
                        if isinstance(ra_norm, dict) and ra_norm.get("exists"):
                            if ra_norm.get("reads_completed") not in (None, 0):
                                stop_gate_ok = False
                                last_gate_issues.append(f"unexpected_relay_reads:{ra_norm.get('reads_completed')}")
                                alerts.append("tech_probe_unexpected_relay_reads")
                            pc_map = ra_norm.get("put_completed") if isinstance(ra_norm.get("put_completed"), dict) else {}
                            for obj_nm in exp_objs:
                                r_stat = (receipt.get("stop_gate") or {}).get("remote_files", {}).get(obj_nm) if isinstance((receipt.get("stop_gate") or {}).get("remote_files"), dict) else None
                                p_ent = pc_map.get(obj_nm)
                                if p_ent is None:
                                    stop_gate_ok = False
                                    last_gate_issues.append(f"relay_audit_missing_put:{obj_nm}")
                                elif isinstance(r_stat, dict) and (p_ent.get("bytes") != r_stat.get("bytes") or str(p_ent.get("sha256") or "").lower() != str(r_stat.get("sha256") or "").lower()):
                                    stop_gate_ok = False
                                    last_gate_issues.append(f"relay_audit_put_mismatch:{obj_nm}")
                    except Exception as exc_ra:
                        alerts.append(f"remote_audit_summary_exception:{type(exc_ra).__name__}")
                if last_gate_issues:
                    issues.extend(last_gate_issues)
                if last_stat_err:
                    receipt["transfer_status"] = "failed"
                    issues.append(last_stat_err)
                _record_stage("stop_gate_verify_on_remote_disk", "passed" if stop_gate_ok else "failed", attempts=verify_attempts, stop_gate_ok=stop_gate_ok)
            elif is_tech_probe and vm_info is not None and relay_info is not None:
                # Summary missing/unparsed: do NOT skip remote disk inspection or pretend objects are absent!
                # Check session-agreed expected object + independent relay audit; NEVER auto-flip missing summary to ok!
                fb: dict[str, Any] = {
                    "expected_object": "tech_control_probe.json",
                    "checked_without_summary": True,
                    "object_present": False,
                    "remote_files": {},
                    "extra_files": [],
                    "relay_audit": None,
                    "audit_put_matches_disk": None,
                    "reads_completed": None,
                    "error": None,
                }
                try:
                    if ssh_cli is None or not rec_ok:
                        ok_fb, cli_fb, r_fb = guard.reconnect_with_pin(
                            lambda keepalive_sec, host_key_policy: eff_driver.connect_ssh_pinned(
                                keepalive_sec=keepalive_sec,
                                host_key_policy=host_key_policy,
                                known_hosts_path=plan["known_hosts_path"],
                            ),
                            host_key_policy=host_key_policy,
                            known_hosts_present=True,
                            deadline_mono=deadline_mono,
                        )
                        rec_attempts += int(r_fb.get("attempts", 0))
                        receipt["reconnect_info"] = {**r_fb, "total_attempts": rec_attempts}
                        if ok_fb and cli_fb is not None:
                            rec_ok = True
                            ssh_cli = cli_fb
                    if ssh_cli is not None and rec_ok:
                        rf_fb = eff_driver.stat_remote_artifacts(ssh_cli, plan, session_marker) or {}
                        fb["remote_files"] = sanitize_receipt_obj(rf_fb)
                        fb["object_present"] = "tech_control_probe.json" in rf_fb
                        fb["extra_files"] = sorted(k for k in rf_fb.keys() if k != "tech_control_probe.json")
                        ra_fb = eff_driver.read_remote_audit_summary(ssh_cli, plan, session_marker) if hasattr(eff_driver, "read_remote_audit_summary") else None
                        if isinstance(ra_fb, dict):
                            fb["relay_audit"] = sanitize_receipt_obj(ra_fb)
                            fb["reads_completed"] = ra_fb.get("reads_completed")
                            pc_fb = (ra_fb.get("put_completed") or {}).get("tech_control_probe.json") if isinstance(ra_fb.get("put_completed"), dict) else None
                            if fb["object_present"] and isinstance(pc_fb, dict):
                                rs_fb = rf_fb["tech_control_probe.json"]
                                fb["audit_put_matches_disk"] = (
                                    pc_fb.get("bytes") == rs_fb.get("bytes")
                                    and str(pc_fb.get("sha256") or "").lower() == str(rs_fb.get("sha256") or "").lower()
                                )
                        if not fb["object_present"]:
                            receipt["transfer_status"] = "missing_on_remote_disk_without_summary"
                            alerts.append("fallback_disk_probe_object_missing")
                        elif fb["extra_files"] or fb["reads_completed"] not in (None, 0) or fb["audit_put_matches_disk"] is False:
                            receipt["transfer_status"] = "failed_remote_disk_mismatch_without_summary"
                            alerts.append("fallback_disk_probe_mismatch_or_extra_files")
                        else:
                            receipt["transfer_status"] = "verified_remote_disk_without_summary"
                    else:
                        fb["error"] = "ssh_unavailable_for_fallback_stat"
                        receipt["transfer_status"] = "failed_remote_disk_stat_error"
                        alerts.append("fallback_disk_probe_ssh_unavailable")
                except Exception as exc_fb:
                    fb["error"] = f"{type(exc_fb).__name__}"
                    receipt["transfer_status"] = "failed_remote_disk_stat_error"
                    alerts.append(f"fallback_disk_probe_exception:{type(exc_fb).__name__}")
                receipt["remote_disk_fallback_audit"] = fb
                stop_gate_ok = False
                _record_stage(
                    "stop_gate_verify_on_remote_disk",
                    "fallback_checked_summary_missing",
                    transfer_status=receipt["transfer_status"],
                    object_present=fb["object_present"],
                )
            else:
                receipt["transfer_status"] = "not_run"
                _record_stage("stop_gate_verify_on_remote_disk", "skipped_no_artifacts")

            # Stage 8: relay_cleanup_verified_owner (isolated try/except so failures NEVER skip VM stop!)
            if relay_info is not None and relay_info.get("relay_pid") is not None:
                try:
                    if rec_ok and ssh_cli is not None:
                        rc_res = guard.safe_verify_and_kill_pid(
                            pid=int(relay_info["relay_pid"]),
                            expected_session_marker=session_marker,
                            read_cmdline_fn=lambda p: eff_driver.read_remote_proc_identity(ssh_cli, p),
                            kill_fn=lambda p: eff_driver.signal_remote_pid(ssh_cli, p),
                            expected_exe_basename=str(relay_info.get("relay_exe") or ""),
                            expected_uid=relay_info.get("relay_uid"),
                            expected_start_ticks=relay_info.get("relay_start_ticks"),
                            require_exact_owner_metadata=True,
                        )
                        receipt["relay_cleanup"] = rc_res
                        if not rc_res.get("killed") and rc_res.get("reason") != "pid_not_present":
                            alerts.append(f"relay_cleanup_refused_or_unverified:{rc_res.get('reason')}")
                        _record_stage("relay_cleanup_verified_owner", "passed" if rc_res.get("killed") else "alert", reason=rc_res.get("reason"))
                    else:
                        receipt["relay_cleanup"] = {"killed": False, "reason": "ssh_unavailable_for_relay_cleanup"}
                        alerts.append("relay_cleanup_skipped_ssh_unavailable")
                        _record_stage("relay_cleanup_verified_owner", "alert", reason="ssh_unavailable")
                except Exception as exc:
                    receipt["relay_cleanup"] = {"killed": False, "reason": f"relay_cleanup_exception:{type(exc).__name__}"}
                    alerts.append(f"relay_cleanup_exception:{type(exc).__name__}:{exc}")
                    _record_stage("relay_cleanup_verified_owner", "alert", error=type(exc).__name__)

            # Stage 9: owned_vm_stop_decision (ONLY stops VM with verified ownership; isolated try/except!)
            elapsed = float(time.monotonic() - t_start)
            dec = guard.decide_shutdown_action(
                stop_gate_ok=stop_gate_ok,
                reconnect_ok=(rec_ok and stop_gate_ok),
                elapsed_sec=elapsed,
                max_hold_sec=max_hold_sec,
            )
            if not stop_gate_ok and dec.get("reason") == "reconnect_failed" and rec_ok:
                dec["reason"] = "stop_gate_verify_exhausted_bounded_reclaim"
            receipt["shutdown_decision"] = dec
            if dec["stop_vm"] and vm_info is not None and not receipt["vm_stop_called"]:
                if receipt["vm_owner_verified"]:
                    try:
                        stop_res = eff_driver.stop_owned_vm(vm_info, session_marker)
                        receipt["vm_stop_called"] = bool(isinstance(stop_res, dict) and stop_res.get("stop_called") is True)
                        receipt["vm_stop_result"] = sanitize_receipt_obj(stop_res)
                        stop_rc = stop_res.get("rc") if isinstance(stop_res, dict) else None
                        if not isinstance(stop_res, dict) or stop_res.get("stop_called") is not True:
                            alerts.append("owned_vm_stop_invalid_result")
                            _record_stage("owned_vm_stop_decision", "alert", action=dec["action"], stop_rc=stop_rc)
                        elif not isinstance(stop_rc, int) or isinstance(stop_rc, bool) or stop_rc != 0:
                            alerts.append(f"owned_vm_stop_nonzero_rc:{stop_rc}")
                            _record_stage("owned_vm_stop_decision", "alert", action=dec["action"], stop_rc=stop_rc)
                        else:
                            _record_stage("owned_vm_stop_decision", "stopped", action=dec["action"], stop_rc=0)
                    except Exception as exc:
                        receipt["vm_stop_result"] = {"stop_called": False, "error": f"{type(exc).__name__}:{exc}"}
                        alerts.append(f"owned_vm_stop_exception:{type(exc).__name__}:{exc}")
                        _record_stage("owned_vm_stop_decision", "alert", error=type(exc).__name__)
                else:
                    receipt["reclaim_status"] = "alert_unowned_vm_not_stopped"
                    alerts.append("unowned_vm_stop_refused_alert")
                    _record_stage("owned_vm_stop_decision", "refused_unowned")

            # Stage 10: post_stop_reclaim_and_usage_verify (ALWAYS runs when this run allocated a VM,
            # even if Stage 5, Stage 8, or Stage 9 raised an exception!)
            if receipt["vm_allocated_by_this_run"] and vm_info is not None and receipt["vm_owner_verified"]:
                try:
                    post_u = eff_driver.snapshot_compute_usage()
                    receipt["post_usage"] = sanitize_receipt_obj(post_u)
                    our_id = str(vm_info.get("vm_session_id") or "").strip()
                    raw_active = post_u.get("active_sessions") if isinstance(post_u, dict) else None
                    raw_rate = post_u.get("usage_rate_per_hr") if isinstance(post_u, dict) else None
                    raw_asg = post_u.get("active_assignments") if isinstance(post_u, dict) else None
                    pre_bal = (receipt["pre_usage"] or {}).get("balance_units") if isinstance(receipt["pre_usage"], dict) else None
                    post_bal = post_u.get("balance_units") if isinstance(post_u, dict) else None
                    bal_ok = (
                        isinstance(pre_bal, (int, float)) and not isinstance(pre_bal, bool) and math.isfinite(float(pre_bal))
                        and isinstance(post_bal, (int, float)) and not isinstance(post_bal, bool) and math.isfinite(float(post_bal))
                    )
                    if bal_ok:
                        receipt["usage_delta_units"] = round(float(pre_bal) - float(post_bal), 4)
                    rate_ok = isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool) and math.isfinite(float(raw_rate))
                    asg_ok = isinstance(raw_asg, int) and not isinstance(raw_asg, bool) and raw_asg >= 0
                    if not our_id:
                        receipt["reclaim_status"] = "alert_missing_owned_session_id"
                        alerts.append("reclaim_verification_alert_missing_session_id")
                    elif not isinstance(raw_active, list):
                        receipt["reclaim_status"] = "alert_missing_active_sessions_evidence"
                        alerts.append("reclaim_verification_alert_missing_active_sessions")
                    elif our_id in [str(x) for x in raw_active]:
                        receipt["reclaim_status"] = "alert_session_still_active"
                        alerts.append("reclaim_verification_alert_session_still_active")
                    elif not rate_ok or float(raw_rate) != 0.0:
                        receipt["reclaim_status"] = "alert_nonzero_or_unknown_rate"
                        alerts.append(f"reclaim_verification_alert_rate_{raw_rate}")
                    elif not asg_ok:
                        receipt["reclaim_status"] = "alert_missing_active_assignments_evidence"
                        alerts.append("reclaim_verification_alert_missing_active_assignments")
                    elif not bal_ok:
                        receipt["reclaim_status"] = "alert_missing_balance_evidence"
                        alerts.append("reclaim_verification_alert_missing_balance")
                    else:
                        receipt["reclaim_status"] = "verified_reclaimed"
                    _record_stage(
                        "post_stop_reclaim_and_usage_verify",
                        receipt["reclaim_status"],
                        rate_after=raw_rate if rate_ok else None,
                        active_after_count=len(raw_active) if isinstance(raw_active, list) else None,
                    )
                except Exception as exc:
                    receipt["reclaim_status"] = "alert_unverified_exception"
                    alerts.append(f"reclaim_verification_exception:{type(exc).__name__}:{exc}")
                    alerts.append("unknown_billing_alert")
                    _record_stage("post_stop_reclaim_and_usage_verify", "alert_unverified", error=type(exc).__name__)
        if ssh_cli is not None:
            try:
                eff_driver.close_ssh(ssh_cli)
            except Exception:
                pass

    # Final anti-spoofing status classification (NEVER confuse `valid` with `allowed`!
    # Separate diagnostic completion, clean zero-positive closeout, formal release, and pause/fault!)
    dg_rel = evaluate_dual_gate_entry("release", receipt["dual_gate_verdicts"].get("release"))
    dg_cls = evaluate_dual_gate_entry("research_closeout", receipt["dual_gate_verdicts"].get("research_closeout"))
    dual_valid = bool(dg_rel["valid"] and dg_cls["valid"])
    cls_blocked = (dg_cls["semantic_status"] == "blocked")
    rel_allowed = bool(dg_rel["valid"] and dg_rel["allowed"] is True)
    cls_allowed = bool(dg_cls["valid"] and dg_cls["allowed"] is True)
    clean_zero_pos = bool(cls_allowed and dg_cls["verdict"] == "ALLOW_RESEARCH_CLOSEOUT_NO_POSITIVES")
    reclaim_ok = (receipt["reclaim_status"] == "verified_reclaimed")
    pre_vm_clean_pause = (not receipt["vm_allocated_by_this_run"] and receipt["reclaim_status"] == "not_applicable")
    bk_ok = not str(receipt.get("dual_db_backup_status") or "").startswith("backup_failed:")
    diag_completed = bool(
        receipt["diagnostic_status"] == "ok"
        and receipt["failed_stage"] is None
        and stop_gate_ok
        and reclaim_ok
        and bk_ok
        and not alerts
    )
    receipt["diagnostic_run_completed"] = diag_completed
    receipt["clean_zero_positive_closeout"] = clean_zero_pos
    receipt["research_closeout_allowed"] = cls_allowed
    receipt["formal_release_allowed"] = rel_allowed
    has_blocking_fault = bool(
        receipt["failed_stage"] is not None
        or (not pre_vm_clean_pause and (not stop_gate_ok or not reclaim_ok))
        or alerts
        or not bk_ok
        or cls_blocked
    )
    if is_tech_probe:
        # Strict non-subject verdict: NEVER counts as attended_live_verified, pause, checkpoint, inference, or release!
        receipt["real_run_succeeded"] = False
        receipt["real_9b_delegation_verified"] = False
        receipt["formal_release_allowed"] = False
        receipt["research_closeout_allowed"] = False
        receipt["clean_zero_positive_closeout"] = False
        receipt["diagnostic_run_completed"] = False
        receipt["release_status"] = "not_applicable_tech_probe"
        receipt["research_closeout_status"] = "not_applicable_tech_probe"
        receipt["publish_status_release"] = "not_applicable_tech_probe"
        receipt["publish_status_research_closeout"] = "not_applicable_tech_probe"
        if is_sim_mode:
            receipt["real_machine_executed"] = False
        if receipt["status_bucket"] == "tech_probe_not_started":
            receipt["ok"] = False
        else:
            recon_f = receipt.get("tech_probe_reconciliation") or {}
            els_f = receipt.get("exec_layer_status")
            exec_layers_ok = True
            if isinstance(els_f, dict):
                exec_layers_ok = bool(
                    els_f.get("rc_consistency_ok") is True
                    and els_f.get("colab_cli_rc") == 0
                    and els_f.get("wrapper_rc") == 0
                    and els_f.get("child_rc") == 0
                    and els_f.get("frame_parse_status") == "ok"
                )
            probe_clean = bool(
                recon_f.get("ok") is True
                and receipt["diagnostic_status"] == "tech_control_probe_ok"
                and receipt["failed_stage"] is None
                and exec_layers_ok
                and stop_gate_ok
                and reclaim_ok
                and not alerts
                and not issues
            )
            if probe_clean:
                receipt["status_bucket"] = "tech_control_probe_verified_sim" if is_sim_mode else "tech_control_probe_verified_live"
                receipt["ok"] = True
            else:
                receipt["status_bucket"] = "tech_control_probe_failed"
                receipt["ok"] = False
    elif mode == "offline_simulated_io":
        # NEVER mark offline simulation as real_machine_executed or real_run_succeeded!
        receipt["real_machine_executed"] = False
        receipt["real_run_succeeded"] = False
        if receipt["diagnostic_status"] == "paused_by_control" or receipt.get("control_signal") in ("pause", "stop"):
            if has_blocking_fault:
                receipt["pause_masked_error"] = False
                receipt["status_bucket"] = "failed_with_checkpoint"
            else:
                receipt["status_bucket"] = "paused_with_checkpoint"
        elif has_blocking_fault or not dual_valid or receipt["diagnostic_status"] != "ok":
            receipt["status_bucket"] = "failed_with_checkpoint"
        else:
            receipt["status_bucket"] = "driver_wired_simulated_io"
        receipt["ok"] = bool(receipt["status_bucket"] in ("driver_wired_simulated_io", "paused_with_checkpoint"))
    elif mode == "attended_live":
        if receipt["diagnostic_status"] == "paused_by_control" or receipt.get("control_signal") in ("pause", "stop"):
            if not has_blocking_fault and (reclaim_ok or pre_vm_clean_pause):
                receipt["status_bucket"] = "paused_with_checkpoint"
                receipt["real_run_succeeded"] = False
                receipt["ok"] = True
            else:
                receipt["pause_masked_error"] = False
                receipt["status_bucket"] = "failed_with_checkpoint"
                receipt["real_run_succeeded"] = False
                receipt["ok"] = False
        elif (
            receipt["real_machine_executed"]
            and diag_completed
            and dual_valid
            and rel_allowed
            and cls_allowed
            and not issues
        ):
            receipt["status_bucket"] = "attended_live_verified"
            receipt["real_run_succeeded"] = True
            receipt["ok"] = True
        elif (
            receipt["real_machine_executed"]
            and diag_completed
            and dual_valid
            and clean_zero_pos
            and not rel_allowed
            and not issues
        ):
            # Honest zero-positive closeout: NOT forced to produce positives, NOT mislabeled as formal release!
            receipt["status_bucket"] = "clean_zero_positive_closeout"
            receipt["real_run_succeeded"] = False
            receipt["ok"] = True
        else:
            receipt["status_bucket"] = "failed_with_checkpoint"
            receipt["real_run_succeeded"] = False
            receipt["ok"] = False
    return _finish()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ZeroBot-02 R14 D3 值守控制端入口（默认关闭所有真实外设）")
    ap.add_argument(
        "--mode",
        choices=("offline-preflight", "offline-sim", "attended-live", "offline-tech-control-sim", "attended-tech-control-live"),
        default="offline-preflight",
    )
    ap.add_argument("--tech-probe-max-wait-sec", type=float, default=30.0)
    ap.add_argument("--expected-control-action", choices=("any", "pause", "stop"), default="any")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--expected-bundle-sha256", required=True)
    ap.add_argument("--preserve-dir", required=True)
    ap.add_argument("--session-marker", required=True)
    ap.add_argument("--remote-runner-path", default=str(DEFAULT_REMOTE_RUNNER))
    ap.add_argument("--expected-remote-runner-sha256", default=None)
    ap.add_argument("--public-payload-dir", default=None)
    ap.add_argument("--expected-payload-acquisition-kind", default=None)
    ap.add_argument("--driver-adapter-path", default=None)
    ap.add_argument("--expected-driver-sha256", default=None)
    ap.add_argument("--private-config-path", default=None, help="仅将来值守实机传入外部私有配置路径，绝不入库或打印。")
    ap.add_argument("--host-key-policy", default="RejectPolicy")
    ap.add_argument("--known-hosts-path", default=None)
    ap.add_argument("--allow-local-relay-fallback", action="store_true")
    ap.add_argument("--confirm-attended-live", action="store_true")
    ap.add_argument("--confirm-daytime-authorized", action="store_true")
    ap.add_argument("--keepalive-sec", type=int, default=30)
    ap.add_argument("--max-reconnect-attempts", type=int, default=3)
    ap.add_argument("--max-hold-sec", type=float, default=300.0)
    return ap


def build_control_parser() -> argparse.ArgumentParser:
    cp = argparse.ArgumentParser(description="ZeroBot-02 R14 D3 会话级暂停/停止/状态 CLI")
    cp.add_argument("cmd", choices=("control",))
    cp.add_argument("--preserve-dir", required=True)
    cp.add_argument("--session-marker", required=True)
    cp.add_argument("--action", choices=("pause", "stop", "status"), required=True)
    cp.add_argument("--ttl-sec", type=float, default=300.0)
    return cp


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "control":
        cargs = build_control_parser().parse_args(raw_argv)
        if cargs.action == "status":
            print(json.dumps(read_d3_control_status(cargs.preserve_dir, expected_session_marker=cargs.session_marker), ensure_ascii=False, indent=2))
            return 0
        try:
            rec = write_d3_control_command(
                preserve_dir=cargs.preserve_dir,
                session_marker=cargs.session_marker,
                action=cargs.action,
                ttl_sec=cargs.ttl_sec,
            )
        except ValueError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
            return 2
        print(json.dumps(rec, ensure_ascii=False, indent=2))
        return 0
    args = build_parser().parse_args(raw_argv)
    mode_map = {
        "offline-preflight": "offline_preflight",
        "offline-sim": "offline_simulated_io",
        "attended-live": "attended_live",
        "offline-tech-control-sim": "offline_tech_control_sim",
        "attended-tech-control-live": "attended_tech_control_live",
    }
    mode = mode_map[args.mode]
    # Refuse unsafe CLI flags BEFORE loading any external adapter file!
    if args.allow_local_relay_fallback:
        out = {
            "ok": False,
            "execution_mode": mode,
            "status_bucket": "blocked_before_launch",
            "failed_stage": "policy_guard",
            "issues": ["local_relay_fallback_forbidden"],
            "real_machine_executed": False,
            "real_run_succeeded": False,
        }
        pres = Path(args.preserve_dir).resolve()
        pres.mkdir(parents=True, exist_ok=True)
        (pres / "d3_orchestration_receipt.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 2
    if mode in ("attended_live", "attended_tech_control_live") and (not args.confirm_attended_live or not args.confirm_daytime_authorized):
        out = {
            "ok": False,
            "execution_mode": mode,
            "status_bucket": "blocked_before_launch",
            "failed_stage": "policy_guard",
            "issues": ["attended_live_missing_explicit_confirmation_flags"],
            "real_machine_executed": False,
            "real_run_succeeded": False,
        }
        pres = Path(args.preserve_dir).resolve()
        pres.mkdir(parents=True, exist_ok=True)
        (pres / "d3_orchestration_receipt.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 2

    drv = None
    dprov_ovr = None
    if args.driver_adapter_path:
        try:
            fkw: dict[str, Any] = {}
            if args.private_config_path:
                fkw["private_config_path"] = args.private_config_path
            drv, dprov_ovr = load_driver_adapter(
                args.driver_adapter_path,
                expected_sha256=args.expected_driver_sha256,
                factory_kwargs=fkw,
            )
        except Exception as exc:
            out = {
                "ok": False,
                "execution_mode": mode,
                "status_bucket": "blocked_before_launch",
                "failed_stage": "driver_and_config_validate",
                "issues": [f"driver_load_failed:{type(exc).__name__}:{exc}"],
                "real_machine_executed": False,
                "real_run_succeeded": False,
            }
            pres = Path(args.preserve_dir).resolve()
            pres.mkdir(parents=True, exist_ok=True)
            (pres / "d3_orchestration_receipt.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 2
    res = run_d3_attended_pipeline(
        mode=mode,
        bundle_tar=args.bundle,
        expected_bundle_sha256=args.expected_bundle_sha256,
        preserve_dir=args.preserve_dir,
        session_marker=args.session_marker,
        remote_runner_path=args.remote_runner_path,
        expected_remote_runner_sha256=args.expected_remote_runner_sha256,
        public_payload_dir=args.public_payload_dir,
        expected_payload_acquisition_kind=args.expected_payload_acquisition_kind,
        host_key_policy=args.host_key_policy,
        known_hosts_path=args.known_hosts_path,
        allow_local_relay_fallback=bool(args.allow_local_relay_fallback),
        confirm_attended_live=bool(args.confirm_attended_live),
        confirm_daytime_authorized=bool(args.confirm_daytime_authorized),
        keepalive_sec=args.keepalive_sec,
        max_reconnect_attempts=args.max_reconnect_attempts,
        max_hold_sec=args.max_hold_sec,
        driver=drv,
        driver_provenance_override=dprov_ovr,
        tech_probe_max_wait_sec=args.tech_probe_max_wait_sec,
        expected_control_action=args.expected_control_action,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
