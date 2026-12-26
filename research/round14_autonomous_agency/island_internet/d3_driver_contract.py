"""Generic driver contract, provenance separation, and payload hygiene for attended D3 runs.

Design guarantees:
- Zero secrets, zero machine-specific addresses/ports/domains/paths, zero credential reads.
- Strictly separates public orchestration contracts from private deployment adapters.
- Refuses null, unpinned, or mismatched drivers before any remote session or VM allocation.
- Prevents simulated offline I/O from ever masquerading as a real hardware run.
- Keeps payload acquisition provenance separate from subject autonomous access.
"""
from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from typing import Any, Callable, Protocol

from deploy_control import FORBIDDEN_BUNDLE_SUBSTRINGS

PROTOCOL_SCHEMA = "zb02_d3_driver_protocol_v1"
SESSION_MARKER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
OBJECT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")

ALLOWED_ACQUISITION_KINDS = frozenset({
    "windows_live_fetched_then_pushed",
    "immediate_push_from_windows",
    "prefetched_replay",
    "synthetic_offline_loopback",
})

CONTROL_ACTIONS = frozenset({"none", "pause", "stop"})
CONTROL_ACK_STAGES = frozenset({
    "requested",
    "dispatched",
    "received",
    "applied",
    "checkpointed",
    "resumed_verified",
    "rejected_expired",
    "rejected_session_mismatch",
    "dispatch_failed",
})

REQUIRED_DRIVER_METHODS: tuple[str, ...] = (
    "describe_driver",
    "validate_runtime_config",
    "connect_ssh_pinned",
    "check_remote_stage_and_direct_ready",
    "snapshot_compute_usage",
    "allocate_single_owned_vm",
    "exchange_public_cert_pin",
    "start_ephemeral_relay",
    "run_remote_compute",
    "stat_remote_artifacts",
    "read_remote_proc_identity",
    "signal_remote_pid",
    "stop_owned_vm",
    "close_ssh",
)

SENSITIVE_RECEIPT_KEYS = frozenset({
    "password",
    "passwd",
    "secret",
    "token",
    "auth_token",
    "api_key",
    "private_key",
    "client_key",
    "server_key",
    "key_pem",
    "server_host",
    "server_port",
    "relay_endpoint_ref",
    "raw_text",
    "model_prose",
    "stdout_raw_prose",
})

FORBIDDEN_PAYLOAD_JSON_KEYS = frozenset({
    "team_notice",
    "assistant_receipt",
    "old_experiment_goal",
    "auto_question",
    "blind_answer",
    "credentials",
})


class DriverUnavailableError(RuntimeError):
    """Raised when a required execution driver is absent or disabled."""


class DriverContractError(RuntimeError):
    """Raised when an adapter fails schema, pin, or safety boundary checks."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(262144), b""):
            h.update(ch)
    return h.hexdigest()


def parse_linux_proc_stat_start_ticks(stat_line: str) -> int | None:
    """Parse field 22 (starttime ticks) from `/proc/<pid>/stat`, safe against spaces/parens in comm."""
    if not isinstance(stat_line, str):
        return None
    rparen = stat_line.rfind(")")
    if rparen < 0:
        return None
    rest = stat_line[rparen + 1 :].strip().split()
    # Field 3 (state) is rest[0], so field 22 (starttime) is rest[19].
    if len(rest) <= 19:
        return None
    try:
        val = int(rest[19])
        return val if val >= 0 else None
    except ValueError:
        return None


def sanitize_receipt_obj(obj: Any) -> Any:
    """Recursively strip any accidental secret/endpoint/raw-prose fields before persisting receipts."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            lk = str(k).lower()
            if lk in SENSITIVE_RECEIPT_KEYS or lk.endswith("_private_key_pem") or lk.endswith("_password"):
                continue
            out[str(k)] = sanitize_receipt_obj(v)
        return out
    if isinstance(obj, list):
        return [sanitize_receipt_obj(x) for x in obj]
    return obj


class D3ExecutionDriver(Protocol):
    """Protocol implemented by private live deployment adapters or offline I/O simulators."""

    def describe_driver(self) -> dict[str, Any]: ...
    def validate_runtime_config(self, plan: dict[str, Any]) -> dict[str, Any]: ...
    def connect_ssh_pinned(self, *, keepalive_sec: int, host_key_policy: str, known_hosts_path: str) -> Any: ...
    def check_remote_stage_and_direct_ready(self, ssh_client: Any, plan: dict[str, Any]) -> dict[str, Any]: ...
    def snapshot_compute_usage(self) -> dict[str, Any]: ...
    def allocate_single_owned_vm(self, plan: dict[str, Any], session_marker: str) -> dict[str, Any]: ...
    def exchange_public_cert_pin(self, vm_info: dict[str, Any], session_marker: str) -> dict[str, Any]: ...
    def start_ephemeral_relay(
        self,
        ssh_client: Any,
        plan: dict[str, Any],
        vm_cert_info: dict[str, Any],
        session_marker: str,
    ) -> dict[str, Any]: ...
    def run_remote_compute(
        self,
        vm_info: dict[str, Any],
        relay_info: dict[str, Any],
        plan: dict[str, Any],
        control_callback: Callable[[], str | None] | None = None,
    ) -> dict[str, Any]: ...
    def stat_remote_artifacts(
        self,
        ssh_client: Any,
        plan: dict[str, Any],
        session_marker: str,
    ) -> dict[str, dict[str, Any]]: ...
    def read_remote_proc_identity(self, ssh_client: Any, pid: int) -> dict[str, Any] | None: ...
    def signal_remote_pid(self, ssh_client: Any, pid: int) -> None: ...
    def stop_owned_vm(self, vm_info: dict[str, Any], session_marker: str) -> dict[str, Any]: ...
    def close_ssh(self, ssh_client: Any) -> None: ...


class NullNoDriver:
    """Explicit no-driver sentinel: NEVER fakes readiness, NEVER returns empty success."""

    def describe_driver(self) -> dict[str, Any]:
        return {
            "protocol_schema": PROTOCOL_SCHEMA,
            "driver_kind": "none",
            "driver_id": "null_no_driver",
            "driver_version": "1.0",
            "driver_source_sha256": None,
            "is_simulated_io": False,
            "real_external_capable": False,
            "requires_private_config": False,
        }

    def validate_runtime_config(self, plan: dict[str, Any]) -> dict[str, Any]:
        return {"ok": False, "issues": ["no_execution_driver_attached"]}

    def _deny(self, op: str) -> Any:
        raise DriverUnavailableError(f"driver_unavailable_cannot_execute:{op}")

    def connect_ssh_pinned(self, *, keepalive_sec: int, host_key_policy: str, known_hosts_path: str) -> Any:
        return self._deny("connect_ssh_pinned")

    def check_remote_stage_and_direct_ready(self, ssh_client: Any, plan: dict[str, Any]) -> dict[str, Any]:
        return self._deny("check_remote_stage_and_direct_ready")

    def snapshot_compute_usage(self) -> dict[str, Any]:
        return self._deny("snapshot_compute_usage")

    def allocate_single_owned_vm(self, plan: dict[str, Any], session_marker: str) -> dict[str, Any]:
        return self._deny("allocate_single_owned_vm")

    def exchange_public_cert_pin(self, vm_info: dict[str, Any], session_marker: str) -> dict[str, Any]:
        return self._deny("exchange_public_cert_pin")

    def start_ephemeral_relay(
        self,
        ssh_client: Any,
        plan: dict[str, Any],
        vm_cert_info: dict[str, Any],
        session_marker: str,
    ) -> dict[str, Any]:
        return self._deny("start_ephemeral_relay")

    def run_remote_compute(
        self,
        vm_info: dict[str, Any],
        relay_info: dict[str, Any],
        plan: dict[str, Any],
        control_callback: Callable[[], str | None] | None = None,
    ) -> dict[str, Any]:
        return self._deny("run_remote_compute")

    def stat_remote_artifacts(
        self,
        ssh_client: Any,
        plan: dict[str, Any],
        session_marker: str,
    ) -> dict[str, dict[str, Any]]:
        return self._deny("stat_remote_artifacts")

    def read_remote_proc_identity(self, ssh_client: Any, pid: int) -> dict[str, Any] | None:
        return self._deny("read_remote_proc_identity")

    def signal_remote_pid(self, ssh_client: Any, pid: int) -> None:
        self._deny("signal_remote_pid")

    def stop_owned_vm(self, vm_info: dict[str, Any], session_marker: str) -> dict[str, Any]:
        return self._deny("stop_owned_vm")

    def close_ssh(self, ssh_client: Any) -> None:
        return None


def validate_driver_interface_and_provenance(driver: Any) -> dict[str, Any]:
    """Validate that an object implements every required hook and exposes consistent provenance."""
    if driver is None:
        raise DriverContractError("driver_is_none")
    missing = [m for m in REQUIRED_DRIVER_METHODS if not callable(getattr(driver, m, None))]
    if missing:
        raise DriverContractError(f"driver_missing_methods:{missing}")
    info = driver.describe_driver()
    if not isinstance(info, dict):
        raise DriverContractError("driver_describe_not_dict")
    for k in ("protocol_schema", "driver_kind", "driver_id", "driver_version", "is_simulated_io", "real_external_capable"):
        if k not in info:
            raise DriverContractError(f"driver_describe_missing_key:{k}")
    if info["protocol_schema"] != PROTOCOL_SCHEMA:
        raise DriverContractError(f"driver_protocol_schema_mismatch:{info['protocol_schema']}")
    if info["is_simulated_io"] is True and info["real_external_capable"] is True:
        raise DriverContractError("driver_contradiction_simulated_and_real_capable")
    return {
        "protocol_schema": str(info["protocol_schema"]),
        "driver_kind": str(info["driver_kind"]),
        "driver_id": str(info["driver_id"]),
        "driver_version": str(info["driver_version"]),
        "driver_source_sha256": info.get("driver_source_sha256"),
        "is_simulated_io": bool(info["is_simulated_io"]),
        "real_external_capable": bool(info["real_external_capable"]),
        "requires_private_config": bool(info.get("requires_private_config", False)),
    }


def load_driver_adapter(
    adapter_path: str | Path,
    *,
    expected_sha256: str | None = None,
    factory_kwargs: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Verify SHA-256 of an external adapter Python file before loading its `build_d3_driver` factory."""
    ap = Path(adapter_path).resolve()
    if not ap.is_file():
        raise FileNotFoundError(f"driver_adapter_missing:{ap.name}")
    actual_sha = sha256_file(ap)
    if expected_sha256 is not None:
        exp = str(expected_sha256).strip().lower()
        if not exp or actual_sha != exp:
            raise DriverContractError("driver_adapter_sha256_mismatch")
    spec = importlib.util.spec_from_file_location(f"zb02_d3_adapter_{actual_sha[:12]}", str(ap))
    if spec is None or spec.loader is None:
        raise DriverContractError("driver_adapter_import_spec_failed")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    factory = getattr(mod, "build_d3_driver", None)
    if not callable(factory):
        raise DriverContractError("driver_adapter_missing_build_d3_driver")
    driver = factory(**(factory_kwargs or {}))
    prov = validate_driver_interface_and_provenance(driver)
    prov["loaded_adapter_file_name"] = ap.name
    prov["loaded_adapter_sha256"] = actual_sha
    # Never let an adapter lie about its source digest when we computed it from disk.
    if prov.get("driver_source_sha256") and str(prov["driver_source_sha256"]).lower() != actual_sha:
        raise DriverContractError("driver_reported_sha256_mismatch_actual_file")
    prov["driver_source_sha256"] = actual_sha
    return driver, prov


def validate_public_payload_dir(
    payload_dir: str | Path,
    *,
    expected_acquisition_kind: str | None = None,
    forbid_replay: bool = False,
) -> dict[str, Any]:
    """Validate minimal public Chinese payload dir: hygiene, raw hashes, and honest acquisition provenance."""
    pd = Path(payload_dir).resolve()
    issues: list[str] = []
    if not pd.is_dir():
        return {"ok": False, "issues": ["payload_dir_missing"], "provenance_items": []}
    mf_p = pd / "payload_manifest.json"
    if not mf_p.is_file():
        return {"ok": False, "issues": ["payload_manifest_missing"], "provenance_items": []}

    for p in sorted(pd.rglob("*")):
        if p.is_file():
            rel = p.relative_to(pd).as_posix()
            low = rel.lower()
            if any(bad in low for bad in FORBIDDEN_BUNDLE_SUBSTRINGS):
                issues.append(f"forbidden_payload_file:{rel}")

    try:
        mf = json.loads(mf_p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "issues": [f"payload_manifest_unparseable:{type(exc).__name__}"], "provenance_items": []}
    if not isinstance(mf, dict):
        return {"ok": False, "issues": ["payload_manifest_not_dict"], "provenance_items": []}

    # Reject forbidden keys anywhere at top level or inside items.
    for fk in FORBIDDEN_PAYLOAD_JSON_KEYS:
        if fk in mf:
            issues.append(f"forbidden_payload_key:{fk}")
    if mf.get("subject_autonomous_access") is True:
        issues.append("invalid_claim_subject_autonomous_access_on_pushed_payload")
    if mf.get("delegation_test_enabled") is True:
        issues.append("delegation_test_forbidden_in_d3_payload")

    raw_dir = pd / "raw_files"
    provenance_items: list[dict[str, Any]] = []
    replay_items = mf.get("replay_items") or []
    p1_fresh_items = mf.get("fresh_phase1_articles") or []
    fresh_items = mf.get("fresh_articles") or []
    if forbid_replay and len(replay_items) > 0:
        issues.append("replay_items_forbidden_for_fresh_only_run")

    for bucket, items in (("replay_items", replay_items), ("fresh_phase1_articles", p1_fresh_items), ("fresh_articles", fresh_items)):
        if not isinstance(items, list):
            issues.append(f"payload_bucket_not_list:{bucket}")
            continue
        for idx, it in enumerate(items):
            if not isinstance(it, dict):
                issues.append(f"payload_item_not_dict:{bucket}[{idx}]")
                continue
            for fk in FORBIDDEN_PAYLOAD_JSON_KEYS:
                if fk in it:
                    issues.append(f"forbidden_item_key:{bucket}[{idx}].{fk}")
            if it.get("subject_autonomous_access") is True:
                issues.append(f"invalid_item_autonomous_claim:{bucket}[{idx}]")
            acq = str(it.get("acquisition_kind") or ("prefetched_replay" if bucket == "replay_items" else ""))
            if not acq:
                issues.append(f"missing_acquisition_kind:{bucket}[{idx}]")
            elif acq not in ALLOWED_ACQUISITION_KINDS:
                issues.append(f"unknown_acquisition_kind:{bucket}[{idx}]:{acq}")
            if expected_acquisition_kind and acq != expected_acquisition_kind:
                issues.append(f"unexpected_acquisition_kind:{bucket}[{idx}]:{acq}!={expected_acquisition_kind}")
            rf_name = str(it.get("raw_file") or "")
            exp_sha = str(it.get("raw_sha256") or "").lower()
            if not rf_name or "/" in rf_name or "\\" in rf_name or ".." in rf_name:
                issues.append(f"invalid_raw_file_name:{bucket}[{idx}]")
                continue
            rf_p = raw_dir / rf_name
            if not rf_p.is_file():
                issues.append(f"missing_raw_file:{rf_name}")
                continue
            got_sha = sha256_file(rf_p)
            if not exp_sha or got_sha != exp_sha:
                issues.append(f"raw_file_sha256_mismatch:{rf_name}")
            provenance_items.append({
                "bucket": bucket,
                "index": idx,
                "source_id": str(it.get("source_id") or ""),
                "raw_file": rf_name,
                "raw_sha256": got_sha,
                "bytes": rf_p.stat().st_size,
                "acquisition_kind": acq,
                "subject_autonomous_access": False,
            })

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "payload_manifest_sha256": sha256_file(mf_p),
        "replay_items_count": len(replay_items) if isinstance(replay_items, list) else 0,
        "fresh_phase1_articles_count": len(p1_fresh_items) if isinstance(p1_fresh_items, list) else 0,
        "fresh_articles_count": len(fresh_items) if isinstance(fresh_items, list) else 0,
        "subject_autonomous_access": False,
        "provenance_items": provenance_items,
    }


def _parse_utc_iso_strict(val: Any) -> datetime.datetime | None:
    s = str(val or "").strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            return None
        return dt.astimezone(datetime.timezone.utc)
    except Exception:
        return None


def parse_and_validate_control_cmd(
    raw_cmd: Any,
    *,
    expected_session_marker: str,
    now_utc: str,
    last_applied_seq: int = 0,
) -> dict[str, Any]:
    """Validate a single-session pause/stop control record (stop > pause, expiry enforced)."""
    if not isinstance(raw_cmd, dict):
        return {"valid": False, "reason": "control_not_dict", "action": "none"}
    sid = str(raw_cmd.get("session_marker") or raw_cmd.get("session_tag") or "").strip()
    if not sid or sid != str(expected_session_marker):
        return {"valid": False, "reason": "session_mismatch", "action": "none"}
    act = str(raw_cmd.get("action") or raw_cmd.get("signal") or "none").strip().lower()
    if act not in CONTROL_ACTIONS:
        return {"valid": False, "reason": f"invalid_action:{act}", "action": "none"}
    if act == "none":
        return {"valid": True, "action": "none", "seq": int(raw_cmd.get("seq") or 0), "command_id": str(raw_cmd.get("command_id") or "")}
    try:
        seq = int(raw_cmd.get("seq"))
    except Exception:
        return {"valid": False, "reason": "missing_or_invalid_seq", "action": "none"}
    if seq < int(last_applied_seq):
        return {"valid": False, "reason": "stale_seq", "action": "none", "seq": seq}
    iss = str(raw_cmd.get("issued_utc") or "").strip()
    if iss and _parse_utc_iso_strict(iss) is None:
        return {"valid": False, "reason": "invalid_issued_utc", "action": act, "seq": seq, "command_id": str(raw_cmd.get("command_id") or "")}
    exp = str(raw_cmd.get("expires_utc") or "").strip()
    if exp:
        dt_exp = _parse_utc_iso_strict(exp)
        dt_now = _parse_utc_iso_strict(now_utc)
        if dt_exp is None or dt_now is None:
            return {"valid": False, "reason": "invalid_expires_utc", "action": act, "seq": seq, "command_id": str(raw_cmd.get("command_id") or "")}
        if dt_now > dt_exp:
            return {
                "valid": False,
                "expired": True,
                "reason": "command_expired",
                "action": act,
                "seq": seq,
                "command_id": str(raw_cmd.get("command_id") or ""),
            }
    return {
        "valid": True,
        "expired": False,
        "action": act,
        "seq": seq,
        "command_id": str(raw_cmd.get("command_id") or f"cmd_{seq}"),
        "issued_utc": iss,
        "expires_utc": exp,
    }


def validate_control_cmd_file(
    cmd_path: str | Path,
    *,
    expected_session_marker: str,
    now_utc: str,
    last_applied_seq: int = 0,
) -> dict[str, Any]:
    """Safely read & validate an operator pause/stop command JSON file (never ignores foreign marker)."""
    cp = Path(cmd_path)
    if not cp.is_file():
        return {"present": False, "valid": False, "reason": "absent", "action": "none"}
    try:
        raw = json.loads(cp.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"present": True, "valid": False, "reason": f"unparseable:{type(exc).__name__}", "action": "none"}
    res = parse_and_validate_control_cmd(
        raw,
        expected_session_marker=expected_session_marker,
        now_utc=now_utc,
        last_applied_seq=last_applied_seq,
    )
    res["present"] = True
    return res


def reconcile_tech_control_probe_evidence(
    *,
    expected_session_marker: str,
    expected_control_action: str,
    windows_cmd_disk: Any,
    windows_status_disk: Any,
    adapter_control_evidence: Any,
    remote_summary: Any,
    run_started_utc: str | None = None,
    run_finished_utc: str | None = None,
    clock_skew_sec: float = 2.0,
) -> dict[str, Any]:
    """Cross-verify Windows issued command, dispatch ledger, remote summary/events, relay acks, and persisted status.

    Refuses to trust two summary booleans or hard-filled flags. Returns explicit first mismatch,
    denominator (`checks_passed / checks_total`), paired command, superseded/unresolved commands.
    """
    exp_sid = str(expected_session_marker or "").strip()
    exp_act = str(expected_control_action or "any").strip().lower()
    mismatches: list[str] = []
    checks: dict[str, bool] = {}

    def _rec(name: str, ok_v: bool, err: str = "") -> None:
        checks[name] = bool(ok_v)
        if not ok_v and err:
            mismatches.append(err)

    dt_start = _parse_utc_iso_strict(run_started_utc)
    dt_end = _parse_utc_iso_strict(run_finished_utc)
    skew = datetime.timedelta(seconds=max(0.0, float(clock_skew_sec)))

    def _in_run_window(utc_s: Any) -> bool:
        dt_v = _parse_utc_iso_strict(utc_s)
        if dt_v is None:
            return False
        if dt_start is not None and dt_v < (dt_start - skew):
            return False
        if dt_end is not None and dt_v > (dt_end + skew):
            return False
        return True

    # 1. Remote summary identity & record kind
    rs = remote_summary if isinstance(remote_summary, dict) else None
    c1_ok = bool(
        rs is not None
        and rs.get("record_kind") == "technical_control_probe_only"
        and rs.get("is_technical_probe_only") is True
        and str(rs.get("session_marker") or "") == exp_sid
        and rs.get("diagnostic_status") == "tech_control_probe_ok"
    )
    if rs is None:
        _rec("remote_identity_and_kind", False, "remote_summary_not_dict")
    elif str(rs.get("session_marker") or "") != exp_sid:
        _rec("remote_identity_and_kind", False, f"remote_session_mismatch:{rs.get('session_marker')}!={exp_sid}")
    elif rs.get("record_kind") != "technical_control_probe_only" or rs.get("is_technical_probe_only") is not True:
        _rec("remote_identity_and_kind", False, "remote_record_kind_not_tech_probe")
    elif rs.get("diagnostic_status") != "tech_control_probe_ok":
        _rec("remote_identity_and_kind", False, f"remote_status_not_ok:{rs.get('diagnostic_status')}")
    else:
        _rec("remote_identity_and_kind", True)

    # 2. Strict zero-side-effect verification (NEVER hard-fill missing or True as False!)
    zero_fields = (
        "weights_fetched", "model_loaded", "inference_called", "web_fetched",
        "subject_archive_created", "control_db_created", "natural_memory_written",
    )
    bad_zero: list[str] = []
    if rs is None:
        bad_zero.append("remote_summary_missing")
    else:
        for zf in zero_fields:
            if rs.get(zf) is not False:
                bad_zero.append(f"{zf}={rs.get(zf)!r}")
        for cf in ("counts_as_subject_pause", "counts_as_subject_checkpoint", "counts_as_release_or_closeout"):
            if cf in rs and rs.get(cf) is not False:
                bad_zero.append(f"{cf}={rs.get(cf)!r}")
        if rs.get("archive_state") is not None and rs.get("archive_state") != "no_archive_yet":
            bad_zero.append(f"archive_state={rs.get('archive_state')!r}")
        if rs.get("control_db_state") is not None and rs.get("control_db_state") != "absent":
            bad_zero.append(f"control_db_state={rs.get('control_db_state')!r}")
        if rs.get("subject_archive_state") is not None and rs.get("subject_archive_state") != "no_archive_yet":
            bad_zero.append(f"subject_archive_state={rs.get('subject_archive_state')!r}")
    _rec("zero_side_effects_strict", len(bad_zero) == 0, f"side_effect_flag_violation:{','.join(bad_zero)}" if bad_zero else "")

    # 3. Windows issued & dispatched ledger (consistent between disk status and returned adapter evidence)
    st_disk = windows_status_disk if isinstance(windows_status_disk, dict) else None
    adp_ev = adapter_control_evidence if isinstance(adapter_control_evidence, dict) else None
    disp_disk = st_disk.get("dispatched_commands") if (st_disk and isinstance(st_disk.get("dispatched_commands"), list)) else None
    disp_adp = adp_ev.get("dispatched_commands") if (adp_ev and isinstance(adp_ev.get("dispatched_commands"), list)) else None
    disp_src: list[dict[str, Any]] = []
    c3_err = ""
    if disp_disk is None and disp_adp is None:
        c3_err = "windows_dispatched_commands_missing"
    elif disp_disk is not None and disp_adp is not None and len(disp_disk) != len(disp_adp):
        c3_err = "dispatched_commands_disk_vs_adapter_count_mismatch"
    else:
        cand = disp_disk if disp_disk is not None else (disp_adp or [])
        if disp_disk is not None and disp_adp is not None:
            for a_i, b_i in zip(disp_disk, disp_adp):
                if (
                    str(a_i.get("session_marker") or "") != str(b_i.get("session_marker") or "")
                    or str(a_i.get("command_id") or "") != str(b_i.get("command_id") or "")
                    or a_i.get("seq") != b_i.get("seq")
                    or str(a_i.get("action") or "") != str(b_i.get("action") or "")
                ):
                    c3_err = "dispatched_commands_disk_vs_adapter_content_mismatch"
                    break
        if not c3_err:
            if not cand:
                c3_err = "no_command_dispatched_by_windows"
            else:
                seen_keys: set[tuple[int, str, str]] = set()
                prev_seq = 0
                saw_stop = False
                for dc in cand:
                    if not isinstance(dc, dict):
                        c3_err = "dispatched_command_entry_not_dict"
                        break
                    dc_sid = str(dc.get("session_marker") or "").strip()
                    dc_cid = str(dc.get("command_id") or "").strip()
                    dc_act = str(dc.get("action") or "").strip().lower()
                    dc_seq = dc.get("seq")
                    if dc_sid != exp_sid:
                        c3_err = f"dispatched_session_mismatch:{dc_sid}!={exp_sid}"
                        break
                    if not dc_cid or not isinstance(dc_seq, int) or isinstance(dc_seq, bool) or dc_seq <= 0:
                        c3_err = "dispatched_command_invalid_id_or_seq"
                        break
                    if dc_act not in ("pause", "stop"):
                        c3_err = f"dispatched_command_invalid_action:{dc_act}"
                        break
                    key = (dc_seq, dc_cid, dc_act)
                    if key in seen_keys:
                        c3_err = f"duplicate_command_dispatch:{dc_seq}:{dc_cid}"
                        break
                    if dc_seq <= prev_seq:
                        c3_err = f"dispatched_seq_not_strictly_increasing:{dc_seq}<={prev_seq}"
                        break
                    if saw_stop and dc_act == "pause":
                        c3_err = "dispatched_downgrade_pause_after_stop"
                        break
                    if dc_act == "stop":
                        saw_stop = True
                    seen_keys.add(key)
                    prev_seq = dc_seq
                    disp_src.append(dc)
        if not c3_err and isinstance(windows_cmd_disk, dict):
            cmd_sid = str(windows_cmd_disk.get("session_marker") or "").strip()
            if cmd_sid != exp_sid:
                c3_err = f"windows_cmd_disk_session_mismatch:{cmd_sid}!={exp_sid}"
            else:
                cmd_val = parse_and_validate_control_cmd(
                    windows_cmd_disk,
                    expected_session_marker=exp_sid,
                    now_utc=str(run_started_utc or run_finished_utc or "1970-01-01T00:00:00Z"),
                    last_applied_seq=0,
                )
                if cmd_val.get("valid") and cmd_val.get("action") in ("pause", "stop"):
                    c_key = (int(cmd_val["seq"]), str(cmd_val["command_id"]), str(cmd_val["action"]))
                    has_match = any((d["seq"], str(d["command_id"]), str(d["action"])) == c_key for d in disp_src)
                    if not has_match:
                        c3_err = f"windows_cmd_disk_not_in_dispatched_ledger:{c_key[0]}:{c_key[1]}:{c_key[2]}"
        if not c3_err and st_disk is not None and int(st_disk.get("dispatch_errors") or 0) > 0:
            c3_err = f"dispatch_errors_nonzero:{st_disk.get('dispatch_errors')}"
    _rec("windows_dispatched_ledger_valid", not c3_err, c3_err)

    # 4. Exact 4-tuple pairing: remote claimed command vs real Windows-dispatched command & expected action
    cst = (rs.get("control_state") if (rs and isinstance(rs.get("control_state"), dict)) else {})
    r_seq = cst.get("last_seq")
    r_cid = str(cst.get("active_command_id") or "").strip()
    r_act = str(cst.get("active_action") or "").strip().lower()
    r_iss = str(cst.get("issued_utc") or "").strip()
    paired_cmd: dict[str, Any] | None = None
    c4_err = ""
    if not disp_src:
        c4_err = "cannot_pair_without_dispatched_command"
    elif not isinstance(r_seq, int) or isinstance(r_seq, bool) or r_seq <= 0 or not r_cid or r_act not in ("pause", "stop"):
        c4_err = f"remote_command_fields_invalid:seq={r_seq},id={r_cid},act={r_act}"
    else:
        for dc in disp_src:
            if int(dc["seq"]) == r_seq and str(dc["command_id"]) == r_cid and str(dc["action"]) == r_act:
                paired_cmd = dc
                break
        if paired_cmd is None:
            c4_err = f"remote_command_not_paired_with_windows_dispatch:seq={r_seq},id={r_cid},act={r_act}"
        elif paired_cmd.get("issued_utc") and r_iss and str(paired_cmd["issued_utc"]) != r_iss:
            c4_err = "paired_command_issued_utc_mismatch"
        elif exp_act != "any" and r_act != exp_act:
            c4_err = f"expected_action_mismatch:{r_act}!={exp_act}"
    _rec("remote_paired_with_dispatched_4tuple", not c4_err, c4_err)

    # 5. Stop priority & newer/higher-priority command resolution
    superseded: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    if paired_cmd is not None:
        p_seq = int(paired_cmd["seq"])
        p_act = str(paired_cmd["action"])
        for dc in disp_src:
            if int(dc["seq"]) < p_seq:
                superseded.append({"seq": dc["seq"], "command_id": dc["command_id"], "action": dc["action"], "reason": "superseded_by_later_paired_command"})
            elif int(dc["seq"]) > p_seq:
                unresolved.append({"seq": dc["seq"], "command_id": dc["command_id"], "action": dc["action"], "reason": "newer_command_unacked"})
            elif str(dc["action"]) == "stop" and p_act == "pause":
                unresolved.append({"seq": dc["seq"], "command_id": dc["command_id"], "action": dc["action"], "reason": "stop_priority_unresolved"})
    _rec("no_unresolved_newer_or_stop_command", paired_cmd is not None and len(unresolved) == 0, "unresolved_newer_or_stop_command" if (paired_cmd is not None and unresolved) else ("" if paired_cmd is not None else "no_paired_command_for_priority_check"))

    # 6. Separate validation of remote running heartbeat ack
    events = cst.get("events") if isinstance(cst.get("events"), list) else []
    expected_run_cid = f"probe_start_{exp_sid}"
    run_evs = [
        ev for ev in events
        if isinstance(ev, dict)
        and ev.get("stage") == "tech_probe_running"
        and str(ev.get("session_tag") or "") == exp_sid
        and ev.get("seq") == 0
        and str(ev.get("command_id") or "") == expected_run_cid
        and str(ev.get("phase") or "") == "tech_control_probe"
        and _in_run_window(ev.get("utc"))
    ]
    c6_ok = bool(rs is not None and rs.get("running_ack_ok") is True and len(run_evs) >= 1)
    _rec("remote_running_ack_valid", c6_ok, "remote_running_ack_missing_or_invalid" if not c6_ok else "")

    # 7. Remote per-command received/applied events & counter self-consistency
    rec_evs = [
        ev for ev in events
        if isinstance(ev, dict)
        and ev.get("stage") == "received"
        and str(ev.get("session_tag") or "") == exp_sid
        and paired_cmd is not None
        and ev.get("seq") == int(paired_cmd["seq"])
        and str(ev.get("command_id") or "") == str(paired_cmd["command_id"])
        and str(ev.get("action") or "").lower() == str(paired_cmd["action"])
        and _in_run_window(ev.get("utc"))
    ]
    app_evs = [
        ev for ev in events
        if isinstance(ev, dict)
        and ev.get("stage") == "applied"
        and str(ev.get("session_tag") or "") == exp_sid
        and paired_cmd is not None
        and ev.get("seq") == int(paired_cmd["seq"])
        and str(ev.get("command_id") or "") == str(paired_cmd["command_id"])
        and str(ev.get("action") or "").lower() == str(paired_cmd["action"])
        and _in_run_window(ev.get("utc"))
    ]
    wrong_session_evs = [ev for ev in events if isinstance(ev, dict) and str(ev.get("session_tag") or "") != exp_sid]
    ack_ok_cnt = cst.get("ack_ok_count")
    ack_fail_cnt = cst.get("ack_fail_count")
    polls_tot = cst.get("ctrl_polls_total")
    polls_ok = cst.get("ctrl_polls_ok")
    c7_err = ""
    if rs is None:
        c7_err = "remote_summary_missing"
    elif wrong_session_evs:
        c7_err = "remote_event_session_mismatch"
    elif rs.get("control_probe_received_ok") is not True or rs.get("control_probe_ack_ok") is not True:
        c7_err = "remote_probe_flags_not_true"
    elif rs.get("received_ack_ok") is not True or rs.get("applied_ack_ok") is not True:
        c7_err = "remote_sub_ack_flag_not_true"
    elif len(rec_evs) < 1 or len(app_evs) < 1:
        c7_err = f"remote_events_missing_paired_acks:rec={len(rec_evs)},app={len(app_evs)}"
    elif not isinstance(ack_ok_cnt, int) or isinstance(ack_ok_cnt, bool) or ack_ok_cnt < 3:
        c7_err = f"remote_ack_ok_count_too_low:{ack_ok_cnt}"
    elif not isinstance(ack_fail_cnt, int) or isinstance(ack_fail_cnt, bool) or ack_fail_cnt != 0:
        c7_err = f"remote_ack_fail_count_nonzero_or_missing:{ack_fail_cnt}"
    elif ack_ok_cnt > len(events) or (ack_ok_cnt + ack_fail_cnt) != len(events):
        c7_err = f"remote_ack_counters_vs_events_contradiction:ok={ack_ok_cnt},fail={ack_fail_cnt},events={len(events)}"
    elif not isinstance(polls_tot, int) or polls_tot < 1 or not isinstance(polls_ok, int) or polls_ok < 1:
        c7_err = f"remote_poll_counters_invalid:total={polls_tot},ok={polls_ok}"
    elif cst.get("control_channel_lost") is True:
        c7_err = "remote_control_channel_lost"
    else:
        dt_r0 = _parse_utc_iso_strict(run_evs[0].get("utc")) if run_evs else None
        dt_rc = _parse_utc_iso_strict(rec_evs[0].get("utc"))
        dt_ap = _parse_utc_iso_strict(app_evs[-1].get("utc"))
        dt_is = _parse_utc_iso_strict(r_iss) if r_iss else None
        if dt_rc is None or dt_ap is None or (dt_r0 is not None and dt_rc < dt_r0) or dt_ap < dt_rc:
            c7_err = "remote_ack_timestamps_out_of_order"
        elif dt_is is not None and dt_rc < (dt_is - skew):
            c7_err = "remote_received_before_issued_utc"
    _rec("remote_events_and_counters_consistent", not c7_err, c7_err)

    # 8. Relay-observed acks (captured via real relay `.ctrl_acks.jsonl` / `.ctrl_ack.json`)
    r_acks_src = None
    if adp_ev and isinstance(adp_ev.get("relay_acks_observed"), list):
        r_acks_src = adp_ev["relay_acks_observed"]
    elif st_disk and isinstance(st_disk.get("relay_acks_observed"), list):
        r_acks_src = st_disk["relay_acks_observed"]
    stale_acks = list((adp_ev or st_disk or {}).get("stale_or_preexisting_acks") or [])
    relay_run_ok = False
    relay_rec_ok = False
    relay_app_ok = False
    c8_err = ""
    if r_acks_src is None:
        c8_err = "relay_acks_observed_missing"
    elif paired_cmd is None:
        c8_err = "cannot_verify_relay_acks_without_paired_cmd"
    else:
        for ak in r_acks_src:
            if not isinstance(ak, dict):
                continue
            if str(ak.get("session_tag") or "") != exp_sid or not _in_run_window(ak.get("utc")):
                stale_acks.append({"stage": ak.get("stage"), "reason": "session_or_time_invalid"})
                continue
            if ak.get("stage") == "tech_probe_running" and ak.get("seq") == 0 and str(ak.get("command_id") or "") == expected_run_cid:
                relay_run_ok = True
            elif (
                ak.get("seq") == int(paired_cmd["seq"])
                and str(ak.get("command_id") or "") == str(paired_cmd["command_id"])
                and str(ak.get("action") or "").lower() == str(paired_cmd["action"])
            ):
                if ak.get("stage") == "received":
                    relay_rec_ok = True
                elif ak.get("stage") == "applied":
                    relay_app_ok = True
        if not (relay_run_ok and relay_rec_ok and relay_app_ok):
            c8_err = f"relay_acks_incomplete:run={relay_run_ok},rec={relay_rec_ok},app={relay_app_ok}"
    _rec("relay_observed_acks_paired", not c8_err, c8_err)

    # 9. Final local persisted `d3_control_status.json` must match & carry terminal `applied` for paired cmd!
    c9_err = ""
    if st_disk is None:
        c9_err = "local_d3_control_status_missing"
    elif str(st_disk.get("session_marker") or "") != exp_sid:
        c9_err = "local_status_session_mismatch"
    elif paired_cmd is None:
        c9_err = "cannot_verify_local_status_without_paired_cmd"
    else:
        la = st_disk.get("last_ack") if isinstance(st_disk.get("last_ack"), dict) else None
        if la is None:
            c9_err = "local_status_last_ack_missing"
        elif str(la.get("session_tag") or "") != exp_sid:
            c9_err = "local_status_last_ack_session_mismatch"
        elif la.get("stage") != "applied":
            c9_err = f"local_status_last_ack_not_applied:{la.get('stage')}"
        elif (
            la.get("seq") != int(paired_cmd["seq"])
            or str(la.get("command_id") or "") != str(paired_cmd["command_id"])
            or str(la.get("action") or "").lower() != str(paired_cmd["action"])
        ):
            c9_err = "local_status_last_ack_command_mismatch"
        elif not _in_run_window(la.get("utc")):
            c9_err = "local_status_last_ack_stale_or_outside_window"
        elif adp_ev and isinstance(adp_ev.get("last_ack"), dict):
            aa = adp_ev["last_ack"]
            if (aa.get("stage"), aa.get("seq"), aa.get("command_id"), aa.get("action")) != (la.get("stage"), la.get("seq"), la.get("command_id"), la.get("action")):
                c9_err = "local_status_vs_adapter_last_ack_mismatch"
        if not c9_err:
            import math as _math
            if st_disk.get("final_ack_terminal_seen") is not True:
                c9_err = "local_status_final_ack_terminal_not_true"
            elif adp_ev is not None and adp_ev.get("final_ack_terminal_seen") is not True:
                c9_err = "adapter_final_ack_terminal_not_true"
            else:
                rtt = st_disk.get("response_roundtrip_ms")
                if not isinstance(rtt, (int, float)) or isinstance(rtt, bool) or not _math.isfinite(float(rtt)) or float(rtt) < 0.0:
                    c9_err = f"local_status_response_roundtrip_ms_invalid:{rtt!r}"
                elif adp_ev is not None and adp_ev.get("response_roundtrip_ms") is not None:
                    artt = adp_ev.get("response_roundtrip_ms")
                    if not isinstance(artt, (int, float)) or isinstance(artt, bool) or not _math.isfinite(float(artt)) or abs(float(artt) - float(rtt)) > 1e-6:
                        c9_err = "adapter_vs_status_response_roundtrip_ms_mismatch"
                if not c9_err:
                    dt_iss_p = _parse_utc_iso_strict(paired_cmd.get("issued_utc")) if paired_cmd.get("issued_utc") else None
                    dt_disp_w = _parse_utc_iso_strict(st_disk.get("dispatched_utc") or paired_cmd.get("dispatched_utc"))
                    dt_first_w = _parse_utc_iso_strict(st_disk.get("first_response_ack_utc"))
                    dt_app_w = _parse_utc_iso_strict(st_disk.get("applied_ack_seen_utc"))
                    if dt_disp_w is None or dt_first_w is None or dt_app_w is None:
                        c9_err = "local_status_timing_timestamps_missing"
                    elif not (_in_run_window(st_disk.get("dispatched_utc") or paired_cmd.get("dispatched_utc")) and _in_run_window(st_disk.get("first_response_ack_utc")) and _in_run_window(st_disk.get("applied_ack_seen_utc"))):
                        c9_err = "local_status_timing_outside_run_window"
                    elif (dt_iss_p is not None and dt_disp_w < dt_iss_p) or dt_first_w < dt_disp_w or dt_app_w < dt_first_w:
                        c9_err = "local_status_timing_out_of_order"
    _rec("local_persisted_status_terminal_applied", not c9_err, c9_err)

    passed_n = sum(1 for v in checks.values() if v)
    total_n = len(checks)
    return {
        "ok": len(mismatches) == 0 and passed_n == total_n,
        "checks_passed": passed_n,
        "checks_total": total_n,
        "checks": checks,
        "first_mismatch": mismatches[0] if mismatches else None,
        "mismatches": mismatches,
        "paired_command": paired_cmd,
        "superseded_commands": superseded,
        "unresolved_commands": unresolved,
        "stale_or_preexisting_acks_count": len(stale_acks),
        "stale_or_preexisting_acks": stale_acks[:16],
        "running_ack_verified": c6_ok,
        "received_ack_verified": len(rec_evs) >= 1 and not c7_err,
        "applied_ack_verified": len(app_evs) >= 1 and not c7_err,
        "relay_ack_verified": not c8_err,
        "local_status_verified": not c9_err,
    }


def evaluate_dual_gate_entry(mode: str, entry: Any) -> dict[str, Any]:
    """Strictly validate one `pre-publish` gate verdict (rc + canonical verdict + semantic agreement)."""
    if mode not in ("release", "research_closeout"):
        return {"valid": False, "semantic_status": "invalid_mode", "rc": None, "allowed": False, "verdict": None}
    if not isinstance(entry, dict):
        return {"valid": False, "semantic_status": "invalid_not_dict", "rc": None, "allowed": False, "verdict": None}
    # Technical control probes MUST NEVER be accepted as release, closeout, or subject pause evidence.
    if (
        entry.get("is_technical_probe_only") is True
        or str(entry.get("record_kind") or "").strip() == "technical_control_probe_only"
        or str(entry.get("execution_mode") or "").strip() in ("offline_tech_control_sim", "attended_tech_control_live")
    ):
        return {"valid": False, "semantic_status": "invalid_technical_probe_not_gate_evidence", "rc": entry.get("rc"), "allowed": False, "verdict": entry.get("verdict")}
    rc = entry.get("rc")
    if not isinstance(rc, int) or isinstance(rc, bool):
        return {"valid": False, "semantic_status": "invalid_missing_rc", "rc": None, "allowed": False, "verdict": entry.get("verdict")}
    verdict = str(entry.get("verdict") or entry.get("decision") or "").strip()
    allowed_raw = entry.get("allowed")
    if not isinstance(allowed_raw, bool):
        return {"valid": False, "semantic_status": "invalid_missing_allowed_bool", "rc": rc, "allowed": False, "verdict": verdict or None}
    if not verdict:
        return {"valid": False, "semantic_status": "invalid_missing_verdict", "rc": rc, "allowed": False, "verdict": None}

    if mode == "release":
        allow_v = {"ALLOW_RELEASE"}
        defer_v = {"DEFER_RELEASE_TECHNICAL_PAUSE"}
        block_v = {"BLOCK_RELEASE"}
    else:
        # Exact canonical constants emitted by release_gate_r6.py (NO misspelled aliases!).
        allow_v = {"ALLOW_RESEARCH_CLOSEOUT", "ALLOW_RESEARCH_CLOSEOUT_NO_POSITIVES"}
        defer_v = {"DEFER_RESEARCH_CLOSEOUT_INCOMPLETE"}
        block_v = {"BLOCK_RESEARCH_CLOSEOUT"}

    if rc == 0:
        if allowed_raw is not True or verdict not in allow_v:
            return {"valid": False, "semantic_status": "invalid_rc0_semantic_mismatch", "rc": rc, "allowed": False, "verdict": verdict}
        return {"valid": True, "semantic_status": "allowed", "rc": 0, "allowed": True, "verdict": verdict}
    if rc == 3:
        if allowed_raw is not False:
            return {"valid": False, "semantic_status": "invalid_rc3_allowed_true", "rc": rc, "allowed": False, "verdict": verdict}
        if verdict in defer_v:
            return {"valid": True, "semantic_status": "deferred", "rc": 3, "allowed": False, "verdict": verdict}
        if verdict in block_v:
            return {"valid": True, "semantic_status": "blocked", "rc": 3, "allowed": False, "verdict": verdict}
        return {"valid": False, "semantic_status": "invalid_rc3_unknown_verdict", "rc": rc, "allowed": False, "verdict": verdict}
    return {"valid": False, "semantic_status": f"invalid_exit_code_{rc}", "rc": rc, "allowed": False, "verdict": verdict}


def extract_honest_phase_counters(phase_res: dict[str, Any]) -> dict[str, Any]:
    """Extract strictly evidenced per-phase counters (missing evidence stays None, NEVER guessed True!)."""
    summary = phase_res.get("summary") if isinstance(phase_res.get("summary"), dict) else {}
    pc = summary.get("phase_counters") if isinstance(summary.get("phase_counters"), dict) else {}
    acct = summary.get("accounting") if isinstance(summary.get("accounting"), dict) else {}
    sdbs = summary.get("subject_db_stats") if isinstance(summary.get("subject_db_stats"), dict) else {}

    def _opt_int(val: Any) -> int | None:
        return int(val) if isinstance(val, int) and not isinstance(val, bool) else None

    proc_started = bool(phase_res.get("pid") or pc.get("process_started") is True)
    perc_tok = _opt_int(pc.get("perception_forward_tokens_this_phase"))
    tot_perc = _opt_int(pc.get("total_tokens_perceived"))
    if tot_perc is None:
        tot_perc = _opt_int(sdbs.get("total_tokens_perceived"))
    gen_att = _opt_int(pc.get("generation_attempts"))
    if gen_att is None:
        gen_att = _opt_int(acct.get("generation_attempts"))
    ver_mo = _opt_int(pc.get("verified_model_outputs"))
    if ver_mo is None:
        ver_mo = _opt_int(acct.get("real_formal_model_outputs"))
    act_gen_tok = _opt_int(pc.get("actual_generated_tokens"))
    if act_gen_tok is None:
        act_gen_tok = _opt_int(sdbs.get("total_tokens_generated"))
    nat_eos = _opt_int(pc.get("native_eos_count"))
    if nat_eos is None:
        nat_eos = _opt_int(acct.get("native_eos_count"))

    raw_inf = pc.get("inference_called")
    if isinstance(raw_inf, bool):
        inf_called: bool | None = raw_inf
    elif isinstance(phase_res.get("inference_called"), bool):
        inf_called = bool(phase_res["inference_called"])
    elif gen_att is not None or tot_perc is not None:
        inf_called = bool((gen_att or 0) > 0 or (tot_perc or 0) > 0)
    else:
        inf_called = None

    return {
        "process_started": proc_started,
        "perception_forward_tokens_this_phase": perc_tok,
        "total_tokens_perceived": tot_perc,
        "generation_attempts": gen_att,
        "verified_model_outputs": ver_mo,
        "actual_generated_tokens": act_gen_tok,
        "native_eos_count": nat_eos,
        "inference_called": inf_called,
        "zero_demand_no_prompt": bool(gen_att == 0 and (tot_perc or 0) > 0) if gen_att is not None else None,
    }
