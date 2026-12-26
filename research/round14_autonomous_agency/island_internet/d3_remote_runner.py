"""Pure remote-compute session runner for ZeroBot-02 R14 D3 (zero secrets, zero hardcoded hosts).

Designed to run inside an isolated compute environment (or offline drill with injected outermost I/O):
- Verifies bundle SHA-256 and safe tar extraction before touching any runtime code.
- Verifies 01-ai/Yi-1.5-9B Base (80d5471b...) + verified v18 against the independent baseline,
  and places `trusted_manifest.json` strictly OUTSIDE `home_dir`.
- Zero inference when preflight, baseline, manifest, or user pause/stop check fails.
- Executes fresh isolated `v2` `phase1` and `phase2` in distinct OS subprocesses, honoring
  operator `pause`/`stop` transitions cleanly while preserving exact breakpoints.
- Preserves explicit payload acquisition provenance separately from subject autonomous access.
- Runs cross-run audit (no leaked raw prose) AND archives BOTH `release` and `research_closeout`
  pre-publish verdicts separately.
- Returns exact `expected_objects` and `upload_receipts` so the Windows control plane verifies
  1-to-1 remote disk bytes + SHA-256 BEFORE any VM shutdown.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import signal
import socket
import sqlite3
import ssl
import subprocess
import sys
import tarfile
import time
from typing import Any, Callable

# IMPORTANT (Order 57): Keep module top-level 100% Python stdlib ONLY so `d3_remote_runner.py`
# boots cleanly in an empty compute directory under `python -I` (isolated PYTHONPATH) and verifies
# `code_bundle.tar.gz` SHA-256 + manifest hashes BEFORE importing any bundled project module!
_CONTRACT_MOD_CACHE: dict[str, Any] = {}


def _load_verified_contract(r14_dir: pathlib.Path | None = None) -> tuple[Any, Any, Any]:
    """Lazy-import verified `d3_driver_contract` strictly AFTER bundle verification & extraction."""
    search_root = (r14_dir / "island_internet") if r14_dir is not None else pathlib.Path(__file__).resolve().parent
    key = str(search_root.resolve())
    if key in _CONTRACT_MOD_CACHE:
        m = _CONTRACT_MOD_CACHE[key]
        return m.evaluate_dual_gate_entry, m.extract_honest_phase_counters, m.parse_and_validate_control_cmd
    if key not in sys.path:
        sys.path.insert(0, key)
    dc_path = search_root / "d3_driver_contract.py"
    if not dc_path.is_file():
        raise FileNotFoundError(f"verified_contract_missing:{dc_path}")
    # Also confirm sibling deploy_control.py exists in the same verified tree (no repo cwd fallback!).
    dep_path = search_root / "deploy_control.py"
    if not dep_path.is_file():
        raise FileNotFoundError(f"verified_deploy_control_missing:{dep_path}")
    import d3_driver_contract as _dc  # type: ignore
    _CONTRACT_MOD_CACHE[key] = _dc
    return _dc.evaluate_dual_gate_entry, _dc.extract_honest_phase_counters, _dc.parse_and_validate_control_cmd


def _check_runtime_dependencies(model_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Check runtime deps & base model readiness honestly without assuming an old T4 VM exists."""
    req_pkgs = ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "cryptography")
    missing_pkgs = [p for p in req_pkgs if importlib.util.find_spec(p) is None]
    model_issues: list[str] = []
    if model_dir is not None:
        if not model_dir.is_dir():
            model_issues.append("model_dir_missing")
        else:
            for fn in ("config.json", "tokenizer.json"):
                if not (model_dir / fn).is_file():
                    model_issues.append(f"model_file_missing:{fn}")
    return {
        "ok": (len(missing_pkgs) == 0 and len(model_issues) == 0),
        "missing_python_packages": missing_pkgs,
        "model_dir_issues": model_issues,
        "dependency_owners": {
            "python_deps": "isolated_compute_runtime",
            "base_model": "authorized_operator_or_cache_script",
            "v18_adapter": "raksmart_direct_mtls_relay_only",
        },
    }


def _verify_and_extract_bundle(
    *,
    bundle_tar: pathlib.Path,
    expected_bundle_sha256: str,
    stage: pathlib.Path,
    verify_bootstrap_self: bool = True,
) -> dict[str, Any]:
    """Single canonical verification + extraction shared by bootstrap-verify-only AND full remote run."""
    if not bundle_tar.is_file():
        raise FileNotFoundError("bundle_tar_missing")
    actual_bundle_sha = sha256_file(bundle_tar)
    if not expected_bundle_sha256 or actual_bundle_sha != str(expected_bundle_sha256).lower():
        raise RuntimeError("bundle_sha256_mismatch")
    safe_extract_tar(bundle_tar, stage)
    mf_path = stage / "DEPLOY_MANIFEST.json"
    if not mf_path.is_file():
        raise RuntimeError("deploy_manifest_missing")
    dep_mf = json.loads(mf_path.read_text(encoding="utf-8"))
    r14_dir = stage / "code" / "research" / "round14_autonomous_agency"
    payload_dir = stage / "public_payload"
    for ep in dep_mf.get("required_entrypoints") or []:
        if not (r14_dir / ep).is_file():
            raise RuntimeError(f"deployed_entrypoint_missing:{ep}")
    for rel, spec in sorted((dep_mf.get("code_files") or {}).items()):
        fp = r14_dir / rel
        if not fp.is_file() or sha256_file(fp) != spec["sha256"]:
            raise RuntimeError(f"deployed_code_hash_mismatch:{rel}")
    for rel, spec in sorted((dep_mf.get("public_payload_files") or {}).items()):
        fp = payload_dir / rel
        if not fp.is_file() or sha256_file(fp) != spec["sha256"]:
            raise RuntimeError(f"deployed_payload_hash_mismatch:{rel}")
    if verify_bootstrap_self:
        boot_spec = (dep_mf.get("bootstrap_files") or {}).get("island_internet/d3_remote_runner.py")
        if boot_spec is not None:
            self_sha = sha256_file(pathlib.Path(__file__).resolve())
            if self_sha != boot_spec["sha256"]:
                raise RuntimeError("bootstrap_runner_sha256_mismatch")
    return {
        "ok": True,
        "manifest_schema": dep_mf.get("schema"),
        "code_files_verified": len(dep_mf.get("code_files") or {}),
        "public_payload_files_verified": len(dep_mf.get("public_payload_files") or {}),
        "bootstrap_files_verified": len(dep_mf.get("bootstrap_files") or {}),
        "runtime_dependency_contract": dep_mf.get("runtime_dependency_contract"),
        "bundle_sha256": actual_bundle_sha,
        "deploy_manifest_sha256": sha256_file(mf_path),
    }

STREAM_CHUNK = 262144
EXPECTED_REPO_ID = "01-ai/Yi-1.5-9B"
EXPECTED_REVISION = "80d5471b1eae28beae33e06eadbd4b48e74d4ce1"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_iso(val: str | None) -> datetime.datetime | None:
    s = str(val or "").strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc)
    except Exception:
        return None


def _latency_summary_ms(samples: list[float]) -> dict[str, Any]:
    if not samples:
        return {"count": 0, "min_ms": None, "median_ms": None, "max_ms": None}
    ss = sorted(samples)
    mid = len(ss) // 2
    med = ss[mid] if len(ss) % 2 == 1 else (ss[mid - 1] + ss[mid]) / 2.0
    return {
        "count": len(ss),
        "min_ms": round(ss[0], 2),
        "median_ms": round(med, 2),
        "max_ms": round(ss[-1], 2),
    }


def _classify_archive_states(
    bk_info: dict[str, Any],
    *,
    verified_archive_state: str | None = None,
    subject_ok_label: str = "backed_up",
) -> tuple[str, str]:
    """Strictly separate control DB (`internet.sqlite3`) state from subject archive (`free_life.sqlite3`) state."""
    errs = [str(e) for e in (bk_info.get("backup_errors") or [])]
    inet_err = any(e.startswith("internet_") for e in errs)
    subj_err = any(e.startswith("subject_") for e in errs)
    ctrl_state = "backup_failed" if inet_err else ("backed_up" if bk_info.get("internet_db_backed_up") else "absent")
    if subj_err:
        subj_state = "backup_failed"
    elif bk_info.get("subject_db_backed_up"):
        subj_state = subject_ok_label
    elif errs and not inet_err:
        subj_state = "backup_failed"
    else:
        subj_state = str(verified_archive_state or "no_archive_yet")
    return ctrl_state, subj_state


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(STREAM_CHUNK), b""):
            h.update(ch)
    return h.hexdigest()


def safe_extract_tar(
    tar_path: pathlib.Path,
    dst_dir: pathlib.Path,
    *,
    allowed_names: set[str] | None = None,
) -> list[str]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_root = dst_dir.resolve()
    extracted: list[str] = []
    with tarfile.open(str(tar_path), "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            name = m.name.replace("\\", "/")
            if name.startswith("/") or ".." in name.split("/") or m.issym() or m.islnk() or not (m.isfile() or m.isdir()):
                raise RuntimeError(f"unsafe_tar_member:{name}")
            if allowed_names is not None:
                if not m.isfile() or name not in allowed_names:
                    raise RuntimeError(f"unexpected_tar_member:{name}")
            target = (dst_root / name).resolve()
            if dst_root != target and dst_root not in target.parents:
                raise RuntimeError(f"tar_escape:{name}")
        if allowed_names is not None:
            got_names = {m.name for m in members if m.isfile()}
            if got_names != allowed_names:
                raise RuntimeError(f"tar_member_set_mismatch:{sorted(got_names)}")
        for m in members:
            if m.isdir():
                (dst_root / m.name).mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                out_p = dst_root / m.name
                out_p.parent.mkdir(parents=True, exist_ok=True)
                fobj = tf.extractfile(m)
                if fobj is None:
                    raise RuntimeError(f"unreadable_tar_member:{m.name}")
                with out_p.open("wb") as fh:
                    shutil.copyfileobj(fobj, fh, length=STREAM_CHUNK)
                extracted.append(m.name)
    return sorted(extracted)


def sqlite_online_backup(src_db: pathlib.Path, dst_db: pathlib.Path) -> dict[str, Any]:
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    dst = sqlite3.connect(str(dst_db))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return {"bytes": dst_db.stat().st_size, "sha256": sha256_file(dst_db)}


def pack_bundle(dst_tar: pathlib.Path, items: list[tuple[pathlib.Path, str]]) -> dict[str, Any]:
    with tarfile.open(str(dst_tar), "w:gz") as tf:
        for src, arc in items:
            if src.is_file():
                tf.add(str(src), arcname=arc)
            elif src.is_dir():
                for p in sorted(src.rglob("*")):
                    if p.is_file():
                        rel = p.relative_to(src).as_posix()
                        tf.add(str(p), arcname=f"{arc}/{rel}")
    return {"bytes": dst_tar.stat().st_size, "sha256": sha256_file(dst_tar)}


def _ro_rows(db_path: pathlib.Path, sql: str) -> list[dict[str, Any]]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql).fetchall()]
    finally:
        conn.close()


def _make_mtls_ssl_ctx(server_cert_pem: str, tls_dir: pathlib.Path) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cadata=server_cert_pem)
    ctx.load_cert_chain(certfile=str(tls_dir / "client.crt"), keyfile=str(tls_dir / "client.key"))
    return ctx


def _read_resp_head(ss: ssl.SSLSocket) -> tuple[int, dict[str, str], bytes]:
    buf = b""
    while b"\r\n\r\n" not in buf:
        if len(buf) > 16384:
            raise ValueError("resp_header_too_large")
        ch = ss.recv(4096)
        if not ch:
            raise EOFError("eof_before_resp_head")
        buf += ch
    head_raw, rest = buf.split(b"\r\n\r\n", 1)
    lines = head_raw.decode("iso-8859-1").split("\r\n")
    code = int(lines[0].split(" ")[1])
    hdrs: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    return code, hdrs, rest


def mtls_get_file(
    cfg: dict[str, Any],
    tls_dir: pathlib.Path,
    obj_name: str,
    dst: pathlib.Path,
    *,
    exp_bytes: int,
    exp_sha256: str,
) -> dict[str, Any]:
    ctx = _make_mtls_ssl_ctx(cfg["server_cert_pem"], tls_dir)
    s = socket.create_connection((cfg["server_host"], int(cfg["server_port"])), timeout=30)
    ss = ctx.wrap_socket(s, server_hostname=cfg["server_host"])
    ss.settimeout(120.0)
    t0 = time.monotonic()
    try:
        pin = hashlib.sha256(ss.getpeercert(binary_form=True)).hexdigest()
        if pin != str(cfg["server_cert_sha256"]).lower():
            raise RuntimeError("server_pin_mismatch")
        req = f"GET /obj/{obj_name} HTTP/1.1\r\nHost: relay\r\nConnection: close\r\n\r\n".encode("iso-8859-1")
        ss.sendall(req)
        code, hdrs, rest = _read_resp_head(ss)
        if code != 200:
            raise RuntimeError(f"mtls_get_{obj_name}_http_{code}")
        clen = int(hdrs["content-length"])
        if clen != int(exp_bytes):
            raise RuntimeError(f"mtls_get_size_mismatch:{clen}!={exp_bytes}")
        tmp_dst = dst.with_suffix(dst.suffix + ".part")
        h = hashlib.sha256()
        got = 0
        with tmp_dst.open("wb") as fh:
            if rest:
                fh.write(rest)
                h.update(rest)
                got += len(rest)
            while got < clen:
                ch = ss.recv(min(STREAM_CHUNK, clen - got))
                if not ch:
                    raise EOFError(f"mtls_get_short:{got}<{clen}")
                fh.write(ch)
                h.update(ch)
                got += len(ch)
            fh.flush()
            os.fsync(fh.fileno())
        digest = h.hexdigest()
        hdr_sha = str(hdrs.get("x-content-sha256") or "").lower()
        if digest != str(exp_sha256).lower() or (hdr_sha and hdr_sha != digest):
            tmp_dst.unlink(missing_ok=True)
            raise RuntimeError("mtls_get_sha256_mismatch")
        os.replace(tmp_dst, dst)
        return {"object": obj_name, "bytes": got, "sha256": digest, "elapsed_sec": round(time.monotonic() - t0, 2)}
    finally:
        try:
            ss.close()
        finally:
            s.close()


def mtls_put_file(
    cfg: dict[str, Any],
    tls_dir: pathlib.Path,
    obj_name: str,
    src: pathlib.Path,
) -> dict[str, Any]:
    size = src.stat().st_size
    digest = sha256_file(src)
    ctx = _make_mtls_ssl_ctx(cfg["server_cert_pem"], tls_dir)
    s = socket.create_connection((cfg["server_host"], int(cfg["server_port"])), timeout=30)
    ss = ctx.wrap_socket(s, server_hostname=cfg["server_host"])
    ss.settimeout(120.0)
    t0 = time.monotonic()
    try:
        pin = hashlib.sha256(ss.getpeercert(binary_form=True)).hexdigest()
        if pin != str(cfg["server_cert_sha256"]).lower():
            raise RuntimeError("server_pin_mismatch")
        hdr = (
            f"PUT /obj/{obj_name} HTTP/1.1\r\n"
            f"Host: relay\r\n"
            f"Content-Length: {size}\r\n"
            f"X-Content-SHA256: {digest}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("iso-8859-1")
        ss.sendall(hdr)
        with src.open("rb") as fh:
            for ch in iter(lambda: fh.read(STREAM_CHUNK), b""):
                ss.sendall(ch)
        code, _hdrs, rest = _read_resp_head(ss)
        body = rest
        while True:
            ch = ss.recv(65536)
            if not ch:
                break
            body += ch
        rj = json.loads(body.decode("utf-8", errors="replace"))
        if code != 201 or not rj.get("ok") or int(rj.get("bytes", -1)) != size or str(rj.get("sha256", "")).lower() != digest:
            raise RuntimeError(f"mtls_put_{obj_name}_failed:http_{code}")
        return {"object": obj_name, "bytes": size, "sha256": digest, "http_status": code, "elapsed_sec": round(time.monotonic() - t0, 2)}
    finally:
        try:
            ss.close()
        finally:
            s.close()


def mtls_get_ctrl_state(cfg: dict[str, Any], tls_dir: pathlib.Path) -> dict[str, Any]:
    """Read single-session control command (`none`/`pause`/`stop`) over the SAME mTLS socket."""
    ctx = _make_mtls_ssl_ctx(cfg["server_cert_pem"], tls_dir)
    s = socket.create_connection((cfg["server_host"], int(cfg["server_port"])), timeout=10)
    ss = ctx.wrap_socket(s, server_hostname=cfg["server_host"])
    ss.settimeout(10.0)
    try:
        pin = hashlib.sha256(ss.getpeercert(binary_form=True)).hexdigest()
        if pin != str(cfg["server_cert_sha256"]).lower():
            raise RuntimeError("server_pin_mismatch")
        ss.sendall(b"GET /ctrl/state HTTP/1.1\r\nHost: relay\r\nConnection: close\r\n\r\n")
        code, _hdrs, rest = _read_resp_head(ss)
        body = rest
        while True:
            ch = ss.recv(8192)
            if not ch:
                break
            body += ch
        if code != 200:
            raise RuntimeError(f"ctrl_state_http_{code}")
        return json.loads(body.decode("utf-8", errors="replace"))
    finally:
        try:
            ss.close()
        finally:
            s.close()


def mtls_put_ctrl_ack(cfg: dict[str, Any], tls_dir: pathlib.Path, ack_obj: dict[str, Any]) -> dict[str, Any]:
    """Report control receipt/handling/checkpoint ack over the SAME mTLS socket."""
    raw = json.dumps(ack_obj, ensure_ascii=True).encode("utf-8")
    if len(raw) > 4096:
        raise ValueError("ctrl_ack_too_large")
    ctx = _make_mtls_ssl_ctx(cfg["server_cert_pem"], tls_dir)
    s = socket.create_connection((cfg["server_host"], int(cfg["server_port"])), timeout=10)
    ss = ctx.wrap_socket(s, server_hostname=cfg["server_host"])
    ss.settimeout(10.0)
    try:
        pin = hashlib.sha256(ss.getpeercert(binary_form=True)).hexdigest()
        if pin != str(cfg["server_cert_sha256"]).lower():
            raise RuntimeError("server_pin_mismatch")
        hdr = (
            "PUT /ctrl/ack HTTP/1.1\r\n"
            "Host: relay\r\n"
            f"Content-Length: {len(raw)}\r\n"
            "Content-Type: application/json\r\n"
            "Connection: close\r\n\r\n"
        ).encode("iso-8859-1")
        ss.sendall(hdr + raw)
        code, _hdrs, rest = _read_resp_head(ss)
        body = rest
        while True:
            ch = ss.recv(4096)
            if not ch:
                break
            body += ch
        return {"ok": code in (200, 201), "http_status": code}
    finally:
        try:
            ss.close()
        finally:
            s.close()


def run_cross_run_audit(
    *,
    home_dir: pathlib.Path,
    r14_dir: pathlib.Path,
    p1_summary: dict[str, Any],
    p2_summary: dict[str, Any],
    p1_pid: int,
    p2_pid: int,
) -> dict[str, Any]:
    """Audit distinct subprocess runs & cross-DB bindings without leaking raw model prose."""
    if str(r14_dir) not in sys.path:
        sys.path.insert(0, str(r14_dir))
    from yi9b_guard import compute_invariant_runtime_proof_sha256, compute_load_attestation_sha256  # type: ignore

    inet_db = home_dir / "internet.sqlite3"
    subj_db = home_dir / "subject" / "free_life.sqlite3"
    findings: list[str] = []

    inet_state = {r["key"]: r["value_text"] for r in _ro_rows(inet_db, "SELECT key, value_text FROM runtime_state")}
    subj_meta = {r["key"]: r["value_text"] for r in _ro_rows(subj_db, "SELECT key, value_text FROM meta")}

    inet_run_id = inet_state.get("subject_run_id") or inet_state.get("run_id")
    subj_run_id = subj_meta.get("run_id")
    if not inet_run_id or not subj_run_id or inet_run_id != subj_run_id:
        findings.append(f"run_id_mismatch:inet={inet_run_id},subj={subj_run_id}")

    inet_loads = _ro_rows(inet_db, "SELECT * FROM load_instances ORDER BY rowid")
    subj_loads = _ro_rows(subj_db, "SELECT * FROM load_instances ORDER BY rowid")
    if [r["load_instance_id"] for r in inet_loads] != [r["load_instance_id"] for r in subj_loads]:
        findings.append("load_instance_id_list_mismatch")
    if len(inet_loads) < 2:
        findings.append(f"expected_at_least_2_load_instances_got_{len(inet_loads)}")
    if p1_pid == p2_pid:
        findings.append("phase1_and_phase2_same_pid")

    load_checks = []
    valid_load_map: dict[str, dict[str, Any]] = {}
    for row in inet_loads:
        att = json.loads(row["attestation_json"])
        rt_att = att.get("runtime_attestation") or {}
        inv_ok = compute_invariant_runtime_proof_sha256(rt_att) == att.get("invariant_runtime_proof_sha256")
        att_ok = compute_load_attestation_sha256(att) == att.get("attestation_sha256") == row["attestation_sha256"]
        run_ok = row["run_id"] == subj_run_id and att.get("run_id") == subj_run_id
        if not (inv_ok and att_ok and run_ok):
            findings.append(f"load_attestation_invalid:{row['load_instance_id']}")
        valid_load_map[row["load_instance_id"]] = {"row": row, "att": att}
        load_checks.append({
            "load_instance_id": row["load_instance_id"],
            "run_id": row["run_id"],
            "pid": int(row["pid"]),
            "mode": row["mode"],
            "invariant_proof_recompute_ok": inv_ok,
            "attestation_recompute_ok": att_ok,
            "run_id_match": run_ok,
            "cuda_available": rt_att.get("cuda_available"),
            "active_adapters": rt_att.get("active_adapters"),
            "linear4bit_module_count": rt_att.get("linear4bit_module_count"),
        })

    subj_load_map = {r["load_instance_id"]: r for r in subj_loads}
    for lid, info in valid_load_map.items():
        sr = subj_load_map.get(lid)
        if not sr or sr["attestation_sha256"] != info["row"]["attestation_sha256"] or sr["run_id"] != info["row"]["run_id"] or int(sr["pid"]) != int(info["row"]["pid"]):
            findings.append(f"cross_db_load_row_mismatch:{lid}")

    mo_rows = _ro_rows(inet_db, "SELECT * FROM model_outputs ORDER BY output_id")
    for mo in mo_rows:
        scope = json.loads(mo.get("context_scope_json") or "{}")
        lid = scope.get("load_instance_id")
        bound = lid in valid_load_map
        att_match = bound and scope.get("load_attestation_sha256") == valid_load_map[lid]["row"]["attestation_sha256"]
        base_match = bound and scope.get("baseline_sha256") == valid_load_map[lid]["att"].get("baseline_sha256")
        run_match = (not scope.get("run_id")) or (scope.get("run_id") == subj_run_id)
        if not (bound and att_match and base_match and run_match):
            findings.append(f"model_output_binding_invalid:output_id={mo['output_id']}")

    utt_rows = _ro_rows(subj_db, "SELECT gen_seq, finish_reason, hook_json, output_token_ids_json FROM utterances ORDER BY gen_seq")
    utt_audit = []
    for u in utt_rows:
        hr = u.get("hook_json")
        hk = json.loads(hr) if isinstance(hr, str) and hr.strip() else None
        out_ids = json.loads(u["output_token_ids_json"]) if u.get("output_token_ids_json") else []
        utt_audit.append({
            "gen_seq": int(u["gen_seq"]),
            "finish_reason": u["finish_reason"],
            "output_tokens_count": len(out_ids),
            "matched_stop_token_id": hk.get("matched_stop_token_id") if isinstance(hk, dict) else None,
            "stop_source": hk.get("stop_source") if isinstance(hk, dict) else None,
            "forced_stop": hk.get("forced_stop") if isinstance(hk, dict) else None,
        })

    if p1_pid and inet_loads and int(inet_loads[0]["pid"]) != p1_pid:
        findings.append("phase1_pid_mismatch")
    if p2_pid and len(inet_loads) >= 2 and int(inet_loads[1]["pid"]) != p2_pid:
        findings.append("phase2_pid_mismatch")

    return {
        "ok": len(findings) == 0,
        "findings": findings,
        "internet_run_id": inet_run_id,
        "subject_run_id": subj_run_id,
        "phase1_subproc_pid": p1_pid,
        "phase2_subproc_pid": p2_pid,
        "phase1_attach_mode": (p1_summary.get("attached") or {}).get("mode"),
        "phase2_attach_mode": (p2_summary.get("attached") or {}).get("mode"),
        "load_instances": load_checks,
        "model_outputs_count": len(mo_rows),
        "utterances": utt_audit,
        "natural_subject_send_entry_connected": False,
        "real_9b_delegation_verified": False,
    }


def _write_control_signal_to_child(
    *,
    signal_file: pathlib.Path,
    home_dir: pathlib.Path,
    cmd: dict[str, Any],
) -> dict[str, Any]:
    """Propagate pause/stop atomically to control_signal.json AND runtime_state (with required updated_utc!)."""
    act = str(cmd.get("action") or "").lower()
    if act not in ("pause", "stop"):
        return {"signal_file_written": False, "db_state_written": False, "db_state_error": "invalid_action"}
    signal_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_f = signal_file.with_suffix(".tmp")
    with tmp_f.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(cmd, ensure_ascii=False))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_f, signal_file)
    db_p = home_dir / "internet.sqlite3"
    if not db_p.is_file():
        return {"signal_file_written": True, "db_state_written": False, "db_state_error": "internet_db_absent"}
    now = _utc_now()
    try:
        conn = sqlite3.connect(str(db_p), timeout=5.0)
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            if act == "stop":
                for k, v in (("stop_requested", "1"), ("status", "stopped")):
                    conn.execute(
                        "INSERT INTO runtime_state(key, value_text, updated_utc) VALUES(?, ?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value_text=excluded.value_text, updated_utc=excluded.updated_utc",
                        (k, v, now),
                    )
            else:
                conn.execute(
                    "INSERT INTO runtime_state(key, value_text, updated_utc) VALUES('pause_requested', '1', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value_text=excluded.value_text, updated_utc=excluded.updated_utc",
                    (now,),
                )
                cur = conn.execute("SELECT value_text FROM runtime_state WHERE key='stop_requested'").fetchone()
                if not cur or cur[0] != "1":
                    conn.execute(
                        "INSERT INTO runtime_state(key, value_text, updated_utc) VALUES('status', 'paused', ?) "
                        "ON CONFLICT(key) DO UPDATE SET value_text=excluded.value_text, updated_utc=excluded.updated_utc",
                        (now,),
                    )
            conn.commit()
        finally:
            conn.close()
        return {"signal_file_written": True, "db_state_written": True, "db_state_error": None}
    except Exception as exc:
        return {"signal_file_written": True, "db_state_written": False, "db_state_error": f"{type(exc).__name__}:{exc}"}


def _sqlite_integrity_ok(db_path: pathlib.Path) -> tuple[bool, str]:
    try:
        c = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = c.execute("PRAGMA integrity_check").fetchone()
            val = str(row[0]) if row else "missing_result"
            return (val == "ok"), val
        finally:
            c.close()
    except Exception as exc:
        return False, f"{type(exc).__name__}:{exc}"


def _classify_phase_exit(phase_res: dict[str, Any]) -> dict[str, Any]:
    """Classify a phase subprocess exit strictly from verified evidence (NEVER bare rc==2 alone!)."""
    forced = str(phase_res.get("forced_action") or "")
    rc = int(phase_res.get("rc", 1))
    summary = phase_res.get("summary") if isinstance(phase_res.get("summary"), dict) else {}
    if forced.startswith("interrupted_by_control_reaped"):
        return {"classification": "forced_reap_on_control", "control": forced.split(":", 1)[-1] if ":" in forced else None}
    if forced == "phase_timeout_reaped":
        return {"classification": "timeout_reaped", "control": None}
    # Check structured summary evidence first (mid-phase cooperative exit).
    if summary.get("exit_reason") == "cooperative_control_exit" or summary.get("paused_by_control") is True:
        sig_s = str(summary.get("control_signal") or summary.get("control") or "").lower()
        if sig_s in ("pause", "stop"):
            return {"classification": "cooperative_control_exit", "control": sig_s}
    # Check stdout/log JSON evidence for pre-attach rc==2 cooperative block (preserve verified inference_called verbatim!).
    if rc == 2:
        log_p = phase_res.get("log_path")
        if log_p and pathlib.Path(log_p).is_file():
            try:
                lines = [ln.strip() for ln in pathlib.Path(log_p).read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                for ln in reversed(lines[-20:]):
                    if not ln.startswith("{"):
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    if (
                        isinstance(obj, dict)
                        and obj.get("status") == "blocked_by_user_control"
                        and str(obj.get("control") or "").lower() in ("pause", "stop")
                    ):
                        inf_v = obj.get("inference_called") if isinstance(obj.get("inference_called"), bool) else None
                        arch_v = str(obj["archive_state"]) if obj.get("archive_state") else None
                        return {
                            "classification": "cooperative_control_exit",
                            "control": str(obj["control"]).lower(),
                            "verified_inference_called": inf_v,
                            "verified_archive_state": arch_v,
                        }
            except Exception:
                pass
        return {"classification": "crash_or_error", "control": None, "verified_inference_called": None, "verified_archive_state": None}
    if rc == 0:
        return {"classification": "completed_ok", "control": None}
    return {"classification": "crash_or_error", "control": None, "verified_inference_called": None, "verified_archive_state": None}


def _snapshot_phase_items(
    *,
    home_dir: pathlib.Path,
    snap_dir: pathlib.Path,
    phase: str,
    log_path: pathlib.Path | None,
    summary_path: pathlib.Path | None,
    extra_items: list[tuple[pathlib.Path, str]] | None = None,
) -> tuple[list[tuple[pathlib.Path, str]], dict[str, Any]]:
    """Snapshot consistent dual SQLite online backups, verify PRAGMA integrity_check, and report HONEST status."""
    items: list[tuple[pathlib.Path, str]] = list(extra_items or [])
    if log_path is not None and log_path.is_file():
        items.append((log_path, f"{phase}.log"))
    if summary_path is not None and summary_path.is_file():
        items.append((summary_path, f"summary_{phase}.json"))
    inet_ok = False
    subj_ok = False
    backup_errors: list[str] = []
    inet_db = home_dir / "internet.sqlite3"
    if inet_db.is_file():
        try:
            dst = snap_dir / f"internet_{phase}.sqlite3"
            sqlite_online_backup(inet_db, dst)
            chk_ok, chk_val = _sqlite_integrity_ok(dst)
            if not chk_ok:
                backup_errors.append(f"internet_integrity_failed:{chk_val}")
            else:
                items.append((dst, f"internet_{phase}.sqlite3"))
                inet_ok = True
        except Exception as exc:
            backup_errors.append(f"internet_backup_failed:{type(exc).__name__}")
    subj_db = home_dir / "subject" / "free_life.sqlite3"
    if subj_db.is_file():
        try:
            dst = snap_dir / f"free_life_{phase}.sqlite3"
            sqlite_online_backup(subj_db, dst)
            chk_ok, chk_val = _sqlite_integrity_ok(dst)
            if not chk_ok:
                backup_errors.append(f"subject_integrity_failed:{chk_val}")
            else:
                items.append((dst, f"free_life_{phase}.sqlite3"))
                subj_ok = True
        except Exception as exc:
            backup_errors.append(f"subject_backup_failed:{type(exc).__name__}")
    if backup_errors:
        status = f"backup_failed:{','.join(backup_errors)}"
    elif inet_ok and subj_ok:
        status = "both_backed_up"
    elif inet_ok:
        status = "internet_only"
    elif subj_ok:
        status = "subject_only"
    else:
        status = "none_created_yet"
    return items, {
        "dual_db_backup_status": status,
        "internet_db_backed_up": inet_ok,
        "subject_db_backed_up": subj_ok,
        "backup_errors": backup_errors,
    }


def _extract_db_checkpoint_meta(home_dir: pathlib.Path) -> dict[str, Any]:
    """Read recoverable batch_plan / pending_gen / queue counts honestly (never fabricates if absent)."""
    meta: dict[str, Any] = {
        "internet_db_present": (home_dir / "internet.sqlite3").is_file(),
        "subject_db_present": (home_dir / "subject" / "free_life.sqlite3").is_file(),
        "pause_requested": None,
        "stop_requested": None,
        "pending_queue_active_count": None,
        "has_pending_gen": None,
        "batch_plan_next_item_index": None,
    }
    idb = home_dir / "internet.sqlite3"
    if idb.is_file():
        try:
            c = sqlite3.connect(f"file:{idb}?mode=ro", uri=True)
            try:
                st = {k: v for k, v in c.execute("SELECT key, value_text FROM runtime_state").fetchall()}
                meta["pause_requested"] = st.get("pause_requested")
                meta["stop_requested"] = st.get("stop_requested")
                meta["pending_queue_active_count"] = int(
                    c.execute("SELECT COUNT(*) FROM pending_subject_queue WHERE status IN ('queued','processing','partial_pending')").fetchone()[0]
                )
                bp_raw = st.get("batch_plan_json")
                if bp_raw:
                    bp = json.loads(bp_raw)
                    meta["batch_plan_next_item_index"] = bp.get("next_item_index")
            finally:
                c.close()
        except Exception as exc:
            meta["internet_meta_read_error"] = type(exc).__name__
    sdb = home_dir / "subject" / "free_life.sqlite3"
    if sdb.is_file():
        try:
            c = sqlite3.connect(f"file:{sdb}?mode=ro", uri=True)
            try:
                row = c.execute("SELECT value_text FROM meta WHERE key='pending_generation_json'").fetchone()
                meta["has_pending_gen"] = bool(row and row[0] and row[0] not in ("null", "{}"))
            finally:
                c.close()
        except Exception as exc:
            meta["subject_meta_read_error"] = type(exc).__name__
    return meta


def execute_d3_remote_session(
    *,
    work_root: pathlib.Path,
    bundle_tar: pathlib.Path,
    expected_bundle_sha256: str,
    model_dir: pathlib.Path,
    adapter_dir: pathlib.Path,
    expected_v18_bytes: int,
    expected_v18_sha256: str,
    session_marker: str = "d3_session",
    payload_provenance: list[dict[str, Any]] | None = None,
    read_mode: str = "full_segmented",
    quiet_steps: int = 6,
    per_gen_wall_sec: float = 90.0,
    phase_timeout_sec: float = 900.0,
    ctrl_poll_interval_sec: float = 0.25,
    ctrl_grace_sec: float = 15.0,
    reap_grace_sec: float = 5.0,
    max_consecutive_ctrl_poll_errors: int = 3,
    device: str = "cuda:0",
    transfer_get_fn: Callable[[str, pathlib.Path, int, str], dict[str, Any]] | None = None,
    transfer_put_fn: Callable[[str, pathlib.Path], dict[str, Any]] | None = None,
    baseline_verify_fn: Callable[[pathlib.Path, pathlib.Path, pathlib.Path], dict[str, Any]] | None = None,
    phase_runner_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    cross_run_audit_fn: Callable[[pathlib.Path, pathlib.Path, dict[str, Any], dict[str, Any], int, int], dict[str, Any]] | None = None,
    pre_publish_runner_fn: Callable[[str, pathlib.Path, pathlib.Path, pathlib.Path], dict[str, Any]] | None = None,
    control_poll_fn: Callable[[], Any] | None = None,
    control_ack_fn: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Execute one isolated D3 phased diagnostic session with live mid-phase pause/stop & honest accounting."""
    t_start = time.monotonic()
    root = work_root.resolve()
    stage = root / "stage"
    r14_dir = stage / "code" / "research" / "round14_autonomous_agency"
    inet_dir = r14_dir / "island_internet"
    payload_dir = stage / "public_payload"
    out_dir = root / "run_out"
    home_dir = out_dir / "home"
    ctrl_sig_file = out_dir / "control_signal.json"
    # Hard isolation rule: trusted_manifest.json MUST live strictly outside home_dir!
    manifest_path = root / "trusted_manifest.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    if home_dir.resolve() == manifest_path.resolve().parent or home_dir.resolve() in manifest_path.resolve().parents:
        raise RuntimeError("trusted_manifest_must_be_outside_home_dir")

    uploads: list[dict[str, Any]] = []
    expected_objects: list[str] = []
    ctrl_events: list[dict[str, Any]] = []
    ctrl_state: dict[str, Any] = {
        "last_seq": 0,
        "active_action": "none",  # stop strictly wins over pause; never auto-cleared!
        "active_command_id": "",
        "received_utc": None,
        "applied_utc": None,
        "checkpointed_utc": None,
        "expired_count": 0,
        "session_mismatch_count": 0,
        "poll_errors": 0,
        "consecutive_poll_errors": 0,
        "control_channel_lost": False,
        "db_write_errors": 0,
        "late_signal_after_exit": False,
        "late_command_resumable_from_snapshot": None,
        "forced_reap_on_control": False,
        "exit_classification": None,
        "events": ctrl_events,
    }
    res: dict[str, Any] = {
        "schema": "zb02_d3_remote_session_result_v2",
        "session_marker": session_marker,
        "diagnostic_status": "not_run",
        "failed_stage": None,
        "checkpoint_state": "init",
        "archive_state": "no_archive_yet",
        "control_db_state": "absent",
        "subject_archive_state": "no_archive_yet",
        "exit_classification": None,
        "dual_db_backup_status": "none_created_yet",
        "db_checkpoint_meta": None,
        "inference_called": None,
        "phase_counters": {},
        "control_state": ctrl_state,
        "manifest_path_outside_home": True,
        "payload_acquisition_provenance": list(payload_provenance or []),
        "subject_autonomous_access": False,
        "delegation_test_enabled": False,
        "real_9b_delegation_verified": False,
        "expected_objects": expected_objects,
        "upload_receipts": uploads,
        "dual_gate_verdicts": {},
        "remote_disk_verified_by_runner": False,
        "error": None,
    }

    def _emit_ack(stage_lbl: str, *, cmd_id: str, seq: int, phase: str, ckpt_state: str = "") -> None:
        ev = {
            "session_tag": session_marker,
            "seq": int(seq),
            "command_id": str(cmd_id),
            "stage": stage_lbl,
            "phase": phase,
            "checkpoint_state": ckpt_state,
            "utc": _utc_now(),
        }
        ctrl_events.append(ev)
        if control_ack_fn is not None:
            try:
                control_ack_fn(ev)
            except Exception:
                ctrl_state["ack_errors"] = int(ctrl_state.get("ack_errors", 0)) + 1

    def _poll_control_once(phase_lbl: str) -> str | None:
        if control_poll_fn is None:
            return ctrl_state["active_action"] if ctrl_state["active_action"] in ("pause", "stop") else None
        try:
            raw = control_poll_fn()
            ctrl_state["consecutive_poll_errors"] = 0
        except Exception:
            ctrl_state["poll_errors"] = int(ctrl_state["poll_errors"]) + 1
            ctrl_state["consecutive_poll_errors"] = int(ctrl_state["consecutive_poll_errors"]) + 1
            if int(ctrl_state["consecutive_poll_errors"]) >= max(1, int(max_consecutive_ctrl_poll_errors)):
                if not ctrl_state["control_channel_lost"]:
                    ctrl_state["control_channel_lost"] = True
                    cur_a = str(ctrl_state["active_action"])
                    ctrl_state["active_action"] = "stop" if cur_a == "stop" else "pause"
                    ctrl_state["last_seq"] = max(1, int(ctrl_state["last_seq"]) + 1)
                    ctrl_state["active_command_id"] = f"ctrl_loss_protect_{ctrl_state['last_seq']}"
                    ctrl_state["received_utc"] = _utc_now()
                    wres_l = _write_control_signal_to_child(
                        signal_file=ctrl_sig_file,
                        home_dir=home_dir,
                        cmd={
                            "session_marker": session_marker,
                            "seq": ctrl_state["last_seq"],
                            "command_id": ctrl_state["active_command_id"],
                            "action": ctrl_state["active_action"],
                            "issued_utc": _utc_now(),
                            "expires_utc": "",
                        },
                    )
                    if wres_l.get("db_state_error") and wres_l["db_state_error"] != "internet_db_absent":
                        ctrl_state["db_write_errors"] = int(ctrl_state["db_write_errors"]) + 1
                    _emit_ack("control_channel_lost_bounded_protect", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase=phase_lbl)
            return ctrl_state["active_action"] if ctrl_state["active_action"] in ("pause", "stop") else None
        if raw is None:
            return ctrl_state["active_action"] if ctrl_state["active_action"] in ("pause", "stop") else None
        # Support either simple string (legacy test shorthand) or structured validated dict!
        if isinstance(raw, str):
            act = raw.strip().lower()
            if act not in ("pause", "stop"):
                return ctrl_state["active_action"] if ctrl_state["active_action"] in ("pause", "stop") else None
            seq = max(1, int(ctrl_state["last_seq"]) + 1)
            val = {"valid": True, "action": act, "seq": seq, "command_id": f"inline_{phase_lbl}_{seq}", "issued_utc": _utc_now(), "expires_utc": ""}
        else:
            _ev_dg, _ex_pc, _parse_cc = _load_verified_contract(r14_dir)
            val = _parse_cc(raw, expected_session_marker=session_marker, now_utc=_utc_now(), last_applied_seq=int(ctrl_state["last_seq"]))
            if not val.get("valid"):
                if val.get("expired"):
                    ctrl_state["expired_count"] = int(ctrl_state["expired_count"]) + 1
                    _emit_ack("rejected_expired", cmd_id=str(val.get("command_id") or ""), seq=int(val.get("seq") or 0), phase=phase_lbl)
                elif val.get("reason") == "session_mismatch":
                    ctrl_state["session_mismatch_count"] = int(ctrl_state["session_mismatch_count"]) + 1
                    _emit_ack("rejected_session_mismatch", cmd_id=str(raw.get("command_id") or "") if isinstance(raw, dict) else "", seq=int(raw.get("seq") or 0) if isinstance(raw, dict) else 0, phase=phase_lbl)
                return ctrl_state["active_action"] if ctrl_state["active_action"] in ("pause", "stop") else None
        act = str(val["action"])
        if act == "none":
            return ctrl_state["active_action"] if ctrl_state["active_action"] in ("pause", "stop") else None
        # Enforce strict stop > pause priority & never downgrade/auto-clear!
        cur = str(ctrl_state["active_action"])
        seq = int(val["seq"])
        if cur == "stop" and act == "pause":
            return "stop"
        if act != cur or seq > int(ctrl_state["last_seq"]):
            ctrl_state["last_seq"] = max(int(ctrl_state["last_seq"]), seq)
            ctrl_state["active_action"] = "stop" if (cur == "stop" or act == "stop") else "pause"
            ctrl_state["active_command_id"] = str(val.get("command_id") or "")
            ctrl_state["received_utc"] = _utc_now()
            wres = _write_control_signal_to_child(
                signal_file=ctrl_sig_file,
                home_dir=home_dir,
                cmd={
                    "session_marker": session_marker,
                    "seq": ctrl_state["last_seq"],
                    "command_id": ctrl_state["active_command_id"],
                    "action": ctrl_state["active_action"],
                    "issued_utc": str(val.get("issued_utc") or _utc_now()),
                    "expires_utc": str(val.get("expires_utc") or ""),
                },
            )
            if wres.get("db_state_error") and wres["db_state_error"] != "internet_db_absent":
                ctrl_state["db_write_errors"] = int(ctrl_state["db_write_errors"]) + 1
                _emit_ack("db_write_failed", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase=phase_lbl, ckpt_state=str(wres["db_state_error"]))
            _emit_ack("received", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase=phase_lbl)
        return ctrl_state["active_action"] if ctrl_state["active_action"] in ("pause", "stop") else None

    def _put(obj_name: str, src_path: pathlib.Path) -> None:
        if obj_name not in expected_objects:
            expected_objects.append(obj_name)
        if transfer_put_fn is None:
            raise RuntimeError(f"transfer_put_unavailable_for:{obj_name}")
        rc = transfer_put_fn(obj_name, src_path)
        uploads.append(rc)

    def _upload_pause_or_abort_bundle(bundle_name: str, phase_tag: str, extra_items: list[tuple[pathlib.Path, str]]) -> dict[str, Any]:
        snaps_d = root / f"snaps_{phase_tag}"
        items, bk_info = _snapshot_phase_items(
            home_dir=home_dir, snap_dir=snaps_d, phase=phase_tag,
            log_path=out_dir / f"{phase_tag}.log" if (out_dir / f"{phase_tag}.log").is_file() else None,
            summary_path=out_dir / f"summary_{phase_tag}.json" if (out_dir / f"summary_{phase_tag}.json").is_file() else None,
            extra_items=extra_items,
        )
        res["dual_db_backup_status"] = bk_info["dual_db_backup_status"]
        res["db_checkpoint_meta"] = _extract_db_checkpoint_meta(home_dir)
        meta_f = root / f"{phase_tag}_meta.json"
        meta_f.write_text(json.dumps({**res, "backup_info": bk_info}, ensure_ascii=False, indent=2), encoding="utf-8")
        items.append((meta_f, f"{phase_tag}_meta.json"))
        if ctrl_sig_file.is_file():
            items.append((ctrl_sig_file, "control_signal.json"))
        tar_p = root / bundle_name
        pack_bundle(tar_p, items)
        _put(bundle_name, tar_p)
        return bk_info

    def _default_baseline_verify(mp: pathlib.Path, ap: pathlib.Path, mf_out: pathlib.Path) -> dict[str, Any]:
        for p_ins in (str(r14_dir), str(r14_dir / "isolated_life_v1")):
            if p_ins not in sys.path:
                sys.path.insert(0, p_ins)
        from independent_baseline_yi9b_v18 import (  # type: ignore
            ADAPTER_V18_BASELINE,
            BASE_FILES_BASELINE,
            BASELINE_GAPS,
            BASELINE_ID,
            BASELINE_SHA256,
            EXPECTED_ADAPTER_SLOT,
            EXPECTED_ADAPTER_TRACK,
            EXPECTED_ADAPTER_VERSION,
            EXPECTED_BASE_CONFIG_FIELDS,
            git_blob_oid_file,
            verify_assets_against_independent_baseline,
            verify_manifest_against_independent_baseline,
        )
        from backends import FORMAL_MANIFEST_KIND, verify_formal_trusted_manifest  # type: ignore

        disk_chk = verify_assets_against_independent_baseline(mp, ap, compute_large_hashes=True)
        if not disk_chk["ok"]:
            return {"ok": False, "reason": "disk_baseline_failed", "issues": disk_chk["issues"]}
        tok_oid = git_blob_oid_file(mp / "tokenizer.json")
        if tok_oid != BASE_FILES_BASELINE["tokenizer.json"]["source_git_oid"]:
            return {"ok": False, "reason": "tokenizer_git_oid_mismatch", "issues": [tok_oid]}
        base_hashes = {fn: sha256_file(mp / fn) for fn in sorted(BASE_FILES_BASELINE)}
        adp_hashes = {fn: sha256_file(ap / fn) for fn in sorted(ADAPTER_V18_BASELINE)}
        mf_obj = {
            "manifest_kind": FORMAL_MANIFEST_KIND,
            "baseline_id": BASELINE_ID,
            "baseline_sha256": BASELINE_SHA256,
            "expected_base_name_or_path": EXPECTED_REPO_ID,
            "revision": EXPECTED_REVISION,
            "target_version": EXPECTED_ADAPTER_VERSION,
            "expected_slot": EXPECTED_ADAPTER_SLOT,
            "expected_track": EXPECTED_ADAPTER_TRACK,
            "expected_base_model_type": EXPECTED_BASE_CONFIG_FIELDS["model_type"],
            "expected_hidden_size": EXPECTED_BASE_CONFIG_FIELDS["hidden_size"],
            "expected_num_hidden_layers": EXPECTED_BASE_CONFIG_FIELDS["num_hidden_layers"],
            "expected_vocab_size": EXPECTED_BASE_CONFIG_FIELDS["vocab_size"],
            "base_files_sha256": base_hashes,
            "adapter_files_sha256": adp_hashes,
            "tokenizer_json_git_blob_oid_verified": tok_oid,
            "provenance_note": "Created on compute host strictly outside home_dir after independent baseline check.",
        }
        mf_out.write_text(json.dumps(mf_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        mf_base_chk = verify_manifest_against_independent_baseline(mf_obj)
        if not mf_base_chk["ok"]:
            return {"ok": False, "reason": "manifest_baseline_failed", "issues": mf_base_chk["issues"]}
        mf_formal = verify_formal_trusted_manifest(mp, ap, mf_out, EXPECTED_REPO_ID)
        return {
            "ok": True,
            "baseline_id": BASELINE_ID,
            "baseline_sha256": BASELINE_SHA256,
            "baseline_gaps": list(BASELINE_GAPS),
            "manifest_sha256": mf_formal["manifest_sha256"],
            "manifest_path_outside_home": True,
        }

    def _default_phase_runner(phase: str, ctx: dict[str, Any]) -> dict[str, Any]:
        cmd = [
            sys.executable, "-B", "-u", "-X", "utf8",
            str(inet_dir / "run_web14_yi9b.py"), phase,
            "--backend", "formal_yi9b",
            "--model-dir", str(model_dir),
            "--adapter-dir", str(adapter_dir),
            "--trusted-manifest", str(manifest_path),
            "--source-revision", EXPECTED_REVISION,
            "--payload-dir", str(payload_dir),
            "--out-dir", str(out_dir),
            "--device", device,
            "--read-mode", read_mode,
            "--per-gen-wall-sec", str(per_gen_wall_sec),
            "--control-signal-file", str(ctrl_sig_file),
        ]
        if phase == "phase2":
            cmd.extend(["--quiet-steps", str(quiet_steps)])
        log_p = out_dir / f"{phase}.log"
        t_p = time.monotonic()
        ctrl_seen_at: float | None = None
        forced_action: str | None = None
        with log_p.open("wb") as lf:
            pr = subprocess.Popen(cmd, cwd=str(inet_dir), stdout=lf, stderr=subprocess.STDOUT)
            pid = int(pr.pid)
            deadline = t_p + max(1.0, float(phase_timeout_sec))
            while True:
                rc = pr.poll()
                if rc is not None:
                    break
                sig = _poll_control_once(phase)
                if sig in ("pause", "stop") and ctrl_seen_at is None:
                    ctrl_seen_at = time.monotonic()
                    wres = _write_control_signal_to_child(
                        signal_file=ctrl_sig_file,
                        home_dir=home_dir,
                        cmd={
                            "session_marker": session_marker,
                            "seq": ctrl_state["last_seq"],
                            "command_id": ctrl_state["active_command_id"],
                            "action": sig,
                            "issued_utc": _utc_now(),
                            "expires_utc": "",
                        },
                    )
                    if wres.get("db_state_error") and wres["db_state_error"] != "internet_db_absent":
                        ctrl_state["db_write_errors"] = int(ctrl_state["db_write_errors"]) + 1
                if sig in ("pause", "stop") and ctrl_seen_at is not None and (time.monotonic() - ctrl_seen_at) >= float(ctrl_grace_sec):
                    forced_action = f"interrupted_by_control_reaped:{sig}"
                    try:
                        pr.terminate()
                        rc = pr.wait(timeout=max(0.5, float(reap_grace_sec)))
                    except subprocess.TimeoutExpired:
                        pr.kill()
                        rc = pr.wait(timeout=max(0.5, float(reap_grace_sec)))
                    break
                if time.monotonic() >= deadline:
                    forced_action = "phase_timeout_reaped"
                    try:
                        pr.terminate()
                        rc = pr.wait(timeout=max(0.5, float(reap_grace_sec)))
                    except subprocess.TimeoutExpired:
                        pr.kill()
                        rc = pr.wait(timeout=max(0.5, float(reap_grace_sec)))
                    break
                time.sleep(max(0.02, float(ctrl_poll_interval_sec)))
        sum_p = out_dir / f"summary_{phase}.json"
        summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.is_file() else {}
        return {
            "pid": pid,
            "rc": int(rc),
            "elapsed_sec": round(time.monotonic() - t_p, 2),
            "log_path": log_p,
            "summary_path": sum_p,
            "summary": summary,
            "forced_action": forced_action,
            "child_reaped": pr.poll() is not None,
        }

    def _default_pre_publish(mode: str, pp_out: pathlib.Path, rep_p: pathlib.Path, _home: pathlib.Path) -> dict[str, Any]:
        cmd = [
            sys.executable, "-B", "-u", "-X", "utf8",
            str(inet_dir / "cli.py"), "pre-publish",
            "--home", str(home_dir),
            "--out", str(pp_out),
            "--target-mode", mode,
            "--model-path", str(model_dir),
            "--adapter-path", str(adapter_dir),
            "--trusted-manifest", str(manifest_path),
            "--source-revision", EXPECTED_REVISION,
        ]
        pr = subprocess.run(cmd, cwd=str(inet_dir), capture_output=True, text=True, timeout=600)
        rep_p.write_text(
            pr.stdout if pr.stdout.strip() else json.dumps({"rc": pr.returncode, "stderr_tail": pr.stderr[-500:]}),
            encoding="utf-8",
        )
        obj = json.loads(pr.stdout) if pr.stdout.strip() else {}
        if mode == "release":
            allowed_b = bool(obj.get("release_allowed") is True)
        else:
            allowed_b = bool(obj.get("closeout_allowed") is True)
        return {
            "rc": int(pr.returncode),
            "allowed": allowed_b,
            "release_allowed": obj.get("release_allowed"),
            "closeout_allowed": obj.get("closeout_allowed"),
            "verdict": obj.get("verdict") or obj.get("decision"),
            "autonomous_positives_note": obj.get("autonomous_positives_note"),
            "in_flight_incomplete": obj.get("in_flight_incomplete"),
            "is_fault": obj.get("is_fault"),
            "blocking_reasons": obj.get("blocking_reasons") or obj.get("defects") or [],
            "report_path": rep_p,
        }

    stage_name = "bundle_verify"
    try:
        # 1. Verify & extract pure bundle, THEN lazy-import verified contract strictly from extracted tree!
        dep_v = _verify_and_extract_bundle(
            bundle_tar=bundle_tar,
            expected_bundle_sha256=expected_bundle_sha256,
            stage=stage,
            verify_bootstrap_self=True,
        )
        evaluate_dual_gate_entry, extract_honest_phase_counters, _parse_cc_loaded = _load_verified_contract(r14_dir)
        (root / "deploy_verify.json").write_text(json.dumps(dep_v, indent=2), encoding="utf-8")
        res["deploy_verify"] = dep_v
        res["checkpoint_state"] = "bundle_verified"

        # 2. Pull verified v18 archive directly from ephemeral relay (zero local relay)
        stage_name = "pull_v18_direct"
        if transfer_get_fn is None:
            raise RuntimeError("transfer_get_unavailable")
        v18_tar = root / "v18_dl.tar.gz"
        dl_info = transfer_get_fn("v18.tar.gz", v18_tar, int(expected_v18_bytes), str(expected_v18_sha256))
        safe_extract_tar(v18_tar, adapter_dir, allowed_names={"adapter_config.json", "adapter_model.safetensors"})
        res["v18_download"] = dl_info
        res["checkpoint_state"] = "v18_extracted"

        # 3. Verify Base 80d5471b + NF4 target + v18 against independent baseline BEFORE any inference!
        stage_name = "baseline_and_manifest_preflight"
        bv_fn = baseline_verify_fn or _default_baseline_verify
        pf_chk = bv_fn(model_dir, adapter_dir, manifest_path)
        if not pf_chk.get("ok"):
            pf_fail = root / "preflight_and_hashes.json"
            pf_fail.write_text(json.dumps({"ok": False, **pf_chk, "inference_called": False}, ensure_ascii=False, indent=2), encoding="utf-8")
            _put("preflight_and_hashes.json", pf_fail)
            raise RuntimeError(f"baseline_preflight_failed:{pf_chk.get('reason') or pf_chk.get('issues')}")
        if home_dir.exists() and (home_dir.resolve() in manifest_path.resolve().parents):
            raise RuntimeError("manifest_inside_home_forbidden")
        pf_doc = {
            "ok": True,
            "deploy_verify": dep_v,
            "v18_download": dl_info,
            "baseline_check": pf_chk,
            "manifest_path_outside_home": True,
            "payload_acquisition_provenance": list(payload_provenance or []),
            "subject_autonomous_access": False,
        }
        pf_path = root / "preflight_and_hashes.json"
        pf_path.write_text(json.dumps(pf_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        _put("preflight_and_hashes.json", pf_path)
        res["preflight_ok"] = True
        res["checkpoint_state"] = "preflight_verified_ready_for_phase1"

        # Honor operator pause/stop BEFORE phase1 -> zero inference, honest archive_state!
        sig0 = _poll_control_once("before_phase1")
        if sig0 in ("pause", "stop"):
            res["diagnostic_status"] = "paused_by_control"
            res["checkpoint_state"] = f"{sig0}_before_phase1"
            res["control_signal"] = sig0
            res["inference_called"] = False
            res["exit_classification"] = "cooperative_control_exit"
            ctrl_state["exit_classification"] = "cooperative_control_exit"
            ctrl_state["applied_utc"] = _utc_now()
            _emit_ack("applied", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase="before_phase1", ckpt_state=res["checkpoint_state"])
            bk0 = _upload_pause_or_abort_bundle("abort_diag_bundle.tar.gz", "before_phase1", [(pf_path, "preflight_and_hashes.json"), (root / "deploy_verify.json", "deploy_verify.json")])
            ctrl0_st, subj0_st = _classify_archive_states(bk0, subject_ok_label="cooperative_control_pause_or_stop")
            res["control_db_state"] = ctrl0_st
            res["subject_archive_state"] = subj0_st
            res["archive_state"] = subj0_st
            bk0_st = str(bk0.get("dual_db_backup_status") or "none_created_yet")
            if bk0_st == "both_backed_up":
                ctrl_state["checkpointed_utc"] = _utc_now()
                _emit_ack("checkpointed", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase="before_phase1", ckpt_state=res["checkpoint_state"])
            res["elapsed_sec"] = round(time.monotonic() - t_start, 2)
            return res

        # 4. Run phase1 in fresh isolated v2 home (NO hardcoded inference_called=True!)
        stage_name = "phase1"
        pr_fn = phase_runner_fn or _default_phase_runner
        p1 = pr_fn("phase1", {
            "home_dir": home_dir, "out_dir": out_dir, "manifest_path": manifest_path, "payload_dir": payload_dir,
            "ctrl_sig_file": ctrl_sig_file, "poll_control": lambda: _poll_control_once("phase1"),
            "phase_timeout_sec": phase_timeout_sec, "ctrl_poll_interval_sec": ctrl_poll_interval_sec,
            "ctrl_grace_sec": ctrl_grace_sec, "reap_grace_sec": reap_grace_sec,
        })
        p1_exit = _classify_phase_exit(p1)
        p1_cnt = extract_honest_phase_counters(p1)
        if p1_exit["classification"] == "cooperative_control_exit" and "verified_inference_called" in p1_exit:
            p1_cnt["inference_called"] = p1_exit["verified_inference_called"]
        res["phase_counters"]["phase1"] = p1_cnt
        res["inference_called"] = p1_cnt["inference_called"]
        res["exit_classification"] = p1_exit["classification"]
        ctrl_state["exit_classification"] = p1_exit["classification"]
        res["phase1"] = {
            "pid": p1.get("pid"), "rc": p1.get("rc"), "elapsed_sec": p1.get("elapsed_sec"),
            "forced_action": p1.get("forced_action"), "child_reaped": p1.get("child_reaped"),
            "exit_classification": p1_exit["classification"],
        }
        p1_snaps = root / "snaps_phase1"
        p1_items, p1_bk = _snapshot_phase_items(
            home_dir=home_dir,
            snap_dir=p1_snaps,
            phase="phase1",
            log_path=pathlib.Path(p1["log_path"]) if p1.get("log_path") else None,
            summary_path=pathlib.Path(p1["summary_path"]) if p1.get("summary_path") else None,
            extra_items=[(pf_path, "preflight_and_hashes.json")] + ([(ctrl_sig_file, "control_signal.json")] if ctrl_sig_file.is_file() else []),
        )
        res["dual_db_backup_status"] = p1_bk["dual_db_backup_status"]
        p1_ctrl_st, p1_subj_st = _classify_archive_states(p1_bk, verified_archive_state=p1_exit.get("verified_archive_state"))
        res["control_db_state"] = p1_ctrl_st
        res["subject_archive_state"] = p1_subj_st
        res["db_checkpoint_meta"] = _extract_db_checkpoint_meta(home_dir)
        p1_tar = root / "phase1_bundle.tar.gz"
        pack_bundle(p1_tar, p1_items)
        _put("phase1_bundle.tar.gz", p1_tar)
        res["checkpoint_state"] = "phase1_checkpoint_uploaded"
        p1_bk_st = str(p1_bk["dual_db_backup_status"])
        p1_bk_ok = (p1_bk_st == "both_backed_up")
        sig_after_p1 = _poll_control_once("after_phase1")
        if p1_exit["classification"] == "forced_reap_on_control":
            # Forced reap is NOT clean cooperative apply; only mark checkpointed if dual DB integrity passed!
            ctrl_state["forced_reap_on_control"] = True
            res["diagnostic_status"] = "failed" if ctrl_state["control_channel_lost"] else "paused_by_control"
            res["checkpoint_state"] = f"{ctrl_state['active_action']}_mid_phase1_reaped"
            res["control_signal"] = ctrl_state["active_action"]
            _c1, _s1 = _classify_archive_states(p1_bk, subject_ok_label="forced_reap_stop")
            res["control_db_state"] = _c1
            res["subject_archive_state"] = _s1
            res["archive_state"] = _s1
            if p1_bk_ok:
                ctrl_state["checkpointed_utc"] = _utc_now()
                _emit_ack("checkpointed", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase="phase1", ckpt_state=res["checkpoint_state"])
            if ctrl_state["control_channel_lost"]:
                res["failed_stage"] = "control_channel_lost"
                res["error"] = "control_channel_lost_bounded_protect"
            res["elapsed_sec"] = round(time.monotonic() - t_start, 2)
            return res
        if p1_exit["classification"] == "cooperative_control_exit":
            eff_p1_sig = str(p1_exit["control"] or ctrl_state["active_action"] or "pause")
            if eff_p1_sig not in ("pause", "stop"):
                eff_p1_sig = "pause"
            ctrl_state["active_action"] = "stop" if (ctrl_state["active_action"] == "stop" or eff_p1_sig == "stop") else "pause"
            ctrl_state["applied_utc"] = _utc_now()
            res["diagnostic_status"] = "failed" if ctrl_state["control_channel_lost"] else "paused_by_control"
            res["checkpoint_state"] = f"{ctrl_state['active_action']}_cooperative_phase1"
            res["control_signal"] = ctrl_state["active_action"]
            _c1, _s1 = _classify_archive_states(p1_bk, verified_archive_state=p1_exit.get("verified_archive_state"), subject_ok_label="cooperative_control_pause_or_stop")
            res["control_db_state"] = _c1
            res["subject_archive_state"] = _s1
            res["archive_state"] = _s1
            _emit_ack("applied", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase="phase1", ckpt_state=res["checkpoint_state"])
            if p1_bk_ok:
                ctrl_state["checkpointed_utc"] = _utc_now()
                _emit_ack("checkpointed", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase="phase1", ckpt_state=res["checkpoint_state"])
            if ctrl_state["control_channel_lost"]:
                res["failed_stage"] = "control_channel_lost"
                res["error"] = "control_channel_lost_bounded_protect"
            res["elapsed_sec"] = round(time.monotonic() - t_start, 2)
            return res
        if p1_exit["classification"] == "timeout_reaped":
            _c1, _s1 = _classify_archive_states(p1_bk, subject_ok_label="forced_reap_stop")
            res["control_db_state"] = _c1
            res["subject_archive_state"] = _s1
            res["archive_state"] = _s1
            raise RuntimeError("phase1_timeout_reaped_not_natural_eos")
        if p1_exit["classification"] != "completed_ok":
            _c1, _s1 = _classify_archive_states(p1_bk, subject_ok_label="backed_up")
            res["control_db_state"] = _c1
            res["subject_archive_state"] = _s1
            res["archive_state"] = _s1
            raise RuntimeError(f"phase1_nonzero_rc_{p1.get('rc')}")

        # Honor late operator pause/stop that arrived right after phase1 exited (report actual resumable snapshot!).
        if sig_after_p1 in ("pause", "stop") or ctrl_state["control_channel_lost"]:
            if sig_after_p1 in ("pause", "stop"):
                ctrl_state["late_signal_after_exit"] = True
            meta_p1 = res["db_checkpoint_meta"] or {}
            ctrl_state["late_command_resumable_from_snapshot"] = {
                "has_pending_gen": meta_p1.get("has_pending_gen"),
                "pending_queue_active_count": meta_p1.get("pending_queue_active_count"),
                "batch_plan_next_item_index": meta_p1.get("batch_plan_next_item_index"),
            }
            res["diagnostic_status"] = "failed" if ctrl_state["control_channel_lost"] else "paused_by_control"
            res["checkpoint_state"] = f"{sig_after_p1 or 'ctrl_loss'}_after_phase1"
            res["control_signal"] = sig_after_p1 or ctrl_state["active_action"]
            _c1, _s1 = _classify_archive_states(p1_bk, subject_ok_label="cooperative_control_pause_or_stop")
            res["control_db_state"] = _c1
            res["subject_archive_state"] = _s1
            res["archive_state"] = _s1
            if p1_bk_ok:
                ctrl_state["checkpointed_utc"] = _utc_now()
                _emit_ack("checkpointed", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase="phase1", ckpt_state=res["checkpoint_state"])
            if ctrl_state["control_channel_lost"]:
                res["failed_stage"] = "control_channel_lost"
                res["error"] = "control_channel_lost_bounded_protect"
            res["elapsed_sec"] = round(time.monotonic() - t_start, 2)
            return res

        # 5. Run phase2 in a second distinct OS subprocess (NO hardcoded inference_called=True!)
        stage_name = "phase2"
        p2 = pr_fn("phase2", {
            "home_dir": home_dir, "out_dir": out_dir, "manifest_path": manifest_path, "payload_dir": payload_dir,
            "ctrl_sig_file": ctrl_sig_file, "poll_control": lambda: _poll_control_once("phase2"),
            "phase_timeout_sec": phase_timeout_sec, "ctrl_poll_interval_sec": ctrl_poll_interval_sec,
            "ctrl_grace_sec": ctrl_grace_sec, "reap_grace_sec": reap_grace_sec,
        })
        p2_exit = _classify_phase_exit(p2)
        p2_cnt = extract_honest_phase_counters(p2)
        if p2_exit["classification"] == "cooperative_control_exit" and "verified_inference_called" in p2_exit:
            p2_cnt["inference_called"] = p2_exit["verified_inference_called"]
        res["phase_counters"]["phase2"] = p2_cnt
        res["exit_classification"] = p2_exit["classification"]
        ctrl_state["exit_classification"] = p2_exit["classification"]
        if p1_cnt["inference_called"] is True or p2_cnt["inference_called"] is True:
            res["inference_called"] = True
        elif p1_cnt["inference_called"] is False and p2_cnt["inference_called"] is False:
            res["inference_called"] = False
        else:
            res["inference_called"] = None
        res["phase2"] = {
            "pid": p2.get("pid"), "rc": p2.get("rc"), "elapsed_sec": p2.get("elapsed_sec"),
            "forced_action": p2.get("forced_action"), "child_reaped": p2.get("child_reaped"),
            "exit_classification": p2_exit["classification"],
        }
        p2_snaps = root / "snaps_phase2"
        p2_items, p2_bk = _snapshot_phase_items(
            home_dir=home_dir,
            snap_dir=p2_snaps,
            phase="phase2",
            log_path=pathlib.Path(p2["log_path"]) if p2.get("log_path") else None,
            summary_path=pathlib.Path(p2["summary_path"]) if p2.get("summary_path") else None,
            extra_items=[(ctrl_sig_file, "control_signal.json")] if ctrl_sig_file.is_file() else None,
        )
        res["dual_db_backup_status"] = p2_bk["dual_db_backup_status"]
        p2_ctrl_st, p2_subj_st = _classify_archive_states(p2_bk, verified_archive_state=p2_exit.get("verified_archive_state"))
        res["control_db_state"] = p2_ctrl_st
        res["subject_archive_state"] = p2_subj_st
        res["db_checkpoint_meta"] = _extract_db_checkpoint_meta(home_dir)
        p2_tar = root / "phase2_bundle.tar.gz"
        pack_bundle(p2_tar, p2_items)
        _put("phase2_bundle.tar.gz", p2_tar)
        res["checkpoint_state"] = "phase2_checkpoint_uploaded"
        p2_bk_st = str(p2_bk["dual_db_backup_status"])
        p2_bk_ok = (p2_bk_st == "both_backed_up")
        sig_after_p2 = _poll_control_once("after_phase2")
        if p2_exit["classification"] == "forced_reap_on_control":
            ctrl_state["forced_reap_on_control"] = True
            res["diagnostic_status"] = "failed" if ctrl_state["control_channel_lost"] else "paused_by_control"
            res["checkpoint_state"] = f"{ctrl_state['active_action']}_mid_phase2_reaped"
            res["control_signal"] = ctrl_state["active_action"]
            _c2, _s2 = _classify_archive_states(p2_bk, subject_ok_label="forced_reap_stop")
            res["control_db_state"] = _c2
            res["subject_archive_state"] = _s2
            res["archive_state"] = _s2
            if p2_bk_ok:
                ctrl_state["checkpointed_utc"] = _utc_now()
                _emit_ack("checkpointed", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase="phase2", ckpt_state=res["checkpoint_state"])
            if ctrl_state["control_channel_lost"]:
                res["failed_stage"] = "control_channel_lost"
                res["error"] = "control_channel_lost_bounded_protect"
            res["elapsed_sec"] = round(time.monotonic() - t_start, 2)
            return res
        if p2_exit["classification"] == "cooperative_control_exit":
            eff_p2_sig = str(p2_exit["control"] or ctrl_state["active_action"] or "pause")
            if eff_p2_sig not in ("pause", "stop"):
                eff_p2_sig = "pause"
            ctrl_state["active_action"] = "stop" if (ctrl_state["active_action"] == "stop" or eff_p2_sig == "stop") else "pause"
            ctrl_state["applied_utc"] = _utc_now()
            res["diagnostic_status"] = "failed" if ctrl_state["control_channel_lost"] else "paused_by_control"
            res["checkpoint_state"] = f"{ctrl_state['active_action']}_cooperative_phase2"
            res["control_signal"] = ctrl_state["active_action"]
            _c2, _s2 = _classify_archive_states(p2_bk, verified_archive_state=p2_exit.get("verified_archive_state"), subject_ok_label="cooperative_control_pause_or_stop")
            res["control_db_state"] = _c2
            res["subject_archive_state"] = _s2
            res["archive_state"] = _s2
            _emit_ack("applied", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase="phase2", ckpt_state=res["checkpoint_state"])
            if p2_bk_ok:
                ctrl_state["checkpointed_utc"] = _utc_now()
                _emit_ack("checkpointed", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase="phase2", ckpt_state=res["checkpoint_state"])
            if ctrl_state["control_channel_lost"]:
                res["failed_stage"] = "control_channel_lost"
                res["error"] = "control_channel_lost_bounded_protect"
            res["elapsed_sec"] = round(time.monotonic() - t_start, 2)
            return res
        if p2_exit["classification"] == "timeout_reaped":
            _c2, _s2 = _classify_archive_states(p2_bk, subject_ok_label="forced_reap_stop")
            res["control_db_state"] = _c2
            res["subject_archive_state"] = _s2
            res["archive_state"] = _s2
            raise RuntimeError("phase2_timeout_reaped_not_natural_eos")
        if p2_exit["classification"] != "completed_ok":
            _c2, _s2 = _classify_archive_states(p2_bk, subject_ok_label="backed_up")
            res["control_db_state"] = _c2
            res["subject_archive_state"] = _s2
            res["archive_state"] = _s2
            raise RuntimeError(f"phase2_nonzero_rc_{p2.get('rc')}")
        if sig_after_p2 in ("pause", "stop") or ctrl_state["control_channel_lost"]:
            if sig_after_p2 in ("pause", "stop"):
                ctrl_state["late_signal_after_exit"] = True
            meta_p2 = res["db_checkpoint_meta"] or {}
            ctrl_state["late_command_resumable_from_snapshot"] = {
                "has_pending_gen": meta_p2.get("has_pending_gen"),
                "pending_queue_active_count": meta_p2.get("pending_queue_active_count"),
                "batch_plan_next_item_index": meta_p2.get("batch_plan_next_item_index"),
            }
            res["diagnostic_status"] = "failed" if ctrl_state["control_channel_lost"] else "paused_by_control"
            res["checkpoint_state"] = f"{sig_after_p2 or 'ctrl_loss'}_after_phase2"
            res["control_signal"] = sig_after_p2 or ctrl_state["active_action"]
            _c2, _s2 = _classify_archive_states(p2_bk, subject_ok_label="cooperative_control_pause_or_stop")
            res["control_db_state"] = _c2
            res["subject_archive_state"] = _s2
            res["archive_state"] = _s2
            if p2_bk_ok:
                ctrl_state["checkpointed_utc"] = _utc_now()
                _emit_ack("checkpointed", cmd_id=ctrl_state["active_command_id"], seq=ctrl_state["last_seq"], phase="phase2", ckpt_state=res["checkpoint_state"])
            if ctrl_state["control_channel_lost"]:
                res["failed_stage"] = "control_channel_lost"
                res["error"] = "control_channel_lost_bounded_protect"
            res["elapsed_sec"] = round(time.monotonic() - t_start, 2)
            return res
        _c2, _s2 = _classify_archive_states(p2_bk, subject_ok_label="completed_ok")
        res["control_db_state"] = _c2
        res["subject_archive_state"] = _s2
        res["archive_state"] = _s2

        # 6. Cross-run audit + dual pre-publish verdicts archived separately
        stage_name = "audit_and_dual_gate"
        audit_fn = cross_run_audit_fn or (
            lambda hd, rd, s1, s2, id1, id2: run_cross_run_audit(
                home_dir=hd, r14_dir=rd, p1_summary=s1, p2_summary=s2, p1_pid=id1, p2_pid=id2
            )
        )
        audit = audit_fn(
            home_dir,
            r14_dir,
            dict(p1.get("summary") or {}),
            dict(p2.get("summary") or {}),
            int(p1.get("pid") or 0),
            int(p2.get("pid") or 0),
        )
        audit_p = root / "cross_run_audit.json"
        audit_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        res["cross_run_audit"] = audit

        pp_fn = pre_publish_runner_fn or _default_pre_publish
        pp_files: list[tuple[pathlib.Path, str]] = []
        for mode in ("release", "research_closeout"):
            rep_p = root / f"pre_publish_{mode}.json"
            pp_res = pp_fn(mode, root / f"pp_{mode}", rep_p, home_dir)
            if not rep_p.is_file():
                rep_p.write_text(json.dumps(pp_res, ensure_ascii=False, indent=2), encoding="utf-8")
            pp_files.append((rep_p, f"pre_publish_{mode}.json"))
            eval_v = evaluate_dual_gate_entry(mode, pp_res)
            res["dual_gate_verdicts"][mode] = {
                "rc": pp_res.get("rc"),
                "allowed": bool(eval_v["allowed"]),
                "verdict": eval_v["verdict"],
                "valid": bool(eval_v["valid"]),
                "semantic_status": eval_v["semantic_status"],
                "blocking_reasons": list(pp_res.get("blocking_reasons") or []),
            }

        # 7. Upload final audit bundle containing BOTH gate verdicts & snaps
        stage_name = "upload_final_bundle"
        final_items: list[tuple[pathlib.Path, str]] = [
            (audit_p, "cross_run_audit.json"),
            (pf_path, "preflight_and_hashes.json"),
            (root / "deploy_verify.json", "deploy_verify.json"),
        ] + pp_files
        if manifest_path.is_file():
            final_items.append((manifest_path, "trusted_manifest.json"))
        for sn in (p1_snaps, p2_snaps):
            if sn.is_dir():
                final_items.append((sn, sn.name))
        final_tar = root / "final_audit_bundle.tar.gz"
        pack_bundle(final_tar, final_items)
        _put("final_audit_bundle.tar.gz", final_tar)

        res["diagnostic_status"] = "ok" if audit.get("ok") is True else "audit_failed"
        res["checkpoint_state"] = "completed_awaiting_remote_disk_verify"
        res["elapsed_sec"] = round(time.monotonic() - t_start, 2)
        return res
    except Exception as exc:
        res["diagnostic_status"] = "failed"
        res["failed_stage"] = stage_name
        res["error"] = f"{type(exc).__name__}:{str(exc)[:260]}"
        res["elapsed_sec"] = round(time.monotonic() - t_start, 2)
        if transfer_put_fn is not None:
            try:
                ab_extra: list[tuple[pathlib.Path, str]] = []
                for cand, arc in (
                    (root / "deploy_verify.json", "deploy_verify.json"),
                    (root / "preflight_and_hashes.json", "preflight_and_hashes.json"),
                    (manifest_path, "trusted_manifest.json"),
                    (out_dir / "phase1.log", "phase1.log"),
                    (out_dir / "phase2.log", "phase2.log"),
                    (out_dir / "summary_phase1.json", "summary_phase1.json"),
                    (out_dir / "summary_phase2.json", "summary_phase2.json"),
                ):
                    if cand.is_file():
                        ab_extra.append((cand, arc))
                _upload_pause_or_abort_bundle("abort_diag_bundle.tar.gz", "abort", ab_extra)
            except Exception as exc2:
                res["abort_upload_error"] = f"{type(exc2).__name__}:{str(exc2)[:160]}"
        return res


def execute_d3_tech_control_probe(
    *,
    work_root: pathlib.Path,
    bundle_tar: pathlib.Path,
    expected_bundle_sha256: str,
    session_marker: str = "d3_tech_probe",
    max_wait_sec: float = 30.0,
    ctrl_poll_interval_sec: float = 0.25,
    expected_control_action: str = "any",
    max_consecutive_ctrl_poll_errors: int = 3,
    transfer_put_fn: Callable[[str, pathlib.Path], dict[str, Any]] | None = None,
    control_poll_fn: Callable[[], Any] | None = None,
    control_ack_fn: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Bounded, model-free, subject-free control-channel round-trip probe using production contract & mTLS hooks.

    Strictly forbidden in this mode:
    - NO weights/v18 download
    - NO model load / inference
    - NO web fetch / payload ingestion
    - NO subject archive (`free_life.sqlite3`) or control DB (`internet.sqlite3`) or natural memory writes
    """
    import math as _math
    if not _math.isfinite(float(max_wait_sec)) or float(max_wait_sec) <= 0.0 or float(max_wait_sec) > 300.0:
        raise ValueError("tech_probe_max_wait_sec_must_be_finite_in_(0,300]")
    if not _math.isfinite(float(ctrl_poll_interval_sec)) or float(ctrl_poll_interval_sec) <= 0.0:
        raise ValueError("ctrl_poll_interval_sec_must_be_positive_finite")
    exp_act = str(expected_control_action or "any").strip().lower()
    if exp_act not in ("any", "pause", "stop"):
        raise ValueError(f"invalid_expected_control_action:{exp_act}")

    t_start = time.monotonic()
    root = work_root.resolve()
    stage = root / "stage"
    r14_dir = stage / "code" / "research" / "round14_autonomous_agency"
    root.mkdir(parents=True, exist_ok=True)
    uploads: list[dict[str, Any]] = []
    expected_objects: list[str] = []
    events: list[dict[str, Any]] = []
    poll_lats_ms: list[float] = []
    ack_lats_ms: list[float] = []

    res: dict[str, Any] = {
        "schema": "zb02_d3_tech_control_probe_result_v1",
        "record_kind": "technical_control_probe_only",
        "is_technical_probe_only": True,
        "session_marker": str(session_marker),
        "diagnostic_status": "failed",
        "failed_stage": None,
        "error": None,
        "weights_fetched": False,
        "model_loaded": False,
        "inference_called": False,
        "web_fetched": False,
        "subject_archive_created": False,
        "control_db_created": False,
        "natural_memory_written": False,
        "counts_as_subject_pause": False,
        "counts_as_subject_checkpoint": False,
        "counts_as_release_or_closeout": False,
        "archive_state": "no_archive_yet",
        "control_db_state": "absent",
        "subject_archive_state": "no_archive_yet",
        "control_probe_received_ok": False,
        "control_probe_ack_ok": False,
        "running_ack_ok": False,
        "received_ack_ok": False,
        "applied_ack_ok": False,
        "control_state": {
            "last_seq": 0,
            "active_action": "none",
            "active_command_id": "",
            "issued_utc": None,
            "received_utc": None,
            "applied_utc": None,
            "ack_received_utc": None,
            "ack_applied_utc": None,
            "checkpointed_utc": None,
            "issued_to_received_sec": None,
            "received_to_applied_ms": None,
            "ctrl_polls_total": 0,
            "ctrl_polls_ok": 0,
            "poll_errors": 0,
            "consecutive_poll_errors": 0,
            "control_channel_lost": False,
            "expired_count": 0,
            "session_mismatch_count": 0,
            "deferred_non_target_commands": [],
            "ack_ok_count": 0,
            "ack_fail_count": 0,
            "poll_latency_ms_summary": None,
            "ack_latency_ms_summary": None,
            "exit_classification": "tech_control_probe",
            "events": events,
        },
        "expected_objects": expected_objects,
        "upload_receipts": uploads,
        "dual_gate_verdicts": {},
        "ok": False,
    }
    cst = res["control_state"]

    def _send_ack(stage_lbl: str, *, seq: int, cmd_id: str, action: str = "none") -> bool:
        ev = {
            "session_tag": session_marker,
            "seq": int(seq),
            "command_id": str(cmd_id),
            "action": str(action),
            "stage": stage_lbl,
            "phase": "tech_control_probe",
            "checkpoint_state": "tech_probe_no_subject_archive",
            "utc": _utc_now(),
        }
        events.append(ev)
        if control_ack_fn is None:
            cst["ack_fail_count"] = int(cst["ack_fail_count"]) + 1
            return False
        ta = time.monotonic()
        try:
            ar = control_ack_fn(ev)
            ack_lats_ms.append((time.monotonic() - ta) * 1000.0)
            ok_a = isinstance(ar, dict) and (ar.get("ok") is True)
            if ok_a:
                cst["ack_ok_count"] = int(cst["ack_ok_count"]) + 1
            else:
                cst["ack_fail_count"] = int(cst["ack_fail_count"]) + 1
            return ok_a
        except Exception:
            ack_lats_ms.append((time.monotonic() - ta) * 1000.0)
            cst["ack_fail_count"] = int(cst["ack_fail_count"]) + 1
            return False

    try:
        dep_v = _verify_and_extract_bundle(
            bundle_tar=bundle_tar,
            expected_bundle_sha256=expected_bundle_sha256,
            stage=stage,
            verify_bootstrap_self=True,
        )
        _ev_dg, _ex_pc, parse_ctrl = _load_verified_contract(r14_dir)
        res["deploy_verify"] = dep_v

        if control_poll_fn is None:
            raise RuntimeError("control_poll_unavailable")
        if control_ack_fn is None:
            raise RuntimeError("control_ack_unavailable")

        res["running_ack_ok"] = _send_ack("tech_probe_running", seq=0, cmd_id=f"probe_start_{session_marker}", action="none")

        deadline = time.monotonic() + float(max_wait_sec)
        recv_mono: float | None = None
        seen_deferred_keys: set[tuple[int, str, str]] = set()
        while time.monotonic() < deadline:
            cst["ctrl_polls_total"] = int(cst["ctrl_polls_total"]) + 1
            tp = time.monotonic()
            try:
                raw = control_poll_fn()
                poll_lats_ms.append((time.monotonic() - tp) * 1000.0)
                cst["ctrl_polls_ok"] = int(cst["ctrl_polls_ok"]) + 1
                cst["consecutive_poll_errors"] = 0
            except Exception:
                poll_lats_ms.append((time.monotonic() - tp) * 1000.0)
                cst["poll_errors"] = int(cst["poll_errors"]) + 1
                cst["consecutive_poll_errors"] = int(cst["consecutive_poll_errors"]) + 1
                if int(cst["consecutive_poll_errors"]) >= max(1, int(max_consecutive_ctrl_poll_errors)):
                    cst["control_channel_lost"] = True
                    res["failed_stage"] = "control_channel_lost"
                    res["error"] = "control_channel_lost_during_tech_probe"
                    break
                time.sleep(max(0.02, float(ctrl_poll_interval_sec)))
                continue

            if raw is None:
                time.sleep(max(0.02, float(ctrl_poll_interval_sec)))
                continue

            val = parse_ctrl(
                raw,
                expected_session_marker=session_marker,
                now_utc=_utc_now(),
                last_applied_seq=int(cst["last_seq"]),
            )
            if not val.get("valid"):
                if val.get("expired"):
                    cst["expired_count"] = int(cst["expired_count"]) + 1
                    _send_ack("rejected_expired", seq=int(val.get("seq") or 0), cmd_id=str(val.get("command_id") or ""))
                elif val.get("reason") == "session_mismatch":
                    cst["session_mismatch_count"] = int(cst["session_mismatch_count"]) + 1
                    _send_ack("rejected_session_mismatch", seq=int(raw.get("seq") or 0) if isinstance(raw, dict) else 0, cmd_id=str(raw.get("command_id") or "") if isinstance(raw, dict) else "")
                time.sleep(max(0.02, float(ctrl_poll_interval_sec)))
                continue

            act = str(val.get("action") or "none").lower()
            if act not in ("pause", "stop"):
                time.sleep(max(0.02, float(ctrl_poll_interval_sec)))
                continue
            seq_cand = int(val["seq"])
            cmd_id_cand = str(val.get("command_id") or "")
            if exp_act != "any" and act != exp_act:
                dkey = (seq_cand, cmd_id_cand, act)
                if dkey not in seen_deferred_keys:
                    seen_deferred_keys.add(dkey)
                    cst["last_seq"] = max(int(cst["last_seq"]), seq_cand)
                    if cst["active_action"] != "stop":
                        cst["active_action"] = act
                    cst["deferred_non_target_commands"].append({
                        "seq": seq_cand,
                        "command_id": cmd_id_cand,
                        "action": act,
                        "issued_utc": str(val.get("issued_utc") or "") or None,
                        "utc": _utc_now(),
                    })
                    _send_ack("deferred_non_target", seq=seq_cand, cmd_id=cmd_id_cand, action=act)
                time.sleep(max(0.02, float(ctrl_poll_interval_sec)))
                continue

            recv_mono = time.monotonic()
            recv_utc = _utc_now()
            seq = int(val["seq"])
            cmd_id = str(val.get("command_id") or "")
            issued_utc = str(val.get("issued_utc") or "")
            cst["last_seq"] = seq
            cst["active_action"] = act
            cst["active_command_id"] = cmd_id
            cst["issued_utc"] = issued_utc or None
            cst["received_utc"] = recv_utc
            dt_iss = _parse_utc_iso(issued_utc)
            dt_rec = _parse_utc_iso(recv_utc)
            if dt_iss is not None and dt_rec is not None:
                cst["issued_to_received_sec"] = round((dt_rec - dt_iss).total_seconds(), 3)
            res["control_probe_received_ok"] = True

            ok_r = _send_ack("received", seq=seq, cmd_id=cmd_id, action=act)
            res["received_ack_ok"] = ok_r
            if ok_r:
                cst["ack_received_utc"] = _utc_now()
            app_utc = _utc_now()
            cst["applied_utc"] = app_utc
            if recv_mono is not None:
                cst["received_to_applied_ms"] = round((time.monotonic() - recv_mono) * 1000.0, 2)
            ok_a = _send_ack("applied", seq=seq, cmd_id=cmd_id, action=act)
            res["applied_ack_ok"] = ok_a
            if ok_a:
                cst["ack_applied_utc"] = _utc_now()
            res["control_probe_ack_ok"] = bool(res["running_ack_ok"] and ok_r and ok_a)
            break

        if not res["control_probe_received_ok"] and res["failed_stage"] is None:
            res["failed_stage"] = "no_control_command_received"
            res["error"] = "tech_probe_timed_out_without_valid_control_command"
        elif res["control_probe_received_ok"] and not res["control_probe_ack_ok"] and res["failed_stage"] is None:
            res["failed_stage"] = "control_ack_failed"
            res["error"] = "tech_probe_ack_delivery_failed"
        elif res["control_probe_received_ok"] and res["control_probe_ack_ok"] and not cst["control_channel_lost"]:
            res["diagnostic_status"] = "tech_control_probe_ok"
            res["ok"] = True
    except Exception as exc:
        res["diagnostic_status"] = "failed"
        res["failed_stage"] = res["failed_stage"] or "tech_control_probe_exception"
        res["error"] = f"{type(exc).__name__}:{str(exc)[:220]}"
        res["ok"] = False

    cst["poll_latency_ms_summary"] = _latency_summary_ms(poll_lats_ms)
    cst["ack_latency_ms_summary"] = _latency_summary_ms(ack_lats_ms)
    res["elapsed_sec"] = round(time.monotonic() - t_start, 3)

    # Upload pre-upload self-report strictly via production transfer_put_fn so Stage 7 & relay audit
    # independently verify final remote disk bytes & SHA-256 (never pretend the file self-certifies them!).
    rep_p = root / "tech_control_probe.json"
    file_payload = dict(res)
    file_payload.pop("expected_objects", None)
    file_payload.pop("upload_receipts", None)
    file_payload["report_stage"] = "pre_upload_self_report"
    file_payload["outer_receipt_required_for_bytes_and_sha256"] = True
    rep_p.write_text(json.dumps(file_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    obj_name = "tech_control_probe.json"
    expected_objects.append(obj_name)
    if transfer_put_fn is not None:
        try:
            ur = transfer_put_fn(obj_name, rep_p)
            uploads.append(ur)
        except Exception as exc:
            res["diagnostic_status"] = "failed"
            res["failed_stage"] = res["failed_stage"] or "upload_probe_report"
            res["error"] = res["error"] or f"upload_probe_report_failed:{type(exc).__name__}"
            res["ok"] = False
            file_payload["diagnostic_status"] = "failed"
            file_payload["failed_stage"] = res["failed_stage"]
            file_payload["error"] = res["error"]
            file_payload["ok"] = False
            rep_p.write_text(json.dumps(file_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        res["diagnostic_status"] = "failed"
        res["failed_stage"] = res["failed_stage"] or "transfer_put_unavailable"
        res["error"] = res["error"] or "transfer_put_unavailable_for_tech_probe"
        res["ok"] = False
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pure remote-compute D3 runner (no secrets; stdlib-only bootstrap)")
    ap.add_argument("--bootstrap-verify-only", action="store_true", help="空白目录仅核验投放包、清单哈希与延迟导入。")
    ap.add_argument("--check-runtime-deps", action="store_true", help="配合 --bootstrap-verify-only 核对空卡依赖与底座。")
    ap.add_argument("--tech-control-probe", action="store_true", help="无模型无个体的有界技术控制往返验证（不取权重/不读网页/不建个体档）。")
    ap.add_argument("--tech-probe-max-wait-sec", type=float, default=30.0)
    ap.add_argument("--expected-control-action", choices=("any", "pause", "stop"), default="any")
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--bundle-tar", required=True)
    ap.add_argument("--expected-bundle-sha256", required=True)
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--expected-v18-bytes", type=int, default=0)
    ap.add_argument("--expected-v18-sha256", default="")
    ap.add_argument("--tls-dir", default="")
    ap.add_argument("--transfer-cfg-path", default="")
    ap.add_argument("--payload-provenance-json", default="")
    ap.add_argument("--read-mode", choices=("full_segmented", "fragment_browse"), default="full_segmented")
    ap.add_argument("--quiet-steps", type=int, default=6)
    ap.add_argument("--per-gen-wall-sec", type=float, default=90.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--session-marker", default="d3_session")
    ap.add_argument("--control-signal-file", default="")
    ap.add_argument("--phase-timeout-sec", type=float, default=900.0)
    ap.add_argument("--ctrl-poll-interval-sec", type=float, default=0.25)
    ap.add_argument("--ctrl-grace-sec", type=float, default=15.0)
    ap.add_argument("--max-ctrl-poll-errors", type=int, default=3)
    args = ap.parse_args(argv)

    if args.bootstrap_verify_only:
        wr = pathlib.Path(args.work_root).resolve()
        st_dir = wr / "stage"
        r14_d = st_dir / "code" / "research" / "round14_autonomous_agency"
        try:
            dep_v = _verify_and_extract_bundle(
                bundle_tar=pathlib.Path(args.bundle_tar),
                expected_bundle_sha256=args.expected_bundle_sha256,
                stage=st_dir,
                verify_bootstrap_self=True,
            )
            _load_verified_contract(r14_d)
            dep_chk = _check_runtime_dependencies(pathlib.Path(args.model_dir) if args.model_dir else None) if args.check_runtime_deps else None
            ok_b = True if dep_chk is None else bool(dep_chk["ok"])
            out_b = {
                "ok": ok_b,
                "stage": "preflight_bootstrap_verified",
                "deploy_verify": dep_v,
                "contract_imported_from_verified_tree": True,
                "runtime_dependencies": dep_chk,
                "inference_called": False,
            }
            print("ZB02_BOOTSTRAP_VERIFY=" + json.dumps(out_b, ensure_ascii=False))
            return 0 if ok_b else 2
        except Exception as exc:
            out_e = {
                "ok": False,
                "stage": "preflight_bootstrap_failed",
                "error": f"{type(exc).__name__}:{exc}",
                "inference_called": False,
            }
            print("ZB02_BOOTSTRAP_VERIFY=" + json.dumps(out_e, ensure_ascii=False))
            return 2

    if args.tech_control_probe:
        if not args.tls_dir or not args.transfer_cfg_path:
            ap.error("--tls-dir/--transfer-cfg-path are required for --tech-control-probe")
        cfg_p = pathlib.Path(args.transfer_cfg_path)
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg_p.unlink()
        tls_dir = pathlib.Path(args.tls_dir)
        out_tp = execute_d3_tech_control_probe(
            work_root=pathlib.Path(args.work_root),
            bundle_tar=pathlib.Path(args.bundle_tar),
            expected_bundle_sha256=args.expected_bundle_sha256,
            session_marker=args.session_marker,
            max_wait_sec=args.tech_probe_max_wait_sec,
            ctrl_poll_interval_sec=args.ctrl_poll_interval_sec,
            expected_control_action=args.expected_control_action,
            max_consecutive_ctrl_poll_errors=args.max_ctrl_poll_errors,
            transfer_put_fn=lambda name, src: mtls_put_file(cfg, tls_dir, name, src),
            control_poll_fn=lambda: mtls_get_ctrl_state(cfg, tls_dir),
            control_ack_fn=lambda ack: mtls_put_ctrl_ack(cfg, tls_dir, ack),
        )
        print("ZB02_D3_TECH_PROBE_SUMMARY=" + json.dumps(out_tp, ensure_ascii=False))
        return 0 if out_tp.get("ok") is True else 2

    if not args.model_dir or not args.adapter_dir or not args.tls_dir or not args.transfer_cfg_path or not args.expected_v18_sha256:
        ap.error("--model-dir/--adapter-dir/--tls-dir/--transfer-cfg-path/--expected-v18-sha256 are required")

    cfg_p = pathlib.Path(args.transfer_cfg_path)
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    # Delete transient endpoint configuration right after loading into memory.
    cfg_p.unlink()
    tls_dir = pathlib.Path(args.tls_dir)
    prov = json.loads(args.payload_provenance_json) if args.payload_provenance_json else []
    sig_p = pathlib.Path(args.control_signal_file) if args.control_signal_file else None

    def _poll_ctrl() -> Any:
        # Poll local signal file first (if present), else query single-session pinned mTLS /ctrl/state!
        if sig_p is not None and sig_p.is_file():
            raw = sig_p.read_text(encoding="utf-8", errors="replace").strip()
            if raw:
                return json.loads(raw) if raw.startswith("{") else raw
        return mtls_get_ctrl_state(cfg, tls_dir)

    out = execute_d3_remote_session(
        work_root=pathlib.Path(args.work_root),
        bundle_tar=pathlib.Path(args.bundle_tar),
        expected_bundle_sha256=args.expected_bundle_sha256,
        model_dir=pathlib.Path(args.model_dir),
        adapter_dir=pathlib.Path(args.adapter_dir),
        expected_v18_bytes=args.expected_v18_bytes,
        expected_v18_sha256=args.expected_v18_sha256,
        session_marker=args.session_marker,
        payload_provenance=prov,
        read_mode=args.read_mode,
        quiet_steps=args.quiet_steps,
        per_gen_wall_sec=args.per_gen_wall_sec,
        phase_timeout_sec=args.phase_timeout_sec,
        ctrl_poll_interval_sec=args.ctrl_poll_interval_sec,
        ctrl_grace_sec=args.ctrl_grace_sec,
        max_consecutive_ctrl_poll_errors=args.max_ctrl_poll_errors,
        device=args.device,
        transfer_get_fn=lambda name, dst, eb, es: mtls_get_file(cfg, tls_dir, name, dst, exp_bytes=eb, exp_sha256=es),
        transfer_put_fn=lambda name, src: mtls_put_file(cfg, tls_dir, name, src),
        control_poll_fn=_poll_ctrl,
        control_ack_fn=lambda ack: mtls_put_ctrl_ack(cfg, tls_dir, ack),
    )
    print("ZB02_D3_SESSION_SUMMARY=" + json.dumps(out, ensure_ascii=False))
    return 0 if out.get("diagnostic_status") in ("ok", "paused_by_control") else 2


if __name__ == "__main__":
    raise SystemExit(main())
