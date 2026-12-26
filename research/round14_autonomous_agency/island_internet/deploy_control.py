"""Auditable deployment manifest, clean-dir preflight, and safe remote stop-gate controller.

Design guarantees (zero secrets, zero URLs/IPs/ports, zero private paths):
- Explicitly declares ALL required runtime, CLI (`cli.py`), pre-publish, runner, protocol,
  and transitive module files so no entrypoint can be silently omitted again.
- Clean-directory no-model preflight verifies BOTH `release` and `research_closeout`
  pre-publish entrypoints strictly inside the extracted bundle (no fallback to repo cwd).
- Strictly separates `diagnostic_status`, `transfer_status`, and `publish_status`, and
  distinguishes a genuine gate block verdict (rc=3 with valid JSON) from missing files,
  unstarted subprocesses, unexpected exits, or unparseable output.
- Preserves failed raw artifacts rather than discarding them.
- `RemoteVerificationGuard` enforces keepalive, pinned host-key reconnect, strict 1-to-1
  expected/receipt/remote-disk byte+SHA-256 stop gate, PID identity verification before
  signalling, bounded GPU resource protection, and zero local/Windows relay fallback.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent

REQUIRED_ENTRYPOINTS: tuple[str, ...] = (
    "island_internet/cli.py",
    "island_internet/run_web14_yi9b.py",
    "island_internet/release_gate_r6.py",
    "island_internet/deploy_control.py",
    "island_internet/d3_driver_contract.py",
    "island_internet/d3_remote_runner.py",
)

# Minimal pre-unpack bootstrap set that MUST execute in an empty compute dir with isolated PYTHONPATH
# using stdlib ONLY before verifying & extracting `code_bundle.tar.gz`.
REQUIRED_BOOTSTRAP_FILES: tuple[str, ...] = (
    "island_internet/d3_remote_runner.py",
)

EMPTY_CARD_RUNTIME_CONTRACT: dict[str, str] = {
    "base_model_owner": "authorized_operator_or_cache_script (01-ai/Yi-1.5-9B @ 80d5471b1eae28beae33e06eadbd4b48e74d4ce1; never assume old T4 cache)",
    "adapter_v18_owner": "raksmart_direct_mtls_relay_only (no local/Windows fallback)",
    "python_deps_owner": "isolated_compute_runtime (torch, transformers, peft, bitsandbytes, accelerate, cryptography)",
    "missing_dep_policy": "fail_closed_at_preflight_zero_inference",
}

REQUIRED_DEPLOY_FILES: tuple[str, ...] = (
    "independent_baseline_yi9b_v18.py",
    "yi9b_guard.py",
    "isolated_life_v1/backends.py",
    "isolated_life_v1/engine.py",
    "isolated_life_v1/store.py",
    "island_feedback_probe/feedback_proto.py",
    "island_scene_trace/scene_memory.py",
    "island_free_life/free_engine.py",
    "island_free_life/open_world.py",
    "island_internet/__init__.py",
    "island_internet/cli.py",
    "island_internet/d3_driver_contract.py",
    "island_internet/d3_remote_runner.py",
    "island_internet/deploy_control.py",
    "island_internet/internet_store.py",
    "island_internet/local_assistant_bridge.py",
    "island_internet/model_bridge.py",
    "island_internet/release_gate_r6.py",
    "island_internet/runtime.py",
    "island_internet/run_web14_yi9b.py",
    "island_internet/server.py",
    "island_internet/web_fetcher.py",
    "snn_reentry/config/frozen_protocol_v2.json",
    "snn_reentry/reentry/__init__.py",
    "snn_reentry/reentry/branch.py",
    "snn_reentry/reentry/mapping.py",
    "snn_reentry/reentry/model_entry.py",
    "snn_reentry/reentry/protocol.py",
    "snn_reentry/reentry/sampling.py",
    "snn_reentry/reentry/snn.py",
)

FORBIDDEN_BUNDLE_SUBSTRINGS: tuple[str, ...] = (
    "env.txt",
    "known_hosts",
    ".sqlite3",
    ".safetensors",
    ".pt",
    ".bin",
    "id_rsa",
    "private_key",
)

STDLIB_AND_THIRD_PARTY_PREFIXES = frozenset({
    "__future__", "argparse", "ast", "collections", "contextlib", "ctypes", "dataclasses",
    "datetime", "difflib", "errno", "fcntl", "gc", "gzip", "hashlib", "html", "http",
    "importlib", "io", "ipaddress", "json", "math", "msvcrt", "os", "pathlib", "random",
    "re", "secrets", "shlex", "shutil", "signal", "socket", "sqlite3", "ssl", "stat", "struct",
    "subprocess", "sys", "tarfile", "tempfile", "threading", "time", "traceback", "typing", "urllib",
    "uuid", "xml",
    "numpy", "torch", "transformers", "peft", "bitsandbytes", "accelerate", "safetensors",
    "huggingface_hub", "cryptography",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(262144), b""):
            h.update(ch)
    return h.hexdigest()


def check_import_closure(r14_root: Path, rel_files: tuple[str, ...] = REQUIRED_DEPLOY_FILES) -> dict[str, Any]:
    """Static AST check verifying no local module import falls outside the declared deploy manifest."""
    known_mod_names: set[str] = set()
    for rel in rel_files:
        if rel.endswith(".py"):
            p = Path(rel)
            known_mod_names.add(p.stem)
            if p.parent.name == "reentry":
                known_mod_names.add(f"reentry.{p.stem}")
                known_mod_names.add("reentry")
    missing: list[str] = []
    for rel in rel_files:
        if not rel.endswith(".py"):
            continue
        fp = r14_root / rel
        if not fp.is_file():
            missing.append(f"missing_file:{rel}")
            continue
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top not in STDLIB_AND_THIRD_PARTY_PREFIXES and alias.name not in known_mod_names and top not in known_mod_names:
                        missing.append(f"undeclared_import:{rel}->{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".", 1)[0]
                    if top not in STDLIB_AND_THIRD_PARTY_PREFIXES and node.module not in known_mod_names and top not in known_mod_names:
                        missing.append(f"undeclared_from_import:{rel}->{node.module}")
    return {"ok": len(missing) == 0, "issues": missing}


def build_deploy_bundle(
    *,
    out_tar: str | Path,
    out_manifest: str | Path,
    r14_root: str | Path = R14_ROOT,
    payload_dir: str | Path | None = None,
    include_files: tuple[str, ...] = REQUIRED_DEPLOY_FILES,
) -> dict[str, Any]:
    """Build deterministic code (+ optional public payload) bundle refusing missing entrypoints or secrets."""
    root = Path(r14_root).resolve()
    missing_ep = [ep for ep in REQUIRED_ENTRYPOINTS if ep not in include_files or not (root / ep).is_file()]
    if missing_ep:
        raise RuntimeError(f"deploy_missing_required_entrypoints:{missing_ep}")
    closure = check_import_closure(root, include_files)
    if not closure["ok"]:
        raise RuntimeError(f"deploy_import_closure_incomplete:{closure['issues']}")

    for rel in include_files:
        low = rel.lower()
        if any(bad in low for bad in FORBIDDEN_BUNDLE_SUBSTRINGS):
            raise RuntimeError(f"deploy_forbidden_file:{rel}")

    code_map: dict[str, dict[str, Any]] = {}
    payload_map: dict[str, dict[str, Any]] = {}
    tar_p = Path(out_tar).resolve()
    mf_p = Path(out_manifest).resolve()
    tar_p.parent.mkdir(parents=True, exist_ok=True)
    mf_p.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(str(tar_p), "w:gz") as tf:
        for rel in include_files:
            fp = root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"deploy_source_missing:{rel}")
            code_map[rel] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
            tf.add(str(fp), arcname=f"code/research/round14_autonomous_agency/{rel}")

        if payload_dir is not None:
            pd = Path(payload_dir).resolve()
            if not pd.is_dir():
                raise FileNotFoundError(f"payload_dir_missing:{pd}")
            for p in sorted(pd.rglob("*")):
                if p.is_file():
                    rel_p = p.relative_to(pd).as_posix()
                    low = rel_p.lower()
                    if any(bad in low for bad in FORBIDDEN_BUNDLE_SUBSTRINGS):
                        raise RuntimeError(f"deploy_forbidden_payload_file:{rel_p}")
                    payload_map[rel_p] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                    tf.add(str(p), arcname=f"public_payload/{rel_p}")

        bootstrap_map: dict[str, dict[str, Any]] = {}
        for brel in REQUIRED_BOOTSTRAP_FILES:
            if brel in code_map:
                bootstrap_map[brel] = code_map[brel]
        mf = {
            "schema": "zb02_deploy_manifest_v3",
            "required_entrypoints": list(REQUIRED_ENTRYPOINTS),
            "bootstrap_files": bootstrap_map,
            "verified_post_unpack_only": True,
            "runtime_dependency_contract": dict(EMPTY_CARD_RUNTIME_CONTRACT),
            "code_files_count": len(code_map),
            "code_files": code_map,
            "public_payload_files_count": len(payload_map),
            "public_payload_files": payload_map,
            "import_closure_ok": True,
        }
        mf_p.write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
        tf.add(str(mf_p), arcname="DEPLOY_MANIFEST.json")

    return {
        "ok": True,
        "tar_path": str(tar_p),
        "tar_bytes": tar_p.stat().st_size,
        "tar_sha256": sha256_file(tar_p),
        "manifest_path": str(mf_p),
        "manifest_sha256": sha256_file(mf_p),
        "code_files_count": len(code_map),
        "public_payload_files_count": len(payload_map),
    }


def _safe_extract_bundle(bundle_tar: Path, dst_dir: Path) -> list[str]:
    dst_root = dst_dir.resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    out: list[str] = []
    with tarfile.open(str(bundle_tar), "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            norm = m.name.replace("\\", "/")
            if norm.startswith("/") or ".." in norm.split("/") or m.issym() or m.islnk() or not (m.isfile() or m.isdir()):
                raise RuntimeError(f"unsafe_bundle_member:{norm}")
            target = (dst_root / norm).resolve()
            if dst_root != target and dst_root not in target.parents:
                raise RuntimeError(f"bundle_escape:{norm}")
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
                    shutil.copyfileobj(fobj, fh, length=262144)
                out.append(m.name)
    return sorted(out)


def classify_pre_publish_result(
    *,
    cli_exists: bool,
    started: bool,
    rc: int | None,
    stdout_text: str,
    stderr_text: str,
) -> dict[str, Any]:
    """Strictly separate valid gate block (rc=3 + valid JSON verdict) from missing/crash/parse failures."""
    if not cli_exists:
        return {
            "publish_status": "invalid_or_error",
            "verdict_kind": "missing_entrypoint",
            "is_valid_block": False,
            "is_allowed": False,
            "rc": rc,
            "stderr_tail": stderr_text[-400:],
        }
    if not started or rc is None:
        return {
            "publish_status": "invalid_or_error",
            "verdict_kind": "process_not_started",
            "is_valid_block": False,
            "is_allowed": False,
            "rc": rc,
            "stderr_tail": stderr_text[-400:],
        }
    if rc not in (0, 3):
        return {
            "publish_status": "invalid_or_error",
            "verdict_kind": "unexpected_exit_code",
            "is_valid_block": False,
            "is_allowed": False,
            "rc": rc,
            "stderr_tail": stderr_text[-400:],
        }
    try:
        obj = json.loads(stdout_text)
        if not isinstance(obj, dict):
            raise ValueError("json_not_dict")
    except Exception:
        return {
            "publish_status": "invalid_or_error",
            "verdict_kind": "unparseable_output",
            "is_valid_block": False,
            "is_allowed": False,
            "rc": rc,
            "stdout_tail": stdout_text[-400:],
            "stderr_tail": stderr_text[-400:],
        }
    if rc == 0:
        if obj.get("allowed") is True or obj.get("release_allowed") is True or obj.get("closeout_allowed") is True:
            return {
                "publish_status": "allowed",
                "verdict_kind": "valid_allow",
                "is_valid_block": False,
                "is_allowed": True,
                "rc": 0,
                "verdict": obj.get("verdict") or obj.get("decision"),
            }
        return {
            "publish_status": "invalid_or_error",
            "verdict_kind": "rc0_without_allow_verdict",
            "is_valid_block": False,
            "is_allowed": False,
            "rc": 0,
            "verdict": obj.get("verdict") or obj.get("decision"),
        }
    # rc == 3 -> valid block ONLY if JSON carries explicit non-allow verdict!
    has_verdict = bool(str(obj.get("verdict") or obj.get("decision") or "").strip())
    is_not_allowed = (
        obj.get("allowed") is not True
        and obj.get("release_allowed") is not True
        and obj.get("closeout_allowed") is not True
    )
    if has_verdict and is_not_allowed:
        return {
            "publish_status": "blocked_by_gate",
            "verdict_kind": "valid_gate_block",
            "is_valid_block": True,
            "is_allowed": False,
            "rc": 3,
            "verdict": obj.get("verdict") or obj.get("decision"),
        }
    return {
        "publish_status": "invalid_or_error",
        "verdict_kind": "rc3_missing_verdict_fields",
        "is_valid_block": False,
        "is_allowed": False,
        "rc": 3,
        "stdout_tail": stdout_text[-400:],
    }


def _invoke_pre_publish_in_extracted_dir(
    extracted_r14: Path,
    home_dir: Path,
    stage_out: Path,
    target_mode: str,
    *,
    preserve_dir: Path | None = None,
    runner_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    cli_path = extracted_r14 / "island_internet" / "cli.py"
    if not cli_path.is_file():
        res = classify_pre_publish_result(cli_exists=False, started=False, rc=None, stdout_text="", stderr_text="cli.py missing in extracted bundle")
    else:
        cmd = [
            sys.executable, "-B", "-X", "utf8", str(cli_path),
            "pre-publish", "--home", str(home_dir), "--out", str(stage_out), "--target-mode", target_mode,
        ]
        run_exec = runner_fn or subprocess.run
        try:
            pr = run_exec(cmd, cwd=str(extracted_r14 / "island_internet"), capture_output=True, text=True, timeout=60)
            res = classify_pre_publish_result(
                cli_exists=True,
                started=True,
                rc=int(pr.returncode),
                stdout_text=pr.stdout or "",
                stderr_text=pr.stderr or "",
            )
            raw_out = pr.stdout or ""
            raw_err = pr.stderr or ""
        except Exception as exc:
            res = classify_pre_publish_result(
                cli_exists=True, started=False, rc=None, stdout_text="", stderr_text=f"{type(exc).__name__}: {exc}"
            )
            raw_out = ""
            raw_err = f"{type(exc).__name__}: {exc}"
        if preserve_dir is not None:
            preserve_dir.mkdir(parents=True, exist_ok=True)
            (preserve_dir / f"preflight_{target_mode}.stdout.txt").write_text(raw_out, encoding="utf-8")
            (preserve_dir / f"preflight_{target_mode}.stderr.txt").write_text(raw_err, encoding="utf-8")
            (preserve_dir / f"preflight_{target_mode}.result.json").write_text(
                json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return res
    if preserve_dir is not None:
        preserve_dir.mkdir(parents=True, exist_ok=True)
        (preserve_dir / f"preflight_{target_mode}.result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return res


def verify_empty_dir_bootstrap_preflight(
    bundle_tar: str | Path,
    *,
    expected_bundle_sha256: str | None = None,
    bootstrap_runner_path: str | Path | None = None,
    check_runtime_deps: bool = False,
) -> dict[str, Any]:
    """Run minimal bootstrap files in a blank temp dir with `python -I` (zero repo PYTHONPATH)."""
    tar_p = Path(bundle_tar).resolve()
    if not tar_p.is_file():
        return {"ok": False, "reason": "bundle_tar_missing"}
    exp_sha = str(expected_bundle_sha256 or sha256_file(tar_p)).strip().lower()
    with tempfile.TemporaryDirectory(prefix="zb_empty_boot_") as td:
        td_p = Path(td)
        work_root = td_p / "work"
        work_root.mkdir(parents=True, exist_ok=True)
        # Copy ONLY the bundle + single minimal bootstrap runner into the empty dir!
        dst_tar = work_root / "code_bundle.tar.gz"
        shutil.copy2(tar_p, dst_tar)
        if bootstrap_runner_path is not None:
            src_runner = Path(bootstrap_runner_path).resolve()
        else:
            ext_tmp = td_p / "_extract_boot"
            _safe_extract_bundle(tar_p, ext_tmp)
            src_runner = ext_tmp / "code" / "research" / "round14_autonomous_agency" / "island_internet" / "d3_remote_runner.py"
        if not src_runner.is_file():
            return {"ok": False, "reason": "bootstrap_runner_missing"}
        dst_runner = work_root / "d3_remote_runner.py"
        shutil.copy2(src_runner, dst_runner)
        # Verify runner hash matches manifest bootstrap_files if bundle valid
        cmd = [
            sys.executable, "-I", "-B", "-X", "utf8", str(dst_runner),
            "--bootstrap-verify-only",
            "--work-root", str(work_root),
            "--bundle-tar", str(dst_tar),
            "--expected-bundle-sha256", exp_sha,
        ]
        if check_runtime_deps:
            cmd.append("--check-runtime-deps")
        import os as _os
        iso_env = {k: v for k, v in _os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "HOME")}
        iso_env["PYTHONNOUSERSITE"] = "1"
        pr = subprocess.run(cmd, cwd=str(work_root), env=iso_env, capture_output=True, text=True, timeout=60)
        lines = [ln for ln in (pr.stdout or "").splitlines() if "ZB02_BOOTSTRAP_VERIFY=" in ln]
        parsed = json.loads(lines[-1].split("ZB02_BOOTSTRAP_VERIFY=", 1)[1]) if lines else None
        return {
            "ok": pr.returncode == 0 and isinstance(parsed, dict) and parsed.get("ok") is True,
            "rc": int(pr.returncode),
            "result": parsed,
            "stderr_tail": (pr.stderr or "")[-400:],
        }


def verify_deploy_bundle_preflight(
    bundle_tar: str | Path,
    *,
    preserve_dir: str | Path | None = None,
    runner_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Clean-dir no-model preflight strictly from extracted bundle (tests both pre-publish paths AND empty-dir bootstrap)."""
    tar_p = Path(bundle_tar).resolve()
    pres = Path(preserve_dir).resolve() if preserve_dir else None
    try:
        with tempfile.TemporaryDirectory(prefix="zb_preflight_") as td:
            td_p = Path(td)
            ext_dir = td_p / "extracted"
            _safe_extract_bundle(tar_p, ext_dir)
            mf_p = ext_dir / "DEPLOY_MANIFEST.json"
            if not mf_p.is_file():
                out = {
                    "ok": False,
                    "preflight_reason": "missing_deploy_manifest",
                    "diagnostic_status": "not_run",
                    "transfer_status": "not_run",
                    "publish_status": "invalid_or_error",
                    "modes": {},
                }
                if pres:
                    pres.mkdir(parents=True, exist_ok=True)
                    (pres / "preflight_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                return out

            mf = json.loads(mf_p.read_text(encoding="utf-8"))
            ext_r14 = ext_dir / "code" / "research" / "round14_autonomous_agency"
            missing_ep = [ep for ep in REQUIRED_ENTRYPOINTS if not (ext_r14 / ep).is_file()]
            hash_mismatches = []
            for rel, spec in sorted((mf.get("code_files") or {}).items()):
                fp = ext_r14 / rel
                if not fp.is_file() or sha256_file(fp) != spec["sha256"]:
                    hash_mismatches.append(rel)

            # Clean zero-model fixture home strictly outside extracted code dir
            fixture_home = td_p / "empty_fixture_home"
            fixture_home.mkdir(parents=True, exist_ok=True)
            modes = {}
            for mode in ("release", "research_closeout"):
                modes[mode] = _invoke_pre_publish_in_extracted_dir(
                    ext_r14,
                    fixture_home,
                    td_p / f"stage_{mode}",
                    mode,
                    preserve_dir=pres,
                    runner_fn=runner_fn,
                )

            # Also verify empty-dir isolated bootstrap if d3_remote_runner.py is bundled!
            boot_chk = None
            runner_in_ext = ext_r14 / "island_internet" / "d3_remote_runner.py"
            if runner_in_ext.is_file() and runner_fn is None:
                boot_chk = verify_empty_dir_bootstrap_preflight(
                    tar_p,
                    expected_bundle_sha256=sha256_file(tar_p),
                    bootstrap_runner_path=runner_in_ext,
                )
            boot_ok = True if boot_chk is None else bool(boot_chk["ok"])
            all_valid = (
                not missing_ep
                and not hash_mismatches
                and boot_ok
                and all(m["publish_status"] in ("blocked_by_gate", "allowed") for m in modes.values())
            )
            # With empty zero-model fixture, BOTH modes must cleanly execute & emit a valid verdict (never invalid_or_error).
            summary = {
                "ok": all_valid,
                "missing_entrypoints": missing_ep,
                "hash_mismatches": hash_mismatches,
                "empty_dir_bootstrap": boot_chk,
                "diagnostic_status": "not_run",
                "transfer_status": "not_run",
                "publish_status": (
                    "blocked_by_gate"
                    if all(m["publish_status"] == "blocked_by_gate" for m in modes.values()) and not missing_ep and not hash_mismatches
                    else ("allowed" if all_valid else "invalid_or_error")
                ),
                "modes": modes,
            }
            if pres:
                pres.mkdir(parents=True, exist_ok=True)
                (pres / "preflight_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            return summary
    except Exception as exc:
        err_out = {
            "ok": False,
            "preflight_reason": f"bundle_preflight_exception:{type(exc).__name__}:{exc}",
            "diagnostic_status": "not_run",
            "transfer_status": "not_run",
            "publish_status": "invalid_or_error",
            "modes": {},
        }
        if pres:
            pres.mkdir(parents=True, exist_ok=True)
            (pres / "preflight_summary.json").write_text(json.dumps(err_out, ensure_ascii=False, indent=2), encoding="utf-8")
        return err_out


class RemoteVerificationGuard:
    """Safe pinned reconnect, 1-to-1 stop-gate, PID-verified cleanup, and bounded abort policy."""

    def __init__(self, *, keepalive_sec: int = 30, max_reconnect_attempts: int = 3) -> None:
        if int(keepalive_sec) < 5 or int(keepalive_sec) > 120:
            raise ValueError("keepalive_sec must be in [5, 120]")
        self.keepalive_sec = int(keepalive_sec)
        self.max_reconnect_attempts = max(1, int(max_reconnect_attempts))

    def reconnect_with_pin(
        self,
        connector_fn: Callable[..., Any],
        *,
        host_key_policy: str,
        known_hosts_present: bool,
        deadline_mono: float | None = None,
        retry_backoff_sec: float = 0.0,
    ) -> tuple[bool, Any, dict[str, Any]]:
        """Reconnect strictly with pinned host-key policy, keepalive, finite retries, and bounded deadline."""
        if host_key_policy != "RejectPolicy" or not known_hosts_present:
            return False, None, {"reason": "host_key_pin_missing_or_insecure", "attempts": 0}
        last_err = ""
        attempts = 0
        for attempt in range(1, self.max_reconnect_attempts + 1):
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                return False, None, {"reason": "max_hold_deadline_exceeded", "attempts": attempts, "last_error": last_err}
            attempts = attempt
            try:
                client = connector_fn(keepalive_sec=self.keepalive_sec, host_key_policy="RejectPolicy")
                return True, client, {"attempts": attempt, "keepalive_sec": self.keepalive_sec}
            except (ConnectionResetError, EOFError, TimeoutError, OSError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if retry_backoff_sec > 0 and attempt < self.max_reconnect_attempts:
                    wait_s = min(float(retry_backoff_sec), max(0.0, (deadline_mono - time.monotonic()) if deadline_mono is not None else float(retry_backoff_sec)))
                    if wait_s > 0:
                        time.sleep(wait_s)
        return False, None, {"reason": "reconnect_exhausted", "attempts": attempts, "last_error": last_err}

    @staticmethod
    def evaluate_stop_gate(
        *,
        expected_objects: list[str],
        upload_receipts: list[dict[str, Any]],
        remote_files: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Allow normal VM stop ONLY when expected == receipts == remote disk bytes & SHA-256 1-to-1."""
        issues: list[str] = []
        exp_list = [str(x) for x in expected_objects if str(x).strip()]
        if not exp_list:
            return {"allow_normal_stop": False, "transfer_status": "failed", "issues": ["empty_expected_objects"]}
        if len(set(exp_list)) != len(exp_list):
            issues.append("duplicate_expected_object_names")
        exp_set = set(exp_list)

        rc_map: dict[str, dict[str, Any]] = {}
        for rc in upload_receipts:
            name = str(rc.get("object") or "")
            if not name:
                issues.append("receipt_missing_object_name")
                continue
            if name in rc_map:
                issues.append(f"duplicate_upload_receipt:{name}")
                continue
            rc_map[name] = rc

        for name in sorted(exp_set):
            rc = rc_map.get(name)
            rf = remote_files.get(name)
            if rc is None:
                issues.append(f"missing_upload_receipt:{name}")
            if rf is None:
                issues.append(f"missing_remote_file:{name}")
            if rc is not None and rf is not None:
                if int(rc.get("bytes", -1)) != int(rf.get("bytes", -2)):
                    issues.append(f"byte_mismatch:{name}")
                if not str(rc.get("sha256") or "") or str(rc.get("sha256")).lower() != str(rf.get("sha256") or "").lower():
                    issues.append(f"sha256_mismatch:{name}")

        extra_receipts = sorted(set(rc_map.keys()) - exp_set)
        if extra_receipts:
            issues.append(f"unexpected_extra_receipts:{extra_receipts}")
        extra_remote = sorted(set(remote_files.keys()) - exp_set)
        if extra_remote:
            issues.append(f"unexpected_extra_remote_files:{extra_remote}")
        ok = len(issues) == 0
        return {
            "allow_normal_stop": ok,
            "transfer_status": "verified" if ok else "failed",
            "expected_count": len(exp_set),
            "receipt_count": len(rc_map),
            "remote_verified_count": len(exp_set & set(remote_files.keys())),
            "extra_remote_files": extra_remote,
            "extra_receipts": extra_receipts,
            "issues": issues,
        }

    @staticmethod
    def safe_verify_and_kill_pid(
        *,
        pid: int | None,
        expected_session_marker: str,
        read_cmdline_fn: Callable[[int], str | list[str] | dict[str, Any] | None],
        kill_fn: Callable[[int], None],
        expected_exe_basename: str = "",
        expected_uid: int | None = None,
        expected_start_ticks: int | None = None,
        require_exact_owner_metadata: bool = True,
    ) -> dict[str, Any]:
        """Verify EXACT process identity via structured argv + metadata (NO substring match, NO kill when ownership missing!)."""
        if pid is None or int(pid) <= 1:
            return {"killed": False, "reason": "invalid_pid"}
        marker = str(expected_session_marker or "").strip()
        if not marker:
            return {"killed": False, "reason": "missing_session_marker"}
        if require_exact_owner_metadata and (
            not str(expected_exe_basename or "").strip()
            or expected_uid is None
            or expected_start_ticks is None
        ):
            return {"killed": False, "reason": "missing_exact_ownership_metadata_refused_kill"}
        proc_info = read_cmdline_fn(int(pid))
        if not proc_info:
            return {"killed": False, "reason": "pid_not_present"}
        argv: list[str]
        actual_exe = ""
        actual_uid: int | None = None
        actual_ticks: int | None = None
        if isinstance(proc_info, dict):
            raw_argv = proc_info.get("argv")
            if isinstance(raw_argv, list):
                argv = [str(x) for x in raw_argv]
            elif isinstance(proc_info.get("cmdline"), str):
                try:
                    argv = shlex.split(proc_info["cmdline"])
                except ValueError:
                    return {"killed": False, "reason": "pid_cmdline_unparseable"}
            else:
                return {"killed": False, "reason": "pid_argv_missing"}
            actual_exe = Path(str(proc_info.get("exe") or "")).name if proc_info.get("exe") else ""
            if proc_info.get("uid") is not None:
                actual_uid = int(proc_info["uid"])
            if proc_info.get("start_ticks") is not None:
                actual_ticks = int(proc_info["start_ticks"])
        elif isinstance(proc_info, list):
            if require_exact_owner_metadata:
                return {"killed": False, "reason": "missing_exact_ownership_metadata_refused_kill"}
            argv = [str(x) for x in proc_info]
        elif isinstance(proc_info, str):
            if require_exact_owner_metadata:
                return {"killed": False, "reason": "missing_exact_ownership_metadata_refused_kill"}
            try:
                argv = shlex.split(proc_info)
            except ValueError:
                return {"killed": False, "reason": "pid_cmdline_unparseable"}
        else:
            return {"killed": False, "reason": "pid_info_invalid_type"}

        if not argv:
            return {"killed": False, "reason": "pid_argv_empty"}
        if expected_exe_basename:
            exe_match = (actual_exe == expected_exe_basename) if actual_exe else (Path(argv[0]).name == expected_exe_basename)
            if not exe_match:
                return {"killed": False, "reason": "pid_exe_mismatch_refused_kill"}
        if expected_uid is not None and actual_uid != int(expected_uid):
            return {"killed": False, "reason": "pid_uid_mismatch_refused_kill"}
        if expected_start_ticks is not None and actual_ticks != int(expected_start_ticks):
            return {"killed": False, "reason": "pid_start_ticks_mismatch_refused_kill"}

        # Require EXACT `--session-id <marker>` or `--session-id=<marker>` (no bare substring or echo match!).
        exact_token_match = False
        for i, tok in enumerate(argv):
            if tok == f"--session-id={marker}":
                exact_token_match = True
                break
            if tok == "--session-id" and i + 1 < len(argv) and argv[i + 1] == marker:
                exact_token_match = True
                break
        if not exact_token_match:
            return {"killed": False, "reason": "pid_identity_mismatch_refused_kill"}
        kill_fn(int(pid))
        return {"killed": True, "reason": "verified_and_signalled", "pid": int(pid)}

    @staticmethod
    def decide_shutdown_action(
        *,
        stop_gate_ok: bool,
        reconnect_ok: bool,
        elapsed_sec: float,
        max_hold_sec: float,
    ) -> dict[str, Any]:
        """Bounded resource-protection decision (never holds GPU indefinitely, never falls back locally)."""
        if stop_gate_ok:
            return {"action": "normal_stop_verified", "stop_vm": True, "fallback_to_local_relay": False}
        if not reconnect_ok or float(elapsed_sec) >= float(max_hold_sec):
            return {
                "action": "abort_and_reclaim_bounded_no_local_fallback",
                "stop_vm": True,
                "fallback_to_local_relay": False,
                "reason": "reconnect_failed" if not reconnect_ok else "max_hold_budget_exceeded",
            }
        return {"action": "reconnect_and_verify", "stop_vm": False, "fallback_to_local_relay": False}


def orchestrate_remote_diagnostic_session(
    *,
    bundle_tar: str | Path,
    preserve_dir: str | Path,
    session_marker: str,
    host_key_policy: str = "RejectPolicy",
    known_hosts_present: bool = False,
    allow_local_relay_fallback: bool = False,
    keepalive_sec: int = 30,
    max_reconnect_attempts: int = 3,
    max_hold_sec: float = 300.0,
    expected_relay_exe: str = "",
    expected_relay_uid: int | None = None,
    expected_relay_start_ticks: int | None = None,
    run_remote_session_fn: Callable[[], dict[str, Any]] | None = None,
    ssh_connector_fn: Callable[..., Any] | None = None,
    remote_stat_fn: Callable[[Any], dict[str, dict[str, Any]]] | None = None,
    remote_read_cmdline_fn: Callable[[Any, int], str | list[str] | dict[str, Any] | None] | None = None,
    remote_kill_fn: Callable[[Any, int], None] | None = None,
    stop_vm_fn: Callable[[], dict[str, Any]] | None = None,
    preflight_runner_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Production deploy orchestration entrypoint wiring preflight + RemoteVerificationGuard.

    Guarantees:
    - Large artifacts ONLY transfer directly between RAKsmart and authorized compute host (NO local fallback).
    - Requires pinned host-key (`RejectPolicy` + `known_hosts_present=True`) before any VM/session launch.
    - Clean-dir preflight runs first; bundle/packing/preflight failures are preserved on disk and block VM launch.
    - Normal VM stop requires exact 1-to-1 `expected == receipts == remote_files` (set + bytes + SHA-256).
    - Disconnects reconnect strictly with pinned identity; unverified/timeout aborts cleanly (bounded GPU reclaim).
    - Relay PID cleanup strictly checks exact structured argv/metadata identity (zero substring matching).
    """
    pres = Path(preserve_dir).resolve()
    pres.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {
        "schema": "zb02_deploy_orchestration_receipt_v2",
        "session_marker": str(session_marker or ""),
        "direct_raksmart_to_compute_only": True,
        "fallback_to_local_relay": False,
        "preflight_ok": False,
        "preflight_status": "not_run",
        "remote_run_status": "not_run",
        "real_run_succeeded": False,
        "diagnostic_status": "not_run",
        "transfer_status": "not_run",
        "publish_status": "not_run",
        "shutdown_decision": None,
        "relay_cleanup": None,
        "stop_gate": None,
        "reconnect_info": None,
        "vm_stop_called": False,
        "ok": False,
        "issues": [],
    }

    def _save_and_return() -> dict[str, Any]:
        (pres / "orchestration_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
        return receipt

    if allow_local_relay_fallback:
        receipt["issues"].append("local_relay_fallback_forbidden")
        return _save_and_return()
    if not str(session_marker or "").strip():
        receipt["issues"].append("missing_session_marker")
        return _save_and_return()
    if host_key_policy != "RejectPolicy" or not known_hosts_present:
        receipt["issues"].append("host_key_pin_missing_or_insecure")
        return _save_and_return()

    # Step 1: bundle preflight BEFORE starting any remote VM or transfer (ALWAYS persist failure summary!).
    try:
        pf = verify_deploy_bundle_preflight(bundle_tar, preserve_dir=pres, runner_fn=preflight_runner_fn)
    except Exception as exc:
        receipt["preflight_status"] = "failed"
        receipt["publish_status"] = "invalid_or_error"
        err_msg = f"bundle_preflight_exception:{type(exc).__name__}:{exc}"
        receipt["issues"].append(err_msg)
        (pres / "preflight_summary.json").write_text(
            json.dumps({"ok": False, "preflight_reason": err_msg, "diagnostic_status": "not_run", "transfer_status": "not_run", "publish_status": "invalid_or_error"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return _save_and_return()
    receipt["preflight_ok"] = bool(pf.get("ok"))
    receipt["preflight_status"] = "passed" if pf.get("ok") else "failed"
    receipt["publish_status"] = str(pf.get("publish_status") or "invalid_or_error")
    if not pf.get("ok"):
        receipt["issues"].append("bundle_preflight_failed_artifacts_preserved")
        return _save_and_return()

    # Separate offline preflight-only check from real remote execution (NEVER report real run success without drivers!).
    if run_remote_session_fn is None or ssh_connector_fn is None or remote_stat_fn is None:
        receipt["remote_run_status"] = "not_run_no_driver"
        receipt["real_run_succeeded"] = False
        receipt["issues"].append("offline_check_only_no_remote_driver_attached")
        receipt["ok"] = True
        return _save_and_return()

    guard = RemoteVerificationGuard(keepalive_sec=keepalive_sec, max_reconnect_attempts=max_reconnect_attempts)
    t_start = time.monotonic()
    deadline_mono = t_start + max(0.0, float(max_hold_sec))
    sess_res: dict[str, Any] = {}
    try:
        sess_res = run_remote_session_fn() or {}
        receipt["diagnostic_status"] = str(sess_res.get("diagnostic_status") or ("ok" if sess_res.get("diagnostic_ok") else "failed"))
        receipt["remote_run_status"] = "ok" if receipt["diagnostic_status"] == "ok" else "failed"
    except Exception as exc:
        receipt["diagnostic_status"] = "failed"
        receipt["remote_run_status"] = "failed"
        receipt["issues"].append(f"remote_session_exception:{type(exc).__name__}:{exc}")

    # Step 2: pinned finite reconnect + stat + stop-gate re-verification loop bounded strictly by `max_hold_sec`!
    # NEVER leave an unhandled `reconnect_and_verify` decision with a live VM!
    rec_ok = False
    ssh_cli = None
    rec_attempts = 0
    verify_attempts = 0
    last_stat_err = ""
    last_gate_issues: list[str] = []
    stop_gate_ok = False
    max_tries = max(1, int(max_reconnect_attempts))
    for retry_i in range(1, max_tries + 1):
        if time.monotonic() >= deadline_mono:
            last_stat_err = last_stat_err or "max_hold_deadline_exceeded"
            break
        ok_c, cli_c, r_info = guard.reconnect_with_pin(
            ssh_connector_fn,
            host_key_policy=host_key_policy,
            known_hosts_present=known_hosts_present,
            deadline_mono=deadline_mono,
            retry_backoff_sec=0.0,
        )
        rec_attempts += int(r_info.get("attempts", 0))
        receipt["reconnect_info"] = {**r_info, "total_attempts": rec_attempts}
        if not ok_c or cli_c is None:
            rec_ok = False
            last_stat_err = str(r_info.get("reason") or "reconnect_failed")
            break
        rec_ok = True
        ssh_cli = cli_c
        verify_attempts += 1
        try:
            remote_files = remote_stat_fn(ssh_cli)
            sg = guard.evaluate_stop_gate(
                expected_objects=list(sess_res.get("expected_objects") or []),
                upload_receipts=list(sess_res.get("upload_receipts") or []),
                remote_files=remote_files,
            )
            sg["verify_attempt"] = verify_attempts
            receipt["stop_gate"] = sg
            receipt["transfer_status"] = str(sg["transfer_status"])
            stop_gate_ok = bool(sg["allow_normal_stop"])
            if stop_gate_ok:
                last_gate_issues = []
                last_stat_err = ""
                break
            last_gate_issues = list(sg.get("issues") or [])
            # Bounded re-verify on mismatch (e.g. delayed remote disk flush); break when retries or budget exhausted!
            if retry_i >= max_tries or time.monotonic() >= deadline_mono:
                break
        except (ConnectionResetError, EOFError, TimeoutError, OSError) as exc:
            rec_ok = False
            last_stat_err = f"remote_stat_transient:{type(exc).__name__}:{exc}"
            if retry_i >= max_tries:
                break
        except Exception as exc:
            receipt["transfer_status"] = "failed"
            last_stat_err = f"remote_stat_exception:{type(exc).__name__}:{exc}"
            break

    if last_gate_issues:
        receipt["issues"].extend(last_gate_issues)
    if last_stat_err:
        receipt["transfer_status"] = "failed"
        receipt["issues"].append(last_stat_err)
    receipt["stop_gate_verify_attempts"] = verify_attempts

    # Step 3: exact ownership-verified PID cleanup (refuses signalling when exe/uid/start_ticks/flag missing!)
    if rec_ok and ssh_cli is not None:
        relay_pid = sess_res.get("relay_pid")
        if relay_pid is not None and remote_read_cmdline_fn is not None and remote_kill_fn is not None:
            receipt["relay_cleanup"] = guard.safe_verify_and_kill_pid(
                pid=int(relay_pid),
                expected_session_marker=session_marker,
                read_cmdline_fn=lambda p: remote_read_cmdline_fn(ssh_cli, p),
                kill_fn=lambda p: remote_kill_fn(ssh_cli, p),
                expected_exe_basename=expected_relay_exe,
                expected_uid=expected_relay_uid,
                expected_start_ticks=expected_relay_start_ticks,
                require_exact_owner_metadata=True,
            )

    # Step 4: bounded shutdown decision — retries are ALREADY exhausted here, so if `stop_gate_ok` is still False,
    # NEVER return unhandled `reconnect_and_verify` with `stop_vm=False`! Always reclaim bounded with zero local fallback.
    elapsed = float(sess_res.get("elapsed_sec", time.monotonic() - t_start))
    dec = guard.decide_shutdown_action(
        stop_gate_ok=stop_gate_ok,
        reconnect_ok=(rec_ok and stop_gate_ok),
        elapsed_sec=elapsed,
        max_hold_sec=max_hold_sec,
    )
    if not stop_gate_ok and dec.get("reason") == "reconnect_failed" and rec_ok:
        dec["reason"] = "stop_gate_verify_exhausted_bounded_reclaim"
    receipt["shutdown_decision"] = dec
    if dec["stop_vm"] and stop_vm_fn is not None:
        vm_res = stop_vm_fn()
        receipt["vm_stop_called"] = True
        receipt["vm_stop_result"] = vm_res
    receipt["real_run_succeeded"] = bool(stop_gate_ok and receipt["diagnostic_status"] == "ok" and not receipt["issues"])
    receipt["ok"] = bool(receipt["real_run_succeeded"])
    return _save_and_return()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ZeroBot-02 deploy bundle & clean-dir preflight controller")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build")
    pb.add_argument("--out-tar", required=True)
    pb.add_argument("--out-manifest", required=True)
    pb.add_argument("--payload-dir", default=None)
    pp = sub.add_parser("preflight")
    pp.add_argument("--bundle", required=True)
    pp.add_argument("--preserve-dir", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        res = build_deploy_bundle(out_tar=args.out_tar, out_manifest=args.out_manifest, payload_dir=args.payload_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "preflight":
        res = verify_deploy_bundle_preflight(args.bundle, preserve_dir=args.preserve_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 2
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
