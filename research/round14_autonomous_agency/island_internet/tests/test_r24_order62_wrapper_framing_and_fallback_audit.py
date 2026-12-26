"""Order 62 offline regression suite: wrapper framing under separated Jupyter stdout/fd1,
safe pre-cleanup diagnostic persistence, summary-missing fallback remote-disk audit,
strict layer-by-layer rc & timing reconciliation, and zero raw-prose/secret leakage.

All external seams (Colab VM, SSH, network) are local temp dirs + 127.0.0.1:0 mTLS loopback.
Zero real configs, zero credentials, zero SSH, zero network, zero VMs.
"""
from __future__ import annotations

import datetime
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14 = PKG.parent
for _p in (str(PKG), str(R14), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from d3_attended_entry import run_d3_attended_pipeline, write_d3_control_command
from d3_driver_contract import load_driver_adapter, reconcile_tech_control_probe_evidence, sha256_file
from deploy_control import build_deploy_bundle
import test_r18_order54_d3_attended_drill as t18

PRIVATE_ADAPTER_DIR_ENV = "ZB02_TEST_ADAPTER_DIR"


def _make_mtls_certs(tls_dir: Path) -> dict[str, str]:
    from cryptography import x509
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    tls_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

    def _gen(cn: str, eku: Any, is_srv: bool) -> tuple[bytes, bytes, str]:
        k = ec.generate_private_key(ec.SECP256R1(), default_backend())
        sub = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
        b = (
            x509.CertificateBuilder()
            .subject_name(sub).issuer_name(sub).public_key(k.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=2))
            .not_valid_after(now + datetime.timedelta(hours=1))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([eku]), critical=False)
        )
        if is_srv:
            b = b.add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        c = b.sign(k, hashes.SHA256(), default_backend())
        cp = c.public_bytes(serialization.Encoding.PEM)
        kp = k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        return cp, kp, hashlib.sha256(c.public_bytes(serialization.Encoding.DER)).hexdigest()

    sc, sk, ss = _gen("zb62-srv", ExtendedKeyUsageOID.SERVER_AUTH, True)
    cc, ck, cs = _gen("zb62-cli", ExtendedKeyUsageOID.CLIENT_AUTH, False)
    (tls_dir / "srv.crt").write_bytes(sc)
    (tls_dir / "srv.key").write_bytes(sk)
    (tls_dir / "client.crt").write_bytes(cc)
    (tls_dir / "client.key").write_bytes(ck)
    return {
        "server_cert_pem": sc.decode("ascii"),
        "server_cert_sha256": ss,
        "client_cert_pem": cc.decode("ascii"),
        "client_cert_sha256": cs,
    }


def _exec_wrapper_like_jupyter(
    wrapper_path: Path,
    *,
    work_root: Path,
    iso_env: dict[str, str],
    out_fh: Any,
    err_fh: Any,
    forced_cli_rc: int = 0,
    drop_outer_stdout: bool = False,
    stdout_mutator: Any = None,
) -> subprocess.Popen:
    """Run `wrapper.py` in isolated Python with `sys.stdout` captured separately from child OS fd 1,
    mirroring `colab_cli 0.7.5` `exec_command` (IOPub capture + exit code 0 even on SystemExit)."""
    harness = (
        "import io, os, pathlib, sys\n"
        f"os.chdir({str(work_root)!r})\n"
        "dn = open(os.devnull, 'wb')\n"
        "os.dup2(dn.fileno(), 1)\n"
        "dn.close()\n"
        "cap_o, cap_e = io.StringIO(), io.StringIO()\n"
        "sys.stdout, sys.stderr = cap_o, cap_e\n"
        f"wp = pathlib.Path({str(wrapper_path)!r})\n"
        "src = wp.read_text(encoding='ascii')\n"
        "ns = {'__name__': '__main__', '__file__': str(wp)}\n"
        "try:\n"
        "    exec(compile(src, str(wp), 'exec'), ns)\n"
        "except SystemExit as exc:\n"
        "    cap_e.write(f'SystemExit: {exc.code}\\n')\n"
        f"raw_o = cap_o.getvalue()\n"
        f"raw_e = cap_e.getvalue()\n"
        f"open({str(out_fh.name)!r}, 'wb').write(raw_o.encode('utf-8'))\n"
        f"open({str(err_fh.name)!r}, 'wb').write(raw_e.encode('utf-8'))\n"
        f"raise SystemExit({int(forced_cli_rc)})\n"
    )
    if drop_outer_stdout or stdout_mutator is not None:
        raw_o_p = Path(str(out_fh.name) + ".tmpcap")
        harness = harness.replace(
            f"open({str(out_fh.name)!r}, 'wb').write(raw_o.encode('utf-8'))",
            f"open({str(raw_o_p)!r}, 'wb').write(raw_o.encode('utf-8'))",
        )
        # Run synchronously inside a tiny thread-like wrapper subprocess? Better: run harness then post-process then exit!
        post_code = (
            f"import pathlib, subprocess, sys\n"
            f"pr = subprocess.run([sys.executable, '-I', '-B', '-u', '-X', 'utf8', '-c', {harness!r}])\n"
            f"rp = pathlib.Path({str(raw_o_p)!r})\n"
            f"txt = rp.read_text(encoding='utf-8') if rp.is_file() else ''\n"
            f"rp.unlink(missing_ok=True)\n"
        )
        if drop_outer_stdout:
            post_code += "txt = ''\n"
        elif stdout_mutator == "drop_frame_0":
            post_code += "txt = '\\n'.join(ln for ln in txt.splitlines() if not ln.startswith('ZB02_D3_WRAP_FRAME=0/')) + '\\n'\n"
        elif stdout_mutator == "drop_end":
            post_code += "txt = '\\n'.join(ln for ln in txt.splitlines() if not ln.startswith('ZB02_D3_WRAP_END=')) + '\\n'\n"
        elif stdout_mutator == "corrupt_frame_0":
            post_code += (
                "out = []\n"
                "for ln in txt.splitlines():\n"
                "    if ln.startswith('ZB02_D3_WRAP_FRAME=0/'):\n"
                "        p, c = ln.split(':', 1)\n"
                "        c = ('A' if not c.startswith('A') else 'B') + c[1:]\n"
                "        ln = p + ':' + c\n"
                "    out.append(ln)\n"
                "txt = '\\n'.join(out) + '\\n'\n"
            )
        post_code += (
            f"open({str(out_fh.name)!r}, 'wb').write(txt.encode('utf-8'))\n"
            f"raise SystemExit(pr.returncode)\n"
        )
        return subprocess.Popen([sys.executable, "-I", "-B", "-u", "-X", "utf8", "-c", post_code], cwd=str(work_root), env=iso_env)
    return subprocess.Popen([sys.executable, "-I", "-B", "-u", "-X", "utf8", "-c", harness], cwd=str(work_root), env=iso_env)


class _LoopbackRelayWithAudit:
    """Loopback mTLS server sharing sibling `<sid>_ctrl/` AND writing `<sid>_audit.jsonl`."""

    def __init__(self, *, tls_dir: Path, certs: dict[str, str], stage_dir: Path, session_marker: str, extra_file: str | None = None, drop_put: bool = False) -> None:
        self.certs = certs
        self.session_marker = session_marker
        self.tmp_artifacts = stage_dir / "tmp_artifacts"
        self.art_dir = self.tmp_artifacts / session_marker
        self.ctrl_dir = self.tmp_artifacts / f"{session_marker}_ctrl"
        self.audit_p = self.tmp_artifacts / f"{session_marker}_audit.jsonl"
        self.art_dir.mkdir(parents=True, exist_ok=True)
        self.ctrl_dir.mkdir(parents=True, exist_ok=True)
        if extra_file:
            (self.art_dir / extra_file).write_bytes(b"extra")
        self.drop_put = drop_put
        self.reads_completed = 0
        self.total_written = 0
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        self.ctx.verify_mode = ssl.CERT_REQUIRED
        self.ctx.load_cert_chain(str(tls_dir / "srv.crt"), str(tls_dir / "srv.key"))
        self.ctx.load_verify_locations(cadata=certs["client_cert_pem"])
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = int(self.sock.getsockname()[1])
        self.sock.listen(16)
        self.sock.settimeout(0.2)
        self._th = threading.Thread(target=self._serve, daemon=True)
        self._audit("relay_started", reads_completed=0)

    def _audit(self, event: str, **kw: Any) -> None:
        rec = {"utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "event": event}
        rec.update(kw)
        with self.lock:
            with self.audit_p.open("a", encoding="utf-8") as af:
                af.write(json.dumps(rec, ensure_ascii=True) + "\n")

    def start(self) -> None:
        self._th.start()

    def stop(self) -> None:
        self._audit("relay_stopped", reads_completed=self.reads_completed, total_written=self.total_written, auth_rejects=0, http_rejects=0)
        self.stop_ev.set()
        try:
            self.sock.close()
        except OSError:
            pass
        self._th.join(timeout=3.0)

    def _serve(self) -> None:
        while not self.stop_ev.is_set():
            try:
                cs, _ = self.sock.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._handle, args=(cs,), daemon=True).start()

    def _send(self, ss: ssl.SSLSocket, code: int, reason: str, obj: dict[str, Any]) -> None:
        b = json.dumps(obj, ensure_ascii=True).encode("utf-8")
        ss.sendall(f"HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {len(b)}\r\nConnection: close\r\n\r\n".encode("ascii") + b)

    def _handle(self, raw_s: socket.socket) -> None:
        ss = None
        try:
            raw_s.settimeout(5.0)
            ss = self.ctx.wrap_socket(raw_s, server_side=True)
            der = ss.getpeercert(binary_form=True)
            if not der or hashlib.sha256(der).hexdigest() != self.certs["client_cert_sha256"]:
                return
            buf = b""
            while b"\r\n\r\n" not in buf:
                ch = ss.recv(4096)
                if not ch:
                    return
                buf += ch
            head_raw, rest = buf.split(b"\r\n\r\n", 1)
            lines = head_raw.decode("iso-8859-1").split("\r\n")
            method, target, _ver = lines[0].split(" ")
            hdrs = {k.strip().lower(): v.strip() for k, v in (ln.split(":", 1) for ln in lines[1:] if ":" in ln)}
            if target == "/ctrl/state" and method == "GET":
                out_c: dict[str, Any] = {"session_tag": self.session_marker, "seq": 0, "action": "none"}
                cp = self.ctrl_dir / ".ctrl_cmd.json"
                if cp.is_file():
                    raw_c = json.loads(cp.read_text(encoding="utf-8"))
                    if isinstance(raw_c, dict) and str(raw_c.get("session_marker") or raw_c.get("session_tag") or "") == self.session_marker:
                        out_c = raw_c
                self._send(ss, 200, "OK", out_c)
                return
            if target == "/ctrl/ack" and method == "PUT":
                clen = int(hdrs["content-length"])
                body = rest[:clen]
                while len(body) < clen:
                    body += ss.recv(min(4096, clen - len(body)))
                ack = json.loads(body.decode("utf-8"))
                with self.lock:
                    with (self.ctrl_dir / ".ctrl_acks.jsonl").open("a", encoding="utf-8") as af:
                        af.write(json.dumps(ack, ensure_ascii=True) + "\n")
                    tmp_a = self.ctrl_dir / ".ctrl_ack.tmp"
                    tmp_a.write_text(json.dumps(ack, ensure_ascii=True), encoding="utf-8")
                    os.replace(tmp_a, self.ctrl_dir / ".ctrl_ack.json")
                self._audit("ctrl_ack", session_tag=ack.get("session_tag"), stage=ack.get("stage"), seq=ack.get("seq"), command_id=ack.get("command_id"), action=ack.get("action"))
                self._send(ss, 200, "OK", {"ok": True})
                return
            if target == "/obj/tech_control_probe.json" and method == "PUT":
                clen = int(hdrs["content-length"])
                body = rest[:clen]
                while len(body) < clen:
                    body += ss.recv(min(4096, clen - len(body)))
                sha = hashlib.sha256(body).hexdigest()
                if not self.drop_put:
                    (self.art_dir / "tech_control_probe.json").write_bytes(body)
                    self.total_written += len(body)
                    self._audit("put_completed", object="tech_control_probe.json", bytes=len(body), sha256=sha)
                self._send(ss, 201, "Created", {"ok": True, "object": "tech_control_probe.json", "bytes": len(body), "sha256": sha})
                return
            if target.startswith("/obj/") and method == "GET":
                self.reads_completed += 1
                self._send(ss, 403, "Forbidden", {"ok": False})
                return
            self._send(ss, 403, "Forbidden", {"ok": False})
        except Exception:
            pass
        finally:
            if ss is not None:
                try:
                    ss.close()
                except OSError:
                    pass
            try:
                raw_s.close()
            except OSError:
                pass


class _JupyterSimAdapterShim:
    def __init__(self, *, real_drv: Any, stage_dir: Path, work_root: Path, tls_dir: Path, certs: dict[str, str], relay: _LoopbackRelayWithAudit, drop_outer_stdout: bool = False, stdout_mutator: Any = None, forced_cli_rc: int = 0) -> None:
        self.real = real_drv
        self.stage_dir = stage_dir
        self.work_root = work_root
        self.tls_dir = tls_dir
        self.certs = certs
        self.relay = relay
        self.drop_outer_stdout = drop_outer_stdout
        self.stdout_mutator = stdout_mutator
        self.forced_cli_rc = forced_cli_rc
        self.events: list[str] = []
        self.active_vms: list[str] = []
        self.usage_calls = 0
        self.vm_stop_calls = 0
        self.killed_pids: list[int] = []
        self.last_sid = ""

        def _shim_push(ssh_cli: Any, sm: str, cmd_obj: dict[str, Any]) -> bool:
            cdir = self.stage_dir / "tmp_artifacts" / f"{sm}_ctrl"
            cdir.mkdir(parents=True, exist_ok=True)
            tmp_p = cdir / ".ctrl_cmd.tmp"
            tmp_p.write_text(json.dumps(cmd_obj), encoding="utf-8")
            os.replace(tmp_p, cdir / ".ctrl_cmd.json")
            return True

        def _shim_read_acks(ssh_cli: Any, sm: str) -> dict[str, Any]:
            cdir = self.stage_dir / "tmp_artifacts" / f"{sm}_ctrl"
            hist: list[dict[str, Any]] = []
            last_a = None
            with self.relay.lock:
                lp = cdir / ".ctrl_acks.jsonl"
                if lp.is_file():
                    for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                        if ln.strip():
                            hist.append(json.loads(ln))
                ap = cdir / ".ctrl_ack.json"
                if ap.is_file():
                    last_a = json.loads(ap.read_text(encoding="utf-8", errors="replace"))
            return {"ack_history": hist, "last_ack": last_a}

        self.real._push_ctrl_cmd_over_ssh = _shim_push
        self.real._read_ctrl_acks_over_ssh = _shim_read_acks

    def describe_driver(self) -> dict[str, Any]:
        d = dict(self.real.describe_driver())
        d["is_simulated_io"] = True
        d["real_external_capable"] = False
        return d

    def validate_runtime_config(self, plan: dict[str, Any]) -> dict[str, Any]:
        return self.real.validate_runtime_config(plan)

    def connect_ssh_pinned(self, *, keepalive_sec: int, host_key_policy: str, known_hosts_path: str) -> Any:
        obj = mock.MagicMock()
        obj._zb02_srv_host = "127.0.0.1"
        return obj

    def check_remote_stage_and_direct_ready(self, ssh_client: Any, plan: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "direct_transfer_ready": True, "tech_control_probe": True, "stage_is_symlink": False, "lora_is_symlink": False, "tmp_artifacts_is_symlink": False, "free_bytes": 50 * 1024**3, "target_size_ok": True, "issues": []}

    def snapshot_compute_usage(self) -> dict[str, Any]:
        self.usage_calls += 1
        return {"active_sessions": list(self.active_vms), "active_assignments": len(self.active_vms), "usage_rate_per_hr": 0.0, "balance_units": 100.0 if self.usage_calls == 1 else 99.99}

    def allocate_single_owned_vm(self, plan: dict[str, Any], session_marker: str) -> dict[str, Any]:
        self.last_sid = session_marker
        vid = f"sim_vm_{session_marker}"
        self.active_vms.append(vid)
        return {"vm_session_id": vid, "owner_marker": session_marker, "allocated_by_this_run": True, "allocated_utc": "2026-12-26T00:00:00Z", "pre_balance_units": 100.0}

    def exchange_public_cert_pin(self, vm_info: dict[str, Any], session_marker: str) -> dict[str, Any]:
        return {"client_cert_pem": self.certs["client_cert_pem"], "client_cert_sha256": self.certs["client_cert_sha256"]}

    def start_ephemeral_relay(self, ssh_client: Any, plan: dict[str, Any], vm_cert_info: dict[str, Any], session_marker: str) -> dict[str, Any]:
        return {
            "ok": True, "relay_pid": 8801, "relay_exe": "python3", "relay_uid": 65534, "relay_start_ticks": 65432,
            "relay_argv": ["python3", "-B", "relay.py", "--daemon", "--session-id", session_marker],
            "priv_proof": {"uid_res": [65534, 65534, 65534]},
            "server_cert_pem": self.certs["server_cert_pem"], "server_cert_sha256": self.certs["server_cert_sha256"],
            "relay_endpoint_ref": {"host": "127.0.0.1", "port": self.relay.port},
        }

    def run_remote_compute(self, vm_info: dict[str, Any], relay_info: dict[str, Any], plan: dict[str, Any], control_callback=None) -> dict[str, Any]:
        real_run = subprocess.run
        real_popen = subprocess.Popen
        iso_env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "HOME")}
        iso_env["PYTHONNOUSERSITE"] = "1"

        def _fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
            if len(cmd) >= 2 and cmd[1] == "exec":
                self.work_root.mkdir(parents=True, exist_ok=True)
                self.tls_dir.mkdir(parents=True, exist_ok=True)
                return subprocess.CompletedProcess(cmd, 0, stdout="ZB02_DIRS_OK\n", stderr="")
            if len(cmd) >= 2 and cmd[1] == "upload":
                dst = Path(cmd[5])
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(cmd[4]), dst)
                return subprocess.CompletedProcess(cmd, 0, stdout="UPLOAD_OK\n", stderr="")
            return real_run(cmd, **kw)

        def _fake_popen(cmd: list[str], stdout=None, stderr=None, **kw: Any) -> subprocess.Popen:
            if len(cmd) >= 2 and cmd[1] == "exec" and "-f" in cmd:
                wf = Path(cmd[cmd.index("-f") + 1])
                # Verify wrapper source is strictly pure ASCII (colab 0.7.5 locale-encoding open() safety!)
                assert wf.read_bytes().decode("ascii")
                return _exec_wrapper_like_jupyter(
                    wf, work_root=self.work_root, iso_env=iso_env,
                    out_fh=stdout, err_fh=stderr,
                    forced_cli_rc=self.forced_cli_rc,
                    drop_outer_stdout=self.drop_outer_stdout,
                    stdout_mutator=self.stdout_mutator,
                )
            return real_popen(cmd, stdout=stdout, stderr=stderr, **kw)

        with mock.patch("subprocess.run", side_effect=_fake_run), mock.patch("subprocess.Popen", side_effect=_fake_popen):
            return self.real.run_remote_compute(vm_info, relay_info, plan, control_callback=control_callback)

    def stat_remote_artifacts(self, ssh_client: Any, plan: dict[str, Any], session_marker: str) -> dict[str, dict[str, Any]]:
        self.events.append("remote_stat")
        sdir = self.stage_dir / "tmp_artifacts" / session_marker
        return {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(sdir.iterdir()) if p.is_file() and not p.is_symlink()} if sdir.is_dir() else {}

    def read_remote_audit_summary(self, ssh_client: Any, plan: dict[str, Any], session_marker: str) -> dict[str, Any]:
        self.events.append("remote_audit")
        ap = self.stage_dir / "tmp_artifacts" / f"{session_marker}_audit.jsonl"
        out: dict[str, Any] = {"exists": False, "reads_completed": None, "total_written": None, "auth_rejects": None, "http_rejects": None, "relay_started": False, "relay_stopped": False, "put_completed": {}}
        if ap.is_file():
            out["exists"] = True
            for ln in ap.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                ev = json.loads(ln)
                if ev.get("event") == "relay_started":
                    out["relay_started"] = True
                elif ev.get("event") == "put_completed":
                    out["put_completed"][ev["object"]] = {"bytes": ev["bytes"], "sha256": ev["sha256"], "utc": ev.get("utc", "")}
                elif ev.get("event") == "relay_stopped":
                    out["relay_stopped"] = True
                    out["reads_completed"] = ev.get("reads_completed")
                    out["total_written"] = ev.get("total_written")
                    out["auth_rejects"] = ev.get("auth_rejects")
                    out["http_rejects"] = ev.get("http_rejects")
        return out

    def read_remote_proc_identity(self, ssh_client: Any, pid: int) -> dict[str, Any] | None:
        self.events.append("read_proc")
        return {"argv": ["python3", "-B", "relay.py", "--daemon", "--session-id", self.last_sid], "exe": "python3", "uid": 65534, "start_ticks": 65432}

    def signal_remote_pid(self, ssh_client: Any, pid: int) -> None:
        self.events.append("signal_pid")
        self.killed_pids.append(int(pid))

    def stop_owned_vm(self, vm_info: dict[str, Any], session_marker: str) -> dict[str, Any]:
        self.events.append("vm_stop")
        self.vm_stop_calls += 1
        self.active_vms = []
        return {"stop_called": True, "rc": 0, "vm_session_id": vm_info["vm_session_id"]}

    def close_ssh(self, ssh_client: Any) -> None:
        return None


def _emit_cli_control(preserve_dir: Path, session_marker: str, action: str) -> dict[str, Any]:
    pr = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(PKG / "d3_attended_entry.py"), "control", "--preserve-dir", str(preserve_dir), "--session-marker", session_marker, "--action", action, "--ttl-sec", "60"],
        capture_output=True, text=True, check=True,
    )
    return json.loads(pr.stdout)


class TestOrder62WrapperFramingAndFallbackAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="zb62_cls_")
        cls.base = Path(cls._td.name)
        cls.bundle_tar = cls.base / "order62_bundle.tar.gz"
        cls.bundle_mf = cls.base / "order62_manifest.json"
        cls.bundle_sha = build_deploy_bundle(out_tar=cls.bundle_tar, out_manifest=cls.bundle_mf)["tar_sha256"]
        cls.kh = cls.base / "mock_kh"
        cls.kh.write_text("mock_pin\n", encoding="utf-8")
        cls.pa_dir = os.environ.get(PRIVATE_ADAPTER_DIR_ENV, "").strip()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _load_real_driver(self, case_dir: Path, work_root: Path, tls_dir: Path, stage_dir: Path) -> tuple[Any, Any]:
        self.assertTrue(self.pa_dir and Path(self.pa_dir).is_dir(), f"{PRIVATE_ADAPTER_DIR_ENV} must point to private adapter dir")
        ap = Path(self.pa_dir) / "raksmart_d3_adapter.py"
        cfg_p = case_dir / "tech_probe_cfg.json"
        cfg_p.write_text(json.dumps({
            "env_txt_path": str(self.kh),
            "mirror_module_root": str(case_dir),
            "stage_dir": str(stage_dir),
            "colab_bin": "colab_mock",
            "remote_work_root": str(work_root),
            "remote_tls_dir": str(tls_dir),
        }), encoding="utf-8")
        drv, _prov = load_driver_adapter(ap, expected_sha256=sha256_file(ap), factory_kwargs={"private_config_path": str(cfg_p)})
        return drv, ap

    def _run_case_stop_e2e(self, name: str, **shim_kw: Any) -> dict[str, Any]:
        d = self.base / name
        wr, tls_d, st_d, pres = d / "vm_work", d / "tls", d / "stage", d / "pres"
        sid = f"o62_{name[:20]}"
        certs = _make_mtls_certs(tls_d)
        relay = _LoopbackRelayWithAudit(
            tls_dir=tls_d, certs=certs, stage_dir=st_d, session_marker=sid,
            extra_file=shim_kw.pop("extra_file", None), drop_put=shim_kw.pop("drop_put", False),
        )
        relay.start()
        try:
            real_drv, _ = self._load_real_driver(d, wr, tls_d, st_d)
            shim = _JupyterSimAdapterShim(real_drv=real_drv, stage_dir=st_d, work_root=wr, tls_dir=tls_d, certs=certs, relay=relay, **shim_kw)

            def _op_stop() -> None:
                t0 = time.monotonic()
                while time.monotonic() - t0 < 8.0:
                    sp = pres / "d3_control_status.json"
                    if sp.is_file():
                        try:
                            so = json.loads(sp.read_text(encoding="utf-8"))
                        except Exception:
                            so = None
                        if isinstance(so, dict) and so.get("remote_running_ack_utc"):
                            _emit_cli_control(pres, sid, "stop")
                            return
                    time.sleep(0.05)

            th = threading.Thread(target=_op_stop, daemon=True)
            th.start()
            res = run_d3_attended_pipeline(
                mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
                preserve_dir=pres, session_marker=sid, known_hosts_path=self.kh, driver=shim,
                tech_probe_max_wait_sec=10.0, expected_control_action="stop",
                extra_plan={"ctrl_poll_interval_sec": 0.05, "final_ack_drain_timeout_sec": 2.0},
            )
            th.join(timeout=3.0)
            return {"res": res, "pres": pres, "relay": relay, "shim": shim, "sid": sid, "stage_dir": st_d}
        finally:
            relay.stop()

    def test_01_jupyter_separated_fd1_legal_stop_passes_9_of_9(self) -> None:
        c = self._run_case_stop_e2e("sep_fd1_ok")
        res, pres, shim, st_d, sid = c["res"], c["pres"], c["shim"], c["stage_dir"], c["sid"]
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["status_bucket"], "tech_control_probe_verified_sim")
        self.assertEqual(f"{res['tech_probe_reconciliation']['checks_passed']}/{res['tech_probe_reconciliation']['checks_total']}", "9/9")
        diag = json.loads((pres / "colab_exec_diag.json").read_text(encoding="utf-8"))
        self.assertEqual(diag["frame_parse_status"], "ok")
        self.assertEqual(diag["child_rc"], 0)
        self.assertEqual(diag["wrapper_rc"], 0)
        self.assertEqual(diag["colab_cli_rc"], 0)
        self.assertTrue(diag["rc_consistency_ok"])
        self.assertFalse(diag["raw_content_persisted"])
        self.assertGreaterEqual(int(diag["frame_count"]), 2)  # Multi-chunk framing verified!
        self.assertEqual(res["reclaim_status"], "verified_reclaimed")
        self.assertEqual(shim.vm_stop_calls, 1)
        self.assertLess(shim.events.index("remote_stat"), shim.events.index("vm_stop"))
        # Uploaded pre-upload report explicitly avoids self-certifying empty expected_objects/upload_receipts!
        up_json = json.loads((st_d / "tmp_artifacts" / sid / "tech_control_probe.json").read_text(encoding="utf-8"))
        self.assertEqual(up_json["report_stage"], "pre_upload_self_report")
        self.assertTrue(up_json["outer_receipt_required_for_bytes_and_sha256"])
        self.assertNotIn("expected_objects", up_json)
        self.assertNotIn("upload_receipts", up_json)
        self.assertIsNotNone(res["remote_audit_summary"])
        self.assertIn("tech_control_probe.json", res["remote_audit_summary"]["put_completed"])

    def test_02_order61_missing_summary_runs_fallback_audit_and_preserves_windows_evidence(self) -> None:
        # Case A: Object landed on remote disk + audit matches -> verified_remote_disk_without_summary, STILL ok=False!
        c = self._run_case_stop_e2e("miss_sum_ok_disk", drop_outer_stdout=True)
        res, pres, shim = c["res"], c["pres"], c["shim"]
        self.assertFalse(res["ok"])
        self.assertEqual(res["status_bucket"], "tech_control_probe_failed")
        self.assertEqual(res["transfer_status"], "verified_remote_disk_without_summary")
        self.assertTrue(res["remote_disk_fallback_audit"]["object_present"])
        self.assertTrue(res["remote_disk_fallback_audit"]["audit_put_matches_disk"])
        self.assertEqual(res["reclaim_status"], "verified_reclaimed")
        self.assertEqual(shim.vm_stop_calls, 1)
        self.assertIn("remote_stat", shim.events)
        self.assertLess(shim.events.index("remote_stat"), shim.events.index("vm_stop"))
        # Missing summary keeps side-effect flags verbatim None and does NOT forge remote events!
        self.assertIsNone(res["weights_fetched"])
        self.assertEqual(res["control_receipt"]["events"], [])
        wo = res["control_receipt"]["windows_observed"]
        self.assertFalse(wo["remote_summary_received"])
        self.assertTrue(wo["final_ack_terminal_seen"])
        self.assertIsNotNone(wo["response_roundtrip_ms"])
        self.assertGreaterEqual(len(wo["relay_acks_observed"]), 3)
        diag = json.loads((pres / "colab_exec_diag.json").read_text(encoding="utf-8"))
        self.assertEqual(diag["frame_parse_status"], "missing_wrap_meta")
        self.assertEqual(diag["colab_cli_rc"], 0)
        self.assertFalse(diag["rc_consistency_ok"])

        # Case B: Missing summary AND remote object missing -> honest missing status!
        c_m = self._run_case_stop_e2e("miss_sum_no_disk", drop_outer_stdout=True, drop_put=True)
        self.assertFalse(c_m["res"]["ok"])
        self.assertEqual(c_m["res"]["transfer_status"], "missing_on_remote_disk_without_summary")
        self.assertEqual(c_m["res"]["reclaim_status"], "verified_reclaimed")

        # Case C: Missing summary AND unexpected extra file -> honest mismatch status!
        c_x = self._run_case_stop_e2e("miss_sum_extra", drop_outer_stdout=True, extra_file="stray.bin")
        self.assertFalse(c_x["res"]["ok"])
        self.assertEqual(c_x["res"]["transfer_status"], "failed_remote_disk_mismatch_without_summary")
        self.assertEqual(c_x["res"]["remote_disk_fallback_audit"]["extra_files"], ["stray.bin"])

        # Case D: Truncated / corrupted / missing-END frames all fail closed!
        for mut in ("drop_frame_0", "drop_end", "corrupt_frame_0"):
            cm = self._run_case_stop_e2e(f"mut_{mut}", stdout_mutator=mut)
            self.assertFalse(cm["res"]["ok"], mut)
            self.assertEqual(cm["res"]["status_bucket"], "tech_control_probe_failed", mut)
            self.assertEqual(cm["res"]["reclaim_status"], "verified_reclaimed", mut)

        # Case E: Non-zero colab_cli_rc with child_rc=0 fails closed!
        cc = self._run_case_stop_e2e("cli_rc1_mask", forced_cli_rc=1)
        self.assertFalse(cc["res"]["ok"])
        self.assertEqual(cc["res"]["exec_layer_status"]["colab_cli_rc"], 1)
        self.assertEqual(cc["res"]["exec_layer_status"]["child_rc"], 0)
        self.assertFalse(cc["res"]["exec_layer_status"]["rc_consistency_ok"])

    def test_03_wrapper_noise_leak_filter_conflict_wrong_mode_and_child_rc2(self) -> None:
        d = self.base / "wrap_unit"
        d.mkdir(parents=True, exist_ok=True)
        _, adp_path = self._load_real_driver(d, d / "wr", d / "tls", d / "st")
        import importlib.util
        _sp = importlib.util.spec_from_file_location("zb62_adp_unit", str(adp_path))
        adp_mod = importlib.util.module_from_spec(_sp)
        _sp.loader.exec_module(adp_mod)
        iso_env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "HOME")}
        secret_tok = "SENTINEL_SECRET_99112233"

        def _run_wrap(child_src: str, *, is_tech: bool = True, sid: str = "w62_s1", cli_rc: int = 0) -> tuple[dict[str, Any], str]:
            r_py = d / f"child_{time.time_ns()}.py"
            r_py.write_text(child_src, encoding="utf-8")
            w_py = d / f"wrap_{time.time_ns()}.py"
            exp_m = adp_mod.TECH_MARKER_PREFIX if is_tech else adp_mod.FORMAL_MARKER_PREFIX
            w_src = adp_mod._build_exec_wrapper_source(
                cmd_repr=repr([sys.executable, "-B", "-u", "-X", "utf8", str(r_py)]),
                session_marker=sid,
                expected_marker=exp_m,
                is_tech_probe=is_tech,
            )
            self.assertTrue(w_src.isascii())
            w_py.write_text(w_src, encoding="ascii")
            of = d / f"o_{time.time_ns()}.log"
            ef = d / f"e_{time.time_ns()}.log"
            of.write_bytes(b"")
            ef.write_bytes(b"")
            with open(of, "wb") as _ofh, open(ef, "wb") as _efh:
                pr = _exec_wrapper_like_jupyter(w_py, work_root=d, iso_env=iso_env, out_fh=_ofh, err_fh=_efh, forced_cli_rc=cli_rc)
                pr.wait(timeout=20.0)
            out_txt = of.read_text(encoding="utf-8")
            err_raw = ef.read_bytes()
            parsed = adp_mod._parse_wrapped_exec_output(
                out_txt, session_marker=sid, expected_marker=exp_m, is_tech_probe=is_tech,
                colab_cli_rc=cli_rc, raw_stderr_bytes=len(err_raw), raw_stderr_lines=err_raw.count(b"\n"),
                raw_stderr_sha256=hashlib.sha256(err_raw).hexdigest(),
            )
            return parsed, out_txt

        # 1) Noise + secret + web prose filtered out, valid summary recovered!
        good_sum = {"record_kind": "technical_control_probe_only", "is_technical_probe_only": True, "session_marker": "w62_s1", "diagnostic_status": "tech_control_probe_ok", "ok": True, "error": f"PASSWORD={secret_tok}", "raw_prose": f"<html>{secret_tok}</html>", "control_state": {"events": []}}
        p_ok, raw_o = _run_wrap(
            f"import json, sys\nprint('NOISE {secret_tok}')\nprint('网页原文 {secret_tok}')\nsys.stderr.write('STDERR {secret_tok}\\n')\nprint('ZB02_D3_TECH_PROBE_SUMMARY=' + json.dumps({good_sum!r}))\n"
        )
        self.assertTrue(p_ok["ok"], p_ok)
        self.assertNotIn(secret_tok, raw_o)
        self.assertNotIn(secret_tok, json.dumps(p_ok))
        self.assertIsNone(p_ok["summary"]["error"])
        self.assertNotIn("raw_prose", p_ok["summary"])
        self.assertGreater(p_ok["diag"]["stderr_bytes"], 0)

        # 2) Real child_rc=2 masked by colab_cli_rc=0 -> rejected!
        p_rc2, _ = _run_wrap(
            f"import json\nprint('ZB02_D3_TECH_PROBE_SUMMARY=' + json.dumps({good_sum!r}))\nraise SystemExit(2)\n",
            cli_rc=0,
        )
        self.assertFalse(p_rc2["ok"])
        self.assertEqual(p_rc2["diag"]["child_rc"], 2)
        self.assertEqual(p_rc2["diag"]["colab_cli_rc"], 0)
        self.assertFalse(p_rc2["diag"]["rc_consistency_ok"])

        # 3) Duplicate conflicting markers -> rejected!
        s_a = dict(good_sum, elapsed_sec=1.0)
        s_b = dict(good_sum, elapsed_sec=2.0)
        p_dup, _ = _run_wrap(
            f"import json\nprint('ZB02_D3_TECH_PROBE_SUMMARY=' + json.dumps({s_a!r}))\nprint('ZB02_D3_TECH_PROBE_SUMMARY=' + json.dumps({s_b!r}))\n"
        )
        self.assertFalse(p_dup["ok"])
        self.assertTrue(p_dup["diag"]["marker_conflict"])

        # 4) Wrong mode marker (formal tag inside tech probe) -> rejected!
        p_wm, _ = _run_wrap(
            f"import json\nprint('ZB02_D3_SESSION_SUMMARY=' + json.dumps({good_sum!r}))\n"
        )
        self.assertFalse(p_wm["ok"])
        self.assertTrue(p_wm["diag"]["wrong_mode_marker_seen"])

        # 5) Wrong session_marker inside summary -> rejected!
        s_ws = dict(good_sum, session_marker="OTHER_SESS")
        p_ws, _ = _run_wrap(
            f"import json\nprint('ZB02_D3_TECH_PROBE_SUMMARY=' + json.dumps({s_ws!r}))\n"
        )
        self.assertFalse(p_ws["ok"])
        self.assertEqual(p_ws["error"], "summary_session_marker_mismatch")

        # 6) Oversized marker line (>256 KiB) -> line_truncated=True rejected!
        p_big, _ = _run_wrap(
            "import json\nprint('ZB02_D3_TECH_PROBE_SUMMARY=' + json.dumps({'session_marker': 'w62_s1', 'pad': 'X' * 300000}))\n"
        )
        self.assertFalse(p_big["ok"])
        self.assertTrue(p_big["diag"]["line_truncated"])

        # 7) Internal wrapper launch failure -> wrapper_rc=3, zero raw exception text leaked!
        w_bad_py = d / f"wrap_err_{time.time_ns()}.py"
        w_bad_src = adp_mod._build_exec_wrapper_source(
            cmd_repr=repr([str(d / "no_such_python_exe_xyz_SECRET_PATH"), "-c", "pass"]),
            session_marker="w62_s1",
            expected_marker=adp_mod.TECH_MARKER_PREFIX,
            is_tech_probe=True,
        )
        w_bad_py.write_text(w_bad_src, encoding="ascii")
        of_b = d / f"ob_{time.time_ns()}.log"
        ef_b = d / f"eb_{time.time_ns()}.log"
        with open(of_b, "wb") as _ob, open(ef_b, "wb") as _eb:
            pr_b = _exec_wrapper_like_jupyter(w_bad_py, work_root=d, iso_env=iso_env, out_fh=_ob, err_fh=_eb, forced_cli_rc=0)
            pr_b.wait(timeout=15.0)
        b_txt = of_b.read_text(encoding="utf-8")
        self.assertNotIn("SECRET_PATH", b_txt)
        p_werr = adp_mod._parse_wrapped_exec_output(
            b_txt, session_marker="w62_s1", expected_marker=adp_mod.TECH_MARKER_PREFIX, is_tech_probe=True, colab_cli_rc=0
        )
        self.assertFalse(p_werr["ok"])
        self.assertEqual(p_werr["diag"]["wrapper_rc"], 3)
        self.assertEqual(p_werr["diag"]["wrapper_error"], "FileNotFoundError")

        # 8) Formal mode marker rejects tech-probe record cleanly!
        p_fm, _ = _run_wrap(
            f"import json\nprint('ZB02_D3_SESSION_SUMMARY=' + json.dumps({good_sum!r}))\n",
            is_tech=False,
        )
        self.assertFalse(p_fm["ok"])
        self.assertEqual(p_fm["error"], "tech_probe_record_rejected_in_formal_mode")

    def test_04_reconcile_rejects_missing_rtt_non_terminal_and_out_of_order_timestamps(self) -> None:
        sid = "o62_rec_strict"
        t0, t1, t2, t3 = "2026-12-26T01:00:00Z", "2026-12-26T01:00:01Z", "2026-12-26T01:00:02Z", "2026-12-26T01:00:03Z"
        cmd = {"session_marker": sid, "seq": 1, "command_id": "c1", "action": "stop", "issued_utc": t1}
        st_base = {
            "session_marker": sid,
            "dispatched_commands": [{**cmd, "dispatched_utc": t1}],
            "dispatch_errors": 0,
            "dispatched_utc": t1,
            "first_response_ack_utc": t2,
            "applied_ack_seen_utc": t2,
            "response_roundtrip_ms": 123.4,
            "final_ack_terminal_seen": True,
            "relay_acks_observed": [
                {"session_tag": sid, "seq": 0, "command_id": f"probe_start_{sid}", "action": "none", "stage": "tech_probe_running", "utc": t0},
                {"session_tag": sid, "seq": 1, "command_id": "c1", "action": "stop", "stage": "received", "utc": t1},
                {"session_tag": sid, "seq": 1, "command_id": "c1", "action": "stop", "stage": "applied", "utc": t2},
            ],
            "last_ack": {"session_tag": sid, "seq": 1, "command_id": "c1", "action": "stop", "stage": "applied", "utc": t2},
        }
        rs = {
            "record_kind": "technical_control_probe_only", "is_technical_probe_only": True,
            "session_marker": sid, "diagnostic_status": "tech_control_probe_ok",
            "weights_fetched": False, "model_loaded": False, "inference_called": False, "web_fetched": False,
            "subject_archive_created": False, "control_db_created": False, "natural_memory_written": False,
            "counts_as_subject_pause": False, "counts_as_subject_checkpoint": False, "counts_as_release_or_closeout": False,
            "archive_state": "no_archive_yet", "control_db_state": "absent", "subject_archive_state": "no_archive_yet",
            "control_probe_received_ok": True, "control_probe_ack_ok": True,
            "running_ack_ok": True, "received_ack_ok": True, "applied_ack_ok": True,
            "control_state": {
                "last_seq": 1, "active_action": "stop", "active_command_id": "c1", "issued_utc": t1,
                "ctrl_polls_total": 2, "ctrl_polls_ok": 2, "ack_ok_count": 3, "ack_fail_count": 0,
                "control_channel_lost": False,
                "events": [
                    {"session_tag": sid, "seq": 0, "command_id": f"probe_start_{sid}", "action": "none", "stage": "tech_probe_running", "phase": "tech_control_probe", "utc": t0},
                    {"session_tag": sid, "seq": 1, "command_id": "c1", "action": "stop", "stage": "received", "phase": "tech_control_probe", "utc": t1},
                    {"session_tag": sid, "seq": 1, "command_id": "c1", "action": "stop", "stage": "applied", "phase": "tech_control_probe", "utc": t2},
                ],
            },
        }
        r_ok = reconcile_tech_control_probe_evidence(
            expected_session_marker=sid, expected_control_action="stop", windows_cmd_disk=cmd,
            windows_status_disk=st_base, adapter_control_evidence=st_base, remote_summary=rs,
            run_started_utc=t0, run_finished_utc=t3,
        )
        self.assertTrue(r_ok["ok"], r_ok)

        for lbl, mut in (
            ("missing_rtt", {**st_base, "response_roundtrip_ms": None}),
            ("neg_rtt", {**st_base, "response_roundtrip_ms": -1.0}),
            ("not_terminal", {**st_base, "final_ack_terminal_seen": False}),
            ("first_before_disp", {**st_base, "dispatched_utc": t2, "first_response_ack_utc": t1, "applied_ack_seen_utc": t2}),
            ("app_before_first", {**st_base, "first_response_ack_utc": t2, "applied_ack_seen_utc": t1}),
        ):
            r_bad = reconcile_tech_control_probe_evidence(
                expected_session_marker=sid, expected_control_action="stop", windows_cmd_disk=cmd,
                windows_status_disk=mut, adapter_control_evidence=mut, remote_summary=rs,
                run_started_utc=t0, run_finished_utc=t3,
            )
            self.assertFalse(r_bad["ok"], lbl)


if __name__ == "__main__":
    unittest.main()
