"""Order 60 end-to-end offline verification of tech control probe reconciliation & real adapter polling/drain.

Exercises TOGETHER (zero hand-written polling mirror!):
- Real Windows CLI `d3_attended_entry.py control --action pause|stop` subprocesses.
- Real `d3_attended_entry.py` main orchestration & `reconcile_tech_control_probe_evidence`.
- Real out-of-repo `raksmart_d3_adapter.py` (`load_driver_adapter`) polling, dedup, stop-priority & post-exit ack drain.
- Real empty-dir `python -I` `d3_remote_runner.py --tech-control-probe` (zero base model, zero v18, zero repo PYTHONPATH).
- Real local `127.0.0.1:0` mutual-TLS TLSv1.2+ loopback relay reading `.ctrl_cmd.json` and writing `.ctrl_acks.jsonl` + `.ctrl_ack.json`.

Only outermost I/O seams (cloud VM ledger, SSH auth/exec -> local temp stage dir, colab CLI -> local temp dir + python -I)
are replaced. Zero real configs, zero credentials, zero SSH, zero network, zero VMs.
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

from d3_attended_entry import main as entry_main, run_d3_attended_pipeline, write_d3_control_command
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

    sc, sk, ss = _gen("zb60-srv", ExtendedKeyUsageOID.SERVER_AUTH, True)
    cc, ck, cs = _gen("zb60-cli", ExtendedKeyUsageOID.CLIENT_AUTH, False)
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


class _FileBackedLoopbackTechRelay:
    """Loopback mTLS server sharing the real sibling `<session_tag>_ctrl/` directory protocol."""

    def __init__(self, *, tls_dir: Path, certs: dict[str, str], stage_dir: Path, session_marker: str) -> None:
        self.certs = certs
        self.session_marker = session_marker
        self.tmp_artifacts = stage_dir / "tmp_artifacts"
        self.art_dir = self.tmp_artifacts / session_marker
        self.ctrl_dir = self.tmp_artifacts / f"{session_marker}_ctrl"
        self.art_dir.mkdir(parents=True, exist_ok=True)
        self.ctrl_dir.mkdir(parents=True, exist_ok=True)
        self.get_obj_attempts = 0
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

    def start(self) -> None:
        self._th.start()

    def stop(self) -> None:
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
                    try:
                        raw_c = json.loads(cp.read_text(encoding="utf-8"))
                        if isinstance(raw_c, dict) and str(raw_c.get("session_marker") or raw_c.get("session_tag") or "") == self.session_marker:
                            out_c = raw_c
                    except Exception:
                        pass
                self._send(ss, 200, "OK", out_c)
                return
            if target == "/ctrl/ack" and method == "PUT":
                clen = int(hdrs["content-length"])
                body = rest[:clen]
                while len(body) < clen:
                    body += ss.recv(min(4096, clen - len(body)))
                ack = json.loads(body.decode("utf-8"))
                if not isinstance(ack, dict) or str(ack.get("session_tag") or "") != self.session_marker:
                    self._send(ss, 400, "Bad Request", {"ok": False, "error": "ack_session_mismatch"})
                    return
                with self.lock:
                    with (self.ctrl_dir / ".ctrl_acks.jsonl").open("a", encoding="utf-8") as af:
                        af.write(json.dumps(ack, ensure_ascii=True) + "\n")
                    tmp_a = self.ctrl_dir / ".ctrl_ack.tmp"
                    tmp_a.write_text(json.dumps(ack, ensure_ascii=True), encoding="utf-8")
                    os.replace(tmp_a, self.ctrl_dir / ".ctrl_ack.json")
                self._send(ss, 200, "OK", {"ok": True})
                return
            if target.startswith("/obj/") and method == "GET":
                with self.lock:
                    self.get_obj_attempts += 1
                self._send(ss, 403, "Forbidden", {"ok": False, "error": "reads_disabled_in_tech_probe"})
                return
            if target == "/obj/tech_control_probe.json" and method == "PUT":
                clen = int(hdrs["content-length"])
                body = rest[:clen]
                while len(body) < clen:
                    body += ss.recv(min(4096, clen - len(body)))
                (self.art_dir / "tech_control_probe.json").write_bytes(body)
                self._send(ss, 201, "Created", {"ok": True, "object": "tech_control_probe.json", "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()})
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


class _RealAdapterOutermostShim:
    """Wraps a REAL `RaksmartColabD3Driver` instance, replacing ONLY VM, SSH & colab CLI I/O seams."""

    def __init__(self, *, real_drv: Any, stage_dir: Path, work_root: Path, tls_dir: Path, certs: dict[str, str], relay: _FileBackedLoopbackTechRelay) -> None:
        self.real = real_drv
        self.stage_dir = stage_dir
        self.work_root = work_root
        self.tls_dir = tls_dir
        self.certs = certs
        self.relay = relay
        self.events: list[str] = []
        self.active_vms: list[str] = []
        self.vm_stop_calls = 0
        self.killed_pids: list[int] = []
        self.push_history: list[dict[str, Any]] = []
        self.last_sid = ""
        self.last_vm_id = ""
        self.usage_calls = 0

        # Replace ONLY SSH push/read wire helpers with local file-backed sibling ctrl_dir operations
        # (keeping REAL `_validate_local_ctrl_cmd`, REAL `_poll_and_dispatch_once`, REAL `_ingest_ack_bundle`,
        #  REAL post-exit ack drain, and REAL `_atomic_write_status` intact!)
        def _shim_push(_ssh, sm: str, cmd_obj: dict[str, Any]) -> bool:
            cdir = self.stage_dir / "tmp_artifacts" / f"{sm}_ctrl"
            cdir.mkdir(parents=True, exist_ok=True)
            with self.relay.lock:
                tmp_c = cdir / ".ctrl_cmd.tmp"
                tmp_c.write_text(json.dumps(cmd_obj, ensure_ascii=True), encoding="utf-8")
                os.replace(tmp_c, cdir / ".ctrl_cmd.json")
            self.push_history.append(dict(cmd_obj))
            return True

        def _shim_read_acks(_ssh, sm: str) -> dict[str, Any]:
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
        # Keep simulated flag true so test runs strictly under offline_tech_control_sim!
        d["is_simulated_io"] = True
        d["real_external_capable"] = False
        return d

    def validate_runtime_config(self, plan: dict[str, Any]) -> dict[str, Any]:
        return self.real.validate_runtime_config(plan)

    def connect_ssh_pinned(self, *, keepalive_sec: int, host_key_policy: str, known_hosts_path: str) -> Any:
        self.events.append("ssh_connect")
        obj = mock.MagicMock()
        obj._zb02_srv_host = "127.0.0.1"
        return obj

    def check_remote_stage_and_direct_ready(self, ssh_client: Any, plan: dict[str, Any]) -> dict[str, Any]:
        self.events.append("stage_check")
        return {"ok": True, "direct_transfer_ready": True, "tech_control_probe": True, "stage_is_symlink": False, "lora_is_symlink": False, "tmp_artifacts_is_symlink": False, "free_bytes": 50 * 1024**3, "target_size_ok": True, "issues": []}

    def snapshot_compute_usage(self) -> dict[str, Any]:
        self.usage_calls += 1
        self.events.append("pre_usage" if self.usage_calls == 1 else "post_usage")
        return {"active_sessions": list(self.active_vms), "active_assignments": len(self.active_vms), "usage_rate_per_hr": 0.0, "balance_units": 100.0 if self.usage_calls == 1 else 99.99}

    def allocate_single_owned_vm(self, plan: dict[str, Any], session_marker: str) -> dict[str, Any]:
        self.events.append("vm_allocate")
        self.last_sid = session_marker
        self.last_vm_id = f"sim_vm_{session_marker}"
        self.active_vms.append(self.last_vm_id)
        return {"vm_session_id": self.last_vm_id, "owner_marker": session_marker, "allocated_by_this_run": True, "allocated_utc": "2026-12-26T00:00:00Z", "pre_balance_units": 100.0}

    def exchange_public_cert_pin(self, vm_info: dict[str, Any], session_marker: str) -> dict[str, Any]:
        self.events.append("cert_exchange")
        return {"client_cert_pem": self.certs["client_cert_pem"], "client_cert_sha256": self.certs["client_cert_sha256"]}

    def start_ephemeral_relay(self, ssh_client: Any, plan: dict[str, Any], vm_cert_info: dict[str, Any], session_marker: str) -> dict[str, Any]:
        self.events.append("relay_start")
        return {
            "ok": True, "relay_pid": 7701, "relay_exe": "python3", "relay_uid": 65534, "relay_start_ticks": 54321,
            "relay_argv": ["python3", "-B", "relay.py", "--daemon", "--session-id", session_marker],
            "priv_proof": {"uid_res": [65534, 65534, 65534]},
            "server_cert_pem": self.certs["server_cert_pem"], "server_cert_sha256": self.certs["server_cert_sha256"],
            "relay_endpoint_ref": {"host": "127.0.0.1", "port": self.relay.port},
        }

    def run_remote_compute(self, vm_info: dict[str, Any], relay_info: dict[str, Any], plan: dict[str, Any], control_callback=None) -> dict[str, Any]:
        self.events.append("remote_run")
        real_run = subprocess.run
        real_popen = subprocess.Popen
        iso_env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "HOME")}
        iso_env["PYTHONNOUSERSITE"] = "1"

        def _fake_colab_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
            if len(cmd) >= 2 and cmd[1] == "exec":
                self.work_root.mkdir(parents=True, exist_ok=True)
                self.tls_dir.mkdir(parents=True, exist_ok=True)
                return subprocess.CompletedProcess(cmd, 0, stdout="ZB02_DIRS_OK\n", stderr="")
            if len(cmd) >= 2 and cmd[1] == "upload":
                src = Path(cmd[4])
                dst = Path(cmd[5])
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                return subprocess.CompletedProcess(cmd, 0, stdout="UPLOAD_OK\n", stderr="")
            return real_run(cmd, **kw)

        def _fake_colab_popen(cmd: list[str], stdout=None, stderr=None, **kw: Any) -> subprocess.Popen:
            # Launch ONLY the colab exec wrapper using isolated `python -I` (ZERO repo PYTHONPATH)!
            # Pass unrelated subprocess.run->Popen calls (like the real Windows `control` CLI!) through unchanged.
            if len(cmd) >= 2 and cmd[1] == "exec" and "-f" in cmd:
                wrapper_f = cmd[cmd.index("-f") + 1]
                return real_popen(
                    [sys.executable, "-I", "-B", "-u", "-X", "utf8", wrapper_f],
                    cwd=str(self.work_root),
                    env=iso_env,
                    stdout=stdout,
                    stderr=stderr,
                )
            return real_popen(cmd, stdout=stdout, stderr=stderr, **kw)

        with mock.patch("subprocess.run", side_effect=_fake_colab_run), mock.patch("subprocess.Popen", side_effect=_fake_colab_popen):
            return self.real.run_remote_compute(vm_info, relay_info, plan, control_callback=control_callback)

    def stat_remote_artifacts(self, ssh_client: Any, plan: dict[str, Any], session_marker: str) -> dict[str, dict[str, Any]]:
        self.events.append("remote_stat")
        sdir = self.stage_dir / "tmp_artifacts" / session_marker
        return {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(sdir.iterdir()) if p.is_file()} if sdir.is_dir() else {}

    def read_remote_proc_identity(self, ssh_client: Any, pid: int) -> dict[str, Any] | None:
        self.events.append("read_proc")
        return {"argv": ["python3", "-B", "relay.py", "--daemon", "--session-id", self.last_sid], "exe": "python3", "uid": 65534, "start_ticks": 54321}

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


class TestOrder60TechProbeReconciliationAndDrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="zb60_cls_")
        cls.base = Path(cls._td.name)
        cls.bundle_tar = cls.base / "order60_bundle.tar.gz"
        cls.bundle_mf = cls.base / "order60_manifest.json"
        cls.bundle_sha = build_deploy_bundle(out_tar=cls.bundle_tar, out_manifest=cls.bundle_mf)["tar_sha256"]
        cls.kh = cls.base / "mock_kh"
        cls.kh.write_text("mock_pin\n", encoding="utf-8")
        cls.pa_dir = os.environ.get(PRIVATE_ADAPTER_DIR_ENV, "").strip()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _load_real_driver(self, case_dir: Path, work_root: Path, tls_dir: Path, stage_dir: Path) -> Any:
        self.assertTrue(self.pa_dir and Path(self.pa_dir).is_dir(), f"{PRIVATE_ADAPTER_DIR_ENV} must point to private adapter dir")
        ap = Path(self.pa_dir) / "raksmart_d3_adapter.py"
        cfg_p = case_dir / "tech_probe_private_cfg_dummy.json"
        cfg_p.write_text(json.dumps({
            "env_txt_path": str(self.kh),  # dummy placeholder file (never read!)
            "mirror_module_root": str(case_dir),
            "stage_dir": str(stage_dir),
            "colab_bin": "colab_mock",
            "remote_work_root": str(work_root),
            "remote_tls_dir": str(tls_dir),
        }), encoding="utf-8")
        real_drv, _prov = load_driver_adapter(ap, expected_sha256=sha256_file(ap), factory_kwargs={"private_config_path": str(cfg_p)})
        return real_drv

    def test_01_real_driver_cli_e2e_pause_and_pause_then_stop(self) -> None:
        # Path A: real CLI `pause` end-to-end
        da = self.base / "e2e_pause"
        wr_a, tls_a, st_a, pres_a = da / "vm_work", da / "tls", da / "stage", da / "pres"
        sid_a = "o60_real_pause"
        certs_a = _make_mtls_certs(tls_a)
        relay_a = _FileBackedLoopbackTechRelay(tls_dir=tls_a, certs=certs_a, stage_dir=st_a, session_marker=sid_a)
        relay_a.start()
        try:
            real_a = self._load_real_driver(da, wr_a, tls_a, st_a)
            shim_a = _RealAdapterOutermostShim(real_drv=real_a, stage_dir=st_a, work_root=wr_a, tls_dir=tls_a, certs=certs_a, relay=relay_a)
            holder_a: dict[str, Any] = {}

            def _operator_pause() -> None:
                t0 = time.monotonic()
                while time.monotonic() - t0 < 8.0:
                    sp = pres_a / "d3_control_status.json"
                    so = None
                    if sp.is_file():
                        try:
                            so = json.loads(sp.read_text(encoding="utf-8"))
                        except Exception:
                            so = None
                    if isinstance(so, dict) and so.get("remote_running_ack_utc"):
                        try:
                            holder_a["cmd"] = _emit_cli_control(pres_a, sid_a, "pause")
                        except Exception as exc:
                            holder_a["err"] = f"{type(exc).__name__}:{exc}"
                        return
                    time.sleep(0.05)

            op_th = threading.Thread(target=_operator_pause, daemon=True)
            op_th.start()
            res_a = run_d3_attended_pipeline(
                mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
                preserve_dir=pres_a, session_marker=sid_a, known_hosts_path=self.kh, driver=shim_a,
                tech_probe_max_wait_sec=10.0, expected_control_action="pause",
                extra_plan={"ctrl_poll_interval_sec": 0.05, "final_ack_drain_timeout_sec": 2.0},
            )
            op_th.join(timeout=3.0)
            self.assertNotIn("err", holder_a, holder_a)
            self.assertTrue(res_a["ok"], res_a)
            self.assertEqual(res_a["status_bucket"], "tech_control_probe_verified_sim")
            rec_a = res_a["tech_probe_reconciliation"]
            self.assertEqual(f"{rec_a['checks_passed']}/{rec_a['checks_total']}", "9/9", rec_a)
            self.assertEqual(rec_a["paired_command"]["command_id"], holder_a["cmd"]["command_id"])
            self.assertEqual(rec_a["paired_command"]["seq"], 1)
            self.assertEqual(rec_a["paired_command"]["action"], "pause")
            self.assertEqual(len(shim_a.push_history), 1)
            self.assertEqual(relay_a.get_obj_attempts, 0)
            self.assertFalse((wr_a / "run_out" / "home").exists())
            self.assertEqual(res_a["reclaim_status"], "verified_reclaimed")
            self.assertEqual(shim_a.vm_stop_calls, 1)
            self.assertLess(shim_a.events.index("remote_stat"), shim_a.events.index("vm_stop"))
            st_disk_a = json.loads((pres_a / "d3_control_status.json").read_text(encoding="utf-8"))
            self.assertEqual((st_disk_a.get("last_ack") or {}).get("stage"), "applied")
            self.assertTrue(st_disk_a.get("final_ack_terminal_seen"))
        finally:
            relay_a.stop()

        # Path B: real CLI `pause` (seq=1) THEN valid `stop` (seq=2), expected_control_action='stop'!
        db = self.base / "e2e_pause_stop"
        wr_b, tls_b, st_b, pres_b = db / "vm_work", db / "tls", db / "stage", db / "pres"
        sid_b = "o60_pause_stop"
        certs_b = _make_mtls_certs(tls_b)
        relay_b = _FileBackedLoopbackTechRelay(tls_dir=tls_b, certs=certs_b, stage_dir=st_b, session_marker=sid_b)
        relay_b.start()
        try:
            real_b = self._load_real_driver(db, wr_b, tls_b, st_b)
            shim_b = _RealAdapterOutermostShim(real_drv=real_b, stage_dir=st_b, work_root=wr_b, tls_dir=tls_b, certs=certs_b, relay=relay_b)
            holder_b: dict[str, Any] = {}

            def _operator_pause_then_stop() -> None:
                t0 = time.monotonic()
                sent_p = False
                while time.monotonic() - t0 < 8.0:
                    sp = pres_b / "d3_control_status.json"
                    so = None
                    if sp.is_file():
                        try:
                            so = json.loads(sp.read_text(encoding="utf-8"))
                        except Exception:
                            so = None
                    if isinstance(so, dict):
                        if (not sent_p) and so.get("remote_running_ack_utc"):
                            try:
                                holder_b["pause"] = _emit_cli_control(pres_b, sid_b, "pause")
                                sent_p = True
                            except Exception as exc:
                                holder_b["err"] = f"pause:{type(exc).__name__}:{exc}"
                                return
                        elif sent_p and any(a.get("stage") == "deferred_non_target" and a.get("seq") == 1 for a in (so.get("relay_acks_observed") or [])):
                            try:
                                holder_b["stop"] = _emit_cli_control(pres_b, sid_b, "stop")
                            except Exception as exc:
                                holder_b["err"] = f"stop:{type(exc).__name__}:{exc}"
                            return
                    time.sleep(0.05)

            op_th_b = threading.Thread(target=_operator_pause_then_stop, daemon=True)
            op_th_b.start()
            res_b = run_d3_attended_pipeline(
                mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
                preserve_dir=pres_b, session_marker=sid_b, known_hosts_path=self.kh, driver=shim_b,
                tech_probe_max_wait_sec=10.0, expected_control_action="stop",
                extra_plan={"ctrl_poll_interval_sec": 0.05, "final_ack_drain_timeout_sec": 2.0},
            )
            op_th_b.join(timeout=3.0)
            self.assertNotIn("err", holder_b, holder_b)
            self.assertTrue(res_b["ok"], res_b)
            self.assertEqual(res_b["status_bucket"], "tech_control_probe_verified_sim")
            rec_b = res_b["tech_probe_reconciliation"]
            self.assertEqual(f"{rec_b['checks_passed']}/{rec_b['checks_total']}", "9/9", rec_b)
            self.assertEqual([c["seq"] for c in shim_b.push_history], [1, 2])
            self.assertEqual([c["action"] for c in shim_b.push_history], ["pause", "stop"])
            self.assertEqual(rec_b["paired_command"]["seq"], 2)
            self.assertEqual(rec_b["paired_command"]["action"], "stop")
            self.assertEqual(rec_b["paired_command"]["command_id"], holder_b["stop"]["command_id"])
            self.assertEqual(len(rec_b["superseded_commands"]), 1)
            self.assertEqual(rec_b["superseded_commands"][0]["seq"], 1)
            self.assertEqual(rec_b["unresolved_commands"], [])
            self.assertEqual(relay_b.get_obj_attempts, 0)
            self.assertEqual(res_b["reclaim_status"], "verified_reclaimed")
        finally:
            relay_b.stop()

    def test_02_four_counterexamples_stale_expiry_callback_and_prestart(self) -> None:
        d = self.base / "neg"
        d.mkdir(parents=True, exist_ok=True)
        now_s = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def _base_sum(sid: str) -> dict[str, Any]:
            return {
                "record_kind": "technical_control_probe_only",
                "is_technical_probe_only": True,
                "session_marker": sid,
                "diagnostic_status": "tech_control_probe_ok",
                "control_probe_received_ok": True,
                "control_probe_ack_ok": True,
                "running_ack_ok": True,
                "received_ack_ok": True,
                "applied_ack_ok": True,
                "weights_fetched": False,
                "model_loaded": False,
                "inference_called": False,
                "web_fetched": False,
                "subject_archive_created": False,
                "control_db_created": False,
                "natural_memory_written": False,
                "archive_state": "no_archive_yet",
                "control_db_state": "absent",
                "subject_archive_state": "no_archive_yet",
                "control_state": {
                    "last_seq": 1, "active_action": "pause", "active_command_id": "ctrl_s_1_pause",
                    "issued_utc": now_s, "ctrl_polls_total": 2, "ctrl_polls_ok": 2,
                    "ack_ok_count": 3, "ack_fail_count": 0, "control_channel_lost": False,
                    "events": [
                        {"session_tag": sid, "seq": 0, "command_id": f"probe_start_{sid}", "action": "none", "stage": "tech_probe_running", "phase": "tech_control_probe", "utc": now_s},
                        {"session_tag": sid, "seq": 1, "command_id": "ctrl_s_1_pause", "action": "pause", "stage": "received", "phase": "tech_control_probe", "utc": now_s},
                        {"session_tag": sid, "seq": 1, "command_id": "ctrl_s_1_pause", "action": "pause", "stage": "applied", "phase": "tech_control_probe", "utc": now_s},
                    ],
                },
            }

        def _fake_drv(name: str, summary_fn, status_fn=None):
            import io, tarfile
            v18 = d / "sim_v18.tar.gz"
            if not v18.is_file():
                with tarfile.open(str(v18), "w:gz") as tf:
                    ti = tarfile.TarInfo("adapter_config.json")
                    ti.size = 2
                    tf.addfile(ti, io.BytesIO(b"{}"))
            pres_ref: dict[str, Path] = {}
            class _D(t18._SimulatedD3Driver):
                def run_remote_compute(self, vm_info, relay_info, plan, control_callback=None):
                    sdir = self.remote_disk_root / plan["session_marker"]
                    sdir.mkdir(parents=True, exist_ok=True)
                    obj = summary_fn(plan, pres_ref["p"], control_callback)
                    if status_fn is not None:
                        st_obj = status_fn(plan, pres_ref["p"])
                        (pres_ref["p"] / "d3_control_status.json").write_text(json.dumps(st_obj), encoding="utf-8")
                        obj["adapter_control_evidence"] = st_obj
                    rep = sdir / "tech_control_probe.json"
                    rep.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
                    obj["expected_objects"] = ["tech_control_probe.json"]
                    obj["upload_receipts"] = [{"object": "tech_control_probe.json", "bytes": rep.stat().st_size, "sha256": sha256_file(rep), "http_status": 201}]
                    return obj
            drv = _D(work_root=d / f"w_{name}", remote_disk_root=d / f"r_{name}", model_dir=d / "m", adapter_dir=d / "a", v18_src_tar=v18, events=[])
            return drv, pres_ref

        # CE1: Never issued any command, remote returns two Trues
        drv1, pr1 = _fake_drv("ce1", lambda plan, pres, cb: _base_sum(plan["session_marker"]))
        pr1["p"] = d / "p_ce1"
        r1 = run_d3_attended_pipeline(mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha, preserve_dir=pr1["p"], session_marker="neg60_ce1", known_hosts_path=self.kh, driver=drv1)
        self.assertFalse(r1["ok"])
        self.assertEqual(r1["status_bucket"], "tech_control_probe_failed")
        self.assertEqual(r1["tech_probe_reconciliation"]["first_mismatch"], "windows_dispatched_commands_missing")
        self.assertEqual(r1["reclaim_status"], "verified_reclaimed")

        # CE2: Issued pause(seq=1), remote claims stop(seq=99, wrong cmd_id)
        drv2, pr2 = _fake_drv(
            "ce2",
            lambda plan, pres, cb: {**_base_sum(plan["session_marker"]), "control_state": {**_base_sum(plan["session_marker"])["control_state"], "last_seq": 99, "active_action": "stop", "active_command_id": "wrong_99"}},
            lambda plan, pres: {
                "session_marker": plan["session_marker"], "run_started_utc": now_s,
                "dispatched_commands": [{"session_marker": plan["session_marker"], "seq": 1, "command_id": "ctrl_s_1_pause", "action": "pause", "issued_utc": now_s}],
                "dispatch_errors": 0, "relay_acks_observed": [], "last_ack": None,
            },
        )
        pr2["p"] = d / "p_ce2"
        r2 = run_d3_attended_pipeline(mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha, preserve_dir=pr2["p"], session_marker="neg60_ce2", known_hosts_path=self.kh, driver=drv2, expected_control_action="pause")
        self.assertFalse(r2["ok"])
        self.assertIn("remote_command_not_paired_with_windows_dispatch", r2["tech_probe_reconciliation"]["first_mismatch"])
        self.assertEqual(r2["reclaim_status"], "verified_reclaimed")

        # CE3: Three ack flags False & ack_ok_count=0 & empty events, yet summary two Trues
        def _ce3(plan, pres, cb):
            s = _base_sum(plan["session_marker"])
            s.update({"running_ack_ok": False, "received_ack_ok": False, "applied_ack_ok": False})
            s["control_state"].update({"ack_ok_count": 0, "events": []})
            return s
        drv3, pr3 = _fake_drv(
            "ce3", _ce3,
            lambda plan, pres: {
                "session_marker": plan["session_marker"], "run_started_utc": now_s,
                "dispatched_commands": [{"session_marker": plan["session_marker"], "seq": 1, "command_id": "ctrl_s_1_pause", "action": "pause", "issued_utc": now_s}],
                "dispatch_errors": 0, "relay_acks_observed": [], "last_ack": None,
            },
        )
        pr3["p"] = d / "p_ce3"
        r3 = run_d3_attended_pipeline(mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha, preserve_dir=pr3["p"], session_marker="neg60_ce3", known_hosts_path=self.kh, driver=drv3)
        self.assertFalse(r3["ok"])
        self.assertFalse(r3["tech_probe_reconciliation"]["running_ack_verified"])
        self.assertFalse(r3["tech_probe_reconciliation"]["received_ack_verified"])
        self.assertFalse(r3["tech_probe_reconciliation"]["applied_ack_verified"])
        self.assertEqual(r3["reclaim_status"], "verified_reclaimed")

        # CE4: wrong session_marker AND self-reported control_db_created=True & subject_archive_created=True
        def _ce4(plan, pres, cb):
            s = _base_sum("WRONG_OTHER_SESS")
            s["control_db_created"] = True
            s["subject_archive_created"] = True
            return s
        drv4, pr4 = _fake_drv("ce4", _ce4)
        pr4["p"] = d / "p_ce4"
        r4 = run_d3_attended_pipeline(mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha, preserve_dir=pr4["p"], session_marker="neg60_ce4", known_hosts_path=self.kh, driver=drv4)
        self.assertFalse(r4["ok"])
        self.assertEqual(r4["control_db_state"], "created_unexpectedly")
        self.assertEqual(r4["subject_archive_state"], "created_unexpectedly")
        self.assertIn("remote_session_mismatch", r4["tech_probe_reconciliation"]["first_mismatch"])

        # Expired cmd + bare callback -> callback MUST NOT forge authorization!
        p_exp = d / "p_exp"
        p_exp.mkdir(parents=True, exist_ok=True)
        (p_exp / "d3_control_cmd.json").write_text(json.dumps({
            "session_marker": "neg60_exp", "seq": 1, "command_id": "exp_1", "action": "stop",
            "issued_utc": "2020-01-01T00:00:00Z", "expires_utc": "2020-01-01T00:05:00Z",
        }), encoding="utf-8")
        cb_seen: list[Any] = []
        drv_exp, pr_exp = _fake_drv("exp", lambda plan, pres, cb: (cb_seen.append(cb()), _base_sum(plan["session_marker"]))[1])
        pr_exp["p"] = p_exp
        r_exp = run_d3_attended_pipeline(
            mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=p_exp, session_marker="neg60_exp", known_hosts_path=self.kh, driver=drv_exp,
            control_callback=lambda: "stop",
        )
        self.assertFalse(r_exp["ok"])
        self.assertEqual(cb_seen, [None])
        self.assertGreaterEqual(int(r_exp["control_receipt"]["expired_count"]), 1)

        # Pre-start stop -> tech_probe_not_started (NEVER paused_with_checkpoint!)
        p_pre = d / "p_pre"
        write_d3_control_command(preserve_dir=p_pre, session_marker="neg60_pre", action="stop", ttl_sec=60.0)
        drv_pre, _ = _fake_drv("pre", lambda plan, pres, cb: _base_sum(plan["session_marker"]))
        r_pre = run_d3_attended_pipeline(
            mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=p_pre, session_marker="neg60_pre", known_hosts_path=self.kh, driver=drv_pre,
        )
        self.assertFalse(r_pre["ok"])
        self.assertEqual(r_pre["status_bucket"], "tech_probe_not_started")
        self.assertFalse(r_pre["vm_allocated_by_this_run"])
        self.assertEqual(r_pre["archive_state"], "no_archive_yet")
        self.assertEqual(r_pre["control_db_state"], "absent")

    def test_03_adapter_fast_exit_drain_stale_ack_downgrade_and_cli_config(self) -> None:
        d = self.base / "drain"
        d.mkdir(parents=True, exist_ok=True)
        sid = "o60_fast_drain"
        wr, tls_d, st_d, pres = d / "wr", d / "tls", d / "st", d / "pres"
        pres.mkdir(parents=True, exist_ok=True)
        real_drv = self._load_real_driver(d, wr, tls_d, st_d)
        now_dt = datetime.datetime.now(datetime.timezone.utc)
        now_s = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        stale_s = (now_dt - datetime.timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 1) Fast exit with stale preexisting ack + real applied ack written 60ms after child start!
        acks: list[dict[str, Any]] = [
            {"session_tag": sid, "stage": "applied", "seq": 99, "command_id": "old_stale", "action": "stop", "utc": stale_s},
            {"session_tag": sid, "stage": "tech_probe_running", "seq": 0, "command_id": f"probe_start_{sid}", "action": "none", "utc": now_s},
        ]
        pushed: list[dict[str, Any]] = []
        cmd_holder: dict[str, Any] = {}
        real_drv._push_ctrl_cmd_over_ssh = lambda ssh, sm, c: (pushed.append(dict(c)), True)[1]
        real_drv._read_ctrl_acks_over_ssh = lambda ssh, sm: {"ack_history": list(acks), "last_ack": dict(acks[-1])}
        real_popen = subprocess.Popen
        def _fast_run(cmd, **kw):
            return subprocess.CompletedProcess(cmd, 0, stdout="ZB02_DIRS_OK\n", stderr="")
        def _fast_popen(cmd, stdout=None, stderr=None, **kw):
            # Issue pause right after Popen starts so run_remote_compute dispatches it on loop 1,
            # then sleeps 0.5s while child writes received+applied and exits in ~120ms!
            cmd_rec = write_d3_control_command(preserve_dir=pres, session_marker=sid, action="pause", ttl_sec=60.0)
            cmd_holder["cmd"] = cmd_rec
            def _flip():
                time.sleep(0.06)
                t_now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                acks.append({"session_tag": sid, "stage": "received", "seq": 1, "command_id": cmd_rec["command_id"], "action": "pause", "utc": t_now})
                acks.append({"session_tag": sid, "stage": "applied", "seq": 1, "command_id": cmd_rec["command_id"], "action": "pause", "utc": t_now})
                if stdout is not None:
                    stdout.write(b'ZB02_D3_TECH_PROBE_SUMMARY={"diagnostic_status":"tech_control_probe_ok","ok":true}\n')
                    stdout.flush()
            threading.Thread(target=_flip, daemon=True).start()
            return real_popen([sys.executable, "-c", "import time; time.sleep(0.12)"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        with mock.patch("subprocess.run", side_effect=_fast_run), mock.patch("subprocess.Popen", side_effect=_fast_popen):
            out = real_drv.run_remote_compute(
                {"vm_session_id": "s"}, {"server_cert_pem": "C", "server_cert_sha256": "0" * 64, "relay_endpoint_ref": {"host": "127.0.0.1", "port": 1}},
                {"session_marker": sid, "bundle_tar": str(self.bundle_tar), "bundle_sha256": self.bundle_sha, "remote_runner_path": str(PKG / "d3_remote_runner.py"), "remote_runner_sha256": sha256_file(PKG / "d3_remote_runner.py"), "preserve_dir": str(pres), "ssh_client": object(), "tech_control_probe": True, "ctrl_poll_interval_sec": 0.5, "final_ack_drain_timeout_sec": 1.5},
                control_callback=lambda: "stop",  # Must NOT forge a callback command in tech_probe!
            )
        st = json.loads((pres / "d3_control_status.json").read_text(encoding="utf-8"))
        self.assertEqual((st.get("last_ack") or {}).get("stage"), "applied")
        self.assertEqual((st.get("last_ack") or {}).get("command_id"), cmd_holder["cmd"]["command_id"])
        self.assertTrue(st.get("final_ack_terminal_seen"))
        self.assertGreaterEqual(int(st.get("final_ack_drain_attempts")), 1)
        self.assertGreaterEqual(len(st.get("stale_or_preexisting_acks") or []), 1)
        self.assertEqual(len(pushed), 1)
        self.assertEqual(pushed[0]["action"], "pause")  # callback did NOT escalate to stop!
        self.assertTrue(out["adapter_control_evidence"]["status_file_written_ok"])

        # 2) Post-exit drain exception must NOT block Stage 7-10 VM cleanup!
        pres2 = d / "pres_drain_err"
        pres2.mkdir(parents=True, exist_ok=True)
        real_drv2 = self._load_real_driver(d, wr / "d2", tls_d / "d2", st_d / "d2")
        real_drv2._push_ctrl_cmd_over_ssh = lambda ssh, sm, c: True
        def _boom_read(ssh, sm):
            raise ConnectionResetError("drain_ssh_dead")
        real_drv2._read_ctrl_acks_over_ssh = _boom_read
        def _quick_popen(cmd, stdout=None, stderr=None, **kw):
            if stdout is not None:
                stdout.write(b'ZB02_D3_TECH_PROBE_SUMMARY={"diagnostic_status":"failed","ok":false}\n')
                stdout.flush()
            return real_popen([sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with mock.patch("subprocess.run", side_effect=_fast_run), mock.patch("subprocess.Popen", side_effect=_quick_popen):
            out2 = real_drv2.run_remote_compute(
                {"vm_session_id": "s2"}, {"server_cert_pem": "C", "server_cert_sha256": "0" * 64, "relay_endpoint_ref": {"host": "127.0.0.1", "port": 1}},
                {"session_marker": "o60_drain_err", "bundle_tar": str(self.bundle_tar), "bundle_sha256": self.bundle_sha, "remote_runner_path": str(PKG / "d3_remote_runner.py"), "remote_runner_sha256": sha256_file(PKG / "d3_remote_runner.py"), "preserve_dir": str(pres2), "ssh_client": object(), "tech_control_probe": True, "final_ack_drain_timeout_sec": 0.2},
            )
        self.assertEqual(out2["adapter_control_evidence"]["final_ack_drain_error"], "ConnectionResetError")
        self.assertFalse(out2["adapter_control_evidence"]["final_ack_terminal_seen"])

        # 3) Downgrade pause after stop rejected!
        pres3 = d / "pres_down"
        pres3.mkdir(parents=True, exist_ok=True)
        real_drv3 = self._load_real_driver(d, wr / "d3", tls_d / "d3", st_d / "d3")
        pushed3: list[dict[str, Any]] = []
        real_drv3._push_ctrl_cmd_over_ssh = lambda ssh, sm, c: (pushed3.append(dict(c)), True)[1]
        real_drv3._read_ctrl_acks_over_ssh = lambda ssh, sm: {"ack_history": [], "last_ack": None}
        def _down_popen(cmd, stdout=None, stderr=None, **kw):
            write_d3_control_command(preserve_dir=pres3, session_marker="o60_down", action="stop", ttl_sec=60.0)
            def _write_downgrade():
                time.sleep(0.08)
                (pres3 / "d3_control_cmd.json").write_text(json.dumps({
                    "session_marker": "o60_down", "seq": 2, "command_id": "raw_pause_2",
                    "action": "pause", "issued_utc": now_s, "expires_utc": "",
                }), encoding="utf-8")
            threading.Thread(target=_write_downgrade, daemon=True).start()
            return real_popen([sys.executable, "-c", "import time; time.sleep(0.30)"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with mock.patch("subprocess.run", side_effect=_fast_run), mock.patch("subprocess.Popen", side_effect=_down_popen):
            real_drv3.run_remote_compute(
                {"vm_session_id": "s3"}, {"server_cert_pem": "C", "server_cert_sha256": "0" * 64, "relay_endpoint_ref": {"host": "127.0.0.1", "port": 1}},
                {"session_marker": "o60_down", "bundle_tar": str(self.bundle_tar), "bundle_sha256": self.bundle_sha, "remote_runner_path": str(PKG / "d3_remote_runner.py"), "remote_runner_sha256": sha256_file(PKG / "d3_remote_runner.py"), "preserve_dir": str(pres3), "ssh_client": object(), "tech_control_probe": True, "ctrl_poll_interval_sec": 0.03, "final_ack_drain_timeout_sec": 0.1},
            )
        st3 = json.loads((pres3 / "d3_control_status.json").read_text(encoding="utf-8"))
        self.assertEqual([c["action"] for c in pushed3], ["stop"])
        self.assertGreaterEqual(int(st3["downgrade_rejected_count"]), 1)

        # 4) Tech-probe 6-key independent config flows through real `d3_attended_entry.main()` CLI!
        bad_cfg = d / "bad_5key.json"
        bad_cfg.write_text(json.dumps({"env_txt_path": str(self.kh), "mirror_module_root": str(d), "stage_dir": "/tmp/s", "colab_bin": "colab", "remote_work_root": "/tmp/w"}), encoding="utf-8")
        ap = Path(self.pa_dir) / "raksmart_d3_adapter.py"
        rc_bad = entry_main([
            "--mode", "attended-tech-control-live", "--bundle", str(self.bundle_tar), "--expected-bundle-sha256", self.bundle_sha,
            "--preserve-dir", str(d / "cli_bad"), "--session-marker", "o60_cli_bad",
            "--driver-adapter-path", str(ap), "--expected-driver-sha256", sha256_file(ap),
            "--private-config-path", str(bad_cfg), "--known-hosts-path", str(self.kh),
            "--confirm-attended-live", "--confirm-daytime-authorized",
        ])
        self.assertEqual(rc_bad, 2)
        rb_j = json.loads((d / "cli_bad" / "d3_orchestration_receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(rb_j["failed_stage"], "driver_and_config_validate")
        self.assertIn("remote_tls_dir", str(rb_j["issues"]))

        # Valid 6-key config passes Stage 2 (no v18/model required!) and stops cleanly at mocked Stage 3 SSH failure!
        good_cfg = d / "good_6key.json"
        good_cfg.write_text(json.dumps({"env_txt_path": str(self.kh), "mirror_module_root": str(d), "stage_dir": "/tmp/s", "colab_bin": "colab", "remote_work_root": "/tmp/w", "remote_tls_dir": "/tmp/t"}), encoding="utf-8")
        def _wrapped_load(adapter_path, *, expected_sha256=None, factory_kwargs=None):
            drv_g, prov_g = load_driver_adapter(adapter_path, expected_sha256=expected_sha256, factory_kwargs=factory_kwargs)
            drv_g.connect_ssh_pinned = lambda **kw: (_ for _ in ()).throw(ConnectionResetError("offline_test_no_ssh"))
            return drv_g, prov_g
        with mock.patch("d3_attended_entry.load_driver_adapter", side_effect=_wrapped_load):
            rc_g = entry_main([
                "--mode", "attended-tech-control-live", "--bundle", str(self.bundle_tar), "--expected-bundle-sha256", self.bundle_sha,
                "--preserve-dir", str(d / "cli_good"), "--session-marker", "o60_cli_good",
                "--driver-adapter-path", str(ap), "--expected-driver-sha256", sha256_file(ap),
                "--private-config-path", str(good_cfg), "--known-hosts-path", str(self.kh),
                "--confirm-attended-live", "--confirm-daytime-authorized",
            ])
        self.assertEqual(rc_g, 2)
        rg_j = json.loads((d / "cli_good" / "d3_orchestration_receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(rg_j["failed_stage"], "ssh_and_stage_preflight")  # Passed Stage 2 without v18/model!


if __name__ == "__main__":
    unittest.main()
