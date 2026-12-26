"""Order 58 offline regression suite:
1. Model-free, subject-free bounded technical control round-trip probe (real local mTLS loopback
   + `python -I` empty compute dir with zero base model/v18/repo PYTHONPATH + full Stages 1..10).
2. Negative tech-probe guarantees: no command, failed ack, control-channel loss, policy refusals,
   cleanup never bypassed, and gate strictly rejects technical probe receipts.
3. Formal phase2 control_channel_lost honesty (cooperative, forced-reap, completed_ok + CLI rc=2).
4. Early rc=2 exit with internet.sqlite3 only keeps archive_state='no_archive_yet' and separates
   control_db_state vs subject_archive_state; preserves verified inference_called verbatim.
5. stop_owned_vm non-zero rc alert kept strictly separate from post-usage/unknown_billing_alert.
6. Private adapter v1.3.0 tech-probe config/relay/symlink/summary-marker checks (env-injected dir).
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
import sqlite3
import ssl
import subprocess
import sys
import tarfile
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
from d3_driver_contract import evaluate_dual_gate_entry, sha256_file
from d3_remote_runner import execute_d3_remote_session, execute_d3_tech_control_probe
from deploy_control import build_deploy_bundle
import test_r18_order54_d3_attended_drill as t18

PRIVATE_ADAPTER_DIR_ENV = "ZB02_TEST_ADAPTER_DIR"


def _make_v18(p: Path) -> Path:
    import io
    with tarfile.open(str(p), "w:gz") as tf:
        for nm, ct in (("adapter_config.json", b"{}"), ("adapter_model.safetensors", b"SIM58")):
            ti = tarfile.TarInfo(nm)
            ti.size = len(ct)
            tf.addfile(ti, io.BytesIO(ct))
    return p


def _make_loopback_mtls_certs(tls_dir: Path) -> dict[str, Any]:
    """Generate ephemeral loopback ECDSA P-256 server+client certs purely in temp dir."""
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
        sha = hashlib.sha256(c.public_bytes(serialization.Encoding.DER)).hexdigest()
        return cp, kp, sha

    sc_pem, sk_pem, s_sha = _gen("zb58-srv", ExtendedKeyUsageOID.SERVER_AUTH, True)
    cc_pem, ck_pem, c_sha = _gen("zb58-cli", ExtendedKeyUsageOID.CLIENT_AUTH, False)
    (tls_dir / "srv.crt").write_bytes(sc_pem)
    (tls_dir / "srv.key").write_bytes(sk_pem)
    (tls_dir / "client.crt").write_bytes(cc_pem)
    (tls_dir / "client.key").write_bytes(ck_pem)
    return {
        "server_cert_pem": sc_pem.decode("ascii"),
        "server_cert_sha256": s_sha,
        "client_cert_pem": cc_pem.decode("ascii"),
        "client_cert_sha256": c_sha,
    }


class _LoopbackTechRelay:
    """Minimal in-process 127.0.0.1:0 mTLS server matching hardened_mtls_relay tech_control_probe routes."""

    def __init__(self, *, tls_dir: Path, certs: dict[str, Any], out_dir: Path, session_marker: str, fail_ack: bool = False) -> None:
        self.tls_dir = tls_dir
        self.certs = certs
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.session_marker = session_marker
        self.fail_ack = fail_ack
        self.cmd_obj: dict[str, Any] = {"session_tag": session_marker, "seq": 0, "action": "none"}
        self.acks: list[dict[str, Any]] = []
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
        self.sock.listen(8)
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
                cs, _addr = self.sock.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._handle, args=(cs,), daemon=True).start()

    def _send(self, ss: ssl.SSLSocket, code: int, reason: str, obj: dict[str, Any]) -> None:
        b = json.dumps(obj, ensure_ascii=True).encode("utf-8")
        ss.sendall(
            f"HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {len(b)}\r\nConnection: close\r\n\r\n".encode("ascii") + b
        )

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
                with self.lock:
                    cobj = dict(self.cmd_obj)
                self._send(ss, 200, "OK", cobj)
                return
            if target == "/ctrl/ack" and method == "PUT":
                clen = int(hdrs["content-length"])
                body = rest[:clen]
                while len(body) < clen:
                    body += ss.recv(min(4096, clen - len(body)))
                if self.fail_ack:
                    self._send(ss, 500, "Internal Error", {"ok": False, "error": "injected_ack_fail"})
                    return
                ack = json.loads(body.decode("utf-8"))
                with self.lock:
                    self.acks.append(ack)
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
                (self.out_dir / "tech_control_probe.json").write_bytes(body)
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


class TestOrder58TechControlAndPhase2Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="zb58_cls_")
        cls.base = Path(cls._td.name)
        cls.bundle_tar = cls.base / "order58_bundle.tar.gz"
        cls.bundle_mf = cls.base / "order58_manifest.json"
        binfo = build_deploy_bundle(out_tar=cls.bundle_tar, out_manifest=cls.bundle_mf)
        cls.bundle_sha = binfo["tar_sha256"]
        cls.kh = cls.base / "mock_kh"
        cls.kh.write_text("mock_pin\n", encoding="utf-8")
        cls.v18 = _make_v18(cls.base / "sim_v18.tar.gz")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_01_mtls_loopback_empty_dir_tech_control_probe_full_chain(self) -> None:
        d = self.base / "t01_mtls"
        d.mkdir(parents=True, exist_ok=True)
        tls_dir = d / "tls"
        certs = _make_loopback_mtls_certs(tls_dir)
        remote_disk = d / "remote_disk"
        session_marker = "tech58_loop_01"
        relay = _LoopbackTechRelay(
            tls_dir=tls_dir, certs=certs, out_dir=remote_disk / session_marker, session_marker=session_marker
        )
        relay.start()
        try:
            iso_env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "HOME")}
            iso_env["PYTHONNOUSERSITE"] = "1"
            work_root = d / "empty_vm_work"
            work_root.mkdir(parents=True, exist_ok=True)
            dst_tar = work_root / "code_bundle.tar.gz"
            dst_runner = work_root / "d3_remote_runner.py"
            shutil.copy2(self.bundle_tar, dst_tar)
            shutil.copy2(PKG / "d3_remote_runner.py", dst_runner)
            tcfg = tls_dir / "transfer_cfg.json"
            tcfg.write_text(
                json.dumps({
                    "server_host": "127.0.0.1",
                    "server_port": relay.port,
                    "server_cert_pem": certs["server_cert_pem"],
                    "server_cert_sha256": certs["server_cert_sha256"],
                }),
                encoding="utf-8",
            )
            pres = d / "preserve"
            probe_holder: dict[str, Any] = {}

            class _LoopbackTechDriver(t18._SimulatedD3Driver):
                def run_remote_compute(self, vm_info, relay_info, plan, control_callback=None):
                    self.events.append("remote_run")
                    run_started_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    dispatched_cmds: list[dict[str, Any]] = []
                    cmd = [
                        sys.executable, "-I", "-B", "-X", "utf8", str(dst_runner),
                        "--tech-control-probe",
                        "--tech-probe-max-wait-sec", "8.0",
                        "--ctrl-poll-interval-sec", "0.05",
                        "--expected-control-action", "pause",
                        "--work-root", str(work_root),
                        "--bundle-tar", str(dst_tar),
                        "--expected-bundle-sha256", plan["bundle_sha256"],
                        "--tls-dir", str(tls_dir),
                        "--transfer-cfg-path", str(tcfg),
                        "--session-marker", plan["session_marker"],
                    ]
                    pr = subprocess.Popen(cmd, cwd=str(work_root), env=iso_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    # Wait for REAL remote `tech_probe_running` ack before issuing Windows pause command!
                    t_w = time.monotonic()
                    saw_running = False
                    while time.monotonic() - t_w < 5.0 and pr.poll() is None:
                        with relay.lock:
                            if any(a.get("stage") == "tech_probe_running" for a in relay.acks):
                                saw_running = True
                                break
                        time.sleep(0.03)
                    probe_holder["saw_running_ack"] = saw_running
                    disp_mono = None
                    disp_utc = None
                    first_resp_utc = None
                    app_seen_utc = None
                    resp_rtt_ms = None
                    if saw_running:
                        cmd_rec = write_d3_control_command(
                            preserve_dir=pres, session_marker=plan["session_marker"], action="pause", ttl_sec=60.0
                        )
                        disp_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        disp_mono = time.monotonic()
                        probe_holder["dispatched_utc"] = disp_utc
                        dispatched_cmds.append({
                            "session_marker": cmd_rec["session_marker"],
                            "seq": cmd_rec["seq"],
                            "command_id": cmd_rec["command_id"],
                            "requested_action": cmd_rec["requested_action"],
                            "action": cmd_rec["action"],
                            "issued_utc": cmd_rec["issued_utc"],
                            "expires_utc": cmd_rec["expires_utc"],
                            "dispatched_utc": disp_utc,
                        })
                        with relay.lock:
                            relay.cmd_obj = dict(cmd_rec)
                        t_ack = time.monotonic()
                        while time.monotonic() - t_ack < 5.0 and pr.poll() is None:
                            with relay.lock:
                                for a in relay.acks:
                                    if a.get("seq") == cmd_rec["seq"] and a.get("command_id") == cmd_rec["command_id"] and a.get("stage") in ("received", "applied"):
                                        if first_resp_utc is None:
                                            first_resp_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                                            resp_rtt_ms = round((time.monotonic() - disp_mono) * 1000.0, 2)
                                        if a.get("stage") == "applied" and app_seen_utc is None:
                                            app_seen_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                            if app_seen_utc is not None:
                                break
                            time.sleep(0.02)
                    so, se = pr.communicate(timeout=10.0)
                    probe_holder["runner_rc"] = pr.returncode
                    probe_holder["runner_stderr"] = se
                    with relay.lock:
                        acks_snap = [dict(a) for a in relay.acks]
                    if disp_mono is not None and app_seen_utc is None:
                        for a in acks_snap:
                            if a.get("seq") == dispatched_cmds[-1]["seq"] and a.get("command_id") == dispatched_cmds[-1]["command_id"] and a.get("stage") in ("received", "applied"):
                                if first_resp_utc is None:
                                    first_resp_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                                    resp_rtt_ms = round((time.monotonic() - disp_mono) * 1000.0, 2)
                                if a.get("stage") == "applied":
                                    app_seen_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    st_obj = {
                        "session_marker": plan["session_marker"],
                        "run_started_utc": run_started_utc,
                        "dispatched_seq": dispatched_cmds[-1]["seq"] if dispatched_cmds else 0,
                        "dispatched_action": dispatched_cmds[-1]["action"] if dispatched_cmds else "none",
                        "dispatched_command_id": dispatched_cmds[-1]["command_id"] if dispatched_cmds else "",
                        "dispatched_commands": dispatched_cmds,
                        "dispatched_utc": disp_utc,
                        "first_response_ack_utc": first_resp_utc,
                        "applied_ack_seen_utc": app_seen_utc,
                        "response_roundtrip_ms": resp_rtt_ms,
                        "final_ack_terminal_seen": app_seen_utc is not None,
                        "dispatch_errors": 0,
                        "relay_acks_observed": acks_snap,
                        "stale_or_preexisting_acks": [],
                        "last_ack": acks_snap[-1] if acks_snap else None,
                    }
                    pres.mkdir(parents=True, exist_ok=True)
                    (pres / "d3_control_status.json").write_text(json.dumps(st_obj, ensure_ascii=False, indent=2), encoding="utf-8")
                    lines = [ln for ln in (so or "").splitlines() if "ZB02_D3_TECH_PROBE_SUMMARY=" in ln]
                    parsed = json.loads(lines[-1].split("ZB02_D3_TECH_PROBE_SUMMARY=", 1)[1])
                    parsed["adapter_control_evidence"] = st_obj
                    return parsed

            ev: list[str] = []
            drv = _LoopbackTechDriver(
                work_root=work_root, remote_disk_root=remote_disk, model_dir=d / "no_model",
                adapter_dir=d / "no_adapter", v18_src_tar=self.v18, events=ev,
            )
            res = run_d3_attended_pipeline(
                mode="offline_tech_control_sim",
                bundle_tar=self.bundle_tar,
                expected_bundle_sha256=self.bundle_sha,
                preserve_dir=pres,
                session_marker=session_marker,
                known_hosts_path=self.kh,
                driver=drv,
                tech_probe_max_wait_sec=8.0,
                expected_control_action="pause",
            )
            self.assertTrue(probe_holder.get("saw_running_ack"), probe_holder)
            self.assertEqual(probe_holder.get("runner_rc"), 0, probe_holder)
            self.assertEqual(res["status_bucket"], "tech_control_probe_verified_sim", res)
            self.assertTrue(res["ok"])
            self.assertFalse(res["real_machine_executed"])
            self.assertFalse(res["real_run_succeeded"])
            self.assertFalse(res["real_9b_delegation_verified"])
            self.assertFalse(res["weights_fetched"])
            self.assertFalse(res["model_loaded"])
            self.assertFalse(res["inference_called"])
            self.assertFalse(res["web_fetched"])
            self.assertFalse(res["subject_archive_created"])
            self.assertFalse(res["natural_memory_written"])
            self.assertEqual(res["archive_state"], "no_archive_yet")
            self.assertEqual(res["control_db_state"], "absent")
            self.assertEqual(res["subject_archive_state"], "no_archive_yet")
            self.assertEqual(res["publish_status_release"], "not_applicable_tech_probe")
            self.assertEqual(res["publish_status_research_closeout"], "not_applicable_tech_probe")
            self.assertEqual(relay.get_obj_attempts, 0)
            self.assertFalse((work_root / "run_out" / "home").exists())
            self.assertFalse((work_root / "no_model").exists())
            self.assertTrue(res["stop_gate"]["allow_normal_stop"])
            self.assertEqual(res["reclaim_status"], "verified_reclaimed")
            self.assertLess(ev.index("remote_stat"), ev.index("signal_pid"))
            self.assertLess(ev.index("remote_stat"), ev.index("vm_stop"))
            cr = res["control_receipt"]
            self.assertIsNotNone(cr["issued_utc"])
            self.assertIsNotNone(cr["received"])
            self.assertIsNotNone(cr["applied"])
            self.assertIsNotNone(cr["ack_received_utc"])
            self.assertIsNotNone(cr["ack_applied_utc"])
            self.assertGreaterEqual(int(cr["ctrl_polls_ok"]), 1)
            self.assertGreaterEqual(int(cr["ack_ok_count"]), 3)
            self.assertEqual(int(cr["ack_fail_count"]), 0)
            # Gate strictly rejects technical probe receipts!
            ev_g = evaluate_dual_gate_entry("release", {**res, "rc": 0, "allowed": True, "verdict": "ALLOW_RELEASE"})
            self.assertFalse(ev_g["valid"])
            self.assertEqual(ev_g["semantic_status"], "invalid_technical_probe_not_gate_evidence")
        finally:
            relay.stop()

    def test_02_tech_probe_negatives_and_cleanup_never_bypassed(self) -> None:
        d = self.base / "t02_neg"
        d.mkdir(parents=True, exist_ok=True)
        remote_disk = d / "remote_disk"

        # 1) NO command sent -> MUST fail with no_control_command_received AND still clean up VM!
        def _mk_probe_drv(name: str, poll_fn, ack_fn, extra_run_exc: bool = False):
            ev: list[str] = []
            class _D(t18._SimulatedD3Driver):
                def run_remote_compute(self, vm_info, relay_info, plan, control_callback=None):
                    if extra_run_exc:
                        raise RuntimeError("tech_probe_outer_boom")
                    sdir = self.remote_disk_root / plan["session_marker"]
                    sdir.mkdir(parents=True, exist_ok=True)
                    return execute_d3_tech_control_probe(
                        work_root=self.work_root, bundle_tar=Path(plan["bundle_tar"]),
                        expected_bundle_sha256=plan["bundle_sha256"], session_marker=plan["session_marker"],
                        max_wait_sec=0.6, ctrl_poll_interval_sec=0.05,
                        transfer_put_fn=lambda n, src: (
                            (sdir / n).write_bytes(src.read_bytes()) and None
                            or {"object": n, "bytes": (sdir / n).stat().st_size, "sha256": sha256_file(sdir / n), "http_status": 201}
                        ),
                        control_poll_fn=poll_fn,
                        control_ack_fn=ack_fn,
                    )
            return _D(work_root=d / f"w_{name}", remote_disk_root=remote_disk, model_dir=d / "m", adapter_dir=d / "a", v18_src_tar=self.v18, events=ev)

        drv_no = _mk_probe_drv("nocmd", lambda: None, lambda a: {"ok": True})
        res_no = run_d3_attended_pipeline(
            mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "p_no", session_marker="tech58_nocmd", known_hosts_path=self.kh, driver=drv_no,
        )
        self.assertFalse(res_no["ok"])
        self.assertEqual(res_no["status_bucket"], "tech_control_probe_failed")
        self.assertEqual(res_no["failed_stage"], "no_control_command_received")
        self.assertTrue(res_no["vm_stop_called"])
        self.assertEqual(res_no["reclaim_status"], "verified_reclaimed")

        # 2) Valid command received BUT ack fails -> MUST fail control_ack_failed AND still clean up VM!
        cmd_ok = {"session_marker": "tech58_ackfail", "seq": 1, "command_id": "c1", "action": "stop", "issued_utc": "2026-12-26T00:00:00Z", "expires_utc": ""}
        drv_af = _mk_probe_drv("ackfail", lambda: cmd_ok, lambda a: {"ok": False, "http_status": 500})
        res_af = run_d3_attended_pipeline(
            mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "p_af", session_marker="tech58_ackfail", known_hosts_path=self.kh, driver=drv_af,
        )
        self.assertFalse(res_af["ok"])
        self.assertEqual(res_af["status_bucket"], "tech_control_probe_failed")
        self.assertEqual(res_af["failed_stage"], "control_ack_failed")
        self.assertTrue(res_af["vm_stop_called"])
        self.assertEqual(res_af["reclaim_status"], "verified_reclaimed")

        # 3) Control channel poll loss -> fails closed AND still cleans up VM!
        def _dead():
            raise ConnectionResetError("ctrl_gone")
        drv_cl = _mk_probe_drv("ctrlloss", _dead, lambda a: {"ok": True})
        res_cl = run_d3_attended_pipeline(
            mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "p_cl", session_marker="tech58_closs", known_hosts_path=self.kh, driver=drv_cl,
        )
        self.assertFalse(res_cl["ok"])
        self.assertEqual(res_cl["failed_stage"], "control_channel_lost")
        self.assertTrue(res_cl["control_receipt"]["control_channel_lost"])
        self.assertTrue(res_cl["vm_stop_called"])
        self.assertEqual(res_cl["reclaim_status"], "verified_reclaimed")

        # 4) Exception inside tech probe run -> cleanup STILL runs!
        drv_ex = _mk_probe_drv("boom", lambda: None, lambda a: {"ok": True}, extra_run_exc=True)
        res_ex = run_d3_attended_pipeline(
            mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "p_ex", session_marker="tech58_boom", known_hosts_path=self.kh, driver=drv_ex,
        )
        self.assertFalse(res_ex["ok"])
        self.assertTrue(res_ex["vm_stop_called"])
        self.assertEqual(res_ex["reclaim_status"], "verified_reclaimed")

        # 5) Policy guards: attended-tech-control-live requires explicit flags; forbids public payload; rejects sim driver!
        pr_live = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(PKG / "d3_attended_entry.py"), "--mode", "attended-tech-control-live", "--bundle", str(self.bundle_tar), "--expected-bundle-sha256", self.bundle_sha, "--preserve-dir", str(d / "plive"), "--session-marker", "tech58_live_ref"],
            capture_output=True, text=True,
        )
        self.assertEqual(pr_live.returncode, 2)
        self.assertEqual(json.loads(pr_live.stdout)["failed_stage"], "policy_guard")

        res_pay = run_d3_attended_pipeline(
            mode="offline_tech_control_sim", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "ppay", session_marker="tech58_pay_ref", public_payload_dir=d,
        )
        self.assertFalse(res_pay["ok"])
        self.assertIn("tech_control_probe_forbids_public_payload_dir", res_pay["issues"])

        res_sl = run_d3_attended_pipeline(
            mode="attended_tech_control_live", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "psl", session_marker="tech58_simlive", known_hosts_path=self.kh,
            driver=drv_no, confirm_attended_live=True, confirm_daytime_authorized=True,
        )
        self.assertFalse(res_sl["ok"])
        self.assertIn("attended_live_rejects_simulated_or_incapable_driver", res_sl["issues"])

    def test_03_phase2_ctrl_loss_rc2_internet_only_and_stop_rc_vs_billing_alerts(self) -> None:
        d = self.base / "t03"
        d.mkdir(parents=True, exist_ok=True)

        def _get(n, dst, eb, es):
            dst.write_bytes(self.v18.read_bytes())
            return {"object": n, "bytes": self.v18.stat().st_size, "sha256": sha256_file(dst)}

        def _put(n, src):
            return {"object": n, "bytes": src.stat().st_size, "sha256": sha256_file(src), "http_status": 201}

        def _base(mp, ap, mf):
            mf.write_text("{}")
            return {"ok": True, "manifest_sha256": "x"}

        # A) Phase 2 control_channel_lost on BOTH cooperative, forced reap, AND completed_ok!
        for case_name, forced_act, rc_val, so in (
            ("p2_coop", None, 0, {"phase": "phase2", "paused_by_control": True, "control_signal": "pause", "exit_reason": "cooperative_control_exit"}),
            ("p2_reap", "interrupted_by_control_reaped:pause", -15, {}),
            ("p2_done", None, 0, {"phase": "phase2", "attached": {"mode": "resumed"}}),
        ):
            def _mk_ph(fa, rv, sm):
                def _ph(ph, ctx):
                    lp = ctx["out_dir"] / f"{ph}.log"
                    sp = ctx["out_dir"] / f"summary_{ph}.json"
                    lp.parent.mkdir(parents=True, exist_ok=True)
                    if ph == "phase1":
                        s1 = {"phase": "phase1", "attached": {"mode": "created"}}
                        lp.write_text("ok\n", encoding="utf-8")
                        sp.write_text(json.dumps(s1), encoding="utf-8")
                        return {"pid": 3001, "rc": 0, "elapsed_sec": 0.01, "log_path": lp, "summary_path": sp, "summary": s1}
                    for _ in range(4):
                        ctx["poll_control"]()
                    lp.write_text("p2\n", encoding="utf-8")
                    if sm:
                        sp.write_text(json.dumps(sm), encoding="utf-8")
                    return {"pid": 3002, "rc": rv, "elapsed_sec": 0.01, "log_path": lp, "summary_path": sp, "summary": sm, "forced_action": fa}
                return _ph

            pstate = {"n": 0}
            def _poll():
                pstate["n"] += 1
                if pstate["n"] <= 2:
                    return None
                raise ConnectionResetError("p2_relay_lost")

            rr = execute_d3_remote_session(
                work_root=d / case_name, bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
                model_dir=d / "m", adapter_dir=d / "a", expected_v18_bytes=self.v18.stat().st_size,
                expected_v18_sha256="0" * 64, max_consecutive_ctrl_poll_errors=3,
                transfer_get_fn=_get, transfer_put_fn=_put, baseline_verify_fn=_base,
                phase_runner_fn=_mk_ph(forced_act, rc_val, so), control_poll_fn=_poll,
            )
            self.assertTrue(rr["control_state"]["control_channel_lost"], case_name)
            self.assertEqual(rr["diagnostic_status"], "failed", case_name)
            self.assertEqual(rr["failed_stage"], "control_channel_lost", case_name)
            self.assertEqual(rr["error"], "control_channel_lost_bounded_protect", case_name)

        # B) Early rc=2 exit with ONLY internet.sqlite3 (no subject DB!) -> control_db_state vs subject_archive_state!
        for case_name, inf_payload, exp_inf in (("inet_only_false", False, False), ("inet_only_missing", "OMIT", None)):
            def _ph_i(ph, ctx, _ip=inf_payload):
                home = ctx["home_dir"]
                home.mkdir(parents=True, exist_ok=True)
                c = sqlite3.connect(str(home / "internet.sqlite3"))
                c.execute("CREATE TABLE runtime_state(key TEXT PRIMARY KEY, value_text TEXT, updated_utc TEXT)")
                c.execute("CREATE TABLE pending_subject_queue(status TEXT)")
                c.execute("INSERT INTO runtime_state VALUES('pause_requested','1','2026-12-26T00:00:00Z')")
                c.commit()
                c.close()
                lp = ctx["out_dir"] / f"{ph}.log"
                lp.parent.mkdir(parents=True, exist_ok=True)
                obj = {"phase": ph, "status": "blocked_by_user_control", "control": "pause", "archive_state": "no_archive_yet"}
                if _ip != "OMIT":
                    obj["inference_called"] = _ip
                lp.write_text(json.dumps(obj) + "\n", encoding="utf-8")
                return {"pid": 3010, "rc": 2, "elapsed_sec": 0.01, "log_path": lp, "summary_path": ctx["out_dir"] / f"summary_{ph}.json", "summary": {}}

            rr_i = execute_d3_remote_session(
                work_root=d / case_name, bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
                model_dir=d / "m", adapter_dir=d / "a", expected_v18_bytes=self.v18.stat().st_size,
                expected_v18_sha256="0" * 64, transfer_get_fn=_get, transfer_put_fn=_put,
                baseline_verify_fn=_base, phase_runner_fn=_ph_i,
            )
            self.assertEqual(rr_i["dual_db_backup_status"], "internet_only")
            self.assertEqual(rr_i["control_db_state"], "backed_up")
            self.assertEqual(rr_i["subject_archive_state"], "no_archive_yet")
            self.assertEqual(rr_i["archive_state"], "no_archive_yet")
            self.assertEqual(rr_i["inference_called"], exp_inf)

        # C) stop_owned_vm non-zero rc AND post_usage exception keep SEPARATE alerts!
        class _StopRc1AndBillBoom(t18._SimulatedD3Driver):
            def stop_owned_vm(self, vm_info, session_marker):
                self.vm_stop_calls += 1
                return {"stop_called": True, "rc": 1, "vm_session_id": vm_info["vm_session_id"]}

        drv_sb = _StopRc1AndBillBoom(
            work_root=d / "wsb", remote_disk_root=d / "rsb", model_dir=d / "m", adapter_dir=d / "a",
            v18_src_tar=self.v18, events=[], post_stop_query_raises=True,
        )
        res_sb = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "psb", session_marker="s58_stop_bill", known_hosts_path=self.kh, driver=drv_sb,
        )
        self.assertFalse(res_sb["ok"])
        self.assertEqual(res_sb["status_bucket"], "failed_with_checkpoint")
        self.assertIn("owned_vm_stop_nonzero_rc:1", res_sb["alerts"])
        self.assertIn("unknown_billing_alert", res_sb["alerts"])

        # D) Private adapter v1.3.0 tech-probe config / relay / summary tag checks (env-injected dir only)
        pa_env = os.environ.get(PRIVATE_ADAPTER_DIR_ENV, "").strip()
        if pa_env and Path(pa_env).is_dir():
            if pa_env not in sys.path:
                sys.path.insert(0, pa_env)
            import raksmart_d3_adapter as adp
            spec = json.loads((Path(pa_env) / "ADAPTER_PROTOCOL_SPEC.json").read_text(encoding="utf-8"))
            self.assertEqual(adp.ADAPTER_VERSION, "1.5.0")
            self.assertEqual(adp.ADAPTER_VERSION, spec["files"]["raksmart_d3_adapter.py"]["driver_version"])
            dobj = adp.RaksmartColabD3Driver()
            tp_cfg_p = d / "tp_cfg.json"
            tp_cfg_p.write_text(json.dumps({
                "env_txt_path": str(self.kh),
                "mirror_module_root": str(d),
                "stage_dir": "/tmp/st",
                "colab_bin": "colab_mock",
                "remote_work_root": "/tmp/wr",
                "remote_tls_dir": "/tmp/tls",
            }), encoding="utf-8")
            dobj._private_config_path = str(tp_cfg_p)
            self.assertTrue(dobj.validate_runtime_config({"tech_control_probe": True})["ok"])
            dobj._cfg_cache = None
            self.assertFalse(dobj.validate_runtime_config({"tech_control_probe": False})["ok"])


if __name__ == "__main__":
    unittest.main()
