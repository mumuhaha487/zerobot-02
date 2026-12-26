"""100% offline drill & fault-injection tests for Order 54 attended D3 entrypoint.

- ZERO external network, ZERO SSH, ZERO Colab VM, ZERO real model, ZERO credential reads.
- Swaps ONLY the outermost I/O layer of the exact same `d3_attended_entry` + `d3_remote_runner` chain.
- Uses an isolated 127.0.0.1:0 loopback HTTP server with synthetic Chinese pages for payload fetch tests.
"""
from __future__ import annotations

import hashlib
import http.server
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from typing import Any, Callable
import urllib.request

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14 = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from d3_attended_entry import prepare_public_payload_from_fetcher, run_d3_attended_pipeline
from d3_driver_contract import (
    PROTOCOL_SCHEMA,
    load_driver_adapter,
    parse_linux_proc_stat_start_ticks,
    sha256_file,
    validate_public_payload_dir,
)
from d3_remote_runner import execute_d3_remote_session
from deploy_control import build_deploy_bundle


class _SimulatedD3Driver:
    """Outermost-I/O simulator driving real `execute_d3_remote_session` (strictly is_simulated_io=True)."""

    def __init__(
        self,
        *,
        work_root: Path,
        remote_disk_root: Path,
        model_dir: Path,
        adapter_dir: Path,
        v18_src_tar: Path,
        events: list[str],
        ssh_connect_failures_before_ok: int = 0,
        stat_failures_before_ok: int = 0,
        stat_missing_on_first_n: int = 0,
        persistent_missing_remote_obj: str | None = None,
        relay_proc_tamper: dict[str, Any] | None = None,
        vm_owner_mismatch: bool = False,
        post_stop_still_active: bool = False,
        post_stop_rate: float = 0.0,
        post_stop_query_raises: bool = False,
        baseline_ok: bool = True,
        remote_exception: bool = False,
        remote_control_sequence: list[str | None] | None = None,
        stage_ok: bool = True,
        dual_gate_mock_verdicts: dict[str, dict[str, Any]] | None = None,
        leak_secret_in_stage_check: bool = False,
    ) -> None:
        self.work_root = work_root
        self.remote_disk_root = remote_disk_root
        self.remote_disk_root.mkdir(parents=True, exist_ok=True)
        self.model_dir = model_dir
        self.adapter_dir = adapter_dir
        self.v18_src_tar = v18_src_tar
        self.events = events
        self.ssh_connect_failures_before_ok = ssh_connect_failures_before_ok
        self.stat_failures_before_ok = stat_failures_before_ok
        self.stat_missing_on_first_n = stat_missing_on_first_n
        self.persistent_missing_remote_obj = persistent_missing_remote_obj
        self.relay_proc_tamper = relay_proc_tamper
        self.vm_owner_mismatch = vm_owner_mismatch
        self.post_stop_still_active = post_stop_still_active
        self.post_stop_rate = post_stop_rate
        self.post_stop_query_raises = post_stop_query_raises
        self.baseline_ok = baseline_ok
        self.remote_exception = remote_exception
        self.remote_control_sequence = list(remote_control_sequence or [])
        self.stage_ok = stage_ok
        self.dual_gate_mock_verdicts = dual_gate_mock_verdicts
        self.leak_secret_in_stage_check = leak_secret_in_stage_check
        self.ssh_calls = 0
        self.stat_calls = 0
        self.usage_calls = 0
        self.killed_pids: list[int] = []
        self.phase_calls: list[str] = []
        self.active_vms: list[str] = []
        self.vm_stop_calls = 0
        self.balance = 100.0
        self.last_session_marker = ""
        self.last_vm_session_id = ""

    def describe_driver(self) -> dict[str, Any]:
        return {
            "protocol_schema": PROTOCOL_SCHEMA,
            "driver_kind": "offline_simulated_io_test",
            "driver_id": "sim_d3_driver",
            "driver_version": "1.0.0-sim",
            "driver_source_sha256": None,
            "is_simulated_io": True,
            "real_external_capable": False,
            "requires_private_config": False,
        }

    def validate_runtime_config(self, plan: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "issues": []}

    def connect_ssh_pinned(self, *, keepalive_sec: int, host_key_policy: str, known_hosts_path: str) -> Any:
        assert keepalive_sec == 30
        assert host_key_policy == "RejectPolicy"
        self.events.append("ssh_connect")
        self.ssh_calls += 1
        if self.ssh_calls <= self.ssh_connect_failures_before_ok:
            raise ConnectionResetError("simulated_ssh_drop")
        return {"conn_seq": self.ssh_calls}

    def check_remote_stage_and_direct_ready(self, ssh_client: Any, plan: dict[str, Any]) -> dict[str, Any]:
        self.events.append("stage_check")
        res: dict[str, Any] = {
            "ok": self.stage_ok,
            "direct_transfer_ready": self.stage_ok,
            "free_bytes": 100 * 1024 * 1024 * 1024,
            "issues": [] if self.stage_ok else ["simulated_stage_not_ready"],
        }
        if self.leak_secret_in_stage_check:
            res["password"] = "SHOULD_BE_STRIPPED"
            res["server_host"] = "198.51.100.99"
        return res

    def snapshot_compute_usage(self) -> dict[str, Any]:
        self.usage_calls += 1
        if self.usage_calls == 1:
            self.events.append("pre_usage")
            return {"active_sessions": list(self.active_vms), "active_assignments": len(self.active_vms), "usage_rate_per_hr": 0.0, "balance_units": self.balance}
        self.events.append("post_usage")
        if self.post_stop_query_raises:
            raise RuntimeError("simulated_usage_query_error")
        return {
            "active_sessions": [self.last_vm_session_id] if self.post_stop_still_active else [],
            "active_assignments": 1 if self.post_stop_still_active else 0,
            "usage_rate_per_hr": self.post_stop_rate,
            "balance_units": round(self.balance - 0.25, 4),
        }

    def allocate_single_owned_vm(self, plan: dict[str, Any], session_marker: str) -> dict[str, Any]:
        self.events.append("vm_allocate")
        self.last_session_marker = session_marker
        self.last_vm_session_id = f"sim_vm_{session_marker}"
        self.active_vms.append(self.last_vm_session_id)
        return {
            "vm_session_id": self.last_vm_session_id,
            "owner_marker": "WRONG_OTHER_OWNER" if self.vm_owner_mismatch else session_marker,
            "allocated_by_this_run": True,
            "allocated_utc": "2026-12-26T00:00:00Z",
            "pre_balance_units": self.balance,
        }

    def exchange_public_cert_pin(self, vm_info: dict[str, Any], session_marker: str) -> dict[str, Any]:
        self.events.append("cert_exchange")
        return {"client_cert_pem": "SIM_PUBLIC_CERT_ONLY", "client_cert_sha256": "a" * 64}

    def start_ephemeral_relay(self, ssh_client: Any, plan: dict[str, Any], vm_cert_info: dict[str, Any], session_marker: str) -> dict[str, Any]:
        self.events.append("relay_start")
        return {
            "ok": True,
            "relay_pid": 9001,
            "relay_exe": "python3",
            "relay_uid": 65534,
            "relay_start_ticks": 123456,
            "relay_argv": ["python3", "-B", "relay.py", "--daemon", "--session-id", session_marker],
            "priv_proof": {"uid_res": [65534, 65534, 65534], "cap_eff": "0000000000000000"},
            "server_cert_pem": "SIM_SRV_CERT",
            "server_cert_sha256": "b" * 64,
            "relay_endpoint_ref": {"host": "198.51.100.1", "port": 55555},
        }

    def run_remote_compute(
        self,
        vm_info: dict[str, Any],
        relay_info: dict[str, Any],
        plan: dict[str, Any],
        control_callback: Callable[[], str | None] | None = None,
    ) -> dict[str, Any]:
        self.events.append("remote_run")
        if self.remote_exception:
            raise RuntimeError("simulated_remote_crash")
        sess_dir = self.remote_disk_root / plan["session_marker"]
        sess_dir.mkdir(parents=True, exist_ok=True)
        ctrl_idx = {"i": 0}

        def _poll_ctrl() -> str | None:
            if ctrl_idx["i"] < len(self.remote_control_sequence):
                v = self.remote_control_sequence[ctrl_idx["i"]]
                ctrl_idx["i"] += 1
                return v
            return control_callback() if control_callback else None

        def _get(obj_name: str, dst: Path, exp_bytes: int, exp_sha: str) -> dict[str, Any]:
            raw = self.v18_src_tar.read_bytes()
            dst.write_bytes(raw)
            return {"object": obj_name, "bytes": len(raw), "sha256": sha256_file(dst)}

        def _put(obj_name: str, src: Path) -> dict[str, Any]:
            dst = sess_dir / obj_name
            dst.write_bytes(src.read_bytes())
            return {"object": obj_name, "bytes": dst.stat().st_size, "sha256": sha256_file(dst), "http_status": 201}

        def _baseline(mp: Path, ap: Path, mf_out: Path) -> dict[str, Any]:
            if not self.baseline_ok:
                return {"ok": False, "reason": "simulated_baseline_mismatch", "issues": ["adapter_sha256_mismatch"]}
            mf_out.write_text(json.dumps({"synthetic_sim_manifest": True}), encoding="utf-8")
            return {"ok": True, "manifest_sha256": sha256_file(mf_out), "manifest_path_outside_home": True}

        def _phase(phase: str, ctx: dict[str, Any]) -> dict[str, Any]:
            self.phase_calls.append(phase)
            log_p = ctx["out_dir"] / f"{phase}.log"
            sum_p = ctx["out_dir"] / f"summary_{phase}.json"
            log_p.write_text(f"sim log {phase}\n", encoding="utf-8")
            sum_obj = {"phase": phase, "attached": {"mode": "created" if phase == "phase1" else "resumed"}}
            sum_p.write_text(json.dumps(sum_obj), encoding="utf-8")
            return {
                "pid": 2001 if phase == "phase1" else 2002,
                "rc": 0,
                "elapsed_sec": 0.1,
                "log_path": log_p,
                "summary_path": sum_p,
                "summary": sum_obj,
                "inference_called": True,
            }

        def _audit(hd: Path, rd: Path, s1: dict[str, Any], s2: dict[str, Any], id1: int, id2: int) -> dict[str, Any]:
            return {"ok": id1 != id2, "phase1_pid": id1, "phase2_pid": id2, "real_9b_delegation_verified": False}

        def _prepub(mode: str, pp_out: Path, rep_p: Path, _hd: Path) -> dict[str, Any]:
            v = (self.dual_gate_mock_verdicts or {}).get(
                mode,
                {"rc": 3, "allowed": False, "verdict": "BLOCK_RELEASE" if mode == "release" else "DEFER_RESEARCH_CLOSEOUT_INCOMPLETE", "blocking_reasons": ["sim_fixture"]},
            )
            rep_p.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding="utf-8")
            return {**v, "report_path": rep_p}

        return execute_d3_remote_session(
            work_root=self.work_root,
            bundle_tar=Path(plan["bundle_tar"]),
            expected_bundle_sha256=plan["bundle_sha256"],
            model_dir=self.model_dir,
            adapter_dir=self.adapter_dir,
            expected_v18_bytes=self.v18_src_tar.stat().st_size,
            expected_v18_sha256=sha256_file(self.v18_src_tar),
            payload_provenance=plan.get("payload_provenance"),
            transfer_get_fn=_get,
            transfer_put_fn=_put,
            baseline_verify_fn=_baseline,
            phase_runner_fn=_phase,
            cross_run_audit_fn=_audit,
            pre_publish_runner_fn=_prepub,
            control_poll_fn=_poll_ctrl,
        )

    def stat_remote_artifacts(self, ssh_client: Any, plan: dict[str, Any], session_marker: str) -> dict[str, dict[str, Any]]:
        self.events.append("remote_stat")
        self.stat_calls += 1
        if self.stat_calls <= self.stat_failures_before_ok:
            raise ConnectionResetError("simulated_stat_disconnect")
        sdir = self.remote_disk_root / session_marker
        out: dict[str, dict[str, Any]] = {}
        if sdir.is_dir():
            for p in sorted(sdir.iterdir()):
                if p.is_file():
                    if self.persistent_missing_remote_obj and p.name == self.persistent_missing_remote_obj:
                        continue
                    if self.stat_calls <= self.stat_missing_on_first_n and p.name == "final_audit_bundle.tar.gz":
                        continue
                    out[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        return out

    def read_remote_proc_identity(self, ssh_client: Any, pid: int) -> dict[str, Any] | None:
        self.events.append("read_proc")
        if self.relay_proc_tamper is not None:
            return dict(self.relay_proc_tamper)
        return {
            "argv": ["python3", "-B", "relay.py", "--daemon", "--session-id", self.last_session_marker],
            "exe": "python3",
            "uid": 65534,
            "start_ticks": 123456,
        }

    def signal_remote_pid(self, ssh_client: Any, pid: int) -> None:
        self.events.append("signal_pid")
        self.killed_pids.append(int(pid))

    def stop_owned_vm(self, vm_info: dict[str, Any], session_marker: str) -> dict[str, Any]:
        assert vm_info["owner_marker"] == session_marker
        self.events.append("vm_stop")
        self.vm_stop_calls += 1
        self.active_vms = []
        return {"stop_called": True, "rc": 0}

    def close_ssh(self, ssh_client: Any) -> None:
        return None


class _SyntheticChineseLoopbackHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return None

    def do_GET(self) -> None:
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        if self.path == "/feed.xml":
            body = (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<rss version="2.0"><channel><title>测试源</title>'
                f'<item><title>秋日窗台记录</title><link>{base}/article1.html</link></item>'
                "</channel></rss>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/rss+xml; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/article1.html":
            body = (
                "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>秋日窗台记录</title></head>"
                "<body><article><h1>秋日窗台记录</h1>"
                "<p>清晨的风穿过阳台，花盆里的薄荷叶比上周舒展了一些，窗台边还有半杯晾凉的白开水。</p>"
                "</article></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()


class TestOrder54D3AttendedDrill(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td_obj = tempfile.TemporaryDirectory(prefix="zb54_cls_")
        cls.base = Path(cls._td_obj.name)
        cls.bundle_tar = cls.base / "order53_bundle.tar.gz"
        cls.bundle_mf = cls.base / "order53_manifest.json"
        binfo = build_deploy_bundle(out_tar=cls.bundle_tar, out_manifest=cls.bundle_mf)
        cls.bundle_sha = binfo["tar_sha256"]
        cls.known_hosts = cls.base / "mock_known_hosts"
        cls.known_hosts.write_text("mock_pin_placeholder\n", encoding="utf-8")
        cls.v18_tar = cls.base / "sim_v18.tar.gz"
        import tarfile, io
        with tarfile.open(str(cls.v18_tar), "w:gz") as tf:
            for name, content in (("adapter_config.json", b"{}"), ("adapter_model.safetensors", b"SIM")):
                ti = tarfile.TarInfo(name=name)
                ti.size = len(content)
                tf.addfile(ti, io.BytesIO(content))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td_obj.cleanup()

    def _run_sim(self, name: str, **drv_kw: Any) -> tuple[dict[str, Any], _SimulatedD3Driver, list[str], Path]:
        d = self.base / name
        d.mkdir(parents=True, exist_ok=True)
        events: list[str] = []
        drv = _SimulatedD3Driver(
            work_root=d / "remote_work",
            remote_disk_root=d / "remote_disk",
            model_dir=d / "model_dir",
            adapter_dir=d / "adapter_dir",
            v18_src_tar=self.v18_tar,
            events=events,
            **drv_kw,
        )
        pres = d / "preserve"
        rc = run_d3_attended_pipeline(
            mode="offline_simulated_io",
            bundle_tar=self.bundle_tar,
            expected_bundle_sha256=self.bundle_sha,
            preserve_dir=pres,
            session_marker=f"drill_{name}",
            host_key_policy="RejectPolicy",
            known_hosts_path=self.known_hosts,
            driver=drv,
            max_reconnect_attempts=3,
            max_hold_sec=30.0,
        )
        return rc, drv, events, pres

    def test_01_cli_default_off_no_driver_and_policy_refusals(self) -> None:
        d = self.base / "t01"
        d.mkdir(parents=True, exist_ok=True)
        # 1) Default CLI (no driver) -> honest no_driver_preflight
        pr0 = subprocess.run(
            [
                sys.executable, "-B", "-X", "utf8", str(PKG / "d3_attended_entry.py"),
                "--bundle", str(self.bundle_tar),
                "--expected-bundle-sha256", self.bundle_sha,
                "--preserve-dir", str(d / "p0"),
                "--session-marker", "d3_nodrv_01",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(pr0.returncode, 0, pr0.stderr)
        j0 = json.loads(pr0.stdout)
        self.assertEqual(j0["status_bucket"], "no_driver_preflight")
        self.assertFalse(j0["real_machine_executed"])
        self.assertFalse(j0["real_run_succeeded"])
        self.assertEqual(j0["publish_status_release"], "blocked_by_gate")
        self.assertEqual(j0["publish_status_research_closeout"], "blocked_by_gate")

        # 2) attended-live without explicit confirmations -> blocked before launch
        pr1 = subprocess.run(
            [
                sys.executable, "-B", "-X", "utf8", str(PKG / "d3_attended_entry.py"),
                "--mode", "attended-live",
                "--bundle", str(self.bundle_tar),
                "--expected-bundle-sha256", self.bundle_sha,
                "--preserve-dir", str(d / "p1"),
                "--session-marker", "d3_live_refused",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(pr1.returncode, 2)
        self.assertEqual(json.loads(pr1.stdout)["failed_stage"], "policy_guard")

        # 3) allow_local_relay_fallback -> blocked immediately
        pr2 = subprocess.run(
            [
                sys.executable, "-B", "-X", "utf8", str(PKG / "d3_attended_entry.py"),
                "--bundle", str(self.bundle_tar),
                "--expected-bundle-sha256", self.bundle_sha,
                "--preserve-dir", str(d / "p2"),
                "--session-marker", "d3_fb_refused",
                "--allow-local-relay-fallback",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(pr2.returncode, 2)
        self.assertIn("local_relay_fallback_forbidden", json.loads(pr2.stdout)["issues"])

        # 4) Bad bundle SHA / AutoAddPolicy / missing known_hosts / sim driver in live mode
        r_bad_sha = run_d3_attended_pipeline(
            mode="offline_preflight", bundle_tar=self.bundle_tar, expected_bundle_sha256="0" * 64,
            preserve_dir=d / "p_badsha", session_marker="d3_badsha",
        )
        self.assertEqual(r_bad_sha["status_bucket"], "blocked_before_launch")
        self.assertIn("bundle_sha256_mismatch", r_bad_sha["issues"])

        ev: list[str] = []
        sim = _SimulatedD3Driver(
            work_root=d / "rw", remote_disk_root=d / "rd", model_dir=d / "m", adapter_dir=d / "a",
            v18_src_tar=self.v18_tar, events=ev,
        )
        r_auto = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "p_auto", session_marker="d3_auto", host_key_policy="AutoAddPolicy",
            known_hosts_path=self.known_hosts, driver=sim,
        )
        self.assertEqual(r_auto["failed_stage"], "driver_and_config_validate")
        self.assertEqual(ev, [])

        r_sim_in_live = run_d3_attended_pipeline(
            mode="attended_live", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "p_simlive", session_marker="d3_simlive", host_key_policy="RejectPolicy",
            known_hosts_path=self.known_hosts, driver=sim,
            confirm_attended_live=True, confirm_daytime_authorized=True,
        )
        self.assertEqual(r_sim_in_live["failed_stage"], "driver_and_config_validate")
        self.assertIn("attended_live_rejects_simulated_or_incapable_driver", r_sim_in_live["issues"])
        self.assertEqual(ev, [])

    def test_02_loopback_windows_payload_fetch_and_provenance(self) -> None:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SyntheticChineseLoopbackHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            port = srv.server_address[1]
            d = self.base / "t02"
            d.mkdir(parents=True, exist_ok=True)

            def _fetch(url: str) -> dict[str, Any]:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    return {
                        "raw_bytes": resp.read(),
                        "final_url": resp.geturl(),
                        "http_status": resp.status,
                        "content_type": resp.headers.get("Content-Type", ""),
                        "fetched_utc": "2026-12-26T00:00:00Z",
                    }

            # Live public fetch disabled by default!
            with self.assertRaises(RuntimeError):
                prepare_public_payload_from_fetcher(
                    out_dir=d / "pay_refused", feed_urls=[("loop", f"http://127.0.0.1:{port}/feed.xml")],
                    fetch_fn=_fetch, acquisition_kind="windows_live_fetched_then_pushed", allow_live_network=False,
                )

            out = prepare_public_payload_from_fetcher(
                out_dir=d / "pay_ok", feed_urls=[("loop", f"http://127.0.0.1:{port}/feed.xml")],
                fetch_fn=_fetch, acquisition_kind="synthetic_offline_loopback", allow_live_network=False,
            )
            self.assertTrue(out["ok"])
            self.assertEqual(out["fresh_phase1_articles_count"], 1)
            self.assertEqual(out["fresh_articles_count"], 0)
            self.assertTrue(out["phase2_new_material_untested"])
            self.assertFalse(out["subject_autonomous_access"])
            pv = validate_public_payload_dir(d / "pay_ok", expected_acquisition_kind="synthetic_offline_loopback", forbid_replay=True)
            self.assertTrue(pv["ok"], pv["issues"])

            # Reject replay / autonomous claim / forbidden team notice / tampered file
            bad_mf = json.loads((d / "pay_ok" / "payload_manifest.json").read_text(encoding="utf-8"))
            bad_mf["subject_autonomous_access"] = True
            bad_mf["team_notice"] = "should_not_enter_subject"
            bad_mf["replay_items"] = [{"raw_file": "x.html", "raw_sha256": "0" * 64}]
            bad_dir = d / "pay_bad"
            (bad_dir / "raw_files").mkdir(parents=True, exist_ok=True)
            (bad_dir / "payload_manifest.json").write_text(json.dumps(bad_mf), encoding="utf-8")
            pv_bad = validate_public_payload_dir(bad_dir, forbid_replay=True)
            self.assertFalse(pv_bad["ok"])
            self.assertIn("invalid_claim_subject_autonomous_access_on_pushed_payload", pv_bad["issues"])
            self.assertIn("forbidden_payload_key:team_notice", pv_bad["issues"])
            self.assertIn("replay_items_forbidden_for_fresh_only_run", pv_bad["issues"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_03_full_sim_chain_order_dual_gate_and_secret_scrub(self) -> None:
        rc, drv, events, pres = self._run_sim("t03_full", leak_secret_in_stage_check=True)
        self.assertEqual(
            events,
            [
                "bundle_preflight" if False else "ssh_connect",
                "stage_check",
                "pre_usage",
                "vm_allocate",
                "cert_exchange",
                "relay_start",
                "remote_run",
                "remote_stat",
                "read_proc",
                "signal_pid",
                "vm_stop",
                "post_usage",
            ],
        )
        # Critical ordering assertion: remote disk verified strictly BEFORE signal_pid and vm_stop!
        self.assertLess(events.index("remote_stat"), events.index("signal_pid"))
        self.assertLess(events.index("remote_stat"), events.index("vm_stop"))
        self.assertEqual(rc["status_bucket"], "driver_wired_simulated_io")
        self.assertTrue(rc["is_simulated_io"])
        self.assertFalse(rc["real_machine_executed"])
        self.assertFalse(rc["real_run_succeeded"])
        self.assertFalse(rc["real_9b_delegation_verified"])
        self.assertEqual(rc["reclaim_status"], "verified_reclaimed")
        self.assertEqual(rc["shutdown_decision"]["action"], "normal_stop_verified")
        self.assertIn("release", rc["dual_gate_verdicts"])
        self.assertIn("research_closeout", rc["dual_gate_verdicts"])
        raw_txt = (pres / "d3_orchestration_receipt.json").read_text(encoding="utf-8")
        for forbidden in ("SHOULD_BE_STRIPPED", "198.51.100.99", "198.51.100.1", "relay_endpoint_ref"):
            self.assertNotIn(forbidden, raw_txt)
        self.assertEqual(drv.killed_pids, [9001])
        self.assertEqual(drv.vm_stop_calls, 1)

    def test_04_baseline_fail_zero_inference_and_pause_transitions(self) -> None:
        # 1) Baseline failure -> ZERO inference, abort bundle verified on remote disk!
        rc_b, drv_b, _ev_b, _ = self._run_sim("t04_basefail", baseline_ok=False)
        self.assertEqual(drv_b.phase_calls, [])
        self.assertEqual(rc_b["diagnostic_status"], "failed")
        self.assertEqual(rc_b["status_bucket"], "failed_with_checkpoint")
        self.assertTrue(rc_b["stop_gate"]["allow_normal_stop"])

        # 2) Operator pause before phase1 -> zero inference
        rc_p0, drv_p0, _ev_p0, _ = self._run_sim("t04_pause0", remote_control_sequence=["pause"])
        self.assertEqual(drv_p0.phase_calls, [])
        self.assertEqual(rc_p0["status_bucket"], "paused_with_checkpoint")
        self.assertFalse(rc_p0["real_run_succeeded"])

        # 3) Operator pause between phase1 and phase2 -> phase1 checkpoint uploaded, phase2 NOT called!
        rc_p1, drv_p1, _ev_p1, _ = self._run_sim("t04_pause1", remote_control_sequence=[None, "pause"])
        self.assertEqual(drv_p1.phase_calls, ["phase1"])
        self.assertEqual(rc_p1["status_bucket"], "paused_with_checkpoint")
        self.assertTrue(rc_p1["stop_gate"]["allow_normal_stop"])
        self.assertEqual(rc_p1["reclaim_status"], "verified_reclaimed")

        # 4) Operator stop before VM allocation -> zero VM allocated!
        d = self.base / "t04_stop_prevm"
        d.mkdir(parents=True, exist_ok=True)
        ev_s: list[str] = []
        drv_s = _SimulatedD3Driver(
            work_root=d / "rw", remote_disk_root=d / "rd", model_dir=d / "m", adapter_dir=d / "a",
            v18_src_tar=self.v18_tar, events=ev_s,
        )
        rc_s = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "pres", session_marker="d3_stop_prevm", host_key_policy="RejectPolicy",
            known_hosts_path=self.known_hosts, driver=drv_s, control_callback=lambda: "stop",
        )
        self.assertEqual(rc_s["status_bucket"], "paused_with_checkpoint")
        self.assertFalse(rc_s["vm_allocated_by_this_run"])
        self.assertEqual(drv_s.vm_stop_calls, 0)

    def test_05_fault_injection_matrix(self) -> None:
        # 1) Late disk flush recovers on attempt 2
        rc_late, _, _, _ = self._run_sim("t05_late_flush", stat_missing_on_first_n=1)
        self.assertEqual(rc_late["stop_gate_verify_attempts"], 2)
        self.assertEqual(rc_late["shutdown_decision"]["action"], "normal_stop_verified")
        self.assertEqual(rc_late["status_bucket"], "driver_wired_simulated_io")

        # 2) Persistent missing artifact -> bounded reclaim, NO local fallback, failed_with_checkpoint
        rc_miss, drv_miss, _, _ = self._run_sim("t05_persist_miss", persistent_missing_remote_obj="final_audit_bundle.tar.gz")
        self.assertEqual(rc_miss["stop_gate_verify_attempts"], 3)
        self.assertFalse(rc_miss["stop_gate"]["allow_normal_stop"])
        self.assertEqual(rc_miss["shutdown_decision"]["action"], "abort_and_reclaim_bounded_no_local_fallback")
        self.assertEqual(rc_miss["shutdown_decision"]["reason"], "stop_gate_verify_exhausted_bounded_reclaim")
        self.assertFalse(rc_miss["shutdown_decision"]["fallback_to_local_relay"])
        self.assertEqual(drv_miss.vm_stop_calls, 1)
        self.assertEqual(rc_miss["status_bucket"], "failed_with_checkpoint")

        # 3) Transient SSH disconnect during stat -> pinned reconnect recovers
        rc_ssh, drv_ssh, _, _ = self._run_sim("t05_ssh_rec", stat_failures_before_ok=1)
        self.assertEqual(drv_ssh.ssh_calls, 2)
        self.assertEqual(rc_ssh["shutdown_decision"]["action"], "normal_stop_verified")

        # 4) Unrecoverable SSH disconnect -> bounded abort, relay cleanup alert, owned VM reclaimed
        rc_ssh_dead, drv_dead, _, _ = self._run_sim("t05_ssh_dead", stat_failures_before_ok=10, ssh_connect_failures_before_ok=0)
        # First connect succeeds in stage 3, stat fails then reconnect loops exhaust.
        self.assertEqual(rc_ssh_dead["shutdown_decision"]["action"], "abort_and_reclaim_bounded_no_local_fallback")
        self.assertEqual(drv_dead.vm_stop_calls, 1)
        self.assertEqual(rc_ssh_dead["status_bucket"], "failed_with_checkpoint")

        # 5) Tampered relay PID metadata -> REFUSES kill + alert!
        rc_pid, drv_pid, _, _ = self._run_sim(
            "t05_bad_pid",
            relay_proc_tamper={"argv": ["python3", "other.py"], "exe": "python3", "uid": 0, "start_ticks": 999},
        )
        self.assertEqual(drv_pid.killed_pids, [])
        self.assertTrue(any("relay_cleanup_refused_or_unverified" in a for a in rc_pid["alerts"]))
        self.assertEqual(rc_pid["status_bucket"], "failed_with_checkpoint")

        # 6) Unowned VM -> REFUSES stop + explicit alert!
        rc_own, drv_own, _, _ = self._run_sim("t05_unowned_vm", vm_owner_mismatch=True)
        self.assertFalse(rc_own["vm_stop_called"])
        self.assertEqual(drv_own.vm_stop_calls, 0)
        self.assertEqual(rc_own["reclaim_status"], "alert_unowned_vm_not_stopped")
        self.assertIn("vm_ownership_unverified_refusing_blind_stop", rc_own["alerts"])

        # 7) Post-stop reclaim alerts (still active, nonzero rate, exception)
        rc_act, _, _, _ = self._run_sim("t05_still_active", post_stop_still_active=True)
        self.assertEqual(rc_act["reclaim_status"], "alert_session_still_active")
        rc_rate, _, _, _ = self._run_sim("t05_nonzero_rate", post_stop_rate=1.2)
        self.assertEqual(rc_rate["reclaim_status"], "alert_nonzero_or_unknown_rate")
        rc_exc, _, _, _ = self._run_sim("t05_usage_exc", post_stop_query_raises=True)
        self.assertEqual(rc_exc["reclaim_status"], "alert_unverified_exception")

        # 8) Remote compute crash -> failed_stage recorded, owned VM reclaimed
        rc_cr, drv_cr, _, _ = self._run_sim("t05_remote_crash", remote_exception=True)
        self.assertEqual(rc_cr["failed_stage"], "remote_compute_run")
        self.assertEqual(drv_cr.vm_stop_calls, 1)
        self.assertEqual(rc_cr["status_bucket"], "failed_with_checkpoint")

        # 9) /proc/<pid>/stat parser handles spaces and nested parens
        stat_sample = "4242 (py (test) worker) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 987654321 999 0"
        self.assertEqual(parse_linux_proc_stat_start_ticks(stat_sample), 987654321)
        self.assertIsNone(parse_linux_proc_stat_start_ticks("corrupt"))

    def test_06_remote_stage_failure_and_manifest_inside_home_guard(self) -> None:
        rc_st, drv_st, _, _ = self._run_sim("t06_stage_fail", stage_ok=False)
        self.assertEqual(rc_st["status_bucket"], "blocked_before_launch")
        self.assertEqual(rc_st["failed_stage"], "ssh_and_stage_preflight")
        self.assertFalse(rc_st["vm_allocated_by_this_run"])
        self.assertEqual(drv_st.vm_stop_calls, 0)

        # Adapter file SHA mismatch rejected before import
        d = self.base / "t06_bad_drv"
        d.mkdir(parents=True, exist_ok=True)
        bad_adp = d / "dummy_adp.py"
        bad_adp.write_text("raise RuntimeError('MUST_NOT_IMPORT')\n", encoding="utf-8")
        with self.assertRaises(Exception):
            load_driver_adapter(bad_adp, expected_sha256="f" * 64)


if __name__ == "__main__":
    unittest.main()
