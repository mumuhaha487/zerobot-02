"""Order 56 offline regression suite (real Windows CLI, default parent/child Popen, real SQLite, real pre-publish).

Strictly offline, zero model calls, zero SSH/Colab/network, zero credentials.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14 = PKG.parent
FREE_DIR = R14 / "island_free_life"
for _p in (str(PKG), str(R14), str(FREE_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from d3_attended_entry import read_d3_control_status, run_d3_attended_pipeline, write_d3_control_command
from d3_driver_contract import evaluate_dual_gate_entry, sha256_file
from d3_remote_runner import _write_control_signal_to_child, execute_d3_remote_session
from deploy_control import RemoteVerificationGuard, build_deploy_bundle
from free_engine import FreeLifeStore
from internet_store import InternetStore
import run_web14_yi9b
from runtime import IslandInternetRuntime
import test_r17_order53_cn_boundary_and_gate as t17
import test_r18_order54_d3_attended_drill as t18

PRIVATE_ADAPTER_DIR_ENV = "ZB02_TEST_ADAPTER_DIR"


def _make_v18_tar(path: Path) -> Path:
    with tarfile.open(str(path), "w:gz") as tf:
        for nm, ct in (("adapter_config.json", b"{}"), ("adapter_model.safetensors", b"SIM56")):
            ti = tarfile.TarInfo(nm)
            ti.size = len(ct)
            tf.addfile(ti, io.BytesIO(ct))
    return path


def _sha_txt(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _init_clean_zero_positive_home(home: Path) -> None:
    """Create a real dual-DB archive with 0 autonomous positives and 0 faults for real CLI pre-publish checks."""
    rt = IslandInternetRuntime(home)
    try:
        bk = t17._MergingChineseBackend(home / "_bk_stub", 64, {})
        t17._attach_r12(rt, bk, chunk_size=16)
        rt.store.set_state("status", "idle")
    finally:
        rt.close()


class TestOrder56ControlLockAndGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="zb56_cls_")
        cls.base = Path(cls._td.name)
        cls.bundle_tar = cls.base / "order56_bundle.tar.gz"
        cls.bundle_mf = cls.base / "order56_manifest.json"
        binfo = build_deploy_bundle(out_tar=cls.bundle_tar, out_manifest=cls.bundle_mf)
        cls.bundle_sha = binfo["tar_sha256"]
        cls.kh = cls.base / "mock_kh"
        cls.kh.write_text("mock_pin\n", encoding="utf-8")
        cls.v18 = _make_v18_tar(cls.base / "sim_v18.tar.gz")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_01_cli_pre_vm_control_race_isolation_and_adapter_checks(self) -> None:
        d = self.base / "t01"
        d.mkdir(parents=True, exist_ok=True)
        entry_py = str(PKG / "d3_attended_entry.py")

        # A) Real Windows CLI `control --action stop` -> blocks main run with 0 VM allocated!
        p_stop = d / "pres_stop"
        cp_s = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", entry_py, "control", "--preserve-dir", str(p_stop), "--session-marker", "s56_stop", "--action", "stop"],
            capture_output=True, text=True,
        )
        self.assertEqual(cp_s.returncode, 0, cp_s.stderr)
        # Priority: subsequent `pause` MUST NOT downgrade `stop`!
        cp_p = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", entry_py, "control", "--preserve-dir", str(p_stop), "--session-marker", "s56_stop", "--action", "pause"],
            capture_output=True, text=True,
        )
        self.assertEqual(cp_p.returncode, 0, cp_p.stderr)
        self.assertEqual(json.loads(cp_p.stdout)["action"], "stop")
        # Foreign session marker overwrite MUST be rejected!
        cp_for = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", entry_py, "control", "--preserve-dir", str(p_stop), "--session-marker", "s56_other", "--action", "stop"],
            capture_output=True, text=True,
        )
        self.assertEqual(cp_for.returncode, 2)
        self.assertIn("control_file_belongs_to_other_session", cp_for.stdout)

        drv_s = t18._SimulatedD3Driver(
            work_root=d / "w_s", remote_disk_root=d / "r_s", model_dir=d / "m", adapter_dir=d / "a",
            v18_src_tar=self.v18, events=[],
        )
        rc_s = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=p_stop, session_marker="s56_stop", known_hosts_path=self.kh, driver=drv_s,
        )
        self.assertFalse(rc_s["vm_allocated_by_this_run"])
        self.assertEqual(drv_s.vm_stop_calls, 0)
        self.assertEqual(rc_s["status_bucket"], "paused_with_checkpoint")
        self.assertEqual(rc_s["archive_state"], "no_archive_yet")
        self.assertEqual(rc_s["exit_classification"], "pre_ssh_control_stop")

        # B) Foreign marker present on disk -> rejected with alert (not blindly obeyed!)
        p_mis = d / "pres_mis"
        write_d3_control_command(preserve_dir=p_mis, session_marker="other_sess", action="stop")
        st_mis = read_d3_control_status(p_mis, expected_session_marker="s56_mine")
        self.assertEqual(st_mis["validation"]["reason"], "session_mismatch")
        drv_m = t18._SimulatedD3Driver(
            work_root=d / "w_m", remote_disk_root=d / "r_m", model_dir=d / "m", adapter_dir=d / "a",
            v18_src_tar=self.v18, events=[],
        )
        rc_m = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=p_mis, session_marker="s56_mine", known_hosts_path=self.kh, driver=drv_m,
        )
        self.assertEqual(rc_m["control_receipt"]["session_mismatch_count"], 1)
        self.assertIn("control_cmd_session_marker_mismatch_rejected", rc_m["alerts"])
        self.assertEqual(rc_m["status_bucket"], "failed_with_checkpoint")

        # C) Expired command file -> recorded as expired, does NOT spoof active pre-VM stop
        p_exp = d / "pres_exp"
        p_exp.mkdir(parents=True, exist_ok=True)
        (p_exp / "d3_control_cmd.json").write_text(json.dumps({
            "session_marker": "s56_exp", "seq": 1, "action": "stop",
            "issued_utc": "2020-01-01T00:00:00Z", "expires_utc": "2020-01-01T00:05:00Z",
        }), encoding="utf-8")
        drv_e = t18._SimulatedD3Driver(
            work_root=d / "w_e", remote_disk_root=d / "r_e", model_dir=d / "m", adapter_dir=d / "a",
            v18_src_tar=self.v18, events=[],
        )
        rc_e = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=p_exp, session_marker="s56_exp", known_hosts_path=self.kh, driver=drv_e,
        )
        self.assertEqual(rc_e["control_receipt"]["expired_count"], 1)
        self.assertTrue(rc_e["vm_allocated_by_this_run"])

        # D) Race during SSH/stage check: `stop` arrives right before VM allocate -> 0 VM allocated!
        p_race = d / "pres_race"
        class _RaceStopDriver(t18._SimulatedD3Driver):
            def check_remote_stage_and_direct_ready(self, ssh_client, plan):
                res = super().check_remote_stage_and_direct_ready(ssh_client, plan)
                write_d3_control_command(preserve_dir=p_race, session_marker="s56_race", action="stop")
                return res
        drv_rc = _RaceStopDriver(
            work_root=d / "w_rc", remote_disk_root=d / "r_rc", model_dir=d / "m", adapter_dir=d / "a",
            v18_src_tar=self.v18, events=[],
        )
        rc_race = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=p_race, session_marker="s56_race", known_hosts_path=self.kh, driver=drv_rc,
        )
        self.assertFalse(rc_race["vm_allocated_by_this_run"])
        self.assertEqual(rc_race["exit_classification"], "pre_vm_control_stop")
        self.assertEqual(rc_race["status_bucket"], "paused_with_checkpoint")

        # E) Control dir isolation check: control files in sibling `<sess>_ctrl/` pass stop gate;
        # unknown extra file (even named `.ctrl_cmd.json`) inside artifact dir MUST be rejected!
        guard = RemoteVerificationGuard()
        sg_clean = guard.evaluate_stop_gate(
            expected_objects=["phase1_bundle.tar.gz"],
            upload_receipts=[{"object": "phase1_bundle.tar.gz", "bytes": 10, "sha256": "a" * 64}],
            remote_files={"phase1_bundle.tar.gz": {"bytes": 10, "sha256": "a" * 64}},
        )
        self.assertTrue(sg_clean["allow_normal_stop"])
        sg_extra = guard.evaluate_stop_gate(
            expected_objects=["phase1_bundle.tar.gz"],
            upload_receipts=[{"object": "phase1_bundle.tar.gz", "bytes": 10, "sha256": "a" * 64}],
            remote_files={
                "phase1_bundle.tar.gz": {"bytes": 10, "sha256": "a" * 64},
                ".ctrl_cmd.json": {"bytes": 5, "sha256": "b" * 64},
                "unexpected.bin": {"bytes": 3, "sha256": "c" * 64},
            },
        )
        self.assertFalse(sg_extra["allow_normal_stop"])
        self.assertEqual(sg_extra["extra_remote_files"], [".ctrl_cmd.json", "unexpected.bin"])

        # F) Private adapter offline contract checks (zero real SSH/Colab/network; path passed via env var, never hardcoded!)
        pa_env = os.environ.get(PRIVATE_ADAPTER_DIR_ENV, "").strip()
        pa_dir = Path(pa_env) if pa_env else None
        if pa_dir is not None and pa_dir.is_dir():
            if str(pa_dir) not in sys.path:
                sys.path.insert(0, str(pa_dir))
            import raksmart_d3_adapter as adp
            spec = json.loads((pa_dir / "ADAPTER_PROTOCOL_SPEC.json").read_text(encoding="utf-8"))
            self.assertEqual(adp.ADAPTER_VERSION, spec["files"]["raksmart_d3_adapter.py"]["driver_version"])
            relay_src = (pa_dir / "hardened_mtls_relay.py").read_text(encoding="utf-8")
            self.assertIn('f"{session_tag}_ctrl"', relay_src)
            self.assertIn("st.ctrl_dir_fd", relay_src)
            dobj = adp.RaksmartColabD3Driver()
            dobj._cfg_cache = {
                "colab_bin": "colab_mock",
                "remote_work_root": "/tmp/mock_wr",
                "remote_tls_dir": "/tmp/mock_tls",
                "remote_model_dir": "/tmp/mock_m",
                "remote_adapter_dir": "/tmp/mock_a",
                "expected_target_bytes": 10,
                "expected_target_sha256": "0" * 64,
                "stage_dir": "/tmp/mock_stage",
                "target_archive_path": "/tmp/mock_stage/v18.tar.gz",
                "target_archive_name": "v18.tar.gz",
                "env_txt_path": "NONE",
                "mirror_module_root": "NONE",
            }
            def _fake_usage(cmd, **kw):
                out = "No active sessions\n" if cmd[-1] == "sessions" else "100.0 compute units\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            with mock.patch.object(adp.subprocess, "run", side_effect=_fake_usage):
                um = dobj.snapshot_compute_usage()
            self.assertIsNone(um["usage_rate_per_hr"])
            self.assertIsNone(um["active_assignments"])

            call_seq: list[str] = []
            def _fake_run_up(cmd, **kw):
                if cmd[1] == "exec":
                    call_seq.append("mkdir_exec")
                    return subprocess.CompletedProcess(cmd, 0, stdout="ZB02_DIRS_OK\n", stderr="")
                if cmd[1] == "upload":
                    call_seq.append(f"upload:{Path(cmd[5]).name}")
                    return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            class _FakePopen:
                def __init__(self, cmd, stdout=None, stderr=None):
                    call_seq.append("popen_exec")
                    self.returncode = 0
                    if stdout:
                        stdout.write(b'ZB02_D3_SESSION_SUMMARY={"diagnostic_status":"paused_by_control","inference_called":false}\n')
                        stdout.flush()
                def poll(self):
                    return 0
            with mock.patch.object(adp.subprocess, "run", side_effect=_fake_run_up), mock.patch.object(adp.subprocess, "Popen", _FakePopen):
                r_adp = dobj.run_remote_compute(
                    {"vm_session_id": "s_mock"},
                    {"server_cert_pem": "C", "server_cert_sha256": "0" * 64, "relay_endpoint_ref": {"host": "127.0.0.1", "port": 1}},
                    {"session_marker": "s_mock", "bundle_tar": str(self.bundle_tar), "bundle_sha256": self.bundle_sha, "remote_runner_path": str(PKG / "d3_remote_runner.py"), "preserve_dir": str(d / "adp_p"), "ssh_client": None},
                )
            self.assertEqual(call_seq[0], "mkdir_exec")
            self.assertTrue(all(x.startswith("upload:") for x in call_seq[1:4]))
            self.assertEqual(call_seq[4], "popen_exec")
            self.assertEqual(r_adp["diagnostic_status"], "paused_by_control")

    def test_02_runtime_state_updated_utc_rc2_honesty_slow_reap_and_restart_lock(self) -> None:
        d = self.base / "t02"
        d.mkdir(parents=True, exist_ok=True)

        # A) Real InternetStore runtime_state updated_utc NOT NULL + stop > pause priority!
        ih = d / "inet_home"
        st = InternetStore(ih / "internet.sqlite3")
        wr1 = _write_control_signal_to_child(signal_file=d / "sig1.json", home_dir=ih, cmd={"action": "stop", "session_marker": "s2", "seq": 1})
        self.assertTrue(wr1["db_state_written"])
        self.assertIsNone(wr1["db_state_error"])
        self.assertEqual(st.get_state("stop_requested"), "1")
        self.assertEqual(st.get_state("status"), "stopped")
        # Pause after stop MUST NOT overwrite status back to paused!
        wr2 = _write_control_signal_to_child(signal_file=d / "sig1.json", home_dir=ih, cmd={"action": "pause", "session_marker": "s2", "seq": 2})
        self.assertTrue(wr2["db_state_written"])
        self.assertEqual(st.get_state("status"), "stopped")
        row_u = st.conn.execute("SELECT updated_utc FROM runtime_state WHERE key='stop_requested'").fetchone()
        self.assertTrue(row_u and len(row_u[0]) >= 10)
        st.close()

        # Corrupt DB -> db_state_written=False, error surfaced (NOT swallowed!)
        bad_home = d / "bad_db_home"
        bad_home.mkdir(parents=True, exist_ok=True)
        (bad_home / "internet.sqlite3").write_bytes(b"NOT_A_SQLITE_DB")
        wr_bad = _write_control_signal_to_child(signal_file=d / "sig_bad.json", home_dir=bad_home, cmd={"action": "stop", "session_marker": "s2b", "seq": 1})
        self.assertFalse(wr_bad["db_state_written"])
        self.assertIsNotNone(wr_bad["db_state_error"])

        # B) Phase1 cooperative rc=2 vs bare rc=2 crash vs forced reap vs late signal vs corrupt backup!
        def _get(n, dst, eb, es):
            dst.write_bytes(self.v18.read_bytes())
            return {"object": n, "bytes": self.v18.stat().st_size, "sha256": sha256_file(dst)}
        def _put(n, src):
            return {"object": n, "bytes": src.stat().st_size, "sha256": sha256_file(src), "http_status": 201}
        def _base(mp, ap, mf):
            mf.write_text("{}")
            return {"ok": True, "manifest_sha256": "x"}

        # B1) Cooperative rc=2 with structured JSON -> paused_by_control, no_archive_yet (NOT crash!)
        def _p1_coop_rc2(ph, ctx):
            lp = ctx["out_dir"] / f"{ph}.log"
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(json.dumps({"phase": ph, "status": "blocked_by_user_control", "exit_reason": "cooperative_control_exit", "control": "stop", "inference_called": False}) + "\n", encoding="utf-8")
            return {"pid": 4001, "rc": 2, "elapsed_sec": 0.05, "log_path": lp, "summary_path": ctx["out_dir"] / f"summary_{ph}.json", "summary": {}}
        rr_coop = execute_d3_remote_session(
            work_root=d / "w_coop", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "m", adapter_dir=d / "a", expected_v18_bytes=self.v18.stat().st_size,
            expected_v18_sha256="0" * 64, transfer_get_fn=_get, transfer_put_fn=_put,
            baseline_verify_fn=_base, phase_runner_fn=_p1_coop_rc2,
        )
        self.assertEqual(rr_coop["diagnostic_status"], "paused_by_control")
        self.assertEqual(rr_coop["exit_classification"], "cooperative_control_exit")
        self.assertEqual(rr_coop["archive_state"], "no_archive_yet")
        self.assertIsNotNone(rr_coop["control_state"]["applied_utc"])
        self.assertIsNone(rr_coop["control_state"]["checkpointed_utc"])

        # B2) Bare rc=2 WITHOUT cooperative JSON -> STILL crash_or_error!
        def _p1_bare_rc2(ph, ctx):
            lp = ctx["out_dir"] / f"{ph}.log"
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text("usage: error: unrecognized arguments\n", encoding="utf-8")
            return {"pid": 4002, "rc": 2, "elapsed_sec": 0.02, "log_path": lp, "summary_path": ctx["out_dir"] / f"summary_{ph}.json", "summary": {}}
        rr_bare = execute_d3_remote_session(
            work_root=d / "w_bare", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "m", adapter_dir=d / "a", expected_v18_bytes=self.v18.stat().st_size,
            expected_v18_sha256="0" * 64, transfer_get_fn=_get, transfer_put_fn=_put,
            baseline_verify_fn=_base, phase_runner_fn=_p1_bare_rc2,
        )
        self.assertEqual(rr_bare["diagnostic_status"], "failed")
        self.assertEqual(rr_bare["exit_classification"], "crash_or_error")

        # B3) Slow/hung child forcibly reaped -> forced_reap_on_control=True, applied_utc=None!
        def _p1_reaped(ph, ctx):
            lp = ctx["out_dir"] / f"{ph}.log"
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text("stuck_generating\n", encoding="utf-8")
            return {"pid": 4003, "rc": 1, "elapsed_sec": 0.5, "forced_action": "interrupted_by_control_reaped:stop", "child_reaped": True, "log_path": lp, "summary_path": ctx["out_dir"] / f"summary_{ph}.json", "summary": {}}
        rr_reap = execute_d3_remote_session(
            work_root=d / "w_reap", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "m", adapter_dir=d / "a", expected_v18_bytes=self.v18.stat().st_size,
            expected_v18_sha256="0" * 64, transfer_get_fn=_get, transfer_put_fn=_put,
            baseline_verify_fn=_base, phase_runner_fn=_p1_reaped,
        )
        self.assertEqual(rr_reap["exit_classification"], "forced_reap_on_control")
        self.assertTrue(rr_reap["control_state"]["forced_reap_on_control"])
        self.assertIsNone(rr_reap["control_state"]["applied_utc"])

        # B4) Late signal after phase1 exited -> late_signal_after_exit=True, applied_utc=None!
        ctrl_seq = {"n": 0}
        def _late_poll():
            ctrl_seq["n"] += 1
            return "stop" if ctrl_seq["n"] >= 2 else None
        def _p1_ok_fast(ph, ctx):
            lp = ctx["out_dir"] / f"{ph}.log"
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text("done\n", encoding="utf-8")
            sp = ctx["out_dir"] / f"summary_{ph}.json"
            sp.write_text(json.dumps({"phase": ph, "phase_counters": {"inference_called": False}}), encoding="utf-8")
            return {"pid": 4004, "rc": 0, "elapsed_sec": 0.05, "log_path": lp, "summary_path": sp, "summary": {"phase": ph}}
        rr_late = execute_d3_remote_session(
            work_root=d / "w_late", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "m", adapter_dir=d / "a", expected_v18_bytes=self.v18.stat().st_size,
            expected_v18_sha256="0" * 64, transfer_get_fn=_get, transfer_put_fn=_put,
            baseline_verify_fn=_base, phase_runner_fn=_p1_ok_fast, control_poll_fn=_late_poll,
        )
        self.assertTrue(rr_late["control_state"]["late_signal_after_exit"])
        self.assertIsNone(rr_late["control_state"]["applied_utc"])

        # B5) Corrupt DB during backup -> archive_state=backup_failed, checkpointed_utc=None!
        def _p1_bad_db(ph, ctx):
            hd = ctx["home_dir"]
            (hd / "subject").mkdir(parents=True, exist_ok=True)
            (hd / "internet.sqlite3").write_bytes(b"CORRUPT")
            (hd / "subject" / "free_life.sqlite3").write_bytes(b"CORRUPT")
            lp = ctx["out_dir"] / f"{ph}.log"
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(json.dumps({"phase": ph, "status": "blocked_by_user_control", "control": "pause"}) + "\n", encoding="utf-8")
            return {"pid": 4005, "rc": 2, "elapsed_sec": 0.05, "log_path": lp, "summary_path": ctx["out_dir"] / f"summary_{ph}.json", "summary": {}}
        rr_bkf = execute_d3_remote_session(
            work_root=d / "w_bkf", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "m", adapter_dir=d / "a", expected_v18_bytes=self.v18.stat().st_size,
            expected_v18_sha256="0" * 64, transfer_get_fn=_get, transfer_put_fn=_put,
            baseline_verify_fn=_base, phase_runner_fn=_p1_bad_db,
        )
        self.assertEqual(rr_bkf["archive_state"], "backup_failed")
        self.assertTrue(rr_bkf["dual_db_backup_status"].startswith("backup_failed:"))
        self.assertIsNone(rr_bkf["control_state"]["checkpointed_utc"])

        # C) Real `run_web14_yi9b.run_phase` pause during phase1 model load persists lock across restart even after file vanishes!
        p_out = d / "yi_pause_restart"
        pay = d / "pay_c"
        (pay / "raw_files").mkdir(parents=True, exist_ok=True)
        body_c = "第一段测试中文内容" * 40
        html_c = f"<!doctype html><html><head><meta charset='utf-8'><title>测试页</title></head><body><p>{body_c}</p></body></html>".encode("utf-8")
        (pay / "raw_files" / "a1.html").write_bytes(html_c)
        (pay / "payload_manifest.json").write_text(json.dumps({
            "schema": "zb02_d3_public_payload_manifest_v2",
            "replay_items": [],
            "fresh_phase1_articles": [{
                "role": "fresh_public_web", "action_kind": "program_snapshot_presentation",
                "source_id": "s1", "url": "https://example.invalid/a1", "raw_file": "a1.html",
                "raw_sha256": hashlib.sha256(html_c).hexdigest(), "content_type": "text/html; charset=utf-8",
                "acquisition_kind": "windows_live_fetched_then_pushed",
            }],
            "fresh_articles": [],
        }), encoding="utf-8")
        sig_c = d / "ctrl_c.json"
        def _mk_bk_pause_on_load(*, model_path, adapter_path, trusted_manifest_path, out_dir, source_revision, device):
            sig_c.write_text(json.dumps({"action": "pause", "session_marker": "s_load", "seq": 1}), encoding="utf-8")
            bk = t17._MergingChineseBackend(Path(out_dir), 64, {})
            bk.model_max_ctx = 512
            return bk
        args_c1 = argparse.Namespace(
            phase="phase1", backend="formal_yi9b", model_dir="M", adapter_dir="A", trusted_manifest="T",
            source_revision="80d5471b1eae28beae33e06eadbd4b48e74d4ce1", payload_dir=str(pay), out_dir=str(p_out),
            device="cuda:0", per_gen_wall_sec=5.0, quiet_steps=0, read_mode="full_segmented", viewport_chars=None,
            assistant_bridge="none", relay_receipt=None, search_query=None, control_signal_file=str(sig_c),
        )
        with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": "0" * 64}), \
             mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_mk_bk_pause_on_load):
            rc_c1 = run_web14_yi9b.run_phase(args_c1)
        self.assertEqual(rc_c1, 2)
        self.assertFalse((p_out / "home" / "subject" / "free_life.sqlite3").exists())
        # Remove signal file and restart -> DB lock MUST STILL BLOCK with rc=2!
        sig_c.unlink()
        with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", side_effect=AssertionError("must_not_load_while_locked")):
            rc_c2 = run_web14_yi9b.run_phase(args_c1)
        self.assertEqual(rc_c2, 2)
        # Explicit operator resume -> clears lock; verify paused pending_gen resumes same gen_seq/offset with ZERO new gate draw!
        cp_res = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(PKG / "cli.py"), "resume", "--home", str(p_out / "home")],
            capture_output=True, text=True,
        )
        self.assertEqual(cp_res.returncode, 0, cp_res.stderr)
        rt_pg = IslandInternetRuntime(d / "h_pg_resume")
        try:
            bk_pg = t17._MergingChineseBackend(d / "bk_pg", 64, {})
            t17._attach_r12(rt_pg, bk_pg, chunk_size=16)
            # Seed 1 short event so logits are ready, then pause generation after 2 tokens, lock, restart, resume!
            rt_pg._runner.perceive_external_text("测试种子", label="seed", event_id="seed_pg_56")
            gen_calls = {"n": 0}
            orig_gen = rt_pg._runner.generate_until_eos_or_boundary
            def _pause_first_gen(*a, **kw):
                gen_calls["n"] += 1
                if gen_calls["n"] == 1:
                    rt_pg._runner.pending_gen = {
                        "gen_seq": 0,
                        "decision_source": "test_init",
                        "started_utc": "2026-12-26T00:00:00Z",
                        "prefix_len_tokens": len(rt_pg._runner.active_context_ids),
                        "emitted_token_ids": [10, 11],
                        "pause_reason": "paused_by_user",
                        "forced_stop": True,
                        "matched_stop_token_id": None,
                        "stop_source": "user_pause",
                        "ctx_start_abs_pos_at_save": rt_pg._runner.context_start_abs_pos,
                        "active_ctx_len_at_save": len(rt_pg._runner.active_context_ids),
                        "active_ctx_tail_sha256": hashlib.sha256(json.dumps(rt_pg._runner.active_context_ids[-16:]).encode("utf-8")).hexdigest(),
                        "total_tokens_generated_at_save": 2,
                    }
                    rt_pg._runner.total_tokens_generated = 2
                    rt_pg._runner._checkpoint()
                    rt_pg.request_pause()
                    return {"status": "paused", "gen_seq": 0, "finish_reason": "paused", "output_token_ids": [10, 11], "raw_output_text": ""}
                return orig_gen(*a, **kw)
            rt_pg._runner.generate_until_eos_or_boundary = _pause_first_gen  # type: ignore
            _pause_first_gen()
            # Locked -> blocked, zero inference!
            blk_r = rt_pg.resume_pending_generation(per_gen_wall_sec=5.0)
            self.assertEqual(blk_r["status"], "blocked_by_user_control")
            self.assertFalse(blk_r["inference_called"])
            # Explicit clear -> resumes SAME gen_seq=0 from len=2, gate_redrawn=False, page_inserted=False!
            rt_pg.clear_pause()
            res_r = rt_pg.resume_pending_generation(per_gen_wall_sec=5.0)
            self.assertEqual(res_r["generation"]["gen_seq"], 0)
            self.assertEqual(res_r["generation"]["resumed_from_len"], 2)
            self.assertFalse(res_r["gate_redrawn"])
            self.assertFalse(res_r["page_inserted"])
        finally:
            rt_pg.close()

        # D) Real `run_web14_yi9b.run_phase` mid-perception pause after 256 tokens MUST report >=256 (NOT 0!)
        #    and separate `upstream_acquisition_kind` from `acquisition_kind` & `presentation_origin`!
        p_out2 = d / "yi_mid_256"
        sig_d = d / "ctrl_d.json"
        class _CallSpyModel:
            def __init__(self, inner):
                self._inner = inner
                self.calls = 0
            def __call__(self, *a, **kw):
                self.calls += 1
                res = self._inner(*a, **kw)
                if self.calls >= 1:
                    sig_d.write_text(json.dumps({"action": "pause", "session_marker": "s_256", "seq": 1}), encoding="utf-8")
                return res
            def __getattr__(self, name):
                return getattr(self._inner, name)
        def _mk_bk_256(*, model_path, adapter_path, trusted_manifest_path, out_dir, source_revision, device):
            bk = t17._MergingChineseBackend(Path(out_dir), 64, {})
            bk.model_max_ctx = 1024
            bk.model = _CallSpyModel(bk.model)
            return bk
        args_d = argparse.Namespace(
            phase="phase1", backend="formal_yi9b", model_dir="M", adapter_dir="A", trusted_manifest="T",
            source_revision="80d5471b1eae28beae33e06eadbd4b48e74d4ce1", payload_dir=str(pay), out_dir=str(p_out2),
            device="cuda:0", per_gen_wall_sec=5.0, quiet_steps=0, read_mode="full_segmented", viewport_chars=None,
            assistant_bridge="none", relay_receipt=None, search_query=None, control_signal_file=str(sig_d),
        )
        with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": "0" * 64}), \
             mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_mk_bk_256):
            rc_d = run_web14_yi9b.run_phase(args_d)
        self.assertEqual(rc_d, 0)
        sd = json.loads((p_out2 / "summary_phase1.json").read_text(encoding="utf-8"))
        self.assertTrue(sd["paused_by_control"])
        self.assertEqual(sd["exit_reason"], "cooperative_control_exit")
        self.assertEqual(sd["phase_counters"]["perception_forward_tokens_this_phase"], 256)
        self.assertEqual(sd["events"][0]["upstream_acquisition_kind"], "windows_live_fetched_then_pushed")
        self.assertEqual(sd["events"][0]["acquisition_kind"], "local_pre_fetched_snapshot")
        self.assertEqual(sd["events"][0]["presentation_origin"], "program_snapshot_feed")
        self.assertTrue(sd["events"][0]["partial_pending"])
        self.assertEqual(sd["events"][0]["consumed_tokens_cursor"], 256)

    def test_03_hard_kill_seg0_recovery_stale_lock_guards_and_3seg_retract_tail_then_mid(self) -> None:
        d = self.base / "t03"
        d.mkdir(parents=True, exist_ok=True)

        # A) Legacy/hard-kill mid-seg0: external_events in_progress 0/1024, queue EMPTY -> reconcile + drain recovers!
        h_seg0 = d / "h_seg0"
        rt = IslandInternetRuntime(h_seg0)
        bk = t17._MergingChineseBackend(d / "bk_s0", 64, {})
        t17._attach_r12(rt, bk, chunk_size=16)
        e0 = rt.store.record_experience(
            lane="subject", action_kind="program_snapshot_presentation", snapshot_id=None,
            url="https://example.invalid/s0", title="首篇", scroll_offset=0, viewport_chars=12,
            total_chars=12, visible_text="甲乙丙丁戊己庚辛壬癸子丑", selected={}, unselected_candidates=[],
            change_status="n/a", diff_summary="", search_mode="", consumed_by_subject=False,
        )
        rt._free_store.enqueue_event(event_id=f"web_exp_{e0}", text="来源：首篇\n甲乙丙丁戊己庚辛壬癸子丑", label="program_snapshot_presentation", source_file="direct_api")
        rt._free_store.conn.execute("UPDATE external_events SET status='in_progress', consumed_tokens=0, total_tokens=1024 WHERE event_id=?", (f"web_exp_{e0}",))
        rt._free_store.conn.commit()
        rec0 = rt.reconcile_cross_db_state()
        self.assertIn(e0, rec0["reconciled_incomplete_ids"])
        q_row = rt.store.query_one("SELECT status, consumed_tokens, total_tokens FROM pending_subject_queue WHERE original_exp_id=?", (e0,))
        self.assertEqual(q_row["status"], "partial_pending")
        self.assertEqual(int(q_row["total_tokens"]), 1024)
        # Restore exact token length in stub row before draining real perception
        rt._free_store.conn.execute("UPDATE external_events SET total_tokens=NULL WHERE event_id=?", (f"web_exp_{e0}",))
        rt._free_store.conn.commit()
        dr0 = rt.drain_pending_subject_queue(per_gen_wall_sec=5.0)
        self.assertEqual(dr0["status"], "drained")
        self.assertEqual(dr0["consumed_exp_ids"], [e0])
        rt.close()

        # A2) Post-fix pre-enqueue check: seg0 enters pending_subject_queue BEFORE perceive_external_text!
        h_preq = d / "h_preq"
        rt_pq = IslandInternetRuntime(h_preq)
        bk_pq = t17._MergingChineseBackend(d / "bk_pq", 64, {})
        t17._attach_r12(rt_pq, bk_pq, chunk_size=16)
        seen_in_queue = {"ok": False}
        orig_perc = rt_pq._runner.perceive_external_text
        def _spy_perc(*a, **kw):
            qr = rt_pq.store.query_one("SELECT status FROM pending_subject_queue ORDER BY queue_id DESC LIMIT 1")
            seen_in_queue["ok"] = bool(qr and qr["status"] == "processing")
            return orig_perc(*a, **kw)
        rt_pq._runner.perceive_external_text = _spy_perc  # type: ignore
        rt_pq._record_and_optionally_perceive(
            lane="subject", action_kind="program_snapshot_presentation", snap_id=None, snap=None,
            url="https://example.invalid/pq", title="预入队", full_text="一二三四五六七八",
            scroll_offset=0, viewport_chars=None, selected={}, unselected_candidates=[], read_mode="fragment_browse",
        )
        self.assertTrue(seen_in_queue["ok"])
        rt_pq.close()

        # B) Provable stale own lock recovery vs strict refusal of live / unknown / foreign locks!
        h_lk = d / "h_lock"
        # Create valid v2 DB in child subprocess, then crash it with os._exit(9) while holding free_life.lock!
        worker_py = d / "lock_worker.py"
        worker_py.write_text(textwrap.dedent(f"""
            import os, sys, numpy as np
            from pathlib import Path
            for p in ({str(PKG)!r}, {str(R14)!r}, {str(FREE_DIR)!r}, {str(HERE)!r}):
                sys.path.insert(0, p)
            from free_engine import FreeLifeStore
            import test_r17_order53_cn_boundary_and_gate as t17
            home = Path({str(h_lk)!r})
            bk = t17._MergingChineseBackend(home / '_bk', 64, {{}})
            fs = FreeLifeStore(home / 'subject')
            fs.init_new(
                run_id='lock_test_run_56', backend_kind=bk.backend_kind, is_formal=False,
                identity=bk.identity(), config={{'sampling_mode':'native','model_max_ctx':128}},
                snn_arrays={{'w_rec': np.zeros((2,2))}}, assoc_arrays={{'m_mat': np.zeros((2,2))}},
                decode_rng_state={{'s':1}}, noise_rng_state={{'s':2}}, gate_rng_state={{'s':3}},
            )
            os._exit(9)
        """), encoding="utf-8")
        pr_lk = subprocess.run([sys.executable, "-B", "-X", "utf8", str(worker_py)], capture_output=True, text=True)
        self.assertEqual(pr_lk.returncode, 9, pr_lk.stderr)
        lock_p = h_lk / "subject" / "free_life.lock"
        self.assertTrue(lock_p.is_file())
        orig_lock_txt = lock_p.read_text(encoding="ascii")

        bk_lk = t17._MergingChineseBackend(h_lk / "_bk", 64, {})
        # B1) Legacy/unknown lock -> MUST REFUSE!
        lock_p.write_text("token=deadbeef pid=999999 utc=2026-01-01T00:00:00Z", encoding="ascii")
        fs_u = FreeLifeStore(h_lk / "subject")
        with self.assertRaises(RuntimeError) as cm_u:
            fs_u.open_for_resume(expected_backend_kind=bk_lk.backend_kind, expected_is_formal=False, expected_identity=bk_lk.identity(), expected_config={"sampling_mode": "native", "model_max_ctx": 128})
        self.assertIn("unknown_or_legacy_lock_missing", str(cm_u.exception))
        # B2) Live PID lock (current process!) -> MUST REFUSE!
        live_fs = FreeLifeStore(h_lk / "subject")
        live_payload = live_fs._format_lock_payload("livetok1234", "lock_test_run_56")
        lock_p.write_bytes(live_payload)
        with self.assertRaises(RuntimeError) as cm_l:
            live_fs.open_for_resume(expected_backend_kind=bk_lk.backend_kind, expected_is_formal=False, expected_identity=bk_lk.identity(), expected_config={"sampling_mode": "native", "model_max_ctx": 128})
        self.assertIn("lock_held_by_live_process", str(cm_l.exception))
        # B3) Wrong run_id lock -> MUST REFUSE!
        lock_p.write_text(orig_lock_txt.replace("lock_test_run_56", "other_run_99"), encoding="ascii")
        with self.assertRaises(RuntimeError) as cm_r:
            live_fs.open_for_resume(expected_backend_kind=bk_lk.backend_kind, expected_is_formal=False, expected_identity=bk_lk.identity(), expected_config={"sampling_mode": "native", "model_max_ctx": 128})
        self.assertIn("lock_run_id_mismatch", str(cm_r.exception))
        # B4) Exact provably-dead own lock from exited child -> RECOVERS CLEANLY and logs timeline!
        lock_p.write_text(orig_lock_txt, encoding="ascii")
        st_rec = live_fs.open_for_resume(expected_backend_kind=bk_lk.backend_kind, expected_is_formal=False, expected_identity=bk_lk.identity(), expected_config={"sampling_mode": "native", "model_max_ctx": 128})
        self.assertIn("recovered_stale_lock", st_rec)
        tl_rec = live_fs.conn.execute("SELECT COUNT(*) FROM timeline WHERE event_kind='stale_lock_recovered'").fetchone()[0]
        self.assertEqual(int(tl_rec), 1)
        live_fs.close()
        self.assertFalse(lock_p.exists())

        # C) 3-segment article: retract seg2 (tail) FIRST, then drain seg1 (middle)!
        rt3 = IslandInternetRuntime(d / "h_3seg")
        try:
            bk3 = t17._MergingChineseBackend(d / "bk_3s", 64, {})
            t17._attach_r12(rt3, bk3, chunk_size=16)
            t17._seed_nonzero_assoc(rt3)
            body3 = "甲乙丙丁戊己"
            sid3 = rt3.store.record_snapshot(
                source_id="s", requested_url="https://example.invalid/3s", final_url="https://example.invalid/3s",
                http_status=200, content_type="text/html", raw_sha256=_sha_txt(body3), raw_bytes_len=len(body3.encode("utf-8")),
                fetched_utc="2026-12-26T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                title="三段", parsed_text=body3, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
            )
            sn3 = rt3.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid3,))
            r0 = rt3._record_and_optionally_perceive(
                lane="subject", action_kind="program_snapshot_presentation", snap_id=sid3, snap=sn3,
                url=sn3["final_url"], title="三段", full_text=body3, scroll_offset=0, viewport_chars=None,
                exact_segment_chars=2, selected={}, unselected_candidates=[], read_mode="full_segmented",
            )
            self.assertEqual(r0["segment_count"], 3)
            qs = rt3.store.query_all("SELECT original_exp_id FROM pending_subject_queue WHERE action_kind='reading_continuation_segment' ORDER BY original_exp_id ASC")
            seg1_eid, seg2_eid = int(qs[0]["original_exp_id"]), int(qs[1]["original_exp_id"])
            grp = r0["reading_group_id"]
            self.assertTrue(bool(rt3.store.get_state(f"group_mod_json:{grp}", "")))
            rt3.retract_reading(seg2_eid, reason="tail_first_56")
            dr3 = rt3.drain_pending_subject_queue(per_gen_wall_sec=5.0)
            self.assertEqual(dr3["consumed_exp_ids"], [seg1_eid])
            self.assertEqual(rt3.store.get_state(f"group_mod_json:{grp}", ""), "")
            self.assertEqual(rt3.store.get_state(f"group_acc_json:{grp}", ""), "")
            self.assertEqual(rt3.store.get_state(f"group_prefix_closed:{grp}", ""), "1")
            mod_cnt = int(rt3._free_store.conn.execute("SELECT COUNT(*) FROM modulation_events").fetchone()[0])
            self.assertEqual(mod_cnt, 1)
            # Repeat retract MUST stay idempotent!
            ret_again = rt3.retract_reading(seg2_eid, reason="tail_repeat_56")
            self.assertTrue(ret_again["prefix_already_closed"])
            self.assertFalse(ret_again["flushed_prefix_accumulator"])
        finally:
            rt3.close()

    def test_04_real_cli_pre_publish_no_positives_and_block_research_closeout(self) -> None:
        d = self.base / "t04"
        d.mkdir(parents=True, exist_ok=True)
        cli_py = str(PKG / "cli.py")

        # 1) Real `cli.py pre-publish` on clean zero-positive archive!
        h_clean = d / "h_clean"
        _init_clean_zero_positive_home(h_clean)
        p_cls = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", cli_py, "pre-publish", "--home", str(h_clean), "--out", str(d / "pp_cls"), "--target-mode", "research_closeout"],
            capture_output=True, text=True,
        )
        self.assertEqual(p_cls.returncode, 0, p_cls.stderr + p_cls.stdout)
        j_cls = json.loads(p_cls.stdout)
        self.assertEqual(j_cls["verdict"], "ALLOW_RESEARCH_CLOSEOUT_NO_POSITIVES")
        self.assertTrue(j_cls["closeout_allowed"])

        p_rel = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", cli_py, "pre-publish", "--home", str(h_clean), "--out", str(d / "pp_rel"), "--target-mode", "release"],
            capture_output=True, text=True,
        )
        self.assertEqual(p_rel.returncode, 3, p_rel.stderr + p_rel.stdout)
        j_rel = json.loads(p_rel.stdout)
        self.assertEqual(j_rel["verdict"], "BLOCK_RELEASE")
        self.assertFalse(j_rel["release_allowed"])

        # Canonical contract accepts real NO_POSITIVES and rejects typo!
        ev_real = evaluate_dual_gate_entry("research_closeout", {"rc": p_cls.returncode, "allowed": j_cls["closeout_allowed"], "verdict": j_cls["verdict"]})
        self.assertTrue(ev_real["valid"])
        self.assertTrue(ev_real["allowed"])
        self.assertFalse(evaluate_dual_gate_entry("research_closeout", {"rc": 0, "allowed": True, "verdict": "ALLOW_RESEARCH_CLOSEOUT_ZERO_POSITIVE"})["valid"])

        # 2) Real `cli.py pre-publish` on faulted archive -> BLOCK_RESEARCH_CLOSEOUT rc=3!
        h_bad = d / "h_bad"
        _init_clean_zero_positive_home(h_bad)
        con_b = sqlite3.connect(str(h_bad / "internet.sqlite3"))
        con_b.execute("INSERT INTO pending_subject_queue(original_exp_id, event_key, action_kind, title, perception_text, status, enqueued_utc, updated_utc, skip_reason) VALUES(999,'web_exp_999','program_snapshot_presentation','坏','坏','skipped_failed','2026-12-26T00:00:00Z','2026-12-26T00:00:00Z','perception_failed:RuntimeError')")
        con_b.commit()
        con_b.close()
        p_blk = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", cli_py, "pre-publish", "--home", str(h_bad), "--out", str(d / "pp_blk"), "--target-mode", "research_closeout"],
            capture_output=True, text=True,
        )
        self.assertEqual(p_blk.returncode, 3, p_blk.stderr + p_blk.stdout)
        j_blk = json.loads(p_blk.stdout)
        self.assertEqual(j_blk["verdict"], "BLOCK_RESEARCH_CLOSEOUT")
        self.assertFalse(j_blk["closeout_allowed"])

        # Feed REAL pre-publish verdicts into `run_d3_attended_pipeline`:
        # 2a) BLOCK_RESEARCH_CLOSEOUT MUST fail closed (NOT fake green!)
        drv_blk = t18._SimulatedD3Driver(
            work_root=d / "w_blk", remote_disk_root=d / "r_blk", model_dir=d / "m", adapter_dir=d / "a", v18_src_tar=self.v18, events=[],
            dual_gate_mock_verdicts={
                "release": {"rc": p_rel.returncode, "allowed": j_rel["release_allowed"], "verdict": j_rel["verdict"]},
                "research_closeout": {"rc": p_blk.returncode, "allowed": j_blk["closeout_allowed"], "verdict": j_blk["verdict"]},
            },
        )
        rc_blk = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "pres_blk", session_marker="s56_blk", known_hosts_path=self.kh, driver=drv_blk,
        )
        self.assertFalse(rc_blk["ok"])
        self.assertEqual(rc_blk["status_bucket"], "failed_with_checkpoint")
        self.assertFalse(rc_blk["research_closeout_allowed"])
        self.assertFalse(rc_blk["formal_release_allowed"])

        # 2b) Clean zero-positive real verdicts -> separated cleanly from formal release!
        drv_zp = t18._SimulatedD3Driver(
            work_root=d / "w_zp", remote_disk_root=d / "r_zp", model_dir=d / "m", adapter_dir=d / "a", v18_src_tar=self.v18, events=[],
            dual_gate_mock_verdicts={
                "release": {"rc": p_rel.returncode, "allowed": j_rel["release_allowed"], "verdict": j_rel["verdict"]},
                "research_closeout": {"rc": p_cls.returncode, "allowed": j_cls["closeout_allowed"], "verdict": j_cls["verdict"]},
            },
        )
        rc_zp = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "pres_zp", session_marker="s56_zp", known_hosts_path=self.kh, driver=drv_zp,
        )
        self.assertTrue(rc_zp["ok"])
        self.assertTrue(rc_zp["diagnostic_run_completed"])
        self.assertTrue(rc_zp["clean_zero_positive_closeout"])
        self.assertTrue(rc_zp["research_closeout_allowed"])
        self.assertFalse(rc_zp["formal_release_allowed"])
        self.assertFalse(rc_zp["real_machine_executed"])
        self.assertEqual(rc_zp["status_bucket"], "driver_wired_simulated_io")


if __name__ == "__main__":
    unittest.main()
