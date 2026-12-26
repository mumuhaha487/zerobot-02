"""Order 57 offline regression suite:
1. Empty-dir isolated (`python -I`) bootstrap from single canonical deploy manifest (30 files).
2. Post-VM-allocation exception cleanup, independent reclaim & billing, control-link loss protection, honest rc=2 evidence.
3. Real mid-seg0 abrupt stop/timeout (single & multi-segment) vs uninterrupted baseline: zero re-feed, zero dropped tail,
   plus distinct presentation_id allowing intentional same-URL/same-text revisits.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14 = PKG.parent
for _p in (str(PKG), str(R14), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from d3_attended_entry import run_d3_attended_pipeline
from d3_driver_contract import sha256_file
from d3_remote_runner import execute_d3_remote_session
from deploy_control import (
    REQUIRED_BOOTSTRAP_FILES,
    REQUIRED_DEPLOY_FILES,
    build_deploy_bundle,
    verify_deploy_bundle_preflight,
    verify_empty_dir_bootstrap_preflight,
)
import run_web14_yi9b
from runtime import IslandInternetRuntime
import test_r17_order53_cn_boundary_and_gate as t17
import test_r18_order54_d3_attended_drill as t18

PRIVATE_ADAPTER_DIR_ENV = "ZB02_TEST_ADAPTER_DIR"


def _make_v18_tar(path: Path) -> Path:
    with tarfile.open(str(path), "w:gz") as tf:
        for nm, ct in (("adapter_config.json", b"{}"), ("adapter_model.safetensors", b"SIM57")):
            ti = tarfile.TarInfo(nm)
            ti.size = len(ct)
            tf.addfile(ti, io.BytesIO(ct))
    return path


def _make_payload(pay_dir: Path, items_p1: list[dict], items_p2: list[dict] | None = None) -> Path:
    raw_dir = pay_dir / "raw_files"
    raw_dir.mkdir(parents=True, exist_ok=True)
    p1_out = []
    for idx, spec in enumerate(items_p1):
        body = str(spec["body"])
        title = str(spec.get("title") or f"测试页{idx}")
        html = f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title></head><body><p>{body}</p></body></html>".encode("utf-8")
        fn = f"p1_{idx}.html"
        (raw_dir / fn).write_bytes(html)
        p1_out.append({
            "role": "fresh_public_web",
            "action_kind": str(spec.get("action_kind") or "program_snapshot_presentation"),
            "source_id": "s1",
            "url": str(spec.get("url") or f"https://example.invalid/art_{idx}"),
            "raw_file": fn,
            "raw_sha256": hashlib.sha256(html).hexdigest(),
            "content_type": "text/html; charset=utf-8",
            "acquisition_kind": "synthetic_offline_loopback",
        })
    p2_out = []
    for idx, spec in enumerate(items_p2 or []):
        body = str(spec["body"])
        title = str(spec.get("title") or f"二阶段页{idx}")
        html = f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title></head><body><p>{body}</p></body></html>".encode("utf-8")
        fn = f"p2_{idx}.html"
        (raw_dir / fn).write_bytes(html)
        p2_out.append({
            "role": "fresh_public_web",
            "action_kind": str(spec.get("action_kind") or "program_snapshot_presentation"),
            "source_id": "s1",
            "url": str(spec.get("url") or f"https://example.invalid/p2_{idx}"),
            "raw_file": fn,
            "raw_sha256": hashlib.sha256(html).hexdigest(),
            "content_type": "text/html; charset=utf-8",
            "acquisition_kind": "synthetic_offline_loopback",
        })
    (pay_dir / "payload_manifest.json").write_text(
        json.dumps({
            "schema": "zb02_d3_public_payload_manifest_v2",
            "replay_items": [],
            "fresh_phase1_articles": p1_out,
            "fresh_articles": p2_out,
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    return pay_dir


class TestOrder57BootstrapCleanupAndSeg0(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="zb57_cls_")
        cls.base = Path(cls._td.name)
        cls.bundle_tar = cls.base / "order57_bundle.tar.gz"
        cls.bundle_mf = cls.base / "order57_manifest.json"
        binfo = build_deploy_bundle(out_tar=cls.bundle_tar, out_manifest=cls.bundle_mf)
        cls.bundle_sha = binfo["tar_sha256"]
        cls.kh = cls.base / "mock_kh"
        cls.kh.write_text("mock_pin\n", encoding="utf-8")
        cls.v18 = _make_v18_tar(cls.base / "sim_v18.tar.gz")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_01_empty_dir_isolated_bootstrap_and_adapter_manifest_sync(self) -> None:
        mf = json.loads(self.bundle_mf.read_text(encoding="utf-8"))
        self.assertEqual(mf["schema"], "zb02_deploy_manifest_v3")
        self.assertIn("island_internet/d3_driver_contract.py", REQUIRED_DEPLOY_FILES)
        self.assertIn("island_internet/d3_remote_runner.py", REQUIRED_DEPLOY_FILES)
        self.assertEqual(REQUIRED_BOOTSTRAP_FILES, ("island_internet/d3_remote_runner.py",))
        self.assertIn("island_internet/d3_remote_runner.py", mf["bootstrap_files"])
        self.assertIn("runtime_dependency_contract", mf)

        # 1) Blank temp dir with `python -I` (zero repo PYTHONPATH) -> reaches preflight_bootstrap_verified!
        boot_ok = verify_empty_dir_bootstrap_preflight(
            self.bundle_tar, expected_bundle_sha256=self.bundle_sha, bootstrap_runner_path=PKG / "d3_remote_runner.py"
        )
        self.assertTrue(boot_ok["ok"], boot_ok)
        self.assertEqual(boot_ok["result"]["stage"], "preflight_bootstrap_verified")
        self.assertTrue(boot_ok["result"]["contract_imported_from_verified_tree"])
        self.assertFalse(boot_ok["result"]["inference_called"])

        # 2) Full preflight embeds empty-dir bootstrap check cleanly
        pf = verify_deploy_bundle_preflight(self.bundle_tar, preserve_dir=self.base / "t01_pf")
        self.assertTrue(pf["ok"], pf)
        self.assertTrue(pf["empty_dir_bootstrap"]["ok"])

        # 3) Missing bundle, wrong bundle SHA, tampered bootstrap runner, missing model_dir -> stop at preflight!
        d = self.base / "t01_neg"
        d.mkdir(parents=True, exist_ok=True)
        iso_env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "HOME")}
        iso_env["PYTHONNOUSERSITE"] = "1"
        r_copy = d / "d3_remote_runner.py"
        shutil.copy2(PKG / "d3_remote_runner.py", r_copy)

        p_miss = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(r_copy), "--bootstrap-verify-only", "--work-root", str(d / "wm"), "--bundle-tar", str(d / "absent.tar.gz"), "--expected-bundle-sha256", self.bundle_sha],
            cwd=str(d), env=iso_env, capture_output=True, text=True,
        )
        self.assertEqual(p_miss.returncode, 2)
        self.assertIn("bundle_tar_missing", p_miss.stdout)

        p_badsha = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(r_copy), "--bootstrap-verify-only", "--work-root", str(d / "ws"), "--bundle-tar", str(self.bundle_tar), "--expected-bundle-sha256", "0" * 64],
            cwd=str(d), env=iso_env, capture_output=True, text=True,
        )
        self.assertEqual(p_badsha.returncode, 2)
        self.assertIn("bundle_sha256_mismatch", p_badsha.stdout)

        # Tampered bootstrap runner hash rejected against manifest bootstrap_files!
        r_tamp = d / "tampered_runner.py"
        r_tamp.write_text(r_copy.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        p_tamp = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(r_tamp), "--bootstrap-verify-only", "--work-root", str(d / "wt"), "--bundle-tar", str(self.bundle_tar), "--expected-bundle-sha256", self.bundle_sha],
            cwd=str(d), env=iso_env, capture_output=True, text=True,
        )
        self.assertEqual(p_tamp.returncode, 2)
        self.assertIn("bootstrap_runner_sha256_mismatch", p_tamp.stdout)

        # Missing base model dir stopped honestly at preflight!
        p_deps = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(r_copy), "--bootstrap-verify-only", "--check-runtime-deps", "--work-root", str(d / "wd"), "--bundle-tar", str(self.bundle_tar), "--expected-bundle-sha256", self.bundle_sha, "--model-dir", str(d / "no_model_here")],
            cwd=str(d), env=iso_env, capture_output=True, text=True,
        )
        self.assertEqual(p_deps.returncode, 2)
        self.assertIn("model_dir_missing", p_deps.stdout)

        # Private adapter check (env-injected path only): runner SHA mismatch refused, real colab 0.7.5 usage parsed!
        pa_env = os.environ.get(PRIVATE_ADAPTER_DIR_ENV, "").strip()
        if pa_env and Path(pa_env).is_dir():
            if pa_env not in sys.path:
                sys.path.insert(0, pa_env)
            import raksmart_d3_adapter as adp
            spec = json.loads((Path(pa_env) / "ADAPTER_PROTOCOL_SPEC.json").read_text(encoding="utf-8"))
            self.assertEqual(adp.ADAPTER_VERSION, spec["files"]["raksmart_d3_adapter.py"]["driver_version"])
            dobj = adp.RaksmartColabD3Driver()
            dobj._cfg_cache = {
                "colab_bin": "colab_mock", "remote_work_root": "/tmp/wr", "remote_tls_dir": "/tmp/tls",
                "remote_model_dir": "/tmp/m", "remote_adapter_dir": "/tmp/a",
                "expected_target_bytes": 10, "expected_target_sha256": "0" * 64,
                "stage_dir": "/tmp/st", "target_archive_path": "/tmp/st/v18.tar.gz", "target_archive_name": "v18.tar.gz",
                "env_txt_path": "NONE", "mirror_module_root": "NONE",
            }
            real_banner_s = "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.7.5)\n[colab] No active sessions found on server.\n"
            real_banner_u = "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.7.5)\nCurrent balance: 1803.74 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
            with mock.patch.object(adp.subprocess, "run", side_effect=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=real_banner_s if cmd[-1] == "sessions" else real_banner_u, stderr="")):
                up = dobj.snapshot_compute_usage()
            self.assertEqual(up, {"active_sessions": [], "active_assignments": 0, "usage_rate_per_hr": 0.0, "balance_units": 1803.74})

            with mock.patch.object(adp.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout="ZB02_DIRS_OK\n", stderr="")):
                with self.assertRaises(RuntimeError) as cm_sha:
                    dobj.run_remote_compute(
                        {"vm_session_id": "s"}, {"server_cert_pem": "C", "server_cert_sha256": "0" * 64, "relay_endpoint_ref": {"host": "127.0.0.1", "port": 1}},
                        {"session_marker": "s", "bundle_tar": str(self.bundle_tar), "bundle_sha256": self.bundle_sha, "remote_runner_path": str(PKG / "d3_remote_runner.py"), "remote_runner_sha256": "f" * 64, "preserve_dir": str(d / "ap"), "ssh_client": None},
                    )
                self.assertIn("remote_runner_sha256_mismatch_before_upload", str(cm_sha.exception))

    def test_02_post_vm_exceptions_combined_cleanup_ctrl_loss_and_rc2_evidence(self) -> None:
        d = self.base / "t02"
        d.mkdir(parents=True, exist_ok=True)

        # A) Cert exchange raises AFTER VM allocation -> MUST stop owned VM & check post_usage!
        class _CertBoom(t18._SimulatedD3Driver):
            def exchange_public_cert_pin(self, vm_info, session_marker):
                raise RuntimeError("boom_cert_exchange")

        drv_c = _CertBoom(work_root=d / "wc", remote_disk_root=d / "rc", model_dir=d / "m", adapter_dir=d / "a", v18_src_tar=self.v18, events=[])
        res_c = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "pc", session_marker="s57_cert", known_hosts_path=self.kh, driver=drv_c,
        )
        self.assertTrue(res_c["vm_allocated_by_this_run"])
        self.assertTrue(res_c["vm_stop_called"])
        self.assertEqual(drv_c.vm_stop_calls, 1)
        self.assertIsNotNone(res_c["post_usage"])
        self.assertEqual(res_c["reclaim_status"], "verified_reclaimed")
        self.assertEqual(res_c["primary_error"]["stage"], "direct_transfer_relay_start")
        self.assertEqual(res_c["status_bucket"], "failed_with_checkpoint")

        # B) Relay start raises AFTER VM allocation -> MUST stop owned VM & check post_usage!
        class _RelayBoom(t18._SimulatedD3Driver):
            def start_ephemeral_relay(self, ssh_client, plan, vm_cert_info, session_marker):
                raise RuntimeError("boom_relay_start")

        drv_r = _RelayBoom(work_root=d / "wr", remote_disk_root=d / "rr", model_dir=d / "m", adapter_dir=d / "a", v18_src_tar=self.v18, events=[])
        res_r = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "pr", session_marker="s57_relay", known_hosts_path=self.kh, driver=drv_r,
        )
        self.assertTrue(res_r["vm_stop_called"])
        self.assertEqual(drv_r.vm_stop_calls, 1)
        self.assertIsNotNone(res_r["post_usage"])
        self.assertEqual(res_r["reclaim_status"], "verified_reclaimed")
        self.assertEqual(res_r["primary_error"]["stage"], "direct_transfer_relay_start")

        # C) Combined fault: remote compute raises + relay cleanup raises + stop_owned_vm raises -> post_usage STILL runs & primary error preserved!
        class _TripleBoom(t18._SimulatedD3Driver):
            def run_remote_compute(self, vm_info, relay_info, plan, control_callback=None):
                raise RuntimeError("first_compute_boom")
            def read_remote_proc_identity(self, ssh_client, pid):
                raise RuntimeError("relay_proc_boom")
            def stop_owned_vm(self, vm_info, session_marker):
                self.vm_stop_calls += 1
                raise RuntimeError("vm_stop_boom")

        drv_t = _TripleBoom(work_root=d / "wt", remote_disk_root=d / "rt", model_dir=d / "m", adapter_dir=d / "a", v18_src_tar=self.v18, events=[])
        res_t = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "pt", session_marker="s57_triple", known_hosts_path=self.kh, driver=drv_t,
        )
        self.assertEqual(drv_t.vm_stop_calls, 1)
        self.assertIsNotNone(res_t["post_usage"])
        self.assertEqual(res_t["primary_error"]["stage"], "remote_compute_run")
        self.assertTrue(any("relay_cleanup_exception" in a for a in res_t["alerts"]))
        self.assertTrue(any("owned_vm_stop_exception" in a for a in res_t["alerts"]))

        # D) post_usage query raises -> unknown_billing_alert surfaced!
        drv_u = t18._SimulatedD3Driver(
            work_root=d / "wu", remote_disk_root=d / "ru", model_dir=d / "m", adapter_dir=d / "a",
            v18_src_tar=self.v18, events=[], post_stop_query_raises=True,
        )
        res_u = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "pu", session_marker="s57_bill", known_hosts_path=self.kh, driver=drv_u,
        )
        self.assertIn("unknown_billing_alert", res_u["alerts"])

        # E) Control-channel poll loss -> bounded protection, blocks phase2, alerts, fails closed!
        def _get(n, dst, eb, es):
            dst.write_bytes(self.v18.read_bytes())
            return {"object": n, "bytes": self.v18.stat().st_size, "sha256": sha256_file(dst)}
        def _put(n, src):
            return {"object": n, "bytes": src.stat().st_size, "sha256": sha256_file(src), "http_status": 201}
        def _base(mp, ap, mf):
            mf.write_text("{}")
            return {"ok": True, "manifest_sha256": "x"}
        phases_seen: list[str] = []
        def _p_loss(ph, ctx):
            phases_seen.append(ph)
            for _ in range(4):
                ctx["poll_control"]()
            lp = ctx["out_dir"] / f"{ph}.log"
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text("paused\n", encoding="utf-8")
            sp = ctx["out_dir"] / f"summary_{ph}.json"
            sp.write_text(json.dumps({"phase": ph, "paused_by_control": True, "control_signal": "pause", "exit_reason": "cooperative_control_exit"}), encoding="utf-8")
            return {"pid": 5001, "rc": 0, "elapsed_sec": 0.05, "log_path": lp, "summary_path": sp, "summary": {"phase": ph, "paused_by_control": True, "control_signal": "pause", "exit_reason": "cooperative_control_exit"}}
        def _poll_dead():
            raise ConnectionResetError("relay_ctrl_lost")
        rr_loss = execute_d3_remote_session(
            work_root=d / "w_loss", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "m", adapter_dir=d / "a", expected_v18_bytes=self.v18.stat().st_size,
            expected_v18_sha256="0" * 64, max_consecutive_ctrl_poll_errors=3,
            transfer_get_fn=_get, transfer_put_fn=_put, baseline_verify_fn=_base,
            phase_runner_fn=_p_loss, control_poll_fn=_poll_dead,
        )
        self.assertTrue(rr_loss["control_state"]["control_channel_lost"])
        self.assertEqual(rr_loss["diagnostic_status"], "failed")
        self.assertEqual(rr_loss["failed_stage"], "control_channel_lost")
        self.assertEqual(phases_seen, ["phase1"])  # phase2 NEVER started!

        # F) Honest rc=2 cooperative exit evidence preservation: missing inference_called stays None (NOT False)!
        def _p_rc2_missing_inf(ph, ctx):
            lp = ctx["out_dir"] / f"{ph}.log"
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(json.dumps({"phase": ph, "status": "blocked_by_user_control", "control": "pause"}) + "\n", encoding="utf-8")
            return {"pid": 5002, "rc": 2, "elapsed_sec": 0.02, "log_path": lp, "summary_path": ctx["out_dir"] / f"summary_{ph}.json", "summary": {}}
        rr_unk = execute_d3_remote_session(
            work_root=d / "w_rc2u", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "m", adapter_dir=d / "a", expected_v18_bytes=self.v18.stat().st_size,
            expected_v18_sha256="0" * 64, transfer_get_fn=_get, transfer_put_fn=_put,
            baseline_verify_fn=_base, phase_runner_fn=_p_rc2_missing_inf,
        )
        self.assertEqual(rr_unk["diagnostic_status"], "paused_by_control")
        self.assertIsNone(rr_unk["inference_called"])  # Unknown, NOT guessed False!
        self.assertEqual(rr_unk["archive_state"], "no_archive_yet")

    def test_03_mid_seg0_abrupt_stop_no_refeed_no_tail_loss_and_revisit_isolation(self) -> None:
        d = self.base / "t03"
        d.mkdir(parents=True, exist_ok=True)

        def _mk_args(phase: str, pay: Path, out_d: Path, vp: int | None = None) -> argparse.Namespace:
            return argparse.Namespace(
                phase=phase, backend="formal_yi9b", model_dir="M", adapter_dir="A", trusted_manifest="T",
                source_revision="80d5471b1eae28beae33e06eadbd4b48e74d4ce1", payload_dir=str(pay), out_dir=str(out_d),
                device="cuda:0", per_gen_wall_sec=5.0, quiet_steps=0, read_mode="full_segmented", viewport_chars=vp,
                assistant_bridge="none", relay_receipt=None, search_query=None, control_signal_file=None,
            )

        def _mk_stats(out_d: Path) -> dict:
            rt = IslandInternetRuntime(out_d / "home")
            try:
                exps = rt.store.query_all("SELECT exp_id, unseen_intervals_json, reading_status FROM experience_events ORDER BY exp_id ASC")
                qs = rt.store.query_all("SELECT status, consumed_tokens FROM pending_subject_queue ORDER BY original_exp_id ASC")
                import sqlite3
                sc = sqlite3.connect(str(out_d / "home" / "subject" / "free_life.sqlite3"))
                try:
                    tot_p = int(sc.execute("SELECT value_text FROM meta WHERE key='total_tokens_perceived'").fetchone()[0])
                    mods = int(sc.execute("SELECT COUNT(*) FROM modulation_events").fetchone()[0])
                    wb = int(sc.execute("SELECT COUNT(*) FROM timeline WHERE event_kind='perception' AND json_extract(detail_json, '$.assoc_wrote')=1").fetchone()[0])
                    gates = int(sc.execute("SELECT COUNT(*) FROM timeline WHERE event_kind='gate_closed'").fetchone()[0]) + int(sc.execute("SELECT COUNT(*) FROM utterances").fetchone()[0])
                finally:
                    sc.close()
                return {
                    "exp_count": len(exps),
                    "last_unseen": json.loads(exps[-1]["unseen_intervals_json"]) if exps else None,
                    "q_statuses": [q["status"] for q in qs],
                    "total_tokens_perceived": tot_p,
                    "modulation_events": mods,
                    "assoc_writebacks": wb,
                    "gate_draws": gates,
                }
            finally:
                rt.close()

        # Case A: Multi-segment article (3 segments): compare uninterrupted baseline vs abrupt mid-seg0 stop + phase2 resume!
        body_m = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉"
        pay_m = _make_payload(d / "pay_multi", [{"body": body_m, "title": "多段"}])

        def _mk_bk_base(*, model_path, adapter_path, trusted_manifest_path, out_dir, source_revision, device):
            bk = t17._MergingChineseBackend(Path(out_dir), 64, {})
            bk.model_max_ctx = 256
            return bk

        base_out = d / "multi_base"
        with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": "0" * 64}), \
             mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_mk_bk_base):
            self.assertEqual(run_web14_yi9b.run_phase(_mk_args("phase1", pay_m, base_out, vp=8)), 0)
        st_base = _mk_stats(base_out)
        self.assertGreaterEqual(st_base["exp_count"], 3)
        self.assertEqual(st_base["last_unseen"], [])

        # Abrupt mid-seg0 crash BEFORE _feed_item_to_subject returns!
        crash_out = d / "multi_crash"
        class _AbruptCrashError(BaseException):
            pass
        def _mk_bk_crash(*, model_path, adapter_path, trusted_manifest_path, out_dir, source_revision, device):
            bk = t17._MergingChineseBackend(Path(out_dir), 64, {})
            bk.model_max_ctx = 256
            class _BoomOnFirst:
                def __init__(self, inner):
                    self._inner = inner
                def __call__(self, *a, **kw):
                    raise _AbruptCrashError("simulated_mid_seg0_hard_stop")
                def __getattr__(self, name):
                    return getattr(self._inner, name)
            bk.model = _BoomOnFirst(bk.model)
            return bk
        with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": "0" * 64}), \
             mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_mk_bk_crash):
            with self.assertRaises(_AbruptCrashError):
                run_web14_yi9b.run_phase(_mk_args("phase1", pay_m, crash_out, vp=8))

        # Verify batch_plan & ALL segments were ALREADY durably persisted before forward pass!
        rt_mid = IslandInternetRuntime(crash_out / "home")
        try:
            bp_mid = json.loads(rt_mid.store.get_state("batch_plan_json", "{}"))
            self.assertIsNotNone(bp_mid["items"][0]["exp_id"])
            self.assertEqual(bp_mid["items"][0]["state"], "queued")
            self.assertEqual(len(bp_mid["items"][0]["segment_exp_ids"]), st_base["exp_count"])
            # Note: Python exception triggered `_record_single_segment`'s skipped_failed handler; simulate hard-kill
            # state where seg0 stayed `processing` without running Python's `except Exception:`!
            rt_mid.store.conn.execute("UPDATE pending_subject_queue SET status='processing' WHERE original_exp_id=?", (bp_mid["items"][0]["exp_id"],))
            rt_mid.store.conn.commit()
        finally:
            rt_mid.close()

        # Cross-process phase2 resume -> MUST equal uninterrupted baseline (zero re-feed, zero dropped tail)!
        with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": "0" * 64}), \
             mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_mk_bk_base):
            self.assertEqual(run_web14_yi9b.run_phase(_mk_args("phase2", pay_m, crash_out, vp=8)), 0)
        st_rec = _mk_stats(crash_out)
        self.assertEqual(st_rec["exp_count"], st_base["exp_count"])
        self.assertEqual(st_rec["total_tokens_perceived"], st_base["total_tokens_perceived"])
        self.assertEqual(st_rec["modulation_events"], st_base["modulation_events"])
        self.assertEqual(st_rec["assoc_writebacks"], st_base["assoc_writebacks"])
        self.assertEqual(st_rec["gate_draws"], st_base["gate_draws"])
        self.assertEqual(st_rec["last_unseen"], [])

        # Case C: Single-segment abrupt mid-seg0 stop + phase2 resume vs uninterrupted baseline!
        pay_single = _make_payload(d / "pay_single", [{"body": "单段正文内容甲乙丙丁", "title": "单段"}])
        sg_base = d / "single_base"
        with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": "0" * 64}), \
             mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_mk_bk_base):
            self.assertEqual(run_web14_yi9b.run_phase(_mk_args("phase1", pay_single, sg_base, vp=100)), 0)
        st_sg_base = _mk_stats(sg_base)
        self.assertEqual(st_sg_base["exp_count"], 1)

        sg_crash = d / "single_crash"
        with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": "0" * 64}), \
             mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_mk_bk_crash):
            with self.assertRaises(_AbruptCrashError):
                run_web14_yi9b.run_phase(_mk_args("phase1", pay_single, sg_crash, vp=100))
        rt_sg_mid = IslandInternetRuntime(sg_crash / "home")
        try:
            bp_sg = json.loads(rt_sg_mid.store.get_state("batch_plan_json", "{}"))
            self.assertIsNotNone(bp_sg["items"][0]["exp_id"])
            rt_sg_mid.store.conn.execute("UPDATE pending_subject_queue SET status='processing' WHERE original_exp_id=?", (bp_sg["items"][0]["exp_id"],))
            rt_sg_mid.store.conn.commit()
        finally:
            rt_sg_mid.close()
        with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": "0" * 64}), \
             mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_mk_bk_base):
            self.assertEqual(run_web14_yi9b.run_phase(_mk_args("phase2", pay_single, sg_crash, vp=100)), 0)
        st_sg_rec = _mk_stats(sg_crash)
        self.assertEqual(st_sg_rec, st_sg_base)

        # Case B: Intentional revisit of SAME URL/title + different-length same-prefix body -> NOT deduplicated!
        pay_rev = _make_payload(
            d / "pay_revisit",
            [
                {"body": "重复同文内容一二三四五六", "title": "同题", "url": "https://example.invalid/same"},
                {"body": "重复同文内容一二三四五六七八九十", "title": "同题", "url": "https://example.invalid/same"},
            ],
        )
        rev_out = d / "revisit_out"
        with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": "0" * 64}), \
             mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_mk_bk_base):
            self.assertEqual(run_web14_yi9b.run_phase(_mk_args("phase1", pay_rev, rev_out, vp=100)), 0)
        rt_rev = IslandInternetRuntime(rev_out / "home")
        try:
            exps_rev = rt_rev.store.query_all("SELECT reading_group_id, selected_json FROM experience_events ORDER BY exp_id ASC")
            self.assertEqual(len(exps_rev), 2)
            p_ids = {json.loads(r["selected_json"])["presentation_id"] for r in exps_rev}
            g_ids = {r["reading_group_id"] for r in exps_rev}
            self.assertEqual(len(p_ids), 2)
            self.assertEqual(len(g_ids), 2)
        finally:
            rt_rev.close()


if __name__ == "__main__":
    unittest.main()
