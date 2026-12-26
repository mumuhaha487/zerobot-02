"""Order 55 end-to-end offline drills: live mid-phase control, fresh phase1/phase2,
dual-DB restore, combined faults, CN boundary char spans, 3-seg tail retract & unknown origin.

- 100% offline: zero network, zero SSH, zero Colab VM, zero credentials, zero real models.
- Uses real subprocesses, real dual SQLite DBs, real tar unpack+restore, and loopback HTTP only.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import http.server
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from typing import Any
from unittest import mock
import urllib.request

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14 = PKG.parent
FREE_ROOT = R14 / "island_free_life"
SNN_ROOT = R14 / "snn_reentry"
for _p in (str(HERE), str(PKG), str(R14), str(FREE_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_web14_yi9b  # type: ignore
from _r12_once_only_dual_proc_worker import _attach as _attach_r12  # type: ignore
from d3_attended_entry import (
    prepare_public_payload_from_fetcher,
    read_d3_control_status,
    run_d3_attended_pipeline,
    write_d3_control_command,
)
from d3_driver_contract import (
    evaluate_dual_gate_entry,
    extract_honest_phase_counters,
    sha256_file,
    validate_public_payload_dir,
)
from d3_remote_runner import execute_d3_remote_session, safe_extract_tar
from deploy_control import build_deploy_bundle
from release_gate_r6 import compute_health_from_home  # type: ignore
from runtime import IslandInternetRuntime  # type: ignore
from test_r16_order52_continuity import _seed_nonzero_assoc  # type: ignore
from test_r17_order53_cn_boundary_and_gate import _MergingChineseBackend  # type: ignore
from test_r18_order54_d3_attended_drill import _SimulatedD3Driver  # type: ignore


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class _TwoArticleChineseHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return None

    def do_GET(self) -> None:
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        if self.path == "/feed.xml":
            body = (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<rss version="2.0"><channel><title>双篇合成源</title>'
                f'<item><title>窗外雨后青苔</title><link>{base}/a1.html</link></item>'
                f'<item><title>夜半楼道灯影</title><link>{base}/a2.html</link></item>'
                "</channel></rss>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/rss+xml; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/a1.html":
            body = (
                "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>窗外雨后青苔</title></head>"
                "<body><article><h1>窗外雨后青苔</h1><p>雨停之后石阶泛出湿润的光泽，墙角的青苔贴着砖缝慢慢舒展开来。</p></article></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/a2.html":
            body = (
                "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>夜半楼道灯影</title></head>"
                "<body><article><h1>夜半楼道灯影</h1><p>声控灯在三楼转角亮了几秒，把扶手栏杆的影子斜斜投在粉刷墙面上。</p></article></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()


class TestOrder55LiveCtrlAndFaults(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td_obj = tempfile.TemporaryDirectory(prefix="zb55_cls_")
        cls.base = Path(cls._td_obj.name)
        cls.bundle_tar = cls.base / "order55_bundle.tar.gz"
        cls.bundle_mf = cls.base / "order55_manifest.json"
        cls.bundle_sha = build_deploy_bundle(out_tar=cls.bundle_tar, out_manifest=cls.bundle_mf)["tar_sha256"]
        cls.known_hosts = cls.base / "mock_kh"
        cls.known_hosts.write_text("mock_pin\n", encoding="utf-8")
        cls.v18_tar = cls.base / "sim_v18.tar.gz"
        with tarfile.open(str(cls.v18_tar), "w:gz") as tf:
            for name, content in (("adapter_config.json", b"{}"), ("adapter_model.safetensors", b"SIM")):
                ti = tarfile.TarInfo(name=name)
                ti.size = len(content)
                tf.addfile(ti, io.BytesIO(content))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td_obj.cleanup()

    def test_01_live_mid_phase_cli_pause_stop_reap_and_expiry(self) -> None:
        d = self.base / "t01"
        d.mkdir(parents=True, exist_ok=True)
        # Verify CLI `control` subcommand enforces stop > pause priority & status read
        pres = d / "pres_cli"
        p_cmd1 = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(PKG / "d3_attended_entry.py"), "control",
             "--preserve-dir", str(pres), "--session-marker", "sess_ctrl_55", "--action", "pause"],
            capture_output=True, text=True,
        )
        self.assertEqual(p_cmd1.returncode, 0, p_cmd1.stderr)
        self.assertEqual(json.loads(p_cmd1.stdout)["action"], "pause")
        write_d3_control_command(preserve_dir=pres, session_marker="sess_ctrl_55", action="stop")
        # Attempting pause AFTER stop MUST NOT downgrade stop!
        rec3 = write_d3_control_command(preserve_dir=pres, session_marker="sess_ctrl_55", action="pause")
        self.assertEqual(rec3["action"], "stop")
        self.assertEqual(read_d3_control_status(pres)["command"]["action"], "stop")

        # Real child subprocess mid-phase1 pause test (NOT between phases!)
        w1 = d / "work_mid_pause"
        rd1 = d / "disk_mid_pause"
        rd1.mkdir(parents=True, exist_ok=True)
        acks1: list[dict[str, Any]] = []
        child_script = d / "slow_child.py"
        child_script.write_text(
            "import json, pathlib, sqlite3, sys, time\n"
            "home = pathlib.Path(sys.argv[1]); sig_p = pathlib.Path(sys.argv[2]); sum_p = pathlib.Path(sys.argv[3]); hang = (sys.argv[4] == 'hang')\n"
            "home.mkdir(parents=True, exist_ok=True); (home/'subject').mkdir(parents=True, exist_ok=True)\n"
            "ic = sqlite3.connect(str(home/'internet.sqlite3'))\n"
            "ic.execute('CREATE TABLE IF NOT EXISTS runtime_state(key TEXT PRIMARY KEY, value_text TEXT NOT NULL, updated_utc TEXT NOT NULL)')\n"
            "ic.execute(\"INSERT OR REPLACE INTO runtime_state VALUES('marker','phase1_started','2026-12-26T00:00:00Z')\"); ic.commit()\n"
            "sc = sqlite3.connect(str(home/'subject'/'free_life.sqlite3'))\n"
            "sc.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value_text TEXT)')\n"
            "sc.execute(\"INSERT OR REPLACE INTO meta VALUES('pending_generation_json','{\\\"gen_seq\\\":1}')\"); sc.commit(); sc.close()\n"
            "seen = None\n"
            "for _ in range(200):\n"
            "    if not hang:\n"
            "        row = ic.execute(\"SELECT value_text FROM runtime_state WHERE key='pause_requested'\").fetchone()\n"
            "        srow = ic.execute(\"SELECT value_text FROM runtime_state WHERE key='stop_requested'\").fetchone()\n"
            "        if (srow and srow[0]=='1') or (row and row[0]=='1') or sig_p.is_file():\n"
            "            seen = 'stop' if (srow and srow[0]=='1') else 'pause'; break\n"
            "    time.sleep(0.05)\n"
            "ic.close()\n"
            "sum_p.write_text(json.dumps({'phase':'phase1','seen_mid_phase':seen,'paused_by_control':seen is not None,'control_signal':seen,'exit_reason':'cooperative_control_exit' if seen else 'completed','phase_counters':{'process_started':True,'perception_forward_tokens_this_phase':5,'total_tokens_perceived':5,'generation_attempts':0,'verified_model_outputs':0,'actual_generated_tokens':0,'native_eos_count':0,'inference_called':True}}), encoding='utf-8')\n",
            encoding="utf-8",
        )
        ctrl_box: dict[str, Any] = {"cmd": None}
        phase_calls: list[str] = []

        def _spawn_slow(phase: str, ctx: dict[str, Any], *, hang: bool = False) -> dict[str, Any]:
            phase_calls.append(phase)
            sum_p = ctx["out_dir"] / f"summary_{phase}.json"
            log_p = ctx["out_dir"] / f"{phase}.log"
            t0 = time.monotonic()
            with log_p.open("wb") as lf:
                pr = subprocess.Popen(
                    [sys.executable, "-B", "-u", "-X", "utf8", str(child_script), str(ctx["home_dir"]), str(ctx["ctrl_sig_file"]), str(sum_p), "hang" if hang else "resp"],
                    stdout=lf, stderr=subprocess.STDOUT,
                )
                forced = None
                seen_at = None
                while pr.poll() is None:
                    sig = ctx["poll_control"]()
                    if sig in ("pause", "stop") and seen_at is None:
                        seen_at = time.monotonic()
                    if sig in ("pause", "stop") and seen_at is not None and (time.monotonic() - seen_at) >= float(ctx["ctrl_grace_sec"]):
                        forced = f"interrupted_by_control_reaped:{sig}"
                        pr.terminate()
                        try:
                            pr.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pr.kill()
                            pr.wait(timeout=2.0)
                        break
                    if (time.monotonic() - t0) >= float(ctx["phase_timeout_sec"]):
                        forced = "phase_timeout_reaped"
                        pr.terminate()
                        try:
                            pr.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pr.kill()
                            pr.wait(timeout=2.0)
                        break
                    time.sleep(0.05)
            return {
                "pid": pr.pid, "rc": pr.returncode, "elapsed_sec": round(time.monotonic() - t0, 2),
                "log_path": log_p, "summary_path": sum_p,
                "summary": json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.is_file() else {},
                "forced_action": forced, "child_reaped": pr.poll() is not None,
            }

        def _trigger_pause_async() -> None:
            time.sleep(0.35)
            ctrl_box["cmd"] = {
                "session_marker": "mid_pause_55", "seq": 1, "command_id": "c_mid_1", "action": "pause",
                "issued_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "expires_utc": (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }

        t_trig = threading.Thread(target=_trigger_pause_async, daemon=True)
        t_trig.start()
        res_mp = execute_d3_remote_session(
            work_root=w1, bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "m1", adapter_dir=d / "a1", expected_v18_bytes=self.v18_tar.stat().st_size,
            expected_v18_sha256=sha256_file(self.v18_tar), session_marker="mid_pause_55",
            transfer_get_fn=lambda n, dst, eb, es: (dst.write_bytes(self.v18_tar.read_bytes()), {"object": n, "bytes": eb, "sha256": es})[1],
            transfer_put_fn=lambda n, src: ((rd1 / n).write_bytes(src.read_bytes()), {"object": n, "bytes": src.stat().st_size, "sha256": sha256_file(src)})[1],
            baseline_verify_fn=lambda mp, ap, mfo: (mfo.write_text("{}"), {"ok": True})[1],
            phase_runner_fn=lambda ph, ctx: _spawn_slow(ph, ctx, hang=False),
            control_poll_fn=lambda: ctrl_box["cmd"],
            control_ack_fn=acks1.append,
        )
        t_trig.join(timeout=5)
        self.assertEqual(phase_calls, ["phase1"])  # phase2 NEVER started!
        self.assertEqual(res_mp["diagnostic_status"], "paused_by_control")
        self.assertEqual(res_mp["dual_db_backup_status"], "both_backed_up")
        self.assertTrue(res_mp["db_checkpoint_meta"]["has_pending_gen"])
        p1_sum = json.loads((w1 / "run_out" / "summary_phase1.json").read_text(encoding="utf-8"))
        self.assertEqual(p1_sum["seen_mid_phase"], "pause")  # Actually reached inside live child!
        ack_stages = [a["stage"] for a in acks1]
        self.assertEqual(ack_stages, ["received", "applied", "checkpointed"])

        # Hung child + stop -> reaped cleanly (NOT natural EOS, NOT orphaned!)
        w2 = d / "work_hang"
        rd2 = d / "disk_hang"
        rd2.mkdir(parents=True, exist_ok=True)
        res_hang = execute_d3_remote_session(
            work_root=w2, bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "m2", adapter_dir=d / "a2", expected_v18_bytes=self.v18_tar.stat().st_size,
            expected_v18_sha256=sha256_file(self.v18_tar), session_marker="hang_stop_55",
            ctrl_grace_sec=0.3, phase_timeout_sec=5.0,
            transfer_get_fn=lambda n, dst, eb, es: (dst.write_bytes(self.v18_tar.read_bytes()), {"object": n, "bytes": eb, "sha256": es})[1],
            transfer_put_fn=lambda n, src: ((rd2 / n).write_bytes(src.read_bytes()), {"object": n, "bytes": src.stat().st_size, "sha256": sha256_file(src)})[1],
            baseline_verify_fn=lambda mp, ap, mfo: (mfo.write_text("{}"), {"ok": True})[1],
            phase_runner_fn=lambda ph, ctx: _spawn_slow(ph, ctx, hang=True),
            control_poll_fn=lambda: {"session_marker": "hang_stop_55", "seq": 1, "command_id": "s1", "action": "stop", "expires_utc": ""} if time.monotonic() > 0 else None,
        )
        # Note: sig0 catches pre-phase1 stop cleanly! Test hung child directly during phase1:
        sent_mid = {"go": False}

        def _mid_stop() -> Any:
            if not sent_mid["go"]:
                return None
            return {"session_marker": "hang_mid_55", "seq": 1, "command_id": "sm1", "action": "stop", "expires_utc": ""}

        def _spawn_hang_mid(ph: str, ctx: dict[str, Any]) -> dict[str, Any]:
            def _fire() -> None:
                time.sleep(0.15)
                sent_mid["go"] = True
            threading.Thread(target=_fire, daemon=True).start()
            return _spawn_slow(ph, ctx, hang=True)

        res_hm = execute_d3_remote_session(
            work_root=d / "work_hm", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "m2b", adapter_dir=d / "a2b", expected_v18_bytes=self.v18_tar.stat().st_size,
            expected_v18_sha256=sha256_file(self.v18_tar), session_marker="hang_mid_55",
            ctrl_grace_sec=0.25, phase_timeout_sec=5.0,
            transfer_get_fn=lambda n, dst, eb, es: (dst.write_bytes(self.v18_tar.read_bytes()), {"object": n, "bytes": eb, "sha256": es})[1],
            transfer_put_fn=lambda n, src: ((rd2 / f"hm_{n}").write_bytes(src.read_bytes()), {"object": n, "bytes": src.stat().st_size, "sha256": sha256_file(src)})[1],
            baseline_verify_fn=lambda mp, ap, mfo: (mfo.write_text("{}"), {"ok": True})[1],
            phase_runner_fn=_spawn_hang_mid,
            control_poll_fn=_mid_stop,
        )
        self.assertTrue(res_hm["phase1"]["child_reaped"])
        self.assertEqual(res_hm["phase1"]["forced_action"], "interrupted_by_control_reaped:stop")
        self.assertEqual(res_hm["checkpoint_state"], "stop_mid_phase1_reaped")
        self.assertEqual(res_hm["dual_db_backup_status"], "both_backed_up")
        self.assertEqual(res_hang["checkpoint_state"], "stop_before_phase1")

        # Expired control command MUST be rejected with rejected_expired ack!
        exp_acks: list[dict[str, Any]] = []
        past_exp = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        res_exp = execute_d3_remote_session(
            work_root=d / "work_exp", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "m3", adapter_dir=d / "a3", expected_v18_bytes=self.v18_tar.stat().st_size,
            expected_v18_sha256=sha256_file(self.v18_tar), session_marker="exp_55",
            transfer_get_fn=lambda n, dst, eb, es: (dst.write_bytes(self.v18_tar.read_bytes()), {"object": n, "bytes": eb, "sha256": es})[1],
            transfer_put_fn=lambda n, src: ((rd2 / f"exp_{n}").write_bytes(src.read_bytes()), {"object": n, "bytes": src.stat().st_size, "sha256": sha256_file(src)})[1],
            baseline_verify_fn=lambda mp, ap, mfo: (mfo.write_text("{}"), {"ok": True})[1],
            phase_runner_fn=lambda ph, ctx: {"pid": 11 if ph == "phase1" else 12, "rc": 0, "summary": {}},
            cross_run_audit_fn=lambda *a: {"ok": True},
            pre_publish_runner_fn=lambda m, o, rp, h: {"rc": 3, "allowed": False, "verdict": "BLOCK_RELEASE" if m == "release" else "DEFER_RESEARCH_CLOSEOUT_INCOMPLETE"},
            control_poll_fn=lambda: {"session_marker": "exp_55", "seq": 1, "command_id": "stale1", "action": "stop", "expires_utc": past_exp},
            control_ack_fn=exp_acks.append,
        )
        self.assertGreaterEqual(res_exp["control_state"]["expired_count"], 1)
        self.assertTrue(any(a["stage"] == "rejected_expired" for a in exp_acks))
        # Missing summary counters stay None (never hardcoded True!)
        self.assertIsNone(res_exp["inference_called"])
        self.assertIsNone(extract_honest_phase_counters({"pid": 1})["inference_called"])

    def test_02_fresh_non_replay_phase1_phase2_real_run_web14(self) -> None:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TwoArticleChineseHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            port = srv.server_address[1]
            d = self.base / "t02_fresh2"
            d.mkdir(parents=True, exist_ok=True)

            def _fetch(url: str) -> dict[str, Any]:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    return {
                        "raw_bytes": resp.read(), "final_url": resp.geturl(),
                        "http_status": resp.status, "content_type": resp.headers.get("Content-Type", ""),
                        "fetched_utc": "2026-12-26T00:00:00Z",
                    }

            pay_dir = d / "public_payload"
            p_out = prepare_public_payload_from_fetcher(
                out_dir=pay_dir, feed_urls=[("loop2", f"http://127.0.0.1:{port}/feed.xml")],
                fetch_fn=_fetch, acquisition_kind="synthetic_offline_loopback",
                max_articles_per_source=2, allow_live_network=False, phase1_split_count=1,
            )
            self.assertTrue(p_out["ok"])
            self.assertEqual(p_out["fresh_phase1_articles_count"], 1)
            self.assertEqual(p_out["fresh_articles_count"], 1)
            self.assertFalse(p_out["insufficient_fresh_articles_for_both_phases"])
            pv = validate_public_payload_dir(pay_dir, expected_acquisition_kind="synthetic_offline_loopback", forbid_replay=True)
            self.assertTrue(pv["ok"], pv["issues"])

            # Drive REAL run_web14_yi9b.run_phase("phase1") then ("phase2") over the fresh non-replay payload!
            out_dir = d / "run_out"
            mf_p = d / "ext_manifest.json"
            mf_p.write_text("{}", encoding="utf-8")

            def _mk_bk(model_path, adapter_path, trusted_manifest_path, out_dir, source_revision, device):
                bk = _MergingChineseBackend(Path(out_dir), 64, {})
                bk.model_max_ctx = 256
                return bk

            with mock.patch.object(run_web14_yi9b, "reject_disallowed_backend"), \
                 mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": "0" * 64}), \
                 mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_mk_bk):
                rc1 = run_web14_yi9b.run_phase(argparse.Namespace(
                    phase="phase1", backend="formal_yi9b", model_dir=str(d), adapter_dir=str(d),
                    trusted_manifest=str(mf_p), source_revision="rev", payload_dir=str(pay_dir),
                    out_dir=str(out_dir), device="cpu", per_gen_wall_sec=10.0, quiet_steps=0,
                    read_mode="full_segmented", viewport_chars=None, assistant_bridge="none",
                    relay_receipt=None, search_query=None, control_signal_file=None,
                ))
                rc2 = run_web14_yi9b.run_phase(argparse.Namespace(
                    phase="phase2", backend="formal_yi9b", model_dir=str(d), adapter_dir=str(d),
                    trusted_manifest=str(mf_p), source_revision="rev", payload_dir=str(pay_dir),
                    out_dir=str(out_dir), device="cpu", per_gen_wall_sec=10.0, quiet_steps=0,
                    read_mode="full_segmented", viewport_chars=None, assistant_bridge="none",
                    relay_receipt=None, search_query=None, control_signal_file=None,
                ))
            self.assertEqual((rc1, rc2), (0, 0))
            s1 = json.loads((out_dir / "summary_phase1.json").read_text(encoding="utf-8"))
            s2 = json.loads((out_dir / "summary_phase2.json").read_text(encoding="utf-8"))
            # Phase 1 genuinely perceived article 1 (NOT empty spin, NOT labeled replay!)
            self.assertEqual(len(s1["events"]), 1)
            self.assertGreater(s1["phase_counters"]["perception_forward_tokens_this_phase"], 0)
            self.assertEqual(s1["events"][0]["presentation_origin"], "program_snapshot_feed")
            self.assertEqual(s1["batch_plan"]["items"][0]["state"], "perceived")
            # Phase 2 resumed phase1's DB and perceived article 2!
            self.assertEqual(s2["attached"]["mode"], "resumed")
            self.assertEqual(len(s2["events"]), 1)
            self.assertNotEqual(s1["events"][0]["url"], s2["events"][0]["url"])
            self.assertEqual(s2["batch_plan"]["perceived_count"], 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_03_phase2_crash_restore_combined_faults_and_strict_gates(self) -> None:
        d = self.base / "t03_comb"
        d.mkdir(parents=True, exist_ok=True)
        # 1) Real dual-DB phase2 crash -> unpack abort_diag_bundle.tar.gz -> verify integrity & restore!
        rd = d / "disk_crash"
        rd.mkdir(parents=True, exist_ok=True)

        def _phase_real_db_then_p2_crash(ph: str, ctx: dict[str, Any]) -> dict[str, Any]:
            rt = IslandInternetRuntime(ctx["home_dir"])
            try:
                bk = _MergingChineseBackend(d / f"bk_{ph}", 64, {})
                _attach_r12(rt, bk, chunk_size=16)
                if ph == "phase1":
                    rt.store.record_experience(
                        lane="subject", action_kind="program_snapshot_presentation", snapshot_id=None,
                        url="https://www.tangshuang.net/p1", title="第一篇", scroll_offset=0, viewport_chars=6,
                        total_chars=6, visible_text="雨后青苔真绿", selected={}, unselected_candidates=[],
                        change_status="first_visit", diff_summary="", consumed_by_subject=True,
                    )
                    return {"pid": 301, "rc": 0, "summary": {"phase_counters": {"process_started": True, "total_tokens_perceived": 6, "generation_attempts": 0, "inference_called": True}}}
                return {"pid": 302, "rc": 1, "summary": {}}
            finally:
                rt.close()

        res_c = execute_d3_remote_session(
            work_root=d / "work_crash", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            model_dir=d / "mc", adapter_dir=d / "ac", expected_v18_bytes=self.v18_tar.stat().st_size,
            expected_v18_sha256=sha256_file(self.v18_tar), session_marker="p2_crash_55",
            transfer_get_fn=lambda n, dst, eb, es: (dst.write_bytes(self.v18_tar.read_bytes()), {"object": n, "bytes": eb, "sha256": es})[1],
            transfer_put_fn=lambda n, src: ((rd / n).write_bytes(src.read_bytes()), {"object": n, "bytes": src.stat().st_size, "sha256": sha256_file(src)})[1],
            baseline_verify_fn=lambda mp, ap, mfo: (mfo.write_text("{}"), {"ok": True})[1],
            phase_runner_fn=_phase_real_db_then_p2_crash,
        )
        self.assertEqual(res_c["failed_stage"], "phase2")
        self.assertEqual(res_c["dual_db_backup_status"], "both_backed_up")
        ext_d = d / "restored_from_abort"
        safe_extract_tar(rd / "abort_diag_bundle.tar.gz", ext_d)
        restored_home = d / "reopened_home"
        (restored_home / "subject").mkdir(parents=True, exist_ok=True)
        (restored_home / "internet.sqlite3").write_bytes((ext_d / "internet_abort.sqlite3").read_bytes())
        (restored_home / "subject" / "free_life.sqlite3").write_bytes((ext_d / "free_life_abort.sqlite3").read_bytes())
        for dbp in (restored_home / "internet.sqlite3", restored_home / "subject" / "free_life.sqlite3"):
            cc = sqlite3.connect(str(dbp))
            chk = cc.execute("PRAGMA integrity_check").fetchone()[0]
            cc.close()
            self.assertEqual(chk, "ok")
        rt_r = IslandInternetRuntime(restored_home)
        try:
            cnt = rt_r.store.query_one("SELECT COUNT(*) AS c FROM experience_events WHERE title='第一篇'")["c"]
            self.assertEqual(int(cnt), 1)
        finally:
            rt_r.close()

        # 2) Combined fault: pause + bad remote disk -> pause MUST NOT mask failure! Backoff recorded!
        ev1: list[str] = []
        drv_pb = _SimulatedD3Driver(
            work_root=d / "w_pb", remote_disk_root=d / "rd_pb", model_dir=d / "m", adapter_dir=d / "a",
            v18_src_tar=self.v18_tar, events=ev1, remote_control_sequence=[None, "pause"],
            persistent_missing_remote_obj="phase1_bundle.tar.gz",
        )
        rc_pb = run_d3_attended_pipeline(
            mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
            preserve_dir=d / "pres_pb", session_marker="comb_pb_55", host_key_policy="RejectPolicy",
            known_hosts_path=self.known_hosts, driver=drv_pb, retry_backoff_base_sec=0.02, retry_backoff_cap_sec=0.05,
        )
        self.assertEqual(rc_pb["status_bucket"], "failed_with_checkpoint")
        self.assertFalse(rc_pb["pause_masked_error"])
        self.assertEqual(len(rc_pb["stop_gate_attempt_history"]), 3)
        self.assertGreater(rc_pb["stop_gate_attempt_history"][0]["backoff_sec"], 0.0)

        # 3) Combined fault: pause + reclaim missing active_sessions / balance -> failed_with_checkpoint!
        class _MissingReclaimDriver(_SimulatedD3Driver):
            def __init__(self, patch: dict[str, Any], **kw: Any) -> None:
                super().__init__(**kw)
                self._patch = patch

            def snapshot_compute_usage(self) -> dict[str, Any]:
                self.usage_calls += 1
                if self.usage_calls == 1:
                    return {"active_sessions": [], "active_assignments": 0, "usage_rate_per_hr": 0.0, "balance_units": 50.0}
                base = {"active_sessions": [], "active_assignments": 0, "usage_rate_per_hr": 0.0, "balance_units": 49.5}
                base.update(self._patch)
                return base

        for lbl, patch_u, exp_status in (
            ("no_sessions", {"active_sessions": None}, "alert_missing_active_sessions_evidence"),
            ("no_rate", {"usage_rate_per_hr": None}, "alert_nonzero_or_unknown_rate"),
            ("no_asg", {"active_assignments": None}, "alert_missing_active_assignments_evidence"),
            ("no_bal", {"balance_units": None}, "alert_missing_balance_evidence"),
        ):
            drv_mr = _MissingReclaimDriver(
                patch_u, work_root=d / f"w_{lbl}", remote_disk_root=d / f"rd_{lbl}", model_dir=d / "m", adapter_dir=d / "a",
                v18_src_tar=self.v18_tar, events=[], remote_control_sequence=[None, "pause"],
            )
            rc_mr = run_d3_attended_pipeline(
                mode="offline_simulated_io", bundle_tar=self.bundle_tar, expected_bundle_sha256=self.bundle_sha,
                preserve_dir=d / f"pres_{lbl}", session_marker=f"mr_{lbl}", host_key_policy="RejectPolicy",
                known_hosts_path=self.known_hosts, driver=drv_mr,
            )
            self.assertEqual(rc_mr["reclaim_status"], exp_status, lbl)
            self.assertEqual(rc_mr["status_bucket"], "failed_with_checkpoint", lbl)
            self.assertFalse(rc_mr["pause_masked_error"], lbl)

        # 4) Strict dual-gate semantics check (fake rc/allowed/verdict mismatches MUST fail!)
        self.assertFalse(evaluate_dual_gate_entry("release", {"rc": 0, "allowed": False, "verdict": "ALLOW_RELEASE"})["valid"])
        self.assertFalse(evaluate_dual_gate_entry("release", {"rc": 2, "allowed": False, "verdict": "BLOCK_RELEASE"})["valid"])
        self.assertFalse(evaluate_dual_gate_entry("release", {"rc": 3, "allowed": True, "verdict": "BLOCK_RELEASE"})["valid"])
        self.assertFalse(evaluate_dual_gate_entry("release", {"rc": 3, "allowed": False, "verdict": ""})["valid"])
        self.assertTrue(evaluate_dual_gate_entry("research_closeout", {"rc": 0, "allowed": True, "verdict": "ALLOW_RESEARCH_CLOSEOUT_NO_POSITIVES"})["valid"])
        self.assertFalse(evaluate_dual_gate_entry("research_closeout", {"rc": 0, "allowed": True, "verdict": "ALLOW_RESEARCH_CLOSEOUT_ZERO_POSITIVE"})["valid"])
        self.assertEqual(evaluate_dual_gate_entry("release", {"rc": 3, "allowed": False, "verdict": "BLOCK_RELEASE"})["semantic_status"], "blocked")

    def test_04_cn_boundary_char_spans_3seg_tail_retract_and_unknown_origin(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb55_cn_") as td:
            td_p = Path(td)
            # A) head_absorb (`\n开篇` -> 904): seg_0 MUST NOT count `开` while seg_1 is pending!
            class _ReversibleMergingBackend(_MergingChineseBackend):
                def __init__(self, cache_dir: Path, hidden_size: int, merge_rules: dict[str, int]) -> None:
                    super().__init__(cache_dir, hidden_size, merge_rules)
                    self._id_to_txt: dict[int, str] = {v: k for k, v in merge_rules.items()}
                    self._next_id = 1000
                    self._txt_to_id: dict[str, int] = dict(merge_rules)

                def _encode_greedy(self, text: str) -> list[int]:
                    out: list[int] = []
                    i = 0
                    keys = sorted(self.merge_rules.keys(), key=len, reverse=True)
                    while i < len(text):
                        matched = False
                        for k in keys:
                            if text.startswith(k, i):
                                out.append(int(self.merge_rules[k]))
                                i += len(k)
                                matched = True
                                break
                        if not matched:
                            ch = text[i]
                            if ch not in self._txt_to_id:
                                self._txt_to_id[ch] = self._next_id
                                self._id_to_txt[self._next_id] = ch
                                self._next_id += 1
                            out.append(self._txt_to_id[ch])
                            i += 1
                    return out

                def decode_tokens(self, ids: list[int]) -> str:
                    return "".join(self._id_to_txt.get(int(t), "") for t in ids)

            rt = IslandInternetRuntime(td_p / "head")
            try:
                bk = _ReversibleMergingBackend(td_p / "bk_h", 64, {"\n开篇": 904})
                _attach_r12(rt, bk, chunk_size=16)
                _seed_nonzero_assoc(rt)
                body = "开篇正文内容继续展开"
                sid = rt.store.record_snapshot(
                    source_id="s", requested_url="https://www.tangshuang.net/h", final_url="https://www.tangshuang.net/h",
                    http_status=200, content_type="text/html", raw_sha256=_sha_text(body), raw_bytes_len=len(body.encode("utf-8")),
                    fetched_utc="2026-12-26T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                    title="标", parsed_text=body, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                )
                sn = rt.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid,))
                res0 = rt._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=sid, snap=sn,
                    url=sn["final_url"], title="标", full_text=body, scroll_offset=0, viewport_chars=None,
                    exact_segment_chars=1, selected={}, unselected_candidates=[], read_mode="full_segmented",
                )
                # Verify seg_0 did NOT prematurely count `开` (`presented_end_char == 0`)!
                e0 = rt.store.query_one("SELECT presented_start_char, presented_end_char, unseen_intervals_json FROM experience_events WHERE exp_id=?", (res0["exp_id"],))
                self.assertEqual((int(e0["presented_start_char"]), int(e0["presented_end_char"])), (0, 0))
                self.assertEqual(json.loads(e0["unseen_intervals_json"]), [[0, len(body)]])
                # After draining remaining segments, full text is covered with zero gap!
                rt.drain_pending_subject_queue(per_gen_wall_sec=10.0)
                e_last = rt.store.query_one("SELECT unseen_intervals_json FROM experience_events ORDER BY exp_id DESC LIMIT 1")
                self.assertEqual(json.loads(e_last["unseen_intervals_json"]), [])
            finally:
                rt.close()

            # B) 3-segment article: perceive seg_0 + seg_1, retract ONLY seg_2 (tail)!
            rt2 = IslandInternetRuntime(td_p / "seg3")
            try:
                bk2 = _MergingChineseBackend(td_p / "bk_s3", 64, {})
                _attach_r12(rt2, bk2, chunk_size=16)
                _seed_nonzero_assoc(rt2)
                body3 = "甲乙丙丁戊己"
                sid3 = rt2.store.record_snapshot(
                    source_id="s", requested_url="https://www.tangshuang.net/s3", final_url="https://www.tangshuang.net/s3",
                    http_status=200, content_type="text/html", raw_sha256=_sha_text(body3), raw_bytes_len=len(body3.encode("utf-8")),
                    fetched_utc="2026-12-26T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                    title="三段", parsed_text=body3, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                )
                sn3 = rt2.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid3,))
                r0 = rt2._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=sid3, snap=sn3,
                    url=sn3["final_url"], title="三段", full_text=body3, scroll_offset=0, viewport_chars=None,
                    exact_segment_chars=2, selected={}, unselected_candidates=[], read_mode="full_segmented",
                )
                self.assertEqual(r0["segment_count"], 3)
                q_rows = rt2.store.query_all("SELECT original_exp_id FROM pending_subject_queue WHERE action_kind='reading_continuation_segment' ORDER BY original_exp_id ASC")
                seg1_eid, seg2_eid = int(q_rows[0]["original_exp_id"]), int(q_rows[1]["original_exp_id"])
                # Pause BEFORE draining seg_2 by retracting seg_2 after seg_1? Simulate consuming seg_1 while seg_2 stays queued!
                rt2.store.conn.execute("UPDATE pending_subject_queue SET status='skipped_stale' WHERE original_exp_id=?", (seg2_eid,))
                rt2.store.conn.commit()
                # Better: run real perceive of seg_1 via drain while keeping seg_2 active via custom row hold, then restore seg_2 queued & retract!
                rt2.store.conn.execute("UPDATE pending_subject_queue SET status='queued' WHERE original_exp_id=?", (seg2_eid,))
                rt2.store.conn.commit()
                # Pause right after seg_1 by hooking _is_paused_or_stopped after seg_1 consumes:
                orig_chk = rt2._is_paused_or_stopped
                calls = {"n": 0}
                def _pause_after_seg1() -> str | None:
                    # Wait until seg_1 row is consumed in DB, then return pause!
                    r1_st = rt2.store.query_one("SELECT status FROM pending_subject_queue WHERE original_exp_id=?", (seg1_eid,))
                    if r1_st and r1_st["status"] == "consumed":
                        return "pause"
                    return orig_chk()
                rt2._is_paused_or_stopped = _pause_after_seg1  # type: ignore
                rt2.drain_pending_subject_queue(per_gen_wall_sec=10.0)
                rt2._is_paused_or_stopped = orig_chk  # type: ignore
                # Now seg_0 & seg_1 are consumed, seg_2 is still queued -> retract ONLY seg_2!
                ret1 = rt2.retract_reading(seg2_eid, reason="tail_only_retract_test")
                self.assertTrue(ret1["flushed_prefix_accumulator"])
                self.assertIsNotNone(ret1["deferred_mod_closure"])
                self.assertFalse(ret1["deferred_mod_closure"]["applied_in_forward"])
                self.assertIsNotNone(ret1["tail_opportunity"])
                # ZERO orphan group_acc_json / group_mod_json!
                grp = r0["reading_group_id"]
                self.assertEqual(rt2.store.get_state(f"group_acc_json:{grp}", ""), "")
                self.assertEqual(rt2.store.get_state(f"group_mod_json:{grp}", ""), "")
                h = compute_health_from_home(td_p / "seg3", process_alive=True)
                self.assertFalse(h["alarm"], h["reasons"])
                # Idempotent second retract -> ZERO double flush / double opportunity!
                ret2 = rt2.retract_reading(seg2_eid, reason="tail_only_retract_repeat")
                self.assertFalse(ret2["flushed_prefix_accumulator"])
                self.assertIsNone(ret2["tail_opportunity"])
                self.assertTrue(ret2["prefix_already_closed"])

                # C) Unknown arbitrary origin_actor -> strictly blocked_unauthorized!
                grant = rt2.issue_outbound_grant(allowed_actions={"assistant_query"})
                oid = rt2.store.record_model_output(
                    gen_seq=99, model_kind="stub", is_formal=False, decision_source="q", finish_reason="eos",
                    tokens_count=0, active_ctx_tokens=0, perceived_exp_ids=[], raw_text="",
                    context_scope={"prev_ids_len": 0, "total_token_ids_len": 0, "total_token_ids_sha256": _sha_text("[]")},
                )
                r_unk = rt2.submit_subject_explicit_request(
                    source_output_id=oid, verbatim_text="查证一下",
                    emit_action="subject_out_of_band_send", origin_actor="mystery_third_party",
                    grant_id=grant["grant_id"], auth_token=grant["auth_token"],
                )
                self.assertEqual(r_unk["status"], "blocked_unauthorized")
                self.assertIn("non_subject_or_unknown_origin_actor_rejected", r_unk["hold_reason"])
            finally:
                rt2.close()


if __name__ == "__main__":
    unittest.main()
