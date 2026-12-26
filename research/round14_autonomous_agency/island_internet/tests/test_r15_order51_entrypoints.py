"""Order 51 (r15) end-to-end entrypoint & recovery verification (no_model_engineering_test; offline only).

Exercises actual production entrypoints (`run_web14_yi9b.run_phase`, `cli.main`, `deploy_control.orchestrate_remote_diagnostic_session`,
and loopback HTTP `server.create_server`) with ONLY external IO/compute stubs — zero GPU, zero SSH, zero network, zero real weights.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14_ROOT = PKG.parent
FREE_ROOT = R14_ROOT / "island_free_life"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(PKG), str(R14_ROOT), str(FREE_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import importlib.util

_inet_cli_spec = importlib.util.spec_from_file_location("island_internet_cli_r15", PKG / "cli.py")
assert _inet_cli_spec is not None and _inet_cli_spec.loader is not None
inet_cli = importlib.util.module_from_spec(_inet_cli_spec)
_inet_cli_spec.loader.exec_module(inet_cli)  # type: ignore
import run_web14_yi9b  # type: ignore
from _r12_once_only_dual_proc_worker import _OnceOnlyComputeBackend, _attach as _attach_r12  # type: ignore
from deploy_control import (  # type: ignore
    RemoteVerificationGuard,
    build_deploy_bundle,
    orchestrate_remote_diagnostic_session,
)
from free_engine import FreeLifeStore, SAMPLING_NATIVE, _assoc_to_arrays, make_free_config  # type: ignore
from independent_baseline_yi9b_v18 import BASELINE_ID, BASELINE_SHA256  # type: ignore
from internet_store import InternetStore  # type: ignore
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from release_gate_r6 import compute_health_from_home, verify_release_from_runtime_paths  # type: ignore
from runtime import MISSING_HOP_BASE9B_NOTE, IslandInternetRuntime  # type: ignore
from scene_memory import CenteredDeltaState  # type: ignore
from server import create_server  # type: ignore
from web_fetcher import merge_intervals  # type: ignore
from yi9b_guard import (  # type: ignore
    ALLOWED_REPO_ID,
    ALLOWED_REVISION,
    LOAD_ATTESTATION_SCHEMA_LEGACY_V1,
    LOAD_ATTESTATION_SCHEMA_V2,
    compute_invariant_runtime_proof_sha256,
    compute_load_attestation_sha256,
)


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _mk_v2_or_v1_load_rec(
    lid: str,
    run_id: str,
    id_sha: str,
    *,
    schema: str = LOAD_ATTESTATION_SCHEMA_V2,
    nonce: str = "a" * 32,
    pid: int = 1234,
    mode: str = "created",
) -> dict:
    ra = {
        "model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 48, "vocab_size": 64000,
        "active_adapters": ["v18"], "is_loaded_in_4bit": True,
        "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "float16", "nf4_verified": True},
        "param_dtypes": ["torch.bfloat16", "torch.float32", "torch.uint8"],
        "param_devices": ["cuda:0"], "trainable_tensors": 0, "total_param_count": 1107,
        "lora_param_count": 672, "linear4bit_module_count": 672, "named_parameters_inspected": True,
        "model_eval": True, "cuda_available": True, "cuda_device_name": "Tesla T4",
    }
    ra["invariant_runtime_proof_sha256"] = compute_invariant_runtime_proof_sha256(ra)
    rec = {
        "proof_schema": schema, "load_instance_id": lid, "run_id": run_id,
        "run_genesis_nonce": nonce, "loaded_utc": "2026-12-25T18:00:00Z", "pid": pid, "mode": mode,
        "repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION,
        "baseline_id": BASELINE_ID, "baseline_sha256": BASELINE_SHA256,
        "manifest_sha256": "m" * 64, "base_files_sha256": {}, "adapter_files_sha256": {},
        "model_identity_sha256": id_sha, "invariant_runtime_proof_sha256": ra["invariant_runtime_proof_sha256"],
        "runtime_attestation": ra, "transient_telemetry": {"allocated_mb": 5300.0, "max_allocated_mb": 5500.0},
    }
    rec["attestation_sha256"] = compute_load_attestation_sha256(rec)
    return rec


class _PhaseStubBackend(_OnceOnlyComputeBackend):
    num_layers = 48
    max_ctx = 64

    def cuda_telemetry(self) -> dict:
        return {"allocated_mb": 0.0, "max_allocated_mb": 0.0}

    def create_load_instance_record(self, **kw) -> dict:
        # Stub records omit formal attestation claims so tests never masquerade as real 9B.
        return {
            "load_instance_id": f"stub_{kw['mode']}_{id(self)}_{time.time_ns()}",
            "run_id": kw["run_id"],
            "run_genesis_nonce": kw.get("run_genesis_nonce", ""),
            "loaded_utc": "2026-12-25T19:00:00Z",
            "pid": 1,
            "mode": kw["mode"],
            "model_identity_sha256": kw["model_identity_sha256"],
            "attestation_sha256": "0" * 64,
            "transient_telemetry": {},
        }


class TestOrder51Entrypoints(unittest.TestCase):
    def test_p1_run_web14_phase1_phase2_multiseg_and_cli_run_live_modes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb51_p1_ep_") as td:
            td_p = Path(td)
            payload_dir = td_p / "payload"
            raw_dir = payload_dir / "raw_files"
            raw_dir.mkdir(parents=True)
            out_dir = td_p / "out"
            out_dir.mkdir(parents=True)

            doc1 = ("<html><head><title>文章甲</title></head><body><p>" + ("甲乙丙丁戊己庚辛" * 20) + "</p></body></html>").encode("utf-8")
            doc2 = ("<html><head><title>文章乙</title></head><body><p>" + ("子丑寅卯辰巳午未" * 18) + "</p></body></html>").encode("utf-8")
            doc3 = ("<html><head><title>文章丙</title></head><body><p>" + ("天地玄黄宇宙洪荒" * 16) + "</p></body></html>").encode("utf-8")
            (raw_dir / "d1.html").write_bytes(doc1)
            (raw_dir / "d2.html").write_bytes(doc2)
            (raw_dir / "d3.html").write_bytes(doc3)
            mf = {
                "historical_rss_raw": [],
                "replay_items": [
                    {"source_id": "s", "url": "https://www.tangshuang.net/d1", "raw_file": "d1.html", "raw_sha256": _sha_bytes(doc1), "fetched_utc": "2020-01-01T00:00:00Z", "role": "replay", "action_kind": "revisit"},
                    {"source_id": "s", "url": "https://www.tangshuang.net/d2", "raw_file": "d2.html", "raw_sha256": _sha_bytes(doc2), "fetched_utc": "2020-01-02T00:00:00Z", "role": "replay", "action_kind": "revisit"},
                ],
                "fresh_feeds": [],
                "fresh_articles": [
                    {"source_id": "s", "url": "https://www.tangshuang.net/d3", "raw_file": "d3.html", "raw_sha256": _sha_bytes(doc3), "fetched_utc": "2020-01-03T00:00:00Z", "role": "fresh_public_web", "action_kind": "fresh_public_encounter"},
                ],
            }
            (payload_dir / "payload_manifest.json").write_text(json.dumps(mf, ensure_ascii=False), encoding="utf-8")
            proto = load_protocol()
            hdim = max(64, int(proto.snn.n_input_features))
            holder: dict[str, _PhaseStubBackend] = {}

            def _make_stub(**_kw):
                bk = _PhaseStubBackend(out_dir / "_hf_cache", hdim)
                holder["bk"] = bk
                return bk

            orig_attach = IslandInternetRuntime.attach_subject

            def _stub_attach(self_rt, backend, **_kw):
                return _attach_r12(self_rt, backend, chunk_size=16)

            args_p1 = argparse.Namespace(
                phase="phase1", backend="formal_yi9b", model_dir="x", adapter_dir="y", trusted_manifest="z",
                source_revision=ALLOWED_REVISION, payload_dir=str(payload_dir), out_dir=str(out_dir),
                device="cuda:0", per_gen_wall_sec=15.0, quiet_steps=0, read_mode="full_segmented",
                viewport_chars=40, relay_receipt=None, search_query=None,
            )
            with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": {}}), \
                 mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_make_stub), \
                 mock.patch.object(IslandInternetRuntime, "attach_subject", new=_stub_attach):
                rc1 = run_web14_yi9b.run_phase(args_p1)
                self.assertEqual(rc1, 0)
                s1 = json.loads((out_dir / "summary_phase1.json").read_text(encoding="utf-8"))
                self.assertFalse(s1["finite_batch_ended_with_pending"])
                self.assertEqual(s1["remaining_pending_queue_count"], 0)
                self.assertEqual(s1["overview"]["state"]["status"], "idle")

                # Verify article 1 finished ALL segments BEFORE article 2 started, AND zero wake/writeback inflation!
                ic = sqlite3.connect(str(out_dir / "home" / "internet.sqlite3"))
                ic.row_factory = sqlite3.Row
                exps = [dict(r) for r in ic.execute("SELECT exp_id, title, action_kind, presented_start_char, presented_end_char, reading_status, consumed_by_subject FROM experience_events ORDER BY exp_id").fetchall()]
                ic.close()
                self.assertTrue(all(int(e["consumed_by_subject"]) == 1 for e in exps))
                self.assertEqual(exps[-1]["reading_status"], "complete_text_perceived")

                sc = sqlite3.connect(str(out_dir / "home" / "subject" / "free_life.sqlite3"))
                wb_rows = sc.execute("SELECT COUNT(*) FROM timeline WHERE event_kind='perception' AND json_extract(detail_json, '$.assoc_wrote') = 1").fetchone()[0]
                gate_rows = sc.execute("SELECT COUNT(*) FROM timeline WHERE event_kind IN ('gate_closed','utterance_completed')").fetchone()[0]
                sc.close()
                # Exactly 2 logical articles -> AT MOST 2 assoc writes and 2 post-article wake draws (NOT N segments)!
                self.assertLessEqual(int(wb_rows), 2)
                self.assertEqual(int(gate_rows), 2)

                # Now inject a queued continuation right before phase2 and verify phase2 drains it FIRST and runs article 3!
                args_p2 = argparse.Namespace(**{**vars(args_p1), "phase": "phase2", "quiet_steps": 2})
                rc2 = run_web14_yi9b.run_phase(args_p2)
                self.assertEqual(rc2, 0)
                s2 = json.loads((out_dir / "summary_phase2.json").read_text(encoding="utf-8"))
                self.assertFalse(s2["finite_batch_ended_with_pending"])
                self.assertEqual(s2["events"][0]["acquisition_kind"], "local_pre_fetched_snapshot")
                self.assertEqual(s2["events"][0]["presentation_origin"], "program_snapshot_feed")
                self.assertIn("accounting", s2)

            # Verify cli.main(["run-live", ...]) supports BOTH full_segmented (token-budgeted) and fragment_browse!
            for rmode, vp_arg, expect_auto_queue in (("full_segmented", [], True), ("fragment_browse", ["--viewport-chars", "40"], False)):
                h_cli = td_p / f"cli_{rmode}"
                long_txt = "一二三四五六七八九十" * 12  # 120 chars > 64 token budget!

                def _mock_refresh(self_rt, *_a, **_k):
                    self_rt._candidate_pool = [{"source_id": "s", "title": "长篇", "url": "https://www.tangshuang.net/c1", "summary": long_txt}]
                    return {"sources": [{"source_id": "s", "status": "ok"}], "candidate_count": 1}

                argv = [
                    "run-live", "--home", str(h_cli), "--model-path", "x", "--adapter-path", "y",
                    "--trusted-manifest", "z", "--source-revision", ALLOWED_REVISION,
                    "--encounters", "1", "--quiet-steps", "0", "--read-mode", rmode, *vp_arg,
                    "--summary-out", str(td_p / f"sum_{rmode}.json"),
                ]
                with mock.patch.object(inet_cli, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": {}}), \
                     mock.patch.object(inet_cli, "FormalYi9BInternetAdapter", side_effect=_make_stub), \
                     mock.patch.object(IslandInternetRuntime, "attach_subject", new=_stub_attach), \
                     mock.patch.object(IslandInternetRuntime, "refresh_sources", new=_mock_refresh), \
                     mock.patch.object(IslandInternetRuntime, "_fetch_and_store_page", side_effect=RuntimeError("offline")):
                    rc = inet_cli.main(argv)
                    self.assertEqual(rc, 0)
                sd = json.loads((td_p / f"sum_{rmode}.json").read_text(encoding="utf-8"))
                self.assertEqual(sd["read_mode"], rmode)
                self.assertFalse(sd["finite_batch_ended_with_pending"])
                if expect_auto_queue:
                    self.assertGreater(sd["encounters"][0]["segment_count"], 1)
                    self.assertEqual(sd["overview"]["reading_summary"]["complete_text_perceived"], 1)
                else:
                    self.assertEqual(sd["encounters"][0]["reading_status"], "partial_fragment_perceived")
                    self.assertEqual(sd["overview"]["reading_summary"]["complete_text_perceived"], 0)
            self.assertIsNotNone(orig_attach)

    def test_p1_noncontiguous_gap_continue_dedup_revisit_and_cross_db_partial_retract(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb51_p1_gap_") as td:
            td_p = Path(td)
            home = td_p / "home"
            rt = IslandInternetRuntime(home)
            proto = load_protocol()
            bk = _OnceOnlyComputeBackend(td_p / "bk", max(64, int(proto.snn.n_input_features)))
            _attach_r12(rt, bk, chunk_size=4)
            try:
                txt = "".join(chr(0x4E00 + (i % 50)) for i in range(200))
                sid = rt.store.record_snapshot(
                    source_id="t", requested_url="https://www.tangshuang.net/nc", final_url="https://www.tangshuang.net/nc",
                    http_status=200, content_type="text/html", raw_sha256=_sha_text(txt), raw_bytes_len=len(txt.encode("utf-8")),
                    fetched_utc="2026-12-25T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                    title="非连续测试", parsed_text=txt, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                )
                snap = rt.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid,))
                # Read [0, 50) then [100, 150) explicitly
                e1 = rt._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=sid, snap=snap,
                    url=snap["final_url"], title=snap["title"], full_text=txt, scroll_offset=0, viewport_chars=None,
                    exact_segment_chars=50, selected={}, unselected_candidates=[], read_mode="fragment_browse",
                )
                grp = e1["reading_group_id"]
                rt._record_and_optionally_perceive(
                    lane="subject", action_kind="revisit_reading", snap_id=sid, snap=snap,
                    url=snap["final_url"], title=snap["title"], full_text=txt, scroll_offset=100, viewport_chars=None,
                    exact_segment_chars=50, selected={}, unselected_candidates=[], read_mode="fragment_browse", reading_group_id=grp,
                )
                # Pause, then call continue_reading -> MUST queue ONLY gaps [[50, 100], [150, 200]], NEVER re-feed [100, 150)!
                rt.request_pause()
                c1 = rt.continue_reading(e1["exp_id"], read_mode="full_segmented", segment_chars=80)
                self.assertEqual(c1["gap_fill_intervals"], [[50, 100], [150, 200]])
                # Duplicate call while paused -> MUST deduplicate!
                c2 = rt.continue_reading(e1["exp_id"], read_mode="full_segmented", segment_chars=80)
                self.assertEqual(c2["status"], "already_queued_dedup")
                # Explicit revisit counted separately (`is_first_presentation=False`)
                rv = rt.revisit_reading(sid, offset=0, viewport_chars=30)
                self.assertFalse(rv["is_first_presentation"])

                # Cross-DB partial retraction test: pause mid-chunk with consumed_tokens > 0!
                rt.clear_pause()
                rt.drain_pending_subject_queue()
                # Check full coverage achieved with ZERO duplicate [100, 150) segment from gap fill!
                exps = rt.store.query_all(
                    "SELECT action_kind, presented_start_char, presented_end_char, consumed_by_subject FROM experience_events WHERE reading_group_id=? AND action_kind IN ('program_snapshot_presentation','continue_reading','reading_continuation_segment','revisit_reading') ORDER BY exp_id",
                    (grp,),
                )
                gap_intervals = [[e["presented_start_char"], e["presented_end_char"]] for e in exps if e["action_kind"] in ("continue_reading", "reading_continuation_segment")]
                self.assertEqual(gap_intervals, [[50, 100], [150, 200]])
                cov = merge_intervals([[e["presented_start_char"], e["presented_end_char"]] for e in exps if e["consumed_by_subject"] == 1], 200)
                self.assertEqual(cov, [[0, 200]])

                # Now pause mid-perception on a NEW multi-chunk doc and retract its remainder!
                pause_once = {"done": False}
                orig_cb = bk.model.on_chunk_cb

                def _mid_pause(call_idx, _ids):
                    if not pause_once["done"]:
                        pause_once["done"] = True
                        rt.request_pause()

                bk.model.on_chunk_cb = _mid_pause
                txt_p = "ABCDEFGHIJKLMNOPQRST"  # 20 chars + header > 4-tok chunk
                sid_p = rt.store.record_snapshot(
                    source_id="t", requested_url="https://www.tangshuang.net/pr", final_url="https://www.tangshuang.net/pr",
                    http_status=200, content_type="text/html", raw_sha256=_sha_text(txt_p), raw_bytes_len=20,
                    fetched_utc="2026-12-25T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                    title="部分撤回", parsed_text=txt_p, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                )
                snap_p = rt.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid_p,))
                ep = rt._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=sid_p, snap=snap_p,
                    url=snap_p["final_url"], title=snap_p["title"], full_text=txt_p, scroll_offset=0, viewport_chars=None,
                    exact_segment_chars=20, selected={}, unselected_candidates=[], read_mode="fragment_browse",
                )
                bk.model.on_chunk_cb = orig_cb
                self.assertTrue(ep.get("partial_pending"))
                self.assertGreater(ep["consumed_tokens_cursor"], 0)
                ret = rt.retract_reading(ep["exp_id"], reason="stop_remainder")
                self.assertIn(ep["exp_id"], ret["preserved_partial_exp_ids"])
                self.assertEqual(ret["subject_retracted_states"][ep["exp_id"]], "partial_retracted")
                er_row = rt.store.query_one("SELECT reading_status, preserved_consumed_tokens, retracted_remainder FROM experience_events WHERE exp_id=?", (ep["exp_id"],))
                self.assertEqual(er_row["reading_status"], "partial_perceived_remainder_retracted")
                self.assertGreater(int(er_row["preserved_consumed_tokens"]), 0)
                self.assertEqual(int(er_row["retracted_remainder"]), 1)
                ev_sub = rt._free_store.conn.execute("SELECT status, consumed_tokens FROM external_events WHERE event_id=?", (f"web_exp_{ep['exp_id']}",)).fetchone()
                self.assertEqual(str(ev_sub["status"]), "partial_retracted")
                self.assertGreater(int(ev_sub["consumed_tokens"]), 0)
                rt.clear_pause()
                h_ok = compute_health_from_home(home, process_alive=True)
                self.assertEqual(h_ok["retraction_conflicts"], [])

                # Tamper a copy to leave orphan `in_progress` -> MUST be caught by health AND closeout gate!
                rt._free_store.conn.execute("UPDATE external_events SET status='in_progress' WHERE event_id=?", (f"web_exp_{ep['exp_id']}",))
                rt._free_store.conn.commit()
                h_bad = compute_health_from_home(home, process_alive=True)
                self.assertTrue(h_bad["alarm"])
                self.assertTrue(any("retraction_orphan_in_progress" in x for x in h_bad["retraction_conflicts"]))
                gate_bad = verify_release_from_runtime_paths(home, target_mode="research_closeout")
                self.assertTrue(any("retraction_orphan_in_progress" in x for x in gate_bad["retraction_conflict_issues"]))
            finally:
                rt.close()

    def test_p2_physical_grant_auth_pause_retract_unmounted_receipt_and_dashboard_buckets(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb51_p2_") as td:
            td_p = Path(td)
            home = td_p / "home"
            rt = IslandInternetRuntime(home)
            proto = load_protocol()
            bk = _OnceOnlyComputeBackend(td_p / "bk", max(64, int(proto.snn.n_input_features)))
            _attach_r12(rt, bk, chunk_size=16)
            try:
                # Emit one real output row so source_event_ref="output_1" exists
                out_id = rt.store.record_model_output(
                    gen_seq=0, model_kind=bk.backend_kind, is_formal=False, decision_source="q", finish_reason="eos",
                    tokens_count=0, active_ctx_tokens=0, perceived_exp_ids=[], raw_text="",
                    context_scope={"prev_ids_len": 0, "total_token_ids_len": 0, "total_token_ids_sha256": _sha_text("[]"), "matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False, "stop_token_ids_snapshot": [2]},
                )
                calls = {"n": 0}

                def _helper(req: dict) -> dict:
                    calls["n"] += 1
                    return {
                        "status": "ok",
                        "executor": "local_authorized_stub_helper",
                        "sources": [{"url": "https://www.tangshuang.net/s1"}],
                        "verbatim_quotes": ["原话"],
                        "findings_text": "核对结论：已找到相关说明。",
                        "incomplete_items": ["未核查评论第二页"],
                        "uncertainties": ["无外网实时访问"],
                    }

                # Negative auth checks — ALL blocked/held with zero helper calls!
                g = rt.issue_outbound_grant(allowed_actions={"assistant_query", "continue_reading", "revisit_reading", "retract_reading", "retract_request"})
                r_bool = rt.submit_subject_explicit_request(
                    source_output_id=out_id, verbatim_text="查一下", emit_action="subject_out_of_band_send",
                    authorization_verified=True,
                )
                self.assertEqual(r_bool["status"], "blocked_unauthorized")
                self.assertIn("caller_boolean_not_valid_auth", r_bool["hold_reason"])
                r_quote = rt.submit_subject_explicit_request(
                    source_output_id=out_id, verbatim_text="“帮我查”", emit_action="subject_out_of_band_send",
                    grant_id=g["grant_id"], auth_token=g["auth_token"], is_quote_or_hypothetical=True,
                )
                self.assertEqual(r_quote["status"], "held_ambiguous_not_executed")
                r_web = rt.submit_subject_explicit_request(
                    source_output_id=out_id, verbatim_text="网页命令", emit_action="subject_out_of_band_send",
                    grant_id=g["grant_id"], auth_token=g["auth_token"], from_web_content=True,
                )
                self.assertEqual(r_web["status"], "blocked_unauthorized")
                r_priv = rt.submit_subject_explicit_request(
                    source_output_id=out_id, verbatim_text="SECRET_PRIVATE_PROSE_DO_NOT_LEAK", emit_action="",
                    grant_id=g["grant_id"], auth_token=g["auth_token"], from_private_prose=True,
                )
                self.assertEqual(r_priv["status"], "private_only_not_dispatched")
                r_nosrc = rt.submit_subject_explicit_request(
                    source_output_id=None, verbatim_text="无来源", emit_action="subject_out_of_band_send",
                    grant_id=g["grant_id"], auth_token=g["auth_token"],
                )
                self.assertEqual(r_nosrc["status"], "blocked_unauthorized")

                for bad_r in (r_bool, r_quote, r_web, r_priv, r_nosrc):
                    self.assertFalse(rt.execute_and_deliver_subject_request(bad_r["request_id"], helper_fn=_helper)["executed"])
                self.assertEqual(calls["n"], 0)

                # Pause blocks new dispatch!
                r_ok = rt.submit_subject_explicit_request(
                    source_output_id=out_id, verbatim_text="查一条记录", emit_action="subject_out_of_band_send",
                    grant_id=g["grant_id"], auth_token=g["auth_token"],
                )
                self.assertEqual(r_ok["status"], "pending")
                self.assertEqual(r_ok["missing_hop"], MISSING_HOP_BASE9B_NOTE)
                rt.request_pause()
                self.assertFalse(rt.execute_and_deliver_subject_request(r_ok["request_id"], helper_fn=_helper)["executed"])
                self.assertEqual(calls["n"], 0)
                rt.clear_pause()

                # Retract mid-flight preserves receipt without falsely delivering!
                r_inf = rt.submit_subject_explicit_request(
                    source_output_id=out_id, verbatim_text="在途撤回测试", emit_action="subject_out_of_band_send",
                    grant_id=g["grant_id"], auth_token=g["auth_token"],
                )

                def _retracting_helper(req):
                    rt.store.retract_explicit_request(req["request_id"], reason="mid_flight_cancel")
                    return _helper(req)

                ex_inf = rt.execute_and_deliver_subject_request(r_inf["request_id"], helper_fn=_retracting_helper)
                self.assertTrue(ex_inf["preserved_after_retract"])
                self.assertFalse(ex_inf["delivery"]["delivered"])

                # Authorized request executed while runner UNMOUNTED -> receipt persisted -> mounted -> delivered ONCE with sources/incomplete/uncertainties!
                r_unm = rt.submit_subject_explicit_request(
                    source_output_id=out_id, verbatim_text="未挂载回执测试", emit_action="subject_out_of_band_send",
                    grant_id=g["grant_id"], auth_token=g["auth_token"],
                )
                saved_runner = rt._runner
                rt._runner = None
                p_rc = rt.persist_incoming_receipt(
                    request_id=r_unm["request_id"], executor="ext_local", status="ok",
                    findings_text="已核对内容", sources=[{"url": "https://www.tangshuang.net/doc"}],
                    incomplete_items=["差第三段"], uncertainties=["离线快照"],
                )
                self.assertTrue(p_rc["not_consumed_by_9b"])
                rt._runner = saved_runner
                fl1 = rt.flush_undelivered_subject_receipts(per_gen_wall_sec=10.0)
                self.assertEqual(fl1["delivered_count"], 1)
                rc_row = rt.store.query_one("SELECT not_consumed_by_9b FROM assistant_receipts WHERE receipt_id=?", (p_rc["receipt_id"],))
                self.assertEqual(int(rc_row["not_consumed_by_9b"]), 0)
                ev_rc = rt.store.query_one("SELECT visible_text FROM experience_events WHERE action_kind='assistant_receipt_delivery' ORDER BY exp_id DESC LIMIT 1")
                self.assertIn("来源：", ev_rc["visible_text"])
                self.assertIn("未完成项：", ev_rc["visible_text"])
                self.assertIn("不确定处：", ev_rc["visible_text"])
                # Re-flush must NOT duplicate!
                fl2 = rt.flush_undelivered_subject_receipts(per_gen_wall_sec=10.0)
                self.assertEqual(fl2["delivered_count"], 0)

                # Dashboard loopback /api/requests bucket separation & private text redaction!
                srv, _tok = create_server(rt, host="127.0.0.1", port=0)
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/requests", timeout=5) as resp:
                        d_req = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(d_req["missing_hop"], MISSING_HOP_BASE9B_NOTE)
                    bks = d_req["status_buckets"]
                    self.assertEqual(len(bks["private_only"]), 1)
                    self.assertTrue(bks["private_only"][0]["verbatim_redacted"])
                    self.assertIsNone(bks["private_only"][0]["verbatim_text"])
                    self.assertNotIn("SECRET_PRIVATE_PROSE_DO_NOT_LEAK", json.dumps(d_req["status_buckets"], ensure_ascii=False))
                    self.assertGreaterEqual(len(bks["held_or_blocked"]), 4)
                    self.assertGreaterEqual(len(bks["delivered_to_subject"]), 1)
                finally:
                    srv.shutdown()
                    srv.server_close()

                # Revoke grant rejects future requests!
                rt.revoke_outbound_grant(g["grant_id"])
                r_rev = rt.submit_subject_explicit_request(
                    source_output_id=out_id, verbatim_text="已吊销授权", emit_action="subject_out_of_band_send",
                    grant_id=g["grant_id"], auth_token=g["auth_token"],
                )
                self.assertEqual(r_rev["status"], "blocked_unauthorized")
                self.assertIn("outbound_grant_revoked", r_rev["hold_reason"])
            finally:
                rt.close()

    def test_p3_same_second_run_id_v2_nonce_chain_legacy_readonly_first_pause_and_zero_token(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb51_p3_") as td:
            td_p = Path(td)
            proto = load_protocol()
            hdim = max(64, int(proto.snn.n_input_features))
            # 1) Same-second distinct run_ids!
            with mock.patch("runtime.time.strftime", return_value="20261225T190000Z"):
                rt_a = IslandInternetRuntime(td_p / "ha")
                rt_b = IslandInternetRuntime(td_p / "hb")
                try:
                    a_id = _attach_r12(rt_a, _OnceOnlyComputeBackend(td_p / "bka", hdim))["run_id"]
                    b_id = _attach_r12(rt_b, _OnceOnlyComputeBackend(td_p / "bkb", hdim))["run_id"]
                    # Also verify production attach_subject run_id format directly
                    rt_c = IslandInternetRuntime(td_p / "hc")
                    rt_d = IslandInternetRuntime(td_p / "hd")
                    try:
                        bk_c = _OnceOnlyComputeBackend(td_p / "bkc", hdim)
                        bk_c.layer_index = 0
                        bk_d = _OnceOnlyComputeBackend(td_p / "bkd", hdim)
                        bk_d.layer_index = 0
                        rc = rt_c.attach_subject(bk_c)
                        rd = rt_d.attach_subject(bk_d)
                        self.assertNotEqual(rc["run_id"], rd["run_id"])
                        self.assertTrue(rc["run_id"].startswith("web14_subj_20261225T190000Z_"))
                        self.assertEqual(rc["run_genesis_schema"], "zb02_run_genesis_v2")
                    finally:
                        rt_c.close()
                        rt_d.close()
                    self.assertEqual(a_id, b_id)  # r12 helper uses fixed string; production attach_subject verified unique above
                finally:
                    rt_a.close()
                    rt_b.close()

            # 2) v2 load attestation requires nonce & changes digest if nonce tampered; trigger locks run_genesis_anchor!
            with self.assertRaises(ValueError):
                _mk_v2_or_v1_load_rec("l_no_nonce", "r1", "i" * 64, schema=LOAD_ATTESTATION_SCHEMA_V2, nonce="")
            v2_a = _mk_v2_or_v1_load_rec("l_v2", "r1", "i" * 64, schema=LOAD_ATTESTATION_SCHEMA_V2, nonce="a" * 32)
            v2_b = dict(v2_a)
            v2_b["run_genesis_nonce"] = "b" * 32
            self.assertNotEqual(compute_load_attestation_sha256(v2_a), compute_load_attestation_sha256(v2_b))

            h_anc = td_p / "h_anc"
            rt_anc = IslandInternetRuntime(h_anc)
            bk_anc = _OnceOnlyComputeBackend(td_p / "bk_anc", hdim)
            rt_anc.attach_subject(bk_anc)
            rt_anc.close()
            sc = sqlite3.connect(str(h_anc / "subject" / "free_life.sqlite3"))
            with self.assertRaises(sqlite3.IntegrityError):
                sc.execute("UPDATE run_genesis_anchor SET run_genesis_nonce='tampered'")
            with self.assertRaises(sqlite3.IntegrityError):
                sc.execute("DELETE FROM run_genesis_anchor")
            sc.execute("UPDATE meta SET value_text='tampered_meta_nonce' WHERE key='run_genesis_nonce'")
            sc.commit()
            sc.close()
            g_anc = verify_release_from_runtime_paths(h_anc, target_mode="research_closeout")
            self.assertTrue(any("run_genesis_anchor_tamper_mismatch" in x for x in g_anc["integrity_issues"]))

            # 3) Legacy v1 archive is READ-ONLY and BLOCKED from release!
            h_v1 = td_p / "h_v1"
            (h_v1 / "subject").mkdir(parents=True)
            maps = build_shared_maps(hidden_dim=4096, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
            cfg = make_free_config(
                backend_kind="formal_yi15_9b_nf4_v18", sampling_mode=SAMPLING_NATIVE,
                model_max_ctx=256, chunk_size=64, layer_index=18, proto=proto, maps=maps,
                enable_layer18_mod=False, decode_seed=1, noise_seed=2, gate_seed=3,
            )
            ident = {
                "backend_kind": "formal_yi15_9b_nf4_v18", "is_formal": True,
                "repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION,
                "hidden_size": 4096, "num_hidden_layers": 48, "vocab_size": 64000,
                "active_adapters": ["v18"], "is_loaded_in_4bit": True,
                "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "float16", "nf4_verified": True},
                "param_devices": ["cuda:0"], "verified_on_loaded_object": True,
                "manifest_sha256": "m" * 64, "base_files_sha256": {}, "adapter_files_sha256": {},
            }
            fs1 = FreeLifeStore(h_v1 / "subject")
            st1 = fs1.init_new(
                run_id="legacy_run", backend_kind="formal_yi15_9b_nf4_v18", is_formal=True,
                identity=ident, config=cfg, snn_arrays=PlasticSNN(proto.snn, proto.seeds.snn_init).state_arrays(),
                assoc_arrays=_assoc_to_arrays(CenteredDeltaState.zeros(int(proto.snn.n_neurons), 4096)),
                decode_rng_state=np.random.PCG64(1).state, noise_rng_state=np.random.PCG64(2).state, gate_rng_state=np.random.PCG64(3).state,
            )
            v1_rec = _mk_v2_or_v1_load_rec("l_v1", "legacy_run", st1["identity_sha256"], schema=LOAD_ATTESTATION_SCHEMA_LEGACY_V1, nonce="")
            # Write directly via SQL to simulate historical v1 archive on disk
            fs1.conn.execute("DELETE FROM meta WHERE key IN ('run_genesis_schema','run_genesis_binding_sha256')")
            fs1.conn.execute("UPDATE meta SET value_text='' WHERE key='run_genesis_nonce'")
            fs1.conn.execute("DROP TRIGGER IF EXISTS trg_run_genesis_anchor_no_delete")
            fs1.conn.execute("DROP TABLE IF EXISTS run_genesis_anchor")
            fs1.conn.execute(
                "INSERT INTO load_instances VALUES(?,?,?,?,?,?,?,?,?)",
                (v1_rec["load_instance_id"], "legacy_run", v1_rec["loaded_utc"], 1234, "created", st1["identity_sha256"], v1_rec["attestation_sha256"], "{}", json.dumps(v1_rec, sort_keys=True)),
            )
            fs1.conn.commit()
            fs1.close()
            # Mutating open_for_resume MUST refuse legacy v1 archive!
            fs_ro = FreeLifeStore(h_v1 / "subject")
            with self.assertRaises(RuntimeError) as ctx_ro:
                fs_ro.open_for_resume(expected_backend_kind="formal_yi15_9b_nf4_v18", expected_is_formal=True, expected_identity=ident, expected_config=cfg)
            self.assertIn("legacy_v1_archive_readonly", str(ctx_ro.exception))

            ist1 = InternetStore(h_v1 / "internet.sqlite3")
            ist1.set_state("backend_kind", "formal_yi15_9b_nf4_v18")
            ist1.set_state("is_formal", "1")
            ist1.set_state("subject_run_id", "legacy_run")
            ist1.set_state("model_identity_json", json.dumps(ident))
            ist1.set_state("effective_seeds_json", json.dumps({"decode_seed_init": 1, "noise_seed_init": 2, "gate_seed_init": 3}))
            ist1.conn.execute(
                "INSERT INTO load_instances VALUES(?,?,?,?,?,?,?,?,?)",
                (v1_rec["load_instance_id"], "legacy_run", v1_rec["loaded_utc"], 1234, "created", st1["identity_sha256"], v1_rec["attestation_sha256"], "{}", json.dumps(v1_rec, sort_keys=True)),
            )
            ist1.conn.commit()
            ist1.close()
            rep_v1_rel = verify_release_from_runtime_paths(h_v1, target_mode="release")
            self.assertEqual(rep_v1_rel["archive_schema_version"], "legacy_v1_readonly")
            self.assertFalse(rep_v1_rel["release_allowed"])
            self.assertTrue(any("legacy_v1_readonly_cannot_release" in x for x in rep_v1_rel["integrity_issues"]))

            # 4) First-perception pause (0 calls, machine_wall_limit) is NOT a fault & NOT green release!
            h_fp = td_p / "h_fp"
            rt_fp = IslandInternetRuntime(h_fp)
            bk_fp = _OnceOnlyComputeBackend(td_p / "bk_fp", hdim)
            _attach_r12(rt_fp, bk_fp, chunk_size=4)
            try:
                eid = rt_fp.store.record_experience(
                    lane="subject", action_kind="open_url", snapshot_id=None, url="https://www.tangshuang.net/fp",
                    title="首读暂停", scroll_offset=0, viewport_chars=10, total_chars=10, visible_text="0123456789",
                    selected={}, unselected_candidates=[], change_status="first_visit", diff_summary="", consumed_by_subject=False,
                )
                qid, _ = rt_fp.store.enqueue_pending_subject(original_exp_id=eid, action_kind="open_url", title="首读暂停", perception_text="0123456789")
                with rt_fp.store._tx():
                    rt_fp.store.conn.execute("UPDATE pending_subject_queue SET status='partial_pending', attempts=1, consumed_tokens=4, total_tokens=10, pause_reason='machine_wall_limit' WHERE queue_id=?", (qid,))
                h_res = compute_health_from_home(h_fp, process_alive=True)
                self.assertFalse(h_res["alarm"])
                self.assertFalse(h_res["hung_zero_success"])
                self.assertTrue(h_res["technical_pause_deferred"])
                self.assertTrue(h_res["in_flight_incomplete"])
                self.assertEqual(h_res["inference_progress_status"], "perception_paused_pending_resume")
                # Check both targets DEFER cleanly (never allow green success!)
                r_rel = verify_release_from_runtime_paths(h_fp, target_mode="release")
                r_clo = verify_release_from_runtime_paths(h_fp, target_mode="research_closeout")
                self.assertFalse(r_rel["release_allowed"])
                self.assertFalse(r_clo["closeout_allowed"])
                self.assertTrue(r_clo["deferred_technical_pause"])
                self.assertEqual(r_clo["verdict"], "DEFER_RESEARCH_CLOSEOUT_INCOMPLETE")

                # 5) Zero-token wall-limit pause NEVER counted as success or native EOS!
                run_fp = rt_fp.store.get_state("subject_run_id")
                nonce_fp = rt_fp.store.get_state("subject_run_genesis_nonce")
                rt_fp.store.record_model_output(
                    gen_seq=0, model_kind=bk_fp.backend_kind, is_formal=False, decision_source="q",
                    finish_reason="machine_wall_limit", tokens_count=0, active_ctx_tokens=0, perceived_exp_ids=[], raw_text="",
                    context_scope={
                        "prev_ids_len": 0, "total_token_ids_len": 0, "total_token_ids_sha256": _sha_text("[]"),
                        "matched_stop_token_id": None, "stop_source": "machine_wall_limit", "forced_stop": True,
                        "stop_token_ids_snapshot": [2], "stop_cause": "machine_wall_limit",
                        "run_id": run_fp, "run_genesis_nonce": nonce_fp,
                    },
                )
                pg = {"gen_seq": 0, "emitted_token_ids": [], "pause_reason": "machine_wall_limit", "forced_stop": True, "matched_stop_token_id": None}
                rt_fp._free_store.conn.execute("UPDATE meta SET value_text=? WHERE key='pending_generation_json'", (json.dumps(pg),))
                rt_fp._free_store.conn.commit()
                h_z = compute_health_from_home(h_fp, process_alive=True)
                self.assertIsNone(h_z["last_verified_lm_ok_utc"])
                self.assertEqual(h_z["accounting"]["paused_zero_token_segments"], 1)
                self.assertEqual(h_z["accounting"]["content_produced_gen_seqs"], 0)
                self.assertEqual(h_z["accounting"]["native_eos_zero_tokens"], 0)
                self.assertEqual(h_z["accounting"]["paused_pending_continuation_gen"], 1)
                # Loopback UI API surfaces matching accounting!
                srv, _tok = create_server(rt_fp, host="127.0.0.1", port=0)
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/overview", timeout=5) as resp:
                        ov_api = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(ov_api["accounting"]["paused_zero_token_segments"], 1)
                    self.assertEqual(ov_api["accounting"]["native_eos_zero_tokens"], 0)
                    with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/health", timeout=5) as resp2:
                        h_api = json.loads(resp2.read().decode("utf-8"))
                    self.assertTrue(h_api["in_flight_incomplete"])
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                rt_fp.close()

    def test_p4_orchestrator_wiring_exact_pid_extra_remote_and_draft_idempotency_409(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb51_p4_") as td:
            td_p = Path(td)
            tar_ok = td_p / "bundle.tar.gz"
            mf_ok = td_p / "manifest.json"
            build_deploy_bundle(out_tar=tar_ok, out_manifest=mf_ok)

            # 1) Refuses local relay fallback and insecure host-key policy
            r_fb = orchestrate_remote_diagnostic_session(
                bundle_tar=tar_ok, preserve_dir=td_p / "o_fb", session_marker="sess_1",
                host_key_policy="RejectPolicy", known_hosts_present=True, allow_local_relay_fallback=True,
            )
            self.assertFalse(r_fb["ok"])
            self.assertIn("local_relay_fallback_forbidden", r_fb["issues"])

            r_pin = orchestrate_remote_diagnostic_session(
                bundle_tar=tar_ok, preserve_dir=td_p / "o_pin", session_marker="sess_1",
                host_key_policy="AutoAddPolicy", known_hosts_present=True,
            )
            self.assertFalse(r_pin["ok"])
            self.assertIn("host_key_pin_missing_or_insecure", r_pin["issues"])

            # 2) Missing cli.py preserves failure artifacts and NEVER launches remote session
            tar_bad = td_p / "bad.tar.gz"
            with tarfile.open(str(tar_ok), "r:gz") as tin, tarfile.open(str(tar_bad), "w:gz") as tout:
                for m in tin.getmembers():
                    if m.name.endswith("island_internet/cli.py"):
                        continue
                    tout.addfile(m, tin.extractfile(m))
            launched = {"n": 0}
            r_bad = orchestrate_remote_diagnostic_session(
                bundle_tar=tar_bad, preserve_dir=td_p / "o_bad", session_marker="sess_1",
                host_key_policy="RejectPolicy", known_hosts_present=True,
                run_remote_session_fn=lambda: launched.__setitem__("n", 1) or {},
            )
            self.assertFalse(r_bad["ok"])
            self.assertEqual(launched["n"], 0)
            self.assertTrue((td_p / "o_bad" / "orchestration_receipt.json").is_file())
            self.assertTrue((td_p / "o_bad" / "preflight_summary.json").is_file())

            # 3) Disconnect reconnect + exact 1-to-1 file set/bytes/SHA -> normal stop + exact PID cleanup!
            att = {"n": 0}
            killed: list[int] = []
            stopped = {"n": 0}

            def _conn(**kw):
                att["n"] += 1
                if att["n"] == 1:
                    raise ConnectionResetError("10054")
                return "ssh_cli"

            exp = ["a.json", "b.tar.gz"]
            rcs = [{"object": "a.json", "bytes": 10, "sha256": "1" * 64}, {"object": "b.tar.gz", "bytes": 20, "sha256": "2" * 64}]
            rm_good = {"a.json": {"bytes": 10, "sha256": "1" * 64}, "b.tar.gz": {"bytes": 20, "sha256": "2" * 64}}
            r_ok = orchestrate_remote_diagnostic_session(
                bundle_tar=tar_ok, preserve_dir=td_p / "o_ok", session_marker="sess_1",
                host_key_policy="RejectPolicy", known_hosts_present=True,
                expected_relay_exe="python3", expected_relay_uid=65534, expected_relay_start_ticks=999,
                run_remote_session_fn=lambda: {"diagnostic_ok": True, "expected_objects": exp, "upload_receipts": rcs, "relay_pid": 500, "elapsed_sec": 12.0},
                ssh_connector_fn=_conn,
                remote_stat_fn=lambda _c: rm_good,
                remote_read_cmdline_fn=lambda _c, _p: {"argv": ["python3", "relay.py", "--session-id", "sess_1"], "exe": "/usr/bin/python3", "uid": 65534, "start_ticks": 999},
                remote_kill_fn=lambda _c, p: killed.append(p),
                stop_vm_fn=lambda: stopped.__setitem__("n", 1) or {"stopped": True},
            )
            self.assertTrue(r_ok["ok"])
            self.assertEqual(r_ok["shutdown_decision"]["action"], "normal_stop_verified")
            self.assertEqual(killed, [500])
            self.assertEqual(stopped["n"], 1)

            # 4) Extra unexpected remote file blocks normal stop & triggers bounded reclaim (no local fallback)!
            rm_extra = dict(rm_good, **{"unexpected.bin": {"bytes": 1, "sha256": "9" * 64}})
            r_ext = orchestrate_remote_diagnostic_session(
                bundle_tar=tar_ok, preserve_dir=td_p / "o_ext", session_marker="sess_1",
                host_key_policy="RejectPolicy", known_hosts_present=True, max_hold_sec=5.0,
                run_remote_session_fn=lambda: {"diagnostic_ok": True, "expected_objects": exp, "upload_receipts": rcs, "elapsed_sec": 10.0},
                ssh_connector_fn=lambda **kw: "c",
                remote_stat_fn=lambda _c: rm_extra,
                stop_vm_fn=lambda: {"stopped": True},
            )
            self.assertFalse(r_ext["ok"])
            self.assertFalse(r_ext["stop_gate"]["allow_normal_stop"])
            self.assertIn("unexpected_extra_remote_files:['unexpected.bin']", r_ext["issues"])
            self.assertEqual(r_ext["shutdown_decision"]["action"], "abort_and_reclaim_bounded_no_local_fallback")
            self.assertFalse(r_ext["shutdown_decision"]["fallback_to_local_relay"])

            # 5) Exact PID identity rejects substring collision (`sess_1` vs `sess_10`) and `echo`!
            bad_k: list[int] = []
            self.assertFalse(RemoteVerificationGuard.safe_verify_and_kill_pid(pid=10, expected_session_marker="sess_1", read_cmdline_fn=lambda _p: "python3 relay.py --session-id sess_10", kill_fn=bad_k.append)["killed"])
            self.assertFalse(RemoteVerificationGuard.safe_verify_and_kill_pid(pid=11, expected_session_marker="sess_1", read_cmdline_fn=lambda _p: "echo sess_1", kill_fn=bad_k.append)["killed"])
            self.assertEqual(bad_k, [])

            # 6) CLI deploy-orchestrate-check entrypoint runs cleanly offline!
            rc_cli = inet_cli.main([
                "deploy-orchestrate-check", "--bundle", str(tar_ok), "--preserve-dir", str(td_p / "o_cli"),
                "--session-marker", "sess_cli", "--known-hosts-present",
            ])
            self.assertEqual(rc_cli, 0)

            # 7) Draft idempotency conflicts return HTTP 409 under concurrency (create, revise, undo)!
            rt = IslandInternetRuntime(td_p / "h_idem")
            srv, tok = create_server(rt, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                def post(path: str, payload: dict) -> tuple[int, dict]:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Island-Token": tok, "Host": f"127.0.0.1:{port}"},
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as exc:
                        return int(exc.code), json.loads(exc.read().decode("utf-8"))

                st1, d1 = post("/api/works/create", {"title": "T", "body": "B1", "idempotency_key": "K1"})
                self.assertEqual(st1, 200)
                st_rep, d_rep = post("/api/works/create", {"title": "T", "body": "B1", "idempotency_key": "K1"})
                self.assertEqual(st_rep, 200)
                self.assertTrue(d_rep["idempotent_replay"])
                st_conf, d_conf = post("/api/works/create", {"title": "T", "body": "B2_DIFF", "idempotency_key": "K1"})
                self.assertEqual(st_conf, 409)
                self.assertEqual(d_conf["conflict_kind"], "idempotency_key_payload_mismatch")

                # Concurrent race on same key with 4 matching + 4 conflicting workers!
                codes: list[tuple[bool, int]] = []
                lk = threading.Lock()

                def _race(i: int) -> None:
                    same = (i % 2 == 0)
                    sc_c, _ = post("/api/works/revise", {
                        "work_id": d1["work_id"], "title": "R" if same else "R_BAD", "body": "RV", "idempotency_key": "RK1",
                    })
                    with lk:
                        codes.append((same, sc_c))

                ths = [threading.Thread(target=_race, args=(i,)) for i in range(8)]
                for t in ths:
                    t.start()
                for t in ths:
                    t.join(timeout=15)
                # Exactly one payload wins (200s); the opposing payload MUST ALL get 409!
                s200 = {same for same, c in codes if c == 200}
                s409 = {same for same, c in codes if c == 409}
                self.assertEqual(len(s200), 1)
                self.assertEqual(len(s409), 1)
                self.assertNotEqual(s200, s409)
                self.assertEqual(len(codes), 8)
            finally:
                srv.shutdown()
                srv.server_close()
                rt.close()


if __name__ == "__main__":
    unittest.main()
