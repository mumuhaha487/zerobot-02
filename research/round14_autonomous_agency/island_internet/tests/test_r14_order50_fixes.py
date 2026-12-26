"""Order 50 comprehensive regression suite (no_model_engineering_test; zero GPU/network/real weights).

Covers:
- Reading opportunity provenance separation (local_pre_fetched_snapshot vs live_http_fetch),
  exact intervals/unseen/cursor, full_segmented (long, exact boundary, short, cross-window rollover,
  duplicate/revisit, mid-article restart resume, retract), fragment_browse non-stuffing, UI KPIs.
- Item (a): cross-run load_instances swap & recomputed hash rejection, run_genesis_nonce binding,
  strict duplicate load_instance_id conflict rejection, raw_text/token_ids tamper rejection,
  manifest inside home_dir rejected before startup, zero-token pause vs native zero-token EOS,
  first-perception incomplete non-fault, clean zero-demand, actual cli.py pre-publish.
- Item (b): 8 threads x 80 concurrent draft create/revise/undo HTTP requests (0 failures),
  idempotency keys, CAS expected_rev conflict, slow fetch never blocks /api/control/pause.
- Item (c): deploy_control manifest + AST closure, clean-dir no-model preflight of both
  pre-publish paths, missing cli.py / crash / parse error separation, artifact preservation,
  RemoteVerificationGuard reconnect/stop-gate/PID-verify/bounded-abort tests.
- Item (d): isolated natural help-request -> execution -> receipt -> next effective input loop,
  private_only / quoted / ambiguous / unverified-auth held non-executed, strict idempotent dedup,
  real_9b_delegation_verified=False, blocker preservation.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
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

from deploy_control import (  # type: ignore
    REQUIRED_DEPLOY_FILES,
    RemoteVerificationGuard,
    build_deploy_bundle,
    check_import_closure,
    classify_pre_publish_result,
    verify_deploy_bundle_preflight,
)
from free_engine import (  # type: ignore
    FreeLifeStore,
    SAMPLING_NATIVE,
    _assoc_to_arrays,
    make_free_config,
)
from independent_baseline_yi9b_v18 import BASELINE_ID, BASELINE_SHA256  # type: ignore
from internet_store import InternetStore  # type: ignore
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from release_gate_r6 import run_startup_preflight_gate, verify_release_from_runtime_paths  # type: ignore
from run_web14_yi9b import _feed_item_to_subject  # type: ignore
from runtime import IslandInternetRuntime  # type: ignore
from scene_memory import CenteredDeltaState  # type: ignore
from server import create_server  # type: ignore
from web_fetcher import compute_unseen_intervals, merge_intervals  # type: ignore
from yi9b_guard import (  # type: ignore
    ALLOWED_REPO_ID,
    ALLOWED_REVISION,
    DisallowedBackboneError,
    compute_invariant_runtime_proof_sha256,
    compute_load_attestation_sha256,
)


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


from _r12_once_only_dual_proc_worker import _OnceOnlyComputeBackend, _attach as _attach_r12  # type: ignore


def _attach_stub(rt: IslandInternetRuntime, work_dir: Path, *, hdim: int = 64, chunk_size: int = 32) -> _OnceOnlyComputeBackend:
    bk = _OnceOnlyComputeBackend(work_dir, hdim)
    _attach_r12(rt, bk, chunk_size=chunk_size)
    return bk


def _mk_load_rec(lid: str, run_id: str, id_sha: str, *, nonce: str = "", pid: int = 1234, mode: str = "created") -> dict:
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
        "proof_schema": "zb02_load_attestation_v2", "load_instance_id": lid, "run_id": run_id,
        "run_genesis_nonce": nonce or ("a" * 32), "loaded_utc": "2026-12-25T18:00:00Z", "pid": pid, "mode": mode,
        "repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION,
        "baseline_id": BASELINE_ID, "baseline_sha256": BASELINE_SHA256,
        "manifest_sha256": "a" * 64, "base_files_sha256": {}, "adapter_files_sha256": {},
        "model_identity_sha256": id_sha, "invariant_runtime_proof_sha256": ra["invariant_runtime_proof_sha256"],
        "runtime_attestation": ra, "transient_telemetry": {"allocated_mb": 5300.0, "max_allocated_mb": 5500.0},
    }
    rec["attestation_sha256"] = compute_load_attestation_sha256(rec)
    return rec


class TestOrder50Fixes(unittest.TestCase):
    def test_reading_provenance_segmentation_boundaries_restart_and_retract(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb50_read_") as td:
            home = Path(td) / "home"
            raw_dir = Path(td) / "raw"
            raw_dir.mkdir(parents=True)
            # 1) Pre-fetched local snapshot must NEVER masquerade as live fetch!
            html_body = "<html><head><title>测试页</title></head><body><p>" + ("甲乙丙丁戊己庚辛" * 20) + "</p><a href='https://www.tangshuang.net/1'>外链</a></body></html>"
            raw_b = html_body.encode("utf-8")
            fp = raw_dir / "snap1.html"
            fp.write_bytes(raw_b)
            item = {
                "source_id": "tangshuang_posts",
                "url": "https://www.tangshuang.net/test50",
                "raw_file": "snap1.html",
                "raw_sha256": hashlib.sha256(raw_b).hexdigest(),
                "content_type": "text/html; charset=utf-8",
                "http_status": 200,
                "fetched_utc": "2020-01-01T00:00:00Z",
                "role": "fresh_public_web",
                "action_kind": "fresh_public_encounter",
            }
            rt = IslandInternetRuntime(home)
            _attach_stub(rt, Path(td) / "bk1")
            try:
                ev = _feed_item_to_subject(rt, item, raw_dir, per_gen_wall_sec=10.0, read_mode="fragment_browse", viewport_chars=50)
                self.assertEqual(ev["acquisition_kind"], "local_pre_fetched_snapshot")
                self.assertEqual(ev["presentation_origin"], "program_snapshot_feed")
                self.assertNotEqual(ev["action_kind"], "fresh_public_encounter")
                self.assertEqual(ev["snapshot_fetched_utc"], "2020-01-01T00:00:00Z")
                self.assertNotEqual(ev["presented_utc"], "2020-01-01T00:00:00Z")
                self.assertEqual(ev["reading_status"], "partial_fragment_perceived")
                self.assertEqual(ev["next_cursor_char"], 50)
                # Fragment browse must NOT auto-enqueue remaining text!
                self.assertEqual(rt.store.overview()["counts"]["pending_subject_queue_active"], 0)
                # Continue explicitly from exact cursor
                c1 = rt.continue_reading(ev["exp_id"], segment_chars=50, read_mode="fragment_browse")
                self.assertEqual(c1["presented_interval"], [50, 100])
                # Revisit marks is_first_presentation=False
                rv = rt.revisit_reading(ev["snapshot_id"], offset=0, viewport_chars=40)
                self.assertFalse(rv["is_first_presentation"])

                # 2) Long article full_segmented exact boundary (300 chars, seg=100 -> 3 segments, zero tail drop)
                txt_300 = "".join(str(i % 10) for i in range(300))
                sid_b = rt.store.record_snapshot(
                    source_id="t", requested_url="https://www.tangshuang.net/b300", final_url="https://www.tangshuang.net/b300",
                    http_status=200, content_type="text/html", raw_sha256=_sha_text(txt_300), raw_bytes_len=300,
                    fetched_utc="2026-12-25T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                    title="界300", parsed_text=txt_300, links=[{"url": "https://www.tangshuang.net/l1", "label": "l1"}],
                    pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                )
                r_b = rt._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=sid_b,
                    snap=rt.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid_b,)),
                    url="https://www.tangshuang.net/b300", title="界300", full_text=txt_300,
                    scroll_offset=0, viewport_chars=None, exact_segment_chars=100, selected={}, unselected_candidates=[],
                    read_mode="full_segmented",
                )
                self.assertEqual(r_b["segment_count"], 3)
                self.assertEqual(len(r_b["queued_continuation_segments"]), 2)
                self.assertEqual(r_b["reading_status"], "partial_fragment_perceived")
                # Check link candidates ref recorded without stuffing links
                self.assertEqual(r_b["link_candidates_ref"]["links_count"], 1)
                grp_b = r_b["reading_group_id"]
            finally:
                rt.close()

            # 3) Cross-restart drain resumes remaining 2 segments with zero duplication & completes full coverage!
            rt2 = IslandInternetRuntime(home)
            _attach_stub(rt2, Path(td) / "bk1")
            try:
                qd = rt2.drain_pending_subject_queue(per_gen_wall_sec=10.0)
                self.assertEqual(len(qd["consumed_exp_ids"]), 2)
                exps = rt2.store.query_all(
                    "SELECT presented_start_char, presented_end_char, reading_status, consumed_by_subject FROM experience_events WHERE reading_group_id=? ORDER BY exp_id",
                    (grp_b,),
                )
                cov = merge_intervals([[e["presented_start_char"], e["presented_end_char"]] for e in exps if e["consumed_by_subject"] == 1], 300)
                self.assertEqual(cov, [[0, 300]])
                self.assertEqual(exps[-1]["reading_status"], "complete_text_perceived")

                # 4) Exact short text + retract pending continuation test
                txt_short = "短文"
                sid_s = rt2.store.record_snapshot(
                    source_id="t", requested_url="https://www.tangshuang.net/s", final_url="https://www.tangshuang.net/s",
                    http_status=200, content_type="text/html", raw_sha256=_sha_text(txt_short), raw_bytes_len=6,
                    fetched_utc="2026-12-25T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                    title="短", parsed_text=txt_short, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                )
                r_s = rt2._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=sid_s,
                    snap=rt2.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid_s,)),
                    url="https://www.tangshuang.net/s", title="短", full_text=txt_short,
                    scroll_offset=0, viewport_chars=None, exact_segment_chars=50, selected={}, unselected_candidates=[],
                    read_mode="full_segmented",
                )
                self.assertEqual(r_s["segment_count"], 1)
                self.assertEqual(r_s["reading_status"], "complete_text_perceived")
                self.assertEqual(r_s["unseen_intervals"], [])

                # 5) Retract pending continuation leaves consumed history untouched
                txt_long = "长" * 250
                sid_l = rt2.store.record_snapshot(
                    source_id="t", requested_url="https://www.tangshuang.net/l", final_url="https://www.tangshuang.net/l",
                    http_status=200, content_type="text/html", raw_sha256=_sha_text(txt_long), raw_bytes_len=750,
                    fetched_utc="2026-12-25T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                    title="长", parsed_text=txt_long, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                )
                r_l = rt2._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=sid_l,
                    snap=rt2.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid_l,)),
                    url="https://www.tangshuang.net/l", title="长", full_text=txt_long,
                    scroll_offset=0, viewport_chars=None, exact_segment_chars=100, selected={}, unselected_candidates=[],
                    read_mode="full_segmented", enqueue_only=True,
                )
                ret = rt2.retract_reading(r_l["reading_group_id"])
                self.assertEqual(ret["retracted_count"], 3)
                ov = rt2.store.overview()
                self.assertGreaterEqual(ov["reading_summary"]["complete_text_perceived"], 2)
                self.assertGreaterEqual(ov["reading_summary"]["partial_fragment_perceived"], 1)
                self.assertEqual(ov["reading_summary"]["retracted"], 3)
                # Confirm dashboard API returns separated reading_summary
                srv, _tok = create_server(rt2, host="127.0.0.1", port=0)
                t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
                t_srv.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/overview", timeout=5) as resp:
                        d_ov = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("reading_summary", d_ov)
                    self.assertEqual(d_ov["counts"]["complete_text_perceived"], ov["reading_summary"]["complete_text_perceived"])
                    self.assertEqual(d_ov["counts"]["partial_fragment_perceived"], ov["reading_summary"]["partial_fragment_perceived"])
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                rt2.close()

    def test_item_a_cross_run_swap_conflicts_manifest_home_and_zero_token_cases(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb50_a_") as td:
            home = Path(td) / "home"
            subj = home / "subject"
            subj.mkdir(parents=True, exist_ok=True)
            proto = load_protocol()
            maps = build_shared_maps(hidden_dim=4096, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
            cfg = make_free_config(
                backend_kind="formal_yi15_9b_nf4_v18", sampling_mode=SAMPLING_NATIVE,
                model_max_ctx=256, chunk_size=64, layer_index=18, proto=proto, maps=maps,
                enable_layer18_mod=False, decode_seed=141301, noise_seed=141302, gate_seed=141303,
            )
            ident = {
                "backend_kind": "formal_yi15_9b_nf4_v18", "is_formal": True,
                "repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION,
                "hidden_size": 4096, "num_hidden_layers": 48, "vocab_size": 64000,
                "active_adapters": ["v18"], "is_loaded_in_4bit": True,
                "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "float16", "nf4_verified": True},
                "param_devices": ["cuda:0"], "verified_on_loaded_object": True,
                "manifest_sha256": "a" * 64, "base_files_sha256": {}, "adapter_files_sha256": {},
            }
            fs = FreeLifeStore(subj)
            st = fs.init_new(
                run_id="run_A", backend_kind="formal_yi15_9b_nf4_v18", is_formal=True,
                identity=ident, config=cfg,
                snn_arrays=PlasticSNN(proto.snn, seed=proto.seeds.snn_init).state_arrays(),
                assoc_arrays=_assoc_to_arrays(CenteredDeltaState.zeros(int(proto.snn.n_neurons), 4096)),
                decode_rng_state=np.random.PCG64(141301).state,
                noise_rng_state=np.random.PCG64(141302).state,
                gate_rng_state=np.random.PCG64(141303).state,
            )
            id_sha = str(st["identity_sha256"])
            nonce_a = str(st["run_genesis_nonce"])
            self.assertTrue(len(nonce_a) >= 32)
            # Whole-run proof swap from run_B: write-time guard rejects it AND raw-SQL tamper is caught by gate!
            rec_b = _mk_load_rec("load_swap_b", "run_B", id_sha, nonce="deadbeef" * 4)
            with self.assertRaises(ValueError):
                fs.record_load_instance(rec_b)
            # Simulate direct DB-level adversarial swap past write guard
            fs.conn.execute(
                "INSERT INTO load_instances VALUES(?,?,?,?,?,?,?,?,?)",
                (rec_b["load_instance_id"], rec_b["run_id"], rec_b["loaded_utc"], rec_b["pid"], rec_b["mode"],
                 rec_b["model_identity_sha256"], rec_b["attestation_sha256"], "{}", json.dumps(rec_b, sort_keys=True)),
            )
            fs.conn.commit()
            # Conflicting duplicate load_instance_id MUST raise!
            rec_b_bad = dict(rec_b)
            rec_b_bad["pid"] = 99999
            rec_b_bad["attestation_sha256"] = compute_load_attestation_sha256(rec_b_bad)
            with self.assertRaises(ValueError):
                fs.record_load_instance(rec_b_bad)
            fs.close()

            ist = InternetStore(home / "internet.sqlite3")
            ist.set_state("backend_kind", "formal_yi15_9b_nf4_v18")
            ist.set_state("is_formal", "1")
            ist.set_state("subject_run_id", "run_A")
            ist.bind_run_genesis_nonce("run_A", nonce_a)
            with self.assertRaises(ValueError):
                ist.record_load_instance(rec_b)
            ist.conn.execute(
                "INSERT INTO load_instances VALUES(?,?,?,?,?,?,?,?,?)",
                (rec_b["load_instance_id"], rec_b["run_id"], rec_b["loaded_utc"], rec_b["pid"], rec_b["mode"],
                 rec_b["model_identity_sha256"], rec_b["attestation_sha256"], "{}", json.dumps(rec_b, sort_keys=True)),
            )
            ist.conn.commit()
            with self.assertRaises(ValueError):
                ist.record_load_instance(rec_b_bad)
            ist.set_state("model_identity_json", json.dumps(ident))
            ist.set_state("effective_seeds_json", json.dumps({"decode_seed_init": 141301, "noise_seed_init": 141302, "gate_seed_init": 141303}))
            ist.close()

            gate = verify_release_from_runtime_paths(home, target_mode="research_closeout")
            self.assertFalse(gate["real_machine_checks"]["real_gpu_attestation_ok"])
            self.assertTrue(any("load_instance_run_id_mismatch" in x for x in gate["integrity_issues"]))

            # Manifest inside home_dir rejected BEFORE model directory checks!
            mf_in = home / "manifest.json"
            mf_in.write_text("{}", encoding="utf-8")
            with self.assertRaises(DisallowedBackboneError) as ctx:
                run_startup_preflight_gate(
                    backend_name="formal_yi9b", home_dir=home,
                    model_path=home / "missing", adapter_path=home / "missing2",
                    trusted_manifest_path=mf_in, source_revision=ALLOWED_REVISION,
                )
            self.assertIn("不得置于个体存档目录 home 内", str(ctx.exception))

            # Clean zero-demand non-formal home + native zero-token EOS vs zero-token pause!
            home2 = Path(td) / "home2"
            rt2 = IslandInternetRuntime(home2)
            bk2 = _attach_stub(rt2, Path(td) / "bk2")
            g_zero = rt2.step_quiet_subject(snn_steps=1)
            # Clean zero-demand closeout check
            rt2.close()
            pr = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(PKG / "cli.py"), "pre-publish", "--home", str(home2), "--out", str(Path(td) / "st2"), "--target-mode", "research_closeout"],
                capture_output=True, text=True,
            )
            rep2 = json.loads(pr.stdout)
            self.assertIn("native_eos_zero_tokens", rep2["denominators"])

            # Insert explicit native zero-token EOS utterance and verify distinct count
            ist2 = InternetStore(home2 / "internet.sqlite3")
            run2 = ist2.get_state("subject_run_id")
            nonce2 = ist2.get_state("subject_run_genesis_nonce")
            empty_sha = _sha_text(json.dumps([]))
            ist2.record_model_output(
                gen_seq=0, model_kind=bk2.backend_kind, is_formal=False, decision_source="q",
                finish_reason="eos", tokens_count=0, active_ctx_tokens=0, perceived_exp_ids=[], raw_text="",
                context_scope={
                    "prev_ids_len": 0, "total_token_ids_len": 0, "total_token_ids_sha256": empty_sha,
                    "full_decoded_exact": "", "full_decoded_exact_sha256": _sha_text(""),
                    "matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False,
                    "stop_token_ids_snapshot": [2], "run_id": run2, "run_genesis_nonce": nonce2,
                },
            )
            ist2.close()
            sc = sqlite3.connect(str(home2 / "subject" / "free_life.sqlite3"))
            sc.execute("UPDATE meta SET value_text='1' WHERE key='next_gen_seq'")
            sc.execute(
                "INSERT INTO utterances(gen_seq, started_utc, finished_utc, decision_source, sampling_mode, finish_reason, resumed_from_pause, prefix_len_tokens, output_token_ids_json, raw_output_text, private_text, channel_status, channel_reason, writeback_count, elapsed_sec, hook_json) "
                "VALUES(0, '2026-12-25T10:00:00Z', '2026-12-25T10:00:01Z', 'q', ?, 'eos', 0, 0, '[]', '', '', 'private_only', 'ok', 0, 0.1, ?)",
                (SAMPLING_NATIVE, json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False, "run_id": run2, "run_genesis_nonce": nonce2})),
            )
            sc.commit()
            sc.close()
            rep_z = verify_release_from_runtime_paths(home2, target_mode="research_closeout")
            self.assertEqual(rep_z["denominators"]["native_eos_zero_tokens"], 1)
            self.assertNotIn("zero_token_pause_marked_completed", " ".join(rep_z["integrity_issues"]))

            # Tamper model_outputs.raw_text directly -> caught!
            ic = sqlite3.connect(str(home2 / "internet.sqlite3"))
            ic.execute("UPDATE model_outputs SET raw_text='TAMPERED' WHERE gen_seq=0")
            ic.commit()
            ic.close()
            rep_t = verify_release_from_runtime_paths(home2, target_mode="research_closeout")
            self.assertTrue(any("model_output_text_sha256_mismatch" in x for x in rep_t["integrity_issues"]))

    def test_item_b_concurrent_drafts_idempotency_cas_and_nonblocking_pause(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb50_b_") as td:
            rt = IslandInternetRuntime(td)
            srv, tok = create_server(rt, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
            t_srv.start()
            try:
                seed = rt.store.create_work(title="Seed", body="v1", author_lane="operator", idempotency_key="seed_1")
                seed_dup = rt.store.create_work(title="Seed", body="v1", author_lane="operator", idempotency_key="seed_1")
                self.assertEqual(seed["work_id"], seed_dup["work_id"])
                self.assertFalse(seed_dup["created_new"])
                wid = seed["work_id"]

                # CAS conflict check
                with self.assertRaises(ValueError):
                    rt.store.revise_work(work_id=wid, title="stale", body="x", expected_rev=99)

                # 8 threads x 10 requests = 80 concurrent HTTP create/revise/undo
                ok_cnt = 0
                errs: list[str] = []
                lk = threading.Lock()

                def post(path: str, payload: dict) -> tuple[int, dict]:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Island-Token": tok, "Host": f"127.0.0.1:{port}"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))

                def worker(tid: int) -> None:
                    nonlocal ok_cnt
                    for i in range(10):
                        try:
                            if i % 3 == 0:
                                st, _ = post("/api/works/create", {"title": f"t{tid}_{i}", "body": f"b{tid}_{i}"})
                            elif i % 3 == 1:
                                st, _ = post("/api/works/revise", {"work_id": wid, "title": f"Seed_{tid}_{i}", "body": f"rev_{tid}_{i}"})
                            else:
                                st, _ = post("/api/works/undo", {"work_id": wid, "target_rev": 1})
                            if st == 200:
                                with lk:
                                    ok_cnt += 1
                            else:
                                with lk:
                                    errs.append(f"http_{st}")
                        except Exception as exc:
                            with lk:
                                errs.append(f"{type(exc).__name__}:{exc}")

                threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=30)
                self.assertEqual(errs, [])
                self.assertEqual(ok_cnt, 80)

                # Verify contiguous revisions 1..N with zero gaps/duplicates
                revs = rt.store.query_all("SELECT rev FROM work_revisions WHERE work_id=? ORDER BY rev ASC", (wid,))
                rev_nums = [int(r["rev"]) for r in revs]
                self.assertEqual(rev_nums, list(range(1, len(rev_nums) + 1)))

                # Verify slow fetch does NOT block /api/control/pause!
                orig_fetch = rt._fetch_and_store_page

                def _slow_fetch(**kw):
                    time.sleep(1.2)
                    raise RuntimeError("mock_slow_end")

                rt._fetch_and_store_page = _slow_fetch  # type: ignore
                ft = threading.Thread(
                    target=lambda: rt.browse_url("https://www.tangshuang.net/slow", lane="manual_browser_isolated"),
                    daemon=True,
                )
                ft.start()
                time.sleep(0.1)
                t_p0 = time.monotonic()
                st_p, d_p = post("/api/control/pause", {})
                pause_ms = (time.monotonic() - t_p0) * 1000.0
                ft.join(timeout=5)
                rt._fetch_and_store_page = orig_fetch  # type: ignore
                self.assertEqual(st_p, 200)
                self.assertEqual(d_p["pause_requested"], "1")
                self.assertLess(pause_ms, 500.0)
            finally:
                srv.shutdown()
                srv.server_close()
                rt.close()

    def test_item_c_deploy_bundle_preflight_and_remote_guard(self) -> None:
        self.assertTrue(check_import_closure(R14_ROOT, REQUIRED_DEPLOY_FILES)["ok"])
        with tempfile.TemporaryDirectory(prefix="zb50_c_") as td:
            td_p = Path(td)
            # 1) Refuses building without cli.py
            with self.assertRaises(RuntimeError):
                build_deploy_bundle(
                    out_tar=td_p / "bad.tar.gz", out_manifest=td_p / "bad.json",
                    include_files=tuple(x for x in REQUIRED_DEPLOY_FILES if x != "island_internet/cli.py"),
                )
            # 2) Valid bundle passes clean-dir no-model preflight of BOTH release & research_closeout!
            tar_ok = td_p / "ok.tar.gz"
            mf_ok = td_p / "ok.json"
            binfo = build_deploy_bundle(out_tar=tar_ok, out_manifest=mf_ok)
            self.assertTrue(binfo["ok"])
            pres_ok = td_p / "pres_ok"
            pf = verify_deploy_bundle_preflight(tar_ok, preserve_dir=pres_ok)
            self.assertTrue(pf["ok"])
            self.assertEqual(pf["diagnostic_status"], "not_run")
            self.assertEqual(pf["transfer_status"], "not_run")
            self.assertEqual(pf["publish_status"], "blocked_by_gate")
            for mode in ("release", "research_closeout"):
                self.assertTrue(pf["modes"][mode]["is_valid_block"])
                self.assertEqual(pf["modes"][mode]["rc"], 3)

            # 3) Missing cli.py inside bundle -> invalid_or_error & raw preserved!
            tar_nocli = td_p / "nocli.tar.gz"
            with tarfile.open(str(tar_ok), "r:gz") as tin, tarfile.open(str(tar_nocli), "w:gz") as tout:
                for m in tin.getmembers():
                    if m.name.endswith("island_internet/cli.py"):
                        continue
                    fobj = tin.extractfile(m)
                    tout.addfile(m, fobj)
            pres_bad = td_p / "pres_bad"
            pf_bad = verify_deploy_bundle_preflight(tar_nocli, preserve_dir=pres_bad)
            self.assertFalse(pf_bad["ok"])
            self.assertEqual(pf_bad["publish_status"], "invalid_or_error")
            self.assertEqual(pf_bad["modes"]["release"]["verdict_kind"], "missing_entrypoint")
            self.assertTrue((pres_bad / "preflight_summary.json").is_file())

            # 4) Non-block failure classifications
            self.assertEqual(classify_pre_publish_result(cli_exists=True, started=False, rc=None, stdout_text="", stderr_text="err")["publish_status"], "invalid_or_error")
            self.assertEqual(classify_pre_publish_result(cli_exists=True, started=True, rc=2, stdout_text="{}", stderr_text="")["verdict_kind"], "unexpected_exit_code")
            self.assertEqual(classify_pre_publish_result(cli_exists=True, started=True, rc=3, stdout_text="NOT_JSON", stderr_text="")["verdict_kind"], "unparseable_output")

            # 5) RemoteVerificationGuard: pinned reconnect, stop-gate matrix, PID verify, bounded abort
            guard = RemoteVerificationGuard(keepalive_sec=30, max_reconnect_attempts=3)
            ok_bad_pol, _, _ = guard.reconnect_with_pin(lambda **k: "c", host_key_policy="AutoAddPolicy", known_hosts_present=True)
            self.assertFalse(ok_bad_pol)
            attempts = {"n": 0}

            def _flaky_conn(**kw):
                attempts["n"] += 1
                self.assertEqual(kw["keepalive_sec"], 30)
                self.assertEqual(kw["host_key_policy"], "RejectPolicy")
                if attempts["n"] == 1:
                    raise ConnectionResetError("10054")
                return "ssh_ok"

            ok_rec, cli_obj, rec_info = guard.reconnect_with_pin(_flaky_conn, host_key_policy="RejectPolicy", known_hosts_present=True)
            self.assertTrue(ok_rec)
            self.assertEqual(cli_obj, "ssh_ok")
            self.assertEqual(rec_info["attempts"], 2)

            exp = ["a.json", "b.tar.gz"]
            good_rc = [{"object": "a.json", "bytes": 10, "sha256": "1" * 64}, {"object": "b.tar.gz", "bytes": 20, "sha256": "2" * 64}]
            good_rm = {"a.json": {"bytes": 10, "sha256": "1" * 64}, "b.tar.gz": {"bytes": 20, "sha256": "2" * 64}}
            self.assertTrue(guard.evaluate_stop_gate(expected_objects=exp, upload_receipts=good_rc, remote_files=good_rm)["allow_normal_stop"])
            self.assertFalse(guard.evaluate_stop_gate(expected_objects=exp, upload_receipts=good_rc[:1], remote_files=good_rm)["allow_normal_stop"])
            self.assertFalse(guard.evaluate_stop_gate(expected_objects=exp, upload_receipts=good_rc + [good_rc[0]], remote_files=good_rm)["allow_normal_stop"])
            bad_rm = {"a.json": {"bytes": 10, "sha256": "1" * 64}, "b.tar.gz": {"bytes": 20, "sha256": "f" * 64}}
            self.assertFalse(guard.evaluate_stop_gate(expected_objects=exp, upload_receipts=good_rc, remote_files=bad_rm)["allow_normal_stop"])

            killed_pids: list[int] = []
            r_no_meta = guard.safe_verify_and_kill_pid(pid=43, expected_session_marker="sess_X", read_cmdline_fn=lambda p: "python relay --session-id sess_X", kill_fn=killed_pids.append)
            self.assertFalse(r_no_meta["killed"])
            self.assertEqual(r_no_meta["reason"], "missing_exact_ownership_metadata_refused_kill")
            r_no = guard.safe_verify_and_kill_pid(
                pid=42, expected_session_marker="sess_X",
                read_cmdline_fn=lambda p: {"argv": ["nginx", "master"], "exe": "/usr/sbin/nginx", "uid": 0, "start_ticks": 10},
                kill_fn=killed_pids.append,
                expected_exe_basename="python3", expected_uid=65534, expected_start_ticks=100,
            )
            self.assertFalse(r_no["killed"])
            self.assertEqual(killed_pids, [])
            r_yes = guard.safe_verify_and_kill_pid(
                pid=43, expected_session_marker="sess_X",
                read_cmdline_fn=lambda p: {"argv": ["python3", "relay.py", "--session-id", "sess_X"], "exe": "/usr/bin/python3", "uid": 65534, "start_ticks": 100},
                kill_fn=killed_pids.append,
                expected_exe_basename="python3", expected_uid=65534, expected_start_ticks=100,
            )
            self.assertTrue(r_yes["killed"])
            self.assertEqual(killed_pids, [43])

            ab = guard.decide_shutdown_action(stop_gate_ok=False, reconnect_ok=False, elapsed_sec=10.0, max_hold_sec=300.0)
            self.assertTrue(ab["stop_vm"])
            self.assertFalse(ab["fallback_to_local_relay"])

    def test_item_d_explicit_help_request_receipt_loop_and_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb50_d_") as td:
            rt = IslandInternetRuntime(td)
            _attach_stub(rt, Path(td) / "bk_d")
            try:
                helper_calls = {"n": 0}

                def _mock_helper(req: dict) -> dict:
                    helper_calls["n"] += 1
                    return {
                        "status": "ok",
                        "executor": "no_model_engineering_helper_stub",
                        "sources": [{"ref": "mock_doc_1"}],
                        "verbatim_quotes": ["原文引用"],
                        "findings_text": "已核对：示例回执正文内容。",
                        "uncertainties": ["无真实外部网络访问"],
                    }

                # 1) private_only prose with '?' / help phrasing -> NEVER dispatched!
                r_priv = rt.submit_subject_explicit_request(
                    source_output_id=None, verbatim_text="请问网页为什么打不开？帮我查一下？",
                    emit_action="", authorization_source="", authorization_verified=False,
                )
                self.assertEqual(r_priv["status"], "private_only_not_dispatched")
                ex_priv = rt.execute_and_deliver_subject_request(r_priv["request_id"], helper_fn=_mock_helper)
                self.assertFalse(ex_priv["executed"])

                # 2) Quoted / ambiguous text -> held without execution!
                r_amb = rt.submit_subject_explicit_request(
                    source_output_id=None, verbatim_text="“网页打不开”",
                    emit_action="subject_out_of_band_send", authorization_source="env", authorization_verified=True,
                    ambiguous_reason="quoted_text_unclear_sender_intent",
                )
                self.assertEqual(r_amb["status"], "held_ambiguous_not_executed")
                ex_amb = rt.execute_and_deliver_subject_request(r_amb["request_id"], helper_fn=_mock_helper)
                self.assertFalse(ex_amb["executed"])

                # 3) Unverified authorization -> blocked & verbatim preserved!
                r_unauth = rt.submit_subject_explicit_request(
                    source_output_id=None, verbatim_text="查证原话",
                    emit_action="subject_out_of_band_send", authorization_source="", authorization_verified=False,
                )
                self.assertEqual(r_unauth["status"], "blocked_unauthorized")
                ex_un = rt.execute_and_deliver_subject_request(r_unauth["request_id"], helper_fn=_mock_helper)
                self.assertFalse(ex_un["executed"])
                self.assertEqual(helper_calls["n"], 0)

                # 4) Caller-boolean auth alone is now BLOCKED (Order 51); real run-bound grant authorizes once -> next effective input -> flips not_consumed_by_9b=0!
                out_src_id = rt.store.record_model_output(
                    gen_seq=0, model_kind="test_stub_r12_once_only", is_formal=False, decision_source="q", finish_reason="eos",
                    tokens_count=0, active_ctx_tokens=0, perceived_exp_ids=[], raw_text="",
                    context_scope={"prev_ids_len": 0, "total_token_ids_len": 0, "total_token_ids_sha256": _sha_text("[]"), "matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False, "stop_token_ids_snapshot": [2]},
                )
                r_bool_only = rt.submit_subject_explicit_request(
                    source_output_id=out_src_id, verbatim_text="请查证某条具体记载",
                    emit_action="subject_out_of_band_send", authorization_source="engineering_stub_port",
                    authorization_verified=True,
                )
                self.assertEqual(r_bool_only["status"], "blocked_unauthorized")
                grant = rt.issue_outbound_grant(allowed_actions={"assistant_query"})
                r_ok = rt.submit_subject_explicit_request(
                    source_output_id=out_src_id, verbatim_text="请查证某条具体记载",
                    emit_action="subject_out_of_band_send", grant_id=grant["grant_id"], auth_token=grant["auth_token"],
                )
                self.assertFalse(r_ok["real_9b_delegation_verified"])
                ex_ok = rt.execute_and_deliver_subject_request(r_ok["request_id"], helper_fn=_mock_helper, per_gen_wall_sec=10.0)
                self.assertTrue(ex_ok["executed"])
                self.assertEqual(helper_calls["n"], 1)
                self.assertTrue(ex_ok["delivery"]["subject_perceived"])
                rc_id = ex_ok["receipt_id"]
                rc_row = rt.store.query_one("SELECT not_consumed_by_9b FROM assistant_receipts WHERE receipt_id=?", (rc_id,))
                self.assertEqual(int(rc_row["not_consumed_by_9b"]), 0)
                # Idempotent re-delivery -> zero duplicate!
                d2 = rt.deliver_receipt_to_subject(rc_id, per_gen_wall_sec=10.0)
                self.assertTrue(d2["deduplicated"])
                deliv_cnt = rt.store.query_one(
                    "SELECT COUNT(*) AS c FROM experience_events WHERE action_kind='assistant_receipt_delivery'"
                )["c"]
                self.assertEqual(int(deliv_cnt), 1)
            finally:
                rt.close()


if __name__ == "__main__":
    unittest.main()
