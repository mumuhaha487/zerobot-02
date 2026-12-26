"""Order 52 (r16) end-to-end continuity, local bridge, auth separation & gate regression suite.

Strictly offline, no-model engineering verification (`no_model_engineering_test`) + temporary loopback
`127.0.0.1:0` HTTP endpoints only. Drives real production entrypoints (`run_web14_yi9b.run_phase`,
`cli.main`, `server.create_server`, `deploy_control.orchestrate_remote_diagnostic_session`,
`release_gate_r6.verify_release_from_runtime_paths`) without manual step-patching.
"""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest import mock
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

_inet_cli_spec = importlib.util.spec_from_file_location("island_internet_cli_r16", PKG / "cli.py")
assert _inet_cli_spec is not None and _inet_cli_spec.loader is not None
inet_cli = importlib.util.module_from_spec(_inet_cli_spec)
_inet_cli_spec.loader.exec_module(inet_cli)  # type: ignore

import run_web14_yi9b  # type: ignore
from _r12_once_only_dual_proc_worker import _OnceOnlyComputeBackend, _attach as _attach_r12  # type: ignore
from deploy_control import (  # type: ignore
    REQUIRED_DEPLOY_FILES,
    RemoteVerificationGuard,
    build_deploy_bundle,
    check_import_closure,
    orchestrate_remote_diagnostic_session,
)
from free_engine import FreeLifeStore, SAMPLING_NATIVE, _assoc_to_arrays, make_free_config  # type: ignore
from independent_baseline_yi9b_v18 import BASELINE_ID, BASELINE_SHA256  # type: ignore
from internet_store import InternetStore  # type: ignore
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from release_gate_r6 import verify_release_from_runtime_paths  # type: ignore
from runtime import MISSING_HOP_BASE9B_NOTE, IslandInternetRuntime  # type: ignore
from scene_memory import CenteredDeltaState  # type: ignore
from server import create_server  # type: ignore
from yi9b_guard import (  # type: ignore
    ALLOWED_REPO_ID,
    ALLOWED_REVISION,
    LOAD_ATTESTATION_SCHEMA_LEGACY_V1,
    compute_invariant_runtime_proof_sha256,
    compute_load_attestation_sha256,
)


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class _PosAwareMockModel:
    """Position-consistent mock LM (uses `prev + i` like real KV-cached RoPE models)."""

    def __init__(self, layers, hidden_size: int, chunk_log: list[list[int]], on_chunk_cb=None) -> None:
        self.layers = layers
        self.hidden_size = hidden_size
        self.chunk_log = chunk_log
        self.on_chunk_cb = on_chunk_cb
        self.calls = 0

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        import torch

        seq = int(input_ids.shape[1])
        ids = [int(x) for x in input_ids[0].tolist()]
        self.chunk_log.append(ids)
        self.calls += 1
        if self.on_chunk_cb is not None:
            self.on_chunk_cb(self.calls, ids)
        prev = 0 if past_key_values is None else int(past_key_values["len"])
        h = torch.zeros((1, seq, self.hidden_size), dtype=torch.float32)
        for i, tok in enumerate(ids):
            h[0, i, :] = 0.15 + 0.01 * ((tok + prev + i) % 13)
        self.layers[0](h)
        logits = torch.zeros((1, seq, 32), dtype=torch.float32)
        logits[0, -1, 2] = 10.0

        class _Out:
            pass

        o = _Out()
        o.past_key_values = {"len": prev + seq}
        o.logits = logits
        return o


class _Order52StubBackend(_OnceOnlyComputeBackend):
    num_layers = 48
    max_ctx = 128

    def __init__(self, cache_dir: Path, hidden_size: int, on_chunk_cb=None) -> None:
        super().__init__(cache_dir, hidden_size, on_chunk_cb=on_chunk_cb)
        self.model = _PosAwareMockModel(self.layers, hidden_size, self.chunk_log, on_chunk_cb=on_chunk_cb)

    def cuda_telemetry(self) -> dict:
        return {"allocated_mb": 0.0, "max_allocated_mb": 0.0}

    def create_load_instance_record(self, **kw) -> dict:
        return {
            "load_instance_id": f"stub52_{kw['mode']}_{id(self)}",
            "run_id": kw["run_id"],
            "run_genesis_nonce": kw.get("run_genesis_nonce", ""),
            "loaded_utc": "2026-12-26T00:00:00Z",
            "pid": 1,
            "mode": kw["mode"],
            "model_identity_sha256": kw["model_identity_sha256"],
            "attestation_sha256": "0" * 64,
            "transient_telemetry": {},
        }


def _seed_nonzero_assoc(rt: IslandInternetRuntime) -> None:
    """Seed deterministic nonzero `m_mat` / `nbar` so Layer-18 modulation actually triggers once."""
    assert rt._runner is not None
    rng = np.random.default_rng(52001)
    n_neu = int(rt._runner.assoc.m_mat.shape[0])
    hdim = int(rt._runner.assoc.m_mat.shape[1])
    rt._runner.assoc.m_mat = rng.normal(0.0, 0.25, size=(n_neu, hdim)).astype(np.float64)
    rt._runner.assoc.h_mu = rng.normal(0.0, 0.1, size=(hdim,)).astype(np.float64)
    rt._runner.assoc.nbar = 1.5
    rt._runner.assoc.episodes_written = 1
    rt._runner.snn.last_spikes = np.zeros(n_neu, dtype=np.bool_)
    rt._runner.snn.last_spikes[0] = True
    rt._runner.snn.last_spikes[3] = True
    rt._runner.snn.r_trace = np.zeros(n_neu, dtype=np.float64)
    rt._runner.snn.r_trace[0] = 1.0
    rt._runner.snn.r_trace[3] = 0.5
    rt._runner._checkpoint()


class TestOrder52Continuity(unittest.TestCase):
    def test_item1_batch_plan_no_dropped_articles_and_manifest_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb52_bp_") as td:
            td_p = Path(td)
            payload_dir = td_p / "payload"
            raw_dir = payload_dir / "raw_files"
            raw_dir.mkdir(parents=True)
            out_dir = td_p / "out"
            out_dir.mkdir(parents=True)

            d1 = ("<html><head><title>篇一</title></head><body><p>" + ("春夏秋冬风雨雷电" * 16) + "</p></body></html>").encode("utf-8")
            d2 = ("<html><head><title>篇二</title></head><body><p>" + ("东西南北山川湖海" * 14) + "</p></body></html>").encode("utf-8")
            d3 = ("<html><head><title>篇三</title></head><body><p>" + ("梅兰竹菊松柏梧桐" * 12) + "</p></body></html>").encode("utf-8")
            (raw_dir / "d1.html").write_bytes(d1)
            (raw_dir / "d2.html").write_bytes(d2)
            (raw_dir / "d3.html").write_bytes(d3)
            mf = {
                "historical_rss_raw": [],
                "replay_items": [
                    {"source_id": "s", "url": "https://www.tangshuang.net/a1", "raw_file": "d1.html", "raw_sha256": _sha_bytes(d1), "fetched_utc": "2020-01-01T00:00:00Z", "role": "replay", "action_kind": "revisit"},
                    {"source_id": "s", "url": "https://www.tangshuang.net/a2", "raw_file": "d2.html", "raw_sha256": _sha_bytes(d2), "fetched_utc": "2020-01-02T00:00:00Z", "role": "replay", "action_kind": "revisit"},
                ],
                "fresh_feeds": [],
                "fresh_articles": [
                    {"source_id": "s", "url": "https://www.tangshuang.net/a3", "raw_file": "d3.html", "raw_sha256": _sha_bytes(d3), "fetched_utc": "2020-01-03T00:00:00Z", "role": "fresh_public_web", "action_kind": "fresh_public_encounter"},
                ],
            }
            (payload_dir / "payload_manifest.json").write_text(json.dumps(mf, ensure_ascii=False), encoding="utf-8")
            proto = load_protocol()
            hdim = max(64, int(proto.snn.n_input_features))

            def _make_stub(**_kw):
                return _Order52StubBackend(out_dir / "_hf_cache", hdim)

            def _stub_attach(self_rt, backend, **_kw):
                return _attach_r12(self_rt, backend, chunk_size=16)

            # Pause right after article 1 completes in phase1 -> article 2 MUST stay `unpresented` (NOT in experience_events!)
            orig_feed = run_web14_yi9b._feed_item_to_subject
            fed_cnt = {"n": 0}

            def _pause_after_first(rt, item, rdir, **kw):
                res = orig_feed(rt, item, rdir, **kw)
                fed_cnt["n"] += 1
                if fed_cnt["n"] == 1:
                    rt.request_pause()
                return res

            args_p1 = argparse.Namespace(
                phase="phase1", backend="formal_yi9b", model_dir="x", adapter_dir="y", trusted_manifest="z",
                source_revision=ALLOWED_REVISION, payload_dir=str(payload_dir), out_dir=str(out_dir),
                device="cuda:0", per_gen_wall_sec=15.0, quiet_steps=0, read_mode="full_segmented",
                viewport_chars=40, assistant_bridge="local_isolated_readonly", relay_receipt=None, search_query=None,
            )
            with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": {}}), \
                 mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_make_stub), \
                 mock.patch.object(IslandInternetRuntime, "attach_subject", new=_stub_attach), \
                 mock.patch.object(run_web14_yi9b, "_feed_item_to_subject", side_effect=_pause_after_first):
                rc1 = run_web14_yi9b.run_phase(args_p1)
                self.assertEqual(rc1, 0)

            s1 = json.loads((out_dir / "summary_phase1.json").read_text(encoding="utf-8"))
            self.assertEqual(s1["assistant_bridge"], "local_isolated_readonly")
            self.assertTrue(s1["finite_batch_ended_with_pending"])
            self.assertEqual(s1["remaining_unpresented_count"], 1)
            self.assertEqual(s1["batch_plan"]["unpresented_count"], 2)  # phase1 a2 + phase2 a3
            self.assertNotEqual(s1["overview"]["state"]["status"], "idle")

            # Article 2 must NOT appear in `experience_events` yet!
            ic = sqlite3.connect(str(out_dir / "home" / "internet.sqlite3"))
            urls_p1 = {r[0] for r in ic.execute("SELECT DISTINCT url FROM experience_events").fetchall()}
            ic.close()
            self.assertEqual(urls_p1, {"https://www.tangshuang.net/a1"})

            # User pause persisted across restart blocks phase2 before loading any model!
            args_p2 = argparse.Namespace(**{**vars(args_p1), "phase": "phase2", "quiet_steps": 1})
            with mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=AssertionError("should_not_load")):
                self.assertEqual(run_web14_yi9b.run_phase(args_p2), 2)

            # Clear pause, tamper manifest -> phase2 MUST refuse silent batch mismatch!
            self.assertEqual(inet_cli.main(["resume", "--home", str(out_dir / "home")]), 0)
            bad_mf = dict(mf)
            bad_mf["fresh_articles"] = []
            bad_payload = td_p / "payload_bad"
            (bad_payload / "raw_files").mkdir(parents=True)
            for fn in ("d1.html", "d2.html"):
                (bad_payload / "raw_files" / fn).write_bytes((raw_dir / fn).read_bytes())
            (bad_payload / "payload_manifest.json").write_text(json.dumps(bad_mf, ensure_ascii=False), encoding="utf-8")
            args_p2_bad = argparse.Namespace(**{**vars(args_p2), "payload_dir": str(bad_payload)})
            with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": {}}), \
                 mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_make_stub), \
                 mock.patch.object(IslandInternetRuntime, "attach_subject", new=_stub_attach):
                with self.assertRaises(RuntimeError) as ctx_mm:
                    run_web14_yi9b.run_phase(args_p2_bad)
                self.assertIn("batch_manifest_mismatch", str(ctx_mm.exception))

            # Resume phase2 with original manifest -> MUST finish a2 (`phase1`) strictly BEFORE a3 (`phase2`)!
            with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": {}}), \
                 mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=_make_stub), \
                 mock.patch.object(IslandInternetRuntime, "attach_subject", new=_stub_attach):
                rc2 = run_web14_yi9b.run_phase(args_p2)
                self.assertEqual(rc2, 0)

            s2 = json.loads((out_dir / "summary_phase2.json").read_text(encoding="utf-8"))
            self.assertFalse(s2["finite_batch_ended_with_pending"])
            self.assertEqual(s2["remaining_unpresented_count"], 0)
            self.assertEqual(s2["overview"]["state"]["status"], "idle")
            self.assertEqual([e["url"] for e in s2["events"]], ["https://www.tangshuang.net/a2", "https://www.tangshuang.net/a3"])
            self.assertEqual(s2["events"][1]["acquisition_kind"], "local_pre_fetched_snapshot")
            self.assertEqual(s2["events"][1]["presentation_origin"], "program_snapshot_feed")

            ic2 = sqlite3.connect(str(out_dir / "home" / "internet.sqlite3"))
            order_urls = [r[0] for r in ic2.execute("SELECT url FROM experience_events WHERE action_kind IN ('revisit','program_snapshot_presentation') ORDER BY exp_id").fetchall()]
            ic2.close()
            self.assertEqual(order_urls, ["https://www.tangshuang.net/a1", "https://www.tangshuang.net/a2", "https://www.tangshuang.net/a3"])

    def test_item1_single_wrap_mod_writeback_gate_rng_equiv_rollover_gap_and_ui(self) -> None:
        proto = load_protocol()
        hdim = max(64, int(proto.snn.n_input_features))
        title = "等同性验证篇"
        body = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥" * 4  # 88 chars

        def _setup_home(home: Path, bk_dir: Path, *, max_ctx: int = 256):
            rt = IslandInternetRuntime(home)
            bk = _Order52StubBackend(bk_dir, hdim)
            bk.model_max_ctx = max_ctx
            bk.max_ctx = max_ctx
            _attach_r12(rt, bk, chunk_size=16)
            rt._runner._model_max_ctx = max_ctx
            _seed_nonzero_assoc(rt)
            sid = rt.store.record_snapshot(
                source_id="s", requested_url="https://www.tangshuang.net/eq", final_url="https://www.tangshuang.net/eq",
                http_status=200, content_type="text/html", raw_sha256=_sha_text(body), raw_bytes_len=len(body.encode("utf-8")),
                fetched_utc="2026-12-25T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                title=title, parsed_text=body, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
            )
            snap = rt.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid,))
            return rt, bk, sid, snap

        def _snap_state(rt: IslandInternetRuntime) -> dict:
            r = rt._runner
            assert r is not None
            mods = rt._free_store.conn.execute("SELECT abs_pos, layer_index, nbar, v_read_blob FROM modulation_events ORDER BY mod_id").fetchall()
            return {
                "ctx_ids": list(r.active_context_ids),
                "w_rec": r.snn.w_rec.copy(),
                "m_mat": r.assoc.m_mat.copy(),
                "h_mu": r.assoc.h_mu.copy(),
                "nbar": float(r.assoc.nbar),
                "ep_w": int(r.assoc.episodes_written),
                "mods": [(int(m["abs_pos"]), int(m["layer_index"]), float(m["nbar"]), np.frombuffer(m["v_read_blob"], dtype=np.float64).copy()) for m in mods],
                "decode_rng": r.decode_rng.bit_generator.state,
                "noise_rng": r.noise_rng.bit_generator.state,
                "gate_rng": r.gate_rng.bit_generator.state,
            }

        with tempfile.TemporaryDirectory(prefix="zb52_eq_") as td:
            td_p = Path(td)
            # Branch 1: single uninterrupted logical event perception
            rt1, _bk1, _s1, _sn1 = _setup_home(td_p / "b1", td_p / "bk1")
            try:
                p1 = rt1._runner.perceive_external_text(f"来源：{title}\n{body}", label="program_snapshot_presentation", event_id="eq_1")
                g1 = rt1._runner.decide_opportunity(spikes=int(p1["spikes"]), is_post_event=True)
                st1 = _snap_state(rt1)
            finally:
                rt1.close()

            # Branch 2: full_segmented uninterrupted
            rt2, _bk2, s2, sn2 = _setup_home(td_p / "b2", td_p / "bk2")
            try:
                r2 = rt2._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=s2, snap=sn2,
                    url=sn2["final_url"], title=title, full_text=body, scroll_offset=0, viewport_chars=None,
                    exact_segment_chars=30, selected={}, unselected_candidates=[], read_mode="full_segmented",
                )
                self.assertEqual(r2["segment_count"], 3)
                qd2 = rt2.drain_pending_subject_queue(per_gen_wall_sec=10.0)
                self.assertEqual(len(qd2["consumed_exp_ids"]), 2)
                g2 = qd2["opportunities"][-1]["gate"]
                st2 = _snap_state(rt2)
                # Confirm header `"来源："` appears ONLY on segment 0 (never repeated on seg 1/2!)
                q_texts = [r["perception_text"] for r in rt2.store.query_all("SELECT perception_text FROM pending_subject_queue WHERE action_kind='reading_continuation_segment' ORDER BY queue_id")]
                self.assertTrue(all(not qt.startswith("来源：") for qt in q_texts))
            finally:
                rt2.close()

            # Branch 3: full_segmented paused right after seg 0 -> closed -> reopened -> resumed!
            rt3, _bk3, s3, sn3 = _setup_home(td_p / "b3", td_p / "bk3")
            try:
                r3 = rt3._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=s3, snap=sn3,
                    url=sn3["final_url"], title=title, full_text=body, scroll_offset=0, viewport_chars=None,
                    exact_segment_chars=30, selected={}, unselected_candidates=[], read_mode="full_segmented",
                )
                self.assertEqual(r3["segment_count"], 3)
                rt3.request_pause()
            finally:
                rt3.close()
            rt3b = IslandInternetRuntime(td_p / "b3")
            bk3b = _Order52StubBackend(td_p / "bk3", hdim)
            bk3b.model_max_ctx = 256
            bk3b.max_ctx = 256
            _attach_r12(rt3b, bk3b, chunk_size=16)
            rt3b._runner._model_max_ctx = 256
            try:
                rt3b.clear_pause()
                qd3 = rt3b.drain_pending_subject_queue(per_gen_wall_sec=10.0)
                g3 = qd3["opportunities"][-1]["gate"]
                st3 = _snap_state(rt3b)
            finally:
                rt3b.close()

            # Assert EXACT bit-for-bit logical-event equivalence across all 3 branches (with nonzero Layer-18 mod)!
            self.assertEqual(len(st1["mods"]), 1, "baseline_1shot_must_apply_mod")
            self.assertGreater(float(np.linalg.norm(st1["mods"][0][3])), 1e-6)
            for label, st, gt in (("seg_uninterrupted", st2, g2), ("seg_pause_reopen", st3, g3)):
                self.assertEqual(st["ctx_ids"], st1["ctx_ids"], label)
                self.assertEqual(len(st["mods"]), 1, label)
                self.assertEqual(len(st1["mods"]), 1, label)
                self.assertEqual(st["mods"][0][:3], st1["mods"][0][:3], label)
                self.assertTrue(np.allclose(st["mods"][0][3], st1["mods"][0][3], atol=1e-12, rtol=0), label)
                self.assertTrue(np.allclose(st["w_rec"], st1["w_rec"], atol=1e-12, rtol=0), label)
                self.assertTrue(np.allclose(st["m_mat"], st1["m_mat"], atol=1e-12, rtol=0), label)
                self.assertTrue(np.allclose(st["h_mu"], st1["h_mu"], atol=1e-12, rtol=0), label)
                self.assertAlmostEqual(st["nbar"], st1["nbar"], places=12, msg=label)
                self.assertEqual(st["ep_w"], st1["ep_w"], label)
                self.assertEqual(gt["spike_activity"], g1["spike_activity"], label)
                self.assertEqual(gt["p_opp"], g1["p_opp"], label)
                self.assertEqual(gt["u_draw"], g1["u_draw"], label)
                self.assertEqual(st["decode_rng"], st1["decode_rng"], label)
                self.assertEqual(st["noise_rng"], st1["noise_rng"], label)
                self.assertEqual(st["gate_rng"], st1["gate_rng"], label)

            # Cross-window rollover honesty check (`max_ctx=24`, text > 24 tokens -> lossy flagged!)
            rt_ro, _bk_ro, s_ro, sn_ro = _setup_home(td_p / "ro", td_p / "bk_ro", max_ctx=24)
            try:
                rt_ro._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=s_ro, snap=sn_ro,
                    url=sn_ro["final_url"], title=title, full_text=body, scroll_offset=0, viewport_chars=None,
                    exact_segment_chars=30, selected={}, unselected_candidates=[], read_mode="full_segmented",
                )
                rt_ro.drain_pending_subject_queue(per_gen_wall_sec=10.0)
                self.assertGreater(rt_ro._runner.total_context_rollovers, 0)
                tl_ro = rt_ro._free_store.conn.execute("SELECT detail_json FROM timeline WHERE event_kind='perception' ORDER BY seq DESC LIMIT 1").fetchone()
                det_ro = json.loads(tl_ro["detail_json"])
                self.assertFalse(det_ro["lossless_in_active_ctx"])
            finally:
                rt_ro.close()

            # fragment_browse gap-fill preserves TRUE `total_chars == 200` and trailing unseen `[150, 200)`!
            rt_fg, bk_fg, _s_fg, _sn_fg = _setup_home(td_p / "fg", td_p / "bk_fg")
            try:
                doc200 = "".join(chr(0x4E00 + (i % 40)) for i in range(200))
                sid200 = rt_fg.store.record_snapshot(
                    source_id="s", requested_url="https://www.tangshuang.net/d200", final_url="https://www.tangshuang.net/d200",
                    http_status=200, content_type="text/html", raw_sha256=_sha_text(doc200), raw_bytes_len=600,
                    fetched_utc="2026-12-25T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                    title="缺口二百", parsed_text=doc200, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                )
                sn200 = rt_fg.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid200,))
                e0 = rt_fg._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=sid200, snap=sn200,
                    url=sn200["final_url"], title=sn200["title"], full_text=doc200, scroll_offset=0, viewport_chars=None,
                    exact_segment_chars=50, selected={}, unselected_candidates=[], read_mode="fragment_browse",
                )
                rt_fg._record_and_optionally_perceive(
                    lane="subject", action_kind="revisit_reading", snap_id=sid200, snap=sn200,
                    url=sn200["final_url"], title=sn200["title"], full_text=doc200, scroll_offset=100, viewport_chars=None,
                    exact_segment_chars=50, selected={}, unselected_candidates=[], read_mode="fragment_browse",
                    reading_group_id=e0["reading_group_id"],
                )
                cf = rt_fg.continue_reading(e0["exp_id"], read_mode="fragment_browse", segment_chars=50)
                self.assertEqual(cf["presented_interval"], [50, 100])
                self.assertEqual(cf["viewport"]["total_chars"], 200)
                self.assertEqual(cf["unseen_intervals"], [[150, 200]])
                self.assertEqual(cf["next_cursor_char"], 150)

                # Partial retraction renders `部分已感知·余段已撤回` in UI HTML & `/api/experiences`!
                pause_once = {"done": False}
                orig_cb = bk_fg.model.on_chunk_cb

                def _mid_p(_ci, _ids):
                    if not pause_once["done"]:
                        pause_once["done"] = True
                        rt_fg.request_pause()

                bk_fg.model.on_chunk_cb = _mid_p
                rt_fg._runner._chunk_size = 4
                txt_p = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                sid_p = rt_fg.store.record_snapshot(
                    source_id="s", requested_url="https://www.tangshuang.net/pr52", final_url="https://www.tangshuang.net/pr52",
                    http_status=200, content_type="text/html", raw_sha256=_sha_text(txt_p), raw_bytes_len=26,
                    fetched_utc="2026-12-25T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                    title="撤回展示", parsed_text=txt_p, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                )
                sn_p = rt_fg.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid_p,))
                ep = rt_fg._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=sid_p, snap=sn_p,
                    url=sn_p["final_url"], title=sn_p["title"], full_text=txt_p, scroll_offset=0, viewport_chars=None,
                    exact_segment_chars=26, selected={}, unselected_candidates=[], read_mode="fragment_browse",
                )
                bk_fg.model.on_chunk_cb = orig_cb
                self.assertTrue(ep.get("partial_pending"))
                rt_fg.retract_reading(ep["exp_id"], reason="stop_tail")
                rt_fg.clear_pause()
                srv, _tok = create_server(rt_fg, host="127.0.0.1", port=0)
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    base = f"http://127.0.0.1:{srv.server_address[1]}"
                    with urllib.request.urlopen(f"{base}/api/experiences", timeout=5) as r_ex:
                        d_ex = json.loads(r_ex.read().decode("utf-8"))
                    hit = [x for x in d_ex["items"] if x["exp_id"] == ep["exp_id"]][0]
                    self.assertEqual(hit["reading_status"], "partial_perceived_remainder_retracted")
                    self.assertGreater(int(hit["preserved_consumed_tokens"]), 0)
                    with urllib.request.urlopen(f"{base}/", timeout=5) as r_h:
                        html = r_h.read().decode("utf-8")
                    self.assertIn("partial_perceived_remainder_retracted: '部分已感知·余段已撤回'", html)
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                rt_fg.close()

    def test_item2_local_bridge_cli_exceptions_premount_and_reading_audit_only(self) -> None:
        class _LoopHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/ok":
                    b = "唐霜示例快照：网页可访问，存在一条评论说明已修复。".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                elif self.path == "/missing":
                    b = b"not found"
                    self.send_response(404)
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                elif self.path == "/reset":
                    # Abrupt transport close simulating uncertain network failure!
                    self.connection.close()
                else:
                    self.send_response(400)
                    self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _LoopHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory(prefix="zb52_br_") as td:
                td_p = Path(td)
                home = td_p / "home"
                # 1) Real CLI assistant-bridge-run: ok / 404 failed / transport outcome_unknown / external rejected / snapshot ok
                rc_ok = inet_cli.main([
                    "assistant-bridge-run", "--home", str(home),
                    "--verbatim-text", "请只读核对本地回环示例页",
                    "--bridge-mode", "loopback_http_get", "--url", f"http://127.0.0.1:{port}/ok",
                    "--task-label", "diag_ok",
                ])
                self.assertEqual(rc_ok, 0)
                rc_404 = inet_cli.main([
                    "assistant-bridge-run", "--home", str(home),
                    "--verbatim-text", "请只读核对缺失页",
                    "--bridge-mode", "loopback_http_get", "--url", f"http://127.0.0.1:{port}/missing",
                    "--task-label", "diag_404",
                ])
                self.assertEqual(rc_404, 2)
                rc_rst = inet_cli.main([
                    "assistant-bridge-run", "--home", str(home),
                    "--verbatim-text", "请只读核对中断页",
                    "--bridge-mode", "loopback_http_get", "--url", f"http://127.0.0.1:{port}/reset",
                    "--task-label", "diag_rst",
                ])
                self.assertEqual(rc_rst, 2)
                rc_ext = inet_cli.main([
                    "assistant-bridge-run", "--home", str(home),
                    "--verbatim-text", "拒绝外网请求",
                    "--bridge-mode", "loopback_http_get", "--url", "https://example.com/",
                    "--task-label", "diag_ext",
                ])
                self.assertEqual(rc_ext, 2)

                rt = IslandInternetRuntime(home)
                try:
                    rt.store.record_snapshot(
                        source_id="s", requested_url="https://www.tangshuang.net/arch", final_url="https://www.tangshuang.net/arch",
                        http_status=200, content_type="text/html", raw_sha256=_sha_text("归档关键词样例"), raw_bytes_len=21,
                        fetched_utc="2026-12-25T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                        title="归档页", parsed_text="归档关键词样例正文", links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                    )
                    # Verify isolated manual runs NEVER entered experience_events or subject_explicit_channel!
                    self.assertEqual(rt.store.overview()["counts"]["experience_events"], 0)
                    reqs = {r["source_event_ref"]: r for r in rt.store.query_all("SELECT source_event_ref, origin, status FROM explicit_requests")}
                    self.assertEqual(reqs["manual_cli:diag_ok"]["origin"], "research_team_manual_relay")
                    self.assertEqual(reqs["manual_cli:diag_ok"]["status"], "completed")
                    self.assertEqual(reqs["manual_cli:diag_404"]["status"], "failed")
                    self.assertEqual(reqs["manual_cli:diag_rst"]["status"], "outcome_unknown")
                    self.assertEqual(reqs["manual_cli:diag_ext"]["status"], "failed")
                    rcs = rt.store.query_all("SELECT status, not_consumed_by_9b, delivery_policy, raw_roundtrip_json FROM assistant_receipts")
                    self.assertTrue(all(int(x["not_consumed_by_9b"]) == 1 and x["delivery_policy"] == "audit_only" for x in rcs))
                    self.assertTrue(all(bool(json.loads(x["raw_roundtrip_json"])) for x in rcs))
                finally:
                    rt.close()

                rc_snap = inet_cli.main([
                    "assistant-bridge-run", "--home", str(home),
                    "--verbatim-text", "归档关键词",
                    "--bridge-mode", "offline_snapshot_search", "--query", "归档关键词",
                    "--task-label", "diag_snap",
                ])
                self.assertEqual(rc_snap, 0)

                # 2) cli.py run-live mounts LocalIsolatedReadonlyBridge via --assistant-bridge!
                h_rl = td_p / "home_rl"
                proto = load_protocol()
                hdim = max(64, int(proto.snn.n_input_features))
                mounted_names: list[str] = []
                orig_mount = IslandInternetRuntime.mount_helper_executor

                def _spy_mount(self_rt, helper_fn):
                    mounted_names.append(getattr(helper_fn, "executor_name", type(helper_fn).__name__))
                    return orig_mount(self_rt, helper_fn)

                with mock.patch.object(inet_cli, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": {}}), \
                     mock.patch.object(inet_cli, "FormalYi9BInternetAdapter", side_effect=lambda **_kw: _Order52StubBackend(td_p / "bk_rl", hdim)), \
                     mock.patch.object(IslandInternetRuntime, "attach_subject", new=lambda s_rt, bk, **_k: _attach_r12(s_rt, bk, chunk_size=16)), \
                     mock.patch.object(IslandInternetRuntime, "refresh_sources", return_value={"sources": [], "candidate_count": 0}), \
                     mock.patch.object(IslandInternetRuntime, "mount_helper_executor", new=_spy_mount):
                    rc_rl = inet_cli.main([
                        "run-live", "--home", str(h_rl), "--model-path", "x", "--adapter-path", "y",
                        "--trusted-manifest", "z", "--source-revision", ALLOWED_REVISION,
                        "--encounters", "0", "--quiet-steps", "0", "--assistant-bridge", "local_isolated_readonly",
                    ])
                    self.assertEqual(rc_rl, 0)
                self.assertEqual(mounted_names, ["local_isolated_readonly_bridge_v1"])

                # 3) Helper exceptions (`ValueError` -> failed, `RuntimeError` -> outcome_unknown), pre-mount receipt & reading audit_only!
                h_ex = td_p / "home_ex"
                rt2 = IslandInternetRuntime(h_ex)
                bk2 = _Order52StubBackend(td_p / "bk_ex", hdim)
                _attach_r12(rt2, bk2, chunk_size=16)
                try:
                    out_id = rt2.store.record_model_output(
                        gen_seq=0, model_kind=bk2.backend_kind, is_formal=False, decision_source="q", finish_reason="eos",
                        tokens_count=5, active_ctx_tokens=5, perceived_exp_ids=[], raw_text="一二三四五",
                        context_scope={"prev_ids_len": 0, "total_token_ids_len": 5, "total_token_ids_sha256": _sha_text("[1,2,3,4,5]"), "matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False, "stop_token_ids_snapshot": [2]},
                    )
                    g = rt2.issue_outbound_grant(allowed_actions={"assistant_query", "continue_reading"})
                    r_val = rt2.submit_subject_explicit_request(source_output_id=out_id, verbatim_text="参数错", emit_action="subject_out_of_band_send", grant_id=g["grant_id"], auth_token=g["auth_token"])
                    ex_val = rt2.execute_and_deliver_subject_request(r_val["request_id"], helper_fn=lambda _r: (_ for _ in ()).throw(ValueError("bad_arg")))
                    self.assertEqual(ex_val["status"], "failed")
                    self.assertEqual(rt2.store.query_one("SELECT status FROM explicit_requests WHERE request_id=?", (r_val["request_id"],))["status"], "failed")

                    cnt_unk = {"n": 0}

                    def _boom(_r):
                        cnt_unk["n"] += 1
                        raise RuntimeError("transport_cut")

                    r_unk = rt2.submit_subject_explicit_request(source_output_id=out_id, verbatim_text="中断未知", emit_action="subject_out_of_band_send", grant_id=g["grant_id"], auth_token=g["auth_token"])
                    ex_unk = rt2.execute_and_deliver_subject_request(r_unk["request_id"], helper_fn=_boom)
                    self.assertEqual(ex_unk["status"], "outcome_unknown")
                    self.assertEqual(rt2.store.query_one("SELECT status FROM explicit_requests WHERE request_id=?", (r_unk["request_id"],))["status"], "outcome_unknown")
                    # Re-calling MUST NOT blindly re-dispatch!
                    ex_unk2 = rt2.execute_and_deliver_subject_request(r_unk["request_id"], helper_fn=_boom)
                    self.assertFalse(ex_unk2["executed"])
                    self.assertEqual(cnt_unk["n"], 1)

                    # Pre-mount execute_and_deliver_subject_request (runner=None) -> zero dead experience row -> mount -> delivered ONCE!
                    r_pm = rt2.submit_subject_explicit_request(source_output_id=out_id, verbatim_text="挂载前到达", emit_action="subject_out_of_band_send", grant_id=g["grant_id"], auth_token=g["auth_token"])
                    saved_runner = rt2._runner
                    rt2._runner = None
                    ex_pm = rt2.execute_and_deliver_subject_request(
                        r_pm["request_id"],
                        helper_fn=lambda _r: {"status": "ok", "executor": "stub", "sources": [{"ref": "p1"}], "verbatim_quotes": [], "findings_text": "挂载前核对结果", "uncertainties": [], "incomplete_items": []},
                    )
                    self.assertTrue(ex_pm["delivery"]["deferred_until_runner_mounted"])
                    dead_cnt = int(rt2.store.query_one("SELECT COUNT(*) AS c FROM experience_events WHERE action_kind='assistant_receipt_delivery' AND note LIKE ?", (f"%{ex_pm['receipt_id']}%",))["c"])
                    self.assertEqual(dead_cnt, 0)
                    rt2._runner = saved_runner
                    fl_pm = rt2.flush_undelivered_subject_receipts(per_gen_wall_sec=10.0)
                    self.assertEqual(fl_pm["delivered_count"], 1)
                    self.assertEqual(int(rt2.store.query_one("SELECT not_consumed_by_9b FROM assistant_receipts WHERE receipt_id=?", (ex_pm["receipt_id"],))["not_consumed_by_9b"]), 0)

                    # Legacy unconsumed unqueued experience row matching a receipt MUST NOT be swallowed by dedup!
                    r_leg = rt2.submit_subject_explicit_request(source_output_id=out_id, verbatim_text="旧未消费行", emit_action="subject_out_of_band_send", grant_id=g["grant_id"], auth_token=g["auth_token"])
                    p_leg = rt2.persist_incoming_receipt(request_id=r_leg["request_id"], executor="stub", status="ok", findings_text="旧行待投递内容")
                    rc_leg_row = rt2.store.query_one("SELECT content_sha256 FROM assistant_receipts WHERE receipt_id=?", (p_leg["receipt_id"],))
                    leg_eid = rt2.store.record_experience(
                        lane="subject", action_kind="assistant_receipt_delivery", snapshot_id=None, url="",
                        title=f"助手回执:{p_leg['receipt_id']}", scroll_offset=0, viewport_chars=7, total_chars=7,
                        visible_text="旧行待投递内容", selected={"receipt_id": p_leg["receipt_id"], "content_sha256": rc_leg_row["content_sha256"]},
                        unselected_candidates=[], change_status="n/a", diff_summary="", consumed_by_subject=False,
                    )
                    fl_leg = rt2.flush_undelivered_subject_receipts(per_gen_wall_sec=10.0)
                    self.assertEqual(fl_leg["delivered_count"], 1)
                    self.assertEqual(int(rt2.store.query_one("SELECT consumed_by_subject FROM experience_events WHERE exp_id=?", (leg_eid,))["consumed_by_subject"]), 1)
                    self.assertEqual(rt2.flush_undelivered_subject_receipts(per_gen_wall_sec=10.0)["delivered_count"], 0)

                    # Reading action success is `audit_only`; failure emits brief suggestion-free notice!
                    sid_ra = rt2.store.record_snapshot(
                        source_id="s", requested_url="https://www.tangshuang.net/ra", final_url="https://www.tangshuang.net/ra",
                        http_status=200, content_type="text/html", raw_sha256=_sha_text("0123456789" * 4), raw_bytes_len=40,
                        fetched_utc="2026-12-25T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                        title="读动作", parsed_text="0123456789" * 4, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                    )
                    sn_ra = rt2.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid_ra,))
                    ea_0 = rt2._record_and_optionally_perceive(
                        lane="subject", action_kind="program_snapshot_presentation", snap_id=sid_ra, snap=sn_ra,
                        url=sn_ra["final_url"], title="读动作", full_text="0123456789" * 4, scroll_offset=0, viewport_chars=None,
                        exact_segment_chars=10, selected={}, unselected_candidates=[], read_mode="fragment_browse",
                    )
                    deliv_before = int(rt2.store.query_one("SELECT COUNT(*) AS c FROM experience_events WHERE action_kind='assistant_receipt_delivery'")["c"])
                    r_cr = rt2.submit_subject_explicit_request(
                        source_output_id=out_id, verbatim_text="续读下一段", emit_action="subject_out_of_band_send",
                        action_kind="continue_reading", action_params={"target": ea_0["exp_id"], "read_mode": "fragment_browse", "segment_chars": 10},
                        grant_id=g["grant_id"], auth_token=g["auth_token"],
                    )
                    ex_cr = rt2.execute_and_deliver_subject_request(r_cr["request_id"], helper_fn=None)
                    self.assertTrue(ex_cr["executed"])
                    self.assertEqual(ex_cr["delivery_policy"], "audit_only")
                    deliv_after_ok = int(rt2.store.query_one("SELECT COUNT(*) AS c FROM experience_events WHERE action_kind='assistant_receipt_delivery'")["c"])
                    self.assertEqual(deliv_after_ok, deliv_before)  # Zero debug status stuffed into subject input!

                    r_crf = rt2.submit_subject_explicit_request(
                        source_output_id=out_id, verbatim_text="续读不存在", emit_action="subject_out_of_band_send",
                        action_kind="continue_reading", action_params={"target": 999999},
                        grant_id=g["grant_id"], auth_token=g["auth_token"],
                    )
                    ex_crf = rt2.execute_and_deliver_subject_request(r_crf["request_id"], helper_fn=None)
                    self.assertEqual(ex_crf["status"], "failed")
                    self.assertIn("continue_reading未完成：ValueError", ex_crf["error"])

                    # Verify `/api/requests` buckets separate `outcome_unknown` and `held_no_verified_first_hop`!
                    rt2.submit_natural_port_envelope(
                        source_output_id=out_id, output_span=[0, 2], verbatim_text="自然中文无关键词载荷",
                        origin_actor="subject_model_port", grant_id=g["grant_id"], auth_token=g["auth_token"],
                    )
                    ui_srv, _tok = create_server(rt2, host="127.0.0.1", port=0)
                    ui_th = threading.Thread(target=ui_srv.serve_forever, daemon=True)
                    ui_th.start()
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{ui_srv.server_address[1]}/api/requests", timeout=5) as resp:
                            dr = json.loads(resp.read().decode("utf-8"))
                        self.assertGreaterEqual(len(dr["status_buckets"]["outcome_unknown"]), 1)
                        self.assertTrue(any(x["status"] == "held_no_verified_first_hop" for x in dr["status_buckets"]["held_or_blocked"]))
                        self.assertFalse(any(x["status"] in ("outcome_unknown", "held_no_verified_first_hop") for x in dr["status_buckets"]["dispatched_or_in_flight"]))
                    finally:
                        ui_srv.shutdown()
                        ui_srv.server_close()
                finally:
                    rt2.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_item3_strict_auth_separation_binding_and_natural_port_receiver(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb52_auth_") as td:
            td_p = Path(td)
            rt = IslandInternetRuntime(td_p / "home")
            proto = load_protocol()
            bk = _Order52StubBackend(td_p / "bk", max(64, int(proto.snn.n_input_features)))
            _attach_r12(rt, bk, chunk_size=16)
            try:
                out_id = rt.store.record_model_output(
                    gen_seq=0, model_kind=bk.backend_kind, is_formal=False, decision_source="q", finish_reason="eos",
                    tokens_count=5, active_ctx_tokens=5, perceived_exp_ids=[], raw_text="自然输出文本",
                    context_scope={
                        "prev_ids_len": 0, "total_token_ids_len": 5, "total_token_ids_sha256": _sha_text("[1,2,3,4,5]"),
                        "matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False,
                        "stop_token_ids_snapshot": [2],
                        "run_id": rt.store.get_state("subject_run_id"),
                        "run_genesis_nonce": rt.store.get_state("subject_run_genesis_nonce"),
                    },
                )
                out_other_run = rt.store.record_model_output(
                    gen_seq=1, model_kind=bk.backend_kind, is_formal=False, decision_source="q", finish_reason="eos",
                    tokens_count=5, active_ctx_tokens=5, perceived_exp_ids=[], raw_text="跨运行输出",
                    context_scope={"run_id": "other_run_id", "run_genesis_nonce": "other_nonce"},
                )
                g_fix = rt.issue_outbound_grant(initiator_kind="isolated_engineering_fixture", allowed_actions={"assistant_query"})
                g_op = rt.issue_outbound_grant(initiator_kind="operator_manual", allowed_actions={"assistant_query"})

                cases = [
                    ("empty_src", dict(source_output_id=None, output_span=[0, 1], verbatim_text="无来源", grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="isolated_engineering_fixture"), "blocked_unauthorized"),
                    ("op_grant", dict(source_output_id=out_id, output_span=[0, 2], verbatim_text="用户授权不得冒充", grant_id=g_op["grant_id"], auth_token=g_op["auth_token"], origin_actor="isolated_engineering_fixture"), "blocked_unauthorized"),
                    ("bad_sha", dict(source_output_id=out_id, output_span=[0, 2], verbatim_text="载荷", payload_sha256="f" * 64, grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="isolated_engineering_fixture"), "blocked_unauthorized"),
                    ("empty_sha", dict(source_output_id=out_id, output_span=[0, 2], verbatim_text="载荷", payload_sha256="", grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="isolated_engineering_fixture"), "blocked_unauthorized"),
                    ("span_oob", dict(source_output_id=out_id, output_span=[0, 99], verbatim_text="越界", grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="isolated_engineering_fixture"), "blocked_unauthorized"),
                    ("span_rev", dict(source_output_id=out_id, output_span=[3, 1], verbatim_text="倒序", grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="isolated_engineering_fixture"), "blocked_unauthorized"),
                    ("actor_user", dict(source_output_id=out_id, output_span=[0, 2], verbatim_text="人类", grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="user"), "blocked_unauthorized"),
                    ("actor_web", dict(source_output_id=out_id, output_span=[0, 2], verbatim_text="网页", grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="web"), "blocked_unauthorized"),
                    ("from_web", dict(source_output_id=out_id, output_span=[0, 2], verbatim_text="网页", grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="isolated_engineering_fixture", from_web_content=True), "blocked_unauthorized"),
                    ("from_priv", dict(source_output_id=out_id, output_span=[0, 2], verbatim_text="私下想法", grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="isolated_engineering_fixture", from_private_prose=True), "private_only_not_dispatched"),
                    ("quoted", dict(source_output_id=out_id, output_span=[0, 2], verbatim_text="引用句子", grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="isolated_engineering_fixture", is_quoted_or_relay=True), "held_ambiguous_not_executed"),
                    ("cross_run", dict(source_output_id=out_other_run, output_span=[0, 2], verbatim_text="跨运行", grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="isolated_engineering_fixture"), "blocked_unauthorized"),
                    ("no_first_hop", dict(source_output_id=out_id, output_span=[0, 2], verbatim_text="无第一跳", grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"], origin_actor="subject_model_port"), "held_no_verified_first_hop"),
                ]
                for tag, kw, exp_status in cases:
                    r = rt.submit_natural_port_envelope(**kw)
                    self.assertEqual(r["status"], exp_status, tag)
                    self.assertFalse(r["real_9b_first_hop"], tag)
                    self.assertFalse(r["real_9b_delegation_verified"], tag)
                    self.assertEqual(r["missing_hop"], MISSING_HOP_BASE9B_NOTE, tag)

                # Arbitrary natural Chinese accepted cleanly ONLY under valid fixture binding (and reports exact hops!)
                r_nat = rt.submit_natural_port_envelope(
                    source_output_id=out_id, output_span=[0, 5],
                    verbatim_text="昨晚看到院子里的桂花开了，只是记录一下颜色变浅这件事",
                    grant_id=g_fix["grant_id"], auth_token=g_fix["auth_token"],
                    origin_actor="isolated_engineering_fixture",
                )
                self.assertEqual(r_nat["status"], "pending")
                self.assertEqual(r_nat["hops"]["hop1_emitter"], "isolated_engineering_fixture_not_9b")
                self.assertEqual(r_nat["hops"]["hop2_receiver"], "SubjectOutboundReceiver")
            finally:
                rt.close()

    def test_item4_v2_anchor_with_v1_proof_rejected_both_modes_and_deploy_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb52_gate_") as td:
            td_p = Path(td)
            # 1) v2 anchor archive carrying legacy v1 proof -> rejected by BOTH release AND research_closeout!
            h_mix = td_p / "h_v2_v1"
            (h_mix / "subject").mkdir(parents=True)
            proto = load_protocol()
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
            fs = FreeLifeStore(h_mix / "subject")
            st = fs.init_new(
                run_id="run_v2_anchor_v1_proof", backend_kind="formal_yi15_9b_nf4_v18", is_formal=True,
                identity=ident, config=cfg, snn_arrays=PlasticSNN(proto.snn, proto.seeds.snn_init).state_arrays(),
                assoc_arrays=_assoc_to_arrays(CenteredDeltaState.zeros(int(proto.snn.n_neurons), 4096)),
                decode_rng_state=np.random.PCG64(1).state, noise_rng_state=np.random.PCG64(2).state, gate_rng_state=np.random.PCG64(3).state,
            )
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
            v1_rec = {
                "proof_schema": LOAD_ATTESTATION_SCHEMA_LEGACY_V1, "load_instance_id": "l_v1_bad",
                "run_id": st["run_id"], "run_genesis_nonce": "",
                "loaded_utc": "2026-12-25T18:00:00Z", "pid": 123, "mode": "created",
                "repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION,
                "baseline_id": BASELINE_ID, "baseline_sha256": BASELINE_SHA256,
                "manifest_sha256": "m" * 64, "base_files_sha256": {}, "adapter_files_sha256": {},
                "model_identity_sha256": st["identity_sha256"],
                "invariant_runtime_proof_sha256": ra["invariant_runtime_proof_sha256"],
                "runtime_attestation": ra, "transient_telemetry": {},
            }
            v1_rec["attestation_sha256"] = compute_load_attestation_sha256(v1_rec)
            fs.conn.execute(
                "INSERT INTO load_instances VALUES(?,?,?,?,?,?,?,?,?)",
                (v1_rec["load_instance_id"], st["run_id"], v1_rec["loaded_utc"], 123, "created", st["identity_sha256"], v1_rec["attestation_sha256"], "{}", json.dumps(v1_rec, sort_keys=True)),
            )
            fs.conn.commit()
            fs.close()
            ist = InternetStore(h_mix / "internet.sqlite3")
            ist.set_state("backend_kind", "formal_yi15_9b_nf4_v18")
            ist.set_state("is_formal", "1")
            ist.set_state("subject_run_id", st["run_id"])
            ist.bind_run_genesis_nonce(st["run_id"], st["run_genesis_nonce"])
            ist.set_state("model_identity_json", json.dumps(ident))
            ist.set_state("effective_seeds_json", json.dumps({"decode_seed_init": 1, "noise_seed_init": 2, "gate_seed_init": 3}))
            ist.conn.execute(
                "INSERT INTO load_instances VALUES(?,?,?,?,?,?,?,?,?)",
                (v1_rec["load_instance_id"], st["run_id"], v1_rec["loaded_utc"], 123, "created", st["identity_sha256"], v1_rec["attestation_sha256"], "{}", json.dumps(v1_rec, sort_keys=True)),
            )
            ist.conn.commit()
            ist.close()

            for mode in ("release", "research_closeout"):
                rep = verify_release_from_runtime_paths(h_mix, target_mode=mode)
                self.assertEqual(rep["archive_schema_version"], "v2_with_legacy_v1_proof_invalid", mode)
                self.assertIn("v2_anchor_with_legacy_v1_proof_rejected", rep["integrity_issues"], mode)
                self.assertFalse(rep["release_allowed"], mode)
                self.assertFalse(rep["closeout_allowed"], mode)

            # 2) Deploy bundle (28 files including local_assistant_bridge.py) + orchestrator checks
            self.assertIn("island_internet/local_assistant_bridge.py", REQUIRED_DEPLOY_FILES)
            self.assertTrue(check_import_closure(R14_ROOT, REQUIRED_DEPLOY_FILES)["ok"])
            tar_ok = td_p / "b28.tar.gz"
            mf_ok = td_p / "b28.json"
            build_deploy_bundle(out_tar=tar_ok, out_manifest=mf_ok)

            # Offline check separates preflight_status vs remote_run_status (`not_run_no_driver`, `real_run_succeeded=False`)!
            r_off = orchestrate_remote_diagnostic_session(
                bundle_tar=tar_ok, preserve_dir=td_p / "o_off", session_marker="s52_off",
                host_key_policy="RejectPolicy", known_hosts_present=True,
            )
            self.assertEqual(r_off["preflight_status"], "passed")
            self.assertEqual(r_off["remote_run_status"], "not_run_no_driver")
            self.assertFalse(r_off["real_run_succeeded"])

            # Preflight exception ALWAYS persists failed `preflight_summary.json`!
            r_exc = orchestrate_remote_diagnostic_session(
                bundle_tar=td_p / "nonexistent.tar.gz", preserve_dir=td_p / "o_exc", session_marker="s52_exc",
                host_key_policy="RejectPolicy", known_hosts_present=True,
            )
            self.assertEqual(r_exc["preflight_status"], "failed")
            self.assertFalse(r_exc["ok"])
            self.assertTrue((td_p / "o_exc" / "preflight_summary.json").is_file())
            ps_exc = json.loads((td_p / "o_exc" / "preflight_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(ps_exc["ok"])

            # Transient `remote_stat_fn` disconnect triggers bounded retry & succeeds within `max_hold_sec`!
            stat_n = {"n": 0}
            exp = ["x.json"]
            rcs = [{"object": "x.json", "bytes": 4, "sha256": "a" * 64}]
            rm_good = {"x.json": {"bytes": 4, "sha256": "a" * 64}}

            def _flaky_stat(_c):
                stat_n["n"] += 1
                if stat_n["n"] == 1:
                    raise ConnectionResetError("transient_drop")
                return rm_good

            r_ret = orchestrate_remote_diagnostic_session(
                bundle_tar=tar_ok, preserve_dir=td_p / "o_ret", session_marker="s52_ret",
                host_key_policy="RejectPolicy", known_hosts_present=True, max_reconnect_attempts=3, max_hold_sec=30.0,
                run_remote_session_fn=lambda: {"diagnostic_ok": True, "expected_objects": exp, "upload_receipts": rcs, "elapsed_sec": 2.0},
                ssh_connector_fn=lambda **_k: "c",
                remote_stat_fn=_flaky_stat,
                stop_vm_fn=lambda: {"stopped": True},
            )
            self.assertTrue(r_ret["real_run_succeeded"])
            self.assertEqual(stat_n["n"], 2)

            # Exhausted `remote_stat_fn` triggers bounded abort (stop_vm=True, no local fallback)!
            r_exh = orchestrate_remote_diagnostic_session(
                bundle_tar=tar_ok, preserve_dir=td_p / "o_exh", session_marker="s52_exh",
                host_key_policy="RejectPolicy", known_hosts_present=True, max_reconnect_attempts=2, max_hold_sec=30.0,
                run_remote_session_fn=lambda: {"diagnostic_ok": True, "expected_objects": exp, "upload_receipts": rcs, "elapsed_sec": 2.0},
                ssh_connector_fn=lambda **_k: "c",
                remote_stat_fn=lambda _c: (_ for _ in ()).throw(ConnectionResetError("down")),
                stop_vm_fn=lambda: {"stopped": True},
            )
            self.assertFalse(r_exh["real_run_succeeded"])
            self.assertEqual(r_exh["shutdown_decision"]["action"], "abort_and_reclaim_bounded_no_local_fallback")
            self.assertFalse(r_exh["shutdown_decision"]["fallback_to_local_relay"])

            # Missing ownership metadata refuses PID kill!
            k_list: list[int] = []
            rk = RemoteVerificationGuard.safe_verify_and_kill_pid(
                pid=99, expected_session_marker="s52",
                read_cmdline_fn=lambda _p: {"argv": ["python3", "relay.py", "--session-id", "s52"], "exe": "/usr/bin/python3"},
                kill_fn=k_list.append,
                expected_exe_basename="python3", expected_uid=65534, expected_start_ticks=None,
            )
            self.assertFalse(rk["killed"])
            self.assertEqual(rk["reason"], "missing_exact_ownership_metadata_refused_kill")
            self.assertEqual(k_list, [])


if __name__ == "__main__":
    unittest.main()
