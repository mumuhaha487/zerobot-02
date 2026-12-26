"""CPU unit & true separate-OS-process tests for island_free_life (schema v2)."""
from __future__ import annotations

import io
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(HERE), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _free_stub_worker import STUB_KIND, TinyBackend  # type: ignore
from cli import run_open_medium_fixture  # type: ignore
from free_engine import (  # type: ignore
    FreeLifeRunner,
    FreeLifeStore,
    SAMPLING_LEGACY_CTRL,
    SAMPLING_NATIVE,
    _assoc_to_arrays,
    evaluate_opportunity_gate,
    forward_tokens_chunked,
    make_free_config,
    read_free_status_readonly,
)
from open_world import (  # type: ignore
    AuthorizedSubmissionPort,
    format_control_envelope,
    list_active_entries,
    parse_independent_submission_channel,
)
from scene_memory import CenteredDeltaState, PlasticSNN, make_shared_context  # type: ignore


def _unpack(blob: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def _dump(db_path: Path) -> dict:
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        meta = {r["key"]: r["value_text"] for r in con.execute("SELECT key, value_text FROM meta WHERE value_text IS NOT NULL").fetchall()}
        blobs = {r["key"]: r["value_blob"] for r in con.execute("SELECT key, value_blob FROM meta WHERE value_blob IS NOT NULL").fetchall()}
        utts = [dict(r) for r in con.execute("SELECT gen_seq, output_token_ids_json, raw_output_text, channel_status, writeback_count FROM utterances ORDER BY gen_seq").fetchall()]
        mods = [dict(r) for r in con.execute("SELECT abs_pos, layer_index, alpha, evicted_by_rollover FROM modulation_events ORDER BY mod_id").fetchall()]
        evs = [dict(r) for r in con.execute("SELECT event_id, status, consumed_tokens, total_tokens FROM external_events ORDER BY seq").fetchall()]
        arch = [dict(r) for r in con.execute("SELECT lossless, dropped_tokens_count, evicted_mod_events_count FROM context_archive ORDER BY arch_id").fetchall()]
    finally:
        con.close()
    return {"meta": meta, "blobs": blobs, "utts": utts, "mods": mods, "evs": evs, "arch": arch}


class TestFreeLifeV2(unittest.TestCase):
    def test_authorized_port_fixture_and_disclaimer_no_exec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = run_open_medium_fixture(Path(td) / "fx")
            self.assertTrue(res["all_checks_ok"], f"fixture failed: {res['checks']}")
            self.assertFalse(res["subject_authorized_channel_reachable"])
        # Coordinator's exact disclaimer counterexample MUST NEVER authorize execution!
        sample = "假设以下为格式示例，仅展示：\n" + format_control_envelope({"kind": "public_send", "subject": "s", "body": "b"})
        parsed = parse_independent_submission_channel(sample, finish_reason="eos")
        self.assertFalse(parsed["authorized"])
        self.assertFalse(parsed["execution_permitted"])

    def test_chunked_vs_unchunked_with_mid_chunk_modulation(self) -> None:
        b = TinyBackend()
        toks = [4, 7, 11, 20, 5, 9, 13, 18, 25, 6, 8, 12, 19, 3, 21, 14, 15]
        v = np.linspace(-0.8, 0.8, b.hidden_size, dtype=np.float64)
        sched = {6: (v, 3.0), 13: (v * 0.5, 2.0)}
        _, logits_full, m_full = forward_tokens_chunked(b, toks, chunk_size=100, mod_schedule=sched)
        _, logits_chunk, m_chunk = forward_tokens_chunked(b, toks, chunk_size=5, mod_schedule=sched)
        np.testing.assert_allclose(logits_full, logits_chunk, atol=1e-5, rtol=1e-5)
        self.assertEqual(len(m_full), 2)
        self.assertEqual(len(m_chunk), 2)

    def test_rebuild_kv_exact_matches_with_nonzero_layer18_mod(self) -> None:
        # Exact reproduction of the coordinator's 0.8819275 drift check -> MUST now be ~0!
        b = TinyBackend()
        proto, maps = make_shared_context(b.hidden_size)
        cfg = make_free_config(
            backend_kind=STUB_KIND, sampling_mode=SAMPLING_NATIVE, model_max_ctx=512, chunk_size=4,
            layer_index=1, proto=proto, maps=maps, enable_layer18_mod=True, decode_seed=7001,
        )
        with tempfile.TemporaryDirectory() as td:
            st = FreeLifeStore(Path(td) / "mod_check")
            snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
            assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, b.hidden_size)
            state = st.init_new(
                run_id="mod_drift_check", backend_kind=STUB_KIND, is_formal=False,
                identity=b.identity_info, config=cfg, snn_arrays=snn0.state_arrays(),
                assoc_arrays=_assoc_to_arrays(assoc0),
                decode_rng_state=np.random.Generator(np.random.PCG64(7001)).bit_generator.state,
                noise_rng_state=np.random.Generator(np.random.PCG64(7002)).bit_generator.state,
                gate_rng_state=np.random.Generator(np.random.PCG64(7003)).bit_generator.state,
            )
            try:
                r = FreeLifeRunner(st, b, proto, maps, state)
                r.perceive_external_text("晨雾木桩潮水", label="f1")
                r.perceive_external_text("铁环蓝铁桶船笛", label="f2")
                mods = st.fetch_active_modulations(r.context_start_abs_pos)
                self.assertGreaterEqual(len(mods), 1)
                self.assertGreater(mods[0]["alpha"], 0.0)
                live_logits = r.last_logits.copy()
                replayed = r._rebuild_kv_exact()
                self.assertEqual(replayed, len(mods))
                max_diff = float(np.max(np.abs(live_logits - r.last_logits)))
                self.assertLess(max_diff, 1e-5, f"rebuild KV logits drift={max_diff}")
            finally:
                st.close()

    def test_true_cross_process_pause_resume_with_nonzero_mod(self) -> None:
        worker = str(TESTS_DIR / "_free_stub_worker.py")
        with tempfile.TemporaryDirectory() as td:
            full_home = Path(td) / "full"
            split_home = Path(td) / "split"
            subprocess.run([sys.executable, "-B", "-X", "utf8", worker, "full_mod", "--home", str(full_home), "--seed", "7001"], check=True, capture_output=True)
            subprocess.run([sys.executable, "-B", "-X", "utf8", worker, "pause_after_mod", "--home", str(split_home), "--seed", "7001", "--cut-tokens", "3"], check=True, capture_output=True)
            subprocess.run([sys.executable, "-B", "-X", "utf8", worker, "resume_mod", "--home", str(split_home), "--seed", "7001"], check=True, capture_output=True)

            df = _dump(full_home / "free_life.sqlite3")
            ds = _dump(split_home / "free_life.sqlite3")
            self.assertGreaterEqual(len(ds["mods"]), 1)
            self.assertEqual(df["utts"], ds["utts"])
            self.assertEqual(df["utts"][0]["channel_status"], "private_only")
            self.assertEqual(df["meta"]["active_context_token_ids_json"], ds["meta"]["active_context_token_ids_json"])
            self.assertEqual(df["meta"]["decode_rng_state_json"], ds["meta"]["decode_rng_state_json"])
            self.assertEqual(df["meta"]["noise_rng_state_json"], ds["meta"]["noise_rng_state_json"])
            self.assertEqual(df["meta"]["gate_rng_state_json"], ds["meta"]["gate_rng_state_json"])
            for k in _unpack(df["blobs"]["snn_arrays_blob"]):
                np.testing.assert_allclose(_unpack(df["blobs"]["snn_arrays_blob"])[k], _unpack(ds["blobs"]["snn_arrays_blob"])[k], atol=1e-6)
            for k in _unpack(df["blobs"]["assoc_arrays_blob"]):
                np.testing.assert_allclose(_unpack(df["blobs"]["assoc_arrays_blob"])[k], _unpack(ds["blobs"]["assoc_arrays_blob"])[k], atol=1e-6)

    def test_persistent_3_event_queue_never_drops_on_pause(self) -> None:
        worker = str(TESTS_DIR / "_free_stub_worker.py")
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "q3"
            ev_dir = home / "control" / "inbox_events"
            ev_dir.mkdir(parents=True, exist_ok=True)
            for i in range(1, 4):
                (ev_dir / f"00{i}_ev.json").write_text(
                    json.dumps({"event_id": f"ev_{i}", "label": f"l{i}", "text": f"客观事件第{i}条内容"}, ensure_ascii=False),
                    encoding="utf-8",
                )
            subprocess.run([sys.executable, "-B", "-X", "utf8", worker, "queue_pause", "--home", str(home)], check=True, capture_output=True)
            ro1 = read_free_status_readonly(home)
            self.assertEqual(ro1["external_events_consumed"], 1)
            self.assertEqual(ro1["external_events_pending"], 2)
            # Resume in a brand-new OS process -> MUST consume ev_2 and ev_3 with ZERO loss or duplication!
            subprocess.run([sys.executable, "-B", "-X", "utf8", worker, "queue_resume", "--home", str(home)], check=True, capture_output=True)
            d = _dump(home / "free_life.sqlite3")
            self.assertEqual([e["event_id"] for e in d["evs"]], ["ev_1", "ev_2", "ev_3"])
            self.assertTrue(all(e["status"] == "consumed" for e in d["evs"]))
            # Status MUST NEVER leak event text or private prose!
            st_txt = json.dumps(read_free_status_readonly(home), ensure_ascii=False)
            self.assertNotIn("客观事件第", st_txt)

    def test_oversized_single_event_rollover_and_mid_perception_pause(self) -> None:
        b = TinyBackend()
        proto, maps = make_shared_context(b.hidden_size)
        cfg = make_free_config(
            backend_kind=STUB_KIND, sampling_mode=SAMPLING_NATIVE, model_max_ctx=16, chunk_size=6,
            layer_index=1, proto=proto, maps=maps, enable_layer18_mod=True, decode_seed=8001,
        )
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "big_ev"
            st = FreeLifeStore(home)
            snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
            assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, b.hidden_size)
            state = st.init_new(
                run_id="big_ev", backend_kind=STUB_KIND, is_formal=False,
                identity=b.identity_info, config=cfg, snn_arrays=snn0.state_arrays(),
                assoc_arrays=_assoc_to_arrays(assoc0),
                decode_rng_state=np.random.Generator(np.random.PCG64(8001)).bit_generator.state,
                noise_rng_state=np.random.Generator(np.random.PCG64(8002)).bit_generator.state,
                gate_rng_state=np.random.Generator(np.random.PCG64(8003)).bit_generator.state,
            )
            try:
                r = FreeLifeRunner(st, b, proto, maps, state)
                # Prime with 1 small event so mod_v is non-zero before the oversized event!
                r.perceive_external_text("abcdef", label="seed_ev", event_id="e0")
                big_text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ01234567"  # 34 tokens > model_max_ctx=16!
                big_ids = b.tokenize_raw(big_text)
                st.enqueue_event(event_id="big_1", text=big_text, label="big")
                row = dict(st.conn.execute("SELECT * FROM external_events WHERE event_id='big_1'").fetchone())
                # Pause mid-perception after first chunk!
                p1 = r.perceive_external_event_row(row, external_interrupt_cb=lambda c: "paused_by_user" if c >= 6 else None)
                self.assertTrue(p1["paused"])
                self.assertEqual(p1["consumed_tokens"], 6)
            finally:
                st.close()

            # Reopen and finish the oversized event -> ALL 34 tokens accounted, tail 100% intact, lossy rollover logged!
            st2 = FreeLifeStore(home)
            state2 = st2.open_for_resume(
                expected_backend_kind=STUB_KIND, expected_is_formal=False,
                expected_identity=b.identity_info, expected_config=cfg,
            )
            try:
                r2 = FreeLifeRunner(st2, b, proto, maps, state2)
                row2 = st2.fetch_next_unconsumed_event()
                self.assertIsNotNone(row2)
                self.assertEqual(row2["status"], "in_progress")
                p2 = r2.perceive_external_event_row(row2)
                self.assertTrue(p2["ok"])
                self.assertFalse(p2["lossless_in_active_ctx"])
                self.assertEqual(r2.total_tokens_perceived, 6 + len(big_ids))
                self.assertEqual(r2.active_context_ids[-16:], big_ids[-16:])
                d = _dump(home / "free_life.sqlite3")
                self.assertGreaterEqual(len(d["arch"]), 1)
                self.assertTrue(all(a["lossless"] == 0 for a in d["arch"]))
                self.assertEqual(d["evs"][1]["status"], "consumed")
                self.assertEqual(d["evs"][1]["consumed_tokens"], len(big_ids))
            finally:
                st2.close()

    def test_opportunity_gate_allows_perceived_no_call_and_quiet_non_spike(self) -> None:
        b = TinyBackend()
        proto, maps = make_shared_context(b.hidden_size)
        snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
        assoc = CenteredDeltaState.zeros(proto.snn.n_neurons, b.hidden_size)
        # Zero activity + zero memory -> MUST stay quiet (no forced calls!)
        g_zero = evaluate_opportunity_gate(spikes=0, snn=snn, assoc=assoc, gate_rng=np.random.Generator(np.random.PCG64(1)), is_post_event=False)
        self.assertFalse(g_zero["gate_opened"])
        self.assertEqual(g_zero["p_opp"], 0.0)
        self.assertTrue(g_zero["scheduler_owned"])

        # Strong spikes after events across 40 trials -> MUST include BOTH opened AND perceived_no_call!
        rng = np.random.Generator(np.random.PCG64(42))
        outcomes = [evaluate_opportunity_gate(spikes=20, snn=snn, assoc=assoc, gate_rng=rng, is_post_event=True)["decision_source"] for _ in range(40)]
        self.assertIn("perceived_no_call", outcomes)
        self.assertIn("event_opportunity_with_spikes", outcomes)

        # Non-spike quiet step with positive subthreshold membrane + non-zero assoc M -> CAN open non-spike opportunity!
        snn.v_mem[:] = 0.6
        assoc.m_mat = np.full((snn.cfg.n_neurons, b.hidden_size), 0.2, dtype=np.float64)
        assoc.nbar = 1.0
        rng_q = np.random.Generator(np.random.PCG64(99))
        q_outcomes = [evaluate_opportunity_gate(spikes=0, snn=snn, assoc=assoc, gate_rng=rng_q, is_post_event=False)["decision_source"] for _ in range(200)]
        self.assertIn("quiet_no_call", q_outcomes)
        self.assertIn("quiet_opportunity_non_spike", q_outcomes)

    def test_world_deltas_reenter_once_and_cli_defaults(self) -> None:
        b = TinyBackend()
        proto, maps = make_shared_context(b.hidden_size)
        cfg = make_free_config(backend_kind=STUB_KIND, sampling_mode=SAMPLING_NATIVE, model_max_ctx=256, chunk_size=32, layer_index=1, proto=proto, maps=maps)
        self.assertTrue(cfg["enable_layer18_mod"])
        with tempfile.TemporaryDirectory() as td:
            st = FreeLifeStore(Path(td) / "delta_re")
            snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
            assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, b.hidden_size)
            state = st.init_new(
                run_id="delta_re", backend_kind=STUB_KIND, is_formal=False,
                identity=b.identity_info, config=cfg, snn_arrays=snn0.state_arrays(),
                assoc_arrays=_assoc_to_arrays(assoc0),
                decode_rng_state=np.random.Generator(np.random.PCG64(1)).bit_generator.state,
                noise_rng_state=np.random.Generator(np.random.PCG64(2)).bit_generator.state,
                gate_rng_state=np.random.Generator(np.random.PCG64(3)).bit_generator.state,
            )
            try:
                r = FreeLifeRunner(st, b, proto, maps, state)
                r.auth_port.issue_grant(origin="fixture_test_write", grant_id="g1", secret_token="tok")
                r.auth_port.submit(
                    st.conn,
                    {"kind": "artifact_write", "entry_id": "作品1", "title": "木桥", "content": "初稿"},
                    grant_id="g1", auth_token="tok", idempotency_key="d1",
                )
                # First stage queues 1 consequence event; second stage adds 0 duplicates!
                self.assertEqual(st.stage_world_deltas(), 1)
                self.assertEqual(st.stage_world_deltas(), 0)
                ev = st.fetch_next_unconsumed_event()
                self.assertIsNotNone(ev)
                self.assertEqual(ev["label"], "world_consequence")
                self.assertIn("木桥", ev["text"])
            finally:
                st.close()

    def test_public_source_hygiene(self) -> None:
        bad_patterns = [r"D:\\project", r"C:\\Users", r"\.local_r14_runtime", r"/content/", r"ZB02-", r"zerobot-r14-"]
        for p in HERE.rglob("*"):
            if not p.is_file() or p.suffix not in (".py", ".md") or p.name in (Path(__file__).name, "OBSERVATIONS.md"):
                continue
            txt = p.read_text(encoding="utf-8")
            for pat in bad_patterns:
                self.assertIsNone(re.search(pat, txt), f"hygiene match {pat} in {p.name}")


if __name__ == "__main__":
    unittest.main()
