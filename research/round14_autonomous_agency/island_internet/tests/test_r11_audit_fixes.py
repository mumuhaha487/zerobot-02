"""Comprehensive r11 regression suite (no_model_engineering_test).

Covers:
1. True dual-OS-process stop-read & resume-read via real FreeLifeRunner (direct & queued, with/without new event)
   matching uninterrupted raw chunk sequences, context ranges, SNN/assoc feedback, RNG states & single decision.
2. Exact cross-DB backfill range from subject timeline (no fabricated ranges).
3. free_engine rollover & mid-gen OOM/KeyboardInterrupt consistency + refuse mixed resume with drifted pending_gen.
4. Exact structured delegation chain (NO 4-prefix keyword guessing, NO fuzzy LIKE, real not_consumed_by_9b check,
   explicit verbatim quote/negation allowed when legitimately emitted, opportunity_not_provided when no emit action).
5. isolated_life_v1 honesty & run-live finite batch pending status & zero default source_revision backfill.
6. Single-change-at-a-time matrix across BOTH CLI modes (`release`, `research_closeout`) + loopback HTTP
   `/api/health` and `/api/outputs` (including cross-byte UTF-8 cumulative display!).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14_ROOT = PKG.parent
FREE_ROOT = R14_ROOT / "island_free_life"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(PKG), str(R14_ROOT), str(FREE_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from free_engine import FreeLifeRunner, FreeLifeStore, SAMPLING_NATIVE, _assoc_to_arrays, make_free_config  # type: ignore
from internet_store import InternetStore  # type: ignore
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from release_gate_r6 import compute_health_from_home, evaluate_release_manifest, verify_release_from_runtime_paths  # type: ignore
from runtime import IslandInternetRuntime  # type: ignore
from scene_memory import CenteredDeltaState  # type: ignore
from server import create_server  # type: ignore


def _sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


class _MockLayer(torch.nn.Module):
    def forward(self, hidden_states):
        return (hidden_states,)


class _MockModel:
    def __init__(self, layers, hidden_size: int):
        self.layers = layers
        self.hidden_size = hidden_size
        self.gen_calls = 0
        self.fail_on_gen_call: int | None = None
        self.kbd_on_gen_call: int | None = None

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        seq = int(input_ids.shape[1])
        if seq == 1:
            self.gen_calls += 1
            if self.kbd_on_gen_call is not None and self.gen_calls == self.kbd_on_gen_call:
                raise KeyboardInterrupt("mid_step_kbd")
            if self.fail_on_gen_call is not None and self.gen_calls == self.fail_on_gen_call:
                raise RuntimeError("simulated_oom_mid_gen")
        prev = 0 if past_key_values is None else int(past_key_values["len"])
        h = torch.ones((1, seq, self.hidden_size), dtype=torch.float32) * 0.25
        for i in range(seq):
            tok = int(input_ids[0, i].item())
            h[0, i, :] = 0.2 + 0.01 * (tok % 11)
        self.layers[0](h)
        logits = torch.zeros((1, seq, 32), dtype=torch.float32)
        logits[0, -1, 5] = 10.0
        logits[0, -1, 6] = 9.0

        class _Out:
            pass

        o = _Out()
        o.past_key_values = {"len": prev + seq}
        o.logits = logits
        return o


class _FakeCompute:
    backend_kind = "test_stub_r11_non_formal"
    is_formal = False
    layer_index = 0
    model_max_ctx = 8
    stop_token_ids = (2,)
    torch = torch
    device = torch.device("cpu")

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size
        self.layers = [_MockLayer()]
        self.model = _MockModel(self.layers, hidden_size)

    def identity(self) -> dict:
        return {"backend_kind": self.backend_kind, "is_formal": False, "hidden_size": self.hidden_size}

    def tokenize_raw(self, text: str) -> list[int]:
        return [10 + (i % 15) for i in range(max(1, len(text)))]

    def decode_tokens(self, ids: list[int]) -> str:
        return "".join(chr(97 + (int(i) % 20)) for i in ids)


def _create_clean_base_home(home: Path) -> tuple[int, Path]:
    proto = load_protocol()
    hdim = max(64, int(proto.snn.n_input_features))
    maps = build_shared_maps(hidden_dim=hdim, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    cfg = make_free_config(
        backend_kind="test_stub_non_formal",
        sampling_mode=SAMPLING_NATIVE,
        model_max_ctx=256,
        chunk_size=64,
        layer_index=0,
        proto=proto,
        maps=maps,
        enable_layer18_mod=False,
        decode_seed=141001,
        noise_seed=141501,
        gate_seed=141901,
    )
    ident = {"backend_kind": "test_stub_non_formal", "is_formal": False, "hidden_size": hdim}
    subj_dir = home / "subject"
    subj_dir.mkdir(parents=True, exist_ok=True)
    fs = FreeLifeStore(subj_dir)
    st = fs.init_new(
        run_id="r11_clean_base",
        backend_kind="test_stub_non_formal",
        is_formal=False,
        identity=ident,
        config=cfg,
        snn_arrays=PlasticSNN(proto.snn, seed=proto.seeds.snn_init).state_arrays(),
        assoc_arrays=_assoc_to_arrays(CenteredDeltaState.zeros(int(proto.snn.n_neurons), hdim)),
        decode_rng_state=np.random.PCG64(141001).state,
        noise_rng_state=np.random.PCG64(141501).state,
        gate_rng_state=np.random.PCG64(141901).state,
    )
    fs.close()

    ist = InternetStore(home / "internet.sqlite3")
    ist.set_state("backend_kind", "test_stub_non_formal")
    ist.set_state("is_formal", "0")
    ist.set_state("subject_run_id", str(st["run_id"]))
    ist.bind_run_genesis_nonce(str(st["run_id"]), str(st["run_genesis_nonce"]))
    ist.set_state("model_identity_json", json.dumps(ident, ensure_ascii=False))
    ist.set_state(
        "effective_seeds_json",
        json.dumps({"decode_seed_init": 141001, "noise_seed_init": 141501, "gate_seed_init": 141901}),
    )
    eid = ist.record_experience(
        lane="subject", action_kind="open_url", snapshot_id=None,
        url="https://www.tangshuang.net/r11base", title="基页",
        scroll_offset=0, viewport_chars=4, total_chars=4, visible_text="你好世界",
        selected={}, unselected_candidates=[], change_status="new", diff_summary="",
        consumed_by_subject=False, note="clean_base",
    )
    ist.close()
    return eid, subj_dir / "free_life.sqlite3"


def _add_5042_segments(home: Path, subj_db: Path, *, drop_third: bool = False) -> None:
    all_ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    segs = [
        (0, 5, "wall_limit", True, None, "wall_limit"),
        (5, 5, "wall_limit", True, None, "wall_limit"),
        (5, 9, "wall_limit", True, None, "wall_limit"),
        (9, 11, "eos", False, 2, "tokenizer_eos_token_id"),
    ]
    if drop_third:
        segs.pop(2)
    ist = InternetStore(home / "internet.sqlite3")
    for s, e, fin, fstop, mtok, ssrc in segs:
        sub_ids = all_ids[s:e]
        pref_ids = all_ids[:e]
        full_txt = "你好世界" if e == 11 else f"片_{e}"
        delta_txt = "世界" if (s == 9 and e == 11) else f"增_{s}_{e}"
        ist.record_model_output(
            gen_seq=0,
            model_kind="test_stub_non_formal",
            is_formal=False,
            decision_source="quiet_opportunity_non_spike" if s == 0 else f"technical_pause_resume|resumed_from_{s}",
            finish_reason=fin,
            tokens_count=len(sub_ids),
            active_ctx_tokens=e,
            perceived_exp_ids=[],
            raw_text=delta_txt,
            context_scope={
                "prev_ids_len": s,
                "total_token_ids_len": e,
                "total_token_ids_sha256": _sha_text(json.dumps(pref_ids)),
                "full_decoded_exact": full_txt,
                "full_decoded_exact_sha256": _sha_text(full_txt),
                "stop_cause": "native_eos" if fin == "eos" else fin,
                "matched_stop_token_id": mtok,
                "stop_source": ssrc,
                "forced_stop": fstop,
                "stop_token_ids_snapshot": [2],
                "model_kind": "test_stub_non_formal",
                "is_formal": False,
            },
        )
    ist.close()
    sc = sqlite3.connect(str(subj_db))
    sc.execute("UPDATE meta SET value_text='1' WHERE key='next_gen_seq'")
    sc.execute(
        "INSERT INTO utterances(gen_seq, started_utc, finished_utc, decision_source, sampling_mode, finish_reason, resumed_from_pause, prefix_len_tokens, output_token_ids_json, raw_output_text, private_text, channel_status, channel_reason, writeback_count, elapsed_sec, hook_json) "
        "VALUES(0, '2026-12-25T10:00:00Z', '2026-12-25T10:00:05Z', 'quiet_opportunity_non_spike', ?, 'eos', 1, 0, ?, '你好世界', '你好世界', 'private_only', 'ok', 11, 1.0, ?)",
        (
            SAMPLING_NATIVE,
            json.dumps(all_ids),
            json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False}),
        ),
    )
    sc.commit()
    sc.close()


def _copy_home(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _run_worker(mode: str, out_dir: Path, flag: str = "no_new_event") -> dict:
    worker = HERE / "_r11_real_dual_proc_worker.py"
    pr = subprocess.run([sys.executable, "-B", "-X", "utf8", str(worker), mode, str(out_dir), flag], capture_output=True, text=True)
    if pr.returncode != 0:
        raise AssertionError(f"worker {mode} ({flag}) failed rc={pr.returncode}\nSTDOUT={pr.stdout}\nSTDERR={pr.stderr}")
    return json.loads(pr.stdout.strip().splitlines()[-1])


class TestR11AuditFixes(unittest.TestCase):
    def test_real_dual_process_direct_and_queued_stop_resume_matches_uninterrupted(self) -> None:
        trace_out = os.environ.get("ZB_R11_DUAL_PROC_OUT")
        raw_traces: dict = {}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for new_ev_flag in ("no_new_event", "with_new_event"):
                u_dir = root / f"unint_{new_ev_flag}"
                u = _run_worker("uninterrupted", u_dir, new_ev_flag)
                raw_traces[f"uninterrupted_{new_ev_flag}"] = {"pid": u["pid"], "chunks": u["chunks"], "kv_rebuild_chunks": u["kv_rebuild_chunks"], "exp_token_spans": u["snap"]["exp_token_spans"], "decision_invocations": u["snap"]["decision_invocations"]}

                for kind in ("direct", "queue"):
                    d_dir = root / f"{kind}_{new_ev_flag}"
                    p1 = _run_worker(f"{kind}_p1", d_dir, new_ev_flag)
                    p2 = _run_worker(f"{kind}_p2", d_dir, new_ev_flag)
                    raw_traces[f"{kind}_{new_ev_flag}"] = {
                        "p1_pid": p1["pid"], "p2_pid": p2["pid"],
                        "p1_chunks": p1["chunks"], "p2_kv_rebuild_chunks": p2["kv_rebuild_chunks"],
                        "p2_resumed_chunks": p2["chunks"],
                        "p1_cursor": p1["snap"]["external_events"][0]["consumed_tokens"],
                        "p1_total": p1["snap"]["external_events"][0]["total_tokens"],
                        "exp_token_spans": p2["snap"]["exp_token_spans"],
                        "w_rec_sha": p2["snap"]["w_rec_sha"], "m_mat_sha": p2["snap"]["m_mat_sha"],
                        "decision_invocations": p2["snap"]["decision_invocations"],
                        "decode_rng_equal_unint": p2["snap"]["decode_rng"] == u["snap"]["decode_rng"],
                        "noise_rng_equal_unint": p2["snap"]["noise_rng"] == u["snap"]["noise_rng"],
                        "gate_rng_equal_unint": p2["snap"]["gate_rng"] == u["snap"]["gate_rng"],
                    }

                    # Distinct OS processes!
                    self.assertNotEqual(p1["pid"], p2["pid"])
                    self.assertEqual(p1["attach"]["mode"], "created")
                    self.assertEqual(p2["attach"]["mode"], "resumed")
                    # Paused mid-read cleanly with partial_pending (NOT marked empty/consumed)!
                    self.assertEqual(p1["snap"]["pause_requested"], "1")
                    self.assertEqual(p1["snap"]["decision_invocations"], 0)
                    self.assertEqual(p1["snap"]["external_events"][0]["status"], "in_progress")
                    self.assertEqual(p1["snap"]["external_events"][0]["consumed_tokens"], 4)
                    self.assertTrue(any(q["status"] == "partial_pending" for q in p1["snap"]["pending_queue"]))
                    # Process 2 KV rebuild ONLY reconstructs P1's active context (zero re-perception / SNN double-step)!
                    self.assertEqual(p2["kv_rebuild_chunks"], p1["chunks"])
                    # Combined forward chunk sequences across OS processes == uninterrupted chunks!
                    combined_chunks = p1["chunks"] + p2["chunks"]
                    self.assertEqual(combined_chunks, u["chunks"], f"{kind}/{new_ev_flag} chunk mismatch")
                    # Exact state, context range, feedback arrays, RNGs, single decision!
                    us = u["snap"]
                    ps = p2["snap"]
                    self.assertEqual(ps["context_start_abs_pos"], us["context_start_abs_pos"])
                    self.assertEqual(ps["active_context_ids"], us["active_context_ids"])
                    self.assertEqual(ps["total_tokens_perceived"], us["total_tokens_perceived"])
                    self.assertEqual(ps["w_rec_sha"], us["w_rec_sha"])
                    self.assertEqual(ps["v_mem_sha"], us["v_mem_sha"])
                    self.assertEqual(ps["m_mat_sha"], us["m_mat_sha"])
                    self.assertAlmostEqual(ps["nbar"], us["nbar"], places=12)
                    self.assertEqual(ps["episodes_written"], us["episodes_written"])
                    self.assertEqual(ps["decode_rng"], us["decode_rng"])
                    self.assertEqual(ps["noise_rng"], us["noise_rng"])
                    self.assertEqual(ps["gate_rng"], us["gate_rng"])
                    self.assertEqual(ps["decision_invocations"], us["decision_invocations"])
                    # Compare exact absolute token spans & perception ctx ranges (in with_new_event, P1's paused-arrival attempt occupies exp_id=2 as consumed=0, so P2's fresh retry is exp_id=3!).
                    span_tuples = lambda lst: [(s["start_abs_pos"], s["end_abs_pos"], s["ctx_start_at_perception"], s["ctx_end_at_perception"]) for s in lst]
                    self.assertEqual(span_tuples(ps["exp_token_spans"]), span_tuples(us["exp_token_spans"]))
                    # Verify original order strictly preserved when new event arrived!
                    if new_ev_flag == "with_new_event":
                        self.assertEqual([e["consumed_tokens"] for e in ps["external_events"]], [e["consumed_tokens"] for e in us["external_events"]])
                        # r12: paused arrival exp_id=2 is queued once and drained in order (no duplicate exp_id=3!).
                        self.assertEqual([sp["exp_id"] for sp in ps["exp_token_spans"]], [1, 2])
                    else:
                        self.assertEqual([sp["exp_id"] for sp in ps["exp_token_spans"]], [1])
                        self.assertEqual(ps["decision_invocations"], 1)

            # Cross-DB reconcile pulls EXACT recorded span from subject timeline (and never fabricates when absent!)
            rdir = root / "reconcile_span"
            _run_worker("uninterrupted", rdir, "no_new_event")
            rt = IslandInternetRuntime(rdir / "home", rng_seed=1)
            try:
                be_proto = load_protocol()
                hdim = max(64, int(be_proto.snn.n_input_features))
                from _r11_real_dual_proc_worker import _ModelFreeComputeBackend, _attach_with_chunk_size  # type: ignore

                _attach_with_chunk_size(rt, _ModelFreeComputeBackend(rdir, hdim), chunk_size=4)
                rt.store.conn.execute("UPDATE experience_events SET consumed_by_subject=0 WHERE exp_id=1")
                rt.store.enqueue_pending_subject(original_exp_id=1, action_kind="open_url", title="甲", perception_text="来源：甲\nABCDEFGHIJ")
                qd = rt.drain_pending_subject_queue()
                self.assertEqual(qd["reconciled_exp_ids"], [1])
                pq_row = rt.store.conn.execute("SELECT input_span_start_abs_pos, input_span_end_abs_pos FROM pending_subject_queue WHERE original_exp_id=1").fetchone()
                self.assertIsNotNone(pq_row["input_span_start_abs_pos"])
                self.assertEqual(int(pq_row["input_span_end_abs_pos"]) - int(pq_row["input_span_start_abs_pos"]), 15)
                # Also verify missing timeline span leaves NULL and records reconciled_span_unavailable (never fabricates range!)
                rt._free_store.conn.execute("DELETE FROM timeline WHERE event_kind='perception'")
                rt._free_store.conn.commit()
                rt.store.conn.execute("DELETE FROM pending_subject_queue")
                rt.store.conn.execute("UPDATE experience_events SET consumed_by_subject=0 WHERE exp_id=1")
                rt.store.conn.commit()
                rt.store.enqueue_pending_subject(original_exp_id=1, action_kind="open_url", title="甲", perception_text="来源：甲\nABCDEFGHIJ")
                qd2 = rt.drain_pending_subject_queue()
                self.assertEqual(qd2["reconciled_exp_ids"], [1])
                pq_row2 = rt.store.conn.execute("SELECT input_span_start_abs_pos, input_span_end_abs_pos, skip_reason FROM pending_subject_queue WHERE original_exp_id=1").fetchone()
                self.assertIsNone(pq_row2["input_span_start_abs_pos"])
                self.assertIsNone(pq_row2["input_span_end_abs_pos"])
                self.assertEqual(pq_row2["skip_reason"], "reconciled_span_unavailable")
            finally:
                rt.close()

        if trace_out:
            Path(trace_out).parent.mkdir(parents=True, exist_ok=True)
            Path(trace_out).write_text(json.dumps(raw_traces, ensure_ascii=False, indent=2), encoding="utf-8")

    def test_free_engine_rollover_oom_kbd_consistency_and_refuse_mixed_resume(self) -> None:
        proto = load_protocol()
        hdim = max(64, int(proto.snn.n_input_features))
        maps = build_shared_maps(hidden_dim=hdim, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
        with tempfile.TemporaryDirectory() as td:
            for case, fail_delta, is_kbd in (("rollover_then_oom", 3, False), ("no_rollover_oom", 1, False), ("mid_step_kbd", 1, True)):
                d = Path(td) / case
                be = _FakeCompute(hdim)
                cfg = make_free_config(
                    backend_kind=be.backend_kind, sampling_mode=SAMPLING_NATIVE,
                    model_max_ctx=8, chunk_size=4, layer_index=0, proto=proto, maps=maps,
                    enable_layer18_mod=False, decode_seed=21, noise_seed=22, gate_seed=23,
                )
                fs = FreeLifeStore(d)
                st = fs.init_new(
                    run_id=f"r11_{case}", backend_kind=be.backend_kind, is_formal=False,
                    identity=be.identity(), config=cfg,
                    snn_arrays=PlasticSNN(proto.snn, seed=proto.seeds.snn_init).state_arrays(),
                    assoc_arrays=_assoc_to_arrays(CenteredDeltaState.zeros(int(proto.snn.n_neurons), hdim)),
                    decode_rng_state=np.random.PCG64(21).state,
                    noise_rng_state=np.random.PCG64(22).state,
                    gate_rng_state=np.random.PCG64(23).state,
                )
                try:
                    rn = FreeLifeRunner(fs, be, proto, maps, st)
                    rn.perceive_external_text("123456", label="seed", event_id="ev0")
                    rn.generate_until_eos_or_boundary(decision_source="test", external_interrupt_cb=lambda n: "paused_by_user" if n >= 1 else None)
                    if is_kbd:
                        be.model.kbd_on_gen_call = be.model.gen_calls + fail_delta
                        res_k = rn.generate_until_eos_or_boundary(decision_source="test")
                        self.assertEqual(res_k["status"], "paused_by_user")
                    else:
                        be.model.fail_on_gen_call = be.model.gen_calls + fail_delta
                        with self.assertRaises(RuntimeError):
                            rn.generate_until_eos_or_boundary(decision_source="test")
                    pg = json.loads(fs.conn.execute("SELECT value_text FROM meta WHERE key='pending_generation_json'").fetchone()[0])
                    tot_gen = int(fs.conn.execute("SELECT value_text FROM meta WHERE key='total_tokens_generated'").fetchone()[0])
                    ctx_start = int(fs.conn.execute("SELECT value_text FROM meta WHERE key='context_start_abs_pos'").fetchone()[0])
                    ctx_ids = json.loads(fs.conn.execute("SELECT value_text FROM meta WHERE key='active_context_token_ids_json'").fetchone()[0])
                    # Exact consistency: NO stale pending_gen vs drifted context/counter/acc!
                    self.assertEqual(len(pg["emitted_token_ids"]), tot_gen)
                    self.assertEqual(pg["acc_count"], tot_gen)
                    self.assertEqual(pg["ctx_start_abs_pos_at_save"], ctx_start)
                    self.assertEqual(pg["active_ctx_len_at_save"], len(ctx_ids))
                    self.assertEqual(pg["total_tokens_generated_at_save"], tot_gen)
                    if case == "rollover_then_oom":
                        self.assertTrue(pg["non_equivalent_breakpoint"])
                        self.assertFalse(pg["auto_retry_allowed"])
                    elif case == "no_rollover_oom":
                        self.assertFalse(pg["auto_retry_allowed"])

                    # Refuse mixing stale pending_gen with mutated/drifted context on resume!
                    rn.pending_gen["ctx_start_abs_pos_at_save"] = ctx_start + 99
                    with self.assertRaisesRegex(RuntimeError, "pending_gen_context_mismatch"):
                        rn.generate_until_eos_or_boundary(decision_source="test")
                finally:
                    fs.close()

    def test_exact_delegation_chain_no_prefix_guessing_and_quote_negation_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "deleg"
            _eid, sdb = _create_clean_base_home(home)
            ist = InternetStore(home / "internet.sqlite3")
            # Output 1: valid source output
            o1 = ist.record_model_output(
                gen_seq=0, model_kind="test_stub_non_formal", is_formal=False,
                decision_source="quiet_opportunity_non_spike", finish_reason="eos",
                tokens_count=2, active_ctx_tokens=2, perceived_exp_ids=[],
                raw_text="甲乙", context_scope={
                    "stop_cause": "native_eos", "matched_stop_token_id": 2,
                    "stop_source": "tokenizer_eos_token_id", "forced_stop": False,
                    "stop_token_ids_snapshot": [2], "model_kind": "test_stub_non_formal", "is_formal": False,
                },
            )
            sc = sqlite3.connect(str(sdb))
            sc.execute("UPDATE meta SET value_text='1' WHERE key='next_gen_seq'")
            sc.execute(
                "INSERT INTO utterances(gen_seq, started_utc, finished_utc, decision_source, sampling_mode, finish_reason, resumed_from_pause, prefix_len_tokens, output_token_ids_json, raw_output_text, private_text, channel_status, channel_reason, writeback_count, elapsed_sec, hook_json) "
                "VALUES(0, '2026-12-25T10:00:00Z', '2026-12-25T10:00:05Z', 'quiet_opportunity_non_spike', ?, 'eos', 0, 0, '[10,11]', '甲乙', '甲乙', 'private_only', 'ok', 2, 1.0, ?)",
                (SAMPLING_NATIVE, json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False})),
            )
            # Case A: Verbatim request starting with "引用" (MUST NOT be blocked by keyword heuristic when legitimately emitted!)
            r_quote_ok, _ = ist.submit_explicit_request(
                origin="subject_explicit_channel", requester="subj",
                verbatim_text="引用：请原样保存这句话，不要改字",
                source_event_ref=f"output_{o1}",
                emit_action="subject_out_of_band_send",
                correlation_key="corr_quote_1",
            )
            rc_ok, _ = ist.record_assistant_receipt(
                request_id=r_quote_ok, executor="asst", status="ok", delegation_mode="whole_task",
                sources=[], verbatim_quotes=[], findings_text="已原样保存", uncertainties=[],
                not_consumed_by_9b=False, correlation_key="corr_quote_1",
            )
            sha_ok = _sha_text("已原样保存")
            exp_reply = ist.record_experience(
                lane="subject", action_kind="receipt_delivery", snapshot_id=None,
                url="", title="回执", scroll_offset=0, viewport_chars=5, total_chars=5,
                visible_text="已原样保存", selected={"receipt_id": rc_ok, "content_sha256": sha_ok},
                unselected_candidates=[], change_status="new", diff_summary="", consumed_by_subject=True, note="exact",
            )
            sc.execute(
                "INSERT INTO external_events(event_id, source_file, received_utc, label, text, total_tokens, consumed_tokens, status) "
                "VALUES(?, 'receipt', '2026-12-25T10:01:00Z', 'receipt_delivery', '已原样保存', 3, 3, 'consumed')",
                (f"web_exp_{exp_reply}",),
            )
            sc.commit()
            # Later output consuming reply_exp_id in pre_gen_effective_active_ctx_exp_ids
            ist.record_model_output(
                gen_seq=1, model_kind="test_stub_non_formal", is_formal=False,
                decision_source="post_event", finish_reason="eos",
                tokens_count=2, active_ctx_tokens=5, perceived_exp_ids=[exp_reply],
                raw_text="丙丁", context_scope={
                    "pre_gen_effective_active_ctx_exp_ids": [exp_reply],
                    "stop_cause": "native_eos", "matched_stop_token_id": 2,
                    "stop_source": "tokenizer_eos_token_id", "forced_stop": False,
                    "stop_token_ids_snapshot": [2], "model_kind": "test_stub_non_formal", "is_formal": False,
                },
            )
            sc.execute("UPDATE meta SET value_text='2' WHERE key='next_gen_seq'")
            sc.execute(
                "INSERT INTO utterances(gen_seq, started_utc, finished_utc, decision_source, sampling_mode, finish_reason, resumed_from_pause, prefix_len_tokens, output_token_ids_json, raw_output_text, private_text, channel_status, channel_reason, writeback_count, elapsed_sec, hook_json) "
                "VALUES(1, '2026-12-25T10:02:00Z', '2026-12-25T10:02:05Z', 'post_event', ?, 'eos', 0, 3, '[12,13]', '丙丁', '丙丁', 'private_only', 'ok', 2, 1.0, ?)",
                (SAMPLING_NATIVE, json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False})),
            )
            sc.commit(); sc.close()

            # Case B: No emit action -> opportunity_not_provided
            r_no_opp, _ = ist.submit_explicit_request(origin="subject_explicit_channel", requester="subj", verbatim_text="查一下", source_event_ref=f"output_{o1}")
            # Case C: Expired request
            r_exp, _ = ist.submit_explicit_request(
                origin="subject_explicit_channel", requester="subj", verbatim_text="过期请求",
                source_event_ref=f"output_{o1}", emit_action="subject_out_of_band_send",
                correlation_key="corr_exp", expires_utc="2000-01-01T00:00:00Z",
            )
            # Case D: Receipt marked not_consumed_by_9b=1 yet experience_events consumed it -> contradiction!
            r_con, _ = ist.submit_explicit_request(
                origin="subject_explicit_channel", requester="subj", verbatim_text="矛盾请求",
                source_event_ref=f"output_{o1}", emit_action="subject_out_of_band_send", correlation_key="corr_con",
            )
            rc_con, _ = ist.record_assistant_receipt(
                request_id=r_con, executor="asst", status="ok", delegation_mode="whole_task",
                sources=[], verbatim_quotes=[], findings_text="矛盾结果", uncertainties=[],
                not_consumed_by_9b=True, correlation_key="corr_con",
            )
            ist.record_experience(
                lane="subject", action_kind="receipt_delivery", snapshot_id=None,
                url="", title="矛盾", scroll_offset=0, viewport_chars=4, total_chars=4,
                visible_text="矛盾结果", selected={"receipt_id": rc_con, "content_sha256": _sha_text("矛盾结果")},
                unselected_candidates=[], change_status="new", diff_summary="", consumed_by_subject=True, note="con",
            )
            ist.close()

            rep = verify_release_from_runtime_paths(home, target_mode="research_closeout")
            by_id = {x["request_id"]: x for x in rep["delegation_chain_audit"]}
            # Quote/negation prefix passed ALL 6 layers! (not counted as formal autonomous positive because stub DB)
            for k in ("layer1_authorized_exact", "layer2_request_after_valid_source_output", "layer3_inbox_delivered", "layer4_executed_verified", "layer5_delivered_content_exact", "layer6_entered_subsequent_effective_range", "subsequent_text_generated"):
                self.assertTrue(by_id[r_quote_ok][k], f"{k}: {by_id[r_quote_ok]}")
            self.assertFalse(by_id[r_quote_ok]["counts_as_autonomous_positive"])
            self.assertEqual(by_id[r_no_opp]["opportunity_status"], "opportunity_not_provided")
            self.assertFalse(by_id[r_no_opp]["layer1_authorized_exact"])
            self.assertFalse(by_id[r_exp]["layer1_authorized_exact"])
            self.assertTrue(by_id[r_con]["not_consumed_flag_contradiction"])
            self.assertFalse(by_id[r_con]["layer5_delivered_content_exact"])
            self.assertEqual(rep["denominators"]["autonomous_positives"], 0)

    def test_isolated_life_v1_honesty_and_no_default_revision_backfill(self) -> None:
        iso_cli = (R14_ROOT / "isolated_life_v1" / "cli.py").read_text(encoding="utf-8")
        # Factually preserve: old isolated_life_v1/cli.py still allows `--backend formal`!
        self.assertIn('if args.backend != "formal":', iso_cli)
        # Mainline island_internet does NOT import isolated_life_v1/cli.py
        for name in ("cli.py", "runtime.py", "model_bridge.py", "release_gate_r6.py", "run_web14_yi9b.py"):
            src = (PKG / name).read_text(encoding="utf-8")
            self.assertNotIn("from isolated_life_v1 import cli", src)
            self.assertNotIn("import isolated_life_v1.cli", src)
        # No silent default ALLOWED_REVISION backfill in cli.py / run_web14_yi9b.py
        cli_src = (PKG / "cli.py").read_text(encoding="utf-8")
        self.assertNotIn("default=ALLOWED_REVISION", cli_src)
        self.assertIn('"run_mode": "finite_batch"', cli_src)
        self.assertIn("paused_with_pending_work", cli_src)
        rw_src = (PKG / "run_web14_yi9b.py").read_text(encoding="utf-8")
        self.assertNotIn("default=ALLOWED_REVISION", rw_src)

    def test_single_change_matrix_both_modes_cli_and_http(self) -> None:
        cli_py = PKG / "cli.py"
        matrix_out = os.environ.get("ZB_R11_MATRIX_OUT")
        raw_matrix: dict = {}
        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            base = troot / "base"
            _eid, sdb_b = _create_clean_base_home(base)
            _add_5042_segments(base, sdb_b, drop_third=False)

            def _eval_home(name: str, h: Path) -> dict:
                res_entry: dict = {}
                for mode in ("release", "research_closeout"):
                    st_dir = troot / f"stage_{name}_{mode}"
                    pr = subprocess.run(
                        [sys.executable, "-B", "-X", "utf8", str(cli_py), "pre-publish", "--home", str(h), "--out", str(st_dir), "--target-mode", mode],
                        capture_output=True, text=True,
                    )
                    parsed = json.loads(pr.stdout)
                    res_entry[mode] = {
                        "rc": pr.returncode,
                        "verdict": parsed["verdict"],
                        "release_allowed": parsed["release_allowed"],
                        "closeout_allowed": parsed["closeout_allowed"],
                        "real_machine_release_allowed": parsed["real_machine_release_allowed"],
                        "deferred_technical_pause": parsed["deferred_technical_pause"],
                        "is_fault": parsed["is_fault"],
                        "integrity_issues": parsed["integrity_issues"],
                        "critical_failures": parsed["critical_failures"],
                        "closeout_failures": parsed["closeout_failures"],
                        "stage_exists": st_dir.exists(),
                    }
                res_entry["health_http"] = compute_health_from_home(h, process_alive=True)
                return res_entry

            # 0) Clean baseline: closeout allowed with release_allowed=False; release blocked!
            clean_res = _eval_home("clean_baseline", base)
            raw_matrix["clean_baseline"] = clean_res
            self.assertEqual(clean_res["research_closeout"]["rc"], 0)
            self.assertTrue(clean_res["research_closeout"]["closeout_allowed"])
            self.assertFalse(clean_res["research_closeout"]["release_allowed"])
            self.assertFalse(clean_res["research_closeout"]["real_machine_release_allowed"])
            self.assertEqual(clean_res["release"]["rc"], 3)
            self.assertFalse(clean_res["release"]["release_allowed"])
            self.assertFalse(clean_res["release"]["stage_exists"])

            # 1) Normal technical pause deferral (NOT fault!)
            h_tp = _copy_home(base, troot / "tech_pause")
            ic = sqlite3.connect(str(h_tp / "internet.sqlite3"))
            ic.execute("UPDATE runtime_state SET value_text='1' WHERE key='pause_requested'")
            ic.commit(); ic.close()
            sc = sqlite3.connect(str(h_tp / "subject" / "free_life.sqlite3"))
            sc.execute("UPDATE meta SET value_text=? WHERE key='pending_generation_json'", (json.dumps({"gen_seq": 1, "emitted_token_ids": [1], "pause_reason": "machine_wall_limit"}),))
            sc.commit(); sc.close()
            tp_res = _eval_home("technical_pause_deferred", h_tp)
            raw_matrix["technical_pause_deferred"] = tp_res
            self.assertTrue(tp_res["health_http"]["technical_pause_deferred"])
            self.assertFalse(tp_res["health_http"]["alarm"])
            # r13 contract update (r12 original frozen in audit_r13_14/frozen_r12_backup):
            # valid paused/in-flight state MUST defer research_closeout without writing a success report!
            self.assertEqual(tp_res["research_closeout"]["rc"], 3)
            self.assertEqual(tp_res["research_closeout"]["verdict"], "DEFER_RESEARCH_CLOSEOUT_INCOMPLETE")
            self.assertFalse(tp_res["research_closeout"]["is_fault"])
            self.assertFalse(tp_res["research_closeout"]["closeout_allowed"])
            self.assertFalse(tp_res["research_closeout"]["release_allowed"])
            self.assertFalse(tp_res["research_closeout"]["stage_exists"])

            # Manifest-level pure technical pause -> DEFER_RELEASE_TECHNICAL_PAUSE (is_fault=False)
            m_pause = {
                "is_formal": True,
                "identity": {"repo_id": "01-ai/Yi-1.5-9B", "revision": "80d5471b1eae28beae33e06eadbd4b48e74d4ce1", "active_adapter": "v18", "active_adapters": ["v18"], "verified_on_loaded_object": True, "external_trusted_manifest_verified": True, "manifest_matches_runtime": True, "quantization": "nf4", "load_in_4bit": True, "bnb_4bit_use_double_quant": True, "filled_missing_with_defaults": False, "stub_backend": False},
                "limits": {"total_expr_token_cap": None, "per_call_token_cap": None, "hourly_call_cap": None, "cooldown_ticks": 0, "requires_manual_budget_refill": False},
                "io_integrity": {"silent_head_truncation_enabled": False, "hidden_stop_strings_present": False, "unexplained_raw_vs_writeback_loss_count": 0, "length_masked_as_stop_count": 0, "unverified_stop_labeled_eos_count": 0, "false_consumed_without_perception_count": 0},
                "state_integrity": {"declared_seeds": {"decode_seed_init": 1, "noise_seed_init": 2, "gate_seed_init": 3}, "effective_seeds": {"decode_seed_init": 1, "noise_seed_init": 2, "gate_seed_init": 3}, "dropped_state_on_restart": False, "dropped_receipt_count": 0, "fake_success_on_error_count": 0},
                "health": {"process_alive": True, "open_lm_demands": 1, "consecutive_failures": 0, "last_verified_lm_ok_utc": None, "failure_reason_recorded": True, "technical_pause_deferred": True},
                "evidence": {"complete_denominators": True, "unverified_claims": False, "autonomous_positives": 0, "real_model_calls_count": 1, "simulated_benchmark": False},
            }
            vp = evaluate_release_manifest(m_pause, target_mode="release")
            self.assertEqual(vp["verdict"], "DEFER_RELEASE_TECHNICAL_PAUSE")
            self.assertFalse(vp["is_fault"])
            self.assertFalse(vp["release_allowed"])
            m_zero = json.loads(json.dumps(m_pause))
            m_zero["health"].update({"open_lm_demands": 0, "technical_pause_deferred": False})
            m_zero["evidence"]["real_model_calls_count"] = 0
            vz = evaluate_release_manifest(m_zero, target_mode="release")
            self.assertEqual(vz["verdict"], "BLOCK_RELEASE")
            self.assertFalse(vz["release_allowed"])
            m_sim = json.loads(json.dumps(m_zero))
            m_sim["evidence"].update({"real_model_calls_count": 1, "simulated_benchmark": True})
            self.assertFalse(evaluate_release_manifest(m_sim, target_mode="release")["release_allowed"])

            # 2) Single-change defect matrix (EVERY mutation checked for exact issue + rc=3 in BOTH modes!)
            def _m_dual_id(h: Path):
                ic = sqlite3.connect(str(h / "internet.sqlite3"))
                ic.execute("UPDATE runtime_state SET value_text='WRONG_SUBJ_RUN' WHERE key='subject_run_id'")
                ic.commit(); ic.close()

            def _m_out_mk(h: Path):
                ic = sqlite3.connect(str(h / "internet.sqlite3"))
                ic.execute("UPDATE model_outputs SET model_kind='mixed_other_backend' WHERE output_id=1")
                ic.commit(); ic.close()

            def _m_out_formal(h: Path):
                ic = sqlite3.connect(str(h / "internet.sqlite3"))
                ic.execute("UPDATE model_outputs SET is_formal=1 WHERE output_id=1")
                ic.commit(); ic.close()

            def _m_orphan(h: Path):
                ist = InternetStore(h / "internet.sqlite3")
                ist.record_model_output(
                    gen_seq=99, model_kind="test_stub_non_formal", is_formal=False,
                    decision_source="orphan", finish_reason="eos", tokens_count=1, active_ctx_tokens=1,
                    perceived_exp_ids=[], raw_text="孤", context_scope={"stop_cause": "native_eos", "matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False, "stop_token_ids_snapshot": [2]},
                )
                ist.close()

            def _m_missing_stop_keys(h: Path):
                ic = sqlite3.connect(str(h / "internet.sqlite3"))
                ic.execute("UPDATE model_outputs SET context_scope_json='{}' WHERE output_id=4")
                ic.commit(); ic.close()

            def _m_hung_zero(h: Path):
                ic = sqlite3.connect(str(h / "internet.sqlite3"))
                ic.execute("DELETE FROM model_outputs")
                ic.commit(); ic.close()
                sc = sqlite3.connect(str(h / "subject" / "free_life.sqlite3"))
                sc.execute("DELETE FROM utterances")
                sc.execute("UPDATE meta SET value_text='{\"gen_seq\":0,\"emitted_token_ids\":[1]}' WHERE key='pending_generation_json'")
                sc.commit(); sc.close()

            def _m_partial_pending_unpaused(h: Path):
                ist = InternetStore(h / "internet.sqlite3")
                ist.enqueue_pending_subject(original_exp_id=1, action_kind="open_url", title="基页", perception_text="你好世界")
                ist.conn.execute("UPDATE pending_subject_queue SET status='partial_pending', consumed_tokens=1, total_tokens=4 WHERE original_exp_id=1")
                ist.conn.commit(); ist.close()

            def _m_fault_halted(h: Path):
                sc = sqlite3.connect(str(h / "subject" / "free_life.sqlite3"))
                sc.execute("UPDATE meta SET value_text='failed_halted' WHERE key='run_state'")
                sc.commit(); sc.close()

            def _m_zero_demand_err(h: Path):
                sc = sqlite3.connect(str(h / "subject" / "free_life.sqlite3"))
                sc.execute("INSERT INTO external_events(event_id, source_file, received_utc, label, text, status, error) VALUES('e_err','x','2026-12-25T10:00:00Z','l','t','error','boom')")
                sc.commit(); sc.close()

            def _m_drop_third(h: Path):
                ic = sqlite3.connect(str(h / "internet.sqlite3"))
                ic.execute("DELETE FROM model_outputs WHERE tokens_count=4")
                ic.commit(); ic.close()

            def _m_hook_mismatch(h: Path):
                sc = sqlite3.connect(str(h / "subject" / "free_life.sqlite3"))
                sc.execute("UPDATE utterances SET hook_json='{\"matched_stop_token_id\":999,\"stop_source\":\"tokenizer_eos_token_id\",\"forced_stop\":false}' WHERE gen_seq=0")
                sc.commit(); sc.close()

            def _m_dropped_receipt(h: Path):
                ic = sqlite3.connect(str(h / "internet.sqlite3"))
                ic.execute("INSERT INTO explicit_requests(request_id, created_utc, origin, requester, source_event_ref, verbatim_text, delegation_mode, status, idempotency_key, consumed_by_subject, emit_action, correlation_key, expires_utc) VALUES('r_drop','2026-12-25T10:01:00Z','subject_explicit_channel','s','output_1','hi','whole_task','completed','k_drop',0,'subject_out_of_band_send','c1','')")
                ic.commit(); ic.close()

            mutations = [
                ("dual_db_run_id_mismatch", _m_dual_id, "cross_db_run_id_mismatch"),
                ("per_output_backend_mismatch", _m_out_mk, "per_output_backend_kind_mismatch"),
                ("per_output_is_formal_mismatch", _m_out_formal, "per_output_is_formal_mismatch"),
                ("orphan_model_output", _m_orphan, "orphan_model_output_missing_utterance"),
                ("missing_stop_evidence_keys", _m_missing_stop_keys, "missing_stop_evidence_keys"),
                ("hung_zero_success_p_cnt0", _m_hung_zero, "hung_zero_success"),
                ("partial_pending_unpaused", _m_partial_pending_unpaused, "partial_pending_unpaused"),
                ("fault_halted", _m_fault_halted, "runtime_fault_halted"),
                ("zero_demand_consec_err", _m_zero_demand_err, "consecutive_failures_no_open_demand"),
                ("dropped_third_segment_5_0_2", _m_drop_third, "segment_gap_or_overlap"),
                ("hook_eos_mismatch", _m_hook_mismatch, "cross_db_hook_eos_mismatch"),
                ("dropped_receipt", _m_dropped_receipt, "dropped_receipt_count"),
            ]
            for name, fn, expected_token in mutations:
                mh = _copy_home(base, troot / f"m_{name}")
                fn(mh)
                er = _eval_home(name, mh)
                raw_matrix[name] = er
                self.assertEqual(er["release"]["rc"], 3, name)
                self.assertEqual(er["research_closeout"]["rc"], 3, name)
                self.assertFalse(er["release"]["release_allowed"], name)
                self.assertFalse(er["research_closeout"]["closeout_allowed"], name)
                self.assertFalse(er["research_closeout"]["release_allowed"], name)
                blob = json.dumps(er, ensure_ascii=False)
                self.assertIn(expected_token, blob, f"{name} missing expected reason {expected_token}")

            # 3) Real loopback HTTP /api/health & /api/outputs cross-byte UTF-8 cumulative decode test!
            h_http = _copy_home(base, troot / "http_utf8")
            ist_h = InternetStore(h_http / "internet.sqlite3")
            ist_h.record_model_output(
                gen_seq=5, model_kind="test_stub_non_formal", is_formal=False,
                decision_source="resume", finish_reason="eos", tokens_count=1, active_ctx_tokens=2,
                perceived_exp_ids=[], raw_text="\ufffd好",
                context_scope={
                    "full_decoded_exact": "你好",
                    "full_decoded_exact_sha256": _sha_text("你好"),
                    "partial_decode_utf8_split_detected": True,
                    "stop_cause": "native_eos", "matched_stop_token_id": 2,
                    "stop_source": "tokenizer_eos_token_id", "forced_stop": False,
                    "stop_token_ids_snapshot": [2],
                },
            )
            ist_h.close()
            rt_h = IslandInternetRuntime(h_http, rng_seed=7)
            srv, _tok = create_server(rt_h, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                page_html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode("utf-8")
                outputs_json = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/outputs", timeout=5).read().decode("utf-8"))
                health_json = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5).read().decode("utf-8"))
                self.assertIn("full_decoded_exact", page_html)
                self.assertIn("跨字节分片", page_html)
                self.assertIn("暂缓验收", page_html)
                top = outputs_json["items"][0]
                self.assertEqual(top["full_decoded_exact"], "你好")
                self.assertEqual(top["delta_raw_text"], "\ufffd好")
                self.assertTrue(top["partial_decode_utf8_split_detected"])
                raw_matrix["http_utf8_and_health"] = {"health": health_json, "output_top": top}
            finally:
                srv.shutdown()
                srv.server_close()
                rt_h.close()

        if matrix_out:
            Path(matrix_out).parent.mkdir(parents=True, exist_ok=True)
            Path(matrix_out).write_text(json.dumps(raw_matrix, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
