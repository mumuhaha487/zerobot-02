"""Targeted regression tests for r10 audit findings (no_model_engineering_test)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14_ROOT = PKG.parent
FREE_ROOT = R14_ROOT / "island_free_life"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(PKG), str(R14_ROOT), str(FREE_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from free_engine import FreeLifeStore, _assoc_to_arrays, make_free_config  # type: ignore
from internet_store import InternetStore  # type: ignore
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from release_gate_r6 import (
    compute_health_from_home,
    format_output_with_cause,
    verify_release_from_runtime_paths,
)
from runtime import IslandInternetRuntime  # type: ignore
from scene_memory import CenteredDeltaState  # type: ignore
from server import create_server  # type: ignore
from yi9b_guard import (  # type: ignore
    ALLOWED_REPO_ID,
    ALLOWED_REVISION,
    DisallowedBackboneError,
    EXPECTED_WEIGHT_SHARDS,
    require_adapter_for_formal,
    verify_loaded_runtime_object,
    verify_yi9b_base_dir,
)


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _write_valid_safetensors(path: Path) -> None:
    hdr = json.dumps({"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8)


def _build_clean_baseline(home: Path, *, with_intact_pair: bool = True) -> tuple[int, Path]:
    """Single clean dual-DB baseline built via real FreeLifeStore/make_free_config/PCG64."""
    home.mkdir(parents=True, exist_ok=True)
    subj_dir = home / "subject"
    proto = load_protocol()
    maps = build_shared_maps(hidden_dim=16, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    cfg = make_free_config(
        backend_kind="test_stub_non_formal",
        sampling_mode="native_eos_only",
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
    snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
    assoc = CenteredDeltaState.zeros(int(proto.snn.n_neurons), 16)
    ident = {"backend_kind": "test_stub_non_formal", "is_formal": False}
    fs = FreeLifeStore(subj_dir)
    fst = fs.init_new(
        run_id="r10_clean_baseline",
        backend_kind="test_stub_non_formal",
        is_formal=False,
        identity=ident,
        config=cfg,
        snn_arrays={k: getattr(snn, k) for k in ("w_rec", "input_weights", "v_mem", "refractory", "last_spikes", "pre_trace", "post_trace", "r_trace")},
        assoc_arrays=_assoc_to_arrays(assoc),
        decode_rng_state=np.random.PCG64(141001).state,
        noise_rng_state=np.random.PCG64(141501).state,
        gate_rng_state=np.random.PCG64(141901).state,
    )
    fs.close()

    st = InternetStore(home / "internet.sqlite3")
    st.set_state("backend_kind", "test_stub_non_formal")
    st.set_state("is_formal", "0")
    st.set_state("subject_run_id", str(fst["run_id"]))
    st.bind_run_genesis_nonce(str(fst["run_id"]), str(fst["run_genesis_nonce"]))
    st.set_state("model_identity_json", json.dumps(ident))
    st.set_state("effective_seeds_json", json.dumps({"decode_seed_init": 141001, "noise_seed_init": 141501, "gate_seed_init": 141901}, sort_keys=True))
    eid = st.record_experience(
        lane="subject", action_kind="open_url", snapshot_id=None,
        url="https://www.tangshuang.net/base", title="基准页",
        scroll_offset=0, viewport_chars=8, total_chars=8, visible_text="基准客观内容",
        selected={}, unselected_candidates=[], change_status="new", diff_summary="",
        consumed_by_subject=bool(with_intact_pair), note="ok" if with_intact_pair else "unperceived",
    )
    st.close()
    sdb = subj_dir / "free_life.sqlite3"
    if with_intact_pair:
        sc = sqlite3.connect(str(sdb))
        sc.execute(
            "INSERT INTO external_events(event_id, source_file, received_utc, label, text, total_tokens, consumed_tokens, status, error) "
            "VALUES(?, '', '2026-12-25T12:00:00Z', 'open_url', '基准客观内容', 5, 5, 'consumed', '')",
            (f"web_exp_{eid}",),
        )
        sc.commit()
        sc.close()
    return eid, sdb


def _copy_home(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _write_5_0_4_2_segments(home: Path, sdb: Path, *, drop_third: bool = False) -> None:
    """Write a 4-segment (5 + 0 + 4 + 2 = 11 tokens) generation and matching terminal utterance."""
    all_11 = list(range(10, 21))
    segs = [
        (0, all_11[:5], "machine_wall_limit", None, "machine_wall_limit", True),
        (5, all_11[:5], "machine_wall_limit", None, "machine_wall_limit", True),
        (5, all_11[:9], "machine_wall_limit", None, "machine_wall_limit", True),
        (9, all_11[:11], "eos", 2, "tokenizer_eos_token_id", False),
    ]
    if drop_third:
        segs = [segs[0], segs[1], segs[3]]
    st = InternetStore(home / "internet.sqlite3")
    for p_len, prefix_ids, fin, mtok, ssrc, fstop in segs:
        d_ids = prefix_ids[p_len:]
        t_sha = _sha256_text(json.dumps(prefix_ids))
        d_sha = _sha256_text(json.dumps(d_ids))
        full_txt = "".join(chr(65 + (i % 20)) for i in prefix_ids)
        d_txt = "".join(chr(65 + (i % 20)) for i in d_ids)
        src_lbl = "quiet_opportunity_non_spike" if p_len == 0 else f"technical_pause_resume|resumed_from_{p_len}"
        sc_obj = {
            "prev_ids_len": p_len,
            "total_token_ids_len": len(prefix_ids),
            "total_token_ids_sha256": t_sha,
            "delta_token_ids": d_ids,
            "delta_token_ids_sha256": d_sha,
            "full_decoded_exact": full_txt,
            "full_decoded_exact_sha256": _sha256_text(full_txt),
            "matched_stop_token_id": mtok,
            "stop_source": ssrc,
            "forced_stop": fstop,
            "stop_token_ids_snapshot": [2],
            "stop_cause": "native_eos" if fin == "eos" else fin,
            "eos_token_id_verified": (fin == "eos"),
        }
        st.record_model_output(
            gen_seq=0, model_kind="test_stub_non_formal", is_formal=False,
            decision_source=src_lbl, finish_reason=fin, tokens_count=len(d_ids),
            active_ctx_tokens=len(prefix_ids), perceived_exp_ids=[], raw_text=d_txt, context_scope=sc_obj,
        )
    st.close()
    full_11 = "".join(chr(65 + (i % 20)) for i in all_11)
    hook = json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False, "eos_token_id_matched": True, "stop_token_ids_snapshot": [2]})
    sc = sqlite3.connect(str(sdb))
    sc.execute(
        "INSERT INTO utterances VALUES(0,'2026-12-25T12:00:00Z','2026-12-25T12:00:05Z','quiet_opportunity_non_spike','native_eos_only','eos',1,0,?,?,?,'private_only','none',11,5.0,?)",
        (json.dumps(all_11), full_11, full_11, hook),
    )
    sc.execute("UPDATE meta SET value_text='1' WHERE key='next_gen_seq'")
    sc.execute("UPDATE meta SET value_text='11' WHERE key='total_tokens_generated'")
    sc.commit()
    sc.close()


class TestR10AuditFixes(unittest.TestCase):
    def test_segments_5_0_4_2_never_drop_third_and_dedup_exact_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rt = IslandInternetRuntime(Path(tmp) / "home")
            try:
                all_11 = list(range(10, 21))
                seq = [
                    (0, all_11[:5], "machine_wall_limit", None, "machine_wall_limit", True),
                    (5, all_11[:5], "machine_wall_limit", None, "machine_wall_limit", True),
                    (5, all_11[:5], "machine_wall_limit", None, "machine_wall_limit", True),  # exact duplicate retry!
                    (5, all_11[:9], "machine_wall_limit", None, "machine_wall_limit", True),  # MUST NOT be dropped!
                    (9, all_11[:11], "eos", 2, "tokenizer_eos_token_id", False),
                ]
                state = {"idx": 0}

                class _Runner:
                    active_context_ids = [1] * 20
                    context_start_abs_pos = 0
                    next_gen_seq = 0

                    @property
                    def pending_gen(self):
                        i = state["idx"]
                        return None if i == 0 else {"gen_seq": 0, "emitted_token_ids": seq[i][1][: seq[i][0]]}

                    def generate_until_eos_or_boundary(self, **kw):
                        p, ids, fin, mtok, ssrc, fstop = seq[state["idx"]]
                        state["idx"] += 1
                        return {
                            "gen_seq": 0, "finish_reason": fin, "matched_stop_token_id": mtok,
                            "stop_source": ssrc, "forced_stop": fstop, "stop_token_ids_snapshot": [2],
                            "output_token_ids": ids, "raw_output_text": "".join(chr(65 + (x % 20)) for x in ids),
                        }

                class _Tok:
                    backend_kind = "test_stub_non_formal"
                    is_formal = False

                    def decode_tokens(self, ids: list[int]) -> str:
                        return "".join(chr(65 + (x % 20)) for x in ids)

                rt._runner = _Runner()
                rt._backend = _Tok()
                res = [rt._run_and_record_generation(decision_source="technical_pause_resume", per_gen_wall_sec=5.0) for _ in range(5)]
                self.assertFalse(res[0]["dedup_reused"])
                self.assertFalse(res[1]["dedup_reused"])
                self.assertTrue(res[2]["dedup_reused"])  # exact 5->5 retry deduped
                self.assertFalse(res[3]["dedup_reused"])  # 5->9 (+4 tokens) PRESERVED!
                self.assertEqual(res[3]["tokens"], 4)
                self.assertFalse(res[4]["dedup_reused"])
                self.assertEqual(res[4]["tokens"], 2)
                rows = rt.store.conn.execute("SELECT tokens_count FROM model_outputs ORDER BY output_id").fetchall()
                self.assertEqual([int(r["tokens_count"]) for r in rows], [5, 0, 4, 2])
            finally:
                rt.close()

    def test_pause_stop_clear_stop_ui_cli_and_no_fetch_or_rng_draw(self) -> None:
        cli_py = PKG / "cli.py"
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            calls = {"fetch": 0}

            class _NoFetch:
                allowed_hosts = frozenset({"www.tangshuang.net"})

                def fetch(self, *a, **kw):
                    calls["fetch"] += 1
                    raise AssertionError("MUST NOT fetch while paused/stopped!")

            rt = IslandInternetRuntime(home, fetcher=_NoFetch(), rng_seed=42)
            try:
                rng_before = json.dumps(rt._rng.bit_generator.state, sort_keys=True)
                rt.request_stop()
                rt.request_pause()
                self.assertEqual(rt.store.get_state("status"), "stopped")  # stop NOT downgraded to paused!
                rt.clear_pause()
                self.assertEqual(rt.store.get_state("status"), "stopped")  # clear_pause NEVER overwrites stopped->idle!
                self.assertEqual(rt.refresh_sources()["status"], "blocked_by_user_control")
                self.assertEqual(rt.serendipity_encounter(lane="subject")["rng_drawn"], False)
                self.assertEqual(calls["fetch"], 0)
                self.assertEqual(json.dumps(rt._rng.bit_generator.state, sort_keys=True), rng_before)

                # Real UI endpoint `/api/control/clear-stop` explicitly releases stop (keeps pause until cleared!)
                srv, csrf = create_server(rt, host="127.0.0.1", port=0)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/control/clear-stop",
                        data=b"{}",
                        headers={"Content-Type": "application/json", "X-Island-Token": csrf},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        d = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(d["stop_requested"], "0")
                finally:
                    srv.shutdown()
                    srv.server_close()

                # Real CLI `clear-stop`
                rt.request_stop()
            finally:
                rt.close()
            p_cs = subprocess.run([sys.executable, "-B", "-X", "utf8", str(cli_py), "clear-stop", "--home", str(home)], capture_output=True, text=True)
            self.assertEqual(p_cs.returncode, 0, p_cs.stderr)
            self.assertEqual(json.loads(p_cs.stdout)["stop_requested"], "0")

    def test_perception_interrupt_keeps_cursor_for_direct_and_queued(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rt = IslandInternetRuntime(Path(tmp) / "home")
            try:
                class _MidPauseRunner:
                    def __init__(self) -> None:
                        self.pending_gen = None
                        self.context_start_abs_pos = 0
                        self.active_context_ids = [1]
                        self.first = True

                    def perceive_external_text(self, text: str, *, event_id: str | None = None, **kw):
                        if self.first:
                            self.first = False
                            return {"ok": False, "paused": True, "pause_reason": "machine_wall_limit", "event_id": event_id, "consumed_tokens": 3, "total_tokens": 8}
                        self.active_context_ids.extend([9] * 8)
                        return {"ok": True, "paused": False, "tokens": 8, "spikes": 0}

                    def decide_opportunity(self, **kw):
                        return {"gate_opened": False, "decision_source": "no_call"}

                r = _MidPauseRunner()
                rt._runner = r
                ev = rt._record_and_optionally_perceive(
                    lane="subject", action_kind="open_url", snap_id=None, snap=None,
                    url="https://www.tangshuang.net/cur", title="游标页", full_text="一二三四五六七八",
                    scroll_offset=0, viewport_chars=700, selected={}, unselected_candidates=[], note="cur",
                )
                self.assertTrue(ev["partial_pending"])
                self.assertEqual(ev["consumed_tokens_cursor"], 3)
                self.assertEqual(ev["total_tokens"], 8)
                q_row = rt.store.conn.execute("SELECT status, consumed_tokens, total_tokens FROM pending_subject_queue WHERE original_exp_id=?", (ev["exp_id"],)).fetchone()
                self.assertEqual((q_row["status"], q_row["consumed_tokens"], q_row["total_tokens"]), ("partial_pending", 3, 8))
                # Resume drain continues cleanly from partial_pending -> consumed!
                qd = rt.drain_pending_subject_queue()
                self.assertEqual(qd["consumed_exp_ids"], [ev["exp_id"]])
            finally:
                rt.close()

    def test_true_two_process_fixed_cache_root_resume(self) -> None:
        worker = HERE / "_r10_cross_proc_worker.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "xp_run"
            p1 = subprocess.run([sys.executable, "-B", "-X", "utf8", str(worker), "phase1", str(out_dir)], capture_output=True, text=True)
            self.assertEqual(p1.returncode, 0, p1.stdout + p1.stderr)
            d1 = json.loads(p1.stdout)
            p2 = subprocess.run([sys.executable, "-B", "-X", "utf8", str(worker), "phase2", str(out_dir)], capture_output=True, text=True)
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            d2 = json.loads(p2.stdout)
            self.assertNotEqual(d1["pid"], d2["pid"])
            self.assertEqual(d1["hf_home"], d2["hf_home"])
            self.assertTrue(d1["hf_home"].endswith("_hf_cache\\_hf_home") or d1["hf_home"].endswith("_hf_cache/_hf_home"))
            self.assertEqual(d1["mode"], "created")
            self.assertEqual(d2["mode"], "resumed")
            self.assertEqual(d1["run_id"], d2["run_id"])
            self.assertEqual(d2["reconciled_exp_ids"], [d1["exp_id"]])

    def test_import_relay_blocks_self_claimed_origin_and_5layer_delegation_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            home = troot / "deleg_home"
            _build_clean_baseline(home, with_intact_pair=True)
            rt = IslandInternetRuntime(home)
            try:
                bad_relay = troot / "bad_relay.json"
                bad_relay.write_text(json.dumps({
                    "task_id": "FAKE-SUBJ-01",
                    "origin": "subject_explicit_channel",
                    "requester": "pretend_9b",
                    "original_request_verbatim": "假装本人发出的请求",
                }), encoding="utf-8")
                with self.assertRaises(ValueError):
                    rt.ingest_relay_receipt(bad_relay)

                # Test 5-layer audit cases: retracted, quote, unrelated ref, undelivered, reply_not_in_ctx
                o1 = rt.store.record_model_output(
                    gen_seq=0, model_kind="test_stub_non_formal", is_formal=False,
                    decision_source="quiet_opportunity_non_spike", finish_reason="stop",
                    tokens_count=2, active_ctx_tokens=2, perceived_exp_ids=[], raw_text="原文",
                    context_scope={"stop_cause": "stop_unverified"},
                )
                r_ret, _ = rt.store.submit_explicit_request(origin="subject_explicit_channel", requester="s", verbatim_text="算了别查", source_event_ref=f"output_{o1}")
                rt.store.conn.execute("UPDATE explicit_requests SET status='retracted' WHERE request_id=?", (r_ret,))
                r_qte, _ = rt.store.submit_explicit_request(origin="subject_explicit_channel", requester="s", verbatim_text="假设我说查一下", source_event_ref=f"output_{o1}")
                r_unr, _ = rt.store.submit_explicit_request(origin="subject_explicit_channel", requester="s", verbatim_text="查一下", source_event_ref="output_9999")
                r_und, _ = rt.store.submit_explicit_request(origin="subject_explicit_channel", requester="s", verbatim_text="查这个", source_event_ref=f"output_{o1}")
                r_noin, _ = rt.store.submit_explicit_request(origin="subject_explicit_channel", requester="s", verbatim_text="再查", source_event_ref=f"output_{o1}")
                rt.store.record_assistant_receipt(request_id=r_noin, executor="asst", status="ok", delegation_mode="whole_task", sources=[], verbatim_quotes=[], findings_text="结果", uncertainties=[], not_consumed_by_9b=False)
                rt.store.conn.commit()
            finally:
                rt.close()

            rep = verify_release_from_runtime_paths(home, target_mode="research_closeout")
            by_id = {x["request_id"]: x for x in rep["delegation_chain_audit"]}
            # r11 contract update (r10 original frozen verbatim in audit_r11_14/frozen_r10_backup):
            # removed 4-prefix keyword guessing; quotes/negations fail here strictly due to missing emit_action/correlation_key.
            self.assertFalse(by_id[r_ret]["layer1_authorized_exact"])
            self.assertFalse(by_id[r_qte]["layer1_authorized_exact"])
            self.assertFalse(by_id[r_unr]["layer2_request_after_valid_source_output"])
            self.assertFalse(by_id[r_und]["layer3_inbox_delivered"])
            # r11 contract: layer3 requires matching non-empty correlation_key (r_noin lacks correlation_key).
            self.assertFalse(by_id[r_noin]["layer3_inbox_delivered"])
            self.assertFalse(by_id[r_noin]["layer5_delivered_content_exact"])
            self.assertEqual(rep["denominators"]["autonomous_positives"], 0)
            self.assertIn("natural_subject_send_entry_not_connected", rep["evidence_gaps"])

        # Mainline cli.py has no scripted encounters[0] revisit or hardcoded Claude search
        cli_src = (PKG / "cli.py").read_text(encoding="utf-8")
        self.assertNotIn('encounters[0]["url"]', cli_src)
        self.assertNotIn('default="Claude"', cli_src)
        rw_src = (PKG / "run_web14_yi9b.py").read_text(encoding="utf-8")
        self.assertIn("_hf_cache", rw_src)
        self.assertNotIn('f"_hf_{args.phase}"', rw_src)
        self.assertNotIn('search_public("Claude"', rw_src)

    def test_yi9b_guard_manifest_in_base_conflict_rev_dtype_and_preview(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "fake_yi"
            base.mkdir()
            (base / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 48, "vocab_size": 64000, "max_position_embeddings": 4096}), encoding="utf-8")
            (base / "tokenizer.model").write_bytes(b"tok")
            (base / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            wmap = {f"layer.{i}": EXPECTED_WEIGHT_SHARDS[i] for i in range(4)}
            (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
            for sh in EXPECTED_WEIGHT_SHARDS:
                _write_valid_safetensors(base / sh)
            adp = Path(tmp) / "adp"
            adp.mkdir()
            (adp / "adapter_config.json").write_text("{}", encoding="utf-8")

            # Manifest inside BASE model directory MUST be rejected!
            mf_in_base = base / "manifest.json"
            mf_in_base.write_text("{}", encoding="utf-8")
            with self.assertRaises(DisallowedBackboneError):
                require_adapter_for_formal(is_formal=True, adapter_path=adp, trusted_manifest_path=mf_in_base, model_path=base)

            # Conflicting source_manifest.json revision MUST NOT be masked by default source_revision!
            (base / "source_manifest.json").write_text(json.dumps({"repo_id": ALLOWED_REPO_ID, "revision": "1" * 40}), encoding="utf-8")
            with self.assertRaises(DisallowedBackboneError):
                verify_yi9b_base_dir(base, source_revision=ALLOWED_REVISION)

            # Compute dtype mismatch (bfloat16 vs float16) and disable_adapter=True MUST be rejected!
            class _QCfg:
                load_in_4bit = True
                bnb_4bit_quant_type = "nf4"
                bnb_4bit_use_double_quant = True
                bnb_4bit_compute_dtype = "bfloat16"

            class _Cfg:
                model_type = "llama"
                hidden_size = 4096
                num_hidden_layers = 48
                vocab_size = 64000
                quantization_config = _QCfg()

            class _Tok:
                chat_template = None
                init_kwargs: dict = {}

            class _Param:
                requires_grad = False
                dtype = "torch.float16"
                device = "cuda:0"

            class _Model:
                config = _Cfg()
                active_adapters = ["v18"]
                peft_config = {"v18": object()}
                disable_adapter = False
                is_loaded_in_4bit = True

                def parameters(self):
                    return [_Param()]

            with self.assertRaises(DisallowedBackboneError):
                verify_loaded_runtime_object(model=_Model(), tokenizer=_Tok(), expected_adapter="v18", require_nf4=True, expected_compute_dtype="float16")
            _QCfg.bnb_4bit_compute_dtype = "float16"
            _Model.disable_adapter = True
            with self.assertRaises(DisallowedBackboneError):
                verify_loaded_runtime_object(model=_Model(), tokenizer=_Tok(), expected_adapter="v18", require_nf4=True, expected_compute_dtype="float16")

            # Preview truncation MUST NOT alter underlying stop_cause!
            pv = format_output_with_cause("一二三四五六", stop_cause="native_eos", eos_token_id_matched=True, matched_stop_token_id=2, stop_source="tokenizer_eos_token_id", forced_stop=False, preview_chars=3)
            self.assertEqual(pv["stop_cause"], "native_eos")
            self.assertTrue(pv["truncated_by_preview"])
            self.assertFalse(pv["is_complete_native"])

    def test_single_clean_baseline_single_defect_matrix_via_pre_publish(self) -> None:
        cli_py = PKG / "cli.py"
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            base_home = troot / "clean_baseline"
            eid, _ = _build_clean_baseline(base_home, with_intact_pair=True)

            # 0) No-demand clean baseline: UI online != inference error; alarm=False ("无需求不催")!
            h_clean = compute_health_from_home(base_home, process_alive=True)
            self.assertTrue(h_clean["observer_ui_online"])
            self.assertEqual(h_clean["inference_progress_status"], "no_calls_yet")
            self.assertFalse(h_clean["alarm"])

            # 1) Baseline research_closeout PASSES (0 positives, real_machine_release_allowed=False), release BLOCKS!
            p_rc = subprocess.run([sys.executable, "-B", "-X", "utf8", str(cli_py), "pre-publish", "--home", str(base_home), "--out", str(troot / "st_rc"), "--target-mode", "research_closeout"], capture_output=True, text=True)
            self.assertEqual(p_rc.returncode, 0, p_rc.stdout + p_rc.stderr)
            self.assertFalse(json.loads(p_rc.stdout)["real_machine_release_allowed"])
            p_rl = subprocess.run([sys.executable, "-B", "-X", "utf8", str(cli_py), "pre-publish", "--home", str(base_home), "--out", str(troot / "st_rl"), "--target-mode", "release"], capture_output=True, text=True)
            self.assertEqual(p_rl.returncode, 3)
            self.assertFalse((troot / "st_rl").exists())

            def _mut_fault_halted(h: Path) -> None:
                sc = sqlite3.connect(str(h / "subject" / "free_life.sqlite3"))
                sc.execute("UPDATE meta SET value_text='failed_halted' WHERE key='run_state'")
                sc.commit(); sc.close()

            def _mut_zero_demand_err(h: Path) -> None:
                st = InternetStore(h / "internet.sqlite3")
                st.record_model_output(gen_seq=0, model_kind="test_stub_non_formal", is_formal=False, decision_source="quiet_opportunity_non_spike", finish_reason="error", tokens_count=0, active_ctx_tokens=0, perceived_exp_ids=[], raw_text="", context_scope={"stop_cause": "error"})
                st.set_state("last_error", "boom")
                st.close()

            def _mut_seg_drop_third(h: Path) -> None:
                _write_5_0_4_2_segments(h, h / "subject" / "free_life.sqlite3", drop_third=True)

            def _mut_hook_mismatch(h: Path) -> None:
                _write_5_0_4_2_segments(h, h / "subject" / "free_life.sqlite3", drop_third=False)
                sc = sqlite3.connect(str(h / "subject" / "free_life.sqlite3"))
                sc.execute("UPDATE utterances SET hook_json='{\"matched_stop_token_id\":99,\"stop_source\":\"tokenizer_eos_token_id\",\"forced_stop\":false}' WHERE gen_seq=0")
                sc.commit(); sc.close()

            def _mut_is_formal_mismatch(h: Path) -> None:
                ic = sqlite3.connect(str(h / "internet.sqlite3"))
                ic.execute("UPDATE runtime_state SET value_text='1' WHERE key='is_formal'")
                ic.commit(); ic.close()

            def _mut_backend_mismatch(h: Path) -> None:
                ic = sqlite3.connect(str(h / "internet.sqlite3"))
                ic.execute("UPDATE runtime_state SET value_text='other_backend' WHERE key='backend_kind'")
                ic.commit(); ic.close()

            # First verify intact 5+0+4+2 passes research_closeout!
            h_5042_ok = _copy_home(base_home, troot / "ok_5042")
            _write_5_0_4_2_segments(h_5042_ok, h_5042_ok / "subject" / "free_life.sqlite3", drop_third=False)
            r_5042 = verify_release_from_runtime_paths(h_5042_ok, target_mode="research_closeout")
            # r11 contract update (r10 original frozen verbatim in audit_r11_14/frozen_r10_backup):
            # research_closeout permits closeout_allowed=True with release_allowed=False (NEVER emits release_allowed=True).
            self.assertTrue(r_5042["closeout_allowed"], r_5042["integrity_issues"])
            self.assertFalse(r_5042["release_allowed"])

            # Single-defect mutation matrix: EVERY single defect MUST exit 3 and write NO bundle!
            for name, fn in (
                ("fault_halted", _mut_fault_halted),
                ("zero_demand_consec_err", _mut_zero_demand_err),
                ("dropped_third_segment_5_0_2", _mut_seg_drop_third),
                ("hook_eos_mismatch", _mut_hook_mismatch),
                ("cross_db_is_formal_mismatch", _mut_is_formal_mismatch),
                ("cross_db_backend_mismatch", _mut_backend_mismatch),
            ):
                mh = _copy_home(base_home, troot / f"mut_{name}")
                fn(mh)
                ms = troot / f"stage_{name}"
                pr = subprocess.run([sys.executable, "-B", "-X", "utf8", str(cli_py), "pre-publish", "--home", str(mh), "--out", str(ms), "--target-mode", "research_closeout"], capture_output=True, text=True)
                self.assertEqual(pr.returncode, 3, f"{name} must fail pre-publish! out={pr.stdout}")
                self.assertFalse(ms.exists(), f"{name} must NOT write bundle")

            # Also check stalled_after_last_ok & hung_zero_success health distinctions
            h_stall = _copy_home(base_home, troot / "stall_after_ok")
            _write_5_0_4_2_segments(h_stall, h_stall / "subject" / "free_life.sqlite3", drop_third=False)
            _mut_zero_demand_err(h_stall)
            hs = compute_health_from_home(h_stall, process_alive=True)
            self.assertEqual(hs["inference_progress_status"], "stalled_after_last_ok")
            self.assertTrue(hs["alarm"])

            h_hung = _copy_home(base_home, troot / "hung_zero")
            sc_h = sqlite3.connect(str(h_hung / "subject" / "free_life.sqlite3"))
            sc_h.execute("UPDATE meta SET value_text='{\"gen_seq\":0,\"emitted_token_ids\":[1]}' WHERE key='pending_generation_json'")
            sc_h.commit(); sc_h.close()
            ic_h = sqlite3.connect(str(h_hung / "internet.sqlite3"))
            ic_h.execute("INSERT OR REPLACE INTO runtime_state(key, value_text, updated_utc) VALUES('pending_gen_pause_count','3','2026-12-25T12:00:00Z')")
            # r13 contract update (r10/r12 originals frozen in audit_r13_14/frozen_r12_backup):
            # slice count alone no longer implies stall; genuine hang requires no forward token progress.
            ic_h.execute("INSERT OR REPLACE INTO runtime_state(key, value_text, updated_utc) VALUES('pending_gen_no_progress_count','3','2026-12-25T12:00:00Z')")
            ic_h.commit(); ic_h.close()
            hh = compute_health_from_home(h_hung, process_alive=True)
            self.assertEqual(hh["inference_progress_status"], "hung_zero_success")
            self.assertTrue(hh["alarm"])


if __name__ == "__main__":
    unittest.main()
