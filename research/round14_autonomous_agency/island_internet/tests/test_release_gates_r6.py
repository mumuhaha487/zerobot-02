"""Adversarial engineering regression tests for Section 7 (甲/乙/丙/丁/戊) & r8 audit fixes.

EXPLICITLY MARKED: no_model_engineering_test (uses real FreeLifeStore/InternetStore/make_free_config/
PlasticSNN/CenteredDeltaState/PCG64 in isolated temp dirs; zero non-Yi weights, zero fabricated RNG).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest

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
    check_health_status,
    classify_stop_cause,
    compute_health_from_home,
    compute_unlimited_demand_service,
    dispatch_explicit_only,
    evaluate_release_manifest,
    format_output_with_cause,
    scan_active_code_for_hidden_guards,
    score_action_mapping_strict,
    verify_release_from_runtime_paths,
)
from scene_memory import CenteredDeltaState  # type: ignore
from yi9b_guard import (  # type: ignore
    ALLOWED_REPO_ID,
    ALLOWED_REVISION,
    DisallowedBackboneError,
    EXPECTED_WEIGHT_SHARDS,
    require_adapter_for_formal,
    verify_loaded_runtime_object,
    verify_yi9b_base_dir,
)


def _clean_manifest(*, autonomous_positives: int = 0) -> dict:
    return {
        "is_formal": True,
        "identity": {
            "repo_id": ALLOWED_REPO_ID,
            "revision": ALLOWED_REVISION,
            "active_adapter": "v18",
            "active_adapters": ["v18"],
            "verified_on_loaded_object": True,
            "external_trusted_manifest_verified": True,
            "manifest_matches_runtime": True,
            "quantization": "nf4",
            "load_in_4bit": True,
            "bnb_4bit_use_double_quant": True,
            "filled_missing_with_defaults": False,
            "stub_backend": False,
        },
        "limits": {
            "total_expr_token_cap": None,
            "per_call_token_cap": None,
            "hourly_call_cap": None,
            "cooldown_ticks": 0,
            "requires_manual_budget_refill": False,
        },
        "io_integrity": {
            "silent_head_truncation_enabled": False,
            "hidden_stop_strings_present": False,
            "unexplained_raw_vs_writeback_loss_count": 0,
            "length_masked_as_stop_count": 0,
            "unverified_stop_labeled_eos_count": 0,
            "false_consumed_without_perception_count": 0,
        },
        "state_integrity": {
            "declared_seeds": {"decode_seed_init": 141001, "noise_seed_init": 141501, "gate_seed_init": 141901},
            "effective_seeds": {"decode_seed_init": 141001, "noise_seed_init": 141501, "gate_seed_init": 141901},
            "dropped_state_on_restart": False,
            "dropped_receipt_count": 0,
            "fake_success_on_error_count": 0,
        },
        "health": {
            "process_alive": True,
            "open_lm_demands": 0,
            "consecutive_failures": 0,
            "last_verified_lm_ok_utc": None,
            "failure_reason_recorded": True,
        },
        "evidence": {
            "complete_denominators": True,
            "unverified_claims": False,
            "autonomous_positives": autonomous_positives,
        },
    }


def _write_valid_safetensors(path: Path) -> None:
    hdr = json.dumps({"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8)


def _create_real_store_sample_home(home: Path) -> tuple[int, Path]:
    """Create a no-model sample using REAL FreeLifeStore.init_new + make_free_config + PlasticSNN + PCG64."""
    home.mkdir(parents=True, exist_ok=True)
    subj_dir = home / "subject"
    proto = load_protocol()
    hidden_dim = 16
    maps = build_shared_maps(hidden_dim=hidden_dim, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    d_seed, n_seed, g_seed = 141001, 141501, 141901
    cfg = make_free_config(
        backend_kind="test_stub_non_formal",
        sampling_mode="native_eos_only",
        model_max_ctx=256,
        chunk_size=64,
        layer_index=0,
        proto=proto,
        maps=maps,
        enable_layer18_mod=False,
        decode_seed=d_seed,
        noise_seed=n_seed,
        gate_seed=g_seed,
    )
    snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
    assoc = CenteredDeltaState.zeros(int(proto.snn.n_neurons), hidden_dim)
    snn_arrays = {
        "w_rec": snn.w_rec,
        "input_weights": snn.input_weights,
        "v_mem": snn.v_mem,
        "refractory": snn.refractory,
        "last_spikes": snn.last_spikes,
        "pre_trace": snn.pre_trace,
        "post_trace": snn.post_trace,
        "r_trace": snn.r_trace,
    }
    ident = {"backend_kind": "test_stub_non_formal", "is_formal": False}
    fstore = FreeLifeStore(subj_dir)
    fst = fstore.init_new(
        run_id="sample_real_store_0",
        backend_kind="test_stub_non_formal",
        is_formal=False,
        identity=ident,
        config=cfg,
        snn_arrays=snn_arrays,
        assoc_arrays=_assoc_to_arrays(assoc),
        decode_rng_state=np.random.PCG64(d_seed).state,
        noise_rng_state=np.random.PCG64(n_seed).state,
        gate_rng_state=np.random.PCG64(g_seed).state,
    )
    fstore.close()

    st = InternetStore(home / "internet.sqlite3")
    try:
        st.set_state("backend_kind", "test_stub_non_formal")
        st.set_state("is_formal", "0")
        st.set_state("subject_run_id", str(fst["run_id"]))
        st.bind_run_genesis_nonce(str(fst["run_id"]), str(fst["run_genesis_nonce"]))
        st.set_state("model_identity_json", json.dumps(ident, ensure_ascii=False))
        st.set_state(
            "effective_seeds_json",
            json.dumps(
                {
                    "decode_seed_init": int(cfg["decode_seed_init"]),
                    "noise_seed_init": int(cfg["noise_seed_init"]),
                    "gate_seed_init": int(cfg["gate_seed_init"]),
                },
                sort_keys=True,
            ),
        )
        # Record one unperceived experience (zero fake consumed_by_subject=1!)
        eid = st.record_experience(
            lane="subject",
            action_kind="open_url",
            snapshot_id=None,
            url="https://www.tangshuang.net/sample",
            title="样档页",
            scroll_offset=0,
            viewport_chars=12,
            total_chars=12,
            visible_text="客观测试样档正文",
            selected={},
            unselected_candidates=[],
            change_status="new",
            diff_summary="",
            consumed_by_subject=False,
            note="sample_unperceived",
        )
    finally:
        st.close()
    return eid, subj_dir / "free_life.sqlite3"


def _add_real_consumed_pair(home: Path, eid: int, subj_db: Path, *, tokens: int = 4) -> None:
    st = InternetStore(home / "internet.sqlite3")
    st.conn.execute("UPDATE experience_events SET consumed_by_subject=1, note='ok' WHERE exp_id=?", (eid,))
    st.conn.commit()
    st.close()
    sc = sqlite3.connect(str(subj_db))
    sc.execute(
        "INSERT INTO external_events(event_id, source_file, received_utc, label, text, total_tokens, consumed_tokens, status, error) "
        "VALUES(?, '', '2026-12-25T12:00:00Z', 'open_url', '客观测试样档正文', ?, ?, 'consumed', '')",
        (f"web_exp_{eid}", tokens, tokens),
    )
    sc.commit()
    sc.close()


class TestGateJiaTruncationAndResume(unittest.TestCase):
    def test_same_32_chars_distinct_causes_and_preview_non_destructive(self) -> None:
        text32 = "这是一段恰好三十二个汉字的模拟输出用来验证显示层有没有区分原因。"
        self.assertEqual(len(text32), 32)
        cases = [
            ("native_eos", True, 2, "tokenizer_eos_token_id", False, None),
            ("stop", False, None, None, None, None),
            ("stop_string_hit", False, None, None, False, "提示词"),
            ("length", False, None, None, False, None),
            ("machine_wall_limit", False, None, "machine_wall_limit", True, None),
            ("disconnect", False, None, "disconnect", True, None),
            ("forced_stop", False, None, "manual", True, None),
        ]
        labels = [
            format_output_with_cause(
                text32, stop_cause=c, eos_token_id_matched=eos_ok,
                matched_stop_token_id=mtok, stop_source=ssrc, forced_stop=fstop,
                matched_stop_string=ms,
            )["label"]
            for c, eos_ok, mtok, ssrc, fstop, ms in cases
        ]
        self.assertEqual(len(set(labels)), len(cases))

        prev = format_output_with_cause(
            text32 + "后续内容仍保留", stop_cause="native_eos",
            eos_token_id_matched=True, matched_stop_token_id=2,
            stop_source="tokenizer_eos_token_id", forced_stop=False, preview_chars=32,
        )
        self.assertTrue(prev["truncated_by_preview"])
        self.assertFalse(prev["is_complete_native"])
        self.assertEqual(prev["raw_text_preserved"], text32 + "后续内容仍保留")

        # Claiming "eos" or "native_eos" WITHOUT matched_stop_token_id / stop_source / forced_stop=False MUST stay stop_unverified!
        no_tok = format_output_with_cause("嗯", stop_cause="eos", eos_token_id_matched=True)
        self.assertEqual(no_tok["stop_cause"], "stop_unverified")
        self.assertFalse(no_tok["is_complete_native"])

        ok_tok = format_output_with_cause(
            "嗯", stop_cause="native_eos", eos_token_id_matched=True,
            matched_stop_token_id=2, stop_source="tokenizer_eos_token_id", forced_stop=False,
        )
        self.assertTrue(ok_tok["is_complete_native"])

    def test_isolated_life_v1_cli_distinguishes_length_vs_unverified_stop_vs_native_eos(self) -> None:
        import importlib.util

        cli_path = R14_ROOT / "isolated_life_v1" / "cli.py"
        spec = importlib.util.spec_from_file_location("isolated_life_v1_cli_test", cli_path)
        assert spec is not None and spec.loader is not None
        iso_cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(iso_cli)

        text32 = "这是一段恰好三十二个汉字的模拟输出用来验证显示层有没有区分原因。"
        base = {"seq": 1, "step_at": 10, "status": "called_nonempty", "writeback_count": 24, "budget_before": 4, "budget_after": 3, "output_text": text32, "error": ""}
        s_len = iso_cli._format_speeches([dict(base, finish_reason="length")])
        s_stop = iso_cli._format_speeches([dict(base, finish_reason="stop")])
        s_eos = iso_cli._format_speeches([dict(base, finish_reason="native_eos")])
        self.assertNotEqual(s_len, s_stop)
        self.assertNotEqual(s_stop, s_eos)
        self.assertIn("已截断", s_len)
        self.assertIn("原因未核", s_stop)
        self.assertNotIn("自然结束符", s_stop)
        self.assertIn("原生结束符", s_eos)

    def test_transcript_lines_1684_and_1706_regression(self) -> None:
        transcript = R14_ROOT / "raw_results_r14" / "t4_server_transcript_open_v2.jsonl"
        if not transcript.is_file():
            self.skipTest("transcript archive not present in this checkout")
        lines = transcript.read_text(encoding="utf-8").splitlines()
        row1684 = json.loads(lines[1683])
        row1706 = json.loads(lines[1705])
        self.assertEqual(row1684["request_id"], "cmpl-d9551add49ec446c")
        self.assertEqual(row1706["request_id"], "cmpl-9cd721e55601425d")
        for r in (row1684, row1706):
            self.assertEqual(r["finish_reason"], "stop")
            self.assertNotIn("output_token_ids", r)
            self.assertNotIn("eos_token_id", r)
            self.assertNotEqual(r["raw_decoded_exact"], r["cleaned_text"])
            self.assertEqual(classify_stop_cause(r["finish_reason"], eos_token_id_matched=False), "stop_unverified")
        self.assertNotIn("提示词", row1684["stop_sequences"])
        self.assertTrue(row1684["raw_decoded_exact"].endswith("提示词"))
        self.assertFalse(row1684["cleaned_text"].endswith("提示词"))
        self.assertTrue(row1706["raw_decoded_exact"].endswith("<|endoftext|>"))
        self.assertFalse(row1706["cleaned_text"].endswith("<|endoftext|>"))

    def test_cross_chunk_split_utf8_preserves_lossless_full_text(self) -> None:
        from runtime import IslandInternetRuntime  # type: ignore

        with tempfile.TemporaryDirectory() as tmp:
            rt = IslandInternetRuntime(Path(tmp) / "home")
            try:
                # Byte-level tokens splitting 3-byte UTF-8 "中" (e4 b8 ad) across a pause boundary
                byte_map = {101: b"\xe4\xb8", 102: b"\xad", 103: b"!"}

                class _ByteTokBackend:
                    backend_kind = "test_stub_non_formal"
                    is_formal = False

                    def decode_tokens(self, ids: list[int]) -> str:
                        return b"".join(byte_map[i] for i in ids).decode("utf-8", errors="replace")

                class _SplitRunner:
                    pending_gen = {"gen_seq": 3, "emitted_token_ids": [101]}
                    active_context_ids = [1]
                    context_start_abs_pos = 0
                    next_gen_seq = 3

                    def generate_until_eos_or_boundary(self, **kw):
                        return {
                            "gen_seq": 3,
                            "finish_reason": "eos",
                            "matched_stop_token_id": 2,
                            "stop_source": "tokenizer_eos_token_id",
                            "forced_stop": False,
                            "stop_token_ids_snapshot": [2],
                            "output_token_ids": [101, 102, 103],
                            "raw_output_text": "中!",
                        }

                rt._runner = _SplitRunner()
                rt._backend = _ByteTokBackend()
                rec = rt._run_and_record_generation(decision_source="technical_pause_resume", per_gen_wall_sec=5.0)
                self.assertIn("\ufffd", rec["raw_text"])  # partial chunk alone shows replacement char
                self.assertTrue(rec["partial_decode_utf8_split_detected"])
                self.assertEqual(rec["full_decoded_exact"], "中!")  # full sequence stays 100% lossless!
                self.assertEqual(rec["stop_cause"], "native_eos")
                self.assertEqual(rec["matched_stop_token_id"], 2)
                self.assertFalse(rec["forced_stop"])
            finally:
                rt.close()

    def test_old_d6_vs_item12_no_20_cap_and_seed_init_truth(self) -> None:
        rt_src = (PKG / "runtime.py").read_text(encoding="utf-8")
        self.assertIn("decode_seed_init", rt_src)
        self.assertIn("noise_seed_init", rt_src)
        self.assertIn("gate_seed_init", rt_src)
        self.assertIn("effective_seeds_json", rt_src)
        self.assertNotIn("][:20]", rt_src)
        self.assertIn("recent_exp_ids_json", rt_src)
        self.assertNotIn("_recent_exp_ids[-8:]", rt_src)


class TestGateYiNoQuotaOrCooldown(unittest.TestCase):
    def test_crosses_old_4_36_8_caps_and_zero_demand_zero_calls(self) -> None:
        empty = compute_unlimited_demand_service([], available_slots=[True] * 20)
        self.assertEqual(empty["served_count"], 0)
        self.assertEqual(empty["forced_calls_without_demand"], 0)

        demands = [{"demand_id": f"d{i}", "is_legitimate_csnn_demand": True} for i in range(50)]
        slots = [True] * 10 + [False] * 15 + [True] * 45
        res = compute_unlimited_demand_service(demands, available_slots=slots)
        self.assertEqual(res["served_count"], 50)
        self.assertEqual(res["still_queued_count"], 0)
        self.assertEqual(res["dropped_ids"], [])


class TestGateBingImplicitAgencyAndTieSwap(unittest.TestCase):
    def test_r4_lookalike_prose_and_r4b_20_tie_swaps_and_explicit_allow(self) -> None:
        self.assertFalse(
            dispatch_explicit_only(
                prose_text="我想请助手帮我查一下。", explicit_request_channel=None,
                catalog=[{"id": "garden"}, {"id": "bench"}],
            )["dispatched"]
        )
        for i in range(20):
            cat_a = [{"id": f"opt_x_{i}"}, {"id": f"opt_y_{i}"}]
            cat_b = list(reversed(cat_a))
            scores = {f"opt_x_{i}": 0.5, f"opt_y_{i}": 0.5}
            ra = dispatch_explicit_only(prose_text="嗯", explicit_request_channel={"authorized": True, "verbatim_text": "挑一个"}, catalog=cat_a, scores=scores)
            rb = dispatch_explicit_only(prose_text="嗯", explicit_request_channel={"authorized": True, "verbatim_text": "挑一个"}, catalog=cat_b, scores=scores)
            self.assertEqual(ra, rb)
            self.assertFalse(ra["dispatched"])


class TestGateDingScorerAttack(unittest.TestCase):
    def test_d6_24_permutations_including_9_derangements(self) -> None:
        expected = {"c0": 0, "c1": 1, "c2": 2, "c3": 3}
        derangements = old_full_marks = strict_full_marks = 0
        for perm in itertools.permutations([0, 1, 2, 3]):
            r = score_action_mapping_strict(expected, {f"c{i}": perm[i] for i in range(4)})
            if r["old_d6_distinct_only_score"] == 4:
                old_full_marks += 1
            if r["exact_matches"] == 0:
                derangements += 1
            if r["passes_strict"]:
                strict_full_marks += 1
        self.assertEqual((old_full_marks, derangements, strict_full_marks), (24, 9, 1))


class TestGateWuFaultInjectionAndCleanCloseout(unittest.TestCase):
    def test_1byte_fake_safetensors_and_self_signed_manifest_blocked(self) -> None:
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
                (base / sh).write_bytes(b"x")
            with self.assertRaises(DisallowedBackboneError):
                verify_yi9b_base_dir(base, source_revision=ALLOWED_REVISION)
            for sh in EXPECTED_WEIGHT_SHARDS:
                _write_valid_safetensors(base / sh)
            self.assertEqual(verify_yi9b_base_dir(base, source_revision=ALLOWED_REVISION)["repo_id"], ALLOWED_REPO_ID)

            adp = Path(tmp) / "adp_v18"
            adp.mkdir()
            (adp / "adapter_config.json").write_text("{}", encoding="utf-8")
            self_mf = adp / "manifest.json"
            self_mf.write_text("{}", encoding="utf-8")
            with self.assertRaises(DisallowedBackboneError):
                require_adapter_for_formal(is_formal=True, adapter_path=adp, trusted_manifest_path=self_mf)

    def test_release_gate_blocks_missing_sections_co_adapters_and_manifest_mismatch(self) -> None:
        self.assertFalse(evaluate_release_manifest({})["release_allowed"])
        clean = _clean_manifest(autonomous_positives=0)
        # r11 contract update (r10 original frozen verbatim in audit_r11_14/frozen_r10_backup):
        # 0 real-machine calls MUST block release; attach real_model_calls_count=1 & simulated_benchmark=False for mutation matrix.
        self.assertFalse(evaluate_release_manifest(clean, target_mode="release")["release_allowed"])
        clean["evidence"].update({"real_model_calls_count": 1, "simulated_benchmark": False})
        self.assertTrue(evaluate_release_manifest(clean, target_mode="release")["release_allowed"])

        for sec in ("identity", "limits", "io_integrity", "state_integrity", "health", "evidence"):
            bad = json.loads(json.dumps(clean))
            del bad[sec]
            self.assertFalse(evaluate_release_manifest(bad)["release_allowed"], sec)

        mutations = [
            lambda m: m["identity"].update({"active_adapters": ["v18", "rogue_lora"]}),
            lambda m: m["identity"].update({"manifest_matches_runtime": False}),
            lambda m: m["identity"].update({"quantization": "fp16"}),
            lambda m: m["identity"].update({"load_in_4bit": False}),
            lambda m: m["identity"].update({"bnb_4bit_use_double_quant": False}),
            lambda m: m["state_integrity"].update({"declared_seeds": None, "effective_seeds": None}),
            lambda m: m["io_integrity"].update({"unverified_stop_labeled_eos_count": 1}),
            lambda m: m["evidence"].update({"complete_denominators": False}),
            lambda m: m["evidence"].update({"unverified_claims": True}),
            lambda m: m["health"].update({"open_lm_demands": 1, "consecutive_failures": 1}),
        ]
        for idx, mut in enumerate(mutations):
            bad = json.loads(json.dumps(clean))
            mut(bad)
            self.assertFalse(evaluate_release_manifest(bad)["release_allowed"], f"mutation #{idx}")

    def test_verify_loaded_runtime_object_rejects_co_mounted_adapter_and_missing_nf4(self) -> None:
        class _QCfg:
            load_in_4bit = True
            bnb_4bit_quant_type = "nf4"
            bnb_4bit_use_double_quant = True
            bnb_4bit_compute_dtype = "float16"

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
            active_adapters = ["v18", "extra_adapter"]
            is_loaded_in_4bit = True

            def parameters(self):
                return [_Param()]

        # v18 co-mounted with another adapter MUST be blocked!
        with self.assertRaises(DisallowedBackboneError):
            verify_loaded_runtime_object(model=_Model(), tokenizer=_Tok(), expected_adapter="v18", require_nf4=True)

        # Exact single v18 + NF4 double quant passes
        _Model.active_adapters = ["v18"]
        ok = verify_loaded_runtime_object(model=_Model(), tokenizer=_Tok(), expected_adapter="v18", require_nf4=True)
        self.assertEqual(ok["active_adapters"], ["v18"])
        self.assertTrue(ok["quantization"]["nf4_verified"])

    def test_real_store_pre_publish_and_r8_tamper_attacks(self) -> None:
        cli_py = PKG / "cli.py"
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)

            # 0) Bare Base run-live blocked before DB creation
            bare = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(cli_py), "run-live", "--home", str(troot / "bare"), "--backend", "yi9b_base", "--model-path", "x", "--adapter-path", "y", "--trusted-manifest", "z"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(bare.returncode, 0)
            self.assertFalse((troot / "bare" / "internet.sqlite3").exists())

            # 1) Clean sample built with REAL FreeLifeStore/make_free_config/PCG64 -> zero calls => last_verified_lm_ok_utc is None!
            clean_home = troot / "clean_real"
            _create_real_store_sample_home(clean_home)
            hlth = compute_health_from_home(clean_home, process_alive=True)
            self.assertIsNone(hlth["last_verified_lm_ok_utc"])

            # Release mode MUST block (no GPU/v18/manifest) and write nothing
            st_rel = troot / "stage_rel"
            p_rel = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(cli_py), "pre-publish", "--home", str(clean_home), "--out", str(st_rel), "--target-mode", "release"],
                capture_output=True, text=True,
            )
            self.assertEqual(p_rel.returncode, 3)
            self.assertFalse(st_rel.exists())
            d_rel = json.loads(p_rel.stdout)
            self.assertIn("zero_real_model_calls", d_rel["evidence_gaps"])
            self.assertIn("missing_gpu_yi9b_nf4_v18_or_trusted_manifest", d_rel["evidence_gaps"])

            # Research closeout PASSES honestly with autonomous_positives=0 and real_machine_release_allowed=False
            st_rc = troot / "stage_rc"
            p_rc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(cli_py), "pre-publish", "--home", str(clean_home), "--out", str(st_rc), "--target-mode", "research_closeout"],
                capture_output=True, text=True,
            )
            self.assertEqual(p_rc.returncode, 0, p_rc.stdout + p_rc.stderr)
            d_rc = json.loads(p_rc.stdout)
            self.assertEqual(d_rc["verdict"], "ALLOW_RESEARCH_CLOSEOUT_NO_POSITIVES")
            self.assertFalse(d_rc["real_machine_release_allowed"])
            self.assertIsNone(d_rc["health_live"]["last_verified_lm_ok_utc"])

            # 2) Assistant completion on non-formal/zero-call DB MUST NOT count as autonomous positive!
            h_asst = troot / "asst_fake_pos"
            _create_real_store_sample_home(h_asst)
            st_a = InternetStore(h_asst / "internet.sqlite3")
            rid, _ = st_a.submit_explicit_request(
                origin="subject_explicit_channel", requester="test",
                verbatim_text="查一下", source_event_ref="exp_1",
            )
            st_a.record_assistant_receipt(
                request_id=rid, executor="assistant", status="ok", delegation_mode="whole_task",
                sources=[], verbatim_quotes=[], findings_text="已完成", uncertainties=[], not_consumed_by_9b=False,
            )
            st_a.close()
            r_asst = verify_release_from_runtime_paths(h_asst, target_mode="research_closeout")
            self.assertEqual(r_asst["denominators"]["autonomous_positives"], 0)
            self.assertTrue(any("unverified_subject_request_excluded" in x for x in r_asst["evidence_gaps"]))

            # 3) Attack A: marked consumed_by_subject=1 with ZERO perception in subject DB (clean note='ok'!)
            h_fake_c = troot / "attack_false_consumed"
            eid_fc, _ = _create_real_store_sample_home(h_fake_c)
            ic = sqlite3.connect(str(h_fake_c / "internet.sqlite3"))
            ic.execute("UPDATE experience_events SET consumed_by_subject=1, note='ok' WHERE exp_id=?", (eid_fc,))
            ic.commit()
            ic.close()
            self.assertEqual(
                subprocess.run([sys.executable, "-B", "-X", "utf8", str(cli_py), "pre-publish", "--home", str(h_fake_c), "--out", str(troot / "s_fc"), "--target-mode", "research_closeout"], capture_output=True).returncode,
                3,
            )
            self.assertFalse((troot / "s_fc").exists())

            # 4) Attack B: cross-DB delete one row from subject external_events after valid pair existed
            h_xdel = troot / "attack_cross_db_delete"
            eid_xd, sdb_xd = _create_real_store_sample_home(h_xdel)
            _add_real_consumed_pair(h_xdel, eid_xd, sdb_xd, tokens=4)
            # First verify intact pair passes research_closeout!
            # r11 contract update: research_closeout sets closeout_allowed=True while keeping release_allowed=False.
            r_xd_ok = verify_release_from_runtime_paths(h_xdel, target_mode="research_closeout")
            self.assertTrue(r_xd_ok["closeout_allowed"])
            self.assertFalse(r_xd_ok["release_allowed"])
            sc_xd = sqlite3.connect(str(sdb_xd))
            sc_xd.execute("DELETE FROM external_events WHERE event_id=?", (f"web_exp_{eid_xd}",))
            sc_xd.commit()
            sc_xd.close()
            r_xd = verify_release_from_runtime_paths(h_xdel, target_mode="research_closeout")
            self.assertFalse(r_xd["release_allowed"])
            self.assertTrue(any("consumed_missing_in_subject_external_events" in x for x in r_xd["integrity_issues"]))

            # 5) Attack C: same-length content edit in model_outputs.raw_text (SHA-256 mismatch!)
            h_tamper = troot / "attack_same_len_edit"
            _create_real_store_sample_home(h_tamper)
            st_t = InternetStore(h_tamper / "internet.sqlite3")
            oid = st_t.record_model_output(
                gen_seq=0, model_kind="test_stub_non_formal", is_formal=False,
                decision_source="quiet_opportunity_non_spike", finish_reason="stop",
                tokens_count=2, active_ctx_tokens=2, perceived_exp_ids=[],
                raw_text="甲乙", context_scope={"stop_cause": "stop_unverified"},
            )
            # Same length ("甲乙" -> "甲丙") without updating text_sha256!
            st_t.conn.execute("UPDATE model_outputs SET raw_text='甲丙' WHERE output_id=?", (oid,))
            st_t.conn.commit()
            st_t.close()
            r_tp = verify_release_from_runtime_paths(h_tamper, target_mode="research_closeout")
            self.assertFalse(r_tp["release_allowed"])
            self.assertTrue(any("model_output_sha256_mismatch" in x for x in r_tp["integrity_issues"]))

            # 6) Attack D: empty `{}` RNG state and mismatched initial RNG state vs *_seed_init
            h_rng_empty = troot / "attack_empty_rng"
            _, sdb_re = _create_real_store_sample_home(h_rng_empty)
            sc_re = sqlite3.connect(str(sdb_re))
            sc_re.execute("UPDATE meta SET value_text='{}' WHERE key='decode_rng_state_json'")
            sc_re.commit()
            sc_re.close()
            self.assertFalse(verify_release_from_runtime_paths(h_rng_empty, target_mode="research_closeout")["release_allowed"])

            h_rng_bad = troot / "attack_bad_rng_seed"
            _, sdb_rb = _create_real_store_sample_home(h_rng_bad)
            sc_rb = sqlite3.connect(str(sdb_rb))
            sc_rb.execute("UPDATE meta SET value_text=? WHERE key='decode_rng_state_json'", (json.dumps(np.random.PCG64(999).state, sort_keys=True),))
            sc_rb.commit()
            sc_rb.close()
            r_rb = verify_release_from_runtime_paths(h_rng_bad, target_mode="research_closeout")
            self.assertFalse(r_rb["release_allowed"])
            self.assertTrue(any("initial_rng_mismatch:decode_seed_init" in x for x in r_rb["integrity_issues"]))

            # 7) Attack E: DB identity lists v18 + extra co-mounted adapter
            h_co = troot / "attack_co_adapter"
            _create_real_store_sample_home(h_co)
            ic_co = sqlite3.connect(str(h_co / "internet.sqlite3"))
            ic_co.execute(
                "UPDATE runtime_state SET value_text=? WHERE key='model_identity_json'",
                (json.dumps({"active_adapters": ["v18", "other_lora"]}),),
            )
            ic_co.commit()
            ic_co.close()
            r_co = verify_release_from_runtime_paths(h_co, target_mode="research_closeout")
            self.assertFalse(r_co["release_allowed"])
            self.assertTrue(any("multiple_active_adapters_co_mounted" in x for x in r_co["integrity_issues"]))

            # 8) Attack F: same-length edit inside free_life config_json (141001 -> 141002)
            h_cfg = troot / "attack_config_same_len"
            _, sdb_cfg = _create_real_store_sample_home(h_cfg)
            sc_cfg = sqlite3.connect(str(sdb_cfg))
            orig_cfg = sc_cfg.execute("SELECT value_text FROM meta WHERE key='config_json'").fetchone()[0]
            self.assertIn("141001", orig_cfg)
            tampered_cfg = orig_cfg.replace("141001", "141002", 1)
            self.assertEqual(len(orig_cfg), len(tampered_cfg))
            sc_cfg.execute("UPDATE meta SET value_text=? WHERE key='config_json'", (tampered_cfg,))
            sc_cfg.commit()
            sc_cfg.close()
            r_cfg = verify_release_from_runtime_paths(h_cfg, target_mode="research_closeout")
            self.assertFalse(r_cfg["release_allowed"])
            self.assertTrue(any("free_config_sha256_mismatch" in x for x in r_cfg["integrity_issues"]))

            # 9) Attack G: same-length edit across DBs EVEN IF attacker recomputes text_sha256 on one side!
            import hashlib as _hl

            h_xtxt = troot / "attack_cross_db_text_tamper"
            _, sdb_xt = _create_real_store_sample_home(h_xtxt)
            st_xt = InternetStore(h_xtxt / "internet.sqlite3")
            st_xt.record_model_output(
                gen_seq=0, model_kind="test_stub_non_formal", is_formal=False,
                decision_source="quiet_opportunity_non_spike", finish_reason="eos",
                tokens_count=2, active_ctx_tokens=2, perceived_exp_ids=[],
                raw_text="甲丙",
                context_scope={
                    "stop_cause": "native_eos",
                    "matched_stop_token_id": 2,
                    "stop_source": "tokenizer_eos_token_id",
                    "forced_stop": False,
                    "stop_token_ids_snapshot": [2],
                    "full_decoded_exact": "甲丙",
                    "full_decoded_exact_sha256": _hl.sha256("甲丙".encode("utf-8")).hexdigest(),
                },
            )
            st_xt.close()
            sc_xt = sqlite3.connect(str(sdb_xt))
            sc_xt.execute(
                "INSERT INTO utterances VALUES(0,'t0','t1','quiet_opportunity_non_spike','native_eos_only','eos',0,0,'[10,11]','甲乙','甲乙','private_only','none',2,0.1,'{}')"
            )
            sc_xt.execute("UPDATE meta SET value_text='1' WHERE key='next_gen_seq'")
            sc_xt.commit()
            sc_xt.close()
            r_xt = verify_release_from_runtime_paths(h_xtxt, target_mode="research_closeout")
            self.assertFalse(r_xt["release_allowed"])
            self.assertTrue(any("cross_db_text_tamper_mismatch" in x for x in r_xt["integrity_issues"]))

            # 10) Attack H: DB records manifest_sha256 A while live verified external manifest is B
            from backends import FORMAL_MANIFEST_KIND  # type: ignore

            h_mm = troot / "attack_manifest_mismatch"
            _create_real_store_sample_home(h_mm)
            mp = troot / "yi_base_ok"
            mp.mkdir()
            (mp / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 48, "vocab_size": 64000, "max_position_embeddings": 4096}), encoding="utf-8")
            (mp / "tokenizer.model").write_bytes(b"tok")
            (mp / "tokenizer.json").write_text("{}", encoding="utf-8")
            (mp / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            wmap = {f"layer.{i}": EXPECTED_WEIGHT_SHARDS[i] for i in range(4)}
            (mp / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
            for sh in EXPECTED_WEIGHT_SHARDS:
                _write_valid_safetensors(mp / sh)
            ap = troot / "adp_v18_ok"
            ap.mkdir()
            (ap / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": ALLOWED_REPO_ID}), encoding="utf-8")
            (ap / "adapter_model.safetensors").write_bytes(b"adapter_stub")

            def _fsha(p: Path) -> str:
                return _hl.sha256(p.read_bytes()).hexdigest()

            mf_path = troot / "external_manifest_B.json"
            mf_path.write_text(
                json.dumps({
                    "manifest_kind": FORMAL_MANIFEST_KIND,
                    "expected_base_name_or_path": ALLOWED_REPO_ID,
                    "expected_base_model_type": "llama",
                    "expected_hidden_size": 4096,
                    "expected_num_hidden_layers": 48,
                    "expected_vocab_size": 64000,
                    "base_files_sha256": {
                        "config.json": _fsha(mp / "config.json"),
                        "tokenizer.model": _fsha(mp / "tokenizer.model"),
                        "tokenizer.json": _fsha(mp / "tokenizer.json"),
                        "tokenizer_config.json": _fsha(mp / "tokenizer_config.json"),
                        "model.safetensors.index.json": _fsha(mp / "model.safetensors.index.json"),
                        **{sh: _fsha(mp / sh) for sh in EXPECTED_WEIGHT_SHARDS},
                    },
                    "adapter_files_sha256": {
                        "adapter_config.json": _fsha(ap / "adapter_config.json"),
                        "adapter_model.safetensors": _fsha(ap / "adapter_model.safetensors"),
                    },
                }),
                encoding="utf-8",
            )
            ic_mm = sqlite3.connect(str(h_mm / "internet.sqlite3"))
            ic_mm.execute(
                "UPDATE runtime_state SET value_text=? WHERE key='model_identity_json'",
                (json.dumps({
                    "repo_id": ALLOWED_REPO_ID,
                    "revision": ALLOWED_REVISION,
                    "active_adapters": ["v18"],
                    "manifest_sha256": "a" * 64,
                    "base_files_sha256": {},
                    "adapter_files_sha256": {},
                    "verified_on_loaded_object": True,
                    "is_loaded_in_4bit": True,
                    "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True},
                }),),
            )
            ic_mm.commit()
            ic_mm.close()
            r_mm = verify_release_from_runtime_paths(
                h_mm, target_mode="release",
                model_path=mp, adapter_path=ap, trusted_manifest_path=mf_path, source_revision=ALLOWED_REVISION,
            )
            self.assertFalse(r_mm["release_allowed"])
            self.assertTrue(any("identity_manifest_or_file_hash_mismatch" in x for x in r_mm["integrity_issues"]))

            # 11) Active code scan clean & run_web14_yi9b wires formal preflight
            scan = scan_active_code_for_hidden_guards(PKG)
            self.assertEqual(scan["hidden_stop_hits"], [])
            self.assertEqual(scan["silent_head_trunc_hits"], [])
            rw_src = (PKG / "run_web14_yi9b.py").read_text(encoding="utf-8")
            self.assertIn("FormalYi9BInternetAdapter", rw_src)
            self.assertIn("run_startup_preflight_gate", rw_src)
            self.assertNotIn("Yi9BBaseInternetBackend", rw_src)


class TestDelta1ControlResumeAndContextScope(unittest.TestCase):
    def test_user_pause_and_stop_persist_across_restart_and_block_inference(self) -> None:
        from runtime import IslandInternetRuntime  # type: ignore

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            rt1 = IslandInternetRuntime(home)
            rt1.request_pause()
            rt1.close()

            rt2 = IslandInternetRuntime(home)
            try:
                class _ShouldNotBeCalledRunner:
                    pending_gen = {"gen_seq": 0, "emitted_token_ids": [1, 2]}
                    active_context_ids = [1, 2]
                    context_start_abs_pos = 0
                    next_gen_seq = 0
                    calls = 0

                    def perceive_external_text(self, *a, **kw):
                        self.calls += 1
                        raise AssertionError("MUST NOT perceive while user-paused!")

                    def decide_opportunity(self, *a, **kw):
                        self.calls += 1
                        raise AssertionError("MUST NOT draw gate while user-paused!")

                    def generate_until_eos_or_boundary(self, *a, **kw):
                        self.calls += 1
                        raise AssertionError("MUST NOT infer while user-paused!")

                runner = _ShouldNotBeCalledRunner()
                rt2._runner = runner
                self.assertEqual(rt2.resume_pending_generation()["status"], "blocked_by_user_control")
                r_ev = rt2._record_and_optionally_perceive(
                    lane="subject", action_kind="open_url", snap_id=None, snap=None,
                    url="https://www.tangshuang.net/1", title="暂停中网页", full_text="正文内容",
                    scroll_offset=0, viewport_chars=700, selected={}, unselected_candidates=[], note="t",
                )
                self.assertFalse(r_ev["subject_perceived"])
                self.assertEqual(runner.calls, 0)
                rt2.request_stop()
                rt2.clear_pause()
                self.assertEqual(rt2.resume_pending_generation()["control"], "stop")
                self.assertEqual(rt2.step_quiet_subject()["status"], "blocked_by_user_control")
                self.assertEqual(runner.calls, 0)
            finally:
                rt2.close()

    def test_technical_pause_resume_skips_gate_and_page_insertion(self) -> None:
        from runtime import IslandInternetRuntime  # type: ignore

        with tempfile.TemporaryDirectory() as tmp:
            rt = IslandInternetRuntime(Path(tmp) / "home")
            try:
                class _TechPausedRunner:
                    def __init__(self) -> None:
                        self.pending_gen = {"gen_seq": 7, "emitted_token_ids": [10, 11]}
                        self.active_context_ids = [100, 101, 102, 103]
                        self.context_start_abs_pos = 10
                        self.next_gen_seq = 7
                        self.gate_draws = self.perceives = self.gen_calls = 0
                        self.perceived_events: list[str] = []
                        self.snapshot_during_gen: dict[str, int] = {}

                    def perceive_external_text(self, text: str, *, label: str = "", event_id: str | None = None, **kw):
                        assert self.pending_gen is None
                        self.perceives += 1
                        self.perceived_events.append(str(event_id))
                        self.active_context_ids.extend([201, 202, 203])
                        return {"tokens": 3, "spikes": 1}

                    def decide_opportunity(self, *, spikes: int, is_post_event: bool):
                        assert self.pending_gen is None
                        self.gate_draws += 1
                        return {"gate_opened": False, "decision_source": "post_drain_no_call"}

                    def generate_until_eos_or_boundary(self, *, decision_source: str, **kw):
                        self.gen_calls += 1
                        self.snapshot_during_gen = {"perceives": self.perceives, "gate_draws": self.gate_draws}
                        self.pending_gen = None
                        self.next_gen_seq = 8
                        return {
                            "gen_seq": 7,
                            "finish_reason": "eos",
                            "matched_stop_token_id": 2,
                            "stop_source": "tokenizer_eos_token_id",
                            "forced_stop": False,
                            "stop_token_ids_snapshot": [2],
                            "output_token_ids": [10, 11, 12],
                            "raw_output_text": "旧旧完",
                        }

                class _Tok:
                    backend_kind = "test_stub_non_formal"
                    is_formal = False

                    def decode_tokens(self, ids: list[int]) -> str:
                        return "完" if ids == [12] else "旧旧完"

                r = _TechPausedRunner()
                rt._runner = r
                rt._backend = _Tok()
                ev = rt._record_and_optionally_perceive(
                    lane="subject", action_kind="open_url", snap_id=None, snap=None,
                    url="https://www.tangshuang.net/2", title="途中新网页", full_text="新正文",
                    scroll_offset=0, viewport_chars=700, selected={}, unselected_candidates=[], note="mid",
                )
                self.assertTrue(ev.get("queued_behind_pending_gen"))
                res = rt.resume_pending_generation()
                self.assertEqual(r.snapshot_during_gen, {"perceives": 0, "gate_draws": 0})
                self.assertEqual(res["generation"]["stop_cause"], "native_eos")
                self.assertEqual(res["generation"]["matched_stop_token_id"], 2)
                self.assertEqual(res["queue_drain"]["consumed_exp_ids"], [ev["exp_id"]])
                self.assertEqual(r.perceived_events, [f"web_exp_{ev['exp_id']}"])
            finally:
                rt.close()

    def test_double_wall_pause_two_pages_restart_native_finish_then_serve_in_order(self) -> None:
        from runtime import IslandInternetRuntime  # type: ignore
        from web_fetcher import PublicWebFetcher  # type: ignore

        routes = {
            "https://www.tangshuang.net/robots.txt": (200, {"content-type": "text/plain"}, b"User-agent: *\nDisallow: /wp-admin/\n"),
            "https://www.tangshuang.net/pageA": (200, {"content-type": "text/html; charset=utf-8"}, "<html><title>甲页</title><article><p>甲页客观正文第一段。</p></article></html>".encode("utf-8")),
            "https://www.tangshuang.net/pageB": (200, {"content-type": "text/html; charset=utf-8"}, "<html><title>乙页</title><article><p>乙页客观正文第二段。</p></article></html>".encode("utf-8")),
        }

        class _ScriptedRunner:
            def __init__(self, sb: dict) -> None:
                self.sb = sb

            @property
            def pending_gen(self):
                return self.sb["pending_gen"]

            @pending_gen.setter
            def pending_gen(self, val):
                self.sb["pending_gen"] = val

            @property
            def active_context_ids(self):
                return self.sb["active_context_ids"]

            @property
            def context_start_abs_pos(self):
                return self.sb["context_start_abs_pos"]

            @property
            def next_gen_seq(self):
                return self.sb["next_gen_seq"]

            @next_gen_seq.setter
            def next_gen_seq(self, val):
                self.sb["next_gen_seq"] = val

            def perceive_external_text(self, text: str, *, label: str = "", event_id: str | None = None, **kw):
                assert self.sb["pending_gen"] is None
                self.sb["perceived"].append((str(event_id), text))
                toks = 4 if "甲页" in text else 5
                self.sb["active_context_ids"].extend([900] * toks)
                return {"tokens": toks, "spikes": 1}

            def decide_opportunity(self, *, spikes: int, is_post_event: bool):
                assert self.sb["pending_gen"] is None
                self.sb["gate_calls"] += 1
                return {"gate_opened": False, "decision_source": "queued_page_no_call"}

            def generate_until_eos_or_boundary(self, **kw):
                self.sb["gen_calls"] += 1
                idx = self.sb["gen_calls"]
                if idx == 1:
                    self.sb["pending_gen"] = {"gen_seq": 7, "emitted_token_ids": [10, 11, 12, 13]}
                    return {"gen_seq": 7, "finish_reason": "machine_wall_limit", "stop_source": "machine_wall_limit", "forced_stop": True, "matched_stop_token_id": None, "stop_token_ids_snapshot": [2], "output_token_ids": [10, 11, 12, 13], "raw_output_text": "一二三四"}
                if idx == 2:
                    self.sb["pending_gen"] = {"gen_seq": 7, "emitted_token_ids": [10, 11, 12, 13, 14, 15]}
                    return {"gen_seq": 7, "finish_reason": "machine_wall_limit", "stop_source": "machine_wall_limit", "forced_stop": True, "matched_stop_token_id": None, "stop_token_ids_snapshot": [2], "output_token_ids": [10, 11, 12, 13, 14, 15], "raw_output_text": "一二三四五六"}
                self.sb["pending_gen"] = None
                self.sb["next_gen_seq"] = 8
                return {"gen_seq": 7, "finish_reason": "eos", "stop_source": "tokenizer_eos_token_id", "forced_stop": False, "matched_stop_token_id": 2, "stop_token_ids_snapshot": [2], "output_token_ids": [10, 11, 12, 13, 14, 15, 16], "raw_output_text": "一二三四五六完"}

        class _Tok:
            backend_kind = "test_stub_non_formal"
            is_formal = False
            _m = {10: "一", 11: "二", 12: "三", 13: "四", 14: "五", 15: "六", 16: "完"}

            def decode_tokens(self, ids: list[int]) -> str:
                return "".join(self._m.get(i, "?") for i in ids)

        sb = {"pending_gen": {"gen_seq": 7, "emitted_token_ids": [10, 11]}, "active_context_ids": [1] * 20, "context_start_abs_pos": 100, "next_gen_seq": 7, "perceived": [], "gate_calls": 0, "gen_calls": 0}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            fetcher = PublicWebFetcher(min_host_interval_sec=0.0, resolve_dns=False, transport=lambda u, h, t, m: routes[u])
            rt1 = IslandInternetRuntime(home, fetcher=fetcher)
            try:
                rt1._runner = _ScriptedRunner(sb)
                rt1._backend = _Tok()
                p1 = rt1.resume_pending_generation()
                self.assertEqual(p1["generation"]["stop_cause"], "machine_wall_limit")
                self.assertTrue(p1["generation"]["forced_stop"])
                ev_a = rt1.browse_url("https://www.tangshuang.net/pageA", lane="subject", action_kind="open_url")
                ev_b = rt1.browse_url("https://www.tangshuang.net/pageB", lane="subject", action_kind="open_url")
                p2 = rt1.resume_pending_generation()
                self.assertEqual(p2["pending_gen_pause_count"], 2)
                self.assertEqual(sb["perceived"], [])
            finally:
                rt1.close()

            rt2 = IslandInternetRuntime(home, fetcher=fetcher)
            try:
                rt2._runner = _ScriptedRunner(sb)
                rt2._backend = _Tok()
                fin = rt2.resume_pending_generation()
                self.assertEqual(fin["generation"]["stop_cause"], "native_eos")
                self.assertEqual(fin["generation"]["matched_stop_token_id"], 2)
                self.assertEqual(fin["queue_drain"]["consumed_exp_ids"], [ev_a["exp_id"], ev_b["exp_id"]])
                self.assertEqual([eid for eid, _ in sb["perceived"]], [f"web_exp_{ev_a['exp_id']}", f"web_exp_{ev_b['exp_id']}"])
                q_rows = rt2.store.conn.execute("SELECT status, input_span_start_abs_pos, input_span_end_abs_pos, consumed_tokens FROM pending_subject_queue ORDER BY original_exp_id").fetchall()
                self.assertEqual([tuple(r) for r in q_rows], [("consumed", 120, 124, 4), ("consumed", 124, 129, 5)])
                dup = rt2.resume_pending_generation()
                self.assertEqual(dup["status"], "no_pending_generation")
                self.assertEqual(len(sb["perceived"]), 2)
                self.assertEqual(rt2.store.conn.execute("SELECT COUNT(*) FROM model_outputs").fetchone()[0], 3)
            finally:
                rt2.close()

    def test_queue_skips_user_stop_stale_retracted_and_alarms_starvation(self) -> None:
        from runtime import IslandInternetRuntime  # type: ignore

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            rt = IslandInternetRuntime(home)
            try:
                class _SlowPauseRunner:
                    def __init__(self) -> None:
                        self.pending_gen = {"gen_seq": 1, "emitted_token_ids": [1]}
                        self.active_context_ids = [10] * 5
                        self.context_start_abs_pos = 0
                        self.next_gen_seq = 1
                        self.pause_budget = 3
                        self.perceived: list[str] = []

                    def perceive_external_text(self, text: str, *, event_id: str | None = None, **kw):
                        self.perceived.append(str(event_id))
                        self.active_context_ids.extend([5, 6])
                        return {"tokens": 2, "spikes": 0}

                    def decide_opportunity(self, **kw):
                        return {"gate_opened": False, "decision_source": "no_call"}

                    def generate_until_eos_or_boundary(self, **kw):
                        if self.pause_budget > 0:
                            self.pause_budget -= 1
                            return {"gen_seq": 1, "finish_reason": "machine_wall_limit", "stop_source": "machine_wall_limit", "forced_stop": True, "matched_stop_token_id": None, "stop_token_ids_snapshot": [2], "output_token_ids": [1], "raw_output_text": "一"}
                        self.pending_gen = None
                        self.next_gen_seq = 2
                        return {"gen_seq": 1, "finish_reason": "eos", "stop_source": "tokenizer_eos_token_id", "forced_stop": False, "matched_stop_token_id": 2, "stop_token_ids_snapshot": [2], "output_token_ids": [1, 2], "raw_output_text": "一完"}

                class _Tok:
                    backend_kind = "test_stub_non_formal"
                    is_formal = False

                    def decode_tokens(self, ids: list[int]) -> str:
                        return "完" if ids else ""

                r = _SlowPauseRunner()
                rt._runner = r
                rt._backend = _Tok()
                e_ret = rt._record_and_optionally_perceive(lane="subject", action_kind="open_url", snap_id=None, snap=None, url="https://www.tangshuang.net/ret", title="撤回页", full_text="撤回内容", scroll_offset=0, viewport_chars=700, selected={}, unselected_candidates=[], note="ret")
                e_old = rt._record_and_optionally_perceive(lane="subject", action_kind="open_url", snap_id=None, snap=None, url="https://www.tangshuang.net/old", title="过期页", full_text="过期内容", scroll_offset=0, viewport_chars=700, selected={}, unselected_candidates=[], note="old", expires_utc="2000-01-01T00:00:00Z")
                e_ok = rt._record_and_optionally_perceive(lane="subject", action_kind="open_url", snap_id=None, snap=None, url="https://www.tangshuang.net/ok", title="有效页", full_text="有效内容", scroll_offset=0, viewport_chars=700, selected={}, unselected_candidates=[], note="ok")
                self.assertTrue(rt.store.retract_pending_subject(e_ret["exp_id"], reason="operator_retracted"))
                rt.request_stop()
                self.assertEqual(rt.drain_pending_subject_queue()["status"], "blocked_by_user_control:stop")
                rt.clear_stop()
                for _ in range(3):
                    pr = rt.resume_pending_generation()
                self.assertTrue(pr["starvation_alarm"])
                self.assertTrue(any("pending_queue_starved" in x for x in compute_health_from_home(home, process_alive=True)["reasons"]))
                fin = rt.resume_pending_generation()
                self.assertEqual(fin["queue_drain"]["consumed_exp_ids"], [e_ok["exp_id"]])
                self.assertEqual(r.perceived, [f"web_exp_{e_ok['exp_id']}"])
            finally:
                rt.close()

    def test_cross_db_crash_reconciliation_and_pre_gen_mid_rollover_span(self) -> None:
        from runtime import IslandInternetRuntime  # type: ignore

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            subj_dir = home / "subject"
            subj_dir.mkdir(parents=True, exist_ok=True)
            sc = sqlite3.connect(str(subj_dir / "free_life.sqlite3"))
            sc.row_factory = sqlite3.Row
            sc.execute("CREATE TABLE external_events (event_id TEXT PRIMARY KEY, status TEXT, consumed_tokens INTEGER, total_tokens INTEGER, error TEXT)")
            sc.commit()

            class _FakeFreeStore:
                def __init__(self, conn):
                    self.conn = conn

            class _CrashDedupRunner:
                pending_gen = None
                context_start_abs_pos = 100
                active_context_ids = [0] * 80
                next_gen_seq = 5
                perceive_calls = 0

                def perceive_external_text(self, *a, **kw):
                    self.perceive_calls += 1
                    raise AssertionError("already consumed in subject DB!")

                def generate_until_eos_or_boundary(self, **kw):
                    self.context_start_abs_pos = 140
                    self.active_context_ids = [0] * 40
                    return {"gen_seq": 5, "finish_reason": "eos", "stop_source": "tokenizer_eos_token_id", "forced_stop": False, "matched_stop_token_id": 2, "stop_token_ids_snapshot": [2], "output_token_ids": [1], "raw_output_text": "好"}

            class _Tok:
                backend_kind = "test_stub_non_formal"
                is_formal = False

                def decode_tokens(self, ids: list[int]) -> str:
                    return "好"

            rt = IslandInternetRuntime(home)
            try:
                rt._free_store = _FakeFreeStore(sc)
                runner = _CrashDedupRunner()
                rt._runner = runner
                rt._backend = _Tok()
                eid = rt.store.record_experience(lane="subject", action_kind="open_url", snapshot_id=None, url="https://www.tangshuang.net/crash", title="崩溃页", scroll_offset=0, viewport_chars=10, total_chars=10, visible_text="正文", selected={}, unselected_candidates=[], change_status="new", diff_summary="", consumed_by_subject=False, note="queued_behind_pending_gen")
                rt.store.enqueue_pending_subject(original_exp_id=eid, action_kind="open_url", title="崩溃页", perception_text="来源：崩溃页\n正文")
                sc.execute("INSERT INTO external_events VALUES(?, 'consumed', 12, 12, '')", (f"web_exp_{eid}",))
                sc.commit()
                qd = rt.drain_pending_subject_queue()
                self.assertEqual(qd["reconciled_exp_ids"], [eid])
                self.assertEqual(runner.perceive_calls, 0)

                rt._append_recent_exp_id(2)
                rt._record_exp_token_span(2, 60, 130)
                rt._append_recent_exp_id(3)
                rt._record_exp_token_span(3, 145, 180)
                r1 = rt._run_and_record_generation(decision_source="quiet_opportunity_non_spike", per_gen_wall_sec=5.0)
                r2 = rt._run_and_record_generation(decision_source="quiet_opportunity_non_spike", per_gen_wall_sec=5.0)
                self.assertFalse(r1["dedup_reused"])
                self.assertTrue(r2["dedup_reused"])
                self.assertEqual(r1["pre_gen_effective_active_ctx_exp_ids"], [2, 3])
                links = {str(r["src_id"]): str(r["link_kind"]) for r in rt.store.conn.execute("SELECT src_id, link_kind FROM trace_links WHERE dst_table='model_outputs'").fetchall()}
                self.assertEqual(links["2"], "effective_at_gen_start_evicted_mid_gen")
                self.assertEqual(links["3"], "effective_in_active_ctx")
            finally:
                rt.close()
                sc.close()

    def test_context_scope_separates_all_perceived_from_active_kv_window(self) -> None:
        from runtime import IslandInternetRuntime  # type: ignore

        with tempfile.TemporaryDirectory() as tmp:
            rt = IslandInternetRuntime(Path(tmp) / "home")
            try:
                class _RolloverRunner:
                    context_start_abs_pos = 100
                    active_context_ids = [0] * 80
                    next_gen_seq = 0
                    pending_gen = None

                    def generate_until_eos_or_boundary(self, **kw):
                        return {"gen_seq": 0, "finish_reason": "eos", "stop_source": "tokenizer_eos_token_id", "forced_stop": False, "matched_stop_token_id": 2, "stop_token_ids_snapshot": [2], "output_token_ids": [1], "raw_output_text": "好"}

                class _Tok:
                    backend_kind = "test_stub_non_formal"
                    is_formal = False

                    def decode_tokens(self, ids: list[int]) -> str:
                        return "好"

                rt._runner = _RolloverRunner()
                rt._backend = _Tok()
                rt._append_recent_exp_id(1)
                rt._record_exp_token_span(1, 0, 50)
                rt._append_recent_exp_id(2)
                rt._record_exp_token_span(2, 60, 130)
                rt._append_recent_exp_id(3)
                rt._record_exp_token_span(3, 130, 180)
                rt._run_and_record_generation(decision_source="quiet_opportunity_non_spike", per_gen_wall_sec=5.0)
                scope = json.loads(rt.store.conn.execute("SELECT context_scope_json FROM model_outputs LIMIT 1").fetchone()[0])
                self.assertEqual(scope["evicted_exp_ids"], [1])
                self.assertEqual(scope["effective_active_ctx_exp_ids"], [2, 3])
            finally:
                rt.close()

    def test_entrypoints_do_not_clear_user_pause_or_stop_on_startup(self) -> None:
        for fn in ("cli.py", "run_web14_yi9b.py"):
            src = (PKG / fn).read_text(encoding="utf-8")
            self.assertNotIn('set_state("pause_requested", "0")', src, fn)
            self.assertNotIn('set_state("stop_requested", "0")', src, fn)
            self.assertIn("blocked_by_user_control", src, fn)


if __name__ == "__main__":
    unittest.main()
