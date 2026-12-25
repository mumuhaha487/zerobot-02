"""CPU interface and identifiability-invariant tests for exp03_reentry v2.

FIXTURES ONLY: FixtureBackend / TinyFixtureLM are tiny non-language test doubles
used solely to exercise call, cache, callback-kind, counterfactual and logging
contracts.  No test here is a research simulation or evidence about real
Yi-1.5-9B behavior.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from reentry import cli, runtime
from reentry.audit import audit_run
from reentry.branch import ModulationSpec, TorchActivationBranch
from reentry.mapping import build_shared_maps, branch_bound, compute_branch_delta
from reentry.model_entry import FormalBackend, validate_local_assets
from reentry.protocol import (
    EmptyStartInputError,
    FormalAssetError,
    ProtocolError,
    load_protocol,
    sha256_file,
    with_overrides,
)
from reentry.sampling import make_rng, sample_next_token
from reentry.snn import PlasticSNN, evolve_silence
from tests.fixture_backend import FixtureBackend, FixtureTokenizer


ROOT = Path(__file__).resolve().parents[1]
TEST_TMP_ROOT = ROOT / ".test_tmp"
ALL_V2_ARMS = (
    "normal", "cut_first_feedback", "scrambled_first_feedback",
    "call_no_branch", "matched_random_branch",
)
V1_PRESERVED_HASHES = {
    # Historical v1 config/prereg copied into this integrated directory; old logs
    # and test outputs were intentionally not copied.
    "config/frozen_protocol.json": "f727123b951c1d9784eeeaac794baeabcaaddb114975193b539656e1ee31e30b",
    "PREREGISTRATION.md": "c10d25c85808be64ebffd60764ff5f889dcacb55445f30e5a3f69da4bd2f70c9",
}


class BaseCase(unittest.TestCase):
    def make_tmp(self) -> Path:
        TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
        p = Path(tempfile.mkdtemp(prefix="case_", dir=TEST_TMP_ROOT))
        self.addCleanup(shutil.rmtree, p, ignore_errors=True)
        return p

    def event_proto(self):
        base = load_protocol()
        return with_overrides(base, snn={"noise_sigma": 3.0, "max_silence_steps": 8, "event_min_spikes": 1})

    def run_fixture(self, *, proto=None, backend=None, arms=("normal",), modes=("background_noise",),
                    out_dir: Path | None = None, start="neutral scene", unrelated=("unrelated a",)):
        proto = proto or self.event_proto()
        backend = backend if backend is not None else FixtureBackend()
        out_dir = out_dir or (self.make_tmp() / "run")
        index = runtime.run_experiment(
            proto, backend, start_text=start, unrelated_texts=list(unrelated),
            out_dir=out_dir, arms=tuple(arms), silence_modes=tuple(modes),
        )
        return index, out_dir, backend

    @staticmethod
    def reads_rows(out_dir: Path, arm: str):
        return [
            json.loads(x) for x in (out_dir / "arms" / arm / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
        ]


class TestVersioningAndStartup(BaseCase):
    def test_v1_artifacts_preserved_and_v2_protocol_is_default(self):
        for rel, expected in V1_PRESERVED_HASHES.items():
            self.assertEqual(sha256_file(ROOT / rel), expected, f"v1 artifact changed: {rel}")
        v2 = load_protocol()
        self.assertEqual(v2.protocol_id, "ZeroBot02_SelfGeneratedReentry_Minimal_v2")
        self.assertEqual(tuple(v2.arms), ALL_V2_ARMS)
        self.assertGreater(v2.seeds.first_feedback_scramble, 0)
        v1 = load_protocol(ROOT / "config" / "frozen_protocol.json")
        self.assertEqual(v1.protocol_id, "ZeroBot02_SelfGeneratedReentry_Minimal_v1")
        self.assertIn("cut_reentry", v1.arms)
        self.assertEqual(v1.seeds.first_feedback_scramble, 0)
        # No numeric mechanism parameter changed between v1 and v2.
        self.assertEqual(v1.snn, v2.snn)
        self.assertEqual(v1.branch, v2.branch)
        self.assertEqual(v1.generation, v2.generation)
        self.assertEqual(v1.model, v2.model)

    def test_empty_input_does_not_secretly_fill_text(self):
        fb = FixtureBackend()
        self.assertEqual(fb.encode_exact_text(""), [])
        with self.assertRaises(EmptyStartInputError):
            runtime.run_experiment(
                self.event_proto(), fb, start_text="", unrelated_texts=["unrelated"],
                out_dir=self.make_tmp() / "empty_start", arms=("normal",), silence_modes=("silent_exact",),
            )
        self.assertEqual(fb.calls, [])
        with self.assertRaises(EmptyStartInputError):
            runtime.run_experiment(
                self.event_proto(), fb, start_text="neutral", unrelated_texts=[""],
                out_dir=self.make_tmp() / "empty_unrelated", arms=("normal",), silence_modes=("silent_exact",),
            )
        self.assertEqual(fb.calls, [])

    def test_formal_asset_failure_is_explicit_no_fallback(self):
        tmp = self.make_tmp()
        with self.assertRaises(FormalAssetError):
            validate_local_assets(tmp / "missing_model", tmp / "missing_adapter")
        with self.assertRaises(FormalAssetError):
            FormalBackend.from_local_assets(tmp / "missing_model", tmp / "missing_adapter", load_protocol(), tmp / "out")

    def test_cli_missing_assets_fails_without_calling_fixture_model(self):
        tmp = self.make_tmp()
        start = tmp / "start.txt"
        unrel = tmp / "unrelated.txt"
        start.write_text("neutral observation", encoding="utf-8")
        unrel.write_text("unrelated observation", encoding="utf-8")
        out = tmp / "out_missing_assets"
        rc = cli.main([
            "--model-path", str(tmp / "no_model"),
            "--adapter-path", str(tmp / "no_adapter"),
            "--start-text-file", str(start),
            "--unrelated-text-file", str(unrel),
            "--out-dir", str(out),
        ])
        self.assertEqual(rc, 20)
        failure = json.loads((out / "failure.json").read_text(encoding="utf-8"))
        self.assertFalse(failure["fallback_used"])
        self.assertEqual(failure["error_type"], "FormalAssetError")
        self.assertFalse((out / "manifest.json").exists())
        self.assertFalse((out / "trajectory.jsonl").exists())

    def test_cli_dummy_assets_fail_explicitly_when_deps_or_runtime_missing(self):
        tmp = self.make_tmp()
        model = tmp / "model"
        adapter = tmp / "adapter"
        model.mkdir()
        adapter.mkdir()
        (model / "config.json").write_text('{"hidden_size": 32}', encoding="utf-8")
        (model / "tokenizer.json").write_text("{}", encoding="utf-8")
        (model / "model.safetensors").write_bytes(b"not-a-real-model")
        (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        (adapter / "adapter_model.safetensors").write_bytes(b"not-a-real-adapter")
        start = tmp / "start.txt"
        unrel = tmp / "unrelated.txt"
        start.write_text("neutral", encoding="utf-8")
        unrel.write_text("unrelated", encoding="utf-8")
        out = tmp / "out_dummy"
        rc = cli.main([
            "--model-path", str(model), "--adapter-path", str(adapter),
            "--start-text-file", str(start), "--unrelated-text-file", str(unrel),
            "--out-dir", str(out),
        ])
        self.assertIn(rc, (20, 21, 22))
        failure = json.loads((out / "failure.json").read_text(encoding="utf-8"))
        self.assertFalse(failure["fallback_used"])
        self.assertIn(failure["error_type"], ("MissingDependencyError", "FormalAssetError", "ProtocolError"))
        self.assertFalse((out / "arms").exists())

    def test_output_dir_nonempty_is_never_overwritten(self):
        tmp = self.make_tmp()
        out = tmp / "existing"
        out.mkdir()
        (out / "keep.txt").write_text("keep", encoding="utf-8")
        with self.assertRaises(ProtocolError):
            runtime.run_experiment(
                self.event_proto(), FixtureBackend(), start_text="neutral", unrelated_texts=["unrelated"],
                out_dir=out, arms=("normal",), silence_modes=("silent_exact",),
            )
        self.assertEqual((out / "keep.txt").read_text(encoding="utf-8"), "keep")

    def test_parked_silence_does_not_force_call(self):
        proto = with_overrides(load_protocol(), snn={"max_silence_steps": 8})
        fb = FixtureBackend(hidden_mode="zero")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal",), modes=("silent_exact",),
        )
        self.assertEqual([c["phase"] for c in fb.calls], ["first_generation", "unrelated"])
        arm = index["arm_summaries"]["normal"]
        self.assertEqual(arm["silences"][0]["steps_run"], 8)
        self.assertFalse(arm["silences"][0]["internal_event"])
        self.assertEqual(arm["silences"][0]["reentry_status"], "not_called_no_internal_event")
        self.assertEqual(arm["full_denominators"]["reentry_called_total"], 0)
        rows = self.reads_rows(out, "normal")
        reentry = [r for r in rows if r.get("record_type") == "reentry"][0]
        self.assertFalse(reentry["reentry_called"])
        self.assertEqual(reentry["output_ids"], [])

    def test_background_noise_is_content_free_and_can_trigger_without_forced_timer(self):
        proto = with_overrides(load_protocol(), snn={"noise_sigma": 5.0, "max_silence_steps": 10, "event_min_spikes": 1})
        fb = FixtureBackend(hidden_mode="zero")
        index, _, _ = self.run_fixture(proto=proto, backend=fb, arms=("normal",), modes=("background_noise",))
        sil = index["arm_summaries"]["normal"]["silences"][0]
        self.assertTrue(sil["internal_event"])
        self.assertLessEqual(sil["event_step"], 10)
        self.assertEqual(fb.calls[-1]["phase"], "reentry")

    def test_bos_missing_blocks_reentry_without_substitution(self):
        proto = self.event_proto()
        fb = FixtureBackend(bos_token=None)
        index, out, _ = self.run_fixture(proto=proto, backend=fb, arms=("normal",), modes=("background_noise",))
        self.assertEqual([c["phase"] for c in fb.calls], ["first_generation", "unrelated"])
        sil = index["arm_summaries"]["normal"]["silences"][0]
        self.assertEqual(sil["reentry_status"], "blocked_no_confirmed_bos")
        rows = self.reads_rows(out, "normal")
        rec = [r for r in rows if r.get("record_type") == "reentry"][0]
        self.assertFalse(rec["reentry_called"])
        self.assertEqual(rec["start_input_ids"], [])
        self.assertIn("no other token was substituted", rec["error"])

    def test_cut_first_feedback_still_allows_same_rule_later_call(self):
        """Regression for v1 error: cutting first feedback must not ban later speech."""
        proto = self.event_proto()
        fb = FixtureBackend()
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal", "cut_first_feedback", "scrambled_first_feedback"),
            modes=("background_noise",),
        )
        reentry_calls = [c for c in fb.calls if c["phase"] == "reentry"]
        self.assertEqual(len(reentry_calls), 3)
        self.assertTrue(all(c["input_ids"] == [1] for c in reentry_calls))
        self.assertTrue(all(c["fresh_cache"] for c in reentry_calls))
        self.assertTrue(all(c["decode_seed"] == proto.seeds.later_decode for c in reentry_calls))
        self.assertTrue(all(c["modulation_active"] and c["modulation_mode"] == "normal" for c in reentry_calls))
        for arm in ("normal", "cut_first_feedback", "scrambled_first_feedback"):
            sil = index["arm_summaries"][arm]["silences"][0]
            self.assertTrue(sil["reentry_called"], arm)
            self.assertIn(sil["reentry_status"], ("called_nonempty", "called_direct_end", "called_empty_text"))
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["prefix_identical_across_arms"])
        self.assertNotIn("cut_no_reentry_call", report["global_counts"]["reentry_statuses"])

    def test_failed_first_generation_aborted_arm_logged_and_audit_accepts(self):
        proto = self.event_proto()
        fb = FixtureBackend(fail_phase="first_generation")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal",), modes=("background_noise",),
        )
        arm = index["arm_summaries"]["normal"]
        self.assertTrue(arm["aborted"])
        self.assertEqual(arm["first_generation"]["status"], "failed")
        self.assertEqual(arm["silences"], [])
        self.assertEqual(arm["full_denominators"]["first_generation_statuses"], {"failed": 1})
        self.assertEqual(arm["full_denominators"]["reentry_records"], 0)
        self.assertEqual(len(fb.calls), 1)  # only the failed first call attempt; no forced later call
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertEqual(report["aborted_arms"], ["normal"])
        self.assertIsNone(report["prefix_identical_across_arms"])


class TestTwinStreamsCacheAndLogging(BaseCase):
    def test_twin_copies_have_same_prefix_and_independent_later_stream(self):
        proto = self.event_proto()
        fb = FixtureBackend()
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=ALL_V2_ARMS, modes=("background_noise",),
        )
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["prefix_identical_across_arms"])
        self.assertEqual(report["prefix_comparable_arms"], list(ALL_V2_ARMS))
        first_hashes = {s["first_generation"]["output_sha256"] for s in index["arm_summaries"].values()}
        self.assertEqual(len(first_hashes), 1)
        unrel_hashes = {
            tuple(u["output_sha256"] for u in s["unrelated"]) for s in index["arm_summaries"].values()
        }
        self.assertEqual(len(unrel_hashes), 1)
        reentry_calls = [c for c in fb.calls if c["phase"] == "reentry"]
        self.assertEqual(len(reentry_calls), len(ALL_V2_ARMS))
        self.assertTrue(all(c["decode_seed"] == proto.seeds.later_decode for c in reentry_calls))
        self.assertTrue(all(c["input_ids"] == [1] for c in reentry_calls))
        self.assertTrue(all(c["fresh_cache"] for c in reentry_calls))

    def test_first_segment_length_does_not_shift_later_rng(self):
        proto_a = self.event_proto()
        fb_a = FixtureBackend(output_len_by_phase={"first_generation": 1, "unrelated": 3, "reentry": 2})
        fb_b = FixtureBackend(output_len_by_phase={"first_generation": 7, "unrelated": 3, "reentry": 2})
        idx_a, _, _ = self.run_fixture(proto=proto_a, backend=fb_a, arms=("normal",), modes=("background_noise",))
        idx_b, _, _ = self.run_fixture(proto=proto_a, backend=fb_b, arms=("normal",), modes=("background_noise",))
        a_re = [c for c in fb_a.calls if c["phase"] == "reentry"][0]
        b_re = [c for c in fb_b.calls if c["phase"] == "reentry"][0]
        self.assertEqual(idx_a["arm_summaries"]["normal"]["first_generation"]["output_length_tokens"], 1)
        self.assertEqual(idx_b["arm_summaries"]["normal"]["first_generation"]["output_length_tokens"], 7)
        self.assertEqual(a_re["decode_seed"], proto_a.seeds.later_decode)
        self.assertEqual(b_re["decode_seed"], proto_a.seeds.later_decode)
        logits = np.linspace(-1.0, 1.0, 16)
        r1 = make_rng(proto_a.seeds.later_decode)
        _ = [r1.random() for _ in range(50)]
        r2 = make_rng(proto_a.seeds.later_decode)
        tok_fresh = [sample_next_token(logits, temperature=0.8, top_p=0.9, repetition_penalty=1.0, rng=r2)
                     for _ in range(5)]
        r3 = make_rng(proto_a.seeds.later_decode)
        tok_repeat = [sample_next_token(logits, temperature=0.8, top_p=0.9, repetition_penalty=1.0, rng=r3)
                      for _ in range(5)]
        self.assertEqual(tok_fresh, tok_repeat)

    def test_arm_semantics_and_no_cross_round_cache(self):
        proto = self.event_proto()
        fb = FixtureBackend(hidden_mode="analog")
        self.run_fixture(proto=proto, backend=fb, arms=ALL_V2_ARMS, modes=("background_noise",))
        for call in [c for c in fb.calls if c["phase"] == "reentry"]:
            self.assertEqual(call["input_ids"], [1])
            self.assertTrue(call["fresh_cache"])
        self.assertEqual([c["phase"] for c in fb.calls].count("reentry"), 5)
        # Reentry branch modes: normal/cut/scrambled all normal; call_no_branch off; matched sham.
        by_arm_order = [c for c in fb.calls if c["phase"] == "reentry"]
        modes = [(c["modulation_active"], c["modulation_mode"]) for c in by_arm_order]
        self.assertEqual(modes, [(True, "normal"), (True, "normal"), (True, "normal"), (False, "off"), (True, "sham")])

    def test_logging_does_not_control_runtime(self):
        proto = self.event_proto()
        tmp = self.make_tmp()
        fb_a = FixtureBackend()
        _, out_a, _ = self.run_fixture(proto=proto, backend=fb_a, arms=("normal",), modes=("background_noise",),
                                       out_dir=tmp / "normal_log")
        fb_b = FixtureBackend()
        with mock.patch.object(runtime.TrajectoryWriter, "emit", lambda self, record: None):
            _, out_b, _ = self.run_fixture(proto=proto, backend=fb_b, arms=("normal",), modes=("background_noise",),
                                           out_dir=tmp / "noop_log")
        sa = json.loads((out_a / "arms" / "normal" / "summary.json").read_text(encoding="utf-8"))
        sb = json.loads((out_b / "arms" / "normal" / "summary.json").read_text(encoding="utf-8"))
        for key in ("first_generation", "unrelated", "silences", "full_denominators", "arm", "protocol_sha256"):
            self.assertEqual(sa[key], sb[key])
        self.assertEqual([c["input_ids"] for c in fb_a.calls], [c["input_ids"] for c in fb_b.calls])
        self.assertEqual((out_b / "arms" / "normal" / "trajectory.jsonl").read_text(encoding="utf-8"), "")

    def test_cut_induced_snn_differences_are_not_audit_anomalies(self):
        proto = self.event_proto()
        fb = FixtureBackend(hidden_mode="analog")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal", "cut_first_feedback"),
            modes=("silent_exact", "background_noise"),
            start="neutral scene", unrelated=("unrelated a",),
        )
        n_first = index["arm_summaries"]["normal"]["first_generation"]
        c_first = index["arm_summaries"]["cut_first_feedback"]["first_generation"]
        self.assertEqual(n_first["output_sha256"], c_first["output_sha256"])
        self.assertEqual(n_first["first_feedback_self_steps"], c_first["first_feedback_self_steps"])
        self.assertGreater(n_first["self_feedback_applied_input_l2_sum"], 0.0)
        self.assertEqual(c_first["self_feedback_applied_input_l2_sum"], 0.0)
        self.assertNotEqual(n_first["snn_digest_after"], c_first["snn_digest_after"])
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["prefix_identical_across_arms"])
        self.assertEqual(report["prefix_comparable_arms"], ["normal", "cut_first_feedback"])
        self.assertIn("outcome differences", report["causal_reading_guard"] + " " + report["outcome_differences_note"])


class TestFirstFeedbackAlignmentAndCounterfactual(BaseCase):
    def test_only_scene_no_self_generated_output_gives_same_snn_state(self):
        proto = self.event_proto()
        fb = FixtureBackend(output_mode="direct_end")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb,
            arms=("normal", "cut_first_feedback", "scrambled_first_feedback"),
            modes=("background_noise",),
        )
        digests = set()
        for arm in ("normal", "cut_first_feedback", "scrambled_first_feedback"):
            f = index["arm_summaries"][arm]["first_generation"]
            self.assertEqual(f["output_length_tokens"], 0)
            self.assertEqual(f["first_feedback_scene_steps"], 1)
            self.assertEqual(f["first_feedback_self_steps"], 0)
            self.assertEqual(f["self_feedback_applied_input_l2_sum"], 0.0)
            self.assertIs(f["last_generated_token_entered_next_forward"], False)
            self.assertEqual(f["token_feedback_alignment"], "no_self_generated_token")
            digests.add(f["snn_digest_after"])
        self.assertEqual(len(digests), 1)
        rows = self.reads_rows(out, "cut_first_feedback")
        first = [r for r in rows if r.get("record_type") == "first_generation"][0]
        self.assertEqual([e["input_kind"] for e in first["snn_feedback_step_log"]], ["scene_prefill"])
        self.assertEqual(first["snn_feedback_step_log"][0]["applied_kind"], "scene_shared_real")
        self.assertTrue(audit_run(out)["invariants_ok"])

    def test_truncation_last_token_not_claimed_collected(self):
        proto = self.event_proto()
        fb = FixtureBackend(hidden_mode="analog", output_len_by_phase={
            "first_generation": 3, "unrelated": 3, "reentry": 2,
        })
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal", "cut_first_feedback"),
            modes=("background_noise",),
        )
        for arm in ("normal", "cut_first_feedback"):
            f = index["arm_summaries"]["normal" if arm == "normal" else arm]["first_generation"]
            self.assertEqual(f["finish_reason"], "length")
            self.assertEqual(f["output_length_tokens"], 3)
            self.assertEqual(f["first_feedback_scene_steps"], 1)
            self.assertEqual(f["first_feedback_self_steps"], 2)  # 3rd sampled token never entered next forward
            self.assertEqual(f["snn_time_steps_total"], 3)
            self.assertIs(f["last_generated_token_entered_next_forward"], False)
            self.assertEqual(f["token_feedback_alignment"], "last_generated_token_not_entered_next_forward")
        rows_n = self.reads_rows(out, "normal")
        rows_c = self.reads_rows(out, "cut_first_feedback")
        fn = [r for r in rows_n if r.get("record_type") == "first_generation"][0]
        fc = [r for r in rows_c if r.get("record_type") == "first_generation"][0]
        self.assertEqual(len(fn["snn_feedback_step_log"]), 3)
        self.assertEqual(len(fc["snn_feedback_step_log"]), 3)
        self.assertEqual([e["applied_kind"] for e in fn["snn_feedback_step_log"]],
                         ["scene_shared_real", "real_generated_feedback", "real_generated_feedback"])
        self.assertEqual([e["applied_kind"] for e in fc["snn_feedback_step_log"]],
                         ["scene_shared_real", "zero_input_time_step", "zero_input_time_step"])
        self.assertGreater(fn["self_feedback_applied_input_l2_sum"], 0.0)
        self.assertEqual(fc["self_feedback_applied_input_l2_sum"], 0.0)
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["prefix_identical_across_arms"])

    def test_scrambled_first_feedback_matches_norm_with_content_free_direction(self):
        proto = self.event_proto()
        fb = FixtureBackend(hidden_mode="analog", output_len_by_phase={
            "first_generation": 4, "unrelated": 3, "reentry": 2,
        })
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb,
            arms=("normal", "scrambled_first_feedback", "cut_first_feedback"),
            modes=("background_noise",),
        )
        rows = {a: self.reads_rows(out, a) for a in ("normal", "scrambled_first_feedback", "cut_first_feedback")}
        firsts = {
            a: [r for r in rows[a] if r.get("record_type") == "first_generation"][0]
            for a in rows
        }
        nlog = firsts["normal"]["snn_feedback_step_log"]
        slog = firsts["scrambled_first_feedback"]["snn_feedback_step_log"]
        clog = firsts["cut_first_feedback"]["snn_feedback_step_log"]
        self.assertEqual(len(nlog), 4)
        self.assertEqual(len(slog), 4)
        self.assertEqual(len(clog), 4)
        cosines = []
        for i in range(1, 4):
            self.assertEqual(nlog[i]["applied_kind"], "real_generated_feedback")
            self.assertEqual(slog[i]["applied_kind"], "scrambled_matched_norm_content_free")
            self.assertEqual(clog[i]["applied_kind"], "zero_input_time_step")
            self.assertAlmostEqual(nlog[i]["input_l2_applied"], slog[i]["input_l2_applied"], places=6)
            self.assertAlmostEqual(nlog[i]["input_l2_real"], slog[i]["input_l2_real"], places=6)
            self.assertEqual(clog[i]["input_l2_applied"], 0.0)
            self.assertIsNotNone(slog[i]["cosine_to_real_input"])
            cosines.append(slog[i]["cosine_to_real_input"])
        self.assertTrue(any(abs(c - 1.0) > 1e-4 for c in cosines))
        self.assertAlmostEqual(
            firsts["normal"]["self_feedback_applied_input_l2_sum"],
            firsts["scrambled_first_feedback"]["self_feedback_applied_input_l2_sum"],
            places=5,
        )
        # Actual spikes/residual state are recorded even if nonlinear dynamics differ.
        self.assertNotEqual(firsts["normal"]["snn_digest_after"], firsts["scrambled_first_feedback"]["snn_digest_after"])
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["prefix_identical_across_arms"])

    def test_formal_generate_loop_step_kinds_truncation_direct_end_and_fresh_cache(self):
        """Tiny non-language torch module tests the real generate loop only."""
        import torch

        proto, maps = self._test_maps()
        dim, vocab = 32, 128
        n_layers = proto.model.capture_layer_index + 1

        class TinyLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(dim, dim)

            def forward(self, x):
                return self.lin(x)

        class TinyFixtureLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(7)
                self.embed = torch.nn.Embedding(vocab, dim)
                self.layers = torch.nn.ModuleList([TinyLayer() for _ in range(n_layers)])
                self.head = torch.nn.Linear(dim, vocab, bias=False)
                self.forward_log = []

            def forward(self, input_ids, attention_mask=None, past_key_values=None,
                        use_cache=True, return_dict=True):
                self.forward_log.append({
                    "shape": tuple(int(x) for x in input_ids.shape),
                    "past_is_none": past_key_values is None,
                })
                x = self.embed(input_ids)
                for layer in self.layers:
                    x = layer(x)
                logits = self.head(x)
                return types.SimpleNamespace(logits=logits, past_key_values={"fresh_local": object()})

        lm = TinyFixtureLM()
        fb = object.__new__(FormalBackend)
        fb.model = lm
        fb.layers = lm.layers
        fb.tokenizer = FixtureTokenizer(bos_token_id=1)
        fb.torch = torch
        fb.protocol = proto
        fb._vocab_size = vocab
        fb._eos_ids = ()
        fb._stop_ids = ()
        fb._bos_token_id = 1
        fb.device = "cpu"
        fb._inference_count = 0
        fb.active_adapters = ("v18",)
        fb.trainable_parameters = 0
        fb.asset_audit = {}

        # Direct end: only scene_prefill step; no self-generated token feedback.
        direct_req = runtime._begin_request(
            proto, phase="first_generation", input_ids=[11, 12, 13], max_new_tokens=3,
            decode_seed=proto.seeds.first_decode, capture_layer_index=proto.model.capture_layer_index,
        )
        direct_req.stop_token_ids = tuple(range(vocab))
        direct_events: list[tuple[int, str, int]] = []
        direct_res = fb.generate(direct_req, on_step=lambda h, s, k: direct_events.append((s, k, int(h.size))))
        self.assertEqual(direct_res.status, "called_direct_end")
        self.assertEqual(direct_res.output_ids, [])
        self.assertEqual(direct_events, [(0, "scene_prefill", dim)])

        # Length-truncated 3-token call: step 0 scene + steps 1,2 feedback; step 3 never happens.
        lm.forward_log.clear()
        len_req = runtime._begin_request(
            proto, phase="first_generation", input_ids=[11, 12, 13], max_new_tokens=3,
            decode_seed=proto.seeds.first_decode, capture_layer_index=proto.model.capture_layer_index,
        )
        len_events: list[tuple[int, str, int]] = []
        len_res = fb.generate(len_req, on_step=lambda h, s, k: len_events.append((s, k, int(h.size))))
        self.assertEqual(len_res.status, "called_nonempty")
        self.assertEqual(len_res.output_ids.__len__(), 3)
        self.assertEqual(len_res.finish_reason, "length")
        self.assertEqual([(s, k) for s, k, _ in len_events],
                         [(0, "scene_prefill"), (1, "generated_token_feedback"), (2, "generated_token_feedback")])
        self.assertTrue(lm.forward_log[0]["past_is_none"])
        self.assertTrue(all(not x["past_is_none"] for x in lm.forward_log[1:]))

        # Fresh BOS reentry with temporary branch: past=None on first forward, then fresh local cache.
        lm.forward_log.clear()
        trace = np.linspace(0.0, 1.0, proto.snn.n_neurons)
        mod = ModulationSpec(mode="normal", snn_trace=trace, maps=maps, branch=proto.branch)
        reentry_req = runtime._begin_request(
            proto, phase="reentry", input_ids=[1], max_new_tokens=3,
            decode_seed=proto.seeds.later_decode, capture_layer_index=None, modulation=mod,
        )
        reentry_res = fb.generate(reentry_req, on_step=None)
        self.assertEqual(reentry_res.prompt_ids, [1])
        self.assertTrue(reentry_res.used_fresh_cache)
        self.assertEqual(lm.forward_log[0]["shape"], (1, 1))
        self.assertTrue(lm.forward_log[0]["past_is_none"])
        self.assertGreaterEqual(len(lm.forward_log), 1)
        self.assertTrue(reentry_res.branch_meta["active"])
        self.assertLessEqual(
            reentry_res.branch_meta["stats"]["max_observed_delta_norm"],
            branch_bound(proto.branch.gamma, proto.branch.rank) + 1e-6,
        )

    def _test_maps(self):
        proto = with_overrides(
            load_protocol(),
            snn={"n_exc": 6, "n_inh": 2, "n_input_features": 4, "noise_sigma": 1.0, "max_silence_steps": 5},
        )
        maps = build_shared_maps(hidden_dim=32, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
        return proto, maps


class TestSNNBranchAndAudit(BaseCase):
    def _maps(self):
        proto = with_overrides(
            load_protocol(),
            snn={"n_exc": 6, "n_inh": 2, "n_input_features": 4, "noise_sigma": 1.0, "max_silence_steps": 5},
        )
        return proto, build_shared_maps(hidden_dim=32, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)

    def test_shared_maps_are_deterministic_and_input_independent(self):
        proto, maps = self._maps()
        maps2 = build_shared_maps(hidden_dim=32, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
        self.assertEqual(maps.digest, maps2.digest)
        self.assertTrue(np.allclose(maps.u_in.T @ maps.u_in, np.eye(proto.branch.rank), atol=1e-10))
        self.assertTrue(np.allclose(maps.u_out.T @ maps.u_out, np.eye(proto.branch.rank), atol=1e-10))
        self.assertLess(float(np.linalg.norm(maps.u_out.T @ maps.u_out_sham)), 1e-10)

    def test_branch_delta_is_bounded_input_dependent_and_reversible_at_gamma_zero(self):
        proto, maps = self._maps()
        rng = np.random.default_rng(123)
        x1 = rng.normal(size=32)
        x2 = rng.normal(size=32) * 3.0
        trace = np.abs(rng.normal(size=proto.snn.n_neurons))
        d1 = compute_branch_delta(x1, trace, maps, proto.branch)
        d2 = compute_branch_delta(x2, trace, maps, proto.branch)
        bound = branch_bound(proto.branch.gamma, proto.branch.rank)
        self.assertLessEqual(float(np.linalg.norm(d1)), bound + 1e-12)
        self.assertLessEqual(float(np.linalg.norm(d2)), bound + 1e-12)
        self.assertGreater(float(np.linalg.norm(d1)), 0.0)
        self.assertFalse(np.allclose(d1, d2))
        zero_branch = with_overrides(proto, branch={"gamma": 0.0}).branch
        self.assertTrue(np.array_equal(compute_branch_delta(x1, trace, maps, zero_branch), np.zeros(32)))
        sham = compute_branch_delta(x1, trace, maps, proto.branch, sham=True)
        self.assertLessEqual(float(np.linalg.norm(sham)), bound + 1e-12)
        self.assertLess(float(np.linalg.norm(maps.u_out.T @ sham)), 1e-9)

    def test_torch_activation_hook_bounded_and_removed(self):
        import torch

        proto, maps = self._maps()
        trace = np.linspace(0.0, 1.0, proto.snn.n_neurons)
        spec = ModulationSpec(mode="normal", snn_trace=trace, maps=maps, branch=proto.branch)
        off_spec = ModulationSpec(mode="off", snn_trace=trace, maps=maps, branch=proto.branch)
        sham_spec = ModulationSpec(mode="sham", snn_trace=trace, maps=maps, branch=proto.branch)

        class Layer(torch.nn.Module):
            def forward(self, x):
                return (x + 0.0, "aux")

        layer = Layer()
        x = torch.arange(1 * 3 * 32, dtype=torch.float32).reshape(1, 3, 32) / 100.0
        base, aux = layer(x)
        self.assertEqual(aux, "aux")
        bound = branch_bound(proto.branch.gamma, proto.branch.rank)

        branch = TorchActivationBranch(layer, spec, 18)
        with branch:
            out, aux2 = layer(x)
        self.assertEqual(aux2, "aux")
        self.assertTrue(torch.equal(out[0, :2, :], base[0, :2, :]))
        delta_norm = float(torch.linalg.norm((out[0, -1, :] - base[0, -1, :]).detach()))
        self.assertLessEqual(delta_norm, bound + 1e-6)
        self.assertGreater(delta_norm, 0.0)
        self.assertEqual(branch.stats()["hook_calls"], 1)
        after, _ = layer(x)
        self.assertTrue(torch.equal(after, base))

        off = TorchActivationBranch(layer, off_spec, 18)
        with off:
            out_off, _ = layer(x)
        self.assertTrue(torch.equal(out_off, base))
        self.assertEqual(off.stats()["hook_calls"], 0)

        sham = TorchActivationBranch(layer, sham_spec, 18)
        with sham:
            out_sham, _ = layer(x)
        delta_sham = (out_sham[0, -1, :] - base[0, -1, :]).detach().numpy().astype(np.float64)
        self.assertLessEqual(float(np.linalg.norm(delta_sham)), bound + 1e-6)
        self.assertLess(float(np.linalg.norm(maps.u_out.T @ delta_sham)), 1e-6)

    def test_snn_inhibitory_sign_by_presynaptic_column_and_actual_direction(self):
        proto, _ = self._maps()
        snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
        n_exc = snn.n_exc
        # Sign is determined by PRE-synaptic columns j < n_exc vs j >= n_exc.
        self.assertTrue(np.all(snn.w_rec[:, :n_exc] >= -1e-15))
        self.assertTrue(np.all(snn.w_rec[:, n_exc:] <= 1e-15))
        self.assertTrue(np.allclose(np.diag(snn.w_rec), 0.0))
        self.assertTrue(np.any(snn.w_rec[:, :n_exc] > 0.0))
        self.assertTrue(np.any(snn.w_rec[:, n_exc:] < 0.0))

        def post_v_after_single_pre_spike(pre_index: int) -> float:
            s = snn.copy()
            s.w_rec[:] = 0.0
            s.w_rec[0, pre_index] = 0.2 if pre_index < n_exc else -0.2
            s.v_mem[:] = 0.0
            s.refractory[:] = 0
            s.last_spikes[:] = False
            s.last_spikes[pre_index] = True
            res = s.step(u=None, noise=None, plastic=False)
            self.assertEqual(res.spike_count, 0)
            return float(s.v_mem[0])

        v_exc = post_v_after_single_pre_spike(0)
        v_inh = post_v_after_single_pre_spike(n_exc)
        self.assertAlmostEqual(v_exc, 0.2, places=12)
        self.assertAlmostEqual(v_inh, -0.2, places=12)
        self.assertGreater(v_exc, 0.0)
        self.assertLess(v_inh, 0.0)
        # Column sign survives clipping/plasticity updates.
        clipped = snn._clip_weights(np.full((proto.snn.n_neurons, proto.snn.n_neurons), -proto.snn.w_max))
        self.assertTrue(np.all(clipped[:, :n_exc] >= 0.0))
        self.assertTrue(np.all(clipped[:, n_exc:] <= 0.0))
        rng = np.random.default_rng(4)
        for _ in range(10):
            snn.step(u=rng.normal(0.0, 1.0, proto.snn.n_input_features), plastic=True)
        self.assertTrue(np.all(snn.w_rec[:, :n_exc] >= -1e-15))
        self.assertTrue(np.all(snn.w_rec[:, n_exc:] <= 1e-15))

    def test_snn_copy_is_independent_and_silent_exact_can_stay_completely_silent(self):
        proto, _ = self._maps()
        snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
        cp = snn.copy()
        self.assertEqual(snn.digest(), cp.digest())
        cp.w_rec[0, 1] += 0.01
        self.assertNotEqual(snn.digest(), cp.digest())
        cp2 = snn.copy()
        u = np.linspace(-0.5, 0.5, proto.snn.n_input_features)
        r1 = snn.step(u=u, plastic=True)
        r2 = cp2.step(u=u, plastic=True)
        self.assertEqual(r1.spike_count, r2.spike_count)
        self.assertEqual(snn.digest(), cp2.digest())
        initial = PlasticSNN(proto.snn, proto.seeds.snn_init)
        res = evolve_silence(initial, "silent_exact", proto.seeds.snn_noise)
        self.assertFalse(res.event)
        self.assertIsNone(res.event_step)
        self.assertEqual(res.steps_run, proto.snn.max_silence_steps)
        self.assertEqual(sum(res.spike_counts), 0)

    def test_all_arms_structural_audit_and_direct_end_status(self):
        proto = self.event_proto()
        tmp = self.make_tmp()
        fb = FixtureBackend(output_mode="direct_end")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=ALL_V2_ARMS,
            modes=("silent_exact", "background_noise"), out_dir=tmp / "run",
        )
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertFalse(report["real_model_executed"])
        self.assertTrue(report["prefix_identical_across_arms"])
        normal = report["arm_reports"]["normal"]
        entry = [r for r in normal["reentry"] if r["silence_mode"] == "background_noise"][0]
        self.assertEqual(entry["status"], "called_direct_end")
        self.assertEqual(entry["output_ids"], [])
        self.assertEqual(normal["reentry"][0]["status"], "not_called_no_internal_event")
        for arm in ("cut_first_feedback", "scrambled_first_feedback"):
            cut = report["arm_reports"][arm]
            noise_rec = [r for r in cut["reentry"] if r["silence_mode"] == "background_noise"][0]
            self.assertTrue(noise_rec["reentry_called"])
            self.assertEqual(noise_rec["status"], "called_direct_end")
        self.assertEqual(index["arm_summaries"]["normal"]["full_denominators"]["reentry_called_total"], 1)

    def test_failed_reentry_is_recorded_and_not_counted_as_speech(self):
        proto = self.event_proto()
        fb = FixtureBackend(fail_phase="reentry")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal",), modes=("background_noise",),
        )
        sil = index["arm_summaries"]["normal"]["silences"][0]
        self.assertEqual(sil["reentry_status"], "failed")
        self.assertEqual(sil["reentry_output_length_tokens"], 0)
        self.assertTrue(sil["reentry_called"])
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])

    def test_log_schema_contains_raw_fields_and_no_hidden_vectors(self):
        proto = self.event_proto()
        _, out, _ = self.run_fixture(proto=proto, backend=FixtureBackend(), arms=("normal",),
                                     modes=("background_noise",))
        rows = self.reads_rows(out, "normal")
        first = [r for r in rows if r.get("record_type") == "first_generation"][0]
        sil = [r for r in rows if r.get("record_type") == "silence"][0]
        reentry = [r for r in rows if r.get("record_type") == "reentry"][0]
        for key in ("status", "prompt_ids", "output_ids", "output_text", "output_sha256",
                    "first_feedback_policy", "first_feedback_scene_steps", "first_feedback_self_steps",
                    "snn_feedback_step_log", "last_generated_token_entered_next_forward",
                    "token_feedback_alignment", "snn_spikes_per_forward_step", "snn_digest_before",
                    "snn_digest_after", "stored_hidden_vectors"):
            self.assertIn(key, first)
        self.assertEqual(first["stored_hidden_vectors"], 0)
        for key in ("steps_run", "internal_event", "event_step", "spike_counts", "total_spikes",
                    "no_forced_call_at_horizon"):
            self.assertIn(key, sil)
        for key in ("reentry_called", "status", "start_kind", "start_input_ids", "fresh_cache",
                    "output_ids", "output_text", "branch_meta", "snn_trace_sha256",
                    "first_feedback_policy", "arm_reentry_call_enabled"):
            self.assertIn(key, reentry)
        self.assertEqual(reentry["start_input_ids"], [1])
        self.assertFalse(reentry["prompt_text_inserted"])
        self.assertTrue(reentry["arm_reentry_call_enabled"])
        self.assertTrue((out / "arms" / "normal" / "snn_state_background_noise.npz").is_file())
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["runtime_version"], "reentry-interface-v2")


if __name__ == "__main__":
    unittest.main()
