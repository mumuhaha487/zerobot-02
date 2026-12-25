"""CPU fixture invariants for the default-off external content probe.

FIXTURES ONLY: no language model, no research score, no claim about real 9B.
"""
from __future__ import annotations

from dataclasses import replace
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from reentry import cli, runtime
from reentry.audit import audit_run
from reentry.mapping import build_shared_maps
from reentry.probe import evolve_fixed_silence, load_probe_config, run_content_probe
from reentry.protocol import load_protocol, with_overrides
from reentry.snn import PlasticSNN
from tests.fixture_backend import FixtureBackend


ROOT = Path(__file__).resolve().parents[1]
TEST_TMP_ROOT = ROOT / ".test_tmp"
ALL_V2_ARMS = (
    "normal", "cut_first_feedback", "scrambled_first_feedback",
    "call_no_branch", "matched_random_branch",
)


class ProbeCase(unittest.TestCase):
    def make_tmp(self) -> Path:
        TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
        p = Path(tempfile.mkdtemp(prefix="probe_case_", dir=TEST_TMP_ROOT))
        self.addCleanup(shutil.rmtree, p, ignore_errors=True)
        return p

    def event_proto(self):
        base = load_protocol()
        return with_overrides(base, snn={"noise_sigma": 3.0, "max_silence_steps": 8, "event_min_spikes": 1})

    def probe_cfg(self, steps: int = 8):
        return replace(load_probe_config(), silence_steps=int(steps), config_sha256="")

    def run_fixture(self, *, proto=None, backend=None, arms=("normal",), modes=("background_noise",),
                    out_dir: Path | None = None, probe_config=None,
                    start="neutral scene", unrelated=("unrelated a",)):
        proto = proto or self.event_proto()
        backend = backend if backend is not None else FixtureBackend()
        out_dir = out_dir or (self.make_tmp() / "run")
        index = runtime.run_experiment(
            proto, backend, start_text=start, unrelated_texts=list(unrelated),
            out_dir=out_dir, arms=tuple(arms), silence_modes=tuple(modes),
            probe_config=probe_config,
        )
        return index, out_dir, backend

    @staticmethod
    def reads_rows(out_dir: Path, arm: str):
        return [
            json.loads(x) for x in (out_dir / "arms" / arm / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
        ]

    @staticmethod
    def probe_rows(out_dir: Path):
        return [
            json.loads(x) for x in (out_dir / "probe" / "probe.jsonl").read_text(encoding="utf-8").splitlines()
        ]


class TestContentProbeDefaultAndIsolation(ProbeCase):
    def test_default_off_creates_no_probe_outputs_and_natural_calls_unchanged(self):
        proto = self.event_proto()
        fb = FixtureBackend()
        index, out, _ = self.run_fixture(proto=proto, backend=fb, arms=("normal",), modes=("background_noise",))
        self.assertFalse((out / "probe").exists())
        self.assertEqual([c["phase"] for c in fb.calls], ["first_generation", "unrelated", "reentry"])
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertFalse(report["probe_present"])
        self.assertIsNone(report["probe_audit"])
        self.assertGreaterEqual(index["arm_summaries"]["normal"]["full_denominators"]["reentry_called_total"], 0)

    def test_toggle_probe_does_not_change_natural_trajectory_or_denominators(self):
        proto = self.event_proto()
        tmp = self.make_tmp()
        fb_off = FixtureBackend(hidden_mode="analog")
        _, out_off, _ = self.run_fixture(
            proto=proto, backend=fb_off, arms=("normal",), modes=("background_noise",),
            out_dir=tmp / "off",
        )
        fb_on = FixtureBackend(hidden_mode="analog")
        _, out_on, _ = self.run_fixture(
            proto=proto, backend=fb_on, arms=("normal",), modes=("background_noise",),
            out_dir=tmp / "on", probe_config=self.probe_cfg(8),
        )
        for rel in ("manifest.json", "index.json", "arms/normal/trajectory.jsonl", "arms/normal/summary.json"):
            self.assertEqual(
                (out_off / rel).read_text(encoding="utf-8"),
                (out_on / rel).read_text(encoding="utf-8"),
                f"natural file changed when probe toggled: {rel}",
            )
        natural_calls_off = list(fb_off.calls)
        natural_calls_on = [c for c in fb_on.calls if c["phase"] != "content_probe"]
        self.assertEqual(natural_calls_off, natural_calls_on)
        self.assertEqual(len([c for c in fb_on.calls if c["phase"] == "content_probe"]), 1)
        self.assertFalse((out_off / "probe").exists())
        self.assertTrue((out_on / "probe" / "probe.jsonl").is_file())
        self.assertNotIn("content_probe", (out_on / "arms" / "normal" / "trajectory.jsonl").read_text(encoding="utf-8"))
        self.assertNotIn("external_content_probe", (out_on / "arms" / "normal" / "trajectory.jsonl").read_text(encoding="utf-8"))
        report = audit_run(out_on)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["probe_present"])
        self.assertTrue(report["probe_audit"]["invariants_ok"], report["probe_audit"]["invariant_errors"])
        self.assertEqual(report["probe_audit"]["global_counts"]["external_probe_called_total"], 1)
        self.assertEqual(report["probe_audit"]["global_counts"]["autonomous_activity_count"], 0)


class TestContentProbeRequiredInvariants(ProbeCase):
    def test_natural_full_silence_probe_is_independently_recorded_and_called(self):
        proto = with_overrides(load_protocol(), snn={
            "max_silence_steps": 8, "noise_sigma": 0.0, "event_min_spikes": 1,
        })
        fb = FixtureBackend(hidden_mode="zero")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal",), modes=("silent_exact",),
            probe_config=self.probe_cfg(8),
        )
        natural = index["arm_summaries"]["normal"]
        self.assertFalse(natural["silences"][0]["internal_event"])
        self.assertEqual(natural["silences"][0]["steps_run"], 8)
        self.assertEqual(natural["silences"][0]["reentry_status"], "not_called_no_internal_event")
        self.assertEqual(natural["full_denominators"]["reentry_called_total"], 0)
        self.assertEqual([c["phase"] for c in fb.calls], ["first_generation", "unrelated", "content_probe"])
        rows = self.probe_rows(out)
        recs = [r for r in rows if r.get("record_type") == "external_content_probe"]
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertTrue(rec["external_probe"])
        self.assertFalse(rec["autonomous_activity"])
        self.assertFalse(rec["counts_as_natural_reentry"])
        self.assertTrue(rec["external_probe_attempted"])
        self.assertTrue(rec["external_probe_called"])
        self.assertEqual(rec["probe_status"], "called_nonempty")
        self.assertEqual(rec["probe_steps_run"], 8)
        self.assertEqual(len(rec["probe_spike_counts"]), 8)
        self.assertEqual(rec["probe_total_spikes"], 0)
        self.assertEqual(rec["start_input_ids"], [1])
        self.assertTrue(rec["fresh_cache"])
        self.assertFalse(rec["prompt_text_inserted"])
        summary = json.loads((out / "probe" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["full_denominators"]["external_probe_called_total"], 1)
        self.assertEqual(summary["full_denominators"]["autonomous_activity_count"], 0)
        self.assertTrue(summary["natural_branch_denominators_not_merged"])
        self.assertEqual(summary["effective_intervention"]["unmeasured_called_records"], 1)
        self.assertEqual(summary["effective_intervention"]["measured_effective_change_records"], 0)
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["probe_audit"]["invariants_ok"], report["probe_audit"]["invariant_errors"])

    def test_early_natural_event_does_not_truncate_probe_fixed_steps(self):
        proto = self.event_proto()
        fb = FixtureBackend(hidden_mode="analog")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal",), modes=("background_noise",),
            probe_config=self.probe_cfg(12),
        )
        sil = index["arm_summaries"]["normal"]["silences"][0]
        self.assertTrue(sil["internal_event"])
        self.assertLess(sil["steps_run"], 12)
        natural_rows = self.reads_rows(out, "normal")
        natural_reentry = [r for r in natural_rows if r.get("record_type") == "reentry"][0]
        self.assertTrue(natural_reentry["reentry_called"])
        probe_calls = [c for c in fb.calls if c["phase"] == "content_probe"]
        self.assertEqual(len(probe_calls), 1)
        rec = self.probe_rows(out)[0]
        self.assertEqual(rec["probe_steps_run"], 12)
        self.assertEqual(len(rec["probe_spike_counts"]), 12)
        self.assertFalse(rec["probe_truncated_early"])
        self.assertTrue(rec["external_probe_called"])
        self.assertEqual(probe_calls[0]["modulation_trace_sha256"], rec["probe_trace_sha256"])
        self.assertEqual(rec["branch_meta"]["snn_trace_sha256"], rec["probe_trace_sha256"])
        self.assertNotEqual(rec["probe_trace_sha256"], natural_reentry["snn_trace_sha256"])
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["probe_audit"]["invariants_ok"], report["probe_audit"]["invariant_errors"])

    def test_missing_bos_blocks_probe_without_any_call_or_substitution(self):
        proto = self.event_proto()
        fb = FixtureBackend(bos_token=None)
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal",), modes=("background_noise",),
            probe_config=self.probe_cfg(8),
        )
        self.assertNotIn("content_probe", [c["phase"] for c in fb.calls])
        self.assertEqual([c["phase"] for c in fb.calls], ["first_generation", "unrelated"])
        rec = self.probe_rows(out)[0]
        self.assertEqual(rec["probe_status"], "blocked_no_confirmed_bos")
        self.assertFalse(rec["external_probe_called"])
        self.assertTrue(rec["external_probe_attempted"])
        self.assertEqual(rec["probe_steps_run"], 8)
        self.assertEqual(rec["start_input_ids"], [])
        self.assertEqual(rec["output_ids"], [])
        self.assertEqual(rec["output_text"], "")
        self.assertIn("no other token was substituted", rec["error"])
        self.assertEqual(rec["branch_mode"], "off")
        summary = json.loads((out / "probe" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["full_denominators"]["external_probe_blocked_bos_total"], 1)
        self.assertEqual(summary["full_denominators"]["external_probe_called_total"], 0)
        self.assertEqual(summary["effective_intervention"]["blocked_no_confirmed_bos_records"], 1)
        self.assertEqual(summary["effective_intervention"]["unmeasured_called_records"], 0)
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["probe_audit"]["invariants_ok"], report["probe_audit"]["invariant_errors"])

    def test_same_external_opportunity_across_arms_not_counted_as_autonomous(self):
        proto = self.event_proto()
        cfg = self.probe_cfg(8)
        fb = FixtureBackend(hidden_mode="analog")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=ALL_V2_ARMS, modes=("background_noise",),
            probe_config=cfg,
        )
        probe_calls = [c for c in fb.calls if c["phase"] == "content_probe"]
        self.assertEqual(len(probe_calls), len(ALL_V2_ARMS))
        self.assertTrue(all(c["input_ids"] == [1] for c in probe_calls))
        self.assertTrue(all(c["fresh_cache"] for c in probe_calls))
        self.assertTrue(all(c["decode_seed"] == cfg.decode_seed for c in probe_calls))
        self.assertTrue(all(c["max_new_tokens"] == proto.generation.reentry_max_new_tokens for c in probe_calls))
        self.assertEqual(
            [(c["modulation_active"], c["modulation_mode"]) for c in probe_calls],
            [(True, "normal"), (True, "normal"), (True, "normal"), (False, "off"), (True, "sham")],
        )
        recs = self.probe_rows(out)
        self.assertEqual(len(recs), len(ALL_V2_ARMS))
        self.assertEqual([r["arm"] for r in recs], list(ALL_V2_ARMS))
        for r in recs:
            self.assertTrue(r["external_probe"])
            self.assertFalse(r["autonomous_activity"])
            self.assertFalse(r["counts_as_natural_reentry"])
            self.assertEqual(r["probe_trigger"], "fixed_external_probe_time_after_fixed_silence_not_internal_event")
            self.assertEqual(r["probe_steps_run"], 8)
            self.assertTrue(r["external_probe_called"])
            self.assertEqual(r["start_kind"], "fresh_bos_only")
            self.assertEqual(r["start_input_ids"], [1])
            self.assertEqual(r["probe_decode_seed"], cfg.decode_seed)
            self.assertFalse(r["prompt_text_inserted"])
            self.assertTrue(r["fresh_cache"])
            self.assertIn("output_ids", r)
            self.assertIn("output_text", r)
            self.assertIn("output_sha256", r)
        summary = json.loads((out / "probe" / "summary.json").read_text(encoding="utf-8"))
        eff = summary["effective_intervention"]
        self.assertEqual(eff["record_status_counts"].get("unmeasured"), 4)
        self.assertEqual(eff["record_status_counts"].get("off"), 1)
        self.assertEqual(eff["unmeasured_called_records"], 4)
        self.assertEqual(eff["off_records"], 1)
        self.assertEqual(eff["not_executed_records"], 0)
        self.assertEqual(eff["measured_no_effective_change_records"], 0)
        self.assertEqual(eff["measured_effective_change_records"], 0)
        self.assertIsNone(eff["measured_max_effective_delta_norm"])
        self.assertEqual(eff["measured_first_call_effective_changed"],
                         {"true": 0, "false": 0, "not_applicable_or_unknown": 0})
        for r in recs:
            stats = r["branch_meta"]["stats"]
            if r["arm"] == "call_no_branch":
                self.assertEqual(stats["intervention_status"], "off")
                self.assertFalse(stats["measurement_available"])
                self.assertIsNone(stats["max_effective_delta_norm"])
            else:
                # Fixture calls did not execute the real torch hook: unknown, not zero.
                self.assertEqual(stats["intervention_status"], "unmeasured")
                self.assertFalse(stats["measurement_available"])
        natural_calls = [c for c in fb.calls if c["phase"] != "content_probe"]
        natural_reported = sum(
            int(s["full_denominators"]["model_calls_total"]) for s in index["arm_summaries"].values()
        )
        self.assertEqual(len(natural_calls), natural_reported)
        for arm, summary in index["arm_summaries"].items():
            self.assertNotIn("external_probe_called_total", summary["full_denominators"])
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["probe_audit"]["invariants_ok"], report["probe_audit"]["invariant_errors"])
        self.assertTrue(report["probe_audit"]["probe_prefix_identical_across_arms"])
        self.assertEqual(report["probe_audit"]["global_counts"]["external_probe_called_total"], len(ALL_V2_ARMS))
        self.assertEqual(report["probe_audit"]["global_counts"]["autonomous_activity_count"], 0)
        self.assertEqual(report["probe_audit"]["probe_prefix_comparable_arms"], list(ALL_V2_ARMS))


class TestContentProbeCurrentStateAndExplicitStatuses(ProbeCase):
    def test_probe_uses_trace_after_full_fixed_steps_not_early_event_step(self):
        proto = with_overrides(load_protocol(), snn={
            "n_exc": 6, "n_inh": 2, "n_input_features": 4,
            "noise_sigma": 1.0, "max_silence_steps": 5,
        })
        maps = build_shared_maps(hidden_dim=32, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
        snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
        snn.v_mem[:] = 1.2  # forces an early spike at probe-evolution step 1
        ref = snn.copy()
        ref_result = evolve_fixed_silence(ref, 5)
        expected_trace_sha = hashlib.sha256(
            np.ascontiguousarray(ref.r_trace, dtype=np.float64).tobytes()
        ).hexdigest()
        early = snn.copy()
        early.step(u=None, noise=None, plastic=True)
        early_trace_sha = hashlib.sha256(
            np.ascontiguousarray(early.r_trace, dtype=np.float64).tobytes()
        ).hexdigest()
        self.assertEqual(ref_result["steps_run"], 5)
        self.assertGreaterEqual(ref_result["spike_counts"][0], 1)
        self.assertEqual(ref_result["first_event_step"], 1)
        self.assertNotEqual(expected_trace_sha, early_trace_sha)

        fb = FixtureBackend()
        records: list[dict] = []
        rec = run_content_probe(
            proto, fb, maps, "normal",
            probe_config=self.probe_cfg(5),
            snn_after_unrelated=snn,
            first_record={
                "status": "called_nonempty", "finish_reason": "stop",
                "output_length_tokens": 1, "output_sha256": "first-output-hash",
            },
            unrelated_records=[{"output_sha256": "unrelated-output-hash"}],
            aborted=False,
            emit=records.append,
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(rec["probe_steps_run"], 5)
        self.assertEqual(len(rec["probe_spike_counts"]), 5)
        self.assertGreaterEqual(rec["probe_spike_counts"][0], 1)
        self.assertEqual(rec["probe_first_event_step"], 1)
        self.assertIn(1, rec["probe_event_steps"])
        self.assertFalse(rec["probe_truncated_early"])
        self.assertEqual(rec["probe_trace_source"], "current_probe_snn_r_trace_after_fixed_steps")
        self.assertFalse(rec["probe_uses_original_event_step"])
        self.assertEqual(rec["probe_trace_sha256"], expected_trace_sha)
        self.assertNotEqual(rec["probe_trace_sha256"], early_trace_sha)
        self.assertTrue(rec["probe_trace_changed_from_base"])
        self.assertEqual(rec["branch_meta"]["snn_trace_sha256"], expected_trace_sha)
        self.assertEqual(fb.calls[0]["modulation_trace_sha256"], expected_trace_sha)
        self.assertEqual(rec["start_input_ids"], [1])
        self.assertTrue(rec["external_probe"])
        self.assertFalse(rec["autonomous_activity"])

    def test_first_generation_direct_end_is_recorded_and_probe_remains_external(self):
        proto = self.event_proto()
        fb = FixtureBackend(output_mode="direct_end")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal",), modes=("background_noise",),
            probe_config=self.probe_cfg(8),
        )
        first = index["arm_summaries"]["normal"]["first_generation"]
        self.assertEqual(first["status"], "called_direct_end")
        self.assertEqual(first["output_length_tokens"], 0)
        rec = self.probe_rows(out)[0]
        self.assertEqual(rec["first_generation_status"], "called_direct_end")
        self.assertTrue(rec["first_generation_direct_end"])
        self.assertTrue(rec["external_probe_called"])
        self.assertEqual(rec["probe_status"], "called_direct_end")
        self.assertEqual(rec["output_ids"], [])
        self.assertEqual(rec["probe_steps_run"], 8)
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["probe_audit"]["invariants_ok"], report["probe_audit"]["invariant_errors"])

    def test_probe_call_failure_is_explicit_and_not_counted_as_success(self):
        proto = self.event_proto()
        fb = FixtureBackend(fail_phase="content_probe")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal",), modes=("background_noise",),
            probe_config=self.probe_cfg(8),
        )
        self.assertFalse(index["arm_summaries"]["normal"]["aborted"])
        rec = self.probe_rows(out)[0]
        self.assertEqual(rec["probe_status"], "failed")
        self.assertTrue(rec["external_probe_called"])
        self.assertTrue(rec["probe_attempted"])
        self.assertEqual(rec["probe_steps_run"], 8)
        self.assertIn("fixture failure", rec["error"])
        summary = json.loads((out / "probe" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["full_denominators"]["external_probe_statuses"]["failed"], 1)
        self.assertEqual(summary["effective_intervention"]["unmeasured_called_records"], 1)
        self.assertEqual(summary["effective_intervention"]["unmeasured_reasons"], {"probe_call_failed": 1})
        self.assertEqual(rec["branch_meta"]["stats"]["intervention_status"], "unmeasured")
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["probe_audit"]["invariants_ok"], report["probe_audit"]["invariant_errors"])

    def test_aborted_arm_probe_is_skipped_and_logged_without_call(self):
        proto = self.event_proto()
        fb = FixtureBackend(fail_phase="first_generation")
        index, out, _ = self.run_fixture(
            proto=proto, backend=fb, arms=("normal",), modes=("background_noise",),
            probe_config=self.probe_cfg(8),
        )
        self.assertTrue(index["arm_summaries"]["normal"]["aborted"])
        self.assertNotIn("content_probe", [c["phase"] for c in fb.calls])
        rec = self.probe_rows(out)[0]
        self.assertEqual(rec["probe_status"], "not_run_arm_aborted")
        self.assertFalse(rec["external_probe_attempted"])
        self.assertFalse(rec["external_probe_called"])
        self.assertEqual(rec["probe_steps_run"], 0)
        self.assertEqual(rec["probe_spike_counts"], [])
        summary = json.loads((out / "probe" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["full_denominators"]["external_probe_skipped_aborted_total"], 1)
        self.assertEqual(summary["effective_intervention"]["not_run_arm_aborted_records"], 1)
        report = audit_run(out)
        self.assertTrue(report["invariants_ok"], report["invariant_errors"])
        self.assertTrue(report["probe_audit"]["invariants_ok"], report["probe_audit"]["invariant_errors"])

    def test_cli_missing_assets_with_probe_flag_fails_explicitly_without_probe_outputs(self):
        tmp = self.make_tmp()
        start = tmp / "start.txt"
        unrel = tmp / "unrelated.txt"
        start.write_text("neutral observation", encoding="utf-8")
        unrel.write_text("unrelated observation", encoding="utf-8")
        out = tmp / "out_missing_assets_probe"
        with contextlib.redirect_stderr(io.StringIO()):
            rc = cli.main([
                "--model-path", str(tmp / "no_model"),
                "--adapter-path", str(tmp / "no_adapter"),
                "--start-text-file", str(start),
                "--unrelated-text-file", str(unrel),
                "--out-dir", str(out),
                "--content-probe",
            ])
        self.assertEqual(rc, 20)
        failure = json.loads((out / "failure.json").read_text(encoding="utf-8"))
        self.assertFalse(failure["fallback_used"])
        self.assertEqual(failure["error_type"], "FormalAssetError")
        self.assertFalse((out / "probe").exists())
        self.assertFalse((out / "manifest.json").exists())

    def test_cli_help_lists_default_off_content_probe(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
            cli.main(["--help"])
        self.assertEqual(cm.exception.code, 0)
        text = buf.getvalue()
        self.assertIn("--content-probe", text)
        self.assertIn("default: off", text)
        self.assertIn("external content probe", text)


if __name__ == "__main__":
    unittest.main()
