"""Offline CPU tests for wave16 r1 diagnostics (fixtures only; no model/tool calls)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R14 = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(R14 / "open_v2_r14"))
sys.path.insert(0, str(R14 / "snn_reentry"))

from wave16_lib import simulate_action_pipeline, simulate_quiet_revisit  # type: ignore


class TestQuietModel(unittest.TestCase):
    def test_full_state_two_quiet_recalls_then_third_blocked_without_refresh(self):
        sim = simulate_quiet_revisit()
        by = {s["scenario"]: s for s in sim["scenarios"]}
        self.assertEqual(by["full_state"]["called_ticks"], [12, 24])
        self.assertEqual(by["cooldown_only_no_habituation_no_energy_decay"]["called_ticks"], [12, 24, 36, 48, 60, 72])
        self.assertEqual(by["full_state_plus_external_surprisal_at_36"]["called_ticks"], [12, 24, 36, 48])
        self.assertEqual(by["restart_after_two_no_new_thought"]["called_ticks"], [12, 24])
        self.assertEqual(by["restart_after_two_with_new_thought"]["called_ticks"], [12, 24, 36, 48])
        for s in sim["scenarios"]:
            self.assertEqual(len(s["rows"]), 80)
            self.assertEqual(s["called_count"], len(s["called_ticks"]))

    def test_full_state_third_gate_is_energy_below_threshold(self):
        sim = simulate_quiet_revisit()
        full = [s for s in sim["scenarios"] if s["scenario"] == "full_state"][0]
        row36 = [r for r in full["rows"] if r["tick"] == 36][0]
        self.assertFalse(row36["called"])
        self.assertLess(row36["energy"], 0.35)
        self.assertEqual(row36["hop_mode"], "l18_no_open_thought")


class TestActionParserAndPipeline(unittest.TestCase):
    def test_original_parser_accepts_code_fence_but_separated_parser_rejects(self):
        from wave15_common import parse_protocol_orig, separated_action_channel_parse  # type: ignore
        text = "```\n[[CALL:calc|1+1]]\n```"
        self.assertTrue(parse_protocol_orig(text)[0])
        self.assertFalse(separated_action_channel_parse(text)["execute"])
        standalone = "[[CALL:calc|1+1]]"
        self.assertTrue(parse_protocol_orig(standalone)[0])
        self.assertTrue(separated_action_channel_parse(standalone)["execute"])
        quoted = "他说：“[[CALL:calc|1+1]]”"
        self.assertFalse(parse_protocol_orig(quoted)[0])
        self.assertFalse(separated_action_channel_parse(quoted)["execute"])

    def test_budget_persistence_vs_per_call_reset_and_no_opportunity_cost(self):
        cases = [{"id": "x", "kind": "standalone", "execute": True, "tool": "calc",
                  "would_reach_receiver": True, "write_back": True, "safety_blocked": False}]
        pipe = simulate_action_pipeline(cases, "Real_Receipt")
        bm = pipe["budget_model"]
        self.assertEqual(bm["persistent_single_resource_executed_two_calls"], [True, False])
        self.assertEqual(bm["ephemeral_per_call_reset_executed_two_calls"], [True, True])
        self.assertFalse(bm["alternative_opportunity_cost_present"])
        self.assertTrue(pipe["rows"][0]["receipt_enters_next_observation"])
        pipe_none = simulate_action_pipeline(cases, "No_Receipt")
        self.assertFalse(pipe_none["rows"][0]["receipt_enters_next_observation"])


class TestDtypeAndTamper(unittest.TestCase):
    def test_frozen_fp16_low_trace_rounds_to_zero_positive_control_changes(self):
        import numpy as np
        import torch
        from reentry.branch import ModulationSpec, TorchActivationBranch  # type: ignore
        from reentry.mapping import build_shared_maps  # type: ignore
        from reentry.protocol import load_protocol  # type: ignore

        proto = load_protocol()
        maps = build_shared_maps(hidden_dim=64, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)

        class Layer(torch.nn.Module):
            def forward(self, x):
                return x.to(dtype=torch.float16)

        def stats(trace):
            spec = ModulationSpec(mode="normal", snn_trace=np.asarray(trace, dtype=np.float64),
                                  maps=maps, branch=proto.branch)
            layer = Layer()
            b = TorchActivationBranch(layer, spec, 18)
            with b:
                layer(torch.ones(1, 1, 64, dtype=torch.float32))
            return b.stats()

        low = stats(np.full(proto.snn.n_neurons, 0.95 ** 512))
        self.assertEqual(low["intervention_status"], "nonzero_but_rounded_to_zero")
        self.assertEqual(low["effective_changed_calls"], 0)
        self.assertEqual(low["max_effective_delta_norm"], 0.0)
        self.assertIs(low["first_call"]["effective_changed"], False)
        pos = stats(np.ones(proto.snn.n_neurons))
        self.assertEqual(pos["intervention_status"], "effective_change")
        self.assertGreater(pos["max_effective_delta_norm"], 0.0)
        self.assertIs(pos["first_call"]["effective_changed"], True)

    def test_original_audit_does_not_detect_prompt_token_tamper_with_old_summary(self):
        from reentry import runtime  # type: ignore
        from reentry.audit import audit_run  # type: ignore
        from reentry.protocol import load_protocol, with_overrides  # type: ignore
        from tests.fixture_backend import FixtureBackend  # type: ignore

        proto = with_overrides(load_protocol(), snn={"max_silence_steps": 8, "noise_sigma": 0.0})
        tmp = Path(tempfile.mkdtemp(prefix="wave16_test_", dir=ROOT))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        out = tmp / "run"
        runtime.run_experiment(proto, FixtureBackend(hidden_dim=32), start_text="neutral",
                               unrelated_texts=["unrelated"], out_dir=out, arms=("normal",),
                               silence_modes=("silent_exact",))
        self.assertTrue(audit_run(out)["invariants_ok"])
        traj = out / "arms" / "normal" / "trajectory.jsonl"
        rows = [json.loads(x) for x in traj.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in rows:
            if r.get("record_type") == "first_generation":
                r["prompt_ids"] = list(r.get("prompt_ids") or []) + [127]
        traj.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        rep = audit_run(out)
        self.assertTrue(rep["invariants_ok"])
        self.assertTrue(rep["prefix_identical_across_arms"])


if __name__ == "__main__":
    unittest.main()
