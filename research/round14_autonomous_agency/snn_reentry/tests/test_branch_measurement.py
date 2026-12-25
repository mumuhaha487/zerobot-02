"""Small CPU torch tests for measured post-add branch effects.

Fixtures only: no language model, no research score, no claim about real 9B.
"""
from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np
import torch

from reentry.branch import ModulationSpec, TorchActivationBranch, modulation_meta
from reentry.mapping import build_shared_maps
from reentry.probe import build_probe_summary, load_probe_config
from reentry.protocol import load_protocol, with_overrides


class DtypeLayer(torch.nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.dtype = dtype

    def forward(self, x):
        return x.to(dtype=self.dtype)


class TestBranchMeasurement(unittest.TestCase):
    def setUp(self) -> None:
        self.proto = with_overrides(load_protocol(), snn={
            "n_exc": 6, "n_inh": 2, "n_input_features": 4,
            "noise_sigma": 1.0, "max_silence_steps": 5,
        })
        self.maps = build_shared_maps(
            hidden_dim=32, seeds=self.proto.seeds, snn=self.proto.snn, branch=self.proto.branch
        )

    def spec(self, trace: np.ndarray, *, gamma: float | None = None, mode: str = "normal") -> ModulationSpec:
        branch = replace(self.proto.branch, gamma=gamma) if gamma is not None else self.proto.branch
        return ModulationSpec(
            mode=mode, snn_trace=np.asarray(trace, dtype=np.float64),
            maps=self.maps, branch=branch,
        )

    def test_zero_delta_is_theoretical_zero_and_unchanged(self):
        spec = self.spec(np.zeros(self.proto.snn.n_neurons))
        layer = DtypeLayer(torch.float32)
        x = torch.ones(1, 1, 32)
        base = layer(x)
        branch = TorchActivationBranch(layer, spec, 18)
        with branch:
            out = layer(x)
        stats = branch.stats()
        self.assertTrue(torch.equal(out, base))
        self.assertEqual(stats["intervention_status"], "theoretical_zero")
        self.assertEqual(stats["hook_calls"], 1)
        self.assertEqual(stats["effective_changed_calls"], 0)
        self.assertEqual(stats["theoretical_zero_calls"], 1)
        self.assertEqual(stats["nonzero_but_rounded_to_zero_calls"], 0)
        self.assertEqual(stats["max_observed_delta_norm"], 0.0)
        self.assertEqual(stats["max_effective_delta_norm"], 0.0)
        self.assertIs(stats["first_call"]["effective_changed"], False)
        self.assertTrue(stats["measurement_available"])

    def test_nonzero_delta_that_fp16_addition_rounds_away(self):
        spec = self.spec(np.full(self.proto.snn.n_neurons, 1e-3))
        layer = DtypeLayer(torch.float16)
        x = torch.ones(1, 1, 32)
        base = layer(x)
        branch = TorchActivationBranch(layer, spec, 18)
        with branch:
            out = layer(x)
        stats = branch.stats()
        self.assertTrue(torch.equal(out, base))
        self.assertEqual(stats["intervention_status"], "nonzero_but_rounded_to_zero")
        self.assertEqual(stats["hook_calls"], 1)
        self.assertEqual(stats["effective_changed_calls"], 0)
        self.assertEqual(stats["theoretical_zero_calls"], 0)
        self.assertEqual(stats["nonzero_but_rounded_to_zero_calls"], 1)
        self.assertGreater(stats["max_observed_delta_norm"], 0.0)
        self.assertEqual(stats["max_effective_delta_norm"], 0.0)
        self.assertGreater(stats["first_call"]["pre_add_delta_norm"], 0.0)
        self.assertEqual(stats["first_call"]["effective_delta_norm"], 0.0)
        self.assertIs(stats["first_call"]["effective_changed"], False)
        self.assertEqual(stats["first_call"]["dtype"], "torch.float16")

    def test_hook_counts_partial_change_and_first_call_rounding(self):
        spec = self.spec(np.full(self.proto.snn.n_neurons, 1e-3))
        layer = DtypeLayer(torch.float16)
        branch = TorchActivationBranch(layer, spec, 18)
        x1 = torch.ones(1, 1, 32)
        x2 = torch.full((1, 1, 32), 1e-3)
        base1, base2 = layer(x1), layer(x2)
        with branch:
            out1 = layer(x1)
            out2 = layer(x2)
        stats = branch.stats()
        self.assertTrue(torch.equal(out1, base1))
        self.assertFalse(torch.equal(out2, base2))
        self.assertEqual(stats["hook_calls"], 2)
        self.assertEqual(stats["effective_changed_calls"], 1)
        self.assertEqual(stats["nonzero_but_rounded_to_zero_calls"], 1)
        self.assertEqual(stats["intervention_status"], "effective_change")
        self.assertIs(stats["first_call"]["effective_changed"], False)
        self.assertEqual(stats["first_call"]["effective_delta_norm"], 0.0)
        self.assertGreater(stats["max_effective_delta_norm"], 0.0)
        self.assertGreater(stats["effective_changed_values_total"], 0)

    def test_actual_change_keeps_tiny_effective_delta_unrounded(self):
        # gamma=1e-9 with small activations yields an effective diff around 2e-11;
        # the old round(...,8) would have turned this nonzero measurement into 0.
        spec = self.spec(np.full(self.proto.snn.n_neurons, 0.01), gamma=1e-9)
        layer = DtypeLayer(torch.float32)
        x = torch.full((1, 1, 32), 1e-4)
        base = layer(x)
        branch = TorchActivationBranch(layer, spec, 18)
        with branch:
            out = layer(x)
        stats = branch.stats()
        self.assertFalse(torch.equal(out, base))
        self.assertEqual(stats["intervention_status"], "effective_change")
        self.assertEqual(stats["hook_calls"], 1)
        self.assertEqual(stats["effective_changed_calls"], 1)
        self.assertGreater(stats["max_observed_delta_norm"], 0.0)
        self.assertGreater(stats["max_effective_delta_norm"], 0.0)
        self.assertLess(stats["max_effective_delta_norm"], 1e-6)
        self.assertGreater(stats["first_call"]["effective_delta_norm"], 0.0)
        self.assertIs(stats["first_call"]["effective_changed"], True)
        self.assertGreater(stats["effective_changed_values_total"], 0)
        self.assertTrue(stats["measurement_available"])

    def test_off_is_known_off_but_missing_hook_measurement_is_unmeasured(self):
        trace = np.ones(self.proto.snn.n_neurons)
        off_spec = self.spec(trace, mode="off")
        layer = DtypeLayer(torch.float32)
        x = torch.ones(1, 1, 32)
        base = layer(x)
        branch = TorchActivationBranch(layer, off_spec, 18)
        with branch:
            out = layer(x)
        off_stats = branch.stats()
        self.assertTrue(torch.equal(out, base))
        self.assertEqual(off_stats["intervention_status"], "off")
        self.assertEqual(off_stats["hook_calls"], 0)
        self.assertIsNone(off_stats["first_call"])
        self.assertFalse(off_stats["measurement_available"])
        self.assertIsNone(off_stats["effective_changed_calls"])
        self.assertIsNone(off_stats["max_effective_delta_norm"])

        # Fixture/failed backends may return no stats while the branch is active:
        # that must stay unmeasured, not be counted as zero effect or delivered.
        active_spec = self.spec(trace)
        unmeasured = modulation_meta(
            active_spec, protocol=self.proto, layer_index=18, active=True, stats={},
        )
        self.assertTrue(unmeasured["active"])
        self.assertEqual(unmeasured["stats"]["intervention_status"], "unmeasured")
        self.assertFalse(unmeasured["stats"]["measurement_available"])
        self.assertEqual(unmeasured["stats"]["intervention_reason"], "backend_did_not_report_hook_measurement")
        self.assertIsNone(unmeasured["stats"]["max_effective_delta_norm"])

    def test_active_with_zero_hook_calls_is_not_executed_not_measurement(self):
        trace = np.ones(self.proto.snn.n_neurons)
        spec = self.spec(trace)
        layer = DtypeLayer(torch.float32)
        branch = TorchActivationBranch(layer, spec, 18)
        branch.attach()
        try:
            stats = branch.stats()
        finally:
            branch.remove()
        self.assertEqual(stats["intervention_status"], "not_executed")
        self.assertEqual(stats["hook_calls"], 0)
        self.assertFalse(stats["measurement_available"])
        self.assertIsNone(stats["effective_changed_calls"])
        self.assertIsNone(stats["max_effective_delta_norm"])
        self.assertIsNone(stats["first_call"])

    def test_probe_summary_counts_measured_effective_and_unmeasured_separately(self):
        cfg = replace(load_probe_config(), silence_steps=8, config_sha256="")
        arms = ("normal", "cut_first_feedback", "scrambled_first_feedback", "call_no_branch",
                "matched_random_branch", "extra_not_executed")
        def rec(arm, stats, status="called_nonempty"):
            return {
                "arm": arm, "probe_status": status, "external_probe_called": True,
                "external_probe_attempted": True, "branch_meta": {"stats": stats},
            }
        measured = lambda status, **kw: {
            "intervention_status": status, "intervention_reason": status,
            "measurement_available": True, "hook_calls": 1,
            "effective_changed_calls": 0, "first_call": None, "max_effective_delta_norm": 0.0,
            **kw,
        }
        non_measured = lambda status: {
            "intervention_status": status, "intervention_reason": status,
            "measurement_available": False, "hook_calls": 0,
            "effective_changed_calls": None, "first_call": None, "max_effective_delta_norm": None,
        }
        records = [
            rec("normal", measured("effective_change", effective_changed_calls=1,
                                   first_call={"effective_changed": True}, max_effective_delta_norm=2.0e-11)),
            rec("cut_first_feedback", measured("theoretical_zero", theoretical_zero_calls=1,
                                               first_call={"effective_changed": False})),
            rec("scrambled_first_feedback", measured("nonzero_but_rounded_to_zero",
                                                     nonzero_but_rounded_to_zero_calls=1,
                                                     first_call={"effective_changed": False})),
            rec("call_no_branch", non_measured("off")),
            rec("matched_random_branch", {
                "intervention_status": "unmeasured", "intervention_reason": "backend_did_not_report_hook_measurement",
                "measurement_available": False, "hook_calls": 0,
            }),
            rec("extra_not_executed", non_measured("not_executed")),
        ]
        summary = build_probe_summary(self.proto, cfg, records, arms)
        eff = summary["effective_intervention"]
        self.assertEqual(eff["probe_calls_total"], 6)
        self.assertEqual(eff["measured_effective_change_records"], 1)
        self.assertEqual(eff["measured_no_effective_change_records"], 2)
        self.assertEqual(eff["off_records"], 1)
        self.assertEqual(eff["not_executed_records"], 1)
        self.assertEqual(eff["unmeasured_called_records"], 1)
        self.assertEqual(eff["record_status_counts"], {
            "effective_change": 1, "nonzero_but_rounded_to_zero": 1, "not_executed": 1,
            "off": 1, "theoretical_zero": 1, "unmeasured": 1,
        })
        self.assertEqual(eff["measured_effective_changed_hook_calls_total"], 1)
        self.assertEqual(eff["measured_max_effective_delta_norm"], 2.0e-11)
        self.assertEqual(eff["measured_first_call_effective_changed"],
                         {"true": 1, "false": 2, "not_applicable_or_unknown": 0})

    def test_summary_only_off_and_unmeasured_has_no_measured_max(self):
        cfg = replace(load_probe_config(), silence_steps=8, config_sha256="")
        arms = ("call_no_branch", "matched_random_branch")
        records = [
            {"arm": "call_no_branch", "probe_status": "called_nonempty", "external_probe_called": True,
             "external_probe_attempted": True,
             "branch_meta": {"stats": {
                 "intervention_status": "off", "intervention_reason": "branch_not_active",
                 "measurement_available": False, "hook_calls": 0,
                 "effective_changed_calls": None, "first_call": None, "max_effective_delta_norm": None,
             }}},
            {"arm": "matched_random_branch", "probe_status": "called_nonempty", "external_probe_called": True,
             "external_probe_attempted": True,
             "branch_meta": {"stats": {
                 "intervention_status": "unmeasured", "intervention_reason": "backend_did_not_report_hook_measurement",
                 "measurement_available": False, "hook_calls": 0,
             }}},
        ]
        summary = build_probe_summary(self.proto, cfg, records, arms)
        eff = summary["effective_intervention"]
        self.assertEqual(eff["off_records"], 1)
        self.assertEqual(eff["unmeasured_called_records"], 1)
        self.assertEqual(eff["measured_effective_change_records"], 0)
        self.assertEqual(eff["measured_no_effective_change_records"], 0)
        self.assertIsNone(eff["measured_max_effective_delta_norm"])
        self.assertEqual(eff["measured_first_call_effective_changed"],
                         {"true": 0, "false": 0, "not_applicable_or_unknown": 0})


if __name__ == "__main__":
    unittest.main()
