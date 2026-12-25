"""Lightweight wave17 r2 tests: archived diagnostics invariants, raw-array recomputation, same-hook path controls.
Does not rerun full experiment or overwrite diagnostics/.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT.parent.parent / "snn_reentry"))

import run_r2_feedback as r2  # type: ignore
import run_wave17 as w17  # type: ignore


class TestR2(unittest.TestCase):
    def test_archived_denominators_horizons_and_controls(self):
        d = json.loads((ROOT / "diagnostics" / "r2_feedback.json").read_text(encoding="utf-8"))
        self.assertEqual(d["run_id"], "wave17_feedback_r2_20261225T023000Z")
        self.assertEqual(d["design"]["full_denominators"]["group_K_arm_horizon_observations"], 288)
        m = d["summary"]["missing"]
        self.assertEqual(m["observation_rows_actual"], m["observation_rows_expected"])
        self.assertEqual(m["pair_rows_actual"], m["pair_rows_expected"])
        self.assertEqual(m["control_rows_actual"], m["control_rows_expected"])
        self.assertEqual(m["timing_rows_actual"], m["timing_rows_expected"])
        self.assertEqual(d["summary"]["first_lengths"]["unequal_length_groups"], [6, 8])
        self.assertTrue(d["summary"]["first_lengths"]["A_sham_feedback_first_state_equal_A_all"])
        self.assertTrue(d["summary"]["same_body_floor"]["max_tv"] == 0.0)
        # 512-step fixed zero input: no branch effective change, all pair outputs identical
        for pair, stats in d["summary"]["pair_summary_by_horizon"]["512"].items():
            self.assertEqual(stats["tv_max"], 0.0, pair)
            self.assertEqual(stats["argmax_changed_count"], 0, pair)
        # 8-step: A vs B nonzero in all equal-length pairs but tiny TV and no argmax change
        h8 = d["summary"]["equal_length_subset_by_horizon"]["8"]["A_vs_B"]
        self.assertEqual(h8["n"], 20)
        self.assertEqual(h8["tv_nonzero_count"], 20)
        self.assertEqual(h8["argmax_changed_count"], 0)
        self.assertGreater(h8["tv_max"], 0.0)
        # hook path negative controls are exactly zero
        hc = d["hook_controls_summary"]
        self.assertEqual(hc["zero_trace_vs_no_hook"]["logits_max_abs_max"], 0.0)
        self.assertEqual(hc["empty_hook_vs_no_hook"]["logits_max_abs_max"], 0.0)
        self.assertEqual(hc["zero_trace_vs_empty_hook"]["logits_max_abs_max"], 0.0)
        # raw arrays recompute pair metrics from A/B logits at g0 K8 H8
        raw = d["raw_arrays"]["g0_K8_H8"]["logits_float32"]
        mcalc = r2.dist_metrics(np.asarray(raw["A"], dtype=np.float32), np.asarray(raw["B"], dtype=np.float32))
        row = next(r for r in d["pair_rows"] if r["group_index"] == 0 and r["interference_length"] == 8 and r["horizon"] == 8 and r["pair"] == "A_vs_B")
        self.assertAlmostEqual(mcalc["tv_float64"], row["metrics"]["tv_float64"], places=14)
        self.assertAlmostEqual(mcalc["logits_l2_diff"], row["metrics"]["logits_l2_diff"], places=12)
        self.assertEqual(len(raw), 11)

    def test_same_hook_zero_trace_no_hook_empty_hook_path_equivalence(self):
        proto = w17.load_protocol()
        maps = w17.build_shared_maps(hidden_dim=w17.HIDDEN, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
        model = w17.ToyCausalLM(910000)
        token = 7
        no_hook = r2.eval_observation(model, proto, maps, token, None, "no_hook")
        empty = r2.eval_observation(model, proto, maps, token, None, "empty_hook")
        zero = r2.eval_observation(model, proto, maps, token, None, "zero_trace")
        self.assertTrue(np.array_equal(no_hook["logits"], empty["logits"]))
        self.assertTrue(np.array_equal(no_hook["logits"], zero["logits"]))
        self.assertEqual(zero["stats"]["hook_calls"], 1)
        self.assertEqual(zero["stats"]["intervention_status"], "theoretical_zero")


if __name__ == "__main__":
    unittest.main()
