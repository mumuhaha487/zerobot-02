"""Lightweight wave17 tests: read archived diagnostics invariant checks + small local torch wiring checks.
Does not run full experiment and does not overwrite diagnostics/.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "snn_reentry"))

import run_wave17 as w17  # type: ignore


class TestWave17(unittest.TestCase):
    def test_archived_diagnostics_full_denominators_and_key_invariants(self):
        p = ROOT / "diagnostics" / "wave17_feedback.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["run_id"], "wave17_feedback_20261225T022057Z")
        self.assertEqual(d["design"]["main_conditions_denominator"], 120)
        self.assertEqual(len(d["condition_rows"]), 120)
        self.assertEqual(len(d["alternative_rows"]), 48)
        s = d["summary"]
        self.assertEqual(s["main_conditions"], 120)
        self.assertEqual(s["first_token_pairs"]["n"], 4)
        self.assertEqual(s["first_token_pairs"]["all_next_hidden_digests_differ"], True)
        self.assertEqual(s["trajectory_consistency"]["baseline_recompute_ok_count"], 4)
        self.assertEqual(s["trajectory_consistency"]["tampered_token_with_old_digest_rejected_count"], 4)
        self.assertEqual(d["w_rec_causal"]["equation_condition"]["verified_timing_all_equal_exact"], True)
        self.assertEqual(d["w_rec_causal"]["equation_condition"]["verified_timing_all_equal_noise"], True)
        self.assertTrue(d["persistent_resource"]["persistent_across_calls"])
        self.assertTrue(d["persistent_resource"]["observation_enters_real_model_top1_changed"])
        # no_signal_answer honesty: STDP-off identical to normal at fixed points in archived run
        self.assertEqual(d["summary"]["pairwise_fixed_distinguishability"]["no_learning_vs_normal"]["trace_identical_count"], 24)
        self.assertEqual(sum(1 for r in d["condition_rows"] if r["fixed_point"]["branch_normal"]["top1_changed_vs_off"]), 0)

    def test_real_toy_transformer_token_effect_and_branch_actual_add(self):
        model = w17.ToyCausalLM(910000)
        scene = w17.make_neutral_tokens(920000, w17.SCENE_LEN)
        la, ha = w17.forward_tokens(model, scene + [7])
        lb, hb = w17.forward_tokens(model, scene + [44])
        self.assertNotEqual(w17._digest_arr(ha), w17._digest_arr(hb))
        self.assertGreater(float(np.linalg.norm(ha - hb)), 1e-6)
        self.assertGreater(float(np.linalg.norm(la - lb)), 1e-6)
        proto = w17.load_protocol()
        maps = w17.build_shared_maps(hidden_dim=w17.HIDDEN, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
        eval_tokens = w17.make_neutral_tokens(940000, w17.EVAL_LEN)
        trace = np.ones(proto.snn.n_neurons, dtype=np.float64)
        off = w17.eval_branch(model, proto, maps, eval_tokens, trace, "off")
        normal = w17.eval_branch(model, proto, maps, eval_tokens, trace, "normal")
        self.assertEqual(normal["stats"]["hook_calls"], 1)
        self.assertGreater(normal["logits_l2_diff_vs_off"], 0.0)

    def test_recompute_and_tamper_rejection(self):
        proto = w17.load_protocol()
        model = w17.ToyCausalLM(910000)
        scene = w17.make_neutral_tokens(920000, w17.SCENE_LEN)
        gen = w17.generate_first(model, scene, proto.seeds.first_decode, proto)
        cons = w17.recompute_consistency(model, proto, scene, proto.seeds.first_decode, gen)
        self.assertTrue(cons["baseline_recompute_ok"])
        self.assertTrue(cons["tampered_token_with_old_digest_rejected"])

    def test_persistent_resource_isolated_no_action_menu(self):
        r = w17.PersistentResource(credits=1)
        a = r.observe_token()
        self.assertTrue(r.mechanism_spend())
        b = r.observe_token()
        self.assertFalse(r.mechanism_spend())
        c = r.observe_token()
        self.assertEqual((a, b, c, r.credits), (4, 5, 5, 0))
        self.assertEqual(len(r.audit_log), 2)


if __name__ == "__main__":
    unittest.main()
