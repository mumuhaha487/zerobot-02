"""Analytical checks for post-lock body-swap diagnostics, using synthetic panels."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import swap_diagnostic as swap
from test_score import Synthetic


class SwapTest(unittest.TestCase):
    def test_seed_world_paired_hvs_and_negative_controls(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            f = Synthetic(Path(tmp))
            with patch.object(swap,"read_locked",side_effect=lambda task,_: f.answers[task]):
                report = swap.diagnose(f.out,data=f.data,benchmark_manifest=f.source)
            self.assertTrue((f.out/"swap_diagnostic.json").is_file())
            self.assertTrue(report["all_body_blind_controls_invariant"])
            ramp = np.mean([np.arange(24) < n for n in (6,12,18)],axis=0) * .5
            draws = np.random.default_rng(66024).integers(0,24,(10000,24))
            ci = np.quantile(ramp[draws].mean(axis=1), [.025,.975])
            for task in report["tasks"].values():
                result = task["arms"]["m1"]
                self.assertEqual(result["hvs_original"]["mean"], .875)
                self.assertEqual(result["hvs_swapped"]["mean"], .625)
                delta = result["hvs_original_minus_swapped"]
                self.assertEqual(delta["mean"], .25)
                np.testing.assert_allclose([delta["lo"],delta["hi"]], ci)
                for arm in ("fixed","none"):
                    self.assertTrue(task["arms"][arm]["control_check"]["passed"])
                n = task["should_flip_pairs"]
                for i,s in enumerate(swap.SEEDS):
                    c = result["counts_by_seed"][s]
                    self.assertEqual(c["correct_direction"], n*(i+1)//4)
                    self.assertEqual(c["missed_flip"], n-c["correct_direction"])
                    self.assertEqual(c["invariant_stable"], task["invariant_pairs"])

    def test_all_five_categories_including_opposite_direction(self):
        pairs, decisions = [], {}
        specs = [((1,0),(1,0)),((1,0),(0,1)),((0,1),(1,1)),((0,0),(1,0)),((1,1),(0,0))]
        for i,(labels,preds) in enumerate(specs):
            a,b = [dict(id=f"{i}.{j}",pair=i,label=y,utilities=[float(y==0),float(y==1)])
                   for j,y in enumerate(labels)]
            pairs.append((a,b))
            decisions.update({a["id"]:preds[0],b["id"]:preds[1]})
        original, swapped, n, c = swap.world_tally(pairs,decisions)
        self.assertEqual(n,10)
        self.assertEqual(original,swapped)
        self.assertEqual(c,dict.fromkeys(swap.COUNTS,1))

    def test_pair_cannot_change_scenario(self):
        a = dict(id="a",pair="p",text="route A",body=[0],block="w")
        b = dict(a,id="b",text="route B",body=[1])
        with self.assertRaisesRegex(ValueError,"scenario"):
            swap.matched_pairs([a,b])


if __name__ == "__main__":
    unittest.main()
