"""Contract checks on development seeds, independent of the holdout outcomes."""

import random
import unittest

import m1_signal as signal
import m2_sleep as sleep
import m3_culture as culture
import m4_boundary as boundary
import run_r8a as runner


class Invariants(unittest.TestCase):
    def test_cut_and_shuffle_remove_location(self):
        pair = signal.Pair()
        pair.send[0].update(2, .1)
        pair.send[1].update(4, -.11)
        cal = dict(qualified=False, honest=[1, 2], meaning=[-1]*5)
        for ctrl in ("cut", "shuffle"):
            d = signal._diagnose(pair, 0, ctrl, cal)
            self.assertAlmostEqual(d["mi_bits"], 0)
            self.assertAlmostEqual(d["hit"], .5)

    def test_sleep_reset_is_not_an_edge(self):
        rng = random.Random(137)
        a, b, _, graph, counts = sleep.make_map(rng)
        q, records = sleep.awake_sessions(rng, a, b, graph, counts)
        self.assertTrue(all(s == a and r == 0 for s, _, _, r, _ in records[:4]))
        self.assertTrue(all(s != a and u != a for s, _, u, _, _ in records[4:]))
        self.assertEqual(len({q[a,i] for i in range(4)}), 1)
        self.assertCountEqual(sleep.backwards(records), records)
        self.assertTrue(all(u is None for _,_,u,_,end in records if end))

    def test_search_and_restart_use_separate_inputs(self):
        x = sleep.one_map(7474)["first_and_viable_steps"]
        self.assertEqual(x["cold_restart"], x["sleep"])
        self.assertEqual(x["awake_search"], x["sleep_search"])

    def test_observation_changes_only_newborn_transition_memory(self):
        learner, newborn = culture.Body(), culture.Body()
        culture._observe(learner, (1, 0, 0, 2), (2, 0, 0, 1))
        self.assertNotEqual(learner.n, newborn.n)
        self.assertEqual((learner.food, learner.meals, learner.energy), (0, 0, .38))
        self.assertEqual(sum(map(sum, newborn.n)), 0)

    def test_observation_shuffle_preserves_actions_by_stage(self):
        trace = [(1+i%2, i%4, 0, i%3) for i in range(50)]
        other = culture._scramble(trace, random.Random(52))
        self.assertEqual([x[:3] for x in trace], [x[:3] for x in other])
        for stage in (1, 2):
            self.assertCountEqual([x[3] for x in trace if x[0]==stage],
                                  [x[3] for x in other if x[0]==stage])

    def test_sham_and_marginal(self):
        b = boundary.block(97)
        self.assertEqual(b["curves"]["sham"], b["curves"]["control"])
        for a in boundary.ARMS:
            self.assertEqual(set(b["arms"][a]["ones_per_bin"]), {4})

    def test_zero_ties_and_holm(self):
        r = runner.inference({"t": {"contrasts": {"flat": [0.]*32, "one": [1.]*32}}})
        self.assertEqual((r["t.flat"]["ties"], r["t.flat"]["p_holm"]), (32, 1))
        self.assertEqual(r["t.one"]["p_holm"], 4/2**32)
        self.assertEqual(r["t.one"]["lo"], r["t.one"]["hi"])


if __name__ == "__main__":
    runner.bind_cpu()
    unittest.main()
