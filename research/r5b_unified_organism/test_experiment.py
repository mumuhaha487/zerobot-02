import json
import unittest
from unittest.mock import patch

from experiment import (ALL, TWO, Body, C, Oracle, Static, distribution, generator, render,
                        social_life, surgery, suspend, u1)


class Integration(unittest.TestCase):
    def test_world_streams_are_paired_but_not_shared_across_blocks(self):
        self.assertEqual(generator(3, "u1-test").getstate(), generator(3, "u1-test").getstate())
        self.assertNotEqual(generator(3, "u1-test").getstate(), generator(4, "u1-test").getstate())

    def test_fake_clues_are_balanced_and_oracle_reads_words(self):
        o = Oracle()
        b = Body("dual")
        with patch.dict(C, u1_eval_windows=1):
            d = u1(b, o, 1000, train=False, fake=True, dev=True)
        self.assertEqual(d["truth_x_clue"], [8,8,8,8])
        self.assertEqual(b.export_persistent(), {"slow":[],"T":[],"R":[]})
        with self.assertRaises(ValueError):
            o.encode("private type: 1")
        scene = render("train","scene",0,0,0)
        for sign in TWO:
            clue = render("train","clue",sign,0,0)
            self.assertEqual(o.encode(clue), o.encode(scene+" "+clue))

    def test_paid_action_and_resource_ledger(self):
        class AlwaysAsk:
            def action_probs_at(self, text, allowed, horizon):
                if 2 not in allowed:
                    raise AssertionError("paid action is not available")
                return 0.,0.,1.
        with patch.dict(C, u1_eval_windows=1):
            d = u1(Body("stateless"),AlwaysAsk(),1001,train=False,dev=True)
        self.assertEqual(d["p_probe_first"],1.)
        self.assertEqual(d["first_n"],1)
        self.assertAlmostEqual(d["probe_debits"],-.030*d["paid_actions"])
        self.assertAlmostEqual(d["balance_change"],-.56)
        self.assertAlmostEqual(d["balance_change"],d["upkeep_debit"]+d["probe_debits"]+d["clipping_adjustment"])

    def test_stateless_receives_the_same_public_budget(self):
        class Spy:
            def action_probs_at(self, text, allowed, horizon):
                seen.append((text,allowed,horizon))
                return Static().action_probs(text,allowed)
        seen = []
        for h in (1,2):
            distribution(Body("stateless"),Spy(),"x",ALL,h)
        self.assertEqual(seen,[("x",ALL,1),("x",ALL,2)])

    def test_sleep_and_surgery_isolate_the_whitelist(self):
        o = Oracle()
        b = Body("dual",123)
        c = Body("dual",456)
        with patch.dict(C,u2_train_pairs=6):
            social_life(b,o,1000,"A",dev=True)
            social_life(c,o,1000,"gentle",dev=True)
        state = json.dumps(b.export_persistent(),sort_keys=True)
        fresh, cp = suspend(b,o,923,100)
        self.assertEqual(cp["wake_s"]-cp["sleep_s"],86400)
        self.assertEqual(set(cp["packet"]),{"slow","T","R"})
        self.assertFalse(fresh.fast or fresh.trace or fresh.anchor or fresh.baseline)
        self.assertNotEqual(b.rng.getstate(),fresh.rng.getstate())
        test = surgery(b,c,o,"train",1000)
        self.assertEqual(test["rescue_error"],0.)
        self.assertEqual(test["sham_error"],0.)
        self.assertEqual(json.dumps(b.export_persistent(),sort_keys=True),state)


if __name__ == "__main__":
    unittest.main()
