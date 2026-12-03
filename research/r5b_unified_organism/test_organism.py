import json
import unittest

from organism import Body, BoWBridge


X, Y = (.1, .9), (.9, .1)
TWO, ALL = (0, 1), (0, 1, 2)


class BodyTests(unittest.TestCase):
    def test_fixed_bag_code_ignores_order_and_out_of_vocab_tokens(self):
        bow = BoWBridge.fit(["ink in ash", "ash in ink", "grain over hull", "salt in dust"])
        self.assertEqual(bow.encode("ink IN ash"), bow.encode("ASH ink in"))
        self.assertEqual(bow.encode("ink IN ash"), bow.encode("ash in ink unseentoken"))
        self.assertEqual(bow.encode("novel"), bow.encode("another"))
        self.assertNotIn("unseentoken", bow.idf)
        self.assertEqual(sum(bow.encode("unknown")), 1.)

    def test_no_action_bias_and_no_feedback_in_static_arm(self):
        for mode in Body.MODES:
            b = Body(mode)
            self.assertEqual(b.probs(X, TWO), (.5, .5, 0.))
            self.assertEqual(b.choose(X, TWO, u=.7), 1)
        b = Body("stateless")
        b.choose(X, ALL)
        b.update(X, 0, ALL, [0., .2, .04])
        self.assertEqual(b.probs(Y, TWO), (.5, .5, 0.))
        self.assertEqual(b.export_persistent(), {"slow": [], "T": [], "R": []})
        self.assertIsNone(b._last)

    def test_eligibility_carries_future_return_without_model(self):
        b = Body("model_free")
        b.begin()
        b.update(X, 2, ALL, 0., Y, TWO)
        b.update(Y, 0, TWO, [0., 0., .19])
        self.assertGreater(b.probs(X, ALL)[2], 1./3)
        self.assertGreater(b.probs(Y, TWO)[0], .5)
        self.assertEqual((b.R, b.T), ({}, {}))
        weights = {k: r.copy() for k, r in b.slow.items()}
        b.begin()
        b.update(Y, 0, TWO, [-.38])
        self.assertEqual(b.slow[(0, *X)], weights[(0, *X)])

    def test_second_step_uses_expected_best_available_action(self):
        # Isolate the planning path by creating a measured model and zero habits.
        b = Body()
        s, d, z = (0, *X), (0, *Y), (0, .5, .5)
        for i in range(16):
            b._model_step(s, 0, -.13)
            b._model_step(s, 1, 0.)
            b._model_step(s, 2, -.03, d if i % 2 else z, TWO)
            b._model_step(d, 0, .25)
            b._model_step(d, 1, 0.)
            b._model_step(z, 0, -.25)
            b._model_step(z, 1, 0.)
        self.assertGreater(b.probs(X, ALL, horizon=2)[2], .8)
        self.assertLess(b.probs(X, ALL, horizon=1)[2], b.probs(X, ALL, horizon=1)[1])

    def test_idle_settlement_is_learned_and_requires_lookahead(self):
        b = Body()
        for _ in range(20):
            b.begin()
            b.update(X, 0, TWO, [.02, .0, -.2])
            b.begin()
            b.update(X, 1, TWO, [0., .0, .0])
        b.clear_slow()
        self.assertGreater(b.probs(X, TWO, horizon=1)[0], .5)
        self.assertLess(b.probs(X, TWO, horizon=2)[0], .5)
        self.assertAlmostEqual(b.R[((1, 0, *X), 0)][1], -.2 * b.GAMMA)

    def test_disk_boundary_surgery_and_rescue(self):
        original, other = Body(seed=7), Body(seed=9)
        for b, result in ((original, .2), (other, -.2)):
            for _ in range(30):
                b.begin()
                b.update(X, 0, TWO, [0., result])
        data = original.export_persistent()
        self.assertEqual(set(data), {"slow", "T", "R"})
        cold = Body.from_persistent(json.loads(json.dumps(data)), seed=8)
        self.assertEqual(cold.export_persistent(), data)
        self.assertEqual((cold.trace, cold.fast, cold.anchor, cold.baseline), ({}, {}, {}, {}))
        self.assertIsNone(cold._last)
        self.assertNotEqual(cold.rng.getstate(), original.rng.getstate())
        other = other.cold(10)
        old, donor = cold.export_persistent(), other.export_persistent()
        before = cold.probs(X, TWO)
        cold.swap_slow(other)
        changed = cold.export_persistent()
        self.assertEqual(changed["slow"], donor["slow"])
        for key in ("T", "R"):
            self.assertEqual(changed[key], old[key])
            self.assertEqual(other.export_persistent()[key], donor[key])
        self.assertLess(cold.probs(X, TWO)[0], before[0])
        cold.swap_slow(other)
        self.assertEqual(cold.export_persistent(), old)
        self.assertEqual(cold.probs(X, TWO), before)
        with self.assertRaises(ValueError):
            Body.from_persistent({**old, "trace": []})


if __name__ == "__main__":
    unittest.main()
