"""Deterministic unit tests independent of formal seed blocks."""
import unittest
from unittest.mock import patch

import numpy as np

from brain import Brain
from wta import advance
from wta_assay import MASK, _sweep, _areas, assess_d1


class MotorTests(unittest.TestCase):
    def test_mask_normalization_permutation_and_time(self):
        rng = np.random.default_rng(277)
        z = rng.normal(size=(9, 4))
        x = rng.uniform(-1, 1, size=z.shape)
        order = np.array([3, 0, 2, 1])
        for mask in (None, MASK):
            for g in (0., 1.6):
                p, y = advance(z, x, mask=mask, strength=g)
                pm, ym = advance(z[:, order], x[:, order], mask=None if mask is None else mask[order], strength=g)
                np.testing.assert_allclose(p.sum(1), 1.)
                np.testing.assert_allclose(p[:, order], pm, atol=1e-14)
                np.testing.assert_allclose(y[:, order], ym, atol=1e-14)
                if mask is not None:
                    np.testing.assert_array_equal(p[:, ~mask], 0.)
                self.assertTrue(np.max(abs(y)) <= 1.)
                _, half = advance(z, x, mask=mask, strength=g, duration_ms=100)
                pp, yy = advance(z, half, mask=mask, strength=g, duration_ms=100)
                np.testing.assert_allclose(p, pp, atol=1e-14)
                np.testing.assert_allclose(y, yy, atol=1e-14)

    def test_two_equilibria_and_zero_feedback(self):
        z = np.zeros((2, 4))
        x = np.array([[-.7, .7, 0, 0], [.7, -.7, 0, 0]])
        p, y = advance(z, x, mask=MASK, strength=1.6, duration_ms=3200)
        np.testing.assert_allclose(y, np.tanh(1.6 * y), atol=1e-10)
        self.assertGreater(p[0, 1] - p[1, 1], .5)
        p0, _ = advance(z, x, mask=MASK, strength=0., duration_ms=3200)
        np.testing.assert_allclose(p0[:, 1], .5)

    def test_real_cold_bodies_and_static_orders(self):
        b = Brain(16).freeze()
        before = b.as_arrays()
        r = assess_d1(b, [0], 'full')[0]
        self.assertTrue(r['loop_pass'])
        self.assertTrue(r['beyond_simple_lag'])
        self.assertEqual(r['static_slow_area'], 0.)
        self.assertEqual(r['static_fast_area'], 0.)
        self.assertLess(r['off_fast_area'], 1e-3)
        self.assertGreater(r['neutral_residual_3200ms'], .1)
        self.assertIn(r['pulse_washout_ms'], (100, 150, 200))
        self.assertIsNone(r['neutral_washout_ms'])
        self.assertEqual(b.decisions, 0)
        np.testing.assert_array_equal(b.motor, 0.)
        for k, v in before.items():
            np.testing.assert_array_equal(getattr(b, k), v)
        # Refining the internal integration from 25 to 5 ms retains both loops.
        with patch('wta.STEP_MS', 5.):
            for ms, key in ((200, 'fast'), (400, 'slow')):
                u, d = _sweep(b, 'full', ms)
                a, _ = _areas(u[:, None], d[:, None])
                self.assertGreater(a[0], .05)
                self.assertLess(abs(a[0] - r[key + '_area']), .06)


if __name__ == '__main__':
    unittest.main()
