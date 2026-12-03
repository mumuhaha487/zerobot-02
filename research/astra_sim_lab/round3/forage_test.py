"""Small deterministic contract tests: world, probes, passive exposure and archival replay."""
from contextlib import ExitStack
from unittest import TestCase, main, mock

import forage as f
from forage_replay import _load
import numpy as np


class Uniform:
    calls = []

    def __init__(self, n):
        self.n = n; self.r = np.zeros((n, 4)); self.w = np.ones((n, 8, 4)); self.ws = self.w.copy()

    def replicate(self, reps):
        return self.take(np.repeat(np.arange(self.n), reps))

    def mode(self, arm):
        pass

    def fast_reset(self):
        pass

    def take(self, indices):
        b = Uniform(len(indices)); b.r = self.r[indices].copy()
        return b

    def passive(self, kind, amount):
        self.calls.append((kind, amount)); self.r[:, kind] += .14 * (amount - self.r[:, kind])

    def freeze(self):
        pass

    def choose_probs(self, m, price):
        return np.full((len(m), 4), .25)


class ForageTest(TestCase):
    def test_original_law_and_sampling(self):
        with ExitStack() as ctx:
            orig = _load('d4_model', ctx); _load('inference', ctx); run = _load('d4_run', ctx)
            self.assertEqual(list(run.catalog()), list(f.catalog()))
            for x in ('PRODUCT', 'COMPAT', 'UTILITY'):
                np.testing.assert_array_equal(getattr(orig, x), getattr(f, x))
            seed = [78, 79]; tape = f.rnd(seed, 679, (16, 12))
            np.testing.assert_array_equal(tape, run.rnd(seed, 679, (16, 12)))
            a, z, c, pr, pfirst = f._probe(Uniform(8), seed, 4, samples=16)
            uniform = orig.Body(seed)
            uniform.prob = None
            with mock.patch.object(orig.Body, 'prob', lambda self, m, p: np.full((len(m), 4), .25)):
                want = run.blank_probe(uniform, seed, 16, 679)
            for a1, a2 in zip((a, z, c, pr), want):
                np.testing.assert_array_equal(a1, a2)
            self.assertTrue((pfirst == .25).all())
            for cond in f.CONDITIONS:
                k = dict(f.catalog())[(0, 3)]
                with mock.patch.object(orig.Body, 'prob', lambda self, m, p: np.full((len(m), 4), .25)):
                    want = run.live(uniform, seed, cond, (0, 3), k, maps=8, steps=40)
                got = f._live(Uniform(8), seed, 4, cond, (0, 3), k, maps=8, steps=40)
                for x1, x2 in zip(want, got):
                    np.testing.assert_array_equal(x1, x2)

    def test_paired_exposures_and_denominators(self):
        Uniform.calls.clear()
        x = f.run_assay(Uniform(4), [90, 91], 2, (0, 3), 'no_mb')
        self.assertEqual(len(Uniform.calls), 4 * 16 * 4)
        k = dict(f.catalog())[(0, 3)]
        for i, cond in enumerate(f.CONDITIONS):
            obs = Uniform.calls[i * 64:(i + 1) * 64]
            self.assertEqual(obs, [(z, -.045 if z == k and cond == 'devalued' else float(u))
                                   for z, u in enumerate(f.UTILITY)] * 16)
        for row in x:
            self.assertEqual(row['seq_drop'], 0.); self.assertEqual(row['init_probability_drop'], 0.)
            self.assertEqual(row['full'], row['sham']); self.assertLess(row['devalued']['terminal_value'], 0.)
            self.assertEqual(row['devalued']['hvs_den'], f.MAPS * f.STEPS)

    def test_balance_and_real_cut(self):
        lanes = f._layout(Uniform(32), [80, 81], 16, f.PROBES)
        np.testing.assert_array_equal(np.bincount(lanes), np.full(32, 64))
        with self.assertRaises(ValueError):
            f._layout(Uniform(32), [80, 81], 16, 24)
        m = np.array([f.EMPTY, f.EMPTY]); a = np.array([0, 1]); idx = 0
        z, s, v = f.operate(m, a, 'full', idx)
        for cond, should in [('blocked', (f.EMPTY, s[0])), ('sham', (s[0], f.EMPTY))]:
            zz, sn, vv = f.operate(m, a, cond, idx)
            self.assertEqual((sn[0], vv[0]), should)
            self.assertEqual((sn[1], vv[1]), (s[1], v[1])); np.testing.assert_array_equal(z, zz)

    def test_value_control_preserves_ignition_and_parent(self):
        from brain import Brain

        b = Brain(2)
        for state in range(5):
            for action in range(4):
                s, a = np.full(2, state), np.full(2, action)
                z, nxt, _ = f.operate(s, a)
                for _ in range(10):
                    b.event(s, a, nxt, z, np.full((2,4), .25))
        b.r[:] = f.UTILITY; b.anchor[:] = f.UTILITY
        original = b.as_arrays()
        row, = f.run_value_control(b, [101], 2, (0,3))
        d, h, clean = (row[k] for k in ('devalued','sham_surprise','full'))
        self.assertEqual(d['decisions'], 4*f.PROBES)
        self.assertEqual(h['first_gate_rate'], 1.); self.assertEqual(h['first_gate_rate'], d['first_gate_rate'])
        self.assertEqual(h['target_value'], clean['target_value']); self.assertLess(d['target_value'], 0.)
        self.assertAlmostEqual(h['target_discrepancy'], d['target_discrepancy'], places=6)
        self.assertGreater(h['seq'], d['seq'])
        for k, value in original.items():
            np.testing.assert_array_equal(value, getattr(b,k))


if __name__ == '__main__':
    main()
