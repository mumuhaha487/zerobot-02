"""Unit tests for island_relation_pilot invariants and hygiene."""
from __future__ import annotations

import re
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SNN_ROOT = ROOT.parent / "snn_reentry"
for _p in (str(ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from envs_zh import ENVS, build_core_sequences, verify_sequence_invariants
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from relation_proto import (
    HomeostaticSNN,
    _center_and_unit_rows,
    eval_surface_markov_and_recency,
    make_variants,
    markov_and_recency_baselines,
    spontaneous_transition_bias,
)
import run_relation_pilot
import run_r3_causal_swap


class TestRelationPilot(unittest.TestCase):
    def test_all_envs_multiset_boundaries_tail_and_undirected_match(self):
        for env in ENVS:
            seqs = build_core_sequences(cycles=3, shuffle_seed=env.shuffle_seed)
            inv = verify_sequence_invariants(env, seqs)
            self.assertEqual(inv["pair_counts"]["ordered"]["fwd_edges"], 12)
            self.assertEqual(inv["pair_counts"]["ordered"]["rev_edges"], 0)
            self.assertEqual(inv["pair_counts"]["reversed"]["fwd_edges"], 0)
            self.assertEqual(inv["pair_counts"]["reversed"]["rev_edges"], 12)
            self.assertTrue(inv["pair_counts"]["reversed"]["undirected_edges_match_ordered"])
            self.assertLess(inv["pair_counts"]["shuffled"]["fwd_edges"], 12)
            mk_ord = markov_and_recency_baselines(seqs["ordered"])
            mk_rev = markov_and_recency_baselines(seqs["reversed"])
            self.assertAlmostEqual(mk_ord["markov_dir_score_seen"], 1.0, places=10)
            self.assertAlmostEqual(mk_rev["markov_dir_score_seen"], -1.0, places=10)

            emp_ord = eval_surface_markov_and_recency(
                [env.core[i] for i in seqs["ordered"]], list(env.tail), env.core, env.isomorphic
            )
            # Core end event A transitions 3x to B and 1x to tail T1 -> mean_fwd = (0.75 + 1 + 1 + 1)/4 = 0.9375
            self.assertAlmostEqual(emp_ord["markov_dir_score_seen"], 0.9375, places=10)
            self.assertEqual(emp_ord["markov_unseen_lookup_hits"], 0)
            self.assertAlmostEqual(emp_ord["markov_dir_score_unseen_renamed"], 0.0, places=10)
            self.assertAlmostEqual(emp_ord["recency_online_next_accuracy"], 0.0, places=10)

    def test_r3_frozen_observation_no_mutation_and_overwrite_guard(self):
        proto = load_protocol()
        base = PlasticSNN(proto.snn, int(proto.seeds.snn_init))
        _v_raw, v_homeo = make_variants(float(proto.snn.a_plus), float(proto.snn.a_minus))
        hs = HomeostaticSNN(base, v_homeo)
        hs.theta[:] = -0.15  # ensure strong firing during test
        w_before = hs.snn.w_rec.copy()
        t_before = hs.theta.copy()
        rng = np.random.Generator(np.random.PCG64(999))
        nb = rng.normal(0.0, 0.25, size=(2, 32, int(proto.snn.n_neurons)))
        r_cen = _center_and_unit_rows(rng.standard_normal((4, int(proto.snn.n_neurons))))
        res = run_r3_causal_swap._observe_frozen_spikes(hs, r_cen, nb)
        self.assertGreater(int(np.sum(res["stream_spikes"])), 0)
        self.assertEqual(float(np.max(np.abs(hs.snn.w_rec - w_before))), 0.0)
        self.assertEqual(float(np.max(np.abs(hs.theta - t_before))), 0.0)

        # Also check spontaneous_transition_bias with obs_plastic=False does not mutate input
        sp = spontaneous_transition_bias(hs, r_cen, [130000], 16, 0.12, obs_plastic=False)
        self.assertFalse(sp["obs_plastic"])
        self.assertEqual(float(np.max(np.abs(hs.snn.w_rec - w_before))), 0.0)
        self.assertEqual(float(np.max(np.abs(hs.theta - t_before))), 0.0)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "r3_exist"
            d.mkdir()
            (d / "r3_summary.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                run_r3_causal_swap.main(["--out-dir", str(d)])

    def test_homeostatic_snn_sign_zero_diag_and_no_learning_exact_zero(self):
        proto = load_protocol()
        base = PlasticSNN(proto.snn, int(proto.seeds.snn_init))
        v_raw, v_homeo = make_variants(float(proto.snn.a_plus), float(proto.snn.a_minus))
        rng = np.random.Generator(np.random.PCG64(55))
        us = [rng.standard_normal(int(proto.snn.n_input_features)) * 4.0 for _ in range(30)]

        # no_learning exact zero weight delta
        nl = HomeostaticSNN(base, v_homeo)
        w0 = nl.snn.w_rec.copy()
        for u in us:
            nl.step(u=u, noise=None, plastic=False)
        self.assertEqual(float(np.max(np.abs(nl.snn.w_rec - w0))), 0.0)
        self.assertEqual(float(np.max(np.abs(nl.theta))), 0.0)

        # homeostatic learning preserves signs, zero diagonal, row sums, and theta bounds
        hl = HomeostaticSNN(base, v_homeo)
        for u in us:
            hl.step(u=u, noise=None, plastic=True)
        w = hl.snn.w_rec
        self.assertEqual(float(np.max(np.abs(np.diag(w)))), 0.0)
        self.assertGreaterEqual(float(np.min(w[:, : hl.n_exc])), 0.0)
        self.assertLessEqual(float(np.max(w[:, hl.n_exc :])), 0.0)
        self.assertLessEqual(float(np.max(np.abs(hl.theta))), v_homeo.theta_limit + 1e-12)
        self.assertGreater(float(np.linalg.norm(w - w0)), 0.0)
        self.assertIsNotNone(v_raw)

    def test_fresh_output_dir_guard(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "nonempty"
            d.mkdir()
            (d / "existing.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                run_relation_pilot.main(["--out-dir", str(d)])

    def test_public_dir_hygiene(self):
        forbidden = [
            re.compile("ZB02-" + r"R14-\d{8}"),
            re.compile("ZB02-" + r"COMM-\d{8}"),
            re.compile(r"\.local_" + r"r14_runtime"),
            re.compile("island2_dev_cuda_" + r"\d{8}"),
            re.compile("D:" + r"[/\\]project", re.IGNORECASE),
            re.compile("C:" + r"[/\\]Users", re.IGNORECASE),
        ]
        for p in ROOT.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in (".py", ".md", ".json", ".txt"):
                continue
            txt = p.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertIsNone(pat.search(txt), f"forbidden pattern {pat.pattern} in {p.relative_to(ROOT)}")


if __name__ == "__main__":
    unittest.main()
