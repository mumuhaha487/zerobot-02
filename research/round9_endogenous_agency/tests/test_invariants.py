"""Independent invariant, anti-leakage, and deterministic reproducibility tests (dev seeds only)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import (
    exp01_intrinsic_drivers,
    exp02_drive_differentiation,
    exp03_spontaneous_dynamics,
    exp04_zeigarnik_tension,
    exp05_affective_divergence_values,
    exp06_associative_replay_ideation,
    exp07_metacognitive_delegation,
    exp08_integrated_agency_ablation,
)


class TestRound9Invariants(unittest.TestCase):
    def test_exp01_determinism_and_no_extrinsic_reward(self) -> None:
        r1 = exp01_intrinsic_drivers.run_single_seed(101)
        r2 = exp01_intrinsic_drivers.run_single_seed(101)
        self.assertEqual(r1, r2)
        w = exp01_intrinsic_drivers.NicheWorld(101)
        for z in range(4):
            _, _, h_rew = w.step(z, 0)
            self.assertEqual(h_rew, 0.0)

    def test_exp02_branch_symmetry_and_zero_satiated_reward(self) -> None:
        tool_a_flags = [exp02_drive_differentiation.AllostaticWorld(100 + i)._tool_is_a for i in range(40)]
        self.assertTrue(any(tool_a_flags) and not all(tool_a_flags))
        w = exp02_drive_differentiation.AllostaticWorld(101, always_satiated=True)
        for _ in range(50):
            nb = w.available_actions()[0]
            _, p_rew, _, _ = w.step(nb)
            self.assertEqual(p_rew, 0.0)

    def test_exp03_deterministic_and_snn_nonzero_activity(self) -> None:
        r1 = exp03_spontaneous_dynamics.run_single_seed(103)
        r2 = exp03_spontaneous_dynamics.run_single_seed(103)
        # All non-timing metrics must match identically across runs
        for mode in r1:
            for k, v in r1[mode].items():
                if k != "wall_ms":
                    self.assertEqual(v, r2[mode][k])
        self.assertGreater(r1["continuous_attractor_net"]["total_ignitions"], 0.0)
        self.assertGreater(r1["lif_snn_adaptation"]["total_ignitions"], 0.0)

    def test_exp04_balanced_daytime_exposure(self) -> None:
        ws = exp04_zeigarnik_tension.ZeigarnikWorkspace(104)
        stream = ws.daytime_stream()
        self.assertEqual(len(stream), exp04_zeigarnik_tension.N_ITEMS)
        # Every block of 4 consecutive items contains all 4 types (strict recency balance)
        for b in range(exp04_zeigarnik_tension.ITEMS_PER_TYPE):
            block_types = {ws._items[iid].item_type for iid, _ in stream[4 * b : 4 * (b + 1)]}
            self.assertEqual(block_types, set(exp04_zeigarnik_tension.ITEM_TYPES))

    def test_exp05_identical_clone_initial_state(self) -> None:
        c1 = exp05_affective_divergence_values.AffectiveValuationAgent("tri_factor_affective", 105)
        c2 = exp05_affective_divergence_values.AffectiveValuationAgent("tri_factor_affective", 205)
        self.assertTrue(np.array_equal(c1.w_liking, c2.w_liking))
        self.assertTrue(np.array_equal(c1.liking, c2.liking))
        self.assertTrue(np.array_equal(c1.threat_salience, c2.threat_salience))

    def test_exp06_offline_replay_isolated_from_hidden_truth(self) -> None:
        w = exp06_associative_replay_ideation.RelationalWorld(106)
        obs = w.daytime_observations()
        obs_pairs = {(min(u, v), max(u, v)) for u, v, _ in obs}
        hidden_pairs = set(w.ground_truth_hidden().keys())
        # Zero overlap between daytime observations and hidden target bridges!
        self.assertEqual(len(obs_pairs & hidden_pairs), 0)
        a = exp06_associative_replay_ideation.AssociativeReplayAgent("hopfield_need_gain_grounded", w.embeddings, 106)
        a.observe_daytime(obs)
        # Grounded offline replay must NEVER add unverified edges into factual_beliefs
        before_n = len(a.factual_beliefs)
        a.offline_sleep_replay()
        self.assertEqual(len(a.factual_beliefs), before_n)

    def test_exp07_symmetric_initial_skill_priors(self) -> None:
        a = exp07_metacognitive_delegation.MetacognitiveAgent("calibrated_metacog_planner", 107)
        priors = [a.est_self_skill(d) for d in range(exp07_metacognitive_delegation.N_DOMAINS)]
        self.assertEqual(len(set(priors)), 1)
        self.assertAlmostEqual(priors[0], 0.5)

    def test_exp08_determinism_and_theater_claim_rate(self) -> None:
        r1 = exp08_integrated_agency_ablation.run_single_seed(108)
        r2 = exp08_integrated_agency_ablation.run_single_seed(108)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1["verbal_theater_only"]["verbal_claim_rate"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
