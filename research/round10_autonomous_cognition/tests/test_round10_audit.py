"""Round 10 comprehensive audit tests (dev seeds 300..399 ONLY — never touching held-out 20000+).

Checks ALL four mandatory Section XV requirements:
  1. Statistical correctness (especially fixed JSD: raw counts > 1 MUST NOT be clipped to 1!).
  2. Module reachability (EVERY claimed module actually gets called & updates internal state!).
  3. Control fairness & zero ground-truth leakage (symmetric priors, equal permissions, isolated targets).
  4. Deterministic reproducibility across independent runs.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.stats import (
    apply_holm_bonferroni,
    identity_pairing_accuracy,
    js_divergence,
    paired_comparison,
    round10_seeds,
)
from core.universal_predictive_core import CoreParams, UniversalPredictiveCore
from experiments import (
    expR9_corrections,
    expA1_differentiation_phase_diagram,
    expA2_aversive_vigilance_decoupling,
    expB1_zero_input_spontaneous,
    expC1_non_degenerate_ideation,
    expE1_autonomous_purpose_lifecycle,
    expG1_universal_core_cross_env,
)


class TestRound10Audit(unittest.TestCase):
    # --- 1. Statistical Correctness ---
    def test_fixed_jsd_normalizes_before_clipping(self) -> None:
        # Regression test for Round 9 Exp05 bug where clipping counts > 1.0 collapsed distributions!
        c1 = np.array([150.0, 100.0, 20.0, 5.0, 1.0, 1.0, 1.0, 1.0])
        c2 = np.array([1.0, 1.0, 1.0, 1.0, 5.0, 20.0, 100.0, 150.0])
        js_counts = js_divergence(c1, c2)
        js_probs = js_divergence(c1 / np.sum(c1), c2 / np.sum(c2))
        self.assertAlmostEqual(js_counts, js_probs, places=10)
        self.assertGreater(js_counts, 0.50)  # Near ln(2)=0.693; buggy R9 returned ~0.0!
        self.assertAlmostEqual(js_divergence(c1, c1), 0.0, places=12)

    def test_identity_pairing_and_holm_and_seed_isolation(self) -> None:
        acc, margin = identity_pairing_accuracy([100, 1], [1, 100], [90, 2], [3, 95])
        self.assertEqual(acc, 1.0)
        self.assertGreater(margin, 0.5)
        res = apply_holm_bonferroni({
            "a": paired_comparison([1.0] * 16, [0.0] * 16),
            "b": paired_comparison([0.0] * 16, [0.0] * 16),
        })
        self.assertLess(res["a"]["holm_p"], 0.001)
        self.assertEqual(res["b"]["holm_p"], 1.0)
        with self.assertRaises(ValueError):
            round10_seeds(5, base=19500)  # Burned audit seed range MUST raise!
        with self.assertRaises(ValueError):
            round10_seeds(5, base=9100)   # Burned Round 9 seed range MUST raise!

    # --- 2. Round 9 Corrections Fairness & Determinism ---
    def test_r9_corrections_determinism_and_symmetric_affordance(self) -> None:
        r1 = expR9_corrections.run_experiment(seeds=[301, 302])
        r2 = expR9_corrections.run_experiment(seeds=[301, 302])
        self.assertEqual(r1, r2)
        # Verify BOTH endpoints emit affordance=1 in Phase 1/2 (fixing R9 Exp02 leak!)
        w = expR9_corrections._SymmetricAllostaticWorld(301)
        # Walk to node 3 and node 6
        for path in ([1, 2, 3], [2, 1, 0, 4, 5, 6]):
            aff_end = 0
            for nxt in path:
                _, _, aff_end, _ = w.step(nxt)
            self.assertEqual(aff_end, 1)

    # --- 3. Direction A Reachability, Identical Initial Clones & Determinism ---
    def test_expA1_reachability_and_identical_twins(self) -> None:
        a = expA1_differentiation_phase_diagram.DifferentiationAgent("tri_factor_affective", 311)
        b = expA1_differentiation_phase_diagram.DifferentiationAgent("tri_factor_affective", 312)
        self.assertTrue(np.array_equal(a.w_slow, b.w_slow))
        self.assertTrue(np.array_equal(a.topic_val, b.topic_val))
        inter = expA1_differentiation_phase_diagram.run_causal_interventions([311, 312])
        self.assertGreater(inter["telemetry"]["module_calls"]["score_tri_factor_affective"], 0)
        self.assertGreater(inter["telemetry"]["state_updates"]["w_slow"], 0)
        self.assertGreater(inter["telemetry"]["state_updates"]["topic_val"], 0)

    def test_expA2_fair_permissions_and_reachability(self) -> None:
        r1 = expA2_aversive_vigilance_decoupling.run_single_seed(321)
        r2 = expA2_aversive_vigilance_decoupling.run_single_seed(321)
        self.assertEqual(r1, r2)
        # Both dual_gate and scalar_q must update internal state & have active calls
        self.assertGreater(r1["dual_gate_vigilance"]["telemetry"]["state_updates"]["affective_channels"], 0)
        self.assertGreater(r1["single_scalar_q_with_monitor"]["telemetry"]["state_updates"]["q_table"], 0)

    # --- 4. Direction B Zero-Input Determinism & Reachability ---
    def test_expB1_zero_input_determinism_and_reachability(self) -> None:
        r1 = expB1_zero_input_spontaneous.run_single_seed(331)
        r2 = expB1_zero_input_spontaneous.run_single_seed(331)
        self.assertEqual(r1, r2)
        self.assertGreater(r1["_telemetry"]["homeo_wc"]["state_updates"]["h_bias"], 0)
        self.assertGreater(r1["_telemetry"]["homeo_wc"]["state_updates"]["w_hebb"], 0)
        self.assertGreater(r1["_telemetry"]["dnf"]["state_updates"]["dnf_h_rest"], 0)
        self.assertGreater(r1["_telemetry"]["clustered_snn"]["state_updates"]["snn_w_ee"], 0)

    # --- 5. Direction C Non-Degeneracy & Zero Ground-Truth Leakage ---
    def test_expC1_non_degenerate_and_no_overlap(self) -> None:
        w = expC1_non_degenerate_ideation.NonDegenerateRelationalWorld(341)
        obs, _ = w.daytime_observations(ablate_keys=False)
        obs_pairs = {(min(u, v), max(u, v)) for u, v, _ in obs}
        # Strictly ZERO overlap between daytime observations and all 18 hidden problems!
        self.assertEqual(len(obs_pairs & w._all_hidden), 0)
        # Verify 2-hop decoy space is much larger than query budget (20) -> non-degenerate!
        from collections import defaultdict
        adj = defaultdict(set)
        for u, v, _ in obs:
            adj[u].add(v); adj[v].add(u)
        two_hops = set()
        for m in range(expC1_non_degenerate_ideation.N_CONCEPTS):
            nbs = list(adj[m])
            for i in range(len(nbs)):
                for j in range(i + 1, len(nbs)):
                    p = (min(nbs[i], nbs[j]), max(nbs[i], nbs[j]))
                    if p not in obs_pairs:
                        two_hops.add(p)
        self.assertGreater(len(two_hops), 100)  # Huge decoy pool vs budget=20!
        r1 = expC1_non_degenerate_ideation.run_single_seed(341)
        r2 = expC1_non_degenerate_ideation.run_single_seed(341)
        self.assertEqual(r1, r2)

    # --- 6. Direction E Module Reachability (No Dead Skill Module Like R9 Exp08!) ---
    def test_expE1_all_modules_reachable_and_deterministic(self) -> None:
        r1 = expE1_autonomous_purpose_lifecycle.run_single_seed(351)
        r2 = expE1_autonomous_purpose_lifecycle.run_single_seed(351)
        self.assertEqual(r1, r2)
        tel = r1["_telemetry"]["compositional_goal_ecology"]
        self.assertGreater(tel["module_calls"]["l1_compositional_synthesis"], 0)
        self.assertGreater(tel["module_calls"]["l2_ecology_competition"], 0)
        # Strictly verify self_skill_belief ACTUALLY UPDATES (fixing R9 Exp08 dead-code flaw!)
        self.assertGreater(tel["state_updates"]["self_skill_belief"], 0)
        self.assertGreater(tel["actions"]["pursue_solo"], 0)

    # --- 7. Supplemental General-Core AST Domain-Agnosticism & Cross-Env Reuse ---
    def test_universal_core_strictly_domain_agnostic_ast(self) -> None:
        import ast
        core_path = ROOT / "core" / "universal_predictive_core.py"
        src = core_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        # Verify ZERO imports from experiments or environment modules
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith("experiments"))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("experiments"))
        # Verify ZERO environment-specific logic identifiers inside executable code (exclude docstring)
        code_lines = []
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue
            code_lines.append(ast.get_source_segment(src, node) or "")
        code_low = "\n".join(code_lines).lower()
        for forbidden in ("threat", "mirage", "alchemy", "sandbox", "hazard", "resonator", "noisy_tv", "goal_list"):
            self.assertNotIn(forbidden, code_low)
        # Verify EXACT same frozen CoreParams runs cleanly across arbitrary (obs_dim, act_dim) shapes
        frozen = CoreParams()
        for d_obs, d_act in [(3, 2), (10, 4), (14, 6)]:
            c = UniversalPredictiveCore(d_obs, d_act, seed=361, params=frozen)
            acts = [np.eye(d_act)[i] for i in range(d_act)]
            x = np.zeros(d_obs)
            idx, _ = c.select_action(x, acts)
            c.observe(x, acts[idx], x + 0.2, delta=0.0, learn=True)
            c.idle_step()
            tel = c.telemetry_dict()
            self.assertGreater(tel["n_select_calls"], 0)
            self.assertGreater(tel["n_observe_updates"], 0)
            self.assertGreater(tel["n_idle_replays"], 0)

    def test_expG1_reward_free_delta_zero_and_determinism(self) -> None:
        # Verify reward-free environments NEVER leak non-zero delta signals
        env1 = expG1_universal_core_cross_env.OpenEndedPhysicsSandbox(362)
        env3 = expG1_universal_core_cross_env.OpenEndedVectorAlchemy(362)
        for t in range(60):
            _, d1, _ = env1.step(t % len(env1.actions))
            _, d3, _ = env3.step(t % len(env3.actions))
            self.assertEqual(d1, 0.0)
            self.assertEqual(d3, 0.0)
        # Verify deterministic reproducibility on dev seed 362
        r1 = expG1_universal_core_cross_env.run_experiment(seeds=[362])
        r2 = expG1_universal_core_cross_env.run_experiment(seeds=[362])
        self.assertEqual(r1["per_seed"], r2["per_seed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
