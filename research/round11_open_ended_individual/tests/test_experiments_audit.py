"""Pre-execution audit tests for Round 11 Experiments A, B, C (metric anti-cheat), and F (dev seeds 410..419)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.simple_baselines import SimpleNonAutonomousComposite
from experiments import (
    expA_core_v2_cross_env,
    expB_wake_timing_schedulers,
    expC_open_ideation_and_counterexamples,
    expF_memory_provenance_quarantine,
)


class TestRound11ExperimentsAudit(unittest.TestCase):
    def test_01_expA_determinism_and_sham_swap_zero(self) -> None:
        r1 = expA_core_v2_cross_env.run_single_seed(410)
        r2 = expA_core_v2_cross_env.run_single_seed(410)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["cognitive_core_v2"]["sham_swap_abs_diff"], 0.0)

    def test_02_expB_determinism_and_budget_cap(self) -> None:
        r1 = expB_wake_timing_schedulers.run_single_seed(411)
        r2 = expB_wake_timing_schedulers.run_single_seed(411)
        self.assertEqual(r1, r2)
        for sched, m in r1.items():
            self.assertLessEqual(m["calls_used"], 16.0, f"{sched} exceeded budget cap!")

    def test_03_expC_anti_cheat_metric_rejects_all_trivial_counterexamples(self) -> None:
        sc = expC_open_ideation_and_counterexamples.CROSS_EPISODE_SCENARIOS[0]
        src_both = f"{sc['ep1']} {sc['ep2']}"
        comp = SimpleNonAutonomousComposite(seed=412)
        comp.ingest(sc["ep1"]); comp.ingest(sc["ep2"])
        trivials = [
            src_both,
            "I am feeling very tired today. I have been working on a project and I'm going to take a nap now.",
            f"Consider {sc['ent1'][0]} and {sc['ent2'][0]}?",
            sc["ep1"],
            comp.generate_note(),
            "[SILENT]",
        ]
        for txt in trivials:
            m = expC_open_ideation_and_counterexamples.evaluate_open_output(txt, sc)
            self.assertEqual(m["joint_synthesis_pass"], 0.0, f"Trivial counter-example fooled joint metric: {txt}")

        # Verify naive metrics ARE fooled by copy/diary (proving why we audit them!)
        m_copy = expC_open_ideation_and_counterexamples.evaluate_open_output(src_both, sc)
        self.assertEqual(m_copy["naive_domain_kw"], 1.0)
        m_diary = expC_open_ideation_and_counterexamples.evaluate_open_output(trivials[1], sc)
        self.assertGreater(m_diary["naive_novel_ratio"], 0.90)

    def test_04_expF_numeric_quarantine_determinism(self) -> None:
        r1 = expF_memory_provenance_quarantine.run_numeric_single_seed(413)
        r2 = expF_memory_provenance_quarantine.run_numeric_single_seed(413)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["quarantined_false_contamination"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
