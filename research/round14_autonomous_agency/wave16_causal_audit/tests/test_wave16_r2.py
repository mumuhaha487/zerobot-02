"""r2 test: run isolated original-step_tick script into temp output and check key invariants."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent


class TestR2OriginalStepTick(unittest.TestCase):
    def test_original_step_tick_isolated_script(self):
        tmp = Path(tempfile.mkdtemp(prefix="wave16_r2_test_", dir=ROOT))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        out = tmp / "r2.json"
        p = subprocess.run(
            [sys.executable, "-B", str(ROOT / "run_r2_original.py"), "--out", str(out)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        d = json.loads(out.read_text(encoding="utf-8"))
        s1 = d["scenario_1_natural_high"]
        self.assertEqual(s1["summary"]["called_ticks"][:3], [1, 9, 19])
        self.assertTrue(all(c["contains_material_1"] and c["contains_material_2"] for c in s1["summary"]["fake_calls"]))
        self.assertTrue(all(x["trigger_source"] == "predictive_surprisal_residual" for x in s1["ticks"] if x["fake_client_calls"]))
        pair = d["scenario_2_low_residual_artificial_thought_pair"]["pair"]
        self.assertEqual(pair["with_thought"]["called_ticks"], [2])
        self.assertEqual(pair["without_thought"]["called_ticks"], [])
        r = d["scenario_5_receipt_writeback_pair"]
        self.assertTrue(r["all_next_prompt_hash_sequences_identical"])
        self.assertFalse(r["any_receipt_enters_next_prompt"])
        self.assertTrue(r["workbench_new_per_call"])
        ft = d["scenario_6_first_token_snn_fixture"]
        self.assertTrue(ft["first_feedback"]["normal_vs_cut_digest_different"])
        self.assertTrue(ft["first_feedback"]["normal_vs_scrambled_digest_different"])
        self.assertEqual(ft["empty_self_data_direct_end"]["self_feedback_steps"], 0)


if __name__ == "__main__":
    unittest.main()
