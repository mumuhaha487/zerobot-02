"""r3 independent temp-output tests (no network/model/tool; no snapshot path hardcoded)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent


class TestR3(unittest.TestCase):
    def _run(self, script: str, args: list[str]) -> dict:
        tmp = Path(tempfile.mkdtemp(prefix="wave16_r3_test_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        out = tmp / "out.json"
        p = subprocess.run(
            [sys.executable, "-B", str(ROOT / script), "--out", str(out)] + args,
            cwd=str(ROOT), capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(out.read_text(encoding="utf-8"))

    def test_controls_gating_wiring_boundary_high_empty_parser(self):
        d = self._run("run_r3_controls.py", ["--skip-snapshot"])
        w = d["wiring_checks"]
        self.assertEqual([x["tick2"]["called"] for x in w["vector_only"]], [True, False, False])
        self.assertEqual([x["tick2"]["called"] for x in w["projection_only"]], [True, False, False])
        self.assertEqual([x["tick2"]["called"] for x in w["energy_only"]], [True, False])
        self.assertEqual([x["tick2"]["called"] for x in w["anchor_direction_same_vector_candidates"]], [True, False, False])
        b = d["recent_24_boundary"]["cases"]
        self.assertEqual(b["n_24"]["recalled"], ["ev_1"])
        self.assertEqual(b["n_24"]["mode"], "l18_two_axis_neural_recalled")
        self.assertEqual(b["n_25"]["mode"], "l18_below_entity_basin")
        self.assertEqual(b["n_25"]["recalled_count"], 0)
        h = d["high_residual_no_self_feedback"]
        self.assertEqual(h["called_ticks"], [1, 9, 19, 29, 39, 49, 59, 69, 79])
        self.assertTrue(h["all_calls_prompt_contains_m1_m2"])
        self.assertEqual(h["outcome_buckets"].get("model_empty_output"), 9)
        rows = {r["id"]: r for r in d["parser_18706_check"]["rows"]}
        self.assertEqual(d["parser_18706_check"]["summary"]["daemon_calls"], 6)
        self.assertFalse(rows["M03_standalone_delegate"]["daemon_is_tool_call"])
        self.assertTrue(rows["M05_code_fence"]["daemon_is_tool_call"])
        self.assertTrue(rows["M11_two_lines_then_marker"]["daemon_is_tool_call"])
        self.assertTrue(rows["M07_revoked"]["daemon_is_tool_call"])
        self.assertEqual(d["snapshot_accounting"]["status"], "not_tested")

    def test_snn_tamper_and_first_token_decoupling(self):
        d = self._run("run_r3_snn.py", [])
        self.assertTrue(d["baseline_run"]["audit"]["invariants_ok"])
        t = d["tamper_audit"]
        self.assertTrue(t["original_unchanged"]["invariants_ok"])
        tam = t["tamper_output_text_and_ids_same_length_old_digest"]
        self.assertTrue(tam["invariants_ok"])
        self.assertTrue(tam["output_ids_changed"] and tam["output_text_changed"] and tam["lengths_preserved"])
        self.assertFalse(tam["changed_output_detected_as_invariant_error"])
        pos = t["positive_digest_only_mismatch"]
        self.assertFalse(pos["invariants_ok"])
        self.assertTrue(pos["digest_mismatch_detected_as_invariant_error"])
        ft = d["first_token_decoupling"]
        self.assertTrue(ft["pair_result"]["first_token_differs"])
        self.assertTrue(ft["pair_result"]["output_ids_differ"])
        self.assertTrue(ft["pair_result"]["step1_hidden_exactly_identical"])
        self.assertTrue(ft["pair_result"]["snn_digest_after_step1_identical"])
        self.assertTrue(all(v is not None for v in d["real_backend_static"]["static_checks"].values()))


if __name__ == "__main__":
    unittest.main()
