"""CPU-only checks for input failures and the stateless action-logit adapter."""

import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import body_runner as b
import report


def neutral_action_rows():
    for key,r in b.inventory().items():
        kind = r["kind"]
        if kind == "appraisal" and (r["split"] != "holdout" or r["truth"] != 3):
            continue
        allowed = b.e.TWO if kind in ("social", "appraisal") else b.e.ALL
        yield dict(text_sha256=key,allowed=list(allowed),horizon=1 if kind == "clue" else 2,
                   logits=[0.]*len(allowed))


class AdapterChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = list(b.lines(b.CAPTURE/"4b"/"readings.jsonl"))
        cls.actions = list(neutral_action_rows())

    def test_historical_input_verification(self):
        for alter in ("duplicate", "missing", "nonfinite", "changed_truth","wrong_prediction"):
            rows = copy.deepcopy(self.raw)
            if alter == "duplicate":
                rows[-1] = rows[0]
            elif alter == "missing":
                rows.pop()
            elif alter == "nonfinite":
                rows[0]["five_logits"][0] = float("nan")
            elif alter == "changed_truth":
                rows[0]["truth"] = (rows[0]["truth"]+1)%5
            else:
                rows[0]["predicted"] = (rows[0]["predicted"]+1)%5
            with self.subTest(alter=alter), patch.object(b,"lines",return_value=rows), self.assertRaises(ValueError):
                b.predictions(None)

    def test_action_table_must_cover_locked_calls(self):
        self.assertEqual(len(self.actions),1740)
        for bad in (self.actions[1:],self.actions+[self.actions[0]]):
            with patch.object(b,"lines",return_value=bad), self.assertRaises(ValueError):
                b.Actions(None)

    def test_action_softmax(self):
        rows = copy.deepcopy(self.actions)
        row = next(row for row in rows if row["allowed"] == [0,1])
        row["logits"] = [0.,b.math.log(3)]
        with patch.object(b,"lines",return_value=rows):
            bridge = b.Actions(None)
        p = bridge.action_probs_at(b.inventory()[row["text_sha256"]]["text"],[0,1],2)
        self.assertAlmostEqual(p[0],.25)
        self.assertAlmostEqual(p[1],.75)
        self.assertEqual(p[2],0.)

    def test_static_reference_end_to_end(self):
        # Equal action logits are the exact Stage 1 uniform, no-body control.
        b.OUT.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=b.OUT) as temp, patch.object(b,"lines",return_value=self.actions):
            folder = Path(temp)
            analysis = b.run_one("stateless",b.Actions(None),folder)
            actual = b.load(folder/"primary.json")
            expected = b.load(b.STAGE1/"static.json")
            self.assertEqual(b.canonical(actual),b.canonical({k:expected[k] for k in actual}))
            self.assertEqual(b.canonical(b.load(folder/"pure_praise.json")),
                             b.canonical(b.load(b.CPU_SUP)["arms"]["static"]))
            self.assertEqual(analysis["independent_local_exact_blocks"],24)
            self.assertGreater(analysis["recorded_sampled_actions"],0)
            self.assertEqual(analysis["info"]["strict15"]["eligible_pairs"],0)

    def test_strict15_alone_controls_fourth_gate(self):
        oracle = b.load(b.OUT/"historical.json")["arms"]["oracle_dual"]
        strict = oracle["info"]["strict15"]
        self.assertEqual((strict["eligible_pairs"],strict["full_bilateral"],strict["appraisal_bilateral"]),
                         (24,24,24))
        self.assertEqual(report.gates(oracle),(True,True,True,True))
        for endpoint in ("full_bilateral","appraisal_bilateral"):
            for success in (19,20):
                with self.subTest(endpoint=endpoint,count=success), patch.dict(strict,{endpoint:success}):
                    self.assertEqual(report.gates(oracle)[3],success>=20)


if __name__ == "__main__":
    unittest.main()
