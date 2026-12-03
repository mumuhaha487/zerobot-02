"""Local scorer regression tests. Synthetic rows are kept in memory, never saved as runs."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cognitive as c


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.manifest = c.sealed_inputs()
        cls.req = c.requests(cls.data)

    def test_blind_requests(self):
        allowed = {"id", "prompt", "task", "kind", "budget", "max_answer_tokens"}
        self.assertTrue(all(set(r) == allowed for r in self.req))
        self.assertEqual(len({r["id"] for r in self.req}), 2496)
        self.assertTrue(all("<think>" not in r["prompt"] and r["id"].startswith("cg-") for r in self.req))
        self.assertTrue(all(r["prompt"].endswith(" Answer yes or no.\nAnswer:")
                            for r in self.req if r["kind"] == "decision"))
        self.assertEqual(sum(r["max_answer_tokens"] == 48 for r in self.req), 576)

    def test_fixed_decision_and_ledger_denominators(self):
        lookup = {r["id"]: r for r in self.req}
        results = {}
        for task, rows in self.data.items():
            for src in rows:
                for b in c.BUDGETS[task]:
                    for ch in c.CHANNELS[task]:
                        k = c.request_id(src["id"], b, ch)
                        vals = {"id": k, "task": task, "budget": b, "model": "test fixture",
                                "tokens": b, "closed_early": bool(b), "wall_ms": 10, "batch_size": 2,
                                "batch_id": k, "peak_allocated_bytes": 12345}
                        if ch != "ledger":
                            is_yes = bool(src["label"]) == (ch == "accept")
                            v = 1 if is_yes else -1
                            vals.update(margin=v, bare_margin=-v, logits=[v, 0, -v, 0])
                        else:
                            obs = c.t4.oracle(src["text"], src["body"])
                            vals["answer"] = ", ".join(str(obs[f]) for f in c.t4.FIELDS)
                            vals["answer_tokens"] = 48 if b else 8
                        results[k] = c.endpoint(lookup[k], vals)
        summary = c.task_summary(c.calculate(self.data, results))
        self.assertEqual(summary["T2"]["0"]["pair_exact"], 64)
        self.assertEqual(summary["T2"]["0"]["bare_ba"], 0)
        self.assertEqual(summary["T4"]["0"]["ledger_exact"], 192)
        self.assertEqual(summary["T4"]["128"]["ledger_exact"], 0)
        self.assertEqual(summary["T4"]["128"]["paired_delta_vs_zero"]["ledger_rate"]["ci95"], [-1.0, -1.0])
        self.assertEqual(summary["T4"]["0"]["per_item_amortized_gpu_batch_wall_ms"]["p50"], 15.0)
        self.assertEqual(summary["T2"]["0"]["per_item_amortized_gpu_batch_wall_ms"]["p50"], 10.0)
        self.assertEqual(summary["T2"]["96"]["decision_at_think_cap"], 256)
        self.assertEqual(summary["T2"]["96"]["decision_natural_close"], 256)
        self.assertEqual(summary["T2"]["96"]["decision_forced_at_cap"], 0)

    def test_scores_require_full_coverage_and_unique_ids(self):
        req = self.req[:1]
        row = {"model": "Qwen/Qwen3-8B", "id": req[0]["id"], "task": "T2", "budget": 0,
               "tokens": 0, "wall_ms": 1, "margin": 1.0, "bare_margin": 1.0}
        for payload, msg in [("", "missing"), ((json.dumps(row)+"\n")*2, "Duplicate")]:
            with patch.object(Path, "open", return_value=io.StringIO(payload)):
                with self.assertRaisesRegex(ValueError, msg):
                    c.load_responses([Path("unused")], row["model"], req)
        with self.assertRaisesRegex(ValueError, "margins disagree"):
            c.endpoint(req[0], row | {"logits": [1, 2, 3, 4]})

    def test_redacted_final_and_historical_ci(self):
        obs = {"agreement": "match", "route": "pearl", "cost": 4, "balance": 8}
        redacted = c.t4.ledger_readout({"answer": "<think>match, pearl, 4, 8", "answer_tokens": 9,
                                       "tokens": 0, "wall_ms": 7}, 0, obs)
        self.assertFalse(redacted["parseable"])
        self.assertIsNone(redacted["answer"])
        r = c.historical_r5("4b", self.data, self.manifest)["tasks"]
        self.assertEqual(r["T4"]["0"]["ledger_exact"], 2)
        self.assertEqual(r["T4"]["128"]["ledger_exact"], 0)
        self.assertEqual(r["T2"]["96"]["families"]["negation"]["pair_exact"], 0)


if __name__ == "__main__":
    unittest.main()
