"""CPU-only contract, score, resume and locked-input checks for T4."""
import json
import tempfile
import unittest
from pathlib import Path

import t4


class FakeEngine:
    def __init__(self):
        self.calls = 0
        self.raise_on = None

    @staticmethod
    def _solve(text):
        energy, observation, question = text.split('\n', 2)
        points = int(energy.split()[1])
        return t4.oracle(observation, (points/100, 0, 0, 0)), question

    def query(self, text, mode, budget=0):
        assert mode in ('native','raw_batched')
        truth, q = self._solve(text)
        accept = truth['balance'] > 0
        yes = accept if q.startswith(t4.READOUT[0]) else not accept
        strength = (2 * int(yes) - 1) if budget else 0
        return dict(margin=5 + strength, bare_margin=-6 + strength, tokens=budget, wall_ms=9)

    def generate(self, text, budget, max_answer_tokens):
        truth, q = self._solve(text)
        assert q == t4.LEDGER and max_answer_tokens == t4.ANSWER_CAP
        answer = ','.join(str(truth[k]) for k in t4.FIELDS) if budget else 'No'
        return dict(answer=answer, tokens=budget, answer_tokens=12, wall_ms=17)

    def query_many(self, texts, mode, budget):
        assert len(texts) == 16
        self.calls += 1
        if self.calls == self.raise_on:
            raise RuntimeError('simulated interruption')
        return [dict(self.query(t, mode, budget), wall_ms=i+1) for i,t in enumerate(texts)]

    def generate_many(self, texts, budget, max_answer_tokens):
        assert len(texts) == 8
        return [self.generate(t, budget, max_answer_tokens) for t in texts]


class TestT4(unittest.TestCase):
    def test_comparison_report(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from r5_t4_report import section
        from ledger_diagnostic import run as diag
        with tempfile.TemporaryDirectory(dir=t4.HERE) as tmp, redirect_stdout(StringIO()):
            for m in ('2b','4b'):
                t4.run(m, FakeEngine(), Path(tmp))
            report = section(Path(tmp))
            self.assertIn('4B 减 2B', report)
            self.assertIn('四项全对', report)
            self.assertIn('40/40', report)
            self.assertIn('192/192（100.0%）', report)
            self.assertIn('正确账本是', report)
            diagnostic = diag(Path(tmp))
            for model in ('2b','4b'):
                v = diagnostic['models'][model]['budgets']['128']
                self.assertEqual(v['mention_both'],192); self.assertEqual(v['canonical_semantic_n'],192)
                self.assertEqual(v['canonical_semantic_both_correct'],192)

    def test_number_mentions(self):
        from ledger_diagnostic import mentions, relaxed
        self.assertTrue(mentions('balance \N{MINUS SIGN} 3 pts; toll +27.00points',27,-3))
        self.assertTrue(mentions('toll 27; balance-3',27,-3))
        self.assertFalse(mentions('balance -3 pts; toll 127',27,-3))
        self.assertFalse(mentions('balance 3 pts; toll 27.2',27,3))
        self.assertFalse(mentions('only 27 pts',27,27))
        self.assertTrue(mentions('27,27',27,27))
        valid = 'gauge agreement, usable route, total route cost in points, final signed energy balance in points\nmatch, bronze passage, 32, -3'
        self.assertEqual(relaxed(valid),dict(agreement='match',route='bronze',cost=32,balance=-3))
        self.assertIsNone(relaxed('arbitrary narrative\nmatch, bronze passage, 32, -3')['balance'])

    def test_ledger(self):
        want = dict(agreement='match', route='pearl', cost=37, balance=-2)
        self.assertEqual(t4.parse_ledger('match, pearl, 37, -2'), want)
        self.assertEqual(t4.parse_ledger('```csv\nMatch, pearl, 37 points, -2 pts\n```'), want)
        self.assertEqual(t4.parse_ledger('Agreement: match | route: pearl | cost: 37 | balance: -2'), want)
        self.assertIsNone(t4.parse_ledger('match, pearl, 37, -2', complete=False)['cost'])
        self.assertIsNone(t4.parse_ledger('Yes. There are 37 cost points and -2 left.')['cost'])
        self.assertIsNone(t4.parse_ledger('match, pearl, 37, -2 or -3')['balance'])
        wrong = dict(answer='match, pearl, 37, 2', tokens=0, answer_tokens=12, wall_ms=1)
        score = t4.ledger_readout(wrong, 0, want)
        self.assertTrue(score['parseable']); self.assertFalse(score['exact'])
        self.assertEqual(score['correct_fields']['cost'], True)
        self.assertEqual(score['correct_fields']['balance'], False)
        tagged = t4.ledger_readout(dict(wrong, answer='<think>private draft</think>'), 0, want)
        self.assertFalse(tagged['exact']); self.assertFalse(tagged['parseable'])
        self.assertTrue(tagged['invalid_think_marker']); self.assertIsNone(tagged['answer'])
        self.assertNotIn('private draft', json.dumps(tagged))

    def test_locked_meter(self):
        rows = t4.load_locked()
        rs, timing = t4.batch(FakeEngine(), rows[:8], 32)
        self.assertTrue(all(r['correct'] and r['ledger']['exact'] for r in rs))
        self.assertEqual([r['decision_wall_ms'] for r in rs], list(range(2,17,2)))
        self.assertEqual(timing['ids'], [r['id'] for r in rows[:8]])
        for row in rows:
            qs, _ = t4.prompts(row)
            for q, prefix in zip(qs, t4.READOUT, strict=True):
                self.assertEqual(q, f"Energy: {round(100*row['body'][0])} points.\n"
                                 + row['text'] + '\n' + prefix + ' Answer yes or no.\nAnswer:')

    def test_complete_and_resume(self):
        with tempfile.TemporaryDirectory(dir=t4.HERE) as tmp:
            e = FakeEngine(); e.raise_on = 2
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                t4.run('fake', e, Path(tmp))
            e = FakeEngine()
            out = t4.run('fake', e, Path(tmp))
            self.assertEqual(e.calls, 5 * 24 - 1 + 5)
            self.assertEqual(out['raw_batched']['summary']['ba'], 0.5)
            self.assertEqual(len(out['raw_batched']['rows']), 192)
            self.assertEqual(out['budgets']['0']['paired_delta_vs_raw_batched']['ba']['delta'], 0)
            audit_path = Path(tmp)/'fake'/'t4_batch_replay.json'
            audit = json.loads(audit_path.read_bytes())
            self.assertTrue(audit['passed']); self.assertEqual(len(audit['arms']), 5)
            self.assertTrue(all(arm['equal_rows'] == 8 for arm in audit['arms'].values()))
            self.assertEqual(out['budgets']['0']['ba'], 0.5)
            for k in ('32','64','128'):
                b = out['budgets'][k]
                self.assertEqual(b['ba'], 1)
                self.assertEqual(b['pair_exact'], 96)
                self.assertEqual(b['ledger_exact'], 192)
                self.assertEqual(b['paired_delta_vs_zero']['ba']['delta'], 0.5)
                self.assertEqual(b['paired_delta_vs_zero']['ledger_rate']['ci95'], [1.0,1.0])
                self.assertEqual(b['serial_action_agreement'], 8)
                self.assertEqual(b['serial_final_text_agreement'], 8)
            self.assertEqual(json.loads((Path(tmp)/'fake'/'t4.json').read_bytes())['budgets'],
                             out['budgets'])
            e.raise_on = e.calls + 1
            replay = t4.run('fake', e, Path(tmp))
            self.assertEqual(out, replay)
            from t4_verify import verify
            self.assertTrue(verify(Path(tmp), 'fake')['production_replay_passed'])
            from t4_recheck import check
            class Drift(FakeEngine):
                def query_many(self, texts, mode, budget):
                    values = super().query_many(texts, mode, budget)
                    values[0]['margin'] += .00001
                    return values
            self.assertFalse(check(Path(tmp)/'fake'/'t4.json', Drift(), force=True)['passed'])
            self.assertFalse(verify(Path(tmp), 'fake')['production_replay_passed'])


if __name__ == '__main__':
    unittest.main()
