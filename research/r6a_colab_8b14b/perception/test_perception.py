"""Run locally: python -B -m unittest discover -s research/r6a_colab_8b14b/perception."""

from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import perception as p


class PerceptionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reqs, cls.refs, cls.protocol = p.design()

    def test_blind_census_and_original_prompt(self):
        reqs, refs = self.reqs, self.refs
        self.assertEqual(len(reqs), len({r['id'] for r in reqs}))
        self.assertEqual(len(reqs), 5298)
        self.assertEqual(p.file_sha(HERE / 'requests.jsonl'), self.protocol['requests_sha256'])
        self.assertEqual([json.loads(r) for r in (HERE / 'requests.jsonl').read_bytes().splitlines()], reqs)
        self.assertEqual(sum(refs[r['id']][0] == 'anchor' for r in reqs), 6)
        for req in reqs:
            self.assertEqual(set(req), {'id', 'task', 'budget', 'candidates', 'prompt'})
            role, item = refs[req['id']]
            if role == 'sense':
                exact = p.native._question('Which description matches the wording of the observation?',
                                           item['text'], p.native.SENSES)
                self.assertEqual(req['prompt'], exact)
                self.assertEqual(req['candidates'], list('ABCDE'))
            elif role == 'action':
                self.assertEqual(req['candidates'], list('ABC')[:len(item[1])])
                self.assertEqual(req['budget'], 0)

    def test_mode_specific_prior_no_truth_dependency(self):
        seen = {}
        for req in self.reqs:
            rid, b = req['id'], req['budget']
            role, meta = self.refs[rid]
            if role == 'anchor':
                offset = (0, 3, 6)[p.PLACEHOLDERS.index(meta)]
                vals = ([10, 0, 0, 0, 0] if not b else [0, 20, 0, 0, 0])
                vals = [v + offset for v in vals]
            else:
                vals = ([11, 3, 0, 0, 0] if not b else [3, 21, 0, 0, 0])[:len(req['candidates'])]
            seen[rid] = {'id': rid, 'logits': vals, 'wall_ms': 1.25, 'batch_size': 8}
        tables, acts, cal = p.derive(seen, self.refs, self.reqs)
        self.assertEqual(cal['bias'], {0: [13, 3, 3, 3, 3], 48: [3, 23, 3, 3, 3]})
        self.assertEqual([tables[k][0]['predicted'] for k in p.MODES], [0, 1, 1, 0])
        self.assertEqual(tables['p0'][0]['miss_wall_ns'], 1_250_000)
        self.assertEqual(len(set((a['text_sha256'], a['horizon'], tuple(a['allowed'])) for a in acts)), 1740)
        meta = {k: (v[0], {**v[1], 'truth': 100} if v[0] == 'sense' else v[1]) for k, v in self.refs.items()}
        varied, _, _ = p.derive(seen, meta, self.reqs)
        for mode in p.MODES:
            self.assertEqual([r['predicted'] for r in varied[mode]], [r['predicted'] for r in tables[mode]])

    def test_all_24_stateless_blocks_and_surgery_use_exported_action_questions(self):
        import experiment
        actions = {(key, tuple(allowed), horizon) for typ, meta in self.refs.values()
                   if typ == 'action' for key, allowed, horizon in [meta]}

        class Coverage:
            def action_probs_at(self, text, allowed, horizon):
                lookup = (p.items.hash_text(text), tuple(allowed), horizon)
                if lookup not in actions:
                    raise AssertionError(f'missing action query: {lookup}')
                # Exercise the optional paid clue route frequently without using any answer key.
                return (.1, .1, .8) if len(allowed) == 3 else (.5, .5, 0)

            def action_probs(self, text, allowed):
                return self.action_probs_at(text, allowed, 2)

            def reset(self):
                pass

        bridge = Coverage()
        primary = experiment.run_arm('stateless', bridge)
        self.assertEqual(len(primary['blocks']), 24)
        supplement = p.probe.measure('stateless', bridge, primary)
        self.assertEqual(len(supplement['blocks']), 24)
        self.assertEqual(supplement['n_primary_drift'], 0)

    def test_output_scope(self):
        self.assertEqual(p.writable_dir(HERE), HERE)
        with self.assertRaises(ValueError):
            p.writable_dir(p.R5B)

    def test_reject_incomplete_duplicate_unknown_and_invalid_raw_rows(self):
        req = self.reqs[0]
        row = {'id': req['id'], 'model': 'fixture', 'budget': req['budget'], 'batch_size': 8,
               'logits': [1.] * len(req['candidates']), 'wall_ms': 12}
        foreign = {**row, 'id': 'other-task'}
        with TemporaryDirectory(dir=HERE) as tmp:
            src = Path(tmp) / 'raw.jsonl'
            p.write_lines(src, [foreign, {**row, 'model': 'other-model'}, row])
            self.assertEqual(p.measured(src, 'fixture', [req]), {req['id']: row})
            for records in ([], [row, row], [{**row, 'id': 'r6p-unknown'}],
                            [{**row, 'logits': []}], [{**row, 'logits': [True]*len(row['logits'])}],
                            [{**row, 'wall_ms': -1}], [{**row, 'batch_size': 0}],
                            [{**row, 'budget': req['budget'] + 1}]):
                with self.subTest(rows=records):
                    p.write_lines(src, records)
                    with self.assertRaises(ValueError):
                        p.measured(src, 'fixture', [req])

    def test_r5b_4b_reference_logits_round_trip_and_legacy_reader(self):
        sys.path.insert(0, str(p.R5B / 'stage2_diagnostic'))
        from replay import read_rows
        old = p.R5B / 'stage2_diagnostic/results/gpu/20261203T083849124335Z'
        archived = {r['text_sha256']: r for r in read_rows(old, '4b')}
        local = []
        for req in self.reqs:
            role, meta = self.refs[req['id']]
            source = archived.get(meta['text_sha256']) if role == 'sense' else None
            logits = source['five_logits'] if source else [0.] * len(req['candidates'])
            local.append({'model': 'reference-fixture', 'id': req['id'], 'budget': req['budget'],
                          'logits': logits, 'wall_ms': source['miss_wall_ns'] / 1e6 if source else 0.,
                          'batch_size': 1})
        with TemporaryDirectory(dir=HERE) as tmp:
            raw, out = Path(tmp) / 'reference.jsonl', Path(tmp) / 'result'
            p.write_lines(raw, local)
            report = p.score(raw, 'reference-fixture', out)
            replay = read_rows(out, 'p0')
            self.assertEqual(len(replay), 1776)
            for row in replay:
                self.assertEqual({k: row[k] for k in archived[row['text_sha256']]}, archived[row['text_sha256']])
            result = report['conditions']['p0']['summary']
            self.assertEqual((result['holdout/primary']['n_correct'], result['holdout/primary']['n']), (666, 1248))
            self.assertEqual((result['holdout/clue']['both_correct'], result['holdout/clue']['pairs']), (20, 96))
            self.assertEqual(json.loads((out / 'p0/metrics.json').read_bytes()),
                             json.loads((old / '4b/metrics.json').read_bytes()))
            self.assertEqual(Counter(a['horizon'] for a in map(json.loads, (out/'actions.jsonl').read_bytes().splitlines())),
                             {1: 384, 2: 1356})


if __name__ == '__main__':
    unittest.main()
