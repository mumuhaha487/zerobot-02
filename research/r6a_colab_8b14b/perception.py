"""Export blind R5B questions; score returned logits and build local replay tables."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import sys


HERE = Path(__file__).resolve().parent
R5B = HERE.parent / 'r5b_unified_organism'
sys.dont_write_bytecode = True
sys.path.insert(0, str(R5B))
from lock_protocol import verify_lock
import run_stage2_gpu as native
from stage2_diagnostic import items
from supplement import probe


THINK = 48
PLACEHOLDERS = ('N/A', '...', '[omitted]')
MODES = {'p0': (0, False), 'p1_cal': (0, True),
         'p1_think': (THINK, False), 'p1_think_cal': (THINK, True)}
DEFAULT = HERE / 'perception'
PREFIX = 'r6p-'
ITEMS_SHA = 'b917d51cc6fc2dedc74f3462fce8e23dbe9d5aec780689d253ba47938e0bf1c7'


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def file_sha(path):
    return native.digest(path)


def writable_dir(path):
    path = Path(path).resolve()
    if HERE not in path.parents:
        raise ValueError('output must be a subdirectory of the R6A track')
    return path


def write_lines(path, rows):
    with path.open('wb') as out:
        for row in rows:
            out.write(encode(row) + b'\n')


def write_json(path, value):
    with path.open('w', encoding='utf-8', newline='\n') as out:
        json.dump(value, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write('\n')


def request(task, question, budget, n):
    body = {'task': task, 'prompt': question, 'budget': budget,
            'candidates': list(native.LETTERS[:n])}
    return {'id': PREFIX + sha256(encode(body)).hexdigest(), **body}


class PromptOnly(native.FrozenBridge):
    """Capture the locked bridge's question immediately before native tokenization."""

    def __init__(self):
        super().__init__(None)

    def _read(self, question, n):
        self.captured = (question, n)
        return [0.] * n

    def sense(self, text):
        self.encode(text)
        return self.captured

    def action(self, text, allowed, horizon):
        self.action_probs_at(text, allowed, horizon)
        return self.captured


def design():
    lock = verify_lock()
    supplement_lock = probe.seal()
    if file_sha(R5B / 'stage2_diagnostic/items.py') != ITEMS_SHA:
        raise ValueError('R5B diagnostic inventory differs from the original capture')
    inventory = items.inventory()
    primary = [r for r in inventory if r['kind'] != 'appraisal']
    forms = {kind: {probe.texts(b)[kind] for b in range(24)} for kind in probe.FORMS}
    if not (len(inventory) == 1776 and len({r['text'] for r in inventory}) == 1776
            and len(primary) == 1728 and len(forms['appraisal']) == 12
            and len(forms['full']) == 24 and set.union(*forms.values()) <= {r['text'] for r in inventory}):
        raise ValueError('unexpected R5B census or missing supplement keys')

    bridge = PromptOnly()
    requests, references = [], {}

    def add(task, question, n, budget, local):
        req = request(task, question, budget, n)
        if req['id'] in references:
            raise ValueError('duplicate request')
        requests.append(req)
        references[req['id']] = local

    for text in PLACEHOLDERS:
        if any(r['text'] == text for r in inventory):
            raise ValueError('content-free anchor overlaps the test corpus')
        q, n = bridge.sense(text)
        for budget in (0, THINK):
            add('perception', q, n, budget, ('anchor', text))
    for row in inventory:
        text = row['text']
        q, n = bridge.sense(text)
        for budget in (0, THINK):
            add('perception', q, n, budget, ('sense', row))
        kind = row['kind']
        if kind == 'appraisal' and text not in forms['appraisal']:
            continue
        allowed = (0, 1) if kind in ('appraisal', 'social') else (0, 1, 2)
        horizon = 1 if kind == 'clue' else 2
        q, n = bridge.action(text, allowed, horizon)
        add('action', q, n, 0, ('action', (row['text_sha256'], list(allowed), horizon)))

    requests.sort(key=lambda r: r['id'])
    counts = Counter((r['task'], r['budget']) for r in requests)
    if dict(counts) != {('action', 0): 1740, ('perception', 0): 1779, ('perception', THINK): 1779}:
        raise ValueError(f'unexpected question census: {counts}')
    protocol = {
        'schema': 1, 'r5b_lock': lock, 'supplement_lock': supplement_lock['manifest_sha256'],
        'diagnostic_census_source_sha256': ITEMS_SHA,
        'corpus': {'sense': 1776, 'primary': 1728, 'appraisal': 48,
                   'supplement_unique_full': 24, 'supplement_unique_praise': 12},
        'anchors': list(PLACEHOLDERS), 'calibration': 'subtract within-budget per-letter arithmetic mean of three anchor raw logits',
        'decision': 'argmax over unspaced single-token A-E, first maximum on ties',
        'prompt': 'R5B FrozenBridge.encode or action_probs_at unchanged; one user message, no system or past context',
        'template': 'explicit Qwen markers; no-think opens with two newlines, short-think with one; close with </think> and two newlines',
        'short_think': {'budget': THINK, 'decoder': 'greedy all vocabulary',
                        'early_stop_excluded': ['</think>', '<|im_start|>', '<|im_end|>']},
        'conditions': {key: {'budget': b, 'calibrated': c} for key, (b, c) in MODES.items()},
        'action_control': 'shared native-no-think direct action logits, same locked stateless policy for all conditions of a model',
        'requests_per_model': len(requests),
        'by_task_budget': {f'{t}/{b}': v for (t, b), v in sorted(counts.items())},
        'requests_sha256': sha256(b''.join(encode(r) + b'\n' for r in requests)).hexdigest(),
    }
    return requests, references, protocol


def prepare(out):
    out = writable_dir(out)
    reqs, _, protocol = design()
    out.mkdir(parents=True, exist_ok=True)
    write_lines(out / 'requests.jsonl', reqs)
    write_json(out / 'protocol.json', protocol)
    return protocol


def numeric(v):
    return type(v) in (int, float) and math.isfinite(v)


def measured(source, model, requests):
    expected = {r['id']: r for r in requests}
    seen = {}
    with source.open(encoding='utf-8') as inp:
        for ln, line in enumerate(inp, 1):
            row = json.loads(line)
            rid = row['id']
            if row['model'] != model or not rid.startswith(PREFIX):
                continue
            if rid in seen or rid not in expected:
                raise ValueError(f'line {ln}: unknown or duplicated perception/action ID: {rid}')
            req = expected[rid]
            logits = row['logits']
            if (not isinstance(logits, list) or len(logits) != len(req['candidates'])
                    or not all(numeric(v) for v in logits) or type(row['budget']) != int
                    or row['budget'] != req['budget'] or not numeric(row['wall_ms'])
                    or row['wall_ms'] < 0 or type(row['batch_size']) != int or row['batch_size'] < 1):
                raise ValueError(f'line {ln}: invalid logits, budget or timing: {rid}')
            seen[rid] = row
    if seen.keys() != expected.keys():
        missing = sorted(expected.keys() - seen.keys())
        raise ValueError(f'{model}: missing {len(missing)} of {len(expected)} rows (e.g. {missing[:2]})')
    return seen


def derive(seen, refs, requests):
    anchors = {0: {}, THINK: {}}
    senses = {0: [], THINK: []}
    actions = []
    for req in requests:
        rid, b = req['id'], req['budget']
        row, (role, meta) = seen[rid], refs[rid]
        if role == 'anchor':
            anchors[b][meta] = row['logits']
        elif role == 'action':
            key, allowed, horizon = meta
            actions.append(dict(id=rid, text_sha256=key, allowed=allowed, horizon=horizon,
                                logits=row['logits']))
        else:
            senses[b].append((meta, row))
    bias = {b: [statistics.mean(a[s][i] for s in PLACEHOLDERS) for i in range(5)]
            for b, a in anchors.items()}
    tables = {}
    for mode, (budget, calibrated) in MODES.items():
        rows = []
        for item, raw in sorted(senses[budget], key=lambda t: t[0]['text_sha256']):
            scores = ([v - offset for v, offset in zip(raw['logits'], bias[budget], strict=True)]
                      if calibrated else list(raw['logits']))
            rows.append(dict(**item, id=raw['id'], predicted=max(range(5), key=scores.__getitem__),
                             five_logits=scores, miss_wall_ns=round(1e6 * raw['wall_ms']),
                             batch_size=raw['batch_size']))
        tables[mode] = rows
    return tables, actions, {'anchors': anchors, 'bias': bias}


def score(source, model, out, protocol_file=DEFAULT / 'protocol.json'):
    out = writable_dir(out)
    reqs, refs, protocol = design()
    if protocol != json.loads(protocol_file.read_bytes()):
        raise ValueError('blind request set or registered protocol changed after preparation')
    seen = measured(source, model, reqs)
    tables, actions, calibration = derive(seen, refs, reqs)
    out.mkdir(parents=True, exist_ok=False)
    write_lines(out / 'actions.jsonl', actions)
    report = {'model': model, 'protocol_sha256': file_sha(protocol_file),
              'source_sha256': file_sha(source), 'requests_sha256': protocol['requests_sha256'],
              'n_model_requests': len(seen), 'calibration': calibration, 'conditions': {},
              'actions_sha256': file_sha(out / 'actions.jsonl'),
              'timing': 'miss_wall_ns is converted from the remote wall_ms; see runner for batch timing convention'}
    for mode, rows in tables.items():
        folder = out / mode
        folder.mkdir()
        write_lines(folder / 'readings.jsonl', rows)
        metrics = items.metrics(rows)
        write_json(folder / 'metrics.json', metrics)
        short = {}
        for key in ('holdout/primary', 'holdout/scene', 'holdout/clue', 'holdout/free', 'holdout/social', 'holdout/appraisal'):
            short[key] = {k: metrics[key][k] for k in ('n', 'n_correct', 'accuracy', 'pairs', 'both_correct', 'both_correct_rate')}
        report['conditions'][mode] = {'readings_sha256': file_sha(folder / 'readings.jsonl'),
                                      'metrics_sha256': file_sha(folder / 'metrics.json'), 'summary': short}
    write_json(out / 'perception_summary.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='job', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--output', type=Path, default=DEFAULT)
    scoring = sub.add_parser('score')
    scoring.add_argument('--input', type=Path, required=True, help='raw runner JSONL')
    scoring.add_argument('--model', required=True, help='exact model key on raw lines')
    scoring.add_argument('--protocol', type=Path, default=DEFAULT / 'protocol.json')
    scoring.add_argument('--output', type=Path, required=True, help='new result directory for one model')
    args = p.parse_args()
    if args.job == 'prepare':
        r = prepare(args.output)
        print(r['requests_per_model'], r['requests_sha256'])
    else:
        result = score(args.input, args.model, args.output, args.protocol)
        print(result['model'], result['n_model_requests'], args.output)


if __name__ == '__main__':
    main()
