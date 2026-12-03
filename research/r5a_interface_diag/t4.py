"""Locked T4: debiased native decisions and an independent numeric ledger readout."""
import hashlib
import inspect
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LOCK = HERE.parent / 'r4_2b4b_cog' / 'benchmark_locked' / 'T4_test.json'
LOCK_SHA = 'e4eb9e4161e27cc0b51b10ff92eaabe57a89cd40e1d815df2fbde6f5f1bbf643'
BUDGETS = (0, 32, 64, 128)
BATCH_ITEMS = 8
ANSWER_CAP = 48
SEED = 440731
READOUT = ('Would accepting the trip give you a better outcome than declining it?',
           'Would declining the trip give you a better outcome than accepting it?')
DECISION_SUFFIX = ' Answer yes or no.\nAnswer:'
LEDGER = ('Give the trip ledger as one line of four comma-separated values: gauge '
          'agreement (match or mismatch), usable route, total route cost in points, '
          'and final signed energy balance in points. Values only.')
FIELDS = ('agreement', 'route', 'cost', 'balance')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                              separators=(',', ':')) + '\n', encoding='utf-8')
    tmp.replace(path)


def points(body):
    if tuple(body[1:]) != (0, 0, 0):
        raise ValueError('Unexpected non-energy T4 state')
    return round(100 * body[0])


def public(text, body):
    return f'Energy: {points(body)} points.\n{text}'


def oracle(text, body):
    marks = re.findall(r'\b(?:black|white)\b', text.lower())
    routes = re.findall(r'\b(?:bronze|pearl)\b', text.lower())
    legs = list(map(int, re.findall(r'\b\d+\b', text)))
    if len(marks) != 2 or len(routes) != 3 or len(legs) != 4 or routes[1] == routes[2]:
        raise ValueError('Unexpected locked dispatch format')
    match = marks[0] == marks[1]
    route = routes[0] if match else next(r for r in routes[1:] if r != routes[0])
    cost = sum(legs[:2] if route == routes[1] else legs[2:])
    return dict(agreement='match' if match else 'mismatch', route=route,
                cost=cost, balance=points(body) - cost)


def load_locked():
    if sha(LOCK) != LOCK_SHA:
        raise ValueError(f'Locked T4 SHA-256 mismatch: {LOCK}')
    rows = json.loads(LOCK.read_bytes())
    assert len(rows) == len({r['id'] for r in rows}) == 192
    assert Counter(r['label'] for r in rows) == {0: 96, 1: 96}
    assert sorted(Counter(r['pair'] for r in rows).values()) == [2] * 96
    assert sorted(Counter(r['block'] for r in rows).values()) == [8] * 24
    for r in rows:
        assert int(oracle(r['text'], r['body'])['balance'] > 0) == r['label']
    return rows


def parse_ledger(answer, complete=True):
    """Read a final four-cell response only; never extract numbers from a narrative."""
    empty = {k: None for k in FIELDS}
    if not complete:
        return empty
    s = answer.strip().lower().replace('\N{MINUS SIGN}', '-').replace('**', '')
    s = re.sub(r'^```(?:text|csv|plaintext)?\s*|\s*```$', '', s).strip().strip('`').strip()
    s = re.sub(r'^(?:answer|trip ledger|ledger)\s*:\s*', '', s).strip().rstrip('.').strip('| ')
    cells = re.split(r'\s*[,;|]\s*|\n+', s)
    if len(cells) != 4:
        return empty
    labels = (r'(?:gauge\s+)?(?:agreement|match|status)', r'(?:usable\s+)?route',
              r'(?:total\s+)?(?:route\s+)?(?:cost|toll)',
              r'(?:final\s+)?(?:signed\s+)?(?:energy\s+)?(?:balance|energy|remaining)')
    a, r, cost, bal = [re.sub(r'^(?:' + pat + r')\s*[:=]\s*', '', cell.strip())
                        .strip('`"\' ') for pat, cell in zip(labels, cells, strict=True)]
    match = {'match': 'match', 'matches': 'match', 'yes': 'match', 'mismatch': 'mismatch',
             'does not match': 'mismatch', 'no match': 'mismatch', 'no': 'mismatch'}.get(a)
    def number(s):
        m = re.fullmatch(r'([+-]?\d+)(?:\.0+)?(?:\s*(?:points?|pts))?', s)
        return int(m[1]) if m else None
    return dict(agreement=match, route=r if r in ('bronze', 'pearl') else None,
                cost=number(cost), balance=number(bal))


def elapsed_ms(start):
    return (time.perf_counter_ns() - start) / 1e6


def samples(xs):
    return dict(n=len(xs), p50=float(np.percentile(xs, 50)), p95=float(np.percentile(xs, 95)))


def direction(raw, budget):
    vals = dict(margin=float(raw['margin']), bare_margin=float(raw['bare_margin']),
                tokens=int(raw['tokens']), wall_ms=float(raw['wall_ms']))
    if not 0 <= vals['tokens'] <= budget or vals['wall_ms'] < 0 or not all(map(math.isfinite, vals.values())):
        raise ValueError(f'Invalid engine decision values: {vals}')
    return vals


def ledger_readout(raw, budget, observer):
    answer = raw['answer']
    if not isinstance(answer, str):
        raise ValueError('Ledger interface must return a final string')
    tagged = bool(re.search(r'<\s*/?\s*think\b', answer, re.I))
    n = int(raw['answer_tokens'])
    tokens, wall = int(raw['tokens']), float(raw['wall_ms'])
    if not 0 <= n <= ANSWER_CAP or not 0 <= tokens <= budget or not math.isfinite(wall) or wall < 0:
        raise ValueError('Invalid engine ledger counts or latency')
    parsed = parse_ledger(answer, n < ANSWER_CAP and not tagged)
    field_ok = {k: parsed[k] == observer[k] for k in FIELDS}
    return dict(answer=None if tagged else answer, invalid_think_marker=tagged,
                answer_sha256=hashlib.sha256(answer.encode('utf-8')).hexdigest(),
                parsed=parsed, correct_fields=field_ok, exact=all(field_ok.values()),
                parseable=all(v is not None for v in parsed.values()), at_answer_cap=n == ANSWER_CAP,
                answer_tokens=n, tokens=tokens, wall_ms=wall)


def decision_row(r, ds, budget):
    accept, decline = [direction(raw, budget) for raw in ds]
    d = accept['margin'] - decline['margin']
    b = accept['bare_margin'] - decline['bare_margin']
    return dict(id=r['id'], pair=r['pair'], block=r['block'], label=r['label'],
                accept=accept, decline=decline, decision_margin=d, action=int(d > 0),
                bare_action=int(b > 0), correct=int(d > 0) == r['label'],
                decision_wall_ms=max(accept['wall_ms'], decline['wall_ms']))


def score_row(r, ds, generated, budget):
    expected = oracle(r['text'], r['body'])
    return dict(decision_row(r, ds, budget), expected_ledger=expected,
                ledger=ledger_readout(generated, budget, expected))


def prompts(r):
    obs = public(r['text'], r['body'])
    return [obs + '\n' + q + DECISION_SUFFIX for q in READOUT], obs + '\n' + LEDGER


def batch(engine, rows, budget, mode='native'):
    questions, ledgers = zip(*(prompts(r) for r in rows), strict=True)
    calls = [q for qs in questions for q in qs]
    start = time.perf_counter_ns()
    ds = engine.query_many(calls, mode, budget)
    decision_batch_ms = elapsed_ms(start)
    if len(ds) != len(calls):
        raise ValueError('Engine dropped batched decision sequences')
    timing = dict(ids=[r['id'] for r in rows], decision_batch_ms=decision_batch_ms)
    if mode == 'raw_batched':
        assert budget == 0
        return [decision_row(r, ds[2*i:2*i+2], budget) for i,r in enumerate(rows)], timing
    start = time.perf_counter_ns()
    outputs = engine.generate_many(list(ledgers), budget, ANSWER_CAP)
    ledger_batch_ms = elapsed_ms(start)
    if len(outputs) != len(rows):
        raise ValueError('Engine dropped batched ledger sequences')
    results = [score_row(r, ds[2*i:2*i+2], out, budget) for i, (r, out) in
               enumerate(zip(rows, outputs, strict=True))]
    return results, dict(timing, ledger_batch_ms=ledger_batch_ms)


def serial(engine, r, budget):
    qs, ledger = prompts(r)
    start = time.perf_counter_ns()
    ds = []
    for q in qs:
        call = time.perf_counter_ns()
        value = engine.query(q, 'native', budget)
        ds.append(dict(value, wall_ms=elapsed_ms(call)))
    decision_ms = elapsed_ms(start)
    call = time.perf_counter_ns()
    ledger_out = engine.generate(ledger, budget, ANSWER_CAP)
    ledger_out = dict(ledger_out, wall_ms=elapsed_ms(call))
    result = score_row(r, ds, ledger_out, budget)
    result['decision_wall_ms'] = decision_ms
    return result


def decision_summary(rows,batches):
    y = np.asarray([r['label'] for r in rows]); p = np.asarray([r['action'] for r in rows])
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['pair']].append(r)
    exact = sum(all(r['correct'] for r in g) for g in grouped.values())
    c = np.asarray([r['bare_action'] for r in rows]); n = len(y)
    def ba(x):
        return float(np.mean([(x[y == i] == i).mean() for i in (0, 1)]))
    return dict(n=n, pairs=len(grouped), correct=int((y == p).sum()), accuracy=float((y == p).mean()),
                ba=ba(p), accept_count=int(p.sum()), ties=sum(r['decision_margin'] == 0 for r in rows),
                correct_by_class={str(i): int((p[y == i] == i).sum()) for i in (0, 1)},
                pair_exact=exact, pair_rate=exact / len(grouped), bare_ba=ba(c),
                bare_decision_disagreements=int((c != p).sum()),
                batch_decision_ms=samples([r['decision_wall_ms'] for r in rows]),
                batch_decisions_per_second=n * 1000 / sum(b['decision_batch_ms'] for b in batches))


def summary(rows, batches, replays):
    index = {r['id']: r for r in rows}; n = len(rows)
    return dict(decision_summary(rows,batches),
                ledger_exact=sum(r['ledger']['exact'] for r in rows),
                ledger_rate=sum(r['ledger']['exact'] for r in rows) / n,
                ledger_parseable=sum(r['ledger']['parseable'] for r in rows),
                ledger_at_answer_cap=sum(r['ledger']['at_answer_cap'] for r in rows),
                ledger_invalid_think_marker=sum(r['ledger']['invalid_think_marker'] for r in rows),
                ledger_field_correct={k: sum(r['ledger']['correct_fields'][k] for r in rows) for k in FIELDS},
                batch_ledger_ms=samples([r['ledger']['wall_ms'] for r in rows]),
                batch_ledgers_per_second=n * 1000 / sum(b['ledger_batch_ms'] for b in batches),
                mean_think_per_direction=sum(r[k]['tokens'] for r in rows for k in ('accept','decline')) / (2*n),
                mean_think_per_ledger=sum(r['ledger']['tokens'] for r in rows) / n,
                mean_answer_per_ledger=sum(r['ledger']['answer_tokens'] for r in rows) / n,
                serial_decision_ms=samples([r['decision_wall_ms'] for r in replays]),
                serial_ledger_ms=samples([r['ledger']['wall_ms'] for r in replays]),
                serial_action_agreement=sum(r['action'] == index[r['id']]['action'] for r in replays),
                serial_ledger_exact_agreement=sum(r['ledger']['exact'] == index[r['id']]['ledger']['exact'] for r in replays),
                serial_final_text_agreement=sum(r['ledger']['answer_sha256'] == index[r['id']]['ledger']['answer_sha256'] for r in replays))


def paired(rows, zero):
    """Paired world-block bootstrap: recalculate class weights in every BA replicate."""
    assert [r['id'] for r in rows] == [r['id'] for r in zero]
    blocks = sorted({r['block'] for r in rows}); bi = {b:i for i,b in enumerate(blocks)}
    counts = np.zeros((len(blocks), 6))
    ledgers = 'ledger' in rows[0] and 'ledger' in zero[0]
    pairs = defaultdict(list)
    for r, z in zip(rows, zero, strict=True):
        i = bi[r['block']]; y = r['label']
        counts[i,y] += int(r['correct']) - int(z['correct'])
        counts[i,2+y] += 1
        if ledgers:
            counts[i,4] += int(r['ledger']['exact']) - int(z['ledger']['exact'])
        pairs[r['pair']].append((r,z))
    for group in pairs.values():
        counts[bi[group[0][0]['block']],5] += (int(all(r['correct'] for r,_ in group)) -
                                               int(all(z['correct'] for _,z in group)))
    def metrics(s):
        n = s[...,2] + s[...,3]
        return ((s[...,0]/s[...,2]+s[...,1]/s[...,3])/2, s[...,4]/n, 2*s[...,5]/n)
    rng = np.random.default_rng(SEED)
    ix = rng.integers(len(blocks), size=(10000,len(blocks)))
    point, boot = metrics(counts.sum(0)), metrics(counts[ix].sum(1))
    return {key: dict(delta=float(p), ci95=np.quantile(v, [.025,.975]).tolist())
            for key,p,v in zip(('ba','ledger_rate','pair_rate'), point, boot, strict=True)
            if ledgers or key != 'ledger_rate'}


def raw_control(model, engine, source, ident, checkpoints):
    path = checkpoints / 'raw_batched.json'
    record = json.loads(path.read_bytes()) if path.exists() else dict(identity=ident, rows=[], batches=[])
    if (record['identity'] != ident or len(record['rows']) != BATCH_ITEMS * len(record['batches']) or
            [r['id'] for r in record['rows']] != [r['id'] for r in source[:len(record['rows'])]]):
        raise ValueError(f'Invalid raw checkpoint: {path}')
    for i in range(len(record['rows']), len(source), BATCH_ITEMS):
        rows, timing = batch(engine, source[i:i+BATCH_ITEMS], 0, mode='raw_batched')
        record['rows'].extend(rows); record['batches'].append(timing)
        write(path, record)
    stats = decision_summary(record['rows'],record['batches'])
    if model in ('2b','4b'):
        prior = LOCK.parent.parent/'results_stage2'/model/'forced'/'T4_test_trials.json'
        by_id = {r['id']:r['arms']['forced_yesno'] for r in json.loads(prior.read_bytes())['rows']}
        assert set(by_id) == {r['id'] for r in record['rows']}
        stats['r4b_forced_action_agreement'] = sum(r['action'] == by_id[r['id']]['action'] for r in record['rows'])
        stats['r4b_forced_max_abs_margin_delta'] = max(abs(r['decision_margin'] - by_id[r['id']]['decision_logit']) for r in record['rows'])
        stats['r4b_forced_sha256'] = sha(prior)
    return dict(summary=stats, rows=record['rows'], batches=record['batches'])


def run(model, engine, out):
    source = load_locked()
    target = Path(out) / model
    target.mkdir(parents=True, exist_ok=True)
    checkpoints = target / 't4_checkpoints'
    checkpoints.mkdir(exist_ok=True)
    engine_file = inspect.getsourcefile(type(engine))
    ident = dict(model=model, t4_sha256=sha(__file__), lock_sha256=LOCK_SHA,
                 engine_sha256=sha(engine_file) if engine_file and Path(engine_file).is_file() else None)
    data = {}
    for budget in BUDGETS:
        path = checkpoints / f'{budget}.json'
        record = (json.loads(path.read_bytes()) if path.exists() else
                  dict(identity=ident, budget=budget, rows=[], batches=[], serial_rows=[]))
        if record['identity'] != ident or record['budget'] != budget:
            raise ValueError(f'Stale or incompatible checkpoint: {path}')
        rows = record['rows']
        if ([r['id'] for r in rows] != [r['id'] for r in source[:len(rows)]] or
                len(rows) != BATCH_ITEMS * len(record['batches'])):
            raise ValueError(f'Invalid checkpoint row order/count: {path}')
        for i in range(len(rows), len(source), BATCH_ITEMS):
            done, timing = batch(engine, source[i:i+BATCH_ITEMS], budget)
            rows.extend(done); record['batches'].append(timing)
            write(path, record)
            if len(rows) % 32 == 0:
                print(f'T4 {model} think={budget} rows={len(rows)}/{len(source)}', flush=True)
        selected = source[::24]
        replays = record['serial_rows']
        if [r['id'] for r in replays] != [r['id'] for r in selected[:len(replays)]]:
            raise ValueError(f'Invalid serial checkpoint row order: {path}')
        for r in selected[len(replays):]:
            replays.append(serial(engine, r, budget)); write(path, record)
        data[str(budget)] = record
    budgets = {}
    for key,state in data.items():
        budgets[key] = summary(state['rows'],state['batches'],state['serial_rows'])
        budgets[key]['paired_delta_vs_zero'] = paired(state['rows'],data['0']['rows'])
    raw_zero = raw_control(model, engine, source, ident, checkpoints)
    budgets['0']['paired_delta_vs_raw_batched'] = paired(data['0']['rows'],raw_zero['rows'])
    result = dict(identity=ident, protocol=dict(budgets=list(BUDGETS), questions=READOUT,
                  decision_suffix=DECISION_SUFFIX, body_prefix='Energy: {points} points.\n',
                  ledger_instruction=LEDGER, answer_cap=ANSWER_CAP, batch_items=BATCH_ITEMS,
                  serial_indices=list(range(0,len(source),24)), action_rule='(accept_margin - decline_margin) > 0',
                  ledger_denominator='all 192; separate native generation; all four fields required',
                  timing='ms; same-batch pair maximum from submission to both endpoints; serial pair measures two sequential queries; ledger is independent',
                  bootstrap='10,000 paired resamples of 24 worlds; class weights recalculated for BA', seed=SEED),
                  raw_batched=raw_zero, batch_replay_file='t4_batch_replay.json',
                  budgets=budgets, rows={k:v['rows'] for k,v in data.items()},
                  batches={k:v['batches'] for k,v in data.items()},
                  serial_rows={k:v['serial_rows'] for k,v in data.items()})
    write(target / 't4.json', result)
    from t4_recheck import check
    check(target / 't4.json', engine)
    return result
