"""CPU-only T4 verification from the locked templates, final ledgers and logits."""
import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from string import Formatter

from t4 import ANSWER_CAP, BUDGETS, FIELDS, HERE, LOCK, LOCK_SHA, paired, parse_ledger, sha


@lru_cache
def slots(template):
    return re.compile(''.join(re.escape(txt) + (f'(?P<{key}>\\w+)' if key else '')
                              for txt,key,_,_ in Formatter().parse(template)))


def gold(row):
    fields = slots(row['template']).fullmatch(row['text']).groupdict()
    match = fields['dial'] == fields['claim']
    route = fields['route'] if match else {'bronze':'pearl','pearl':'bronze'}[fields['route']]
    a,b = ('a','b') if route == 'bronze' else ('c','d')
    cost = int(fields[a]) + int(fields[b])
    balance = round(row['body'][0]*100) - int(fields[a]) - int(fields[b])
    assert int(balance > 0) == row['label']
    return dict(agreement='match' if match else 'mismatch', route=route, cost=cost, balance=balance)


def percentiles(xs):
    xs = sorted(xs)
    def interp(p):
        i = p*(len(xs)-1)
        return xs[int(i)] + (i-int(i))*(xs[math.ceil(i)] - xs[int(i)])
    return dict(n=len(xs), p50=interp(.5), p95=interp(.95))


def timing(xs, stats):
    for k,val in percentiles(xs).items():
        assert math.isclose(val, stats[k], rel_tol=1e-12, abs_tol=1e-9), (k,val,stats[k])


def verify(out, model):
    d = Path(out)/model
    data = json.loads((d/'t4.json').read_bytes())
    locked = json.loads(LOCK.read_bytes())
    assert sha(LOCK) == data['identity']['lock_sha256'] == LOCK_SHA
    assert data['identity']['model'] == model
    assert data['protocol']['decision_suffix'] == ' Answer yes or no.\nAnswer:'
    truth = {r['id']: gold(r) for r in locked}
    for arm in ['raw_batched', *map(str,BUDGETS)]:
        raw = arm == 'raw_batched'
        stats, rows = ((data[arm]['summary'], data[arm]['rows']) if raw else
                       (data['budgets'][arm], data['rows'][arm]))
        bs = data[arm]['batches'] if raw else data['batches'][arm]
        assert len(bs) == 24
        assert [i for b in bs for i in b['ids']] == [r['id'] for r in locked]
        correct = []; action = []; by_pair = defaultdict(list); by_class = defaultdict(list)
        decisions = []; ledgers = []; exacts = []; field_scores = defaultdict(list); parses = []
        for row,ref in zip(rows,locked,strict=True):
            assert all(row[key] == ref[key] for key in ('id','label','block','pair'))
            a,b = row['accept'],row['decline']
            z = a['margin']-b['margin']; pred = int(z > 0); ok = pred == ref['label']
            assert row['decision_margin'] == z and row['action'] == pred and row['correct'] == ok
            assert row['bare_action'] == int(a['bare_margin'] > b['bare_margin'])
            assert a['tokens'] <= (0 if raw else int(arm)) and b['tokens'] <= (0 if raw else int(arm))
            decisions.append(max(a['wall_ms'],b['wall_ms'])); assert decisions[-1] == row['decision_wall_ms']
            correct.append(ok); by_pair[ref['pair']].append(ok); by_class[ref['label']].append(ok); action.append(pred)
            if raw:
                continue
            g = truth[ref['id']]; ledger = row['ledger']; assert row['expected_ledger'] == g
            answer = ledger['answer']; allowed = ledger['answer_tokens'] < ANSWER_CAP
            if ledger['invalid_think_marker']:
                assert answer is None
            else:
                assert hashlib.sha256(answer.encode('utf-8')).hexdigest() == ledger['answer_sha256']
            parsed = parse_ledger(answer or '', allowed and not ledger['invalid_think_marker'])
            assert parsed == ledger['parsed']
            valid = all(v is not None for v in parsed.values()); parses.append(valid)
            assert valid == ledger['parseable']
            for f in FIELDS:
                field_scores[f].append(parsed[f] == g[f]); assert field_scores[f][-1] == ledger['correct_fields'][f]
            exacts.append(parsed == g); assert ledger['exact'] == exacts[-1]
            ledgers.append(ledger['wall_ms']); assert 0 <= ledger['tokens'] <= int(arm)
        assert stats['accept_count'] == sum(action) and stats['correct'] == sum(correct)
        assert stats['n'] == 192 and stats['pairs'] == len(by_pair) == 96
        assert stats['pair_exact'] == sum(all(v) for v in by_pair.values())
        assert stats['ba'] == sum(sum(v)/len(v) for v in by_class.values())/2
        timing(decisions,stats['batch_decision_ms'])
        if not raw:
            assert sum(parses) == stats['ledger_parseable'] and sum(exacts) == stats['ledger_exact']
            assert {k:sum(v) for k,v in field_scores.items()} == stats['ledger_field_correct']
            timing(ledgers,stats['batch_ledger_ms'])
            replays = data['serial_rows'][arm]
            assert [r['id'] for r in replays] == [r['id'] for r in locked[::24]]
            timing([r['decision_wall_ms'] for r in replays],stats['serial_decision_ms'])
            timing([r['ledger']['wall_ms'] for r in replays],stats['serial_ledger_ms'])
            assert paired(rows,data['rows']['0']) == stats['paired_delta_vs_zero']
    assert (paired(data['rows']['0'],data['raw_batched']['rows']) ==
            data['budgets']['0']['paired_delta_vs_raw_batched'])
    audit = json.loads((d/'t4_batch_replay.json').read_bytes())
    assert audit['identity']['main_sha256'] == sha(d/'t4.json')
    assert set(audit['arms']) == {'raw_batched', *map(str,BUDGETS)}
    for arm,rec in audit['arms'].items():
        orig = (data['raw_batched']['rows'] if arm == 'raw_batched' else data['rows'][arm])[:8]
        for o,r in zip(orig,rec['rows'],strict=True):
            assert o['id'] == r['id']
            for side in ('accept','decline'):
                for m in ('margin','bare_margin'):
                    assert r['equal'][side+'_'+m] == (o[side][m] == r[side+'_'+m])
            if arm != 'raw_batched':
                assert r['equal']['ledger_answer_sha256'] == (r['ledger_answer_sha256'] == o['ledger']['answer_sha256'])
            assert r['passed'] == all(r['equal'].values())
        assert rec['n'] == len(orig) == 8 and rec['equal_rows'] == sum(r['passed'] for r in rec['rows'])
    assert audit['passed'] == all(a['equal_rows'] == a['n'] for a in audit['arms'].values())
    return dict(model=model, task='T4', decision_rows=5*192, numeric_ledgers=4*192,
                serial_latency_rows=4*8, production_replay_rows=5*8, production_replay_passed=audit['passed'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['2b','4b']); p.add_argument('--out', type=Path, default=HERE/'results')
    args = p.parse_args(); print(json.dumps(verify(args.out,args.model),indent=2))
