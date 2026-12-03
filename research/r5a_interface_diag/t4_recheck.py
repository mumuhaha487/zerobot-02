"""Replay one full production-shaped batch per T4 arm; persist comparisons, not drafts."""
import json
from pathlib import Path

from t4 import BATCH_ITEMS, BUDGETS, batch, load_locked, sha, write


def check(path, engine, force=False):
    path = Path(path)
    dest = path.with_name('t4_batch_replay.json')
    identity = dict(main_sha256=sha(path), verifier_sha256=sha(__file__))
    if not force and dest.exists():
        prior = json.loads(dest.read_bytes())
        if prior['identity'] == identity and prior['passed']:
            if not path.with_name('zero_serial.json').is_file():
                from serial_control import run
                run(path.parent.parent,path.parent.name,engine)
            return prior
    source = load_locked()[:BATCH_ITEMS]
    stored = json.loads(path.read_bytes())
    reports = {}
    for arm in [*map(str,BUDGETS), 'raw_batched']:
        raw = arm == 'raw_batched'
        base = (stored['raw_batched']['rows'] if raw else stored['rows'][arm])[:BATCH_ITEMS]
        replay, _ = batch(engine, source, 0 if raw else int(arm), mode='raw_batched' if raw else 'native')
        assert [r['id'] for r in base] == [r['id'] for r in replay]
        rows = []
        for b,r in zip(base,replay,strict=True):
            flags = {f'{k}_{metric}': r[k][metric] == b[k][metric]
                     for k in ('accept','decline') for metric in ('margin','bare_margin','tokens')}
            audit = dict(id=r['id'], accept_margin=r['accept']['margin'], decline_margin=r['decline']['margin'],
                         accept_bare_margin=r['accept']['bare_margin'], decline_bare_margin=r['decline']['bare_margin'])
            if not raw:
                flags.update({f'ledger_{k}': r['ledger'][k] == b['ledger'][k] for k in
                              ('answer_sha256','tokens','answer_tokens','parsed','correct_fields','exact','invalid_think_marker')})
                audit['ledger_answer_sha256'] = r['ledger']['answer_sha256']
            rows.append(dict(audit, equal=flags, passed=all(flags.values())))
        reports[arm] = dict(rows=rows, equal_rows=sum(r['passed'] for r in rows), n=len(rows))
    result = dict(identity=identity, production_indices=list(range(BATCH_ITEMS)),
                  decision_directions_per_batch=2*BATCH_ITEMS, native_ledgers_per_batch=BATCH_ITEMS,
                  comparison='exact float equality, generated counts and final-output SHA-256; timings excluded',
                  arms=reports, passed=all(v['n']==v['equal_rows'] for v in reports.values()))
    write(dest,result)
    print(f"T4 production-shaped replay {stored['identity']['model']}: {result['passed']}", flush=True)
    if path.parent.name in ('2b','4b') and path.with_name('t2.json').is_file():
        from serial_control import run
        run(path.parent.parent,path.parent.name,engine)
    return result
