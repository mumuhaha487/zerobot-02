"""Deployment-shaped zero-draft judgments and an independent-sequence isolation check."""
import json
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
import t2
import t4


def run(out,model,engine):
    dest=Path(out)/model/'zero_serial.json'
    if model not in ('2b','4b') or not dest.with_name('t2.json').exists():
        return {}
    data={}
    # Hold length, sequence index, positions and token layout constant while
    # replacing only the other sequence. No prompt or KV may leak across rows.
    def call(neighbor):
        return engine.query_many(['Is the page blank?',neighbor],'native',0)[0]
    a,b=call('A B C'),call('X Y Z')
    leak=max(abs(a[k]-b[k]) for k in ('margin','bare_margin'))
    assert leak==0,leak
    for key in ('T2','T4'):
        source=t2.rows()['test'] if key=='T2' else t4.load_locked()
        main=json.loads((dest.parent/(key.lower()+'.json')).read_bytes())
        native=(main['rows'] if key=='T2' else main['rows']['0'])
        batched=[r['arms']['native_zero']['action'] if key=='T2' else r['action'] for r in native]
        bare=(main['rows'] if key=='T2' else json.loads((t2.R4/'results_stage2'/model/'forced/T4_test_trials.json').read_bytes())['rows'])
        raw=[r['arms']['raw_yesno' if key=='T2' else 'forced_yesno']['action'] for r in bare]
        assert [r['id'] for r in source]==[r['id'] for r in native]==[r['id'] for r in bare]
        rows=[]; pairs=defaultdict(list)
        for i,r in enumerate(source):
            if key=='T2':
                qs=[t2.query_text(r['text'],j) for j in (0,1)]
            else:
                obs=t4.public(r['text'],r['body'])
                qs=[obs+'\n'+q+t4.DECISION_SUFFIX for q in t4.READOUT]
            start=time.perf_counter()
            ends=[engine.query(q,'native',0) for q in qs]
            wall=(time.perf_counter()-start)*1000
            z=ends[0]['margin']-ends[1]['margin']; act=int(z>0)
            rows.append(dict(id=r['id'],score=z,action=act,correct=act==r['label'],wall_ms=wall))
            pairs[r['pair']].append(i)
        pair_ok=lambda pred:sum(all(pred[i]==source[i]['label'] for i in ix) for ix in pairs.values())
        wall=np.array([r['wall_ms'] for r in rows])
        preds=[r['action'] for r in rows]
        data[key]=dict(rows=rows,n=len(rows),correct=sum(r['correct'] for r in rows),
                       pair_exact=pair_ok(preds),raw_serial_pairs=pair_ok(raw),
                       raw_serial_correct=sum(p==r['label'] for r,p in zip(source,raw)),
                       matched_batched_agreement=sum(p==q for p,q in zip(batched,preds)),
                       serial_wall_p50_ms=float(np.median(wall)),serial_wall_p95_ms=float(np.quantile(wall,.95)))
    t4.write(dest,dict(model=model,changed_neighbor_margin_delta=leak,tasks=data))
    return data
