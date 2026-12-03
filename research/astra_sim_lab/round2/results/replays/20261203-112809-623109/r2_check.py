"""Read-back of endpoints and timing, without retraining or running CUDA."""
import argparse
import itertools
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from inference import exact

OUT=Path(__file__).resolve().parent/'results'


def main(cpu_only=False):
    def get(f):return json.loads((OUT/f).read_text(encoding='utf-8'))
    for x in ([0]*5,[1,-2,2,0,3],[1,-1],[.05,-.05,.10],[1]*12):
        z=np.array([np.dot(s,x) for s in itertools.product((-1,1),repeat=len(x))]); v=sum(x)
        assert np.isclose(exact(x),np.mean(abs(z)>=abs(v)-1e-12)) and np.isclose(exact(x,'greater'),np.mean(z>=v-1e-12))
    a=get('a2_metrics.json'); scores=get('a2_inference.json'); rows=a['rows'];assert len(rows)==576
    for r in rows:
        e=r['eval'];assert r['eval_audit']['params_end']==r['train_audit']['params_end']==r['eval_audit']['params_start']
        assert 0<=e['hvs_num']<=e['hvs_den']==7680 and 0<=e['hit_num']<=e['hit_den']<=352
    for dd,d in scores.items():
        for s in d['block_scores']:
            ns={r['arm']:r['eval']['hvs_num'] for r in rows if r['seed']==s['seed'] and r['delay_ms']==int(dd)}
            assert max(ns[k] for k in ('short','misaligned','stabilizer'))==s['hvs_num']['max3']
            assert all(s['hvs_num'][k]==v for k,v in ns.items())
    d=get('d4.json');q=d['locked_sequence']; l=get('d4_lock.json'); assert l['selected']['sequence']==q
    with np.load(OUT/'d4_held_trace.npz') as tr:
        for arm,blocks in d['arms'].items():
            a=tr[arm+'_actions'];h=tr[arm+'_map_hvs_num'];cnt=(a[:,:,:len(q)]==q).all(2).sum(1)
            assert all(x['seq_num']==cnt[i] and x['hvs_num']==h[i].sum() for i,x in enumerate(blocks))
        assert np.array_equal(tr['full_actions'],tr['sham_actions'])
    ids=get('a3.json'); assert ids['cold_subprocesses']==32 and ids['check']['passed']
    n=0
    if not cpu_only:
        g=get('a1.json');assert g['status']=='complete'
        for c in g['conditions']:
            name=c.get('raw',f"a1_{c['rate']}_{c['mode']}.npz")
            with np.load(OUT/Path(name).name) as tr:
                assert np.array_equal(tr['tick'],np.arange(1,10001)) and tr['burst'].any()
                for typ,field in [('event','gpu_ms'),('wall','wall_ms')]:
                    x=tr[field];s=c[typ]['all']; assert (x>1.).sum()==s['over_1ms'] and np.isclose(np.percentile(x,99),s['p99_ms'])
                n+=len(tr['tick'])
    print('Verified:',len(rows),'A2 seed/arm/delay rows; 32 D4 blocks x 4 arms; 32 A3 cold workers;',n,'GPU timing ticks.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cpu-only',action='store_true');main(p.parse_args().cpu_only)
