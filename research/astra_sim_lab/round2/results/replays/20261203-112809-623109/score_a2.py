"""Blockwise HVS, recovery, and exact paired inference, independent of the simulator."""
import json
import os
from pathlib import Path

for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
from inference import exact, holm, paired, stats

OUT=Path(__file__).resolve().parent/'results'
ARMS=('full','short','misaligned','stabilizer','scalar','ctrnn')


def main():
    raw=json.loads((OUT/'a2_metrics.json').read_text(encoding='utf-8')); data={}
    for r in raw['rows']:
        if 4100<=r['seed']<=4131:
            k=(int(r['seed']),int(r['delay_ms']),r['arm']); assert k not in data; data[k]=r['eval']
    seeds=list(range(4100,4132)); result={}; assert len(data)==32*6*3
    for delay in (200,1000,4000):
        h={}; groups={}
        for arm in ARMS:
            metrics=[data[s,delay,arm] for s in seeds]; assert all(x['hvs_den']==7680 for x in metrics)
            h[arm]=np.array([x['hvs_num'] for x in metrics],dtype=int)
            groups[arm]={k:stats([x[num]/x[den] for x in metrics if x[den]>0]) for k,num,den in [
                ('hvs','hvs_num','hvs_den'),('post_stable_hit','hit_num','hit_den'),('post_oracle_regret_per_opportunity','post_reversal_regret','post_reversal_choices'),
                ('bound','bound_num','bound_den'),('burst','burst_num','neural_windows'),('silent','silent_num','neural_windows')]}
            groups[arm]['regret_per_map']=stats([x['regret']/32 for x in metrics]);groups[arm]['post_regret_per_map']=stats([x['post_reversal_regret']/32 for x in metrics])
        h['max3']=np.maximum.reduce([h[k] for k in ('short','misaligned','stabilizer')]); tests={}; rows=[]
        for comp in ('max3','short','misaligned','stabilizer','scalar','ctrnn'):
            counts=h['full']-h[comp]; diff=counts/7680.
            tests[comp]=dict(**paired(diff),wins=int(np.sum(counts>0)),ties=int(np.sum(counts==0)),losses=int(np.sum(counts<0)),
                             pass_005=int(np.sum(counts>=384)))
            if comp=='max3': tests[comp]['p_above_margin_one_sided']=exact(counts-384,alternative='greater')
        for i,s in enumerate(seeds):
            rows.append(dict(seed=s,hvs_num={k:int(n[i]) for k,n in h.items()},max3_pass=bool(h['full'][i]-h['max3'][i]>=384)))
        result[str(delay)]=dict(groups=groups,tests=holm(tests),block_scores=rows)
    (OUT/'a2_inference.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8');print('A2 primary tests:',result['1000']['tests'],flush=True)


if __name__=='__main__': main()
