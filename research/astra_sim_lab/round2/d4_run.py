"""Discover a prefix on development maps, then run the locked intervention on new maps."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

from d4_model import Body, COMPAT, EMPTY, K, PRODUCT, UTILITY, choose, operate, train
from inference import holm, paired, stats

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
ARMS=('full','blocked','sham','devalued')


def nat(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x).__name__)


def save(name,obj):
    OUT.mkdir(exist_ok=True); (OUT/name).write_text(json.dumps(obj,default=nat,indent=2,allow_nan=False),encoding='utf-8')


def rnd(seeds,tag,shape):
    return np.stack([np.random.default_rng([int(s),tag]).random(shape) for s in seeds])


def catalog():
    for length in (2,3,4):
        for q in itertools.product(range(K),repeat=length):
            m=EMPTY; terms=[]
            for a in q:
                v=COMPAT[m,a]; terms.append(v); m=EMPTY if v>=0 else PRODUCT[a]
            if max(terms[:-1])<0 and terms[-1]>=0:
                yield q,int(terms[-1])


def blank_probe(body,seeds,samples,tag,arm='full',q=None):
    tape=rnd(seeds,tag,(samples,12)).reshape(-1,12); b=body.replicate(samples)
    slot=np.argsort(tape[:,:4],axis=1); price=.011+.014*tape[:,4:8]; m=np.full(b.n,EMPTY)
    acts=[]; output=[]; spend=[]
    for t in range(4):
        p=b.prob(m,price); a=choose(p,slot,tape[:,8+t]); z,m,_=operate(m,a,arm,(EMPTY,q[0]) if q else None)
        acts.append(a); output.append(z); spend.append(price[b.idx,a])
    def fold(a): return np.stack(a,axis=-1).reshape(len(seeds),samples,-1)
    # Output and price are for scoring only. No payoff, terminal valuation, or learning is fed back.
    return fold(acts),fold(output),fold(spend),price.reshape(len(seeds),samples,K)


def development():
    seeds=list(range(4000,4008)); b,deaths=train(seeds); raw=Body(seeds)
    a0,_,_,_=blank_probe(raw,seeds,1024,211); actions,z,cost,price=blank_probe(b,seeds,1024,211)
    options=[]
    for q,kind in catalog():
        n=len(q); on=(actions[:,:,:n]==q).all(-1); start=(a0[:,:,:n]==q).all(-1)
        pre=start.mean(1); post=on.mean(1)
        observed=(np.where(z[:,:,:n]>=0,UTILITY[z[:,:,:n]],0)-cost[:,:,:n]).sum(-1)
        forced=UTILITY[kind]-price[:,:,list(q)].sum(-1)
        lift=np.array([(x[~m]-y[~m]).mean() for m,x,y in zip(on,forced,observed)])
        coverage=int((post>0).sum()); gain=(post-pre).mean()
        ok=bool(coverage>=6 and post.mean()>=.18 and gain>=.08 and lift.mean()>=.04)
        options.append(dict(sequence=q,outcome=kind,coverage=coverage,post=post.mean(),pre=pre.mean(),gain=gain,
                            net_lift=lift.mean(),per_block=dict(pre=pre,post=post,net_lift=lift),eligible=ok))
    options.sort(key=lambda c:(not c['eligible'],-c['post']*c['net_lift'],c['sequence']))
    lock=dict(seeds=seeds,discovered=options[0]['eligible'],selected=options[0],catalog=options,train_deaths=deaths,
              law=dict(material=PRODUCT,compatibility=COMPAT,utility=UTILITY),
              source_hash=hashlib.sha256((HERE/'d4_model.py').read_bytes()).hexdigest())
    save('d4_lock.json',lock)
    np.savez_compressed(OUT/'d4_dev_trace.npz',seeds=seeds,initial_actions=a0,actions=actions,terminal=z,cost=cost,price=price)
    print('D4 development:',options[0]['sequence'],'eligible',lock['discovered'],'P(pre/post)',options[0]['pre'],options[0]['post'],flush=True)


def live(body,seeds,arm,q,kind,maps=24,steps=160):
    b=body.replicate(maps); n=b.n; tape=rnd(seeds,491,(maps,steps//4,12)).reshape(n,steps//4,12)
    energy=np.full(n,.59); alive=np.ones(n,bool); ok=np.zeros(n,int); years=np.zeros(n,int)
    pending=np.zeros(n); total=np.zeros(n); cut=(EMPTY,q[0]); utility=UTILITY.copy()
    if arm=='devalued': utility[kind]=-.045
    for cy in range(steps//4):
        m=np.full(n,EMPTY); tx=tape[:,cy]; slot=np.argsort(tx[:,:4],axis=1); price=.011+.014*tx[:,4:8]
        for t in range(4):
            p=b.prob(m,price); a=choose(p,slot,tx[:,8+t]); term,m,_=operate(m,a,arm,cut)
            charge=price[b.idx,a]; total+=np.where(alive,pending-charge,0.)
            energy=np.clip(energy+pending-charge,0,1); alive&=energy>0
            ok+=(energy>=.32)&alive; years+=alive
            pending=np.where(term>=0,utility[term],0.)
    return tuple(x.reshape(len(seeds),maps) for x in (ok,years,total))


def held():
    lock=json.loads((OUT/'d4_lock.json').read_text(encoding='utf-8'))
    assert lock['source_hash']==hashlib.sha256((HERE/'d4_model.py').read_bytes()).hexdigest()
    q=tuple(lock['selected']['sequence']); kind=lock['selected']['outcome']; seeds=list(range(4400,4432))
    trained,deaths=train(seeds); by_arm={}; traces={}
    for arm in ARMS:
        b=trained.replicate(1); before=b.w.copy(); b.passive(kind if arm=='devalued' else None); assert np.array_equal(before,b.w)
        a,z,_,_=blank_probe(b,seeds,1024,679,arm,q); hvs,survive,net=live(b,seeds,arm,q,kind)
        occur=(a[:,:,:len(q)]==q).all(-1).sum(1); init=(a[:,:,0]==q[0]).sum(1)
        by_arm[arm]=[dict(seed=s,probe_n=1024,seq_num=occur[i],first_num=init[i],hvs_num=hvs[i].sum(),hvs_den=24*160,
                          hvs=hvs[i].mean()/160,survival_windows=survive[i].mean(),net=net[i].mean(),terminal_value=b.value[i,kind]) for i,s in enumerate(seeds)]
        traces[arm+'_actions']=a.astype(np.uint8); traces[arm+'_terminal']=z.astype(np.int8); traces[arm+'_map_hvs_num']=hvs
    assert np.array_equal(traces['full_actions'],traces['sham_actions']) and np.array_equal(traces['full_map_hvs_num'],traces['sham_map_hvs_num'])
    def diff(other,k,den=1): return np.array([(a[k]-b[k])/den for a,b in zip(by_arm['full'],by_arm[other])])
    gain=diff('blocked','hvs'); placebo=diff('sham','hvs'); deval=diff('devalued','seq_num',1024); first=diff('devalued','first_num',1024)
    tests=holm({'benefit':paired(gain),'placebo':paired(placebo),'devaluation':paired(deval),'initiation':paired(first)})
    save('d4.json',dict(seeds=seeds,arms=by_arm,train_deaths=deaths,discovered=lock['discovered'],locked_sequence=q,locked_terminal=kind,
                        lock_sha256=hashlib.sha256((OUT/'d4_lock.json').read_bytes()).hexdigest(),tests=tests,
                        counts={'benefit_ge_008':sum(gain>=.08),'sham_abs_le_003':sum(abs(placebo)<=.03),'deval_ge_020':sum(deval>=.20),
                                'all_three':sum((gain>=.08)&(abs(placebo)<=.03)&(deval>=.20))},
                        means={arm:{k:stats([x[k] for x in vals]) for k in ('seq_num','first_num','hvs','terminal_value')} for arm,vals in by_arm.items()}))
    np.savez_compressed(OUT/'d4_held_trace.npz',seeds=seeds,**traces)
    print('D4 held:',{k:round(v['mean'],3) for k,v in tests.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--stage',choices=('dev','held','both'),default='both'); arg=p.parse_args()
    if arg.stage in ('dev','both'): development()
    if arg.stage in ('held','both'): held()
