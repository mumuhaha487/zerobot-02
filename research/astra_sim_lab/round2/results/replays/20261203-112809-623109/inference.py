"""Exact paired sign-flips by splitting 32 signs into two arrays of 2^16 sums."""
import numpy as np


def signed_sums(x):
    out=np.zeros(1)
    for v in x:
        out=np.concatenate((out-v,out+v))
    return out


def exact(x, alternative='two-sided'):
    x=np.asarray(x,dtype=float); x=x[x!=0]
    if not len(x): return 1.
    if len(x)>36: raise ValueError('Exact sign flip limited to 36 nonzero blocks')
    a=signed_sums(x[:len(x)//2]); b=np.sort(signed_sums(x[len(x)//2:]))
    obs=x.sum(); eps=2e-13*max(1.,np.sum(np.abs(x)))
    if alternative=='two-sided' and abs(obs)<=eps: return 1.
    cut=abs(obs) if alternative=='two-sided' else obs
    above=np.sum(len(b)-np.searchsorted(b,cut-eps-a,'left'),dtype=np.int64)
    if alternative=='greater': return float(above)/(len(a)*len(b))
    return min(1.,2.*float(above)/(len(a)*len(b)))


def stats(x):
    x=np.asarray(x,dtype=float)
    if not x.size: return dict(n=0,mean=None,sd=None)
    return dict(n=len(x),mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else None)


def paired(x):
    x=np.array(x,dtype=float); boot=np.random.default_rng(74229).choice(x,(8192,len(x)),replace=True).mean(1)
    return dict(**stats(x),ci95=np.quantile(boot,[.025,.975]).tolist(),p_exact=exact(x))


def holm(t):
    hi=0.
    for j,k in enumerate(sorted(t,key=lambda k:t[k]['p_exact'])):
        hi=max(hi,min(1.,(len(t)-j)*t[k]['p_exact'])); t[k]['p_holm']=hi
    return t
