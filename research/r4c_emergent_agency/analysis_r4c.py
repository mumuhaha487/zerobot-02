"""Block-level inference. No maps, ticks or clones enter a resampling index."""

import hashlib
from math import comb

import numpy as np


def sign_test(pos, neg):
    n = pos + neg
    return min(1., 2*sum(comb(n, k) for k in range(min(pos, neg)+1)) / (1 << n))


def holm(p):
    order = sorted(range(len(p)), key=p.__getitem__)
    out = [0.]*len(p)
    last = 0.
    for i, ix in enumerate(order):
        last = min(1., max(last, (len(p)-i)*p[ix]))
        out[ix] = last
    return out


def analyze(experiments):
    results, family = {}, []
    for ex, data in experiments.items():
        out = results[ex] = {}
        for t in data["tests"]:
            key = t["key"]
            v = np.asarray(t["diffs"], dtype=float)
            if v.shape != (len(data["blocks"]),) or not np.isfinite(v).all() or key in out:
                raise ValueError((ex, key, v.shape))
            seed = int.from_bytes(hashlib.sha256((ex+":"+key).encode()).digest()[:8], "little")
            idx = np.random.default_rng(seed).integers(0, len(v), size=(10000,len(v)))
            lo, hi = np.quantile(v[idx].mean(1), [.025,.975])
            pos, neg = int(np.sum(v>1e-12)), int(np.sum(v< -1e-12))
            out[key] = dict(label=t["label"], n=len(v), mean=float(v.mean()), lo=float(lo),
                            hi=float(hi), pos=pos, neg=neg, ties=len(v)-pos-neg, p=sign_test(pos,neg))
            family.append(out[key])
    for t, q in zip(family, holm([t["p"] for t in family])):
        t["q"] = q
    return results


def check():
    assert sign_test(32,0) == 2/2**32 and sign_test(0,0) == 1.
    assert sign_test(2,2) == 1. and sign_test(1,6) == .125
    assert np.allclose(holm([.022,.011,.21,.99]), [.066,.044,.42,.99])
