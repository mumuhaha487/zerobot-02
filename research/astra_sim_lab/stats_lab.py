"""Seed-level paired tests and small-sample descriptive information metrics."""
from functools import lru_cache

import numpy as np
from scipy.special import rel_entr


def summary(x):
    a = np.array([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    return dict(n=len(a), mean=float(a.mean()) if len(a) else None,
                sd=float(a.std(ddof=1)) if len(a) > 1 else None)


@lru_cache(maxsize=8)
def signs(n):
    k = np.arange(1 << n, dtype=np.int32)[:, None]
    return (1 - 2 * ((k >> np.arange(n)) & 1)).astype(float)


def paired(diffs):
    d = np.array(diffs, dtype=float)
    assert 0 < len(d) <= 16 and np.isfinite(d).all()
    distribution = signs(len(d)) @ d / len(d)
    rng = np.random.default_rng(61789)
    ci = np.quantile(rng.choice(d, (4096, len(d)), replace=True).mean(1), [.025, .975])
    return dict(**summary(d), ci95_boot=list(map(float, ci)),
                p_flip=float(np.mean(np.abs(distribution) >= abs(d.mean()) - 1e-14)))


def holm(tests):
    rank = sorted(tests, key=lambda k: tests[k]['p_flip'])
    lower = 0
    for j, k in enumerate(rank):
        lower = max(lower, min(1., (len(rank) - j) * tests[k]['p_flip']))
        tests[k]['p_holm'] = float(lower)
    return tests


def ent(p):
    p = p[p > 0]
    return float(-p @ np.log2(p))


def js(p, q):
    m = (p + q) / 2
    return float((rel_entr(p, m).sum() + rel_entr(q, m).sum()) / (2 * np.log(2)))


def discrete_mi(b, a):
    joint = np.bincount(5 * b + a, minlength=20).reshape(4, 5) / len(a)
    return ent(joint.sum(0)) + ent(joint.sum(1)) - ent(joint.ravel())


def state_action_info(state, actions, times, flip):
    # Within each regime: bin a label-free principal axis, subtract time-shift null.
    total = raw = bias = 0.
    for ix in (times < flip, times >= flip):
        a, x = actions[ix], state[ix]
        if len(a) < 12:
            continue
        x = x - x.mean(0)
        axis = np.linalg.svd(x, full_matrices=False)[2][0]
        z = x @ axis
        b = np.searchsorted(np.quantile(z, [.25, .50, .75]), z).astype(int)
        shifts = np.unique(np.linspace(3, len(a) - 3, 11, dtype=int))
        raw += len(a) * discrete_mi(b, a)
        bias += len(a) * np.mean([discrete_mi(b, np.roll(a, s)) for s in shifts])
        total += len(a)
    return (float((raw - bias) / total), float(raw / total)) if total else (None, None)


def adaptation(actions, flip, rich, horizon):
    # Detection latency counts only post-switch outcomes, cannot be shorter than 16.
    streak = 0
    for k in range(flip + 16, len(actions) + 1):
        w = actions[k - 16:k]
        food = np.isin(w, (1, 2)).sum()
        streak = streak + 1 if food >= 4 and (w == rich).sum() / food >= .65 else 0
        if streak >= 3:
            return (k - flip) * .2, True
    return (horizon - flip) * .2, False
