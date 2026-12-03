"""Seed-block bootstrap and exact two-sided paired sign randomization tests."""
import itertools
import math

import numpy as np

RESAMPLES = 10000
RNG_SEED = 314159


def _vector(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError('expected a nonempty finite vector of independent blocks')
    return a


def _halfsums(a):
    sums = np.array([0.])
    for v in a:
        sums = np.concatenate((sums+v, sums-v))
    return sums


def _signflip(a):
    n = len(a)
    if n > 40:
        raise ValueError('paired sign enumeration supports at most 40 blocks')
    obs = abs(math.fsum(a))
    # Bound numerical error in both half-sums; count all permutations tied with the observation.
    tol = 16*np.finfo(float).eps*math.fsum(abs(a))
    total = 1 << n
    if obs <= tol:
        return total, total
    x = np.abs(a[a != 0.])
    m = len(x)//2
    left, right = _halfsums(x[:m]), np.sort(_halfsums(x[m:]))
    above = len(right)-np.searchsorted(right, obs-tol-left, side='left')
    # The two tails are disjoint and symmetric. Each omitted zero doubles the count.
    extreme = (2*int(above.sum(dtype=np.int64))) << (n-len(x))
    return extreme, total


def _boots(a, rng):
    return a[rng.integers(0, len(a), (RESAMPLES, len(a)))].mean(axis=1)


def _quantiles(a):
    return [float(v) for v in np.quantile(a, [.025, .975])]


def summary(x):
    """Summarize independent block observations (use x=paired differences for contrasts)."""
    a = _vector(x)
    hit, total = _signflip(a)
    return dict(n=len(a), mean=float(np.mean(a)), sd=float(a.std(ddof=1)) if len(a)>1 else None,
                ci95=_quantiles(_boots(a, np.random.default_rng(RNG_SEED))),
                p_signflip=hit/total, signflip_numerator=hit, signflip_denominator=total)


def independent_ci(x, y):
    """Percentile interval for mean(x)-mean(y); resample the two cohorts independently."""
    a, b = _vector(x), _vector(y)
    rng = np.random.default_rng(RNG_SEED)
    return dict(nx=len(a), ny=len(b), mean_diff=float(a.mean()-b.mean()),
                ci95=_quantiles(_boots(a, rng)-_boots(b, rng)))


def holm(ps):
    """Holm-adjusted p values, retaining mapping keys or sequence order."""
    mapped = isinstance(ps, dict)
    values = list(ps.values()) if mapped else list(ps)
    if not values:
        return {} if mapped else []
    a = _vector(values)
    if np.any((a<0.) | (a>1.)):
        raise ValueError('p values must lie in [0,1]')
    order = np.argsort(a, kind='stable')
    adjusted = np.empty_like(a)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(a[order]*np.arange(len(a), 0, -1)))
    return dict(zip(ps, adjusted.tolist())) if mapped else adjusted.tolist()


def _self_test():
    rng = np.random.default_rng(1541)
    for n in range(1, 12):
        for x in (rng.normal(size=n), rng.integers(-2, 3, n).astype(float)/10):
            scales = math.fsum(abs(x))*16*np.finfo(float).eps
            obs = abs(math.fsum(x))
            hit = sum(abs(math.fsum(u*v for u, v in zip(x, signs))) >= obs-scales
                      for signs in itertools.product((-1, 1), repeat=n))
            assert _signflip(x)==(hit, 1<<n), (n, x, hit)
    assert _signflip(np.ones(32)) == (2, 1<<32)
    assert _signflip(np.r_[np.ones(2), np.zeros(30)]) == (1<<31, 1<<32)
    assert _signflip(np.array([.1, .2, -.3])) == (8, 8)
    assert summary([0, 0])['ci95'] == [0., 0.]
    assert independent_ci([2, 2, 2], [1, 1])['ci95'] == [1., 1.]
    np.testing.assert_allclose(holm([.04, .01, .03]), [.06, .03, .06])
    assert holm({'b':.01, 'a':.01}) == {'b':.02, 'a':.02}


if __name__ == '__main__':
    _self_test()
    print('stat_r3: exhaustive, 32-block, tie, bootstrap and Holm checks passed')
