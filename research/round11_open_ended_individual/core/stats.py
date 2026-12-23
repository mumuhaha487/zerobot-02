"""Round 11 verified statistics, seed isolation guard, and corrected distribution metrics."""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np
from scipy import stats as sp_stats


BURNED_RANGES: tuple[tuple[int, int, str], ...] = (
    (9000, 9999, "Round 9 held-out seeds"),
    (19500, 19999, "Round 9 independent audit exploration seeds"),
    (20000, 20999, "Round 10 held-out seeds"),
)


def round11_seeds(n: int, base: int) -> list[int]:
    """Generate strictly isolated Round 11 held-out seeds (30000..30999) or dev seeds (400..499)."""
    seeds = [int(base + i) for i in range(int(n))]
    for s in seeds:
        for lo, hi, label in BURNED_RANGES:
            if lo <= s <= hi:
                raise ValueError(f"Seed {s} collides with burned range [{lo}..{hi}] ({label})")
    return seeds


def normalize_distribution(counts: Sequence[float], eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(counts, dtype=np.float64)
    arr = np.maximum(arr, 0.0)
    tot = float(np.sum(arr))
    if tot <= 0.0:
        return np.full(len(arr), 1.0 / max(1, len(arr)), dtype=np.float64)
    p = arr / tot
    p = np.maximum(p, eps)
    return p / float(np.sum(p))


def js_divergence(c1: Sequence[float], c2: Sequence[float]) -> float:
    p = normalize_distribution(c1)
    q = normalize_distribution(c2)
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log(p / m)))
    kl_qm = float(np.sum(q * np.log(q / m)))
    return float(max(0.0, 0.5 * (kl_pm + kl_qm)))


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def summarize_values(vals: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(list(vals), dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 6),
        "median": round(float(np.median(arr)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "n": int(arr.size),
    }


def paired_comparison(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 5000,
    boot_seed: int = 202611,
) -> dict[str, Any]:
    xa = np.asarray(list(a), dtype=np.float64)
    xb = np.asarray(list(b), dtype=np.float64)
    if xa.shape != xb.shape:
        raise ValueError(f"Mismatched paired lengths: {xa.shape} vs {xb.shape}")
    diff = xa - xb
    n = int(diff.size)
    pos = int(np.sum(diff > 1e-12))
    neg = int(np.sum(diff < -1e-12))
    ties = int(n - pos - neg)
    non_ties = pos + neg
    if non_ties > 0:
        sign_p = float(sp_stats.binomtest(pos, non_ties, 0.5, alternative="two-sided").pvalue)
    else:
        sign_p = 1.0
    try:
        if non_ties >= 1 and float(np.max(np.abs(diff))) > 1e-12:
            wilc_p = float(sp_stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
        else:
            wilc_p = 1.0
    except Exception:
        wilc_p = sign_p

    rng = np.random.default_rng(boot_seed)
    if n > 1:
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = np.mean(diff[idx], axis=1)
        ci_lo = float(np.percentile(boot_means, 2.5))
        ci_hi = float(np.percentile(boot_means, 97.5))
    else:
        ci_lo = ci_hi = float(diff[0]) if n == 1 else 0.0

    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    cohen_d = float(np.mean(diff) / sd) if sd > 1e-12 else 0.0

    return {
        "n": n,
        "mean_a": round(float(np.mean(xa)), 6),
        "mean_b": round(float(np.mean(xb)), 6),
        "mean_diff": round(float(np.mean(diff)), 6),
        "ci95_low": round(ci_lo, 6),
        "ci95_high": round(ci_hi, 6),
        "cohen_d": round(cohen_d, 4),
        "pos": pos,
        "neg": neg,
        "ties": ties,
        "sign_p": float(sign_p),
        "wilcoxon_p": float(wilc_p),
    }


def apply_holm_bonferroni(
    comparisons: dict[str, dict[str, Any]],
    *,
    p_key: str = "sign_p",
    out_key: str = "holm_p",
) -> dict[str, dict[str, Any]]:
    keys = list(comparisons.keys())
    m = len(keys)
    out = {k: dict(v) for k, v in comparisons.items()}
    if m == 0:
        return out
    order = sorted(keys, key=lambda k: float(out[k].get(p_key, 1.0)))
    running_max = 0.0
    for rank, k in enumerate(order):
        raw_p = float(out[k].get(p_key, 1.0))
        adj = min(1.0, raw_p * (m - rank))
        running_max = max(running_max, adj)
        out[k][out_key] = float(running_max)
    return out
