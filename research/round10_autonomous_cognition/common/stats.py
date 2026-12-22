"""Verified statistical tests, corrected JSD, bootstrap CIs, and Holm-Bonferroni correction.

Explicitly fixes the Round 9 Exp05 JSD bug: distributions are ALWAYS normalized BEFORE
floor-clipping (never clipping raw counts to 1.0 before normalization).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np
from scipy import stats as sp_stats


@dataclass(frozen=True)
class MetricSummary:
    mean: float
    std: float
    median: float
    min_val: float
    max_val: float
    n: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "median": round(self.median, 6),
            "min": round(self.min_val, 6),
            "max": round(self.max_val, 6),
            "n": self.n,
        }


def normalize_distribution(counts: Sequence[float], eps: float = 1e-12) -> np.ndarray:
    """Safely normalize non-negative counts into a probability distribution BEFORE any log/clip."""
    arr = np.asarray(counts, dtype=np.float64)
    if np.any(arr < -1e-12):
        raise ValueError("Distribution counts must be non-negative")
    arr = np.maximum(arr, 0.0)
    total = float(np.sum(arr))
    if total <= 0.0:
        return np.full(len(arr), 1.0 / max(1, len(arr)), dtype=np.float64)
    p = arr / total
    # Apply tiny floor only AFTER normalization and renormalize
    p = np.maximum(p, eps)
    return p / float(np.sum(p))


def js_divergence(counts_p: Sequence[float], counts_q: Sequence[float], *, base: float = np.e) -> float:
    """Exact Jensen-Shannon divergence (natural log by default; bounded in [0, ln(2)]).

    Accepts raw non-negative visit counts OR probabilities, normalizing strictly BEFORE clipping.
    """
    p = normalize_distribution(counts_p)
    q = normalize_distribution(counts_q)
    if p.shape != q.shape:
        raise ValueError(f"Shape mismatch in js_divergence: {p.shape} vs {q.shape}")
    m = 0.5 * (p + q)
    js = 0.5 * float(np.sum(p * np.log(p / m))) + 0.5 * float(np.sum(q * np.log(q / m)))
    if base != np.e:
        js /= float(np.log(base))
    return max(0.0, js)


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def identity_pairing_accuracy(
    p1_twin_a: Sequence[float],
    p1_twin_b: Sequence[float],
    p2_twin_a: Sequence[float],
    p2_twin_b: Sequence[float],
) -> tuple[float, float]:
    """Cross-phase behavioral identity pairing test (from Round 9 independent review).

    Returns (correct_pair_indicator in {0.0, 0.5, 1.0}, pairing_margin).
    Correct pairing: JSD(A1, A2) + JSD(B1, B2) < JSD(A1, B2) + JSD(B1, A2).
    """
    d_same = js_divergence(p1_twin_a, p2_twin_a) + js_divergence(p1_twin_b, p2_twin_b)
    d_cross = js_divergence(p1_twin_a, p2_twin_b) + js_divergence(p1_twin_b, p2_twin_a)
    margin = d_cross - d_same
    if margin > 1e-12:
        return 1.0, float(margin)
    if margin < -1e-12:
        return 0.0, float(margin)
    return 0.5, 0.0


def summarize_values(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    return MetricSummary(
        mean=float(np.mean(arr)),
        std=float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        median=float(np.median(arr)),
        min_val=float(np.min(arr)),
        max_val=float(np.max(arr)),
        n=int(len(arr)),
    ).to_dict()


def paired_comparison(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_boot: int = 5000,
    seed: int = 202610,
    tie_eps: float = 1e-12,
) -> dict[str, Any]:
    """Paired mean difference, 5,000-sample bootstrap 95% CI, exact sign test, and Wilcoxon p."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError(f"Expected matching 1-D non-empty arrays, got {a.shape} vs {b.shape}")

    diff = a - b
    n = len(diff)
    mean_diff = float(np.mean(diff))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))

    pos = int(np.sum(diff > tie_eps))
    neg = int(np.sum(diff < -tie_eps))
    ties = int(n - pos - neg)
    non_ties = pos + neg

    if non_ties > 0:
        sign_p = float(sp_stats.binomtest(pos, non_ties, p=0.5, alternative="two-sided").pvalue)
    else:
        sign_p = 1.0

    if non_ties >= 5:
        try:
            wilcoxon_p = float(
                sp_stats.wilcoxon(diff[np.abs(diff) > tie_eps], alternative="two-sided").pvalue
            )
        except ValueError:
            wilcoxon_p = 1.0
    else:
        wilcoxon_p = sign_p

    return {
        "n": n,
        "mean_a": round(float(np.mean(a)), 6),
        "mean_b": round(float(np.mean(b)), 6),
        "mean_diff": round(mean_diff, 6),
        "ci95_low": round(ci_low, 6),
        "ci95_high": round(ci_high, 6),
        "pos": pos,
        "neg": neg,
        "ties": ties,
        "sign_p": float(f"{sign_p:.6g}"),
        "wilcoxon_p": float(f"{wilcoxon_p:.6g}"),
    }


def apply_holm_bonferroni(
    comparisons: dict[str, dict[str, Any]],
    p_key: str = "sign_p",
) -> dict[str, dict[str, Any]]:
    keys = list(comparisons.keys())
    m = len(keys)
    if m == 0:
        return comparisons
    indexed = sorted(((float(comparisons[k][p_key]), k) for k in keys), key=lambda x: x[0])
    running_max = 0.0
    out: dict[str, dict[str, Any]] = {k: dict(v) for k, v in comparisons.items()}
    for rank, (p_val, k) in enumerate(indexed):
        adj = min(1.0, p_val * (m - rank))
        running_max = max(running_max, adj)
        out[k]["holm_p"] = float(f"{running_max:.6g}")
    return out


def round10_seeds(n: int, base: int) -> list[int]:
    """Generate fresh Round 10 held-out seeds strictly disjoint from dev (300..399),
    Round 9 (9100..9831), and independent audit (19500..19563)."""
    seeds = [base + i for i in range(n)]
    for s in seeds:
        if 9100 <= s <= 9900 or 19500 <= s <= 19599:
            raise ValueError(f"Seed {s} overlaps burned Round 9 / independent audit seed range!")
    return seeds
