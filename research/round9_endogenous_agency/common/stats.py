"""Rigorous paired nonparametric statistics, bootstrap CIs, and Holm-Bonferroni correction.

All experiments in Round 9 treat independent world seeds (N=32) as the unit of
statistical independence—never repeated timesteps within a single world.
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
    seed: int = 202609,
    tie_eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute paired mean difference, bootstrap 95% CI, exact sign test, and Wilcoxon p."""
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


def apply_holm_bonferroni(comparisons: dict[str, dict[str, Any]], p_key: str = "sign_p") -> dict[str, dict[str, Any]]:
    """Apply step-down Holm-Bonferroni family-wise correction across comparison entries."""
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


def default_seeds(n: int = 32, base: int = 9000) -> list[int]:
    """Deterministic independent world seeds (strictly separated from dev seeds 100..199)."""
    return [base + i for i in range(n)]
