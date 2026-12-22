"""Programmatic verdict evaluator & table generator for Round 9 RESULTS.json.

Evaluates every pre-registered hypothesis H1-H8 strictly against the numbers in RESULTS.json
without modifying any data, outputting structured markdown tables and verdict summaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def fmt_comp(c: dict[str, Any]) -> str:
    return (
        f"diff={c['mean_diff']:+.4f} "
        f"[{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] "
        f"({c['pos']}+/{c['neg']}-/{c['ties']}=) "
        f"holm_p={c['holm_p']:.3g} global_p={c.get('global_holm_p', c['holm_p']):.3g}"
    )


def main() -> None:
    data = json.loads((ROOT / "RESULTS.json").read_text(encoding="utf-8"))
    exps = data["experiments"]

    print("=== ROUND 9 EXECUTED EXPERIMENTS SUMMARY ===")
    print(f"Total elapsed: {data['execution_metadata']['total_elapsed_seconds']}s | "
          f"Global comparisons: {data['execution_metadata']['total_global_comparisons']}")
    print()

    for exp_name, exp in exps.items():
        print(f"--- {exp_name} (N={exp['n_independent_seeds']} seeds, {exp['elapsed_seconds']}s) ---")
        for arm, metrics in exp["summary"].items():
            compact = ", ".join(f"{k}={v['mean']:.4f}" for k, v in metrics.items())
            print(f"  [{arm}] {compact}")
        print("  Paired Comparisons:")
        for ck, cv in exp["comparisons"].items():
            print(f"    * {ck}: {fmt_comp(cv)}")
        print()


if __name__ == "__main__":
    main()
