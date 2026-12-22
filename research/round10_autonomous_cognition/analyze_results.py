"""Summarize all Round 10 executed results and comparisons from RESULTS.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def _fmt(c: dict[str, Any]) -> str:
    return (
        f"diff={c['mean_diff']:+.4f} [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] "
        f"({c['pos']}+/{c['neg']}-/{c['ties']}=) holm_p={c['holm_p']:.3g} global_p={c.get('global_holm_p', c['holm_p']):.3g}"
    )


def main() -> None:
    data = json.loads((ROOT / "RESULTS.json").read_text(encoding="utf-8"))
    meta = data["execution_metadata"]
    print(f"=== ROUND 10 SUMMARY (executed={meta['n_executed_experiments']}, global_comps={meta['total_global_comparisons']}) ===\n")

    for name, exp in data["experiments"].items():
        print(f"--- {name} ({exp['elapsed_seconds']}s) ---")
        if name == "expR9_corrections":
            for sub in ("exp01_fair", "exp02_factorized", "exp03_zero_input_audit", "exp04_matched_round_robin"):
                print(f"  [{sub}]")
                s = exp[sub]["summary"]
                if isinstance(next(iter(s.values())), dict) and "mean" not in next(iter(s.values())):
                    for arm, m in s.items():
                        print(f"    {arm}: " + ", ".join(f"{k}={v['mean']:.4f}" for k, v in m.items()))
                else:
                    print("    " + ", ".join(f"{k}={v['mean']:.4f}" for k, v in s.items()))
                for ck, cv in exp[sub].get("comparisons", {}).items():
                    print(f"    * {ck}: {_fmt(cv)}")
            print("  [exp05_jsd_bug_verification]", exp["exp05_jsd_bug_verification"])
        elif name == "expA1_differentiation_phase_diagram":
            print("  [Phase Diagram: id_pair_p1_p2 / jsd_p2 / jsd_p3]")
            for cell, mods in exp["phase_diagram"].items():
                line = " | ".join(
                    f"{m[:6]}={v['id_pair_p1_p2']['mean']*64:.1f}/64(jsd2={v['jsd_p2']['mean']:.3f},jsd3={v['jsd_p3']['mean']:.3f})"
                    for m, v in mods.items()
                )
                print(f"    {cell:15s}: {line}")
            print("  [Causal Interventions]")
            for k, v in exp["causal_interventions"]["summary"].items():
                print(f"    {k}: {v['mean']:.4f} (std={v['std']:.4f})")
            for ck, cv in exp["causal_interventions"]["comparisons"].items():
                print(f"    * {ck}: {_fmt(cv)}")
        else:
            if "summary" in exp:
                s = exp["summary"]
                first_v = next(iter(s.values()))
                if isinstance(first_v, dict) and "mean" not in first_v:
                    for arm, m in s.items():
                        print(f"  [{arm}] " + ", ".join(f"{k}={v['mean']:.4f}" for k, v in m.items()))
                else:
                    print("  " + ", ".join(f"{k}={v['mean']:.4f}" for k, v in s.items()))
            if "neutral_preservation_audit" in exp:
                print("  [neutral_preservation_audit]", exp["neutral_preservation_audit"])
            for ck, cv in exp.get("comparisons", {}).items():
                print(f"  * {ck}: {_fmt(cv)}")
        print()


if __name__ == "__main__":
    main()
