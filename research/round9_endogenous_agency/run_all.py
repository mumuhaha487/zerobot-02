"""Master runner for ZeroBot-02 Round 9 exploratory experiments (Exp 01 - Exp 08).

Executes all 8 mechanism-distinct experiments on 32 independent held-out world seeds each,
computes per-experiment and global Holm-Bonferroni corrected nonparametric statistics,
writes per-experiment raw JSON outputs under `raw_results/`, and writes consolidated
machine-readable `RESULTS.json`.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.stats import apply_holm_bonferroni
from experiments import (
    exp01_intrinsic_drivers,
    exp02_drive_differentiation,
    exp03_spontaneous_dynamics,
    exp04_zeigarnik_tension,
    exp05_affective_divergence_values,
    exp06_associative_replay_ideation,
    exp07_metacognitive_delegation,
    exp08_integrated_agency_ablation,
)

EXPERIMENTS = [
    ("exp01_intrinsic_drivers", exp01_intrinsic_drivers),
    ("exp02_drive_differentiation", exp02_drive_differentiation),
    ("exp03_spontaneous_dynamics", exp03_spontaneous_dynamics),
    ("exp04_zeigarnik_tension", exp04_zeigarnik_tension),
    ("exp05_affective_divergence_values", exp05_affective_divergence_values),
    ("exp06_associative_replay_ideation", exp06_associative_replay_ideation),
    ("exp07_metacognitive_delegation", exp07_metacognitive_delegation),
    ("exp08_integrated_agency_ablation", exp08_integrated_agency_ablation),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    raw_dir = ROOT / "raw_results"
    raw_dir.mkdir(parents=True, exist_ok=True)

    t_global_start = time.perf_counter()
    all_results: dict[str, Any] = {}
    global_comp_bag: dict[str, dict[str, Any]] = {}
    timings: dict[str, float] = {}

    for name, mod in EXPERIMENTS:
        t0 = time.perf_counter()
        res = mod.run_experiment()
        elapsed = round(time.perf_counter() - t0, 3)
        timings[name] = elapsed

        # Save complete raw per-seed JSON per experiment
        raw_path = raw_dir / f"{name}.json"
        raw_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

        # Register all comparisons for global family-wise Holm correction
        for ck, cv in res["comparisons"].items():
            global_comp_bag[f"{name}.{ck}"] = dict(cv)

        # Store compact summary (without duplicating massive per_seed dict inside RESULTS.json)
        all_results[name] = {
            "status": "executed",
            "n_independent_seeds": len(res["seeds"]),
            "seed_range": [res["seeds"][0], res["seeds"][-1]],
            "elapsed_seconds": elapsed,
            "raw_file": f"raw_results/{name}.json",
            "raw_file_sha256": _sha256_file(raw_path),
            "config": res["config"],
            "summary": res["summary"],
            "comparisons": res["comparisons"],
        }
        print(f"[DONE] {name} ({len(res['seeds'])} seeds) in {elapsed:.2f}s")

    global_holm = apply_holm_bonferroni(global_comp_bag, p_key="sign_p")
    for full_key, entry in global_holm.items():
        exp_name, comp_key = full_key.split(".", 1)
        all_results[exp_name]["comparisons"][comp_key]["global_holm_p"] = entry["holm_p"]

    # Explicitly document unexecuted higher-cost / GPU-dependent experiments (NO speculative numbers!)
    not_executed = {
        "exp09_live_yi_9b_gpu_coupled_agency": {
            "status": "not_executed",
            "reason": (
                "Local Python environment has CPU-only torch (2.15.0+cpu, CUDA=False), "
                "no local Yi-1.5-9B weights cached, and production Ubuntu/Colab runtime was kept untouched "
                "per workspace protection rules. Deferred to Round 10 GPU track."
            ),
        },
        "exp10_multi_day_open_internet_browsing_trial": {
            "status": "not_executed",
            "reason": (
                "Breadth-first Round 9 prioritized fast, falsifiable multi-mechanism screening under strict "
                "controlled ground truth before investing multi-day live web browsing compute."
            ),
        },
    }

    payload = {
        "round": "round9_endogenous_agency",
        "execution_metadata": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "total_elapsed_seconds": round(time.perf_counter() - t_global_start, 3),
            "n_executed_experiments": len(EXPERIMENTS),
            "n_not_executed_experiments": len(not_executed),
            "total_global_comparisons": len(global_holm),
            "compute_backend": "CPU (deterministic NumPy/SciPy simulation; zero LLM API or GPU inference used)",
        },
        "experiments": all_results,
        "deferred_not_executed": not_executed,
    }

    out_path = ROOT / "RESULTS.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved consolidated results to {out_path} (total {payload['execution_metadata']['total_elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
