"""Master reproducible runner for ZeroBot-02 Round 10 experiments (R9 Corrections + Directions A-E).

Supports running `--low-cost-only`, `--llm-only`, or full suite (default), writing complete
per-experiment raw JSON files under `raw_results/` and consolidated `RESULTS.json` with
global Holm-Bonferroni family-wise correction across all pre-registered comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import torch
import transformers

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.stats import apply_holm_bonferroni
from experiments import (
    expR9_corrections,
    expA1_differentiation_phase_diagram,
    expA2_aversive_vigilance_decoupling,
    expB1_zero_input_spontaneous,
    expC1_non_degenerate_ideation,
    expD1_llm_dynamical_and_replay,
    expD2_llm_nontext_adapter_midlayer,
    expE1_autonomous_purpose_lifecycle,
    expG1_universal_core_cross_env,
    expG2_open_ended_llm_agency,
)

LOW_COST_EXPERIMENTS = [
    ("expR9_corrections", expR9_corrections),
    ("expA1_differentiation_phase_diagram", expA1_differentiation_phase_diagram),
    ("expA2_aversive_vigilance_decoupling", expA2_aversive_vigilance_decoupling),
    ("expB1_zero_input_spontaneous", expB1_zero_input_spontaneous),
    ("expC1_non_degenerate_ideation", expC1_non_degenerate_ideation),
    ("expE1_autonomous_purpose_lifecycle", expE1_autonomous_purpose_lifecycle),
    ("expG1_universal_core_cross_env", expG1_universal_core_cross_env),
]

LLM_EXPERIMENTS = [
    ("expD1_llm_dynamical_and_replay", expD1_llm_dynamical_and_replay),
    ("expD2_llm_nontext_adapter_midlayer", expD2_llm_nontext_adapter_midlayer),
    ("expG2_open_ended_llm_agency", expG2_open_ended_llm_agency),
]

SUPPLEMENTAL_EXPERIMENTS = [
    ("expG1_universal_core_cross_env", expG1_universal_core_cross_env),
    ("expG2_open_ended_llm_agency", expG2_open_ended_llm_agency),
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _collect_comparisons(exp_name: str, res: dict[str, Any], bag: dict[str, dict[str, Any]]) -> None:
    if "comparisons" in res:
        for k, v in res["comparisons"].items():
            bag[f"{exp_name}.{k}"] = dict(v)
    if "phase_comparisons" in res:
        for k, v in res["phase_comparisons"].items():
            bag[f"{exp_name}.phase.{k}"] = dict(v)
    if "causal_interventions" in res and "comparisons" in res["causal_interventions"]:
        for k, v in res["causal_interventions"]["comparisons"].items():
            bag[f"{exp_name}.causal.{k}"] = dict(v)
    if exp_name == "expR9_corrections":
        for sub in ("exp01_fair", "exp02_factorized", "exp04_matched_round_robin"):
            for k, v in res[sub]["comparisons"].items():
                bag[f"{exp_name}.{sub}.{k}"] = dict(v)


def _write_back_global_holm(all_results: dict[str, Any], global_holm: dict[str, dict[str, Any]]) -> None:
    for full_key, entry in global_holm.items():
        parts = full_key.split(".")
        exp_name = parts[0]
        target = all_results[exp_name]
        if len(parts) == 2:
            target["comparisons"][parts[1]]["global_holm_p"] = entry["holm_p"]
        elif len(parts) == 3 and parts[1] == "phase":
            target["phase_comparisons"][parts[2]]["global_holm_p"] = entry["holm_p"]
        elif len(parts) == 3 and parts[1] == "causal":
            target["causal_interventions"]["comparisons"][parts[2]]["global_holm_p"] = entry["holm_p"]
        elif len(parts) == 3 and exp_name == "expR9_corrections":
            target[parts[1]]["comparisons"][parts[2]]["global_holm_p"] = entry["holm_p"]


def _compact_entry(name: str, res: dict[str, Any], raw_path: Path, elapsed: float) -> dict[str, Any]:
    out = {
        k: v
        for k, v in res.items()
        if k not in ("per_seed", "per_seed_interventions", "per_scenario", "per_heldout_pair")
    }
    out["status"] = "executed"
    out["elapsed_seconds"] = elapsed
    out["raw_file"] = f"raw_results/{name}.json"
    out["raw_file_sha256"] = _sha256_file(raw_path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--low-cost-only", action="store_true")
    parser.add_argument("--llm-only", action="store_true")
    parser.add_argument("--supplemental-only", action="store_true")
    args = parser.parse_args()

    raw_dir = ROOT / "raw_results"
    raw_dir.mkdir(parents=True, exist_ok=True)
    res_path = ROOT / "RESULTS.json"

    existing: dict[str, Any] = {}
    if res_path.exists() and (args.low_cost_only or args.llm_only or args.supplemental_only):
        existing = json.loads(res_path.read_text(encoding="utf-8")).get("experiments", {})

    selected = []
    if args.supplemental_only:
        selected.extend(SUPPLEMENTAL_EXPERIMENTS)
    else:
        if not args.llm_only:
            selected.extend(LOW_COST_EXPERIMENTS)
        if not args.low_cost_only:
            selected.extend(LLM_EXPERIMENTS)

    t_global = time.perf_counter()
    all_results: dict[str, Any] = dict(existing)

    for name, mod in selected:
        t0 = time.perf_counter()
        print(f"[START] {name}...", flush=True)
        res = mod.run_experiment()
        elapsed = round(time.perf_counter() - t0, 3)
        raw_path = raw_dir / f"{name}.json"
        raw_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        all_results[name] = _compact_entry(name, res, raw_path, elapsed)
        print(f"[DONE]  {name} in {elapsed:.2f}s", flush=True)

    # Recompute global Holm-Bonferroni across all executed experiments present in all_results
    bag: dict[str, dict[str, Any]] = {}
    for name, entry in all_results.items():
        _collect_comparisons(name, entry, bag)
    global_holm = apply_holm_bonferroni(bag, p_key="sign_p")
    _write_back_global_holm(all_results, global_holm)

    not_executed = {
        "expD3_yi_9b_gpu_long_horizon": {
            "status": "not_executed",
            "reason": (
                "Local Python runtime uses torch 2.15.0+cpu (CUDA=False) with no local Yi-1.5-9B "
                "weights cached; Direction D real-LLM experiments were executed on real frozen "
                "Qwen/Qwen2.5-0.5B-Instruct (494M) on CPU instead of extrapolating to 9B."
            ),
        },
        "expD5_recurrent_latent_coconut_pretraining": {
            "status": "not_executed",
            "reason": (
                "Requires multi-GPU continual pretraining of backbone hidden-state recurrence; "
                "outside Round 10 breadth-first resource budget."
            ),
        },
    }

    payload = {
        "round": "round10_autonomous_cognition",
        "execution_metadata": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "total_run_elapsed_seconds": round(time.perf_counter() - t_global, 3),
            "n_executed_experiments": len(all_results),
            "total_global_comparisons": len(global_holm),
        },
        "experiments": all_results,
        "deferred_not_executed": not_executed,
    }
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {res_path} ({len(all_results)} executed experiments, {len(global_holm)} global comparisons).", flush=True)


if __name__ == "__main__":
    main()
