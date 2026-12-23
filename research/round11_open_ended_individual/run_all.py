"""Master reproducible runner for ZeroBot-02 Round 11 experiments (Directions A-G).

Supports modular execution (`--numeric-only`, `--yi9b-only`, `--qwen-only`, or full suite),
preserving complete raw per-seed/per-scenario JSON files under `raw_results/` and assembling
`RESULTS.json` with global Holm-Bonferroni correction across all pre-registered comparisons.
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

from core.stats import apply_holm_bonferroni
from experiments import (
    expA_core_v2_cross_env,
    expB_wake_timing_schedulers,
    expC_open_ideation_and_counterexamples,
    expD_open_purpose_and_delegation,
    expE_runtime_state_llm_coupling,
    expF_memory_provenance_quarantine,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compact(name: str, res: dict[str, Any], raw_path: Path, elapsed: float) -> dict[str, Any]:
    out = {
        k: v
        for k, v in res.items()
        if k not in ("per_seed", "per_pair", "raw_transcripts", "llm_transcripts")
    }
    out["status"] = "executed"
    out["elapsed_seconds"] = elapsed
    out["raw_file"] = f"raw_results/{name}.json"
    out["raw_file_sha256"] = _sha256_file(raw_path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--numeric-only", action="store_true", help="Run Exp A, Exp B (CPU pure numeric)")
    parser.add_argument("--yi9b-only", action="store_true", help="Run Exp C, Exp D, Exp F (real live 01-ai/Yi-1.5-9B)")
    parser.add_argument("--qwen-only", action="store_true", help="Run Exp E (local frozen Qwen2.5-0.5B-Instruct)")
    args = parser.parse_args()

    raw_dir = ROOT / "raw_results"
    raw_dir.mkdir(parents=True, exist_ok=True)
    res_path = ROOT / "RESULTS.json"

    partial = args.numeric_only or args.yi9b_only or args.qwen_only
    existing: dict[str, Any] = {}
    if res_path.exists() and partial:
        existing = json.loads(res_path.read_text(encoding="utf-8")).get("experiments", {})

    selected: list[tuple[str, Any]] = []
    if not partial or args.numeric_only:
        selected.extend([
            ("expA_core_v2_cross_env", expA_core_v2_cross_env),
            ("expB_wake_timing_schedulers", expB_wake_timing_schedulers),
        ])
    if not partial or args.yi9b_only:
        selected.extend([
            ("expC_open_ideation_and_counterexamples", expC_open_ideation_and_counterexamples),
            ("expD_open_purpose_and_delegation", expD_open_purpose_and_delegation),
            ("expF_memory_provenance_quarantine", expF_memory_provenance_quarantine),
        ])
    if not partial or args.qwen_only:
        selected.extend([
            ("expE_runtime_state_llm_coupling", expE_runtime_state_llm_coupling),
        ])

    t_start = time.perf_counter()
    all_results: dict[str, Any] = dict(existing)

    for name, mod in selected:
        t0 = time.perf_counter()
        print(f"[START] {name}...", flush=True)
        res = mod.run_experiment()
        elapsed = round(time.perf_counter() - t0, 3)
        raw_path = raw_dir / f"{name}.json"
        raw_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        all_results[name] = _compact(name, res, raw_path, elapsed)
        print(f"[DONE]  {name} in {elapsed:.2f}s", flush=True)

    # Recompute global Holm-Bonferroni across all executed experiments
    bag: dict[str, dict[str, Any]] = {}
    for ename, entry in all_results.items():
        for ck, cv in entry.get("comparisons", {}).items():
            bag[f"{ename}.{ck}"] = dict(cv)
    global_holm = apply_holm_bonferroni(bag, p_key="sign_p", out_key="global_holm_p")
    for full_k, entry in global_holm.items():
        ename, ck = full_k.split(".", 1)
        all_results[ename]["comparisons"][ck]["global_holm_p"] = entry["global_holm_p"]

    payload = {
        "round": "round11_open_ended_individual",
        "execution_metadata": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_available_local": bool(torch.cuda.is_available()),
            "n_executed_experiments": len(all_results),
            "total_global_comparisons": len(global_holm),
            "run_batch_elapsed_seconds": round(time.perf_counter() - t_start, 3),
        },
        "experiments": all_results,
    }
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {res_path} ({len(all_results)} executed experiments, {len(global_holm)} global comparisons).", flush=True)


if __name__ == "__main__":
    main()
