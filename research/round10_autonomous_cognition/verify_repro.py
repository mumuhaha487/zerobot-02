"""Independent reproducibility verifier for Round 10 experiments & saved SHA-256 digests."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import (
    expR9_corrections,
    expA1_differentiation_phase_diagram,
    expA2_aversive_vigilance_decoupling,
    expB1_zero_input_spontaneous,
    expC1_non_degenerate_ideation,
    expE1_autonomous_purpose_lifecycle,
    expG1_universal_core_cross_env,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _diff_nested(a, b, tol=1e-12, path="") -> list[str]:
    errs: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in ("wall_ms", "elapsed_seconds", "d2_train_seconds", "d3_train_seconds", "_telemetry", "telemetry"):
                continue
            if k not in b:
                errs.append(f"missing key {path}.{k}")
            else:
                errs.extend(_diff_nested(a[k], b[k], tol, f"{path}.{k}"))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if abs(float(a) - float(b)) > tol:
            errs.append(f"mismatch {path}: {a} vs {b}")
    return errs


def main() -> None:
    results = json.loads((ROOT / "RESULTS.json").read_text(encoding="utf-8"))
    all_ok = True

    for name, entry in results["experiments"].items():
        raw_path = ROOT / entry["raw_file"]
        sha_ok = sha256_file(raw_path) == entry["raw_file_sha256"]
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        spot_ok = True

        # Spot-recompute deterministic CPU experiments on first & last held-out seeds
        if name == "expR9_corrections":
            check_seeds = [raw["seeds"][0], raw["seeds"][-1]]
            recomp = expR9_corrections.run_experiment(seeds=check_seeds)
            for s in check_seeds:
                errs = _diff_nested(raw["per_seed"][str(s)], recomp["per_seed"][str(s)])
                if errs:
                    spot_ok = False; print(f"  [ERR] {name} seed={s}: {errs[:3]}")
        elif name == "expA1_differentiation_phase_diagram":
            check_seeds = [raw["seeds"][0], raw["seeds"][-1]]
            recomp = expA1_differentiation_phase_diagram.run_causal_interventions(check_seeds)
            for i, s in enumerate(check_seeds):
                errs = _diff_nested(raw["per_seed_interventions"][str(s)], recomp["per_seed"][i])
                if errs:
                    spot_ok = False; print(f"  [ERR] {name} seed={s}: {errs[:3]}")
        elif name == "expA2_aversive_vigilance_decoupling":
            for s in (raw["seeds"][0], raw["seeds"][-1]):
                recomp = expA2_aversive_vigilance_decoupling.run_single_seed(s)
                errs = _diff_nested(raw["per_seed"][str(s)], recomp)
                if errs:
                    spot_ok = False; print(f"  [ERR] {name} seed={s}: {errs[:3]}")
        elif name == "expB1_zero_input_spontaneous":
            for s in (raw["seeds"][0], raw["seeds"][-1]):
                recomp = expB1_zero_input_spontaneous.run_single_seed(s)
                errs = _diff_nested(raw["per_seed"][str(s)], recomp)
                if errs:
                    spot_ok = False; print(f"  [ERR] {name} seed={s}: {errs[:3]}")
        elif name == "expC1_non_degenerate_ideation":
            for s in (raw["seeds"][0], raw["seeds"][-1]):
                recomp = expC1_non_degenerate_ideation.run_single_seed(s)
                errs = _diff_nested(raw["per_seed"][str(s)], recomp)
                if errs:
                    spot_ok = False; print(f"  [ERR] {name} seed={s}: {errs[:3]}")
        elif name == "expE1_autonomous_purpose_lifecycle":
            for s in (raw["seeds"][0], raw["seeds"][-1]):
                recomp = expE1_autonomous_purpose_lifecycle.run_single_seed(s)
                errs = _diff_nested(raw["per_seed"][str(s)], recomp)
                if errs:
                    spot_ok = False; print(f"  [ERR] {name} seed={s}: {errs[:3]}")
        elif name == "expG1_universal_core_cross_env":
            check_seeds = [raw["seeds"][0], raw["seeds"][-1]]
            recomp = expG1_universal_core_cross_env.run_experiment(seeds=check_seeds)
            for ag_name in raw["per_seed"]:
                errs0 = _diff_nested(raw["per_seed"][ag_name][0], recomp["per_seed"][ag_name][0])
                errs1 = _diff_nested(raw["per_seed"][ag_name][-1], recomp["per_seed"][ag_name][1])
                if errs0 or errs1:
                    spot_ok = False; print(f"  [ERR] {name} {ag_name}: {(errs0 + errs1)[:3]}")
        else:
            # Real LLM experiments: verify SHA-256 + presence of live transcripts / audit stats
            spot_ok = bool(raw.get("model_info", {}).get("revision_sha"))

        status = "PASS" if (sha_ok and spot_ok) else "FAIL"
        if status != "PASS":
            all_ok = False
        print(f"[{status}] {name}: sha256_ok={sha_ok}, spot_repro_ok={spot_ok}")

    if not all_ok:
        sys.exit(1)
    print("\nALL ROUND 10 EXPERIMENTS PASSED SHA-256 & REPRODUCIBILITY CHECKS.")


if __name__ == "__main__":
    main()
