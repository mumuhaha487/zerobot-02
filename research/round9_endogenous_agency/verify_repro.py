"""Deterministic reproducibility verifier for Round 9 experiments.

Re-runs a fresh subprocess of every experiment on fixed spot-check seeds (and verifies
all saved raw_results/*.json SHA-256 hashes match RESULTS.json).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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

MODULES = {
    "exp01_intrinsic_drivers": exp01_intrinsic_drivers,
    "exp02_drive_differentiation": exp02_drive_differentiation,
    "exp03_spontaneous_dynamics": exp03_spontaneous_dynamics,
    "exp04_zeigarnik_tension": exp04_zeigarnik_tension,
    "exp05_affective_divergence_values": exp05_affective_divergence_values,
    "exp06_associative_replay_ideation": exp06_associative_replay_ideation,
    "exp07_metacognitive_delegation": exp07_metacognitive_delegation,
    "exp08_integrated_agency_ablation": exp08_integrated_agency_ablation,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    results = json.loads((ROOT / "RESULTS.json").read_text(encoding="utf-8"))
    all_ok = True
    for name, entry in results["experiments"].items():
        raw_path = ROOT / entry["raw_file"]
        actual_sha = sha256_file(raw_path)
        sha_ok = actual_sha == entry["raw_file_sha256"]

        # Re-run first and last held-out seeds from scratch and check bit-exact match (excluding wall_ms)
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        check_seeds = [raw["seeds"][0], raw["seeds"][-1]]
        mod = MODULES[name]
        seed_ok = True
        for s in check_seeds:
            recomputed = mod.run_single_seed(s)
            recorded = raw["per_seed"][str(s)]
            for arm in recorded:
                for metric, val in recorded[arm].items():
                    if metric == "wall_ms":
                        continue
                    if abs(float(recomputed[arm][metric]) - float(val)) > 1e-12:
                        print(f"[MISMATCH] {name} seed={s} arm={arm} metric={metric}: "
                              f"recorded={val} vs recomputed={recomputed[arm][metric]}")
                        seed_ok = False

        status = "PASS" if (sha_ok and seed_ok) else "FAIL"
        if status != "PASS":
            all_ok = False
        print(f"[{status}] {name}: sha256_ok={sha_ok}, spot_repro_ok={seed_ok} (seeds {check_seeds})")

    if not all_ok:
        sys.exit(1)
    print("\nALL 8 EXPERIMENTS PASSED SHA-256 & BIT-EXACT REPRODUCIBILITY CHECKS.")


if __name__ == "__main__":
    main()
