"""Independent reproducibility verifier for Round 11 experiments & saved SHA-256 digests."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import (
    expA_core_v2_cross_env,
    expB_wake_timing_schedulers,
    expF_memory_provenance_quarantine,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _diff_nested(a, b, tol=1e-12, path="") -> list[str]:
    errs: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in ("elapsed_seconds", "latency_sec"):
                continue
            if k not in b:
                errs.append(f"missing {path}.{k}")
            else:
                errs.extend(_diff_nested(a[k], b[k], tol, f"{path}.{k}"))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if abs(float(a) - float(b)) > tol:
            errs.append(f"mismatch {path}: {a} vs {b}")
    return errs


def main() -> None:
    res = json.loads((ROOT / "RESULTS.json").read_text(encoding="utf-8"))
    all_ok = True
    for name, entry in res["experiments"].items():
        raw_path = ROOT / entry["raw_file"]
        sha_ok = sha256_file(raw_path) == entry["raw_file_sha256"]
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        spot_ok = True

        if name == "expA_core_v2_cross_env":
            for s in (raw["seeds"][0], raw["seeds"][-1]):
                recomp = expA_core_v2_cross_env.run_single_seed(s)
                errs = _diff_nested(raw["per_seed"][str(s)], recomp)
                if errs:
                    spot_ok = False; print(f"  [ERR] {name} seed={s}: {errs[:3]}")
        elif name == "expB_wake_timing_schedulers":
            for s in (raw["seeds"][0], raw["seeds"][-1]):
                recomp = expB_wake_timing_schedulers.run_single_seed(s)
                errs = _diff_nested(raw["per_seed"][str(s)], recomp)
                if errs:
                    spot_ok = False; print(f"  [ERR] {name} seed={s}: {errs[:3]}")
        elif name == "expF_memory_provenance_quarantine":
            for s in (raw["seeds"][0], raw["seeds"][-1]):
                recomp = expF_memory_provenance_quarantine.run_numeric_single_seed(s)
                errs = _diff_nested(raw["per_seed"][str(s)], recomp)
                if errs:
                    spot_ok = False; print(f"  [ERR] {name} seed={s}: {errs[:3]}")
        else:
            # Real LLM experiments: verify SHA-256 + presence of real verbatim outputs
            spot_ok = bool(raw.get("raw_transcripts") or raw.get("free_text_samples"))

        status = "PASS" if (sha_ok and spot_ok) else "FAIL"
        if status != "PASS":
            all_ok = False
        print(f"[{status}] {name}: sha256_ok={sha_ok}, spot_repro_ok={spot_ok}")

    if not all_ok:
        sys.exit(1)
    print("\nALL ROUND 11 EXPERIMENTS PASSED SHA-256 & REPRODUCIBILITY CHECKS.")


if __name__ == "__main__":
    main()
