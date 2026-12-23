"""Round 12 reproducibility, SHA-256 integrity, and blind/unblind 1-to-1 reconciliation verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

R12_ROOT = Path(__file__).resolve().parent
if str(R12_ROOT) not in sys.path:
    sys.path.insert(0, str(R12_ROOT))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    res_path = R12_ROOT / "RESULTS_R12.json"
    if not res_path.is_file():
        print("[FAIL] RESULTS_R12.json not found.")
        return 1
    results = json.loads(res_path.read_text(encoding="utf-8"))
    ok_all = True

    for name, entry in results.get("artifacts", {}).items():
        fp = R12_ROOT / entry["file"]
        if not fp.is_file():
            print(f"[FAIL] Missing artifact: {entry['file']}")
            ok_all = False
            continue
        actual_sha = sha256_file(fp)
        sha_ok = (actual_sha == entry["sha256"])
        print(f"[{'PASS' if sha_ok else 'FAIL'}] {name}: sha256_ok={sha_ok} ({actual_sha[:16]})")
        if not sha_ok:
            ok_all = False

    # Reconcile BLIND_REVIEW_PACK.json <-> UNBLIND_MAP_AND_EVIDENCE_INDEX.json 1-to-1!
    blind_p = R12_ROOT / "BLIND_REVIEW_PACK.json"
    unblind_p = R12_ROOT / "UNBLIND_MAP_AND_EVIDENCE_INDEX.json"
    if blind_p.is_file() and unblind_p.is_file():
        blind = json.loads(blind_p.read_text(encoding="utf-8"))
        unblind = json.loads(unblind_p.read_text(encoding="utf-8"))
        b_samples = blind.get("samples", [])
        u_entries = unblind.get("entries", [])
        b_map = {s["sample_id"]: s["content_checksum"] for s in b_samples}
        u_map = {e["sample_id"]: e["content_checksum"] for e in u_entries}
        reconciled = (len(b_samples) == len(u_entries) and b_map == u_map)
        # Verify ZERO leakage of forbidden keys in BLIND_REVIEW_PACK.json!
        forbidden_blind_keys = {"arm_or_strategy", "source_experiment", "policy", "score", "author_interpretation", "trigger_source"}
        leak_found = any(forbidden_blind_keys.intersection(s.keys()) for s in b_samples)
        reconcile_ok = reconciled and (not leak_found)
        print(f"[{'PASS' if reconcile_ok else 'FAIL'}] blind_unblind_reconciliation: count={len(b_samples)}, exact_1to1={reconciled}, zero_blind_leak={not leak_found}")
        if not reconcile_ok:
            ok_all = False
    else:
        print("[FAIL] Missing BLIND_REVIEW_PACK.json or UNBLIND_MAP_AND_EVIDENCE_INDEX.json")
        ok_all = False

    # Spot deterministic repro check on Item 6 & Item 13 fix_C + fix_D
    from experiments_r12.exp_item5_6_7_memory_flow import run_item6_embedding_audit
    from experiments_r12.exp_item13_r11_gap_fixes import run_fix_C, run_fix_D

    saved_567 = json.loads((R12_ROOT / "raw_results_r12" / "items_5_6_7_memory_flow.json").read_text(encoding="utf-8"))
    saved_13 = json.loads((R12_ROOT / "raw_results_r12" / "item13_r11_gap_fixes.json").read_text(encoding="utf-8"))
    re6 = run_item6_embedding_audit()["summary_by_probe"]
    reC = run_fix_C()["incoherent_word_salad_false_positive_rate"]
    reD = run_fix_D()["edge_case_accuracy"]
    spot_ok = (
        re6 == saved_567["item6"]["summary_by_probe"]
        and reC == saved_13["fix_C"]["incoherent_word_salad_false_positive_rate"]
        and reD == saved_13["fix_D"]["edge_case_accuracy"]
    )
    print(f"[{'PASS' if spot_ok else 'FAIL'}] deterministic_spot_repro: ok={spot_ok}")
    if not spot_ok:
        ok_all = False

    print("\nALL ROUND 12 VERIFICATION CHECKS PASSED." if ok_all else "\nROUND 12 VERIFICATION FAILED.")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
