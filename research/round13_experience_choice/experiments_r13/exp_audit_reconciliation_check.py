"""Automated integrity & zero-leak verifier for all frozen Round 13 audit packs (`audit/<batch>/blind.jsonl` & `map.jsonl`)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

R13_ROOT = Path(__file__).resolve().parents[1]
MIRROR_ROOT = Path(r"D:\project\ZeroBot-R13-audit")
FORBIDDEN_BLIND_KEYS = {
    "condition", "expression_format", "is_induced_expression", "history_side",
    "material_variant", "policy", "score", "retrieved_mem_ids", "group_id", "batch_id",
}
PRIVATE_LEAK_RE = re.compile(r"(?:192\.168\.\d+\.\d+|/home/[A-Za-z0-9_.-]+|C:\\Users\\[A-Za-z0-9_.-]+|sk-[A-Za-z0-9]{20,})")


def verify_all_batches() -> dict[str, object]:
    audit_root = R13_ROOT / "audit"
    batches = sorted(p for p in audit_root.iterdir() if p.is_dir()) if audit_root.is_dir() else []
    seen_ids: set[str] = set()
    report = {"batches_checked": [], "all_ok": True, "errors": []}

    for bdir in batches:
        bname = bdir.name
        bf, mf = bdir / "blind.jsonl", bdir / "map.jsonl"
        if not bf.is_file() or not mf.is_file():
            report["all_ok"] = False
            report["errors"].append(f"{bname}: missing blind.jsonl or map.jsonl")
            continue

        b_raw = bf.read_text(encoding="utf-8")
        m_raw = mf.read_text(encoding="utf-8")
        if PRIVATE_LEAK_RE.search(b_raw) or PRIVATE_LEAK_RE.search(m_raw):
            report["all_ok"] = False
            report["errors"].append(f"{bname}: private path/IP/secret leak detected")

        b_rows = [json.loads(ln) for ln in b_raw.splitlines() if ln.strip()]
        m_rows = [json.loads(ln) for ln in m_raw.splitlines() if ln.strip()]
        b_ids = [r["sample_id"] for r in b_rows]
        m_ids = [r["sample_id"] for r in m_rows]

        if len(b_rows) != len(m_rows) or b_ids != m_ids:
            report["all_ok"] = False
            report["errors"].append(f"{bname}: 1-to-1 ID mismatch blind={len(b_rows)} map={len(m_rows)}")

        for r in b_rows:
            leaked = FORBIDDEN_BLIND_KEYS & set(r.keys())
            if leaked:
                report["all_ok"] = False
                report["errors"].append(f"{bname}/{r['sample_id']}: forbidden blind keys {sorted(leaked)}")
            if r["sample_id"] in seen_ids:
                report["all_ok"] = False
                report["errors"].append(f"{bname}: duplicate sample_id {r['sample_id']}")
            seen_ids.add(r["sample_id"])

        # Mirror check
        m_bf = MIRROR_ROOT / bname / "blind.jsonl"
        m_mf = MIRROR_ROOT / bname / "map.jsonl"
        mirror_match = (
            m_bf.is_file() and m_mf.is_file()
            and m_bf.read_text(encoding="utf-8") == b_raw
            and m_mf.read_text(encoding="utf-8") == m_raw
        )
        if not mirror_match:
            report["all_ok"] = False
            report["errors"].append(f"{bname}: local ZeroBot-R13-audit mirror mismatch")

        report["batches_checked"].append({
            "batch": bname,
            "n_rows": len(b_rows),
            "completed": sum(1 for r in b_rows if str(r.get("call_state", "")).startswith("completed_9b")),
            "pending": sum(1 for r in b_rows if str(r.get("call_state", "")).startswith("not_yet_executed")),
            "mirror_exact_match": mirror_match,
        })

    report["total_unique_sample_ids"] = len(seen_ids)
    return report


def main() -> int:
    res = verify_all_batches()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
