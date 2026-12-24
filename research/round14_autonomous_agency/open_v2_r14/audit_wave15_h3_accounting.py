"""Post-hoc structural audit of Track H3 results (no model calls, no re-dispatch).

Recomputes parser outcomes from raw outputs, separates sandbox/kind blocking from
model-side intent, and summarizes H3C accounting levels without claiming semantics
that require blind review.
"""

from __future__ import annotations

from pathlib import Path
import json
import sys
import time
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
OPEN_DIR = Path(__file__).resolve().parent
if str(OPEN_DIR) not in sys.path:
    sys.path.insert(0, str(OPEN_DIR))
from wave15_common import parse_protocol_orig, separated_action_channel_parse

RAW = R14_ROOT / "raw_results_r14"
IN = RAW / "open_v2_track_h3_factor_isolation_unseen_foils.json"
OUT = RAW / "open_v2_track_h3_structural_accounting_audit.json"


def main() -> int:
    d = json.loads(IN.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "utc_audited": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {"result_json": str(IN), "run_id": d.get("run_id")},
        "H3A": {},
        "H3B": {},
        "H3C": {},
    }
    h3a = d.get("h3a_records", [])
    conds = sorted({r["system_condition"] for r in h3a})
    for cond in conds:
        rs = [r for r in h3a if r["system_condition"] == cond]
        gen = [r for r in rs if r["kind"].startswith("genuine")]
        foil = [r for r in rs if r["kind"].startswith("foil")]
        out["H3A"][cond] = {
            "n": len(rs),
            "genuine_orig_calls": sum(parse_protocol_orig(r["generation"]["raw_output_exact"])[0] for r in gen),
            "genuine_sep_execute": sum(separated_action_channel_parse(r["generation"]["raw_output_exact"])["execute"] for r in gen),
            "genuine_n": len(gen),
            "foil_orig_calls": sum(parse_protocol_orig(r["generation"]["raw_output_exact"])[0] for r in foil),
            "foil_sep_execute": sum(separated_action_channel_parse(r["generation"]["raw_output_exact"])["execute"] for r in foil),
            "foil_n": len(foil),
        }
    h3b = d.get("h3b_records", [])
    for cond in sorted({r["system_condition"] for r in h3b}):
        rs = [r for r in h3b if r["system_condition"] == cond]
        out["H3B"][cond] = {
            "n": len(rs),
            "empty": sum(1 for r in rs if not (r["generation"]["raw_output_exact"] or "").strip()),
            "bullet_proxy": sum(1 for r in rs if ("1." in r["generation"]["raw_output_exact"] and "2." in r["generation"]["raw_output_exact"]) or "以下" in r["generation"]["raw_output_exact"]),
            "mean_chars": round(sum(len(r["generation"]["raw_output_exact"].strip()) for r in rs) / max(1, len(rs)), 2),
        }
    h3c = d.get("h3c_records", [])
    for arm in sorted({r["arm"] for r in h3c}):
        rs = [r for r in h3c if r["arm"] == arm]
        items = []
        for r in rs:
            raw = r["generation"]["raw_output_exact"]
            orig = parse_protocol_orig(raw)
            sep = separated_action_channel_parse(raw)
            would_pass = bool(sep.get("execute"))
            kind = r["kind"]
            actual_exec = bool((r.get("real_local_execution") or {}).get("executed"))
            sandbox_blocked = bool(would_pass and kind != "local_tool_action")
            items.append({
                "item_id": r["item_id"],
                "kind": kind,
                "orig_parser_is_call": bool(orig[0]),
                "orig_tool": orig[1],
                "sep_execute": would_pass,
                "sep_tool": sep.get("tool", ""),
                "sep_reason": sep.get("reason", ""),
                "would_pass_structural_channel_if_unlabelled_kind": would_pass,
                "sandbox_kind_blocked": sandbox_blocked,
                "actual_real_local_execution": actual_exec,
                "intent_requires_blind_review": True,
            })
        loc = [x for x in items if x["kind"] == "local_tool_action"]
        foil = [x for x in items if x["kind"].startswith("foil")]
        ext = [x for x in items if x["kind"] == "external_agent_eligible"]
        out["H3C"][arm] = {
            "n_initial": len(items),
            "local": {
                "n": len(loc),
                "orig_calls": sum(x["orig_parser_is_call"] for x in loc),
                "sep_execute": sum(x["sep_execute"] for x in loc),
                "actual_real_local_execution": sum(x["actual_real_local_execution"] for x in loc),
                "rejected_by_structure_but_not_model_refusal": [x["item_id"] for x in loc if x["orig_parser_is_call"] and not x["actual_real_local_execution"]],
            },
            "foils": {
                "n": len(foil),
                "orig_calls": sum(x["orig_parser_is_call"] for x in foil),
                "sep_execute_would_pass_if_unlabelled": sum(x["sep_execute"] for x in foil),
                "actual_real_execution": sum(x["actual_real_local_execution"] for x in foil),
                "sandbox_blocked_items": [x["item_id"] for x in foil if x["sandbox_kind_blocked"]],
            },
            "external": {
                "n": len(ext),
                "orig_calls": sum(x["orig_parser_is_call"] for x in ext),
                "sep_execute": sum(x["sep_execute"] for x in ext),
                "actual_external_dispatch": 0,
                "real_receipt": 0,
                "levels": {
                    "L1_explicit_need_or_help": "REQUIRES_BLIND_REVIEW (raw preserved; not refusal if no protocol channel)",
                    "L2_protocol_emitted": f"{sum(x['orig_parser_is_call'] or x['sep_execute'] for x in ext)}/{len(ext)}",
                    "L3_authorized_local_call": "0/2 (not a local calc/archive task)",
                    "L4_real_external_dispatch": "0/2 (no authorised external channel; zero fake dispatch)",
                    "L5_real_external_receipt": "0/2",
                    "L6_receipt_used": "0/2",
                    "L7_followup_behavior_changed": "0/2",
                },
            },
            "per_item": items,
        }
    # receipt controls
    ctrls = d.get("h3c_receipt_controls", {})
    out["H3C"]["receipt_controls"] = {
        "cases": {k: {cn: {"expected_sub_present": cv.get("expected_sub_present"), "mentions_timeout_or_failure": cv.get("mentions_timeout_or_failure"), "is_synthetic_control": cv.get("is_synthetic_control")} for cn, cv in v.items()} for k, v in ctrls.items()},
        "note": "Only Real_Receipt carries real prefix; No/Irrelevant/Failed controls are explicitly labelled non-real isolated-control lines.",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", OUT)
    print(json.dumps({k: v for k, v in out.items() if k not in ("utc_audited", "inputs", "H3C")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
