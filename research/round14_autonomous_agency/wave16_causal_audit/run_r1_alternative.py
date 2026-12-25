"""r1 alternative mechanism / strong counterexample audit on read-only snapshot (IDs/counts only)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import sqlite3
from typing import Any

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-db", required=True)
    ap.add_argument("--out", default=str(HERE / "diagnostics" / "r1_alternative_opportunity.json"))
    args = ap.parse_args()
    con = sqlite3.connect(f"file:{Path(args.snapshot_db).as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    decisions = con.execute(
        "SELECT step_id,tick,trigger_source,outcome_bucket,surfaced_ids_json,t4_received_prompt_exact,"
        "raw_model_output_exact,program_interpretation_json,program_executed_result_json FROM decisions_v2 ORDER BY step_id"
    ).fetchall()
    events = {f"ev_{r['seq_id']}": str(r["content"]) for r in con.execute("SELECT seq_id,content FROM events_v2")}
    quiet = [r for r in decisions if r["trigger_source"] == "l18_two_axis_neural_quiet_recall"]
    reoffer_rows = 0
    reoffer_event_instances = 0
    quiet_refs = []
    for r in quiet:
        ids = json.loads(r["surfaced_ids_json"] or "[]")
        prompt = r["t4_received_prompt_exact"] or ""
        present = [i for i in ids if i in events and events[i] and events[i] in prompt]
        if present:
            reoffer_rows += 1
            reoffer_event_instances += len(present)
        quiet_refs.append({"tick": int(r["tick"]), "surfaced_ids": ids, "reoffered_in_prompt_ids": present})
    tool_calls = 0
    executed = 0
    pending_external = 0
    for r in decisions:
        try:
            pi = json.loads(r["program_interpretation_json"] or "{}")
        except Exception:
            pi = {}
        try:
            pe = json.loads(r["program_executed_result_json"] or "{}")
        except Exception:
            pe = {}
        if pi.get("is_tool_call"):
            tool_calls += 1
            if pe.get("executed"):
                executed += 1
            if pe.get("status") == "pending_unauthorized_external_agent":
                pending_external += 1
    budget_rows = int(con.execute("SELECT COUNT(*) FROM dedicated_natural_budget_v2").fetchone()[0])
    budget_ok = int(con.execute("SELECT COUNT(*) FROM dedicated_natural_budget_v2 WHERE ok=1").fetchone()[0])
    out = {
        "run_id": "wave16_causal_audit_20261225T0115Z",
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot": {
            "decisions_total": len(decisions),
            "events_total": len(events),
            "dedicated_natural_budget_rows": budget_rows,
            "dedicated_natural_budget_ok": budget_ok,
            "tool_call_decisions": tool_calls,
            "tool_calls_executed_local": executed,
            "tool_calls_pending_external_unauthorized": pending_external,
        },
        "counterexample_reoffer": {
            "quiet_recall_rows": len(quiet),
            "rows_with_surfaced_material_reappearing_in_same_prompt": reoffer_rows,
            "reoffered_material_instances": reoffer_event_instances,
            "per_row": quiet_refs,
            "interpretation": "When a quiet-recalled event appears in the same prompt, output change cannot distinguish 'still caring' from 'old material shown again'.",
        },
        "opportunity_cost_audit": {
            "source_evidence": [
                "r14_open_v2_natural_daemon.py: only one tool workbench is created per explicit tool call with resource_credits=1; no persisted single-resource ledger across calls",
                "dedicated_natural_budget_v2 tracks hourly natural model calls separately; it is not an individual resource-allocation budget",
                "OpenWorkbenchEnv tool branch handles archive/calc local lookups; no competing action cost or foregone alternative is recorded",
                "H3 partial h3c_initial=0 and h3c_receipt_controls=0; no real action/receipt result",
            ],
            "real_alternative_opportunity_cost_observed": False,
            "can_evaluate_C_or_D_autonomy": False,
            "gap": "System does not expose a real, recorded tradeoff between two feasible investments with consequences; therefore L3/C/D cannot be attributed from this archive.",
        },
        "alternative_mechanism_proposal": {
            "name": "matched_offer_persistent_resource_ledger",
            "principle": "Two feasible objects compete for one persistent credit across calls; old continuous state vs matched new material vs re-offered text are compared at the same later opportunity with identical prompt, seed, cost and budget.",
            "pre_registered_falsifiers": [
                "If same old material is re-included in prompt and choice is explained by cooldown/recency/lexical overlap, reject 'still cares'.",
                "If choice follows matched new material with equal readout and offer history, reject old-state causality.",
                "If no persistent alternative cost/real receipt exists, leave not evaluable rather than score as preference.",
                "If old-state-only swap changes allocation only when budget/cost/opportunity differ, reject.",
            ],
            "status": "proposed_not_executed_no_9B_no_new_items",
        },
        "limits": ["No new 9B run; archive only; raw texts not copied to public diagnostics."],
    }
    con.close()
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": args.out, "snapshot": out["snapshot"], "reoffer": {k: out["counterexample_reoffer"][k] for k in ("quiet_recall_rows", "rows_with_surfaced_material_reappearing_in_same_prompt", "reoffered_material_instances")}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
