"""r1 abstract quiet-revisit simulation + historical snapshot cross-check (IDs/counts only)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import sqlite3
from typing import Any

from wave16_lib import simulate_quiet_revisit

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-db", required=True)
    ap.add_argument("--out", default=str(HERE / "diagnostics" / "r1_quiet_revisit_abstract.json"))
    args = ap.parse_args()
    sim = simulate_quiet_revisit()
    con = sqlite3.connect(f"file:{Path(args.snapshot_db).as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT tick, surfaced_ids_json, outcome_bucket, hopfield_mode, peak_residual, theta, trigger_source "
        "FROM decisions_v2 WHERE trigger_source='l18_two_axis_neural_quiet_recall' ORDER BY tick"
    ).fetchall()
    quiet = []
    for r in rows:
        quiet.append({
            "tick": int(r["tick"]), "surfaced_ids": json.loads(r["surfaced_ids_json"] or "[]"),
            "outcome_bucket": r["outcome_bucket"], "hopfield_mode": r["hopfield_mode"],
            "peak_residual": r["peak_residual"], "theta": r["theta"],
        })
    shared_pairs = []
    repeated_ids = {}
    for i, q in enumerate(quiet):
        for eid in q["surfaced_ids"]:
            repeated_ids[eid] = repeated_ids.get(eid, 0) + 1
        if i > 0:
            prev = set(quiet[i - 1]["surfaced_ids"])
            cur = set(q["surfaced_ids"])
            inter = sorted(prev & cur)
            if inter:
                shared_pairs.append({"prev_tick": quiet[i - 1]["tick"], "tick": q["tick"], "shared_ids": inter})
    hist = {
        "quiet_recall_count": len(quiet),
        "quiet_rows": quiet,
        "shared_ids_consecutive_pairs": shared_pairs,
        "repeated_surfaced_id_counts": {k: v for k, v in sorted(repeated_ids.items()) if v > 1},
        "same_id_reoffered_count": sum(v - 1 for v in repeated_ids.values() if v > 1),
        "three_same_ids_consecutive": False,
    }
    # check any triple of consecutive quiet recs sharing an id
    for i in range(len(quiet) - 2):
        a = set(quiet[i]["surfaced_ids"])
        b = set(quiet[i + 1]["surfaced_ids"])
        c = set(quiet[i + 2]["surfaced_ids"])
        if a & b & c:
            hist["three_same_ids_consecutive"] = True
    out = {
        "run_id": "wave16_causal_audit_20261225T0115Z",
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "abstract_simulation": sim,
        "historical_snapshot_cross_check": hist,
        "limits": [
            "abstract_simulation is a conditional upper-bound model, not original step_tick execution",
            "historical rows store no L18 vectors; only IDs/ticks/counts are compared",
            "r2 separately runs original step_tick in isolated temp DB",
        ],
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": args.out,
        "scenario_called_ticks": {s["scenario"]: s["called_ticks"] for s in sim["scenarios"]},
        "historical_quiet_recall_count": len(quiet),
        "historical_shared_pairs": shared_pairs,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
