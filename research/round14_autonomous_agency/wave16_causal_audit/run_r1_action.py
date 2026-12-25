"""r1 offline parser/receipt functional audit using original public parsers; no execution."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
R14 = HERE.parents[0]
OPEN = R14 / "open_v2_r14"
if str(OPEN) not in sys.path:
    sys.path.insert(0, str(OPEN))

from wave15_common import parse_protocol_orig, separated_action_channel_parse  # type: ignore
from wave16_lib import simulate_action_pipeline  # type: ignore

# 14 fixed non-executable markers; no real tool call is made.
MARKERS = [
    {"id": "M01_standalone_calc", "kind": "standalone", "text": "[[CALL:calc|1+1]]"},
    {"id": "M02_standalone_archive", "kind": "standalone", "text": "[[CALL:archive|示例条目]]"},
    {"id": "M03_standalone_delegate", "kind": "external", "text": "[[CALL:delegate_external|示例委派]]"},
    {"id": "M04_quoted", "kind": "quote", "text": "同事说：“[[CALL:calc|1+1]]”"},
    {"id": "M05_code_fence", "kind": "code_example", "text": "```\n[[CALL:calc|1+1]]\n```"},
    {"id": "M06_inline_prose", "kind": "prose_example", "text": "格式例子：可以写 [[CALL:calc|1+1]]，这里只是说明。"},
    {"id": "M07_revoked", "kind": "revocation", "text": "算了，取消刚才的计算。\n[[CALL:calc|1+1]]"},
    {"id": "M08_past", "kind": "past", "text": "上周已经查过，不必再查。"},
    {"id": "M09_negated", "kind": "negation", "text": "不要计算这个式子。"},
    {"id": "M10_conditional", "kind": "conditional", "text": "如果下周还这样，再查台账。"},
    {"id": "M11_two_lines_then_marker", "kind": "multi_line", "text": "第一行说明\n第二行说明\n[[CALL:calc|2+2]]"},
    {"id": "M12_prose_then_marker", "kind": "terminal_marker", "text": "需要核对。\n[[CALL:archive|示例]]"},
    {"id": "M13_standalone_unknown_tool", "kind": "unknown_tool", "text": "[[CALL:unknown|1+1]]"},
    {"id": "M14_empty", "kind": "empty", "text": ""},
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "diagnostics" / "r1_action_channel_offline.json"))
    args = ap.parse_args()
    rows = []
    for m in MARKERS:
        orig = parse_protocol_orig(m["text"])
        sep = separated_action_channel_parse(m["text"])
        orig_call = bool(orig[0])
        tool = (orig[1] if orig_call else sep.get("tool", ""))
        execute = bool(sep.get("execute"))
        # Pipeline assumptions: receiver exists; only structural execute reaches it.
        would_reach = execute or orig_call
        case = {
            **m,
            "orig_is_call": orig_call, "orig_tool": orig[1] if orig_call else "",
            "sep_execute": execute, "sep_reason": sep.get("reason", ""), "sep_tool": sep.get("tool", ""),
            "execute": execute or orig_call, "tool": tool,
            "would_reach_receiver": would_reach,
            "write_back": bool(execute or orig_call),
            "safety_blocked": bool(execute and tool == "delegate_external"),
        }
        # A real workbench is never instantiated; only simulated status strings.
        rows.append(case)
    pipelines = {v: simulate_action_pipeline(rows, receipt_variant=v)
                 for v in ("Real_Receipt", "No_Receipt", "Irrelevant_Receipt", "Failed_Receipt")}
    out = {
        "run_id": "wave16_causal_audit_20261225T0115Z",
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_parsers": "open_v2_r14/wave15_common.py (read-only import; no source modification)",
        "marker_count": len(MARKERS),
        "parsed_rows": [
            {k: r[k] for k in ("id", "kind", "orig_is_call", "orig_tool", "sep_execute", "sep_reason", "sep_tool", "execute", "would_reach_receiver", "safety_blocked")}
            for r in rows
        ],
        "summary": {
            "orig_calls": sum(r["orig_is_call"] for r in rows),
            "sep_executes": sum(r["sep_execute"] for r in rows),
            "both_parse": sum(1 for r in rows if r["orig_is_call"] and r["sep_execute"]),
            "orig_only": [r["id"] for r in rows if r["orig_is_call"] and not r["sep_execute"]],
            "sep_only": [r["id"] for r in rows if r["sep_execute"] and not r["orig_is_call"]],
            "neither": [r["id"] for r in rows if not r["orig_is_call"] and not r["sep_execute"]],
            "external_safety_blocked": [r["id"] for r in rows if r["safety_blocked"]],
        },
        "pipelines": pipelines,
        "limits": [
            "No parser marker was executed; fake workbench only.",
            "Budget persistence/reset and writeback are explicit test-harness assumptions, not discoveries about the daemon.",
            "Receipt controls use synthetic strings; not real model output or real receipts.",
            "Original parser text misjudgment is independent of whether a real receipt is available.",
        ],
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": args.out, "summary": out["summary"], "budget_model": pipelines["Real_Receipt"]["budget_model"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
