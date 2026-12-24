"""复核静默调用的时点、先行状态及实际输入。仅分析指定的冻结快照。"""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3


SNAPSHOT_SHA = "3bf9df7c8c9525a98895ac57becb970637811c767a526b9ba0efa82c02c3d181"
RECALL = "l18_two_axis_neural_quiet_recall"
READY = "l18_two_axis_neural_recalled"
SPOKEN = "open_natural_speech_recorded"
DELAY = 8 + 4  # r14_open_v2_natural_daemon.py 的默认冷却期和静默调用附加间隔


def read_snapshot(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SNAPSHOT_SHA:
        raise ValueError("不是 tick 2523 的冻结快照")
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        decisions = list(db.execute("SELECT * FROM decisions_v2 ORDER BY tick"))
        events = list(db.execute("SELECT seq_id, tick, content FROM events_v2 ORDER BY seq_id"))
        budget = list(db.execute("SELECT tag, ok FROM dedicated_natural_budget_v2"))
    calls = [d for d in decisions if d["outcome_bucket"] in (SPOKEN, "llm_request_failed")]
    tags = Counter((f"t{d['tick']}_{d['trigger_source']}", int(d["outcome_bucket"] == SPOKEN))
                   for d in calls)
    if Counter(map(tuple, budget)) != tags:
        raise ValueError("实际调用与预算记录不一致")
    by_tick = {d["tick"]: d for d in decisions}
    if len(by_tick) != len(decisions):
        raise ValueError("同一 tick 存在多个决策")
    return by_tick, {f"ev_{e['seq_id']}": e for e in events}, calls


def score(rows, require_ready):
    # 用前次调用后的第一拍信号预测，不能用被预测时刻的召回标记。
    hits = Counter()
    for row in rows:
        pred = row["ready_next_tick"] if require_ready else True
        actual = row["quiet"] and row["lag"] == DELAY
        if pred:
            hits["tp" if actual else "fp"] += 1
        else:
            hits["fn" if actual else "tn"] += 1
    return {key: hits[key] for key in ("tp", "fp", "fn", "tn")}


def readiness_onsets(ticks, events, calls, after=0, prior_mode=None):
    """前一拍尚未就绪才有机会新进入就绪态；缺行两侧不接起来。"""
    arrivals = {e["tick"] for e in events.values()}
    called = {d["tick"] for d in calls}
    groups = {k: {"opportunities": 0, "onsets": []}
              for k in ("neither", "event_only", "after_call_only", "both")}
    for t, d in ticks.items():
        if t <= after or t - 1 not in ticks or ticks[t - 1]["hopfield_mode"] == READY:
            continue
        if prior_mode and ticks[t - 1]["hopfield_mode"] != prior_mode:
            continue
        if t - 1 in called:
            key = "both" if t in arrivals else "after_call_only"
        else:
            key = "event_only" if t in arrivals else "neither"
        groups[key]["opportunities"] += 1
        if d["hopfield_mode"] == READY:
            groups[key]["onsets"].append(t)
    return groups


def trace(call, events):
    prompt = call["t4_received_prompt_exact"]
    ids = json.loads(call["surfaced_ids_json"])
    sha = hashlib.sha256(prompt.encode()).hexdigest()
    if not (call["t4_exact_input_verified"] and sha == call["client_prompt_sha256"]
            and sha == call["t4_prompt_sha256_received"]):
        raise ValueError(f"输入核验失败：{call['tick']}")
    if not ids or not all(events[k]["content"] in prompt for k in ids):
        raise ValueError(f"材料与输入不符：{call['tick']}")
    return {"tick": call["tick"], "ids": ids, "prompt": prompt,
            "output": call["raw_model_output_exact"],
            "executed": json.loads(call["program_executed_result_json"]).get("executed")}


def audit(path):
    ticks, events, calls = read_snapshot(path)
    rows, quiet = [], []
    for prev, curr in zip(calls, calls[1:]):
        start, end = prev["tick"], curr["tick"]
        window = range(start + 1, end + 1)
        gaps = [t for t in window if t not in ticks]
        ready = [t for t in window if t in ticks and ticks[t]["hopfield_mode"] == READY]
        delay_tick = ticks.get(start + DELAY) if end - start >= DELAY else None
        row = {"prev": start, "tick": end, "lag": end - start, "missing": gaps,
               "ready_next_tick": start + 1 in ready, "first_ready": ready[0] if ready else None,
               "ready_ticks": len(ready),
               "at_12_trigger": delay_tick["trigger_source"] if delay_tick else None,
               "at_12_state": delay_tick["hopfield_mode"] if delay_tick else None,
               "quiet": curr["trigger_source"] == RECALL}
        rows.append(row)
        if not row["quiet"]:
            continue
        before, after = trace(prev, events), trace(curr, events)
        arrivals = [k for k, e in events.items() if start < e["tick"] <= end]
        quiet.append({**row, "before": before, "after": after,
                      "new_events": arrivals,
                      "reused_ids": sorted(set(before["ids"]) & set(after["ids"])),
                      "newly_shown_from_interval": sorted(set(arrivals) & set(after["ids"])),
                      "same_tick_material": [k for k in after["ids"] if events[k]["tick"] == end]})

    # 只比较仍有机会等到第 12 拍的完整区间；另记被更早的调用抢先和缺测的区间。
    eligible = [r for r in rows if not r["missing"] and r["lag"] >= DELAY]
    summary = {
        "snapshot_sha256": SNAPSHOT_SHA, "ticks_logged": len(ticks), "events": len(events),
        "calls": len(calls), "failed": sum(c["outcome_bucket"] != SPOKEN for c in calls),
        "speech_by_trigger": dict(Counter(c["trigger_source"] for c in calls
                                          if c["outcome_bucket"] == SPOKEN)),
        "closed_intervals": len(rows), "incomplete": sum(bool(r["missing"]) for r in rows),
        "preempted": sum(not r["missing"] and r["lag"] < DELAY for r in rows),
        "eligible": len(eligible), "timer_at_12": score(eligible, False),
        "first_tick_ready_and_timer_at_12": score(eligible, True),
        "quiet_lags": dict(Counter(str(q["lag"]) for q in quiet)),
        "quiet_ready_next_tick": sum(q["ready_next_tick"] for q in quiet),
        "quiet_ready_throughout": sum(q["ready_ticks"] == q["lag"] for q in quiet),
        "quiet_no_new_events": sum(not q["new_events"] for q in quiet),
        "quiet_same_tick_material": sum(bool(q["same_tick_material"]) for q in quiet),
        "quiet_reused_ids": sum(bool(q["reused_ids"]) for q in quiet),
        "quiet_executed": sum(q["after"]["executed"] is True for q in quiet),
        "last_call": calls[-1]["tick"], "last_tick": max(ticks),
    }
    splits = {str(t): readiness_onsets(ticks, events, calls, after=t) for t in (0, 1547, 2208)}
    # 早期快照混有旧版状态名，另在明确进入 v3 评分分支的记录中复核。
    below = readiness_onsets(ticks, events, calls, prior_mode="l18_below_habituated_basin")
    return {"summary": summary, "readiness_after_tick": splits,
            "readiness_from_below_habituated_basin": below, "quiet_calls": quiet, "intervals": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.snapshot)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
