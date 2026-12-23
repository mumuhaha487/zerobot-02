"""Comprehensive analyzer for all Round 13 decoupled offline 9B jobs, natural isolation telemetry, and multi-theme patterns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def analyze_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    nat = snap.get("r13_status") or {}
    off = snap.get("r13_offline_status") or {}
    off_use = (snap.get("r13_offline_usage") or {}).get("summary") or {}
    jobs = (snap.get("r13_jobs") or {}).get("jobs") or []
    bdg = (snap.get("r13_budget") or {}).get("usage") or {}

    done = [j for j in jobs if j.get("status") == "done"]
    failed = [j for j in jobs if j.get("status") == "failed"]
    pending = [j for j in jobs if j.get("status") == "pending"]
    in_flight = [j for j in jobs if j.get("status") == "in_flight"]

    # Group completed jobs cleanly by pair_id and by batch_id
    by_pair: dict[str, list[dict[str, Any]]] = {}
    by_batch_counts: dict[str, dict[str, int]] = {}
    delegation_hits = []
    voluntary_silences = []
    pre_v1_count = 0
    post_v2_count = 0
    inf_secs_v2 = []

    for j in done:
        bid = str(j.get("batch_id", ""))
        by_batch_counts.setdefault(bid, {"done": 0, "failed": 0})["done"] += 1
        rv = str(j.get("runner_version") or (j.get("receipt") or {}).get("runner_version") or "pre_amendment_v1")
        if rv == "pre_amendment_v1":
            pre_v1_count += 1
        else:
            post_v2_count += 1
            if j.get("inference_sec") is not None:
                inf_secs_v2.append(float(j["inference_sec"]))

        p = j.get("payload") or {}
        rw = j.get("receipt") or {}
        r = rw.get("receipt") or {}
        raw = str(r.get("raw_text_exact", ""))
        if rw.get("voluntary_no_action"):
            voluntary_silences.append({"job_id": j["job_id"], "raw": raw})
        dp = rw.get("delegation_parsed") or {}
        if dp.get("is_valid_request"):
            delegation_hits.append({
                "job_id": j["job_id"],
                "raw": raw,
                "parsed": dp,
                "execution": rw.get("delegation_execution"),
            })

        pid = str(p.get("pair_id") or j.get("sample_id") or "other")
        by_pair.setdefault(pid, []).append({
            "job_id": j["job_id"],
            "batch_id": bid,
            "runner": rv,
            "condition": j["condition"],
            "variant": p.get("material_variant"),
            "side": p.get("history_side"),
            "ids": p.get("retrieved_mem_ids"),
            "temp": p.get("temperature"),
            "tokens": r.get("total_tokens"),
            "inf_sec": r.get("latency_sec"),
            "raw": raw,
        })

    for j in failed:
        bid = str(j.get("batch_id", ""))
        by_batch_counts.setdefault(bid, {"done": 0, "failed": 0})["failed"] += 1

    # Acceptance Verification: Decoupling & Natural Isolation Metrics
    nat_clock = nat.get("natural_clock_telemetry") or {}
    isolation_audit = {
        "natural_daemon_version": nat.get("software_version"),
        "offline_worker_version": off.get("runner_version"),
        "offline_writes_to_natural_db": off.get("writes_to_natural_db"),
        "offline_uses_natural_hourly_budget": off.get("uses_natural_hourly_budget"),
        "natural_tick_now": (nat.get("store_summary") or {}).get("monotonic_tick"),
        "natural_mean_abs_tick_drift_sec": nat_clock.get("mean_abs_tick_drift_sec"),
        "natural_max_abs_tick_drift_sec": nat_clock.get("max_abs_tick_drift_sec"),
        "natural_mean_llm_latency_sec": nat_clock.get("mean_natural_llm_latency_sec"),
        "natural_calls_1h_untouched_by_offline": bdg.get("r13_calls_1h"),
        "natural_yield_count": off.get("natural_yield_count"),
        "offline_v2_completed": post_v2_count,
        "offline_v2_mean_inference_sec": round(sum(inf_secs_v2) / len(inf_secs_v2), 3) if inf_secs_v2 else 0.0,
        "offline_v2_total_tokens": off_use.get("total_tokens"),
        "offline_v2_http_429_count": off_use.get("http_429_count"),
        "pre_amendment_v1_preserved": pre_v1_count,
        "zero_touch_18701_llm_calls": (snap.get("orig_18701_status") or {}).get("total_llm_calls"),
        "zero_touch_18701_pid": (snap.get("orig_18701_status") or {}).get("pid"),
        "zero_touch_18702_pid": (snap.get("r12_18702_status") or {}).get("pid"),
    }

    return {
        "captured_utc": snap.get("captured_utc"),
        "counts": {
            "total": len(jobs),
            "done": len(done),
            "failed": len(failed),
            "in_flight": len(in_flight),
            "pending": len(pending),
            "pre_amendment_v1": pre_v1_count,
            "post_amendment_v2": post_v2_count,
        },
        "isolation_audit": isolation_audit,
        "by_batch_counts": by_batch_counts,
        "voluntary_silences_count": len(voluntary_silences),
        "voluntary_silences": voluntary_silences,
        "delegation_hits_count": len(delegation_hits),
        "delegation_hits": delegation_hits,
        "by_pair": by_pair,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    snap = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
    report = analyze_snapshot(snap)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "captured_utc": report["captured_utc"],
        "counts": report["counts"],
        "isolation_audit": report["isolation_audit"],
        "voluntary_silences_count": report["voluntary_silences_count"],
        "delegation_hits_count": report["delegation_hits_count"],
        "delegation_hits": report["delegation_hits"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
