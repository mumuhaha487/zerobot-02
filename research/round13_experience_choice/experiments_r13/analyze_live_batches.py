"""Objective, non-evaluative live batch summarizer for Round 13 completed 9B calls.

Separates:
  - Live measured 9B completions (verbatim raw text, exact tokens, latency, model/LoRA returned)
  - Induced (`F4_invited_note`) vs Non-induced (`F1`, `F2`, `F3`) formats
  - Natural observation track vs Pre-approved experiment queue vs Connectivity test
  - Pending real-time queue slots and wall-clock milestones
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def summarize_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    st = snap.get("r13_status") or {}
    bdg = (snap.get("r13_budget") or {}).get("usage") or {}
    jobs = (snap.get("r13_jobs") or {}).get("jobs") or []
    decs = snap.get("r13_non_idle_decisions_all") or (snap.get("r13_decisions") or {}).get("decisions") or []

    done_jobs = [j for j in jobs if j.get("status") == "done"]
    failed_jobs = [j for j in jobs if j.get("status") == "failed"]
    pending_jobs = [j for j in jobs if j.get("status") == "pending"]
    recon_jobs = [j for j in jobs if j.get("status") == "unknown_reconcile_required"]

    by_batch: dict[str, list[dict[str, Any]]] = {}
    for j in done_jobs:
        rec_wrap = j.get("receipt") or {}
        rec = rec_wrap.get("receipt") or {}
        payload = j.get("payload") or {}
        by_batch.setdefault(str(j.get("batch_id")), []).append({
            "job_id": j.get("job_id"),
            "condition": j.get("condition"),
            "format": j.get("expression_format"),
            "is_induced": bool(payload.get("is_induced", False)),
            "pair_id": payload.get("pair_id"),
            "history_side": payload.get("history_side"),
            "material_variant": payload.get("material_variant"),
            "retrieved_mem_ids": payload.get("retrieved_mem_ids"),
            "prompt_sha256": payload.get("prompt_sha256"),
            "tokens": rec.get("total_tokens"),
            "latency_sec": rec.get("latency_sec"),
            "model_returned": rec.get("model_returned"),
            "active_lora": rec.get("active_lora_returned"),
            "raw_text": rec.get("raw_text_exact"),
            "voluntary_no_action": rec_wrap.get("voluntary_no_action"),
            "delegation_valid": bool((rec_wrap.get("delegation_parsed") or {}).get("is_valid_request", False)),
        })

    # Natural observation decision bucket counts
    bucket_counts: dict[str, int] = {}
    natural_llm_calls = []
    for d in decs:
        b = str(d.get("outcome_bucket", "unknown"))
        bucket_counts[b] = bucket_counts.get(b, 0) + 1
        if b in ("visible_output_recorded", "model_voluntary_no_action", "post_filter_intercepted", "delegation_executed_local", "delegation_intent_only"):
            act = json.loads(d.get("actual_choice_json") or "{}")
            vis = json.loads(d.get("visible_materials_json") or "{}")
            natural_llm_calls.append({
                "step_id": d.get("step_id"),
                "tick": d.get("tick"),
                "trigger_source": d.get("trigger_source"),
                "outcome_bucket": b,
                "selected_ids": vis.get("selected_ids"),
                "raw_output": act.get("raw_output"),
                "model_returned": act.get("model_returned"),
                "active_lora": act.get("active_lora"),
            })

    return {
        "captured_utc": snap.get("captured_utc"),
        "r13_runtime": {
            "software_version": st.get("software_version"),
            "pid": st.get("pid"),
            "process_start_count": st.get("process_start_count"),
            "restored_from_ckpt_id": st.get("restored_from_ckpt_id"),
            "real_calendar_seconds": st.get("real_calendar_seconds"),
            "cumulative_alive_seconds": st.get("cumulative_alive_seconds"),
            "monotonic_tick": (st.get("store_summary") or {}).get("monotonic_tick"),
            "experience_events": (st.get("store_summary") or {}).get("experience_events_count"),
            "ops_telemetry": (st.get("store_summary") or {}).get("ops_telemetry_count"),
            "connectivity_verified": st.get("connectivity_verified"),
            "verified_model_id": st.get("verified_model_id"),
            "verified_active_lora": st.get("verified_active_lora"),
        },
        "zero_touch_siblings": {
            "orig_18701_pid": (snap.get("orig_18701_status") or {}).get("pid"),
            "orig_18701_tick": ((snap.get("orig_18701_status") or {}).get("store_summary") or {}).get("monotonic_tick"),
            "orig_18701_llm_calls": (snap.get("orig_18701_status") or {}).get("total_llm_calls"),
            "orig_18701_real_uptime_s": (snap.get("orig_18701_status") or {}).get("real_uptime_seconds"),
            "r12_18702_pid": (snap.get("r12_18702_status") or {}).get("pid"),
            "r12_18702_tick": ((snap.get("r12_18702_status") or {}).get("store_summary") or {}).get("monotonic_tick"),
            "r12_18702_calls_1h": ((snap.get("r12_18702_status") or {}).get("shared_budget") or {}).get("calls_used_1h"),
            "r12_18702_calendar_s": (snap.get("r12_18702_status") or {}).get("replica_calendar_seconds"),
        },
        "shared_budget": bdg,
        "queue_counts": {
            "total": len(jobs),
            "done": len(done_jobs),
            "failed": len(failed_jobs),
            "pending": len(pending_jobs),
            "unknown_reconcile_required": len(recon_jobs),
        },
        "natural_decision_buckets_recent50": bucket_counts,
        "natural_llm_calls": natural_llm_calls,
        "completed_by_batch": by_batch,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    args = parser.parse_args()
    snap = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
    print(json.dumps(summarize_snapshot(snap), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
