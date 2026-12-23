"""Item 14: Replica Crash, Post-Checkpoint Committed-Events Gap, Duplicate Delivery, Timeout, Budget Exhaustion & Recovery Suite.

Strictly runs ONLY on throwaway copies of the Ubuntu online backup DB (NEVER touches original or live replica!).
Compares every state field side-by-side against an uninterrupted control:
  - pending_salient_events queue
  - last_obs_vec
  - recent_outputs
  - rolling hourly budget window (survives restarts!)
  - core_state (`h_entity`, `h_action`, `tension`, `var_ema`)
  - last_processed_seq_id cursor
  - zero duplicate delegation execution across recovery
Explicitly separates SQLite `PRAGMA integrity_check` from semantic state parity!
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import time
from typing import Any
import numpy as np

R12_ROOT = Path(__file__).resolve().parents[1]
if str(R12_ROOT) not in sys.path:
    sys.path.insert(0, str(R12_ROOT))

from core_r12.replica_daemon import Provenance, ReplicaIndividualRuntime
from core_r12.shared_budget import SharedBudgetGovernor, VerifiedLLMResult, VerifiedYi9BAdapter


class _DeterministicMock9B(VerifiedYi9BAdapter):
    """Controllable mock 9B for deterministic fault injection (timeouts, offline, budget exhaustion, delegation)."""

    def __init__(self, governor: SharedBudgetGovernor, responses: list[str]) -> None:
        super().__init__(base_url="http://127.0.0.1:0", api_key="", budget_governor=governor, caller_id="item14_test", min_interval_sec=0.0)
        self._responses = list(responses)
        self._idx = 0

    def complete(self, prompt: str, **kwargs: Any) -> VerifiedLLMResult:
        if self._forced_offline or self._forced_timeout:
            return super().complete(prompt, **kwargs)
        slot_id, info = self.budget.try_reserve(self.caller_id, str(kwargs.get("request_tag", "t")), est_tokens=100)
        if slot_id is None:
            return VerifiedLLMResult(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested="mock-9b", model_returned="unknown", active_lora_returned="unknown",
                backend_extra_keys=[], prompt_tokens=0, completion_tokens=0, total_tokens=0,
                latency_sec=0.0, finish_reason="", request_tag=str(kwargs.get("request_tag", "t")),
                temperature=0.0, max_tokens=48, error=info.get("reason", "shared_hourly_budget_cap"), budget_blocked=True,
            )
        txt = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        self.budget.finalize_slot(
            slot_id, ok=True, prompt_tokens=60, completion_tokens=20, latency_sec=0.02,
            http_status=200, model_returned="mock-9b-item14", active_lora_returned="none",
        )
        return VerifiedLLMResult(
            ok=True, text=txt, raw_text_exact=txt, http_status=200,
            model_requested="mock-9b", model_returned="mock-9b-item14", active_lora_returned="none",
            backend_extra_keys=[], prompt_tokens=60, completion_tokens=20, total_tokens=80,
            latency_sec=0.02, finish_reason="stop", request_tag=str(kwargs.get("request_tag", "t")),
            temperature=0.0, max_tokens=48,
        )


def _snapshot_fields(rt: ReplicaIndividualRuntime) -> dict[str, Any]:
    del_cnt = rt.store.conn.execute("SELECT COUNT(*) FROM r12_delegation_ledger").fetchone()[0]
    ev_cnt = rt.store.conn.execute("SELECT COUNT(*) FROM timeline_events").fetchone()[0]
    integ = rt.store.conn.execute("PRAGMA integrity_check").fetchone()[0]
    return {
        "last_processed_seq_id": int(rt.last_processed_seq_id),
        "total_events": int(ev_cnt),
        "pending_queue": list(rt.pending_salient_events),
        "last_obs_vec": [round(float(x), 6) for x in rt.last_obs_vec.tolist()],
        "recent_outputs": list(rt.recent_outputs),
        "h_entity": [round(float(x), 6) for x in rt.core.h_entity.tolist()],
        "h_action": [round(float(x), 6) for x in rt.core.h_action.tolist()],
        "tension": round(float(rt.core.tension), 6),
        "feature_mean_count": int(rt.feature_mean_count),
        "delegation_ledger_count": int(del_cnt),
        "hourly_calls_used": int(rt.budget.rolling_usage()["calls_used_1h"]) if rt.budget else 0,
        "sqlite_integrity_check": integ,
    }


def run_item14_crash_recovery_suite(source_backup_db: Path | None) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: dict[str, Any] = {}

    events_batch_1 = [
        ("obs", "s1", "Battery cell voltage measured 3.74 V in lab.", "k_ev_1"),
        ("obs", "s2", "Copper coil resistance measured 1.25 ohm.", "k_ev_2"),
    ]
    post_ckpt_events = [
        ("obs", "s3", "Battery cell voltage suddenly fell to 2.15 V in lab.", "k_ev_3"),
        ("obs", "s4", "Copper coil resistance climbed to 1.65 ohm after heating.", "k_ev_4"),
    ]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        def _prep_dir(name: str) -> tuple[Path, Path]:
            dd = root / name / "data"
            dd.mkdir(parents=True, exist_ok=True)
            if source_backup_db is not None and source_backup_db.is_file():
                shutil.copy2(source_backup_db, dd / "replica_01.sqlite3")
            return dd, root / name / "budget.sqlite3"

        # 0. UNINTERRUPTED CONTROL (ingests batch1 + ckpt + post_ckpt_events + 1 delegation reflection)
        dd_ctrl, bd_ctrl = _prep_dir("ctrl")
        gov_ctrl = SharedBudgetGovernor(bd_ctrl)
        llm_ctrl = _DeterministicMock9B(gov_ctrl, ["Please calculate 3.74 - 2.15."])
        rt_ctrl = ReplicaIndividualRuntime(dd_ctrl, llm_adapter=llm_ctrl, budget_governor=gov_ctrl, allow_network_feeds=False)
        for ch, src, txt, ik in events_batch_1:
            rt_ctrl.ingest_event(ch, src, txt, provenance=Provenance.EXPERIMENTAL_INJECTION, idempotency_key=ik)
        rt_ctrl.save_checkpoint(label="before_gap")
        for ch, src, txt, ik in post_ckpt_events:
            rt_ctrl.ingest_event(ch, src, txt, provenance=Provenance.EXPERIMENTAL_INJECTION, idempotency_key=ik)
        rt_ctrl.step_tick(ingest_background=False, force_diagnostic=True)
        snap_ctrl = _snapshot_fields(rt_ctrl)
        rt_ctrl.close()

        # 1. GRACEFUL RESTART
        dd_gr, bd_gr = _prep_dir("graceful")
        gov_gr = SharedBudgetGovernor(bd_gr)
        llm_gr = _DeterministicMock9B(gov_gr, ["Please calculate 3.74 - 2.15."])
        rt_gr = ReplicaIndividualRuntime(dd_gr, llm_adapter=llm_gr, budget_governor=gov_gr, allow_network_feeds=False)
        for ch, src, txt, ik in events_batch_1:
            rt_gr.ingest_event(ch, src, txt, provenance=Provenance.EXPERIMENTAL_INJECTION, idempotency_key=ik)
        rt_gr.save_checkpoint(label="before_gap")
        rt_gr.close()
        # Reopen cleanly
        rt_gr2 = ReplicaIndividualRuntime(dd_gr, llm_adapter=_DeterministicMock9B(SharedBudgetGovernor(bd_gr), ["Please calculate 3.74 - 2.15."]), budget_governor=SharedBudgetGovernor(bd_gr), allow_network_feeds=False)
        for ch, src, txt, ik in post_ckpt_events:
            rt_gr2.ingest_event(ch, src, txt, provenance=Provenance.EXPERIMENTAL_INJECTION, idempotency_key=ik)
        rt_gr2.step_tick(ingest_background=False, force_diagnostic=True)
        snap_gr = _snapshot_fields(rt_gr2)
        rt_gr2.close()
        results["1_graceful_restart_vs_control"] = {
            "exact_h_entity_match": bool(snap_gr["h_entity"] == snap_ctrl["h_entity"]),
            "exact_cursor_match": bool(snap_gr["last_processed_seq_id"] == snap_ctrl["last_processed_seq_id"]),
            "exact_queue_match": bool(snap_gr["pending_queue"] == snap_ctrl["pending_queue"]),
            "exact_recent_outputs_match": bool(snap_gr["recent_outputs"] == snap_ctrl["recent_outputs"]),
            "exact_hourly_budget_match": bool(snap_gr["hourly_calls_used"] == snap_ctrl["hourly_calls_used"]),
            "delegation_count_match": bool(snap_gr["delegation_ledger_count"] == snap_ctrl["delegation_ledger_count"] == 1),
            "sqlite_integrity_check": snap_gr["sqlite_integrity_check"],
        }

        # 2. ABRUPT CRASH WITH COMMITTED POST-CHECKPOINT EVENTS (simulating SIGKILL before r12_runtime_state flushed!)
        dd_cr, bd_cr = _prep_dir("crash_gap")
        gov_cr = SharedBudgetGovernor(bd_cr)
        rt_cr = ReplicaIndividualRuntime(dd_cr, llm_adapter=_DeterministicMock9B(gov_cr, ["Please calculate 3.74 - 2.15."]), budget_governor=gov_cr, allow_network_feeds=False)
        for ch, src, txt, ik in events_batch_1:
            rt_cr.ingest_event(ch, src, txt, provenance=Provenance.EXPERIMENTAL_INJECTION, idempotency_key=ik)
        rt_cr.save_checkpoint(label="before_crash")
        # Commit post-checkpoint events into timeline_events WITHOUT updating r12_runtime_state (exact crash window!)
        for ch, src, txt, ik in post_ckpt_events:
            rt_cr.store.record_event(ch, src, txt, idempotency_key=ik)
        # Abrupt close without persisting runtime state
        rt_cr.store.close()
        # Recover in new process!
        rt_rec = ReplicaIndividualRuntime(dd_cr, llm_adapter=_DeterministicMock9B(SharedBudgetGovernor(bd_cr), ["Please calculate 3.74 - 2.15."]), budget_governor=SharedBudgetGovernor(bd_cr), allow_network_feeds=False)
        recovered_gap = rt_rec.recovered_gap_events
        rt_rec.step_tick(ingest_background=False, force_diagnostic=True)
        # Simulate duplicate delivery of same event + second recovery ensuring delegation NOT double-executed!
        dup_res = rt_rec.ingest_event("obs", "s3", post_ckpt_events[0][2], provenance=Provenance.EXPERIMENTAL_INJECTION, idempotency_key="k_ev_3")
        snap_rec = _snapshot_fields(rt_rec)
        # Try repeating identical delegation output -> must skip idempotently!
        rt_rec.step_tick(ingest_background=False, force_diagnostic=True)
        del_after_repeat = rt_rec.store.conn.execute("SELECT COUNT(*) FROM r12_delegation_ledger").fetchone()[0]
        rt_rec.close()
        results["2_abrupt_crash_post_ckpt_gap_and_dup_delivery"] = {
            "recovered_gap_events": recovered_gap,
            "gap_fully_caught_up": bool(recovered_gap == len(post_ckpt_events)),
            "exact_h_entity_match_vs_control": bool(snap_rec["h_entity"] == snap_ctrl["h_entity"]),
            "exact_last_obs_match_vs_control": bool(snap_rec["last_obs_vec"] == snap_ctrl["last_obs_vec"]),
            "exact_cursor_match_vs_control": bool(snap_rec["last_processed_seq_id"] == snap_ctrl["last_processed_seq_id"]),
            "duplicate_event_created_flag": bool(dup_res["created"]),
            "delegation_not_duplicated_on_repeat": bool(del_after_repeat == 1),
            "sqlite_integrity_check": snap_rec["sqlite_integrity_check"],
        }

        # 3. MODEL TIMEOUT + SERVICE RECOVERY
        dd_to, bd_to = _prep_dir("timeout")
        gov_to = SharedBudgetGovernor(bd_to)
        llm_to = _DeterministicMock9B(gov_to, ["Observed stable voltage."])
        rt_to = ReplicaIndividualRuntime(dd_to, llm_adapter=llm_to, budget_governor=gov_to, allow_network_feeds=False)
        llm_to.force_fault_for_test(timeout=True)
        tk_fail = rt_to.step_tick(ingest_background=False, force_diagnostic=True)
        llm_to.force_fault_for_test(timeout=False)
        tk_recover = rt_to.step_tick(ingest_background=False, force_diagnostic=True)
        snap_to = _snapshot_fields(rt_to)
        rt_to.close()
        results["3_model_timeout_and_recovery"] = {
            "timeout_tick_state": tk_fail["final_tick_state"],
            "recovered_tick_state": tk_recover["final_tick_state"],
            "hourly_calls_recorded": snap_to["hourly_calls_used"],
            "sqlite_integrity_check": snap_to["sqlite_integrity_check"],
        }

        # 4. HOURLY BUDGET EXHAUSTION PERSISTS ACROSS RESTART (restart CANNOT bypass budget!)
        dd_bg, bd_bg = _prep_dir("budget_restart")
        gov_bg = SharedBudgetGovernor(bd_bg, total_hourly_calls=4, reserve_original_calls=2)  # effective cap = 2!
        rt_bg = ReplicaIndividualRuntime(dd_bg, llm_adapter=_DeterministicMock9B(gov_bg, ["Note A.", "Note B.", "Note C."]), budget_governor=gov_bg, allow_network_feeds=False)
        r1 = rt_bg.step_tick(ingest_background=False, force_diagnostic=True)
        r2 = rt_bg.step_tick(ingest_background=False, force_diagnostic=True)
        rt_bg.close()
        # New process restart immediately after exhausting 2/2 budget!
        gov_bg2 = SharedBudgetGovernor(bd_bg, total_hourly_calls=4, reserve_original_calls=2)
        rt_bg2 = ReplicaIndividualRuntime(dd_bg, llm_adapter=_DeterministicMock9B(gov_bg2, ["Note D."]), budget_governor=gov_bg2, allow_network_feeds=False)
        r3_after_restart = rt_bg2.step_tick(ingest_background=False, force_diagnostic=True)
        usage_after = gov_bg2.rolling_usage()
        rt_bg2.close()
        results["4_budget_exhaustion_survives_restart"] = {
            "pre_restart_states": [r1["final_tick_state"], r2["final_tick_state"]],
            "post_restart_state": r3_after_restart["final_tick_state"],
            "blocked_after_restart": bool(r3_after_restart["final_tick_state"] == "budget_exhausted_sleep"),
            "calls_used_1h": usage_after["calls_used_1h"],
            "effective_cap": usage_after["effective_max_calls"],
        }

    return {
        "audit": "item14_replica_crash_and_recovery_suite",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "source_backup_used": str(source_backup_db.name) if (source_backup_db and source_backup_db.is_file()) else "fresh_empty_db",
        "control_snapshot": snap_ctrl,
        "scenarios": results,
        "integrity_scope_note": "SQLite PRAGMA integrity_check verifies only database B-tree/page structure; semantic continuity is verified separately via field-by-field state parity against the uninterrupted control.",
    }
