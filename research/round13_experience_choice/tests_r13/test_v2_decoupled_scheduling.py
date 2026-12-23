"""Unit tests for Round 13 Amendment 01 (v2) — Atomic Claim, Live-PID Reconciliation, Natural Priority & Zero Writeback."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import unittest

R13_ROOT = Path(__file__).resolve().parents[1]
if str(R13_ROOT) not in sys.path:
    sys.path.insert(0, str(R13_ROOT))

from core_r13.budget_v13 import (
    LocalBackendPriorityCoordinator,
    OfflineUsageLedgerV13,
    SharedBudgetGovernorV13,
    VerifiedLLMReceipt,
)
from core_r13.channel_store import ChannelSeparatedStore
from core_r13.offline_queue_worker import DecoupledOfflineQueueWorker
from core_r13.persistent_queue import PersistentJobQueueV13, make_worker_id


class _FakeOfflineClient:
    def __init__(self, ledger: OfflineUsageLedgerV13, coord: LocalBackendPriorityCoordinator, *, delay: float = 0.05) -> None:
        self.usage_ledger = ledger
        self.priority_coordinator = coord
        self.delay = delay
        self.natural_yield_count = 0
        self.calls: list[str] = []

    def complete_offline(self, prompt: str, *, attempt_id: str, job_id: str, batch_id: str, condition: str, enqueued_at, claimed_at, on_sent=None, **kw):
        sent_at = time.time()
        self.usage_ledger.record_start(
            attempt_id=attempt_id, job_id=job_id, worker_id="fake_w", batch_id=batch_id, condition=condition,
            enqueued_at=enqueued_at, claimed_at=claimed_at, sent_at=sent_at, wait_reason="none", model_requested="fake-9b",
        )
        if callable(on_sent):
            on_sent(sent_at, "none")
        time.sleep(self.delay)
        self.calls.append(job_id)
        comp_at = time.time()
        rec = VerifiedLLMReceipt(
            ok=True, text="fake reply", raw_text_exact="fake reply", http_status=200,
            model_requested="fake-9b", model_returned="fake-9b", active_lora_returned="v18",
            adapter_slot_returned="soul", backend_extra_keys=[], prompt_tokens=20, completion_tokens=10,
            total_tokens=30, latency_sec=round(comp_at - sent_at, 3), finish_reason="stop",
            request_tag=f"offline:{batch_id}:{condition}", expression_format="F3", temperature=0.0,
            max_tokens=64, prompt_sent_exact=prompt, stop_sequences=[],
        )
        timing = {
            "enqueued_at": enqueued_at, "claimed_at": claimed_at, "sent_at": sent_at,
            "completed_at": comp_at, "inference_sec": rec.latency_sec,
            "queue_wait_sec": round(max(0.0, sent_at - float(enqueued_at or sent_at)), 3), "wait_reason": "none",
        }
        return rec, timing


class TestV2DecoupledScheduling(unittest.TestCase):
    def test_01_atomic_multi_worker_claim_race_zero_double_dispatch(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            qpath = Path(td) / "q.sqlite3"
            q0 = PersistentJobQueueV13(qpath)
            for i in range(6):
                q0.enqueue(
                    job_id=f"J_{i}", batch_id="B1", group_id="G1", code_version="v2",
                    sample_id=f"S_{i}", condition="C", expression_format="F3", priority=i,
                    payload={"prompt_sent_exact": f"p_{i}"},
                )
            q0.close()

            claimed_all: list[str] = []
            lock = threading.Lock()

            def _worker(idx: int) -> None:
                q = PersistentJobQueueV13(qpath)
                try:
                    wid = make_worker_id(f"w{idx}")
                    while True:
                        j = q.claim_next_pending(worker_id=wid)
                        if j is None:
                            break
                        with lock:
                            claimed_all.append(j["job_id"])
                finally:
                    q.close()

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            # Exactly 6 unique claims, ZERO duplicates!
            self.assertEqual(len(claimed_all), 6)
            self.assertEqual(len(set(claimed_all)), 6)

    def test_02_live_pid_protection_vs_dead_pid_reconciliation_and_no_done_overwrite(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            qpath = Path(td) / "q.sqlite3"
            q = PersistentJobQueueV13(qpath)
            q.enqueue(job_id="J_LIVE", batch_id="B", group_id="G", code_version="v2", sample_id="S1", condition="C", expression_format="F3", priority=1, payload={"prompt_sent_exact": "p1"})
            q.enqueue(job_id="J_DEAD", batch_id="B", group_id="G", code_version="v2", sample_id="S2", condition="C", expression_format="F3", priority=2, payload={"prompt_sent_exact": "p2"})

            live_wid = make_worker_id("live")  # encodes current living PID!
            dead_wid = f"dead:{socket.gethostname()[:24]}:999999:abcdef"  # non-existent PID
            j_live = q.claim_next_pending(worker_id=live_wid)
            j_dead = q.claim_next_pending(worker_id=dead_wid)

            # Backdate BOTH heartbeats to >120s ago
            old_ts = time.time() - 200.0
            q.conn.execute("UPDATE queue_jobs SET claimed_at=?, heartbeat_at=?", (old_ts, old_ts))

            # Reconcile MUST protect J_LIVE (alive PID) and reconcile ONLY J_DEAD!
            rec = q.reconcile_interrupted_in_flight(stale_after_sec=90.0, respect_live_pid=True)
            self.assertEqual(rec, ["J_DEAD"])

            # Complete J_LIVE cleanly, then verify stale/wrong attempt_id CANNOT overwrite done receipt!
            ok1 = q.record_job_result(job_id="J_LIVE", status="done", budget_slot_id=None, receipt={"v": 1}, attempt_id=j_live["attempt_id"])
            ok2 = q.record_job_result(job_id="J_LIVE", status="failed", budget_slot_id=None, receipt={"v": 2}, attempt_id="att_wrong")
            self.assertTrue(ok1)
            self.assertFalse(ok2)
            jobs = {j["job_id"]: j for j in q.list_jobs()}
            self.assertEqual(jobs["J_LIVE"]["status"], "done")
            self.assertEqual(jobs["J_LIVE"]["receipt"], {"v": 1})
            self.assertEqual(jobs["J_DEAD"]["status"], "unknown_reconcile_required")
            q.close()

    def test_03_natural_full_offline_runs_and_natural_priority_yields_and_zero_writeback(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td_p = Path(td)
            # Fill natural budget completely to 10/10 research cap!
            gov = SharedBudgetGovernorV13(td_p / "r13_shared_budget.sqlite3")
            for i in range(10):
                gov.register_external_hold(ts=time.time(), caller_id="nat_fill", request_tag=f"h_{i}", tokens=180)
            self.assertEqual(gov.rolling_usage()["remaining_calls_for_r13"], 0)

            # Initialize natural store (must receive ZERO writes from offline worker!)
            nat_store = ChannelSeparatedStore(td_p / "r13_individual.sqlite3")
            nat_before = nat_store.summary()
            nat_store.close()

            coord = LocalBackendPriorityCoordinator(td_p / "natural_priority.flag")
            ledger = OfflineUsageLedgerV13(td_p / "r13_offline_usage.sqlite3")
            client = _FakeOfflineClient(ledger, coord, delay=0.02)
            worker = DecoupledOfflineQueueWorker(td_p, client=client, usage_ledger=ledger, priority_coordinator=coord)
            worker.queue.enqueue(job_id="OFF_1", batch_id="B_OFF", group_id="G", code_version="v2", sample_id="S1", condition="C1", expression_format="F3", priority=1, payload={"prompt_sent_exact": "hello"})

            # 1. While natural priority flag is active -> offline worker MUST yield!
            coord.signal_natural_start("test_natural")
            r_yield = worker.process_one_job()
            self.assertFalse(r_yield["ran"])
            self.assertEqual(r_yield["reason"], "yield_to_natural_priority")
            coord.signal_natural_end("test_natural")

            # 2. Even though natural rolling budget is 0 remaining -> offline worker RUNS immediately!
            r_ok = worker.process_one_job()
            self.assertTrue(r_ok["ran"])
            self.assertEqual(r_ok["status"], "done")
            self.assertEqual(ledger.summary()["completed"], 1)
            # Natural budget ledger MUST remain completely unchanged!
            self.assertEqual(gov.rolling_usage()["r13_calls_1h"], 10)
            # Natural experience DB MUST remain completely unchanged (ZERO writeback)!
            nat_store2 = ChannelSeparatedStore(td_p / "r13_individual.sqlite3")
            self.assertEqual(nat_store2.summary()["experience_events_count"], nat_before["experience_events_count"])
            self.assertEqual(nat_store2.summary()["model_self_retained_count"], nat_before["model_self_retained_count"])
            nat_store2.close()
            worker.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
