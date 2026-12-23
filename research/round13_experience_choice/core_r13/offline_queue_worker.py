"""Dedicated Decoupled Offline Experiment Queue Worker for Round 13 (Amendment 01 — v2).

Strict Architectural Guarantees:
1. Completely independent from `r13_daemon.py` (`18703`) and `r13_shared_budget.sqlite3`:
   - NEVER calls `SharedBudgetGovernorV13.try_reserve()`.
   - NEVER opens or writes `r13_individual.sqlite3` (ZERO writeback into natural individual memories!).
   - NEVER waits on the 25-second natural tick loop or hourly natural observation caps.
2. Continuous immediate execution (default `concurrency=1`):
   - Claims the next pending job atomically (`worker_id`, `attempt_id`, `rowcount == 1`) immediately after the previous
     receipt is flushed to SQLite (`PRAGMA synchronous=FULL`).
   - When the queue is empty, sleeps calmly (`2.0s -> 5.0s`, interruptible, NO busy-polling).
3. Shared-hardware citizenship:
   - Yields immediately whenever `LocalBackendPriorityCoordinator` signals active Natural Track priority.
   - Records every attempt & lifecycle timestamp (`enqueued_at`, `claimed_at`, `sent_at`, `completed_at`, `flushed_at`,
     `queue_wait_sec`, `inference_sec`, `wait_reason`) in dedicated `r13_offline_usage.sqlite3` & `job_attempts`.
   - Applies adaptive backoff ONLY on real backend HTTP 429 / 5xx / timeout errors.
4. Loopback-only read-only observer on `127.0.0.1:18704` (ZERO public or write endpoints).
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

R13_ROOT = Path(__file__).resolve().parents[1]
if str(R13_ROOT) not in sys.path:
    sys.path.insert(0, str(R13_ROOT))

from core_r13.budget_v13 import (
    DecoupledOfflineYi9BClientV13,
    LocalBackendPriorityCoordinator,
    OfflineUsageLedgerV13,
    utc_now_iso,
)
from core_r13.delegation_v3 import IsolatedLocalReadOnlyAgentV3, parse_delegation_v3
from core_r13.persistent_queue import PersistentJobQueueV13, make_worker_id
from core_r13.r13_daemon import SingleInstanceLockV13, _is_voluntary_no_action

RUNNER_VERSION = "round13.offline_worker.v2"


class DecoupledOfflineQueueWorker:
    """Executes pre-approved frozen-input offline experiments continuously without natural-budget throttling."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        client: DecoupledOfflineYi9BClientV13,
        usage_ledger: OfflineUsageLedgerV13,
        priority_coordinator: LocalBackendPriorityCoordinator,
        worker_id: str | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.worker_id = worker_id or make_worker_id("r13_offline")
        self.client = client
        self.usage_ledger = usage_ledger
        self.priority_coordinator = priority_coordinator
        self.queue = PersistentJobQueueV13(self.data_dir / "r13_job_queue.sqlite3")
        self.control_path = self.data_dir / "offline_control.json"
        self.started_at = time.time()
        self.jobs_completed_this_run = 0
        self.jobs_failed_this_run = 0
        self.last_job_id = ""
        self.last_wait_reason = "none"
        self.last_error = ""
        self.state = "starting"

        self.logger = logging.getLogger(f"r13.offline.{id(self)}")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            rh = RotatingFileHandler(str(self.data_dir / "r13_offline_worker.log"), maxBytes=2_000_000, backupCount=4, encoding="utf-8")
            rh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self.logger.addHandler(rh)

        # Live-PID-safe startup reconciliation (NEVER kills live sibling workers or blindly re-dispatches unknown sent calls!)
        self.reconciled_on_start = self.queue.reconcile_interrupted_in_flight(stale_after_sec=90.0, respect_live_pid=True)
        self.logger.info(
            "OfflineWorker v2 started worker_id=%s reconciled=%s",
            self.worker_id, self.reconciled_on_start,
        )

    def read_control(self) -> dict[str, Any]:
        if self.control_path.is_file():
            try:
                return json.loads(self.control_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"paused": False, "stop_requested": False, "concurrency": 1}

    def process_one_job(self) -> dict[str, Any]:
        """Claim and execute AT MOST ONE pending offline job end-to-end with immediate per-call disk flush."""
        ctrl = self.read_control()
        if ctrl.get("paused"):
            self.state = "paused"
            return {"ran": False, "reason": "paused"}

        # Check natural priority BEFORE even claiming a pending row so natural never waits on a queued claim
        nat_active, why = self.priority_coordinator.is_natural_priority_active()
        if nat_active:
            self.state = "yielding_to_natural"
            self.last_wait_reason = f"pre_claim_yield:{why}"
            return {"ran": False, "reason": "yield_to_natural_priority", "detail": why}

        job = self.queue.claim_next_pending(worker_id=self.worker_id, runner_version=RUNNER_VERSION)
        if job is None:
            self.state = "idle_queue_empty"
            return {"ran": False, "reason": "queue_empty"}

        jid = str(job["job_id"])
        aid = str(job["attempt_id"])
        self.state = f"running:{jid}"
        self.last_job_id = jid

        p = job["payload"]
        prompt = str(p["prompt_sent_exact"])
        stops = list(p.get("stop_sequences") or ["<|endoftext|>", "<|im_end|>", "<|im_start|>"])
        temp = float(p.get("temperature", 0.0))
        max_tok = int(p.get("max_tokens", 80))

        # Background heartbeat while single HTTP inference is in flight (protects live worker from false stale reconciliation!)
        hb_stop = threading.Event()

        def _hb_loop() -> None:
            while not hb_stop.wait(10.0):
                try:
                    self.queue.update_heartbeat(jid, worker_id=self.worker_id, attempt_id=aid)
                except Exception:
                    pass

        hb_thread = threading.Thread(target=_hb_loop, daemon=True)
        hb_thread.start()
        try:
            def _on_sent(sent_ts: float, w_reason: str) -> None:
                self.queue.mark_sent(jid, worker_id=self.worker_id, attempt_id=aid, sent_at=sent_ts, wait_reason=w_reason)

            receipt, timing = self.client.complete_offline(
                prompt,
                attempt_id=aid,
                job_id=jid,
                batch_id=str(job["batch_id"]),
                condition=str(job["condition"]),
                enqueued_at=float(job["created_at"]),
                claimed_at=float(job["claimed_at"]),
                max_tokens=max_tok,
                temperature=temp,
                stop=stops,
                expression_format=str(job["expression_format"]),
                on_sent=_on_sent,
            )
        finally:
            hb_stop.set()
            hb_thread.join(timeout=1.0)

        jstatus = "done" if receipt.ok else "failed"
        parsed_del = parse_delegation_v3(receipt.text) if receipt.ok else None
        del_rec = None
        if parsed_del is not None and parsed_del.is_valid_request:
            corpus_for_tool = [{"content": ln} for ln in p.get("local_corpus_lines", [])]
            del_rec = IsolatedLocalReadOnlyAgentV3(local_corpus=corpus_for_tool).dispatch(
                parsed_del, origin_actor=receipt.model_returned
            ).to_dict()

        full_rec = {
            "utc_completed": utc_now_iso(),
            "runner_version": RUNNER_VERSION,
            "worker_id": self.worker_id,
            "attempt_id": aid,
            "timing": timing,
            "receipt": receipt.to_dict(),
            "voluntary_no_action": _is_voluntary_no_action(receipt.text) if receipt.ok else False,
            "delegation_parsed": parsed_del.to_dict() if parsed_del else None,
            "delegation_execution": del_rec,
        }

        flushed_ok = self.queue.record_job_result(
            job_id=jid,
            status=jstatus,
            budget_slot_id=None,  # Strictly decoupled from natural budget slots!
            receipt=full_rec,
            notes=receipt.error or f"ok:{receipt.total_tokens}tok:{receipt.latency_sec}s:v2_offline",
            attempt_id=aid,
            worker_id=self.worker_id,
            timing=timing,
        )
        flushed_at = time.time()
        self.usage_ledger.record_finish(
            attempt_id=aid,
            ok=receipt.ok,
            completed_at=float(timing["completed_at"]),
            flushed_at=flushed_at,
            inference_sec=float(timing["inference_sec"]),
            http_status=int(receipt.http_status),
            prompt_tokens=int(receipt.prompt_tokens),
            completion_tokens=int(receipt.completion_tokens),
            total_tokens=int(receipt.total_tokens),
            model_returned=str(receipt.model_returned),
            active_lora_returned=str(receipt.active_lora_returned),
            error=str(receipt.error),
        )

        self.last_wait_reason = str(timing.get("wait_reason", "none"))
        if receipt.ok:
            self.jobs_completed_this_run += 1
        else:
            self.jobs_failed_this_run += 1
            self.last_error = receipt.error

        self.logger.info(
            "OfflineJob job=%s attempt=%s status=%s tok=%s inf=%.2fs qwait=%.1fs flushed=%s",
            jid, aid, jstatus, receipt.total_tokens, receipt.latency_sec, timing["queue_wait_sec"], flushed_ok,
        )
        return {
            "ran": True,
            "job_id": jid,
            "attempt_id": aid,
            "status": jstatus,
            "tokens": receipt.total_tokens,
            "inference_sec": receipt.latency_sec,
            "flushed_ok": flushed_ok,
        }

    def get_status(self) -> dict[str, Any]:
        nat_active, nat_why = self.priority_coordinator.is_natural_priority_active()
        return {
            "utc_now": utc_now_iso(),
            "runner_version": RUNNER_VERSION,
            "worker_id": self.worker_id,
            "pid": os.getpid(),
            "uptime_seconds": round(time.time() - self.started_at, 2),
            "state": self.state,
            "concurrency": 1,
            "writes_to_natural_db": False,
            "uses_natural_hourly_budget": False,
            "natural_priority_active": nat_active,
            "natural_priority_detail": nat_why,
            "natural_yield_count": self.client.natural_yield_count,
            "reconciled_on_start": self.reconciled_on_start,
            "jobs_completed_this_run": self.jobs_completed_this_run,
            "jobs_failed_this_run": self.jobs_failed_this_run,
            "last_job_id": self.last_job_id,
            "last_wait_reason": self.last_wait_reason,
            "last_error": self.last_error,
            "control": self.read_control(),
            "queue_stats": self.queue.stats(),
            "offline_usage": self.usage_ledger.summary(),
        }

    def close(self) -> None:
        self.queue.close()


def _start_observer_http(worker: DecoupledOfflineQueueWorker, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"ok": True, "utc_now": utc_now_iso(), "pid": os.getpid(), "version": RUNNER_VERSION})
            elif path == "/api/status":
                self._send_json(200, worker.get_status())
            elif path == "/api/queue":
                self._send_json(200, worker.queue.stats())
            elif path == "/api/jobs":
                self._send_json(200, {"jobs": worker.queue.list_jobs(limit=500)})
            elif path == "/api/usage":
                self._send_json(200, {"summary": worker.usage_ledger.summary(), "recent": worker.usage_ledger.recent_records(40)})
            elif path == "/api/attempts":
                self._send_json(200, {"attempts": worker.queue.list_attempts(limit=200)})
            else:
                self._send_json(404, {"error": "not_found"})

    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def main() -> int:
    parser = argparse.ArgumentParser(description="ZeroBot-02 Round 13 Dedicated Decoupled Offline Queue Worker (v2)")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--env-file", required=True)
    parser.add_argument("--port", type=int, default=18704)
    parser.add_argument("--idle-sleep-sec", type=float, default=2.0)
    parser.add_argument("--max-idle-sleep-sec", type=float, default=5.0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    lock = SingleInstanceLockV13(data_dir / "r13_offline_worker.lock")
    if not lock.acquire():
        print("Another Round 13 offline worker instance holds the lock; exiting cleanly.", file=sys.stderr)
        return 2

    wid = make_worker_id("r13_offline")
    usage = OfflineUsageLedgerV13(data_dir / "r13_offline_usage.sqlite3")
    coord = LocalBackendPriorityCoordinator(data_dir / "natural_priority.flag")
    client = DecoupledOfflineYi9BClientV13.from_env_file(
        args.env_file, usage_ledger=usage, priority_coordinator=coord, worker_id=wid
    )
    worker = DecoupledOfflineQueueWorker(
        data_dir, client=client, usage_ledger=usage, priority_coordinator=coord, worker_id=wid
    )
    srv = _start_observer_http(worker, port=args.port)

    stop_flag = {"stop": False}

    def _on_sig(signum: int, _frame: Any) -> None:
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    idle_sleep = float(args.idle_sleep_sec)
    try:
        while not stop_flag["stop"]:
            ctrl = worker.read_control()
            if ctrl.get("stop_requested"):
                break
            try:
                res = worker.process_one_job()
                if res.get("ran"):
                    # Immediate continuous claiming: ZERO artificial sleep between queued offline jobs!
                    idle_sleep = float(args.idle_sleep_sec)
                    continue
                reason = str(res.get("reason", ""))
                if reason == "yield_to_natural_priority":
                    time.sleep(0.35)
                else:
                    # Calm non-busy-polling wait when queue is empty or paused
                    wait_end = time.time() + idle_sleep
                    while (not stop_flag["stop"]) and (time.time() < wait_end):
                        time.sleep(0.5)
                    idle_sleep = min(float(args.max_idle_sleep_sec), idle_sleep + 0.5)
            except Exception as exc:
                worker.last_error = f"{type(exc).__name__}: {str(exc)[:140]}"
                worker.logger.exception("OfflineWorker loop exception")
                time.sleep(3.0)
    finally:
        srv.shutdown()
        worker.close()
        lock.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
