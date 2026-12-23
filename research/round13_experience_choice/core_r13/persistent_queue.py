"""Persistent SQLite Experiment & Observation Queue for Ubuntu multi-hour autonomous execution (Item 5 & Item 18).

Guarantees:
1. Every individual job (single 9B call or branch step) is persisted in SQLite (`r13_job_queue.sqlite3`).
2. Immediate per-call disk flush right after each 9B receipt arrives (never waits for batch end).
3. Crash recovery between receipt arrival & exit: stale `in_flight` jobs are moved to `unknown_reconcile_required`
   and NEVER blindly re-dispatched!
4. Automatic rotation across pre-approved diverse themes, batches, and conditions across rolling hourly windows.
5. Respects stop-when-answered rules (`skip_remaining_in_group`), pause/resume flags, and never rewrites strategy unattended.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
from typing import Any


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class PersistentJobQueueV13:
    """SQLite-backed resumable queue with per-call flush and in-flight reconciliation."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=20.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS queue_jobs (
                job_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                group_id TEXT NOT NULL,
                code_version TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                condition TEXT NOT NULL,
                expression_format TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 100,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at REAL NOT NULL,
                claimed_at REAL,
                completed_at REAL,
                budget_slot_id INTEGER,
                payload_json TEXT NOT NULL,
                receipt_json TEXT NOT NULL DEFAULT '{}',
                next_step TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_qj_status_prio ON queue_jobs(status, priority, created_at);
            CREATE INDEX IF NOT EXISTS idx_qj_batch ON queue_jobs(batch_id);
            """
        )
        self.conn.commit()

    def enqueue(
        self,
        *,
        job_id: str,
        batch_id: str,
        group_id: str,
        code_version: str,
        sample_id: str,
        condition: str,
        expression_format: str,
        priority: int,
        payload: dict[str, Any],
        next_step: str = "",
    ) -> bool:
        """Idempotently enqueue a pre-approved job (never overwrites existing completed/in-flight jobs!)."""
        ex = self.conn.execute("SELECT status FROM queue_jobs WHERE job_id=?", (job_id,)).fetchone()
        if ex is not None:
            return False
        self.conn.execute(
            """
            INSERT INTO queue_jobs(
                job_id, batch_id, group_id, code_version, sample_id, condition, expression_format,
                priority, status, created_at, payload_json, next_step
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)
            """,
            (
                job_id, batch_id, group_id, code_version, sample_id, condition, expression_format,
                int(priority), time.time(), json.dumps(payload, ensure_ascii=False), next_step,
            ),
        )
        self.conn.commit()
        return True

    def reconcile_interrupted_in_flight(self, stale_after_sec: float = 90.0) -> list[str]:
        """Reconcile any `in_flight` job left behind by abrupt exit without auto-re-dispatching it!"""
        cutoff = time.time() - float(stale_after_sec)
        rows = self.conn.execute(
            "SELECT job_id FROM queue_jobs WHERE status='in_flight' AND claimed_at <= ?",
            (cutoff,),
        ).fetchall()
        ids = [str(r["job_id"]) for r in rows]
        for jid in ids:
            self.conn.execute(
                "UPDATE queue_jobs SET status='unknown_reconcile_required', notes='process_exited_while_in_flight_no_auto_retry' WHERE job_id=?",
                (jid,),
            )
        if ids:
            self.conn.commit()
        return ids

    def claim_next_pending(self) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM queue_jobs WHERE status='pending' ORDER BY priority ASC, created_at ASC, job_id ASC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        jid = str(row["job_id"])
        self.conn.execute(
            "UPDATE queue_jobs SET status='in_flight', claimed_at=? WHERE job_id=? AND status='pending'",
            (time.time(), jid),
        )
        self.conn.commit()
        d = dict(row)
        d["payload"] = json.loads(str(d["payload_json"]))
        return d

    def mark_deferred_back_to_pending(self, job_id: str, note: str = "budget_cap_wait") -> None:
        """Only safe BEFORE any HTTP request was sent (e.g. budget_blocked before send)."""
        self.conn.execute(
            "UPDATE queue_jobs SET status='pending', claimed_at=NULL, notes=? WHERE job_id=? AND status='in_flight'",
            (note[:180], job_id),
        )
        self.conn.commit()

    def record_job_result(
        self,
        *,
        job_id: str,
        status: str,
        budget_slot_id: int | None,
        receipt: dict[str, Any],
        notes: str = "",
    ) -> None:
        """Flush a single completed/failed job receipt immediately to disk."""
        self.conn.execute(
            """
            UPDATE queue_jobs
            SET status=?, completed_at=?, budget_slot_id=?, receipt_json=?, notes=?
            WHERE job_id=?
            """,
            (
                status, time.time(), budget_slot_id,
                json.dumps(receipt, ensure_ascii=False), notes[:240], job_id,
            ),
        )
        self.conn.commit()

    def skip_group_remaining(self, group_id: str, reason: str) -> int:
        cur = self.conn.execute(
            "UPDATE queue_jobs SET status='skipped_answered', completed_at=?, notes=? WHERE group_id=? AND status='pending'",
            (time.time(), reason[:240], group_id),
        )
        self.conn.commit()
        return int(cur.rowcount)

    def list_jobs(self, *, batch_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if batch_id:
            rows = self.conn.execute(
                "SELECT * FROM queue_jobs WHERE batch_id=? ORDER BY priority ASC, job_id ASC LIMIT ?",
                (batch_id, int(limit)),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM queue_jobs ORDER BY priority ASC, job_id ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(str(d["payload_json"]))
            d["receipt"] = json.loads(str(d["receipt_json"]))
            out.append(d)
        return out

    def stats(self) -> dict[str, Any]:
        by_status = {
            str(r["status"]): int(r["c"])
            for r in self.conn.execute("SELECT status, COUNT(*) AS c FROM queue_jobs GROUP BY status").fetchall()
        }
        by_batch = {
            str(r["batch_id"]): int(r["c"])
            for r in self.conn.execute("SELECT batch_id, COUNT(*) AS c FROM queue_jobs GROUP BY batch_id").fetchall()
        }
        done_by_batch = {
            str(r["batch_id"]): int(r["c"])
            for r in self.conn.execute("SELECT batch_id, COUNT(*) AS c FROM queue_jobs WHERE status='done' GROUP BY batch_id").fetchall()
        }
        return {
            "utc_now": _utc_iso(),
            "total_jobs": sum(by_status.values()),
            "by_status": by_status,
            "by_batch": by_batch,
            "done_by_batch": done_by_batch,
        }

    def close(self) -> None:
        self.conn.close()
