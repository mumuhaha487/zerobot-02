"""Persistent SQLite Experiment Queue v2 — Atomic Claim, Worker Ownership, Attempts & Lifecycle Audit (Amendment 01).

Guarantees:
1. Backward-compatible migration preserving ALL existing `queue_jobs` rows and prior completed receipts untouched.
2. True atomic conditional `claim_next_pending()` inside `BEGIN IMMEDIATE` checking `cur.rowcount == 1` — NEVER returns
   a job unless this worker atomically won the `status='pending' -> 'in_flight'` transition.
3. Explicit worker ownership (`worker_id = <host>:<pid>:<uuid>`), unique `attempt_id`, live `heartbeat_at`, and
   append-only `job_attempts` table so completed receipts or prior attempts are NEVER overwritten.
4. Live-worker-safe reconciliation: NEVER kills or marks stale an `in_flight` job owned by a still-living local worker PID
   or fresh heartbeat; dead/abandoned `in_flight` jobs move to `unknown_reconcile_required` (ZERO blind re-dispatch!).
5. Full per-stage timestamps (`created_at`, `claimed_at`, `sent_at`, `completed_at`, `flushed_at`, `queue_wait_sec`,
   `inference_sec`, `wait_reason`, `runner_version`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sqlite3
import time
from typing import Any
import uuid


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_worker_id(prefix: str = "r13_offline") -> str:
    host = socket.gethostname()[:24]
    return f"{prefix}:{host}:{os.getpid()}:{uuid.uuid4().hex[:6]}"


def _is_worker_pid_alive(worker_id: str) -> bool:
    """Return True if worker_id encodes a local PID on this host that is still alive (POSIX & Windows safe)."""
    if not worker_id:
        return False
    parts = worker_id.split(":")
    if len(parts) < 3:
        return False
    w_host = parts[1]
    if w_host != socket.gethostname()[:24]:
        return False
    try:
        pid = int(parts[2])
    except ValueError:
        return False
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


class PersistentJobQueueV13:
    """SQLite-backed resumable queue with atomic ownership, per-call disk flush, and live-safe reconciliation."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None enables explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK atomic transactions!
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=25.0, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self.conn.execute("PRAGMA busy_timeout=25000;")
        self._init_and_migrate_schema()

    def _init_and_migrate_schema(self) -> None:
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

            CREATE TABLE IF NOT EXISTS job_attempts (
                attempt_id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                worker_id TEXT NOT NULL,
                runner_version TEXT NOT NULL DEFAULT '',
                enqueued_at REAL,
                claimed_at REAL NOT NULL,
                heartbeat_at REAL NOT NULL,
                sent_at REAL,
                completed_at REAL,
                flushed_at REAL,
                status TEXT NOT NULL DEFAULT 'in_flight',
                wait_reason TEXT NOT NULL DEFAULT '',
                queue_wait_sec REAL,
                inference_sec REAL,
                http_status INTEGER DEFAULT 0,
                total_tokens INTEGER DEFAULT 0,
                model_returned TEXT DEFAULT 'unknown',
                active_lora_returned TEXT DEFAULT 'unknown',
                error TEXT DEFAULT '',
                receipt_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_ja_job ON job_attempts(job_id);
            CREATE INDEX IF NOT EXISTS idx_ja_status ON job_attempts(status);
            """
        )
        # Backward-compatible column migration for pre-v2 DBs (preserves all existing rows untouched!)
        existing_cols = {
            str(r["name"]) for r in self.conn.execute("PRAGMA table_info(queue_jobs)").fetchall()
        }
        migrations = [
            ("worker_id", "TEXT NOT NULL DEFAULT ''"),
            ("attempt_id", "TEXT NOT NULL DEFAULT ''"),
            ("heartbeat_at", "REAL"),
            ("sent_at", "REAL"),
            ("flushed_at", "REAL"),
            ("wait_reason", "TEXT NOT NULL DEFAULT ''"),
            ("queue_wait_sec", "REAL"),
            ("inference_sec", "REAL"),
            ("attempts_count", "INTEGER NOT NULL DEFAULT 0"),
            ("runner_version", "TEXT NOT NULL DEFAULT ''"),
        ]
        for col, ddl in migrations:
            if col not in existing_cols:
                self.conn.execute(f"ALTER TABLE queue_jobs ADD COLUMN {col} {ddl}")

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
        """Idempotently enqueue a pre-approved job (NEVER overwrites existing done/in_flight/pending jobs!)."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            ex = self.conn.execute("SELECT status FROM queue_jobs WHERE job_id=?", (job_id,)).fetchone()
            if ex is not None:
                self.conn.execute("ROLLBACK")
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
            self.conn.execute("COMMIT")
            return True
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def reconcile_interrupted_in_flight(
        self,
        stale_after_sec: float = 90.0,
        *,
        respect_live_pid: bool = True,
    ) -> list[str]:
        """Move dead/abandoned `in_flight` jobs to `unknown_reconcile_required` WITHOUT killing live workers or blindly retrying!"""
        now = time.time()
        cutoff = now - float(stale_after_sec)
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            rows = self.conn.execute(
                """
                SELECT job_id, worker_id, attempt_id, claimed_at, heartbeat_at, sent_at
                FROM queue_jobs
                WHERE status='in_flight' AND COALESCE(heartbeat_at, claimed_at) <= ?
                """,
                (cutoff,),
            ).fetchall()
            reconciled: list[str] = []
            for r in rows:
                wid = str(r["worker_id"] or "")
                # Protect still-living local workers (Amendment Item 3!)
                if respect_live_pid and wid and _is_worker_pid_alive(wid):
                    continue
                jid = str(r["job_id"])
                aid = str(r["attempt_id"] or "")
                note = "worker_dead_or_stale_while_in_flight_no_auto_retry"
                self.conn.execute(
                    "UPDATE queue_jobs SET status='unknown_reconcile_required', notes=? WHERE job_id=? AND status='in_flight'",
                    (note, jid),
                )
                if aid:
                    self.conn.execute(
                        "UPDATE job_attempts SET status='unknown_reconcile_required', error=? WHERE attempt_id=? AND status='in_flight'",
                        (note, aid),
                    )
                reconciled.append(jid)
            self.conn.execute("COMMIT")
            return reconciled
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def claim_next_pending(
        self,
        *,
        worker_id: str = "default_worker",
        runner_version: str = "round13.offline_worker.v2",
    ) -> dict[str, Any] | None:
        """Atomically claim the highest-priority pending job. Returns None unless `rowcount == 1` is won!"""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute(
                "SELECT * FROM queue_jobs WHERE status='pending' ORDER BY priority ASC, created_at ASC, job_id ASC LIMIT 1"
            ).fetchone()
            if row is None:
                self.conn.execute("ROLLBACK")
                return None
            jid = str(row["job_id"])
            now = time.time()
            attempt_id = f"att_{uuid.uuid4().hex[:12]}"
            cur = self.conn.execute(
                """
                UPDATE queue_jobs
                SET status='in_flight',
                    worker_id=?,
                    attempt_id=?,
                    claimed_at=?,
                    heartbeat_at=NULL,
                    attempts_count=COALESCE(attempts_count, 0) + 1,
                    runner_version=?
                WHERE job_id=? AND status='pending'
                """,
                (worker_id, attempt_id, now, runner_version, jid),
            )
            if cur.rowcount != 1:
                self.conn.execute("ROLLBACK")
                return None
            self.conn.execute(
                """
                INSERT INTO job_attempts(
                    attempt_id, job_id, worker_id, runner_version,
                    enqueued_at, claimed_at, heartbeat_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'in_flight')
                """,
                (attempt_id, jid, worker_id, runner_version, float(row["created_at"]), now, now),
            )
            self.conn.execute("COMMIT")
            d = dict(row)
            d["status"] = "in_flight"
            d["worker_id"] = worker_id
            d["attempt_id"] = attempt_id
            d["claimed_at"] = now
            d["heartbeat_at"] = now
            d["runner_version"] = runner_version
            d["payload"] = json.loads(str(d["payload_json"]))
            return d
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def update_heartbeat(self, job_id: str, *, worker_id: str, attempt_id: str) -> bool:
        now = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self.conn.execute(
                "UPDATE queue_jobs SET heartbeat_at=? WHERE job_id=? AND status='in_flight' AND worker_id=? AND attempt_id=?",
                (now, job_id, worker_id, attempt_id),
            )
            if cur.rowcount == 1:
                self.conn.execute(
                    "UPDATE job_attempts SET heartbeat_at=? WHERE attempt_id=? AND status='in_flight'",
                    (now, attempt_id),
                )
            self.conn.execute("COMMIT")
            return cur.rowcount == 1
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def mark_sent(self, job_id: str, *, worker_id: str, attempt_id: str, sent_at: float, wait_reason: str = "") -> None:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.execute(
                """
                UPDATE queue_jobs
                SET sent_at=?, heartbeat_at=?, wait_reason=?
                WHERE job_id=? AND status='in_flight' AND worker_id=? AND attempt_id=?
                """,
                (sent_at, sent_at, wait_reason[:120], job_id, worker_id, attempt_id),
            )
            self.conn.execute(
                "UPDATE job_attempts SET sent_at=?, heartbeat_at=?, wait_reason=? WHERE attempt_id=? AND status='in_flight'",
                (sent_at, sent_at, wait_reason[:120], attempt_id),
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def mark_deferred_back_to_pending(self, job_id: str, note: str = "budget_cap_wait", *, attempt_id: str = "") -> None:
        """ONLY safe BEFORE any HTTP request was sent (`sent_at IS NULL`)."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.execute(
                """
                UPDATE queue_jobs
                SET status='pending', worker_id='', attempt_id='', claimed_at=NULL, heartbeat_at=NULL, notes=?
                WHERE job_id=? AND status='in_flight' AND sent_at IS NULL
                """,
                (note[:180], job_id),
            )
            if attempt_id:
                self.conn.execute(
                    "UPDATE job_attempts SET status='deferred_before_send', error=? WHERE attempt_id=? AND sent_at IS NULL",
                    (note[:180], attempt_id),
                )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def record_job_result(
        self,
        *,
        job_id: str,
        status: str,
        budget_slot_id: int | None,
        receipt: dict[str, Any],
        notes: str = "",
        attempt_id: str = "",
        worker_id: str = "",
        timing: dict[str, Any] | None = None,
    ) -> bool:
        """Flush a single completed/failed job receipt atomically to disk. NEVER overwrites an already-done job!"""
        now_flush = time.time()
        t = timing or {}
        comp_at = float(t.get("completed_at") or now_flush)
        sent_at = t.get("sent_at")
        inf_sec = t.get("inference_sec")
        q_wait = t.get("queue_wait_sec")
        w_reason = str(t.get("wait_reason") or "")
        rec_str = json.dumps(receipt, ensure_ascii=False)
        inner_rec = receipt.get("receipt") if isinstance(receipt, dict) else {}
        if not isinstance(inner_rec, dict):
            inner_rec = {}

        self.conn.execute("BEGIN IMMEDIATE")
        try:
            if attempt_id:
                cur = self.conn.execute(
                    """
                    UPDATE queue_jobs
                    SET status=?, completed_at=?, flushed_at=?, sent_at=COALESCE(?, sent_at),
                        queue_wait_sec=?, inference_sec=?, wait_reason=?,
                        budget_slot_id=?, receipt_json=?, notes=?
                    WHERE job_id=? AND status='in_flight' AND attempt_id=?
                    """,
                    (
                        status, comp_at, now_flush, sent_at,
                        q_wait, inf_sec, w_reason[:120],
                        budget_slot_id, rec_str, notes[:240], job_id, attempt_id,
                    ),
                )
            else:
                cur = self.conn.execute(
                    """
                    UPDATE queue_jobs
                    SET status=?, completed_at=?, flushed_at=?, budget_slot_id=?, receipt_json=?, notes=?
                    WHERE job_id=? AND status='in_flight'
                    """,
                    (status, comp_at, now_flush, budget_slot_id, rec_str, notes[:240], job_id),
                )
            if cur.rowcount != 1:
                self.conn.execute("ROLLBACK")
                return False

            if attempt_id:
                self.conn.execute(
                    """
                    UPDATE job_attempts
                    SET status=?, completed_at=?, flushed_at=?, sent_at=COALESCE(?, sent_at),
                        queue_wait_sec=?, inference_sec=?, wait_reason=?,
                        http_status=?, total_tokens=?, model_returned=?, active_lora_returned=?,
                        error=?, receipt_json=?
                    WHERE attempt_id=?
                    """,
                    (
                        status, comp_at, now_flush, sent_at,
                        q_wait, inf_sec, w_reason[:120],
                        int(inner_rec.get("http_status") or 0),
                        int(inner_rec.get("total_tokens") or 0),
                        str(inner_rec.get("model_returned") or "unknown"),
                        str(inner_rec.get("active_lora_returned") or "unknown"),
                        str(inner_rec.get("error") or ""),
                        rec_str,
                        attempt_id,
                    ),
                )
            self.conn.execute("COMMIT")
            return True
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def skip_group_remaining(self, group_id: str, reason: str) -> int:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self.conn.execute(
                "UPDATE queue_jobs SET status='skipped_answered', completed_at=?, notes=? WHERE group_id=? AND status='pending'",
                (time.time(), reason[:240], group_id),
            )
            self.conn.execute("COMMIT")
            return int(cur.rowcount)
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def list_jobs(self, *, batch_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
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

    def list_attempts(self, limit: int = 200) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM job_attempts ORDER BY claimed_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [dict(r) for r in rows]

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
        by_runner = {
            str(r["rv"]): int(r["c"])
            for r in self.conn.execute(
                "SELECT CASE WHEN runner_version='' THEN 'pre_amendment_v1' ELSE runner_version END AS rv, COUNT(*) AS c "
                "FROM queue_jobs WHERE status='done' GROUP BY rv"
            ).fetchall()
        }
        return {
            "utc_now": _utc_iso(),
            "total_jobs": sum(by_status.values()),
            "by_status": by_status,
            "by_batch": by_batch,
            "done_by_batch": done_by_batch,
            "done_by_runner_version": by_runner,
        }

    def close(self) -> None:
        self.conn.close()
