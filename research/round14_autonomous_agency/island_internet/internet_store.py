"""Persistent SQLite WAL store for island_internet.

Strict provenance separation:
- Immutable raw web snapshots (`web_snapshots`) — revisit creates a new row linked via `parent_snapshot_id`.
- Every experience (`experience_events`) — dedup NEVER erases repeat encounters!
- Private model outputs (`model_outputs`) — `private_only`, never scanned or forwarded as commands.
- Explicit independent natural-language requests (`explicit_requests`) — out-of-band only, zero keyword auto-forwarding.
- Assistant receipts (`assistant_receipts`) & isolated `diagnostic_inbox` (idempotent once-only delivery).
- Derived notes (`derived_notes`) strictly tagged by `provenance_kind`.
- Versioned works & undo (`works`, `work_revisions`).
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any, Iterator

from web_fetcher import KNOWN_UNREACHABLE_SOURCES, PUBLIC_SOURCES

SCHEMA_VERSION = 1
VALID_LANES = frozenset({"subject", "manual_browser_isolated", "team_diagnostic_isolated"})
VALID_PROVENANCE = frozenset({"raw_web", "model_private", "assistant_summary", "speculation", "research_judgment"})
VALID_REQUEST_ORIGINS = frozenset({"subject_explicit_channel", "operator_request", "research_team_manual_relay"})
VALID_DELEGATION_MODES = frozenset({"none", "stepwise", "whole_task"})


class IdempotencyConflictError(ValueError):
    """Raised when an existing idempotency_key is reused with conflicting payload."""

    def __init__(self, message: str, *, conflict_kind: str = "idempotency_key_payload_mismatch", existing_ref: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.conflict_kind = conflict_kind
        self.existing_ref = existing_ref or {}


class RevisionConflictError(ValueError):
    """Raised when expected_rev does not match current_rev during CAS revision/undo."""

    def __init__(self, message: str, *, expected_rev: int, actual_rev: int) -> None:
        super().__init__(message)
        self.conflict_kind = "rev_conflict"
        self.expected_rev = int(expected_rev)
        self.actual_rev = int(actual_rev)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _jdump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def summarize_subject_queue_counts(conn: sqlite3.Connection) -> dict[str, Any]:
    """Structured deduplicated subject queue summary shared identically across HTTP and CLI.

    Strictly separates active demands, cancelled items (retracted/stale/superseded),
    consumed items, and genuine failures — NEVER relies on `experience_events.note LIKE ...`.
    """
    has_q = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='pending_subject_queue'"
    ).fetchone()
    queued_exp_ids: set[int] = set()
    active_exp_ids: set[int] = set()
    queued_only_exp_ids: set[int] = set()
    unserved_attempted_exp_ids: set[int] = set()
    processing_exp_ids: set[int] = set()
    partial_exp_ids: set[int] = set()
    partial_reasons: list[str] = []
    consumed_exp_ids: set[int] = set()
    cancelled_retracted_ids: set[int] = set()
    partial_retracted_ids: set[int] = set()
    cancelled_stale_ids: set[int] = set()
    cancelled_superseded_ids: set[int] = set()
    failed_exp_ids: set[int] = set()
    skipped_empty_ids: set[int] = set()

    if has_q:
        pq_cols = {str(c[1]) for c in conn.execute("PRAGMA table_info(pending_subject_queue)").fetchall()}
        pr_col = "pause_reason" if "pause_reason" in pq_cols else "'' AS pause_reason"
        rows = conn.execute(
            f"SELECT original_exp_id, status, retracted, superseded_by_exp_id, attempts, {pr_col} "
            "FROM pending_subject_queue ORDER BY original_exp_id ASC"
        ).fetchall()
        for r in rows:
            eid = int(r["original_exp_id"])
            queued_exp_ids.add(eid)
            st = str(r["status"] or "").strip()
            ret = int(r["retracted"] or 0) == 1
            sup = r["superseded_by_exp_id"] is not None
            att = int(r["attempts"] or 0)
            if st == "consumed":
                consumed_exp_ids.add(eid)
            elif st == "partial_retracted":
                partial_retracted_ids.add(eid)
                cancelled_retracted_ids.add(eid)
            elif ret or st == "skipped_retracted":
                cancelled_retracted_ids.add(eid)
            elif sup or st == "skipped_superseded":
                cancelled_superseded_ids.add(eid)
            elif st == "skipped_stale":
                cancelled_stale_ids.add(eid)
            elif st == "skipped_failed":
                failed_exp_ids.add(eid)
            elif st == "skipped_empty":
                skipped_empty_ids.add(eid)
            elif st == "partial_pending":
                active_exp_ids.add(eid)
                partial_exp_ids.add(eid)
                partial_reasons.append(str(r["pause_reason"] or "").strip())
            elif st == "processing":
                active_exp_ids.add(eid)
                processing_exp_ids.add(eid)
                unserved_attempted_exp_ids.add(eid)
            elif st == "queued":
                active_exp_ids.add(eid)
                queued_only_exp_ids.add(eid)
                if att >= 1:
                    unserved_attempted_exp_ids.add(eid)

    # Include unqueued direct-read failures ONLY when no structured queue row exists for that exp_id!
    direct_fail_note = ""
    exp_rows = conn.execute(
        "SELECT exp_id, note FROM experience_events WHERE lane='subject' AND consumed_by_subject=0 AND note LIKE '%perception_failed%'"
    ).fetchall()
    for er in exp_rows:
        eid = int(er["exp_id"])
        if eid not in queued_exp_ids:
            failed_exp_ids.add(eid)
            if not direct_fail_note:
                direct_fail_note = str(er["note"] or "")

    cancelled_ids = cancelled_retracted_ids | cancelled_stale_ids | cancelled_superseded_ids
    return {
        "active": len(active_exp_ids),
        "queued": len(queued_only_exp_ids),
        "processing": len(processing_exp_ids),
        "partial_pending": len(partial_exp_ids),
        "partial_pending_reasons": partial_reasons,
        "unserved_attempted": len(unserved_attempted_exp_ids),
        "consumed": len(consumed_exp_ids),
        "cancelled": len(cancelled_ids),
        "cancelled_retracted": len(cancelled_retracted_ids),
        "partial_retracted": len(partial_retracted_ids),
        "cancelled_stale": len(cancelled_stale_ids),
        "cancelled_superseded": len(cancelled_superseded_ids),
        "failed": len(failed_exp_ids),
        "failed_exp_ids": sorted(failed_exp_ids),
        "skipped_empty": len(skipped_empty_ids),
        "sample_direct_fail_note": direct_fail_note,
    }


class InternetStore:
    """Durable SQLite WAL store cleanly separating web facts, model prose, requests, and receipts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tx_depth = 0
        self.conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=15000")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()
        self._seed_sources()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        """Serialize writes & multi-step read-modify-writes safely across HTTP worker threads."""
        with self._lock:
            is_outer = (self._tx_depth == 0)
            if is_outer:
                self.conn.execute("BEGIN IMMEDIATE")
            self._tx_depth += 1
            try:
                yield
                self._tx_depth -= 1
                if is_outer:
                    self.conn.execute("COMMIT")
            except Exception:
                self._tx_depth -= 1
                if is_outer:
                    try:
                        self.conn.execute("ROLLBACK")
                    except Exception:
                        pass
                raise

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(sql, params).fetchone()
            return dict(row) if row else None

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runtime_state (
                key TEXT PRIMARY KEY,
                value_text TEXT NOT NULL,
                updated_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS web_sources (
                source_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                url TEXT NOT NULL,
                host TEXT NOT NULL,
                status TEXT NOT NULL,
                notes TEXT NOT NULL,
                last_fetch_utc TEXT,
                last_error TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS web_snapshots (
                snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id TEXT NOT NULL,
                requested_url TEXT NOT NULL,
                final_url TEXT NOT NULL,
                http_status INTEGER NOT NULL,
                content_type TEXT NOT NULL,
                raw_sha256 TEXT NOT NULL,
                raw_bytes_len INTEGER NOT NULL,
                fetched_utc TEXT NOT NULL,
                robots_allowed INTEGER NOT NULL,
                content_signals_json TEXT NOT NULL,
                redirects_json TEXT NOT NULL,
                title TEXT NOT NULL,
                parsed_text TEXT NOT NULL,
                links_json TEXT NOT NULL,
                pagination_json TEXT NOT NULL,
                comments_json TEXT NOT NULL,
                parent_snapshot_id INTEGER,
                diff_status TEXT NOT NULL,
                diff_summary TEXT NOT NULL,
                snapshot_file TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS experience_events (
                exp_id INTEGER PRIMARY KEY AUTOINCREMENT,
                utc TEXT NOT NULL,
                lane TEXT NOT NULL,
                action_kind TEXT NOT NULL,
                snapshot_id INTEGER,
                url TEXT NOT NULL,
                title TEXT NOT NULL,
                scroll_offset INTEGER NOT NULL DEFAULT 0,
                viewport_chars INTEGER NOT NULL DEFAULT 0,
                total_chars INTEGER NOT NULL DEFAULT 0,
                visible_text TEXT NOT NULL,
                selected_json TEXT NOT NULL,
                unselected_candidates_json TEXT NOT NULL,
                change_status TEXT NOT NULL,
                diff_summary TEXT NOT NULL,
                search_mode TEXT NOT NULL DEFAULT '',
                consumed_by_subject INTEGER NOT NULL DEFAULT 0,
                note TEXT NOT NULL DEFAULT '',
                FOREIGN KEY(snapshot_id) REFERENCES web_snapshots(snapshot_id)
            );

            CREATE TABLE IF NOT EXISTS model_outputs (
                output_id INTEGER PRIMARY KEY AUTOINCREMENT,
                utc TEXT NOT NULL,
                lane TEXT NOT NULL,
                gen_seq INTEGER NOT NULL,
                model_kind TEXT NOT NULL,
                is_formal INTEGER NOT NULL DEFAULT 0,
                decision_source TEXT NOT NULL,
                visibility TEXT NOT NULL DEFAULT 'private_only',
                finish_reason TEXT NOT NULL,
                tokens_count INTEGER NOT NULL,
                active_ctx_tokens INTEGER NOT NULL,
                perceived_exp_ids_json TEXT NOT NULL,
                context_scope_json TEXT NOT NULL DEFAULT '{}',
                raw_text TEXT NOT NULL,
                text_sha256 TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS explicit_requests (
                request_id TEXT PRIMARY KEY,
                created_utc TEXT NOT NULL,
                origin TEXT NOT NULL,
                requester TEXT NOT NULL,
                source_event_ref TEXT NOT NULL,
                verbatim_text TEXT NOT NULL,
                delegation_mode TEXT NOT NULL,
                status TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                consumed_by_subject INTEGER NOT NULL DEFAULT 0,
                error TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS assistant_receipts (
                receipt_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                created_utc TEXT NOT NULL,
                executor TEXT NOT NULL,
                status TEXT NOT NULL,
                delegation_mode TEXT NOT NULL,
                sources_json TEXT NOT NULL,
                verbatim_quotes_json TEXT NOT NULL,
                findings_text TEXT NOT NULL,
                uncertainties_json TEXT NOT NULL,
                error TEXT NOT NULL DEFAULT '',
                not_consumed_by_9b INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY(request_id) REFERENCES explicit_requests(request_id)
            );

            CREATE TABLE IF NOT EXISTS diagnostic_inbox (
                inbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_lane TEXT NOT NULL,
                request_id TEXT NOT NULL,
                receipt_id TEXT NOT NULL,
                delivered_utc TEXT NOT NULL,
                origin TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                not_consumed_by_9b INTEGER NOT NULL DEFAULT 1,
                UNIQUE(request_id, target_lane),
                FOREIGN KEY(request_id) REFERENCES explicit_requests(request_id),
                FOREIGN KEY(receipt_id) REFERENCES assistant_receipts(receipt_id)
            );

            CREATE TABLE IF NOT EXISTS derived_notes (
                note_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_utc TEXT NOT NULL,
                provenance_kind TEXT NOT NULL,
                source_table TEXT NOT NULL,
                source_id TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                is_replay_copy INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS works (
                work_id TEXT PRIMARY KEY,
                created_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL,
                author_lane TEXT NOT NULL,
                title TEXT NOT NULL,
                current_rev INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS work_revisions (
                work_id TEXT NOT NULL,
                rev INTEGER NOT NULL,
                created_utc TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                body_sha256 TEXT NOT NULL,
                change_note TEXT NOT NULL,
                reverted_from_rev INTEGER,
                PRIMARY KEY(work_id, rev),
                FOREIGN KEY(work_id) REFERENCES works(work_id)
            );

            CREATE TABLE IF NOT EXISTS trace_links (
                link_id INTEGER PRIMARY KEY AUTOINCREMENT,
                utc TEXT NOT NULL,
                src_table TEXT NOT NULL,
                src_id TEXT NOT NULL,
                dst_table TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                link_kind TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS replay_copies (
                replay_id TEXT PRIMARY KEY,
                created_utc TEXT NOT NULL,
                source_snapshot_id INTEGER NOT NULL,
                view_kind TEXT NOT NULL,
                rendered_text TEXT NOT NULL,
                notes TEXT NOT NULL,
                FOREIGN KEY(source_snapshot_id) REFERENCES web_snapshots(snapshot_id)
            );

            CREATE TABLE IF NOT EXISTS pending_subject_queue (
                queue_id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_exp_id INTEGER NOT NULL UNIQUE,
                event_key TEXT NOT NULL UNIQUE,
                action_kind TEXT NOT NULL,
                title TEXT NOT NULL,
                perception_text TEXT NOT NULL,
                status TEXT NOT NULL,
                enqueued_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL,
                expires_utc TEXT,
                retracted INTEGER NOT NULL DEFAULT 0,
                superseded_by_exp_id INTEGER,
                attempts INTEGER NOT NULL DEFAULT 0,
                skip_reason TEXT NOT NULL DEFAULT '',
                reconciled_from_subject_db INTEGER NOT NULL DEFAULT 0,
                consumed_tokens INTEGER NOT NULL DEFAULT 0,
                pre_perceive_ctx_start INTEGER,
                pre_perceive_ctx_end INTEGER,
                input_span_start_abs_pos INTEGER,
                input_span_end_abs_pos INTEGER,
                FOREIGN KEY(original_exp_id) REFERENCES experience_events(exp_id)
            );

            CREATE TABLE IF NOT EXISTS load_instances (
                load_instance_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                created_utc TEXT NOT NULL,
                pid INTEGER NOT NULL,
                mode TEXT NOT NULL,
                identity_sha256 TEXT NOT NULL,
                attestation_sha256 TEXT NOT NULL,
                transient_telemetry_json TEXT NOT NULL,
                attestation_json TEXT NOT NULL
            );
            """
        )
        # Safe additive migration for existing DBs created before context_scope_json
        mo_cols = {str(r[1]) for r in self.conn.execute("PRAGMA table_info(model_outputs)").fetchall()}
        if "context_scope_json" not in mo_cols:
            self.conn.execute("ALTER TABLE model_outputs ADD COLUMN context_scope_json TEXT NOT NULL DEFAULT '{}'")
        pq_cols = {str(r[1]) for r in self.conn.execute("PRAGMA table_info(pending_subject_queue)").fetchall()}
        if "total_tokens" not in pq_cols:
            self.conn.execute("ALTER TABLE pending_subject_queue ADD COLUMN total_tokens INTEGER")
        if "pause_reason" not in pq_cols:
            self.conn.execute("ALTER TABLE pending_subject_queue ADD COLUMN pause_reason TEXT NOT NULL DEFAULT ''")
        er_cols = {str(r[1]) for r in self.conn.execute("PRAGMA table_info(explicit_requests)").fetchall()}
        if "emit_action" not in er_cols:
            self.conn.execute("ALTER TABLE explicit_requests ADD COLUMN emit_action TEXT NOT NULL DEFAULT ''")
        if "correlation_key" not in er_cols:
            self.conn.execute("ALTER TABLE explicit_requests ADD COLUMN correlation_key TEXT NOT NULL DEFAULT ''")
        if "expires_utc" not in er_cols:
            self.conn.execute("ALTER TABLE explicit_requests ADD COLUMN expires_utc TEXT NOT NULL DEFAULT ''")
        ar_cols = {str(r[1]) for r in self.conn.execute("PRAGMA table_info(assistant_receipts)").fetchall()}
        if "correlation_key" not in ar_cols:
            self.conn.execute("ALTER TABLE assistant_receipts ADD COLUMN correlation_key TEXT NOT NULL DEFAULT ''")
        if "content_sha256" not in ar_cols:
            self.conn.execute("ALTER TABLE assistant_receipts ADD COLUMN content_sha256 TEXT NOT NULL DEFAULT ''")
        if "incomplete_items_json" not in ar_cols:
            self.conn.execute("ALTER TABLE assistant_receipts ADD COLUMN incomplete_items_json TEXT NOT NULL DEFAULT '[]'")
        if "raw_roundtrip_json" not in ar_cols:
            self.conn.execute("ALTER TABLE assistant_receipts ADD COLUMN raw_roundtrip_json TEXT NOT NULL DEFAULT '{}'")
        if "delivery_policy" not in ar_cols:
            self.conn.execute("ALTER TABLE assistant_receipts ADD COLUMN delivery_policy TEXT NOT NULL DEFAULT 'deliver_to_subject'")
        if "authorization_source" not in er_cols:
            self.conn.execute("ALTER TABLE explicit_requests ADD COLUMN authorization_source TEXT NOT NULL DEFAULT ''")
        if "hold_reason" not in er_cols:
            self.conn.execute("ALTER TABLE explicit_requests ADD COLUMN hold_reason TEXT NOT NULL DEFAULT ''")
        if "action_kind" not in er_cols:
            self.conn.execute("ALTER TABLE explicit_requests ADD COLUMN action_kind TEXT NOT NULL DEFAULT 'assistant_query'")
        if "action_params_json" not in er_cols:
            self.conn.execute("ALTER TABLE explicit_requests ADD COLUMN action_params_json TEXT NOT NULL DEFAULT '{}'")
        if "grant_id" not in er_cols:
            self.conn.execute("ALTER TABLE explicit_requests ADD COLUMN grant_id TEXT NOT NULL DEFAULT ''")
        if "origin_actor" not in er_cols:
            self.conn.execute("ALTER TABLE explicit_requests ADD COLUMN origin_actor TEXT NOT NULL DEFAULT ''")
        if "output_span_json" not in er_cols:
            self.conn.execute("ALTER TABLE explicit_requests ADD COLUMN output_span_json TEXT NOT NULL DEFAULT '[]'")
        if "payload_sha256" not in er_cols:
            self.conn.execute("ALTER TABLE explicit_requests ADD COLUMN payload_sha256 TEXT NOT NULL DEFAULT ''")
        # Order 50: reading provenance, intervals, cursor & continuation columns (initialized strictly at startup!)
        exp_cols = {str(r[1]) for r in self.conn.execute("PRAGMA table_info(experience_events)").fetchall()}
        for col_name, col_def in (
            ("acquisition_kind", "TEXT NOT NULL DEFAULT ''"),
            ("presentation_origin", "TEXT NOT NULL DEFAULT ''"),
            ("snapshot_fetched_utc", "TEXT NOT NULL DEFAULT ''"),
            ("presented_utc", "TEXT NOT NULL DEFAULT ''"),
            ("presented_start_char", "INTEGER NOT NULL DEFAULT 0"),
            ("presented_end_char", "INTEGER NOT NULL DEFAULT 0"),
            ("unseen_intervals_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("next_cursor_char", "INTEGER"),
            ("reading_status", "TEXT NOT NULL DEFAULT ''"),
            ("is_first_presentation", "INTEGER NOT NULL DEFAULT 1"),
            ("reading_group_id", "TEXT NOT NULL DEFAULT ''"),
            ("link_candidates_ref_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("retracted_remainder", "INTEGER NOT NULL DEFAULT 0"),
            ("preserved_consumed_tokens", "INTEGER NOT NULL DEFAULT 0"),
        ):
            if col_name not in exp_cols:
                self.conn.execute(f"ALTER TABLE experience_events ADD COLUMN {col_name} {col_def}")
        if "reading_group_id" not in pq_cols:
            self.conn.execute("ALTER TABLE pending_subject_queue ADD COLUMN reading_group_id TEXT NOT NULL DEFAULT ''")
        if "segment_start_char" not in pq_cols:
            self.conn.execute("ALTER TABLE pending_subject_queue ADD COLUMN segment_start_char INTEGER")
        if "segment_end_char" not in pq_cols:
            self.conn.execute("ALTER TABLE pending_subject_queue ADD COLUMN segment_end_char INTEGER")
        # Order 50 (b): idempotency keys on works/work_revisions (strictly initialized here, NEVER in request handlers!)
        wk_cols = {str(r[1]) for r in self.conn.execute("PRAGMA table_info(works)").fetchall()}
        if "idempotency_key" not in wk_cols:
            self.conn.execute("ALTER TABLE works ADD COLUMN idempotency_key TEXT")
        wr_cols = {str(r[1]) for r in self.conn.execute("PRAGMA table_info(work_revisions)").fetchall()}
        if "idempotency_key" not in wr_cols:
            self.conn.execute("ALTER TABLE work_revisions ADD COLUMN idempotency_key TEXT")
        self.conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_works_idempotency_key ON works(idempotency_key) WHERE idempotency_key IS NOT NULL AND idempotency_key != ''"
        )
        self.conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_work_rev_idempotency_key ON work_revisions(work_id, idempotency_key) WHERE idempotency_key IS NOT NULL AND idempotency_key != ''"
        )
        now = utc_now()
        defaults = {
            "schema_version": str(SCHEMA_VERSION),
            "status": "idle",
            "pause_requested": "0",
            "stop_requested": "0",
            "backend_kind": "none",
            "is_formal": "0",
            "last_error": "",
            "created_utc": now,
        }
        for k, v in defaults.items():
            self.conn.execute(
                "INSERT OR IGNORE INTO runtime_state(key, value_text, updated_utc) VALUES(?,?,?)",
                (k, v, now),
            )
        self.conn.commit()

    def _seed_sources(self) -> None:
        for s in PUBLIC_SOURCES:
            self.conn.execute(
                """
                INSERT OR IGNORE INTO web_sources(source_id, name, kind, url, host, status, notes)
                VALUES(?,?,?,?,?,?,?)
                """,
                (s.source_id, s.name, s.kind, s.feed_url, s.host, "configured", s.notes),
            )
        for u in KNOWN_UNREACHABLE_SOURCES:
            self.conn.execute(
                """
                INSERT OR IGNORE INTO web_sources(source_id, name, kind, url, host, status, notes)
                VALUES(?,?,?,?,?,?,?)
                """,
                (u["source_id"], u["name"], "known_unreachable", u["url"], u["url"].split("/")[2], u["status"], u["reason"]),
            )
        self.conn.commit()

    def set_state(self, key: str, value: str) -> None:
        with self._tx():
            self.conn.execute(
                "INSERT INTO runtime_state(key, value_text, updated_utc) VALUES(?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value_text=excluded.value_text, updated_utc=excluded.updated_utc",
                (key, str(value), utc_now()),
            )

    def get_state(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self.conn.execute("SELECT value_text FROM runtime_state WHERE key=?", (key,)).fetchone()
            return str(row["value_text"]) if row else default

    def all_state(self) -> dict[str, str]:
        with self._lock:
            return {str(r["key"]): str(r["value_text"]) for r in self.conn.execute("SELECT key, value_text FROM runtime_state").fetchall()}

    def update_source_status(self, source_id: str, status: str, error: str = "") -> None:
        with self._tx():
            self.conn.execute(
                "UPDATE web_sources SET status=?, last_fetch_utc=?, last_error=? WHERE source_id=?",
                (status, utc_now(), error[:400], source_id),
            )

    def latest_snapshot_for_url(self, final_url: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM web_snapshots WHERE final_url=? ORDER BY snapshot_id DESC LIMIT 1",
                (final_url,),
            ).fetchone()
            return dict(row) if row else None

    def record_snapshot(
        self,
        *,
        source_id: str,
        requested_url: str,
        final_url: str,
        http_status: int,
        content_type: str,
        raw_sha256: str,
        raw_bytes_len: int,
        fetched_utc: str,
        robots_allowed: bool,
        content_signals: list[str],
        redirects: list[str],
        title: str,
        parsed_text: str,
        links: list[dict[str, str]],
        pagination: list[dict[str, str]],
        comments: list[dict[str, Any]],
        diff_status: str,
        diff_summary: str,
        parent_snapshot_id: int | None = None,
        snapshot_file: str = "",
    ) -> int:
        with self._tx():
            cur = self.conn.execute(
                """
                INSERT INTO web_snapshots(
                    source_id, requested_url, final_url, http_status, content_type,
                    raw_sha256, raw_bytes_len, fetched_utc, robots_allowed,
                    content_signals_json, redirects_json, title, parsed_text,
                    links_json, pagination_json, comments_json, parent_snapshot_id,
                    diff_status, diff_summary, snapshot_file
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    source_id,
                    requested_url,
                    final_url,
                    int(http_status),
                    content_type,
                    raw_sha256,
                    int(raw_bytes_len),
                    fetched_utc,
                    1 if robots_allowed else 0,
                    _jdump(content_signals),
                    _jdump(redirects),
                    title,
                    parsed_text,
                    _jdump(links),
                    _jdump(pagination),
                    _jdump(comments),
                    parent_snapshot_id,
                    diff_status,
                    diff_summary,
                    snapshot_file,
                ),
            )
            return int(cur.lastrowid)

    def record_experience(
        self,
        *,
        lane: str,
        action_kind: str,
        snapshot_id: int | None,
        url: str,
        title: str,
        scroll_offset: int,
        viewport_chars: int,
        total_chars: int,
        visible_text: str,
        selected: dict[str, Any],
        unselected_candidates: list[dict[str, Any]],
        change_status: str,
        diff_summary: str,
        search_mode: str = "",
        consumed_by_subject: bool = False,
        note: str = "",
        acquisition_kind: str = "",
        presentation_origin: str = "",
        snapshot_fetched_utc: str = "",
        presented_utc: str = "",
        presented_start_char: int | None = None,
        presented_end_char: int | None = None,
        unseen_intervals: list[list[int]] | None = None,
        next_cursor_char: int | None = None,
        reading_status: str = "",
        is_first_presentation: bool = True,
        reading_group_id: str = "",
        link_candidates_ref: dict[str, Any] | None = None,
    ) -> int:
        if lane not in VALID_LANES:
            raise ValueError(f"非法泳道：{lane}")
        now = utc_now()
        p_start = int(scroll_offset) if presented_start_char is None else int(presented_start_char)
        p_end = (p_start + len(visible_text)) if presented_end_char is None else int(presented_end_char)
        p_utc = presented_utc or now
        with self._tx():
            cur = self.conn.execute(
                """
                INSERT INTO experience_events(
                    utc, lane, action_kind, snapshot_id, url, title,
                    scroll_offset, viewport_chars, total_chars, visible_text,
                    selected_json, unselected_candidates_json, change_status,
                    diff_summary, search_mode, consumed_by_subject, note,
                    acquisition_kind, presentation_origin, snapshot_fetched_utc,
                    presented_utc, presented_start_char, presented_end_char,
                    unseen_intervals_json, next_cursor_char, reading_status,
                    is_first_presentation, reading_group_id, link_candidates_ref_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    now,
                    lane,
                    action_kind,
                    snapshot_id,
                    url,
                    title,
                    int(scroll_offset),
                    int(viewport_chars),
                    int(total_chars),
                    visible_text,
                    _jdump(selected),
                    _jdump(unselected_candidates),
                    change_status,
                    diff_summary,
                    search_mode,
                    1 if consumed_by_subject else 0,
                    note,
                    str(acquisition_kind or ""),
                    str(presentation_origin or ""),
                    str(snapshot_fetched_utc or ""),
                    p_utc,
                    p_start,
                    p_end,
                    _jdump(unseen_intervals if unseen_intervals is not None else []),
                    None if next_cursor_char is None else int(next_cursor_char),
                    str(reading_status or ""),
                    1 if is_first_presentation else 0,
                    str(reading_group_id or ""),
                    _jdump(link_candidates_ref or {}),
                ),
            )
            exp_id = int(cur.lastrowid)
            if snapshot_id is not None:
                self.conn.execute(
                    "INSERT INTO trace_links(utc, src_table, src_id, dst_table, dst_id, link_kind) VALUES(?,?,?,?,?,?)",
                    (now, "web_snapshots", str(snapshot_id), "experience_events", str(exp_id), action_kind),
                )
            return exp_id

    def record_model_output(
        self,
        *,
        gen_seq: int,
        model_kind: str,
        is_formal: bool,
        decision_source: str,
        finish_reason: str,
        tokens_count: int,
        active_ctx_tokens: int,
        perceived_exp_ids: list[int],
        raw_text: str,
        context_scope: dict[str, Any] | None = None,
    ) -> int:
        scope = dict(context_scope or {})
        eff_ids = {int(x) for x in scope.get("effective_active_ctx_exp_ids", perceived_exp_ids)}
        pre_eff_ids = {int(x) for x in scope.get("pre_gen_effective_active_ctx_exp_ids", [])}
        evicted_set = {int(x) for x in scope.get("evicted_exp_ids", [])}
        with self._tx():
            cur = self.conn.execute(
                """
                INSERT INTO model_outputs(
                    utc, lane, gen_seq, model_kind, is_formal, decision_source,
                    visibility, finish_reason, tokens_count, active_ctx_tokens,
                    perceived_exp_ids_json, context_scope_json, raw_text, text_sha256
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    utc_now(),
                    "subject",
                    int(gen_seq),
                    model_kind,
                    1 if is_formal else 0,
                    decision_source,
                    "private_only",
                    finish_reason,
                    int(tokens_count),
                    int(active_ctx_tokens),
                    _jdump([int(x) for x in perceived_exp_ids]),
                    _jdump(scope),
                    raw_text,
                    _sha256_text(raw_text),
                ),
            )
            out_id = int(cur.lastrowid)
            for eid in perceived_exp_ids:
                eid_i = int(eid)
                if eid_i in pre_eff_ids and eid_i in evicted_set:
                    lkind = "effective_at_gen_start_evicted_mid_gen"
                elif eid_i in evicted_set:
                    lkind = "evicted_prior_perceived"
                elif eid_i in eff_ids or eid_i in pre_eff_ids:
                    lkind = "effective_in_active_ctx"
                else:
                    lkind = "context_preceding"
                self.conn.execute(
                    "INSERT INTO trace_links(utc, src_table, src_id, dst_table, dst_id, link_kind) VALUES(?,?,?,?,?,?)",
                    (utc_now(), "experience_events", str(eid_i), "model_outputs", str(out_id), lkind),
                )
            return out_id

    def submit_explicit_request(
        self,
        *,
        origin: str,
        requester: str,
        verbatim_text: str,
        source_event_ref: str = "",
        delegation_mode: str = "whole_task",
        idempotency_key: str | None = None,
        request_id: str | None = None,
        emit_action: str = "",
        correlation_key: str = "",
        expires_utc: str = "",
        status: str = "pending",
        authorization_source: str = "",
        hold_reason: str = "",
        action_kind: str = "assistant_query",
        action_params: dict[str, Any] | None = None,
        grant_id: str = "",
        origin_actor: str = "",
        output_span: list[int] | None = None,
        payload_sha256: str = "",
    ) -> tuple[str, bool]:
        """Insert an explicit out-of-band natural-language request (idempotent, thread-safe)."""
        if origin not in VALID_REQUEST_ORIGINS:
            raise ValueError(f"非法请求来源：{origin}")
        if delegation_mode not in VALID_DELEGATION_MODES:
            raise ValueError(f"非法委派模式：{delegation_mode}")
        text = str(verbatim_text or "").strip()
        if not text:
            raise ValueError("显式请求原文不能为空。")
        idem = idempotency_key or _sha256_text(f"{origin}|{requester}|{source_event_ref}|{text}|{emit_action}|{status}|{action_kind}|{origin_actor}")
        with self._tx():
            existing = self.conn.execute(
                "SELECT request_id FROM explicit_requests WHERE idempotency_key=?", (idem,)
            ).fetchone()
            if existing:
                return str(existing["request_id"]), False
            rid = request_id or f"req_{secrets.token_hex(6)}"
            self.conn.execute(
                """
                INSERT INTO explicit_requests(
                    request_id, created_utc, origin, requester, source_event_ref,
                    verbatim_text, delegation_mode, status, idempotency_key, consumed_by_subject,
                    emit_action, correlation_key, expires_utc, authorization_source, hold_reason,
                    action_kind, action_params_json, grant_id, origin_actor, output_span_json, payload_sha256
                ) VALUES(?,?,?,?,?,?,?,?,?,0,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    rid, utc_now(), origin, requester, source_event_ref, text,
                    delegation_mode, str(status or "pending"), idem,
                    str(emit_action or ""), str(correlation_key or ""), str(expires_utc or ""),
                    str(authorization_source or ""), str(hold_reason or "")[:400],
                    str(action_kind or "assistant_query"), _jdump(action_params or {}), str(grant_id or ""),
                    str(origin_actor or ""), _jdump(output_span or []), str(payload_sha256 or _sha256_text(text)),
                ),
            )
            return rid, True

    def claim_request_for_dispatch(self, request_id: str) -> bool:
        """Atomically transition pending -> dispatched_in_flight so one request executes AT MOST ONCE."""
        with self._tx():
            cur = self.conn.execute(
                "UPDATE explicit_requests SET status='dispatched_in_flight', hold_reason='' "
                "WHERE request_id=? AND status='pending'",
                (str(request_id),),
            )
            return cur.rowcount == 1

    def retract_explicit_request(self, request_id: str, *, reason: str = "retracted_by_user") -> dict[str, Any]:
        """Retract a request: pending -> retracted; in-flight -> retracted_after_dispatch (result still preserved)."""
        with self._tx():
            row = self.conn.execute(
                "SELECT request_id, status FROM explicit_requests WHERE request_id=?", (str(request_id),)
            ).fetchone()
            if not row:
                raise ValueError(f"未找到显式请求：{request_id}")
            st = str(row["status"])
            if st in ("retracted", "retracted_after_dispatch"):
                return {"request_id": str(request_id), "status": st, "changed": False}
            if st == "dispatched_in_flight":
                new_st = "retracted_after_dispatch"
            elif st in ("pending", "held_user_control", "held_ambiguous_not_executed"):
                new_st = "retracted"
            else:
                return {"request_id": str(request_id), "status": st, "changed": False}
            self.conn.execute(
                "UPDATE explicit_requests SET status=?, hold_reason=? WHERE request_id=?",
                (new_st, str(reason)[:300], str(request_id)),
            )
            return {"request_id": str(request_id), "status": new_st, "changed": True}

    def record_assistant_receipt(
        self,
        *,
        request_id: str,
        executor: str,
        status: str,
        delegation_mode: str,
        sources: list[dict[str, Any]],
        verbatim_quotes: list[str],
        findings_text: str,
        uncertainties: list[str],
        target_lane: str = "team_diagnostic_isolated",
        error: str = "",
        not_consumed_by_9b: bool = True,
        receipt_id: str | None = None,
        correlation_key: str = "",
        content_sha256: str = "",
        incomplete_items: list[str] | None = None,
        raw_roundtrip: dict[str, Any] | None = None,
        delivery_policy: str = "deliver_to_subject",
    ) -> tuple[str, bool]:
        """Persist immutable assistant receipt and deliver ONCE to target inbox (thread-safe)."""
        if target_lane not in VALID_LANES:
            raise ValueError(f"非法目标泳道：{target_lane}")
        with self._tx():
            req_row = self.conn.execute("SELECT * FROM explicit_requests WHERE request_id=?", (request_id,)).fetchone()
            if not req_row:
                raise ValueError(f"未找到显式请求：{request_id}")
            existing_inbox = self.conn.execute(
                "SELECT receipt_id FROM diagnostic_inbox WHERE request_id=? AND target_lane=?",
                (request_id, target_lane),
            ).fetchone()
            if existing_inbox:
                return str(existing_inbox["receipt_id"]), False

            rc_id = receipt_id or f"rc_{secrets.token_hex(6)}"
            eff_corr = str(correlation_key or (req_row["correlation_key"] if "correlation_key" in req_row.keys() else "") or "")
            eff_sha = str(content_sha256 or _sha256_text(findings_text))
            inc_list = [str(x) for x in (incomplete_items or []) if str(x).strip()]
            self.conn.execute(
                """
                INSERT INTO assistant_receipts(
                    receipt_id, request_id, created_utc, executor, status, delegation_mode,
                    sources_json, verbatim_quotes_json, findings_text, uncertainties_json,
                    error, not_consumed_by_9b, correlation_key, content_sha256, incomplete_items_json,
                    raw_roundtrip_json, delivery_policy
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    rc_id, request_id, utc_now(), executor, status, delegation_mode,
                    _jdump(sources), _jdump(verbatim_quotes), findings_text,
                    _jdump(uncertainties), error, 1 if not_consumed_by_9b else 0,
                    eff_corr, eff_sha, _jdump(inc_list), _jdump(raw_roundtrip or {}),
                    str(delivery_policy or "deliver_to_subject"),
                ),
            )
            self.conn.execute(
                "INSERT INTO diagnostic_inbox(target_lane, request_id, receipt_id, delivered_utc, origin, summary_text, not_consumed_by_9b) "
                "VALUES(?,?,?,?,?,?,?)",
                (target_lane, request_id, rc_id, utc_now(), str(req_row["origin"]), (findings_text or error)[:800], 1 if not_consumed_by_9b else 0),
            )
            cur_req_st = str(req_row["status"] or "")
            # Preserve `retracted_after_dispatch` and distinguish explicit `failed` vs uncertain `outcome_unknown`!
            if cur_req_st == "retracted_after_dispatch":
                new_req_st = "retracted_after_dispatch"
            elif status == "ok":
                new_req_st = "completed"
            elif status == "outcome_unknown":
                new_req_st = "outcome_unknown"
            else:
                new_req_st = "failed"
            self.conn.execute(
                "UPDATE explicit_requests SET status=?, error=? WHERE request_id=?",
                (new_req_st, error[:400], request_id),
            )
            self.conn.execute(
                "INSERT INTO trace_links(utc, src_table, src_id, dst_table, dst_id, link_kind) VALUES(?,?,?,?,?,?)",
                (utc_now(), "explicit_requests", request_id, "assistant_receipts", rc_id, "receipt_for"),
            )
            return rc_id, True

    def mark_receipt_consumed_by_subject(self, receipt_id: str, exp_id: int) -> None:
        """Flip not_consumed_by_9b=0 ONLY after subject genuinely perceived >0 tokens of the receipt."""
        with self._tx():
            rc_row = self.conn.execute(
                "SELECT request_id FROM assistant_receipts WHERE receipt_id=?", (str(receipt_id),)
            ).fetchone()
            if not rc_row:
                raise ValueError(f"未找到助手回执：{receipt_id}")
            self.conn.execute("UPDATE assistant_receipts SET not_consumed_by_9b=0 WHERE receipt_id=?", (str(receipt_id),))
            self.conn.execute("UPDATE diagnostic_inbox SET not_consumed_by_9b=0 WHERE receipt_id=? AND target_lane='subject'", (str(receipt_id),))
            self.conn.execute("UPDATE explicit_requests SET consumed_by_subject=1 WHERE request_id=?", (str(rc_row["request_id"]),))
            self.conn.execute(
                "INSERT INTO trace_links(utc, src_table, src_id, dst_table, dst_id, link_kind) VALUES(?,?,?,?,?,?)",
                (utc_now(), "assistant_receipts", str(receipt_id), "experience_events", str(int(exp_id)), "delivered_to_subject"),
            )

    def add_derived_note(
        self,
        *,
        provenance_kind: str,
        source_table: str,
        source_id: str,
        title: str,
        body: str,
        is_replay_copy: bool = False,
    ) -> int:
        if provenance_kind not in VALID_PROVENANCE:
            raise ValueError(f"非法出处标签：{provenance_kind}")
        with self._tx():
            cur = self.conn.execute(
                "INSERT INTO derived_notes(created_utc, provenance_kind, source_table, source_id, title, body, is_replay_copy) "
                "VALUES(?,?,?,?,?,?,?)",
                (utc_now(), provenance_kind, source_table, str(source_id), title, body, 1 if is_replay_copy else 0),
            )
            return int(cur.lastrowid)

    def create_work(
        self,
        *,
        title: str,
        body: str,
        author_lane: str = "operator",
        change_note: str = "初始草稿",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Thread-safe atomic work creation (zero runtime DDL; explicit 409-ready idempotency conflict)."""
        idem = str(idempotency_key or "").strip() or None
        body_sha = _sha256_text(body)
        with self._tx():
            if idem is not None:
                ex = self.conn.execute(
                    "SELECT w.work_id, w.author_lane, w.current_rev, r.title AS r1_title, r.body_sha256 AS r1_sha "
                    "FROM works w JOIN work_revisions r ON w.work_id=r.work_id AND r.rev=1 "
                    "WHERE w.idempotency_key=?",
                    (idem,),
                ).fetchone()
                if ex is not None:
                    if (
                        str(ex["r1_title"]) != str(title)
                        or str(ex["r1_sha"]) != body_sha
                        or str(ex["author_lane"]) != str(author_lane)
                    ):
                        raise IdempotencyConflictError(
                            f"idempotency_conflict:work_create:key={idem}",
                            existing_ref={"work_id": str(ex["work_id"]), "rev": int(ex["current_rev"]), "title": str(ex["r1_title"])},
                        )
                    return {"work_id": str(ex["work_id"]), "rev": int(ex["current_rev"]), "title": str(ex["r1_title"]), "created_new": False, "idempotent_replay": True}
            wid = f"work_{secrets.token_hex(8)}"
            now = utc_now()
            self.conn.execute(
                "INSERT INTO works(work_id, created_utc, updated_utc, author_lane, title, current_rev, idempotency_key) VALUES(?,?,?,?,?,1,?)",
                (wid, now, now, author_lane, title, idem),
            )
            self.conn.execute(
                "INSERT INTO work_revisions(work_id, rev, created_utc, title, body, body_sha256, change_note, reverted_from_rev, idempotency_key) "
                "VALUES(?,1,?,?,?,?,?,NULL,?)",
                (wid, now, title, body, body_sha, change_note, idem),
            )
            return {"work_id": wid, "rev": 1, "title": title, "created_new": True, "idempotent_replay": False}

    def revise_work(
        self,
        *,
        work_id: str,
        title: str,
        body: str,
        change_note: str = "修订",
        reverted_from_rev: int | None = None,
        expected_rev: int | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Thread-safe atomic revision with zero runtime DDL, CAS expected_rev and explicit idempotency conflict."""
        idem = str(idempotency_key or "").strip() or None
        body_sha = _sha256_text(body)
        with self._tx():
            if idem is not None:
                ex = self.conn.execute(
                    "SELECT rev, title, body_sha256, reverted_from_rev FROM work_revisions WHERE work_id=? AND idempotency_key=?",
                    (work_id, idem),
                ).fetchone()
                if ex is not None:
                    ex_rev_from = int(ex["reverted_from_rev"]) if ex["reverted_from_rev"] is not None else None
                    if (
                        str(ex["title"]) != str(title)
                        or str(ex["body_sha256"]) != body_sha
                        or ex_rev_from != (int(reverted_from_rev) if reverted_from_rev is not None else None)
                    ):
                        raise IdempotencyConflictError(
                            f"idempotency_conflict:work_revise:work={work_id}:key={idem}",
                            existing_ref={"work_id": work_id, "rev": int(ex["rev"]), "title": str(ex["title"])},
                        )
                    return {"work_id": work_id, "rev": int(ex["rev"]), "title": str(ex["title"]), "created_new": False, "idempotent_replay": True}
            w = self.conn.execute("SELECT * FROM works WHERE work_id=?", (work_id,)).fetchone()
            if not w:
                raise ValueError(f"未找到作品：{work_id}")
            cur_rev = int(w["current_rev"])
            if expected_rev is not None and cur_rev != int(expected_rev):
                raise RevisionConflictError(
                    f"rev_conflict:expected={int(expected_rev)},actual={cur_rev}",
                    expected_rev=int(expected_rev),
                    actual_rev=cur_rev,
                )
            next_rev = cur_rev + 1
            now = utc_now()
            self.conn.execute(
                "INSERT INTO work_revisions(work_id, rev, created_utc, title, body, body_sha256, change_note, reverted_from_rev, idempotency_key) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (work_id, next_rev, now, title, body, body_sha, change_note, reverted_from_rev, idem),
            )
            self.conn.execute(
                "UPDATE works SET updated_utc=?, title=?, current_rev=? WHERE work_id=?",
                (now, title, next_rev, work_id),
            )
            return {"work_id": work_id, "rev": next_rev, "title": title, "created_new": True, "idempotent_replay": False}

    def undo_work_to_rev(
        self,
        *,
        work_id: str,
        target_rev: int,
        expected_rev: int | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Thread-safe atomic undo inside one transaction (preserves full revision history)."""
        with self._tx():
            row = self.conn.execute(
                "SELECT * FROM work_revisions WHERE work_id=? AND rev=?", (work_id, int(target_rev))
            ).fetchone()
            if not row:
                raise ValueError(f"未找到作品版本：{work_id} r{target_rev}")
            return self.revise_work(
                work_id=work_id,
                title=str(row["title"]),
                body=str(row["body"]),
                change_note=f"撤销回退至 r{int(target_rev)}（保留历史修订）",
                reverted_from_rev=int(target_rev),
                expected_rev=expected_rev,
                idempotency_key=idempotency_key,
            )

    def search_offline_cache(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Explicitly labeled offline search over previously fetched local snapshots only."""
        q = str(query or "").strip()
        if not q:
            return []
        like = f"%{q}%"
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT snapshot_id, source_id, final_url, title, fetched_utc, substr(parsed_text, 1, 320) AS excerpt, raw_sha256
                FROM web_snapshots
                WHERE title LIKE ? OR parsed_text LIKE ?
                ORDER BY snapshot_id DESC LIMIT ?
                """,
                (like, like, int(limit)),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["search_mode"] = "offline_cache_fallback"
                out.append(d)
            return out

    def create_replay_copy(self, *, source_snapshot_id: int, view_kind: str, rendered_text: str, notes: str) -> str:
        """Store an isolated replay view copy without mutating main individual state."""
        rid = f"rpl_{secrets.token_hex(5)}"
        with self._tx():
            self.conn.execute(
                "INSERT INTO replay_copies(replay_id, created_utc, source_snapshot_id, view_kind, rendered_text, notes) VALUES(?,?,?,?,?,?)",
                (rid, utc_now(), int(source_snapshot_id), view_kind, rendered_text, notes),
            )
            return rid

    def enqueue_pending_subject(
        self,
        *,
        original_exp_id: int,
        action_kind: str,
        title: str,
        perception_text: str,
        expires_utc: str | None = None,
        reading_group_id: str = "",
        segment_start_char: int | None = None,
        segment_end_char: int | None = None,
    ) -> tuple[int, bool]:
        """Durably queue a subject experience behind an active pause or segmented read (idempotent by exp_id)."""
        eid = int(original_exp_id)
        ekey = f"web_exp_{eid}"
        with self._tx():
            existing = self.conn.execute(
                "SELECT queue_id FROM pending_subject_queue WHERE original_exp_id=?",
                (eid,),
            ).fetchone()
            if existing:
                return int(existing["queue_id"]), False
            now = utc_now()
            cur = self.conn.execute(
                """
                INSERT INTO pending_subject_queue(
                    original_exp_id, event_key, action_kind, title, perception_text,
                    status, enqueued_utc, updated_utc, expires_utc,
                    reading_group_id, segment_start_char, segment_end_char
                ) VALUES(?,?,?,?,?,'queued',?,?,?,?,?,?)
                """,
                (
                    eid, ekey, action_kind, title, perception_text, now, now, expires_utc,
                    str(reading_group_id or ""),
                    None if segment_start_char is None else int(segment_start_char),
                    None if segment_end_char is None else int(segment_end_char),
                ),
            )
            return int(cur.lastrowid), True

    def retract_pending_subject(
        self,
        original_exp_id: int,
        *,
        reason: str = "retracted",
        preserved_consumed_tokens: int = 0,
    ) -> bool:
        """Retract ONLY unread remainder; preserve perceived prefix cursor & history when partially consumed."""
        p_tok = max(0, int(preserved_consumed_tokens))
        with self._tx():
            qrow = self.conn.execute(
                "SELECT consumed_tokens, status FROM pending_subject_queue WHERE original_exp_id=? AND status IN ('queued', 'processing', 'partial_pending')",
                (int(original_exp_id),),
            ).fetchone()
            if qrow is None:
                return False
            eff_tok = max(p_tok, int(qrow["consumed_tokens"] or 0))
            if eff_tok > 0:
                q_status = "partial_retracted"
                e_status = "partial_perceived_remainder_retracted"
                note_tag = f"|partial_retracted_kept_{eff_tok}_tok:{reason[:80]}"
            else:
                q_status = "skipped_retracted"
                e_status = "retracted"
                note_tag = f"|retracted:{reason[:80]}"
            cur = self.conn.execute(
                """
                UPDATE pending_subject_queue
                SET retracted=1, status=?, consumed_tokens=?, skip_reason=?, updated_utc=?
                WHERE original_exp_id=? AND status IN ('queued', 'processing', 'partial_pending')
                """,
                (q_status, eff_tok, reason[:200], utc_now(), int(original_exp_id)),
            )
            if cur.rowcount > 0:
                self.conn.execute(
                    "UPDATE experience_events SET reading_status=?, retracted_remainder=1, preserved_consumed_tokens=?, note=note || ? "
                    "WHERE exp_id=? AND consumed_by_subject=0",
                    (e_status, eff_tok, note_tag, int(original_exp_id)),
                )
            return cur.rowcount > 0

    def supersede_pending_subject(self, original_exp_id: int, *, superseded_by_exp_id: int, reason: str = "superseded") -> bool:
        """Mark a queued experience superseded by a newer one so stale content is not re-fed blindly."""
        with self._tx():
            cur = self.conn.execute(
                """
                UPDATE pending_subject_queue
                SET superseded_by_exp_id=?, status='skipped_superseded', skip_reason=?, updated_utc=?
                WHERE original_exp_id=? AND status IN ('queued', 'processing', 'partial_pending')
                """,
                (int(superseded_by_exp_id), reason[:200], utc_now(), int(original_exp_id)),
            )
            return cur.rowcount > 0

    def bind_run_genesis_nonce(self, run_id: str, nonce: str) -> str:
        """Persist immutable per-run genesis nonce; reject conflicting overwrite."""
        n = str(nonce or "").strip()
        if not n:
            return ""
        with self._tx():
            ex_run = self.get_state("subject_run_id", "")
            ex_n = self.get_state("subject_run_genesis_nonce", "")
            if ex_n and ex_n != n:
                raise ValueError(f"run_genesis_nonce_conflict:existing_run={ex_run}")
            if not ex_n:
                self.set_state("subject_run_genesis_nonce", n)
            return n

    def record_load_instance(self, record: dict[str, Any]) -> None:
        """Persist a new independent v2 load-instance record; reject legacy v1, cross-run swaps & conflicts."""
        lid = str(record["load_instance_id"])
        run_id_s = str(record["run_id"])
        schema_s = str(record.get("proof_schema") or "").strip()
        nonce_s = str(record.get("run_genesis_nonce") or "").strip()
        created_s = str(record.get("loaded_utc") or utc_now())
        pid_i = int(record.get("pid") or 0)
        mode_s = str(record.get("mode") or "unknown")
        id_sha_s = str(record.get("model_identity_sha256") or "")
        att_sha_s = str(record.get("attestation_sha256") or "")
        tel_json = _jdump(record.get("transient_telemetry") or {})
        att_json = _jdump(record)
        with self._tx():
            if schema_s == "zb02_load_attestation_v1":
                raise ValueError("legacy_v1_load_attestation_readonly_cannot_attach_to_active_run")
            if schema_s and schema_s != "zb02_load_attestation_v2":
                raise ValueError(f"unsupported_load_attestation_schema:{schema_s}")
            st_run = self.get_state("subject_run_id", "")
            st_nonce = self.get_state("subject_run_genesis_nonce", "")
            if st_run and run_id_s != st_run:
                raise ValueError(f"load_instance_run_id_mismatch:{run_id_s}!={st_run}")
            if st_nonce and nonce_s != st_nonce:
                raise ValueError("load_instance_run_genesis_nonce_mismatch")
            existing = self.conn.execute(
                "SELECT run_id, pid, mode, identity_sha256, attestation_sha256, attestation_json FROM load_instances WHERE load_instance_id=?",
                (lid,),
            ).fetchone()
            if existing is not None:
                if (
                    str(existing["run_id"]) != run_id_s
                    or int(existing["pid"]) != pid_i
                    or str(existing["mode"]) != mode_s
                    or str(existing["identity_sha256"]) != id_sha_s
                    or str(existing["attestation_sha256"]) != att_sha_s
                    or str(existing["attestation_json"]) != att_json
                ):
                    raise ValueError(f"load_instance_id_conflict:{lid}")
                return
            self.conn.execute(
                "INSERT INTO load_instances("
                "load_instance_id, run_id, created_utc, pid, mode, identity_sha256, "
                "attestation_sha256, transient_telemetry_json, attestation_json"
                ") VALUES(?,?,?,?,?,?,?,?,?)",
                (lid, run_id_s, created_s, pid_i, mode_s, id_sha_s, att_sha_s, tel_json, att_json),
            )

    def list_load_instances(self) -> list[dict[str, Any]]:
        return self.query_all("SELECT * FROM load_instances ORDER BY created_utc ASC, load_instance_id ASC")

    def list_works_with_latest(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM works ORDER BY updated_utc DESC, work_id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            items = []
            for r in rows:
                d = dict(r)
                rev = self.conn.execute(
                    "SELECT body FROM work_revisions WHERE work_id=? AND rev=?",
                    (d["work_id"], d["current_rev"]),
                ).fetchone()
                d["latest_body"] = str(rev["body"]) if rev else ""
                items.append(d)
            return items

    def summarize_reading_status(self) -> dict[str, int]:
        """Distinguish complete-text perceived vs partial-fragment perceived vs pending/retracted."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT reading_status, consumed_by_subject, presented_start_char, presented_end_char, total_chars FROM experience_events WHERE lane='subject'"
            ).fetchall()
        counts = {
            "complete_text_perceived": 0,
            "partial_fragment_perceived": 0,
            "partial_perceived_remainder_retracted": 0,
            "pending_continuation": 0,
            "fragment_not_perceived": 0,
            "retracted": 0,
            "legacy_unspecified": 0,
        }
        for r in rows:
            rs = str(r["reading_status"] or "").strip()
            if rs in counts:
                counts[rs] += 1
            elif int(r["consumed_by_subject"] or 0) == 1:
                tc = int(r["total_chars"] or 0)
                ps = int(r["presented_start_char"] or 0)
                pe = int(r["presented_end_char"] or 0)
                if tc > 0 and ps == 0 and pe >= tc:
                    counts["complete_text_perceived"] += 1
                elif tc > 0 and pe > ps:
                    counts["partial_fragment_perceived"] += 1
                else:
                    counts["legacy_unspecified"] += 1
            else:
                counts["fragment_not_perceived"] += 1
        return counts

    def overview(self) -> dict[str, Any]:
        with self._lock:
            counts = {}
            for tbl in (
                "web_snapshots",
                "experience_events",
                "model_outputs",
                "explicit_requests",
                "assistant_receipts",
                "diagnostic_inbox",
                "derived_notes",
                "works",
                "work_revisions",
                "replay_copies",
                "pending_subject_queue",
                "load_instances",
            ):
                counts[tbl] = int(self.conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            q_sum = summarize_subject_queue_counts(self.conn)
            r_sum = self.summarize_reading_status()
            counts["pending_subject_queue_active"] = int(q_sum["active"])
            counts["pending_subject_queue_cancelled"] = int(q_sum["cancelled"])
            counts["pending_subject_queue_failed"] = int(q_sum["failed"])
            counts["pending_subject_queue_consumed"] = int(q_sum["consumed"])
            counts["complete_text_perceived"] = int(r_sum["complete_text_perceived"])
            counts["partial_fragment_perceived"] = int(r_sum["partial_fragment_perceived"])
            return {
                "schema_version": SCHEMA_VERSION,
                "state": self.all_state(),
                "counts": counts,
                "queue_summary": q_sum,
                "reading_summary": r_sum,
                "sources": [dict(r) for r in self.conn.execute("SELECT * FROM web_sources ORDER BY source_id").fetchall()],
            }
