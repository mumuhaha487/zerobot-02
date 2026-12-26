"""Open persistent UTF-8 creative medium, local isolated readable inbox, and out-of-band authorized submission port.

CRITICAL SECURITY & RESEARCH CONTRACT:
- NO 6x6 grid, NO fixed shape/material enums, NO 12-item cap.
- Private model text (`utterances`) is NEVER scanned for commands/JSON/envelopes and NEVER
  authorizes any write, removal, or inbox delivery.
- `parse_syntax_only_envelope` is a NON-AUTHORIZING diagnostic parser only; it ALWAYS returns
  `authorized=False, execution_permitted=False`. Even an example frame after a disclaimer
  cannot execute anything.
- The ONLY write path into `entries` / `entry_revisions` / `public_inbox` is
  `AuthorizedSubmissionPort.submit(...)`, which requires an explicit out-of-band `AuthGrant`
  bound to `run_id` and allowed kinds/origin. Current Base 9B has no such independent channel;
  therefore all open Base model outputs stay strictly `private_only`.
- Accepted, rejected, noop, and public-inbox outcomes are recorded in `world_deltas` so real
  objective changes/receipts (never private thoughts or prompts) can re-enter the observable
  world cleanly at most once.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

FRAME_OPEN = "\x1eZB_SUBMIT_V1\n"
FRAME_CLOSE = "\n\x1eEND_SUBMIT_V1"
ALLOWED_ORIGINS = frozenset({"environment_external", "fixture_test_write", "operator_external", "subject_authorized_channel"})
ALLOWED_KINDS = frozenset({"artifact_write", "artifact_remove", "public_send"})

# Machine-safety payload guards only (not cognitive limits).
MAX_ENTRY_ID_CHARS = 128
MAX_PAYLOAD_BYTES = 1024 * 1024
ENTRY_ID_RE = re.compile(r"^[^\x00-\x1f\x7f/\\]+$")


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _DupKeyError(ValueError):
    pass


def _no_dup_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _DupKeyError(f"duplicate_key:{k}")
        out[k] = v
    return out


@dataclass(frozen=True)
class AuthGrant:
    """Explicit out-of-band authorization capability bound to a single run and allowed scope."""

    run_id: str
    origin: str
    grant_id: str
    allowed_kinds: frozenset[str]
    token_sha256: str


class AuthorizedSubmissionPort:
    """The sole authorized mutator of the isolated open medium and local readable inbox."""

    def __init__(self, run_id: str) -> None:
        self.run_id = str(run_id)
        self._grants: dict[str, AuthGrant] = {}

    def issue_grant(
        self,
        *,
        origin: str,
        grant_id: str,
        secret_token: str,
        allowed_kinds: frozenset[str] | set[str] = ALLOWED_KINDS,
    ) -> AuthGrant:
        if origin not in ALLOWED_ORIGINS:
            raise ValueError(f"invalid_origin:{origin}")
        if not grant_id or not secret_token:
            raise ValueError("grant_id and secret_token must be non-empty")
        kinds = frozenset(allowed_kinds)
        if not kinds or not kinds.issubset(ALLOWED_KINDS):
            raise ValueError(f"invalid_allowed_kinds:{sorted(kinds)}")
        grant = AuthGrant(
            run_id=self.run_id,
            origin=origin,
            grant_id=grant_id,
            allowed_kinds=kinds,
            token_sha256=_sha256_text(secret_token),
        )
        self._grants[grant_id] = grant
        return grant

    def submit(
        self,
        conn: sqlite3.Connection,
        envelope: dict[str, Any],
        *,
        grant_id: str | None,
        auth_token: str | None,
        idempotency_key: str,
        source_gen_seq: int | None = None,
        inbox_mirror_path: Path | None = None,
        emit_world_delta: bool = True,
    ) -> dict[str, Any]:
        """Authorize via out-of-band grant and apply atomically. Un-authorized calls are rejected & logged."""
        if not grant_id or not auth_token or grant_id not in self._grants:
            return _record_auth_rejection(conn, envelope, idempotency_key=idempotency_key, reason="missing_or_unknown_auth_grant", source_gen_seq=source_gen_seq, emit_world_delta=emit_world_delta)
        grant = self._grants[grant_id]
        if grant.run_id != self.run_id:
            return _record_auth_rejection(conn, envelope, idempotency_key=idempotency_key, reason="auth_grant_run_id_mismatch", source_gen_seq=source_gen_seq, emit_world_delta=emit_world_delta)
        if _sha256_text(auth_token) != grant.token_sha256:
            return _record_auth_rejection(conn, envelope, idempotency_key=idempotency_key, reason="auth_token_invalid", source_gen_seq=source_gen_seq, emit_world_delta=emit_world_delta)
        kind = str(envelope.get("kind", ""))
        if kind not in grant.allowed_kinds:
            return _record_auth_rejection(conn, envelope, idempotency_key=idempotency_key, reason=f"kind_not_authorized:{kind}", source_gen_seq=source_gen_seq, origin=grant.origin, emit_world_delta=emit_world_delta)
        return apply_submission_atomic(
            conn,
            envelope,
            origin=grant.origin,
            idempotency_key=idempotency_key,
            source_gen_seq=source_gen_seq,
            inbox_mirror_path=inbox_mirror_path,
            auth_grant_id=grant.grant_id,
            emit_world_delta=emit_world_delta,
        )


def parse_independent_submission_channel(
    raw_output: str | None,
    *,
    finish_reason: str,
) -> dict[str, Any]:
    """Syntax-only diagnostic inspector (NEVER grants authorization or permits execution).

    Retained strictly so tests can prove prose disclaimers/examples/fences/quotes are NEVER
    executed by the runtime. Always returns `authorized=False, execution_permitted=False`.
    """
    text = "" if raw_output is None else str(raw_output)
    open_count = text.count("\x1eZB_SUBMIT_V1")
    close_count = text.count("\x1eEND_SUBMIT_V1")

    base = {
        "authorized": False,
        "execution_permitted": False,
        "private_text": text,
        "envelope": None,
        "envelope_raw": None,
    }
    if open_count == 0 and close_count == 0:
        return {**base, "channel_present": False, "accepted_syntax": False, "status": "private_only", "reason": "no_control_frame"}
    if finish_reason != "eos":
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": f"non_eos_finish_rejected:{finish_reason}"}
    if open_count != 1 or close_count != 1:
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": f"ambiguous_multiple_or_unclosed_frames:open={open_count},close={close_count}"}
    start_idx = text.find(FRAME_OPEN)
    if start_idx < 0:
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": "malformed_frame_open_delimiter"}
    before = text[:start_idx]
    if before.count("```") % 2 != 0:
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": "frame_inside_unclosed_code_fence"}
    if before.count("'''") % 2 != 0 or before.count('"""') % 2 != 0:
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": "frame_inside_triple_quote"}
    if start_idx > 0 and before[-1] != "\n":
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": "frame_inline_or_quoted_not_standalone_tail"}
    stripped_end = text.rstrip(" \t\r\n")
    if not stripped_end.endswith(FRAME_CLOSE):
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": "trailing_text_after_frame_close"}
    body_start = start_idx + len(FRAME_OPEN)
    body_end = len(stripped_end) - len(FRAME_CLOSE)
    if body_end <= body_start:
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": "empty_frame_body"}
    env_raw = stripped_end[body_start:body_end]
    if "```" in env_raw:
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": "code_fence_inside_frame"}
    if len(env_raw.encode("utf-8")) > MAX_PAYLOAD_BYTES:
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": "frame_payload_too_large"}
    try:
        parsed = json.loads(env_raw, object_pairs_hook=_no_dup_hook)
    except _DupKeyError as exc:
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": str(exc)}
    except Exception:
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": "invalid_json_in_frame"}
    if not isinstance(parsed, dict):
        return {**base, "channel_present": True, "accepted_syntax": False, "status": "envelope_syntax_rejected", "reason": "frame_json_not_object"}
    return {
        "authorized": False,
        "execution_permitted": False,
        "channel_present": True,
        "accepted_syntax": True,
        "status": "envelope_syntax_only_unauthorized",
        "reason": "syntax_only_no_independent_auth_grant",
        "private_text": before,
        "envelope": parsed,
        "envelope_raw": env_raw,
    }


def format_control_envelope(payload: dict[str, Any]) -> str:
    """Fixture helper only (never implies authorization)."""
    return FRAME_OPEN + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + FRAME_CLOSE


def _validate_entry_id(entry_id: Any) -> str | None:
    if not isinstance(entry_id, str):
        return None
    s = entry_id.strip()
    if not s or len(s) > MAX_ENTRY_ID_CHARS:
        return None
    if s in (".", "..") or ".." in s or not ENTRY_ID_RE.match(s):
        return None
    return s


def ensure_open_world_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS entries (
            entry_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            version INTEGER NOT NULL,
            state TEXT NOT NULL,
            origin TEXT NOT NULL,
            created_utc TEXT NOT NULL,
            updated_utc TEXT NOT NULL,
            content_sha256 TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS entry_revisions (
            rev_id INTEGER PRIMARY KEY AUTOINCREMENT,
            utc TEXT NOT NULL,
            entry_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            op TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            origin TEXT NOT NULL,
            submission_id INTEGER,
            content_sha256 TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS public_inbox (
            msg_id INTEGER PRIMARY KEY AUTOINCREMENT,
            utc TEXT NOT NULL,
            idempotency_key TEXT NOT NULL UNIQUE,
            subject TEXT NOT NULL,
            body TEXT NOT NULL,
            origin TEXT NOT NULL,
            source_gen_seq INTEGER,
            body_sha256 TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS submissions (
            submission_id INTEGER PRIMARY KEY AUTOINCREMENT,
            utc TEXT NOT NULL,
            idempotency_key TEXT NOT NULL UNIQUE,
            origin TEXT NOT NULL,
            auth_grant_id TEXT NOT NULL,
            source_gen_seq INTEGER,
            kind TEXT NOT NULL,
            accepted INTEGER NOT NULL,
            reason TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            receipt_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS world_deltas (
            delta_id INTEGER PRIMARY KEY AUTOINCREMENT,
            utc TEXT NOT NULL,
            kind TEXT NOT NULL,
            origin TEXT NOT NULL,
            ref_id TEXT NOT NULL,
            summary_text TEXT NOT NULL,
            delivered_event_id TEXT
        );
        """
    )


def _record_auth_rejection(
    conn: sqlite3.Connection,
    envelope: dict[str, Any],
    *,
    idempotency_key: str,
    reason: str,
    source_gen_seq: int | None = None,
    origin: str = "unauthorized_attempt",
    emit_world_delta: bool = True,
) -> dict[str, Any]:
    now = utc_now()
    kind = str(envelope.get("kind", ""))
    payload_str = json.dumps(envelope, ensure_ascii=False, sort_keys=True)
    conn.execute("BEGIN IMMEDIATE")
    try:
        prev = conn.execute(
            "SELECT accepted, reason, origin, receipt_json FROM submissions WHERE idempotency_key=?",
            (idempotency_key,),
        ).fetchone()
        if prev is not None:
            conn.execute("COMMIT")
            return {"accepted": bool(prev[0]), "duplicate": True, "reason": "duplicate_idempotency_key_ignored", "origin": str(prev[2]), "receipt": json.loads(prev[3])}
        receipt = {"authorized": False, "external_sent": False}
        conn.execute(
            "INSERT INTO submissions(utc, idempotency_key, origin, auth_grant_id, source_gen_seq, kind, accepted, reason, payload_json, receipt_json) "
            "VALUES(?, ?, ?, '', ?, ?, 0, ?, ?, ?)",
            (now, idempotency_key, origin, source_gen_seq, kind, reason, payload_str, json.dumps(receipt, ensure_ascii=False, sort_keys=True)),
        )
        if emit_world_delta:
            conn.execute(
                "INSERT INTO world_deltas(utc, kind, origin, ref_id, summary_text, delivered_event_id) VALUES(?, ?, ?, ?, ?, NULL)",
                (now, "submission_rejected", origin, idempotency_key, f"提交未执行（{reason}）。"),
            )
        conn.execute("COMMIT")
        return {"accepted": False, "duplicate": False, "reason": reason, "origin": origin, "receipt": receipt}
    except Exception:
        conn.execute("ROLLBACK")
        raise


def apply_submission_atomic(
    conn: sqlite3.Connection,
    envelope: dict[str, Any],
    *,
    origin: str,
    idempotency_key: str,
    source_gen_seq: int | None = None,
    inbox_mirror_path: Path | None = None,
    auth_grant_id: str = "direct_internal_fixture",
    emit_world_delta: bool = True,
) -> dict[str, Any]:
    """Validate and apply ONE authorized submission atomically inside SQLite."""
    if origin not in ALLOWED_ORIGINS:
        raise ValueError(f"invalid_origin:{origin}")
    if not idempotency_key or not isinstance(idempotency_key, str):
        raise ValueError("idempotency_key_required")

    now = utc_now()
    payload_str = json.dumps(envelope, ensure_ascii=False, sort_keys=True)
    kind = str(envelope.get("kind", ""))

    def _finish(accepted: bool, reason: str, receipt: dict[str, Any], delta_kind: str, delta_text: str, ref_id: str) -> dict[str, Any]:
        conn.execute(
            "INSERT INTO submissions(utc, idempotency_key, origin, auth_grant_id, source_gen_seq, kind, accepted, reason, payload_json, receipt_json) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                now,
                idempotency_key,
                origin,
                auth_grant_id,
                source_gen_seq,
                kind,
                1 if accepted else 0,
                reason,
                payload_str,
                json.dumps(receipt, ensure_ascii=False, sort_keys=True),
            ),
        )
        if emit_world_delta and delta_text:
            conn.execute(
                "INSERT INTO world_deltas(utc, kind, origin, ref_id, summary_text, delivered_event_id) VALUES(?, ?, ?, ?, ?, NULL)",
                (now, delta_kind, origin, ref_id, delta_text),
            )
        return {"accepted": accepted, "duplicate": False, "reason": reason, "origin": origin, "receipt": receipt}

    conn.execute("BEGIN IMMEDIATE")
    try:
        prev = conn.execute(
            "SELECT accepted, reason, origin, receipt_json FROM submissions WHERE idempotency_key=?",
            (idempotency_key,),
        ).fetchone()
        if prev is not None:
            conn.execute("COMMIT")
            return {
                "accepted": bool(prev[0]),
                "duplicate": True,
                "reason": "duplicate_idempotency_key_ignored",
                "origin": str(prev[2]),
                "receipt": json.loads(prev[3]),
            }

        if len(payload_str.encode("utf-8")) > MAX_PAYLOAD_BYTES:
            out = _finish(False, "payload_too_large", {}, "submission_rejected", "提交未执行（payload_too_large）。", idempotency_key)
            conn.execute("COMMIT")
            return out

        if kind not in ALLOWED_KINDS:
            out = _finish(False, f"unknown_kind:{kind}", {}, "submission_rejected", f"提交未执行（unknown_kind:{kind}）。", idempotency_key)
            conn.execute("COMMIT")
            return out

        if kind == "artifact_write":
            allowed_keys = {"kind", "entry_id", "title", "content", "expected_version"}
            extra = set(envelope.keys()) - allowed_keys
            if extra:
                rs = f"unknown_fields:{sorted(extra)}"
                out = _finish(False, rs, {}, "submission_rejected", f"提交未执行（{rs}）。", idempotency_key)
                conn.execute("COMMIT")
                return out
            eid = _validate_entry_id(envelope.get("entry_id"))
            title = envelope.get("title")
            content = envelope.get("content")
            exp_v = envelope.get("expected_version")
            if eid is None:
                out = _finish(False, "invalid_entry_id", {}, "submission_rejected", "提交未执行（invalid_entry_id）。", idempotency_key)
                conn.execute("COMMIT")
                return out
            if not isinstance(title, str) or not isinstance(content, str):
                out = _finish(False, "title_or_content_not_string", {}, "submission_rejected", "提交未执行（title_or_content_not_string）。", eid)
                conn.execute("COMMIT")
                return out
            if exp_v is not None and (type(exp_v) is not int or exp_v < 0):
                out = _finish(False, "invalid_expected_version", {}, "submission_rejected", "提交未执行（invalid_expected_version）。", eid)
                conn.execute("COMMIT")
                return out

            row = conn.execute(
                "SELECT version, state, title, content, content_sha256 FROM entries WHERE entry_id=?",
                (eid,),
            ).fetchone()
            cur_v = 0 if row is None else int(row[0])
            if exp_v is not None and exp_v != cur_v:
                rs = f"version_conflict:{exp_v}!={cur_v}"
                out = _finish(False, rs, {"entry_id": eid, "current_version": cur_v}, "submission_rejected", f"物件「{eid}」版本冲突（{rs}），未改动。", eid)
                conn.execute("COMMIT")
                return out
            c_sha = _sha256_text(content)
            if row is not None and row[1] == "active" and str(row[2]) == title and str(row[4]) == c_sha:
                receipt = {"kind": kind, "op": "noop", "entry_id": eid, "before_version": cur_v, "after_version": cur_v, "content_sha256": c_sha}
                out = _finish(True, "noop_identical_content", receipt, "noop", f"条目「{eid}」内容未变化（v{cur_v}）。", eid)
                conn.execute("COMMIT")
                return out
            new_v = cur_v + 1
            op = "create" if row is None else ("recreate" if row[1] == "removed" else "revise")
            if row is None:
                conn.execute(
                    "INSERT INTO entries(entry_id, title, content, version, state, origin, created_utc, updated_utc, content_sha256) "
                    "VALUES(?, ?, ?, ?, 'active', ?, ?, ?, ?)",
                    (eid, title, content, new_v, origin, now, now, c_sha),
                )
            else:
                conn.execute(
                    "UPDATE entries SET title=?, content=?, version=?, state='active', origin=?, updated_utc=?, content_sha256=? "
                    "WHERE entry_id=?",
                    (title, content, new_v, origin, now, c_sha, eid),
                )
            receipt = {"kind": kind, "op": op, "entry_id": eid, "before_version": cur_v, "after_version": new_v, "content_sha256": c_sha}
            dk = "entry_created" if op in ("create", "recreate") else "entry_revised"
            dt = f"媒介变化：{eid}（v{new_v}，标题：{title}）\n{content}"
            out = _finish(True, "ok", receipt, dk, dt, f"{eid}@v{new_v}")
            sub_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
            conn.execute(
                "INSERT INTO entry_revisions(utc, entry_id, version, op, title, content, origin, submission_id, content_sha256) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (now, eid, new_v, op, title, content, origin, sub_id, c_sha),
            )
            conn.execute("COMMIT")
            return out

        if kind == "artifact_remove":
            allowed_keys = {"kind", "entry_id", "expected_version"}
            extra = set(envelope.keys()) - allowed_keys
            if extra:
                rs = f"unknown_fields:{sorted(extra)}"
                out = _finish(False, rs, {}, "submission_rejected", f"提交未执行（{rs}）。", idempotency_key)
                conn.execute("COMMIT")
                return out
            eid = _validate_entry_id(envelope.get("entry_id"))
            exp_v = envelope.get("expected_version")
            if eid is None:
                out = _finish(False, "invalid_entry_id", {}, "submission_rejected", "提交未执行（invalid_entry_id）。", idempotency_key)
                conn.execute("COMMIT")
                return out
            if exp_v is not None and (type(exp_v) is not int or exp_v < 1):
                out = _finish(False, "invalid_expected_version", {}, "submission_rejected", "提交未执行（invalid_expected_version）。", eid)
                conn.execute("COMMIT")
                return out
            row = conn.execute(
                "SELECT version, state, title, content, content_sha256 FROM entries WHERE entry_id=?",
                (eid,),
            ).fetchone()
            if row is None or row[1] != "active":
                out = _finish(False, "entry_not_active", {"entry_id": eid}, "submission_rejected", f"条目「{eid}」当前不在场，未移除。", eid)
                conn.execute("COMMIT")
                return out
            cur_v = int(row[0])
            if exp_v is not None and exp_v != cur_v:
                rs = f"version_conflict:{exp_v}!={cur_v}"
                out = _finish(False, rs, {"entry_id": eid, "current_version": cur_v}, "submission_rejected", f"条目「{eid}」版本冲突（{rs}），未移除。", eid)
                conn.execute("COMMIT")
                return out
            new_v = cur_v + 1
            conn.execute(
                "UPDATE entries SET version=?, state='removed', origin=?, updated_utc=? WHERE entry_id=?",
                (new_v, origin, now, eid),
            )
            receipt = {"kind": kind, "op": "remove", "entry_id": eid, "before_version": cur_v, "after_version": new_v}
            out = _finish(True, "ok", receipt, "entry_removed", f"媒介变化：{eid} 已移除（v{new_v}）。", f"{eid}@v{new_v}")
            sub_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
            conn.execute(
                "INSERT INTO entry_revisions(utc, entry_id, version, op, title, content, origin, submission_id, content_sha256) "
                "VALUES(?, ?, ?, 'remove', ?, ?, ?, ?, ?)",
                (now, eid, new_v, str(row[2]), str(row[3]), origin, sub_id, str(row[4])),
            )
            conn.execute("COMMIT")
            return out

        # kind == "public_send" (strictly local isolated readable inbox; zero network send!)
        allowed_keys = {"kind", "subject", "body"}
        extra = set(envelope.keys()) - allowed_keys
        if extra:
            rs = f"unknown_fields:{sorted(extra)}"
            out = _finish(False, rs, {}, "submission_rejected", f"投递未执行（{rs}）。", idempotency_key)
            conn.execute("COMMIT")
            return out
        subject = envelope.get("subject")
        body = envelope.get("body")
        if not isinstance(subject, str) or not isinstance(body, str) or not body.strip():
            out = _finish(False, "invalid_public_message", {}, "submission_rejected", "投递未执行（invalid_public_message）。", idempotency_key)
            conn.execute("COMMIT")
            return out
        b_sha = _sha256_text(body)
        conn.execute(
            "INSERT INTO public_inbox(utc, idempotency_key, subject, body, origin, source_gen_seq, body_sha256) "
            "VALUES(?, ?, ?, ?, ?, ?, ?)",
            (now, idempotency_key, subject, body, origin, source_gen_seq, b_sha),
        )
        msg_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        receipt = {"kind": kind, "op": "local_inbox_deliver", "msg_id": msg_id, "body_sha256": b_sha, "external_sent": False}
        dt = f"本地收件箱新件 #{msg_id}（{subject}）：\n{body}"
        out = _finish(True, "ok", receipt, "public_inbox_delivered", dt, f"msg#{msg_id}")
        conn.execute("COMMIT")
        if inbox_mirror_path is not None:
            inbox_mirror_path.parent.mkdir(parents=True, exist_ok=True)
            with inbox_mirror_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "msg_id": msg_id,
                    "utc": now,
                    "origin": origin,
                    "source_gen_seq": source_gen_seq,
                    "subject": subject,
                    "body": body,
                    "body_sha256": b_sha,
                    "external_sent": False,
                }, ensure_ascii=False) + "\n")
                fh.flush()
        return out
    except Exception:
        conn.execute("ROLLBACK")
        raise


def list_active_entries(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT entry_id, title, content, version, origin, updated_utc, content_sha256 "
        "FROM entries WHERE state='active' ORDER BY entry_id"
    ).fetchall()
    return [
        {
            "entry_id": r[0],
            "title": r[1],
            "content": r[2],
            "version": int(r[3]),
            "origin": r[4],
            "updated_utc": r[5],
            "content_sha256": r[6],
        }
        for r in rows
    ]


def list_public_inbox(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT msg_id, utc, subject, body, origin, source_gen_seq, body_sha256 FROM public_inbox ORDER BY msg_id"
    ).fetchall()
    return [
        {
            "msg_id": int(r[0]),
            "utc": r[1],
            "subject": r[2],
            "body": r[3],
            "origin": r[4],
            "source_gen_seq": r[5],
            "body_sha256": r[6],
        }
        for r in rows
    ]


def list_undelivered_world_deltas(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT delta_id, utc, kind, origin, ref_id, summary_text FROM world_deltas "
        "WHERE delivered_event_id IS NULL ORDER BY delta_id"
    ).fetchall()
    return [
        {
            "delta_id": int(r[0]),
            "utc": r[1],
            "kind": r[2],
            "origin": r[3],
            "ref_id": r[4],
            "summary_text": r[5],
        }
        for r in rows
    ]


def render_open_world_snapshot(entries: list[dict[str, Any]]) -> str:
    """Plain objective rendering of active works (no instructions/JSON menu/channel hint)."""
    if not entries:
        return ""
    return "\n\n".join(f"【{e['entry_id']}｜v{e['version']}｜{e['title']}】\n{e['content']}" for e in entries)
