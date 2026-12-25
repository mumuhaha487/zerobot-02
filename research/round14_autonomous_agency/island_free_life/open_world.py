"""Open persistent UTF-8 creative medium, local readable inbox, and independent submission channel.

Design & safety guarantees:
- NO 6x6 grid, NO fixed shape/material enums, NO 12-item cap.
- Stores arbitrary UTF-8 works/notes/revisions in SQLite WAL (`entries` + `entry_revisions`),
  plus an isolated local readable inbox (`public_inbox`). Zero network, zero external send,
  zero execution of generated code, shell commands, SQL, URLs, or host file paths.
- Private model stream (`utterances`) is NEVER copied into `public_inbox` automatically.
- Independent submission channel:
  - Uses an explicit non-prose control envelope strictly at the END of an EOS-terminated
    generation:
      \\x1eZB_SUBMIT_V1\\n{...single JSON object...}\\n\\x1eEND_SUBMIT_V1
  - ZERO prose scanning, ZERO regex hunting for commands, ZERO code-fence stripping,
    ZERO auto-repair, ZERO forced tool decoding, ZERO keyword authorization.
  - Natural prose MAY appear freely before the closed envelope.
  - Rejects: plain prose (stays private_only), code-fenced envelopes, trailing prose after
    closing marker, multiple/ambiguous frames, non-EOS truncation/pause, duplicate JSON keys,
    unknown fields/kinds, stale expected_version, or oversized payloads (> 1 MiB safety cap).
  - Strictly distinguishes `origin` (`environment_external`, `fixture_test_write`,
    `subject_submitted`) and guarantees idempotency across crashes/restarts via UNIQUE
    `idempotency_key`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

FRAME_OPEN = "\x1eZB_SUBMIT_V1\n"
FRAME_CLOSE = "\n\x1eEND_SUBMIT_V1"
ALLOWED_ORIGINS = frozenset({"environment_external", "fixture_test_write", "subject_submitted"})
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


def parse_independent_submission_channel(
    raw_output: str | None,
    *,
    finish_reason: str,
) -> dict[str, Any]:
    """Strictly parse at most ONE closed control envelope at the tail of an EOS-finished output.

    Returns:
      {
        "channel_present": bool,
        "accepted_syntax": bool,
        "status": "private_only" | "envelope_valid" | "envelope_rejected",
        "reason": str,
        "private_text": str,
        "envelope": dict | None,
        "envelope_raw": str | None,
      }
    """
    text = "" if raw_output is None else str(raw_output)
    open_count = text.count("\x1eZB_SUBMIT_V1")
    close_count = text.count("\x1eEND_SUBMIT_V1")

    if open_count == 0 and close_count == 0:
        return {
            "channel_present": False,
            "accepted_syntax": False,
            "status": "private_only",
            "reason": "no_control_frame",
            "private_text": text,
            "envelope": None,
            "envelope_raw": None,
        }

    # Any marker occurrence triggers strict structural checks; prose mentions never execute.
    if finish_reason != "eos":
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": f"non_eos_finish_rejected:{finish_reason}",
            "private_text": text,
            "envelope": None,
            "envelope_raw": None,
        }
    if open_count != 1 or close_count != 1:
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": f"ambiguous_multiple_or_unclosed_frames:open={open_count},close={close_count}",
            "private_text": text,
            "envelope": None,
            "envelope_raw": None,
        }

    start_idx = text.find(FRAME_OPEN)
    if start_idx < 0:
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": "malformed_frame_open_delimiter",
            "private_text": text,
            "envelope": None,
            "envelope_raw": None,
        }

    # Check fenced / quoted prose boundary BEFORE the frame: an unclosed ``` fence rejects!
    before = text[:start_idx]
    if before.count("```") % 2 != 0:
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": "frame_inside_unclosed_code_fence",
            "private_text": text,
            "envelope": None,
            "envelope_raw": None,
        }
    if before.count("'''") % 2 != 0 or before.count('"""') % 2 != 0:
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": "frame_inside_triple_quote",
            "private_text": text,
            "envelope": None,
            "envelope_raw": None,
        }
    # Require frame start at beginning of text or immediately after a newline (never inline quoted!).
    if start_idx > 0 and before[-1] != "\n":
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": "frame_inline_or_quoted_not_standalone_tail",
            "private_text": text,
            "envelope": None,
            "envelope_raw": None,
        }

    stripped_end = text.rstrip(" \t\r\n")
    if not stripped_end.endswith(FRAME_CLOSE):
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": "trailing_text_after_frame_close",
            "private_text": text,
            "envelope": None,
            "envelope_raw": None,
        }

    body_start = start_idx + len(FRAME_OPEN)
    body_end = len(stripped_end) - len(FRAME_CLOSE)
    if body_end <= body_start:
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": "empty_frame_body",
            "private_text": text,
            "envelope": None,
            "envelope_raw": None,
        }
    env_raw = stripped_end[body_start:body_end]
    if "```" in env_raw:
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": "code_fence_inside_frame",
            "private_text": text,
            "envelope": None,
            "envelope_raw": env_raw,
        }
    if len(env_raw.encode("utf-8")) > MAX_PAYLOAD_BYTES:
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": "frame_payload_too_large",
            "private_text": text,
            "envelope": None,
            "envelope_raw": None,
        }
    try:
        parsed = json.loads(env_raw, object_pairs_hook=_no_dup_hook)
    except _DupKeyError as exc:
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": str(exc),
            "private_text": text,
            "envelope": None,
            "envelope_raw": env_raw,
        }
    except Exception:
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": "invalid_json_in_frame",
            "private_text": text,
            "envelope": None,
            "envelope_raw": env_raw,
        }
    if not isinstance(parsed, dict):
        return {
            "channel_present": True,
            "accepted_syntax": False,
            "status": "envelope_rejected",
            "reason": "frame_json_not_object",
            "private_text": text,
            "envelope": None,
            "envelope_raw": env_raw,
        }
    return {
        "channel_present": True,
        "accepted_syntax": True,
        "status": "envelope_valid",
        "reason": "ok",
        "private_text": before,
        "envelope": parsed,
        "envelope_raw": env_raw,
    }


def format_control_envelope(payload: dict[str, Any]) -> str:
    """Helper to construct an exact closed tail frame (used by fixtures/neutral format checks only)."""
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
            source_gen_seq INTEGER,
            kind TEXT NOT NULL,
            accepted INTEGER NOT NULL,
            reason TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            receipt_json TEXT NOT NULL
        );
        """
    )


def apply_submission_atomic(
    conn: sqlite3.Connection,
    envelope: dict[str, Any],
    *,
    origin: str,
    idempotency_key: str,
    source_gen_seq: int | None = None,
    inbox_mirror_path: Path | None = None,
) -> dict[str, Any]:
    """Validate and apply ONE independent submission atomically inside SQLite."""
    if origin not in ALLOWED_ORIGINS:
        raise ValueError(f"invalid_origin:{origin}")
    if not idempotency_key or not isinstance(idempotency_key, str):
        raise ValueError("idempotency_key_required")

    now = utc_now()
    payload_str = json.dumps(envelope, ensure_ascii=False, sort_keys=True)
    kind = str(envelope.get("kind", ""))

    def _finish(accepted: bool, reason: str, receipt: dict[str, Any]) -> dict[str, Any]:
        conn.execute(
            "INSERT INTO submissions(utc, idempotency_key, origin, source_gen_seq, kind, accepted, reason, payload_json, receipt_json) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                now,
                idempotency_key,
                origin,
                source_gen_seq,
                kind,
                1 if accepted else 0,
                reason,
                payload_str,
                json.dumps(receipt, ensure_ascii=False, sort_keys=True),
            ),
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
            out = _finish(False, "payload_too_large", {})
            conn.execute("COMMIT")
            return out

        if kind not in ALLOWED_KINDS:
            out = _finish(False, f"unknown_kind:{kind}", {})
            conn.execute("COMMIT")
            return out

        if kind == "artifact_write":
            allowed_keys = {"kind", "entry_id", "title", "content", "expected_version"}
            extra = set(envelope.keys()) - allowed_keys
            if extra:
                out = _finish(False, f"unknown_fields:{sorted(extra)}", {})
                conn.execute("COMMIT")
                return out
            eid = _validate_entry_id(envelope.get("entry_id"))
            title = envelope.get("title")
            content = envelope.get("content")
            exp_v = envelope.get("expected_version")
            if eid is None:
                out = _finish(False, "invalid_entry_id", {})
                conn.execute("COMMIT")
                return out
            if not isinstance(title, str) or not isinstance(content, str):
                out = _finish(False, "title_or_content_not_string", {})
                conn.execute("COMMIT")
                return out
            if exp_v is not None and (type(exp_v) is not int or exp_v < 0):
                out = _finish(False, "invalid_expected_version", {})
                conn.execute("COMMIT")
                return out

            row = conn.execute(
                "SELECT version, state, title, content, content_sha256 FROM entries WHERE entry_id=?",
                (eid,),
            ).fetchone()
            cur_v = 0 if row is None else int(row[0])
            if exp_v is not None and exp_v != cur_v:
                out = _finish(False, f"version_conflict:{exp_v}!={cur_v}", {"entry_id": eid, "current_version": cur_v})
                conn.execute("COMMIT")
                return out
            new_v = cur_v + 1
            c_sha = _sha256_text(content)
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
            receipt = {
                "kind": kind,
                "op": op,
                "entry_id": eid,
                "before_version": cur_v,
                "after_version": new_v,
                "content_sha256": c_sha,
            }
            out = _finish(True, "ok", receipt)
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
                out = _finish(False, f"unknown_fields:{sorted(extra)}", {})
                conn.execute("COMMIT")
                return out
            eid = _validate_entry_id(envelope.get("entry_id"))
            exp_v = envelope.get("expected_version")
            if eid is None:
                out = _finish(False, "invalid_entry_id", {})
                conn.execute("COMMIT")
                return out
            if exp_v is not None and (type(exp_v) is not int or exp_v < 1):
                out = _finish(False, "invalid_expected_version", {})
                conn.execute("COMMIT")
                return out
            row = conn.execute(
                "SELECT version, state, title, content, content_sha256 FROM entries WHERE entry_id=?",
                (eid,),
            ).fetchone()
            if row is None or row[1] != "active":
                out = _finish(False, "entry_not_active", {"entry_id": eid})
                conn.execute("COMMIT")
                return out
            cur_v = int(row[0])
            if exp_v is not None and exp_v != cur_v:
                out = _finish(False, f"version_conflict:{exp_v}!={cur_v}", {"entry_id": eid, "current_version": cur_v})
                conn.execute("COMMIT")
                return out
            new_v = cur_v + 1
            conn.execute(
                "UPDATE entries SET version=?, state='removed', origin=?, updated_utc=? WHERE entry_id=?",
                (new_v, origin, now, eid),
            )
            receipt = {"kind": kind, "op": "remove", "entry_id": eid, "before_version": cur_v, "after_version": new_v}
            out = _finish(True, "ok", receipt)
            sub_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
            conn.execute(
                "INSERT INTO entry_revisions(utc, entry_id, version, op, title, content, origin, submission_id, content_sha256) "
                "VALUES(?, ?, ?, 'remove', ?, ?, ?, ?, ?)",
                (now, eid, new_v, str(row[2]), str(row[3]), origin, sub_id, str(row[4])),
            )
            conn.execute("COMMIT")
            return out

        # kind == "public_send" (local isolated readable inbox ONLY; zero network send!)
        allowed_keys = {"kind", "subject", "body"}
        extra = set(envelope.keys()) - allowed_keys
        if extra:
            out = _finish(False, f"unknown_fields:{sorted(extra)}", {})
            conn.execute("COMMIT")
            return out
        subject = envelope.get("subject")
        body = envelope.get("body")
        if not isinstance(subject, str) or not isinstance(body, str) or not body.strip():
            out = _finish(False, "invalid_public_message", {})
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
        out = _finish(True, "ok", receipt)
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


def render_open_world_snapshot(entries: list[dict[str, Any]]) -> str:
    """Plain objective rendering of existing works in the open medium (no instructions/JSON menu/channel hint)."""
    if not entries:
        return ""
    lines = []
    for e in entries:
        lines.append(f"【{e['entry_id']}｜v{e['version']}｜{e['title']}】\n{e['content']}")
    return "\n\n".join(lines)
