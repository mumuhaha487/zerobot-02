"""Single authoritative cross-process rolling-hour budget governor & verified Yi-9B completions client (Item 4 & Item 13).

Guarantees:
1. One persistent SQLite + OS file-lock (`fcntl`/`msvcrt`) ledger per host; restarts CANNOT reset or bypass budget.
2. Live read-only deduction of unmodified sibling ledgers (e.g. R12 replica 18702 SQLite `?mode=ro`) and original 18701 HTTP status.
3. Optional static hold entries for unexpired prior-window external calls (e.g. R12 calls expiring at 07:13Z).
4. Enforces authorized total <= 12 calls/h and <= 2400 tokens/h, reserving >= 2 calls/h & >= 400 tokens/h for original 18701,
   plus a configurable sibling safety cushion (default 1 call / 240 tokens while 18702 runs unmodified).
5. Counts input + output tokens; accounts failures & interrupted in-flight requests conservatively; reconciles unknown
   in-flight slots on startup without auto-re-dispatching.
6. Never prints credentials; explicitly marks unverifiable backend attributes as `"unknown"`.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable
import urllib.error
import urllib.request


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class VerifiedLLMReceipt:
    ok: bool
    text: str
    raw_text_exact: str
    http_status: int
    model_requested: str
    model_returned: str
    active_lora_returned: str
    adapter_slot_returned: str
    backend_extra_keys: list[str]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_sec: float
    finish_reason: str
    request_tag: str
    expression_format: str
    temperature: float
    max_tokens: int
    prompt_sent_exact: str
    stop_sequences: list[str]
    slot_id: int | None = None
    error: str = ""
    budget_blocked: bool = False
    empty_return: bool = False
    network_failed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SharedBudgetGovernorV13:
    """Persistent atomic rolling 3600s budget governor with live read-only sibling ledger deduction."""

    def __init__(
        self,
        ledger_db_path: str | Path,
        *,
        total_hourly_calls: int = 12,
        total_hourly_tokens: int = 2400,
        reserve_original_calls: int = 2,
        reserve_original_tokens: int = 400,
        sibling_cushion_calls: int = 1,
        sibling_cushion_tokens: int = 240,
        sibling_r12_budget_db: str | Path | None = None,
        original_status_url: str | None = None,
        window_seconds: float = 3600.0,
    ) -> None:
        self.db_path = Path(ledger_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.db_path.with_suffix(".lock")
        self.total_hourly_calls = int(total_hourly_calls)
        self.total_hourly_tokens = int(total_hourly_tokens)
        self.reserve_original_calls = int(reserve_original_calls)
        self.reserve_original_tokens = int(reserve_original_tokens)
        self.sibling_cushion_calls = int(sibling_cushion_calls)
        self.sibling_cushion_tokens = int(sibling_cushion_tokens)
        self.sibling_r12_budget_db = Path(sibling_r12_budget_db) if sibling_r12_budget_db else None
        self.original_status_url = original_status_url
        self.window_seconds = float(window_seconds)
        # Hard cap for combined research processes (original reserve strictly protected)
        self.research_max_calls = max(0, self.total_hourly_calls - self.reserve_original_calls)
        self.research_max_tokens = max(0, self.total_hourly_tokens - self.reserve_original_tokens)
        # Effective ceiling available to R13 + sibling live calls before leaving cushion for unmodified sibling
        self.r13_effective_cap_calls = max(0, self.research_max_calls - self.sibling_cushion_calls)
        self.r13_effective_cap_tokens = max(0, self.research_max_tokens - self.sibling_cushion_tokens)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=20.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def _with_lock(self, fn: Callable[[], Any]) -> Any:
        fh = self.lock_path.open("a+b")
        try:
            if os.name == "posix":
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            else:
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            return fn()
        finally:
            try:
                if os.name == "posix":
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                else:
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            except Exception:
                pass
            fh.close()

    def _init_schema(self) -> None:
        def _do() -> None:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS budget_ledger_v13 (
                        slot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts REAL NOT NULL,
                        caller_id TEXT NOT NULL,
                        request_tag TEXT NOT NULL,
                        job_id TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL,
                        est_tokens INTEGER NOT NULL,
                        actual_tokens INTEGER NOT NULL DEFAULT 0,
                        prompt_tokens INTEGER NOT NULL DEFAULT 0,
                        completion_tokens INTEGER NOT NULL DEFAULT 0,
                        latency_sec REAL NOT NULL DEFAULT 0.0,
                        http_status INTEGER NOT NULL DEFAULT 0,
                        model_returned TEXT NOT NULL DEFAULT 'unknown',
                        active_lora_returned TEXT NOT NULL DEFAULT 'unknown',
                        error TEXT NOT NULL DEFAULT ''
                    );
                    CREATE INDEX IF NOT EXISTS idx_bl13_ts ON budget_ledger_v13(ts);
                    CREATE INDEX IF NOT EXISTS idx_bl13_status ON budget_ledger_v13(status);
                    """
                )
                conn.commit()
            finally:
                conn.close()

        self._with_lock(_do)

    def register_external_hold(
        self,
        *,
        ts: float,
        caller_id: str,
        request_tag: str,
        tokens: int,
        job_id: str = "",
    ) -> int:
        """Record an already-spent external/prior-window call conservatively so it expires naturally at ts+3600."""
        def _tx() -> int:
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT slot_id FROM budget_ledger_v13 WHERE caller_id=? AND request_tag=? AND ABS(ts - ?) < 1.0",
                    (caller_id, request_tag, float(ts)),
                ).fetchone()
                if existing is not None:
                    return int(existing["slot_id"])
                cur = conn.execute(
                    """
                    INSERT INTO budget_ledger_v13(ts, caller_id, request_tag, job_id, status, est_tokens, actual_tokens)
                    VALUES (?, ?, ?, ?, 'external_hold', ?, ?)
                    """,
                    (float(ts), caller_id, request_tag, job_id, int(tokens), int(tokens)),
                )
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

        return int(self._with_lock(_tx))

    def reconcile_in_flight(self, stale_after_sec: float = 90.0, now: float | None = None) -> list[dict[str, Any]]:
        """Mark stale `in_flight` slots as `unknown_in_flight_reconciled` (conservatively counted, NEVER auto-re-dispatched!)."""
        t_now = time.time() if now is None else float(now)

        def _tx() -> list[dict[str, Any]]:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM budget_ledger_v13 WHERE status='in_flight' AND ts <= ?",
                    (t_now - float(stale_after_sec),),
                ).fetchall()
                reconciled: list[dict[str, Any]] = []
                for r in rows:
                    conn.execute(
                        "UPDATE budget_ledger_v13 SET status='unknown_in_flight_reconciled', error='process_exit_during_in_flight' WHERE slot_id=?",
                        (int(r["slot_id"]),),
                    )
                    reconciled.append(dict(r))
                conn.commit()
                return reconciled
            finally:
                conn.close()

        return self._with_lock(_tx)

    def _read_sibling_r12_usage(self, cutoff: float) -> tuple[int, int, str]:
        """Strictly read-only query of unmodified R12 replica 18702 budget ledger."""
        if self.sibling_r12_budget_db is None or not self.sibling_r12_budget_db.is_file():
            return 0, 0, "not_configured"
        try:
            uri = f"file:{self.sibling_r12_budget_db.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=5.0)
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute(
                    "SELECT status, est_tokens, actual_tokens FROM budget_ledger WHERE ts >= ?",
                    (cutoff,),
                ).fetchall()
                calls = 0
                toks = 0
                for r in rows:
                    st = str(r["status"])
                    if st in ("reserved", "completed", "failed_after_send"):
                        calls += 1
                        toks += int(r["actual_tokens"]) if st == "completed" else int(r["est_tokens"])
                return calls, toks, "ok"
            finally:
                conn.close()
        except Exception as exc:
            # Conservative fail-safe if sibling DB cannot be read while configured
            return 2, 500, f"read_error_conservative:{type(exc).__name__}"

    def _read_original_usage(self) -> tuple[int, int, str]:
        if not self.original_status_url:
            return 0, 0, "not_configured"
        try:
            with urllib.request.urlopen(self.original_status_url, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return int(data.get("calls_last_hour", 0)), int(data.get("tokens_last_hour", 0)), "ok"
        except Exception as exc:
            return 0, 0, f"unreachable:{type(exc).__name__}"

    def rolling_usage(self, now: float | None = None) -> dict[str, Any]:
        t_now = time.time() if now is None else float(now)
        cutoff = t_now - self.window_seconds

        def _query() -> dict[str, Any]:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT status, est_tokens, actual_tokens, ts FROM budget_ledger_v13 WHERE ts >= ?",
                    (cutoff,),
                ).fetchall()
                r13_calls = 0
                r13_tokens = 0
                r13_completed = 0
                r13_failed = 0
                r13_in_flight = 0
                oldest_active_ts: float | None = None
                for r in rows:
                    st = str(r["status"])
                    if st in ("in_flight", "completed", "failed_after_send", "unknown_in_flight_reconciled", "external_hold"):
                        r13_calls += 1
                        r13_tokens += int(r["actual_tokens"]) if st in ("completed", "external_hold") else int(r["est_tokens"])
                        if oldest_active_ts is None or float(r["ts"]) < oldest_active_ts:
                            oldest_active_ts = float(r["ts"])
                    if st == "completed":
                        r13_completed += 1
                    elif st in ("failed_after_send", "unknown_in_flight_reconciled"):
                        r13_failed += 1
                    elif st == "in_flight":
                        r13_in_flight += 1

                sib_calls, sib_tokens, sib_status = self._read_sibling_r12_usage(cutoff)
                orig_calls, orig_tokens, orig_status = self._read_original_usage()

                # Effective research ceiling deducts sibling live usage + cushion; also respects total_authorized - orig_calls
                comb_research_calls = r13_calls + sib_calls
                comb_research_tokens = r13_tokens + sib_tokens
                comb_total_calls = comb_research_calls + orig_calls
                comb_total_tokens = comb_research_tokens + orig_tokens

                # Remaining calls strictly available to R13
                rem_calls_by_cushion = self.r13_effective_cap_calls - comb_research_calls
                rem_calls_by_total = (self.total_hourly_calls - max(self.reserve_original_calls, orig_calls) - self.sibling_cushion_calls) - comb_research_calls
                rem_tokens_by_cushion = self.r13_effective_cap_tokens - comb_research_tokens
                rem_tokens_by_total = (self.total_hourly_tokens - max(self.reserve_original_tokens, orig_tokens) - self.sibling_cushion_tokens) - comb_research_tokens

                rem_calls = max(0, min(rem_calls_by_cushion, rem_calls_by_total))
                rem_tokens = max(0, min(rem_tokens_by_cushion, rem_tokens_by_total))
                next_slot_in_sec = round(max(0.0, (oldest_active_ts + self.window_seconds) - t_now), 1) if (oldest_active_ts is not None and rem_calls == 0) else 0.0

                return {
                    "utc_now": utc_now_iso(),
                    "window_seconds": self.window_seconds,
                    "r13_calls_1h": r13_calls,
                    "r13_tokens_1h": r13_tokens,
                    "r13_completed_1h": r13_completed,
                    "r13_failed_1h": r13_failed,
                    "r13_in_flight": r13_in_flight,
                    "sibling_r12_calls_1h": sib_calls,
                    "sibling_r12_tokens_1h": sib_tokens,
                    "sibling_r12_read_status": sib_status,
                    "original_18701_calls_1h": orig_calls,
                    "original_18701_tokens_1h": orig_tokens,
                    "original_18701_read_status": orig_status,
                    "combined_research_calls_1h": comb_research_calls,
                    "combined_research_tokens_1h": comb_research_tokens,
                    "combined_all_calls_1h": comb_total_calls,
                    "combined_all_tokens_1h": comb_total_tokens,
                    "r13_effective_cap_calls": self.r13_effective_cap_calls,
                    "r13_effective_cap_tokens": self.r13_effective_cap_tokens,
                    "research_max_calls": self.research_max_calls,
                    "research_max_tokens": self.research_max_tokens,
                    "total_authorized_calls": self.total_hourly_calls,
                    "total_authorized_tokens": self.total_hourly_tokens,
                    "remaining_calls_for_r13": rem_calls,
                    "remaining_tokens_for_r13": rem_tokens,
                    "next_slot_eta_sec": next_slot_in_sec,
                }
            finally:
                conn.close()

        return self._with_lock(_query)

    def try_reserve(
        self,
        caller_id: str,
        request_tag: str,
        *,
        est_tokens: int = 180,
        job_id: str = "",
        now: float | None = None,
    ) -> tuple[int | None, dict[str, Any]]:
        t_now = time.time() if now is None else float(now)
        cutoff = t_now - self.window_seconds

        def _tx() -> tuple[int | None, dict[str, Any]]:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT status, est_tokens, actual_tokens FROM budget_ledger_v13 WHERE ts >= ?",
                    (cutoff,),
                ).fetchall()
                r13_calls = 0
                r13_tokens = 0
                for r in rows:
                    st = str(r["status"])
                    if st in ("in_flight", "completed", "failed_after_send", "unknown_in_flight_reconciled", "external_hold"):
                        r13_calls += 1
                        r13_tokens += int(r["actual_tokens"]) if st in ("completed", "external_hold") else int(r["est_tokens"])

                sib_calls, sib_tokens, sib_status = self._read_sibling_r12_usage(cutoff)
                orig_calls, orig_tokens, _ = self._read_original_usage()

                comb_res_calls = r13_calls + sib_calls
                comb_res_tokens = r13_tokens + sib_tokens
                max_calls_allowed = min(
                    self.r13_effective_cap_calls,
                    self.total_hourly_calls - max(self.reserve_original_calls, orig_calls) - self.sibling_cushion_calls,
                )
                max_tokens_allowed = min(
                    self.r13_effective_cap_tokens,
                    self.total_hourly_tokens - max(self.reserve_original_tokens, orig_tokens) - self.sibling_cushion_tokens,
                )

                if comb_res_calls + 1 > max_calls_allowed or comb_res_tokens + int(est_tokens) > max_tokens_allowed:
                    return None, {
                        "reason": "shared_hourly_budget_cap",
                        "r13_calls_1h": r13_calls,
                        "sibling_r12_calls_1h": sib_calls,
                        "sibling_r12_read_status": sib_status,
                        "combined_research_calls_1h": comb_res_calls,
                        "combined_research_tokens_1h": comb_res_tokens,
                        "max_calls_allowed": max_calls_allowed,
                        "max_tokens_allowed": max_tokens_allowed,
                    }

                cur = conn.execute(
                    """
                    INSERT INTO budget_ledger_v13(ts, caller_id, request_tag, job_id, status, est_tokens)
                    VALUES (?, ?, ?, ?, 'in_flight', ?)
                    """,
                    (t_now, caller_id, request_tag, job_id, int(est_tokens)),
                )
                slot_id = int(cur.lastrowid)
                conn.commit()
                return slot_id, {
                    "slot_id": slot_id,
                    "combined_research_calls_1h": comb_res_calls + 1,
                    "combined_research_tokens_1h": comb_res_tokens + int(est_tokens),
                    "max_calls_allowed": max_calls_allowed,
                    "max_tokens_allowed": max_tokens_allowed,
                }
            finally:
                conn.close()

        return self._with_lock(_tx)

    def finalize_slot(
        self,
        slot_id: int,
        *,
        ok: bool,
        prompt_tokens: int,
        completion_tokens: int,
        latency_sec: float,
        http_status: int,
        model_returned: str,
        active_lora_returned: str,
        error: str = "",
    ) -> None:
        actual = int(prompt_tokens) + int(completion_tokens)
        st = "completed" if ok else "failed_after_send"

        def _tx() -> None:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE budget_ledger_v13
                    SET status=?, actual_tokens=?, prompt_tokens=?, completion_tokens=?,
                        latency_sec=?, http_status=?, model_returned=?, active_lora_returned=?, error=?
                    WHERE slot_id=?
                    """,
                    (
                        st,
                        actual,
                        int(prompt_tokens),
                        int(completion_tokens),
                        float(latency_sec),
                        int(http_status),
                        str(model_returned or "unknown"),
                        str(active_lora_returned or "unknown"),
                        str(error[:240]),
                        int(slot_id),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

        self._with_lock(_tx)

    def recent_records(self, limit: int = 40) -> list[dict[str, Any]]:
        def _q() -> list[dict[str, Any]]:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM budget_ledger_v13 ORDER BY slot_id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

        return self._with_lock(_q)


class NoCallRecordingClientV13:
    """Strict non-calling recorder for dry-run / forced-diagnostic prompt verification (ZERO network/tokens)."""

    def __init__(self) -> None:
        self.recorded: list[dict[str, Any]] = []
        self.connectivity_verified = False
        self.verified_model_id = "no_call_recording_client"
        self.verified_active_lora = "none"

    def is_ready(self) -> bool:
        return True

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 72,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        request_tag: str = "no_call_diagnostic",
        expression_format: str = "unspecified",
        job_id: str = "",
    ) -> VerifiedLLMReceipt:
        self.recorded.append({
            "utc": utc_now_iso(),
            "request_tag": request_tag,
            "expression_format": expression_format,
            "job_id": job_id,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stop": list(stop or []),
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
        })
        return VerifiedLLMReceipt(
            ok=False,
            text="",
            raw_text_exact="",
            http_status=0,
            model_requested="no_call_recording_client",
            model_returned="none",
            active_lora_returned="none",
            adapter_slot_returned="none",
            backend_extra_keys=[],
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            latency_sec=0.0,
            finish_reason="no_call_recorded",
            request_tag=request_tag,
            expression_format=expression_format,
            temperature=temperature,
            max_tokens=max_tokens,
            prompt_sent_exact=prompt,
            stop_sequences=list(stop or []),
            error="no_call_recording_mode",
        )


class VerifiedYi9BClientV13:
    """Honest, read-only POST /v1/completions client for self-hosted 01-ai/Yi-1.5-9B."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model_requested: str = "01-ai/Yi-1.5-9B",
        *,
        budget_governor: SharedBudgetGovernorV13 | None = None,
        priority_coordinator: "LocalBackendPriorityCoordinator | None" = None,
        caller_id: str = "r13_ubuntu_queue",
        timeout_sec: float = 40.0,
        min_interval_sec: float = 2.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model_requested = model_requested
        self.budget = budget_governor
        self.priority_coordinator = priority_coordinator
        self.caller_id = caller_id
        self.timeout_sec = float(timeout_sec)
        self.min_interval_sec = float(min_interval_sec)
        self._last_call_ts: float = 0.0
        self.connectivity_verified: bool = False
        self.last_verified_utc: str = ""
        self.verified_model_id: str = "unverified"
        self.verified_active_lora: str = "unknown"
        self._cooldown_until: float = 0.0
        self._consecutive_failures: int = 0
        self._forced_offline: bool = False
        self._forced_timeout: bool = False

    def is_ready(self) -> bool:
        return (not self._forced_offline) and (time.time() >= self._cooldown_until)

    def force_fault_for_test(self, *, offline: bool = False, timeout: bool = False) -> None:
        self._forced_offline = bool(offline)
        self._forced_timeout = bool(timeout)

    @classmethod
    def from_env_file(
        cls,
        env_path: str | Path,
        *,
        budget_governor: SharedBudgetGovernorV13 | None = None,
        priority_coordinator: "LocalBackendPriorityCoordinator | None" = None,
        caller_id: str = "r13_ubuntu_queue",
    ) -> "VerifiedYi9BClientV13":
        env: dict[str, str] = {}
        p = Path(env_path)
        if p.is_file():
            for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                s = ln.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
        base = env.get("LLM_BASE_URL", "")
        key = env.get("LLM_API_KEY", "")
        model = env.get("LLM_MODEL", "01-ai/Yi-1.5-9B")
        if not base:
            raise RuntimeError(f"Missing LLM_BASE_URL in {env_path}")
        return cls(
            base, key, model,
            budget_governor=budget_governor,
            priority_coordinator=priority_coordinator,
            caller_id=caller_id,
        )

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 80,
        temperature: float = 0.0,
        top_p: float = 0.92,
        repetition_penalty: float = 1.05,
        stop: list[str] | None = None,
        request_tag: str = "r13_call",
        expression_format: str = "unspecified",
        job_id: str = "",
    ) -> VerifiedLLMReceipt:
        stop_list = list(stop) if stop is not None else ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]
        if self._forced_offline:
            return VerifiedLLMReceipt(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", adapter_slot_returned="unknown",
                backend_extra_keys=[], prompt_tokens=0, completion_tokens=0, total_tokens=0,
                latency_sec=0.0, finish_reason="", request_tag=request_tag,
                expression_format=expression_format, temperature=temperature, max_tokens=max_tokens,
                prompt_sent_exact=prompt, stop_sequences=stop_list,
                error="forced_offline_for_test", network_failed=True,
            )

        if time.time() < self._cooldown_until:
            return VerifiedLLMReceipt(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", adapter_slot_returned="unknown",
                backend_extra_keys=[], prompt_tokens=0, completion_tokens=0, total_tokens=0,
                latency_sec=0.0, finish_reason="", request_tag=request_tag,
                expression_format=expression_format, temperature=temperature, max_tokens=max_tokens,
                prompt_sent_exact=prompt, stop_sequences=stop_list,
                error="circuit_breaker_cooldown", network_failed=True,
            )

        est_tokens = max(32, int(len(prompt) / 1.8) + int(max_tokens))
        slot_id: int | None = None
        if self.budget is not None:
            slot_id, info = self.budget.try_reserve(
                self.caller_id, request_tag, est_tokens=est_tokens, job_id=job_id
            )
            if slot_id is None:
                return VerifiedLLMReceipt(
                    ok=False, text="", raw_text_exact="", http_status=0,
                    model_requested=self.model_requested, model_returned="unknown",
                    active_lora_returned="unknown", adapter_slot_returned="unknown",
                    backend_extra_keys=[], prompt_tokens=0, completion_tokens=0, total_tokens=0,
                    latency_sec=0.0, finish_reason="", request_tag=request_tag,
                    expression_format=expression_format, temperature=temperature, max_tokens=max_tokens,
                    prompt_sent_exact=prompt, stop_sequences=stop_list,
                    error=str(info.get("reason", "shared_hourly_budget_cap")),
                    budget_blocked=True,
                )

        if self._forced_timeout:
            if self.budget is not None and slot_id is not None:
                self.budget.finalize_slot(
                    slot_id, ok=False, prompt_tokens=0, completion_tokens=0,
                    latency_sec=0.01, http_status=0, model_returned="unknown",
                    active_lora_returned="unknown", error="TimeoutError: forced_timeout_for_test",
                )
            self._consecutive_failures += 1
            return VerifiedLLMReceipt(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", adapter_slot_returned="unknown",
                backend_extra_keys=[], prompt_tokens=0, completion_tokens=0, total_tokens=0,
                latency_sec=0.01, finish_reason="", request_tag=request_tag,
                expression_format=expression_format, temperature=temperature, max_tokens=max_tokens,
                prompt_sent_exact=prompt, stop_sequences=stop_list, slot_id=slot_id,
                error="TimeoutError: forced_timeout_for_test", network_failed=True,
            )

        wait = self.min_interval_sec - (time.time() - self._last_call_ts)
        if wait > 0:
            time.sleep(wait)

        url = self.base_url + "/completions"
        payload: dict[str, Any] = {
            "model": self.model_requested,
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
            "stop": stop_list,
        }
        headers = {"Content-Type": "application/json", "User-Agent": "ZeroBot-R13/1.0"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(
            url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST"
        )
        t0 = time.perf_counter()
        self._last_call_ts = time.time()
        if self.priority_coordinator is not None:
            self.priority_coordinator.signal_natural_start(self.caller_id)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                status = int(getattr(resp, "status", 200))
                raw_body = resp.read().decode("utf-8", errors="replace")
            latency = round(time.perf_counter() - t0, 3)
            data = json.loads(raw_body)
            choices = data.get("choices") or []
            raw_text = str(choices[0].get("text", "")) if choices else ""
            finish_reason = str(choices[0].get("finish_reason", "")) if choices else ""
            usage = data.get("usage") or {}
            ptok = int(usage.get("prompt_tokens", 0))
            ctok = int(usage.get("completion_tokens", 0))
            ttok = int(usage.get("total_tokens", ptok + ctok))
            model_ret = str(data.get("model") or "unknown")
            lora_ret = str(data.get("active_lora") or "unknown")
            slot_ret = str(data.get("adapter_slot") or "unknown")
            extra_keys = sorted(k for k in data.keys() if k not in ("id", "object", "created", "choices", "usage"))

            self.connectivity_verified = True
            self.last_verified_utc = utc_now_iso()
            self.verified_model_id = model_ret
            self.verified_active_lora = lora_ret
            self._consecutive_failures = 0

            if self.budget is not None and slot_id is not None:
                self.budget.finalize_slot(
                    slot_id, ok=True, prompt_tokens=ptok, completion_tokens=ctok,
                    latency_sec=latency, http_status=status,
                    model_returned=model_ret, active_lora_returned=lora_ret,
                )

            cleaned = raw_text.strip()
            return VerifiedLLMReceipt(
                ok=True, text=cleaned, raw_text_exact=raw_text, http_status=status,
                model_requested=self.model_requested, model_returned=model_ret,
                active_lora_returned=lora_ret, adapter_slot_returned=slot_ret,
                backend_extra_keys=extra_keys, prompt_tokens=ptok, completion_tokens=ctok,
                total_tokens=ttok, latency_sec=latency, finish_reason=finish_reason,
                request_tag=request_tag, expression_format=expression_format,
                temperature=temperature, max_tokens=max_tokens,
                prompt_sent_exact=prompt, stop_sequences=stop_list, slot_id=slot_id,
                empty_return=(len(cleaned) == 0),
            )
        except urllib.error.HTTPError as exc:
            latency = round(time.perf_counter() - t0, 3)
            err_msg = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:140]}"
            self._consecutive_failures += 1
            if self._consecutive_failures >= 3:
                self._cooldown_until = time.time() + min(300.0, 30.0 * (2 ** (self._consecutive_failures - 3)))
            if self.budget is not None and slot_id is not None:
                self.budget.finalize_slot(
                    slot_id, ok=False, prompt_tokens=0, completion_tokens=0,
                    latency_sec=latency, http_status=int(exc.code),
                    model_returned="unknown", active_lora_returned="unknown", error=err_msg,
                )
            return VerifiedLLMReceipt(
                ok=False, text="", raw_text_exact="", http_status=int(exc.code),
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", adapter_slot_returned="unknown",
                backend_extra_keys=[], prompt_tokens=0, completion_tokens=0, total_tokens=0,
                latency_sec=latency, finish_reason="", request_tag=request_tag,
                expression_format=expression_format, temperature=temperature, max_tokens=max_tokens,
                prompt_sent_exact=prompt, stop_sequences=stop_list, slot_id=slot_id,
                error=err_msg, network_failed=True,
            )
        except Exception as exc:
            latency = round(time.perf_counter() - t0, 3)
            err_msg = f"{type(exc).__name__}: {str(exc)[:140]}"
            self._consecutive_failures += 1
            if self._consecutive_failures >= 3:
                self._cooldown_until = time.time() + min(300.0, 30.0 * (2 ** (self._consecutive_failures - 3)))
            if self.budget is not None and slot_id is not None:
                self.budget.finalize_slot(
                    slot_id, ok=False, prompt_tokens=0, completion_tokens=0,
                    latency_sec=latency, http_status=0,
                    model_returned="unknown", active_lora_returned="unknown", error=err_msg,
                )
            return VerifiedLLMReceipt(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", adapter_slot_returned="unknown",
                backend_extra_keys=[], prompt_tokens=0, completion_tokens=0, total_tokens=0,
                latency_sec=latency, finish_reason="", request_tag=request_tag,
                expression_format=expression_format, temperature=temperature, max_tokens=max_tokens,
                prompt_sent_exact=prompt, stop_sequences=stop_list, slot_id=slot_id,
                error=err_msg, network_failed=True,
            )
        finally:
            if self.priority_coordinator is not None:
                self.priority_coordinator.signal_natural_end(self.caller_id)


# ==============================================================================
# Amendment 01 (v2): Natural-Priority Coordinator & Decoupled Offline Usage Ledger
# ==============================================================================

def _pid_alive_local(pid: int) -> bool:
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


class LocalBackendPriorityCoordinator:
    """File-based priority coordinator ensuring Natural Track preempts Offline Worker on shared backend."""

    def __init__(self, flag_path: str | Path, *, stale_ttl_sec: float = 60.0) -> None:
        self.flag_path = Path(flag_path)
        self.flag_path.parent.mkdir(parents=True, exist_ok=True)
        self.stale_ttl_sec = float(stale_ttl_sec)

    def signal_natural_start(self, caller_id: str = "r13_natural") -> None:
        payload = {"caller_id": caller_id, "pid": os.getpid(), "ts": time.time(), "utc": utc_now_iso()}
        tmp = self.flag_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, self.flag_path)
        except Exception:
            pass

    def signal_natural_end(self, caller_id: str = "r13_natural") -> None:
        try:
            if self.flag_path.is_file():
                self.flag_path.unlink(missing_ok=True)
        except Exception:
            pass

    def is_natural_priority_active(self) -> tuple[bool, str]:
        if not self.flag_path.is_file():
            return False, ""
        try:
            data = json.loads(self.flag_path.read_text(encoding="utf-8"))
            age = time.time() - float(data.get("ts", 0.0))
            pid = int(data.get("pid", 0))
            if age > self.stale_ttl_sec or (pid > 0 and not _pid_alive_local(pid)):
                self.flag_path.unlink(missing_ok=True)
                return False, ""
            return True, f"natural_priority:{data.get('caller_id', 'natural')}:pid={pid}:age={age:.1f}s"
        except Exception:
            return False, ""


class OfflineUsageLedgerV13:
    """Dedicated auditable usage & latency ledger strictly for decoupled offline frozen-input experiments."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS offline_usage_ledger (
                    usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    attempt_id TEXT NOT NULL UNIQUE,
                    job_id TEXT NOT NULL,
                    worker_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL DEFAULT '',
                    condition TEXT NOT NULL DEFAULT '',
                    enqueued_at REAL,
                    claimed_at REAL,
                    sent_at REAL NOT NULL,
                    completed_at REAL,
                    flushed_at REAL,
                    queue_wait_sec REAL DEFAULT 0.0,
                    inference_sec REAL DEFAULT 0.0,
                    wait_reason TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    http_status INTEGER DEFAULT 0,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    model_requested TEXT DEFAULT '',
                    model_returned TEXT DEFAULT 'unknown',
                    active_lora_returned TEXT DEFAULT 'unknown',
                    error TEXT DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_oul_sent ON offline_usage_ledger(sent_at);
                CREATE INDEX IF NOT EXISTS idx_oul_job ON offline_usage_ledger(job_id);
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db_path), timeout=20.0)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute("PRAGMA synchronous=FULL;")
        return c

    def record_start(
        self,
        *,
        attempt_id: str,
        job_id: str,
        worker_id: str,
        batch_id: str,
        condition: str,
        enqueued_at: float | None,
        claimed_at: float | None,
        sent_at: float,
        wait_reason: str,
        model_requested: str,
    ) -> None:
        q_wait = round(max(0.0, sent_at - float(enqueued_at)), 3) if enqueued_at else 0.0
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO offline_usage_ledger(
                    attempt_id, job_id, worker_id, batch_id, condition,
                    enqueued_at, claimed_at, sent_at, queue_wait_sec,
                    wait_reason, status, model_requested
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'in_flight', ?)
                """,
                (
                    attempt_id, job_id, worker_id, batch_id, condition,
                    enqueued_at, claimed_at, sent_at, q_wait, wait_reason[:120], model_requested,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def record_finish(
        self,
        *,
        attempt_id: str,
        ok: bool,
        completed_at: float,
        flushed_at: float,
        inference_sec: float,
        http_status: int,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        model_returned: str,
        active_lora_returned: str,
        error: str = "",
    ) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                UPDATE offline_usage_ledger
                SET completed_at=?, flushed_at=?, inference_sec=?, status=?,
                    http_status=?, prompt_tokens=?, completion_tokens=?, total_tokens=?,
                    model_returned=?, active_lora_returned=?, error=?
                WHERE attempt_id=?
                """,
                (
                    completed_at, flushed_at, round(inference_sec, 3),
                    "completed" if ok else "failed",
                    int(http_status), int(prompt_tokens), int(completion_tokens), int(total_tokens),
                    model_returned, active_lora_returned, error[:240], attempt_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def summary(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT status, total_tokens, inference_sec, queue_wait_sec, http_status FROM offline_usage_ledger").fetchall()
            completed = [r for r in rows if r["status"] == "completed"]
            failed = [r for r in rows if r["status"] == "failed"]
            in_flight = [r for r in rows if r["status"] == "in_flight"]
            inf_times = [float(r["inference_sec"]) for r in completed if r["inference_sec"] is not None]
            q_waits = [float(r["queue_wait_sec"]) for r in completed if r["queue_wait_sec"] is not None]
            return {
                "utc_now": utc_now_iso(),
                "total_attempts": len(rows),
                "completed": len(completed),
                "failed": len(failed),
                "in_flight": len(in_flight),
                "http_429_count": sum(1 for r in rows if int(r["http_status"] or 0) == 429),
                "total_tokens": sum(int(r["total_tokens"] or 0) for r in completed),
                "mean_inference_sec": round(sum(inf_times) / len(inf_times), 3) if inf_times else 0.0,
                "max_inference_sec": round(max(inf_times), 3) if inf_times else 0.0,
                "mean_queue_wait_sec": round(sum(q_waits) / len(q_waits), 3) if q_waits else 0.0,
            }
        finally:
            conn.close()

    def recent_records(self, limit: int = 30) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM offline_usage_ledger ORDER BY usage_id DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


class DecoupledOfflineYi9BClientV13:
    """Real local 9B client strictly for decoupled offline experiments (ZERO natural-budget coupling!)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "01-ai/Yi-1.5-9B",
        *,
        usage_ledger: OfflineUsageLedgerV13,
        priority_coordinator: LocalBackendPriorityCoordinator | None = None,
        worker_id: str = "r13_offline_worker",
        timeout_sec: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key.strip()
        self.model_requested = model
        self.usage_ledger = usage_ledger
        self.priority_coordinator = priority_coordinator
        self.worker_id = worker_id
        self.timeout_sec = float(timeout_sec)
        self.consecutive_errors = 0
        self.backoff_until = 0.0
        self.last_wait_reason = ""
        self.natural_yield_count = 0

    @classmethod
    def from_env_file(
        cls,
        env_path: str | Path,
        *,
        usage_ledger: OfflineUsageLedgerV13,
        priority_coordinator: LocalBackendPriorityCoordinator | None = None,
        worker_id: str = "r13_offline_worker",
    ) -> "DecoupledOfflineYi9BClientV13":
        env: dict[str, str] = {}
        p = Path(env_path)
        if p.is_file():
            for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                s = ln.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
        base = env.get("LLM_BASE_URL", "")
        key = env.get("LLM_API_KEY", "")
        model = env.get("LLM_MODEL", "01-ai/Yi-1.5-9B")
        if not base:
            raise RuntimeError(f"Missing LLM_BASE_URL in {env_path}")
        return cls(base, key, model, usage_ledger=usage_ledger, priority_coordinator=priority_coordinator, worker_id=worker_id)

    def complete_offline(
        self,
        prompt: str,
        *,
        attempt_id: str,
        job_id: str,
        batch_id: str,
        condition: str,
        enqueued_at: float | None,
        claimed_at: float | None,
        max_tokens: int = 80,
        temperature: float = 0.0,
        top_p: float = 0.92,
        repetition_penalty: float = 1.05,
        stop: list[str] | None = None,
        expression_format: str = "unspecified",
        on_sent: Any = None,
    ) -> tuple[VerifiedLLMReceipt, dict[str, Any]]:
        stop_list = list(stop) if stop is not None else ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]
        wait_reasons: list[str] = []

        if self.priority_coordinator is not None:
            waited_nat = 0.0
            yielded_this_call = False
            while waited_nat < 60.0:
                active, why = self.priority_coordinator.is_natural_priority_active()
                if not active:
                    break
                if not yielded_this_call:
                    yielded_this_call = True
                    self.natural_yield_count += 1
                    wait_reasons.append(f"yield_to_natural:{why}")
                time.sleep(0.25)
                waited_nat += 0.25

        now = time.time()
        if now < self.backoff_until:
            rem = self.backoff_until - now
            wait_reasons.append(f"backend_backoff:{rem:.1f}s")
            time.sleep(rem)

        wait_reason_str = ";".join(wait_reasons) if wait_reasons else "none"
        self.last_wait_reason = wait_reason_str

        sent_at = time.time()
        self.usage_ledger.record_start(
            attempt_id=attempt_id, job_id=job_id, worker_id=self.worker_id,
            batch_id=batch_id, condition=condition,
            enqueued_at=enqueued_at, claimed_at=claimed_at, sent_at=sent_at,
            wait_reason=wait_reason_str, model_requested=self.model_requested,
        )
        if callable(on_sent):
            on_sent(sent_at, wait_reason_str)

        url = self.base_url + "/completions"
        payload: dict[str, Any] = {
            "model": self.model_requested,
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
            "stop": stop_list,
        }
        headers = {"Content-Type": "application/json", "User-Agent": "ZeroBot-R13-OfflineWorker/2.0"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(
            url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST"
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                status = int(getattr(resp, "status", 200))
                raw_body = resp.read().decode("utf-8", errors="replace")
            latency = round(time.perf_counter() - t0, 3)
            completed_at = time.time()
            data = json.loads(raw_body)
            choices = data.get("choices") or []
            raw_text = str(choices[0].get("text", "")) if choices else ""
            finish_reason = str(choices[0].get("finish_reason", "")) if choices else ""
            usage = data.get("usage") or {}
            ptok = int(usage.get("prompt_tokens", 0))
            ctok = int(usage.get("completion_tokens", 0))
            ttok = int(usage.get("total_tokens", ptok + ctok))
            model_ret = str(data.get("model") or "unknown")
            lora_ret = str(data.get("active_lora") or "unknown")
            slot_ret = str(data.get("adapter_slot") or "unknown")
            extra_keys = sorted(k for k in data.keys() if k not in ("id", "object", "created", "choices", "usage"))
            self.consecutive_errors = 0

            cleaned = raw_text.strip()
            receipt = VerifiedLLMReceipt(
                ok=True, text=cleaned, raw_text_exact=raw_text, http_status=status,
                model_requested=self.model_requested, model_returned=model_ret,
                active_lora_returned=lora_ret, adapter_slot_returned=slot_ret,
                backend_extra_keys=extra_keys, prompt_tokens=ptok, completion_tokens=ctok,
                total_tokens=ttok, latency_sec=latency, finish_reason=finish_reason,
                request_tag=f"offline:{batch_id}:{condition}", expression_format=expression_format,
                temperature=temperature, max_tokens=max_tokens,
                prompt_sent_exact=prompt, stop_sequences=stop_list, slot_id=None,
                empty_return=(len(cleaned) == 0),
            )
            timing = {
                "enqueued_at": enqueued_at, "claimed_at": claimed_at,
                "sent_at": sent_at, "completed_at": completed_at,
                "inference_sec": latency,
                "queue_wait_sec": round(max(0.0, sent_at - float(enqueued_at)), 3) if enqueued_at else 0.0,
                "wait_reason": wait_reason_str,
            }
            return receipt, timing
        except urllib.error.HTTPError as exc:
            latency = round(time.perf_counter() - t0, 3)
            completed_at = time.time()
            code = int(exc.code)
            err_msg = f"HTTP {code}: {exc.read().decode('utf-8', errors='replace')[:140]}"
            self.consecutive_errors += 1
            if code == 429 or code >= 500:
                self.backoff_until = time.time() + min(120.0, 5.0 * (2 ** min(4, self.consecutive_errors - 1)))
            receipt = VerifiedLLMReceipt(
                ok=False, text="", raw_text_exact="", http_status=code,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", adapter_slot_returned="unknown",
                backend_extra_keys=[], prompt_tokens=0, completion_tokens=0, total_tokens=0,
                latency_sec=latency, finish_reason="",
                request_tag=f"offline:{batch_id}:{condition}", expression_format=expression_format,
                temperature=temperature, max_tokens=max_tokens,
                prompt_sent_exact=prompt, stop_sequences=stop_list, slot_id=None,
                error=err_msg, network_failed=True,
            )
            timing = {
                "enqueued_at": enqueued_at, "claimed_at": claimed_at,
                "sent_at": sent_at, "completed_at": completed_at,
                "inference_sec": latency,
                "queue_wait_sec": round(max(0.0, sent_at - float(enqueued_at)), 3) if enqueued_at else 0.0,
                "wait_reason": wait_reason_str,
            }
            return receipt, timing
        except Exception as exc:
            latency = round(time.perf_counter() - t0, 3)
            completed_at = time.time()
            err_msg = f"{type(exc).__name__}: {str(exc)[:140]}"
            self.consecutive_errors += 1
            self.backoff_until = time.time() + min(120.0, 5.0 * (2 ** min(4, self.consecutive_errors - 1)))
            receipt = VerifiedLLMReceipt(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", adapter_slot_returned="unknown",
                backend_extra_keys=[], prompt_tokens=0, completion_tokens=0, total_tokens=0,
                latency_sec=latency, finish_reason="",
                request_tag=f"offline:{batch_id}:{condition}", expression_format=expression_format,
                temperature=temperature, max_tokens=max_tokens,
                prompt_sent_exact=prompt, stop_sequences=stop_list, slot_id=None,
                error=err_msg, network_failed=True,
            )
            timing = {
                "enqueued_at": enqueued_at, "claimed_at": claimed_at,
                "sent_at": sent_at, "completed_at": completed_at,
                "inference_sec": latency,
                "queue_wait_sec": round(max(0.0, sent_at - float(enqueued_at)), 3) if enqueued_at else 0.0,
                "wait_reason": wait_reason_str,
            }
            return receipt, timing
