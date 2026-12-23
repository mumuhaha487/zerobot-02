"""Cross-process persistent rolling 1-hour LLM budget governor + connectivity-verified 9B adapter (Items 3 & 14).

Guarantees:
1. Shared authorized hourly ceiling (<=12 calls/hr, <=2400 tokens/hr total across ALL research processes),
   reserving headroom (default 2 calls / 400 tokens/hr) for original ZeroBot-Individual-01 so Round 12
   replica + experiments are strictly capped at <=10 calls/hr & <=2000 tokens/hr.
2. Persisted in SQLite WAL + OS file lock: process restarts NEVER reset or bypass the rolling 3600s window.
3. VerifiedYi9BAdapter starts with `connectivity_verified = False` (NEVER assumes online before a real
   request succeeds!) and marks any backend attribute not returned by the server strictly as `"unknown"`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
import time
import urllib.request
from typing import Any


@dataclass
class VerifiedLLMResult:
    ok: bool
    text: str
    raw_text_exact: str
    http_status: int
    model_requested: str
    model_returned: str
    active_lora_returned: str
    backend_extra_keys: list[str]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_sec: float
    finish_reason: str
    request_tag: str
    temperature: float
    max_tokens: int
    error: str = ""
    budget_blocked: bool = False


class SharedBudgetGovernor:
    """Persistent cross-process rolling 3600s budget ledger (SQLite WAL + file lock)."""

    def __init__(
        self,
        ledger_path: str | Path,
        *,
        total_hourly_calls: int = 12,
        total_hourly_tokens: int = 2400,
        reserve_original_calls: int = 2,
        reserve_original_tokens: int = 400,
        window_seconds: float = 3600.0,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.ledger_path.with_suffix(".lock")
        self.total_hourly_calls = int(total_hourly_calls)
        self.total_hourly_tokens = int(total_hourly_tokens)
        self.reserve_original_calls = int(reserve_original_calls)
        self.reserve_original_tokens = int(reserve_original_tokens)
        self.effective_max_calls = max(0, self.total_hourly_calls - self.reserve_original_calls)
        self.effective_max_tokens = max(0, self.total_hourly_tokens - self.reserve_original_tokens)
        self.window_seconds = float(window_seconds)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.ledger_path), timeout=20.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS budget_ledger (
                    slot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    caller_id TEXT NOT NULL,
                    request_tag TEXT NOT NULL,
                    status TEXT NOT NULL,
                    est_tokens INTEGER NOT NULL DEFAULT 0,
                    actual_tokens INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_sec REAL NOT NULL DEFAULT 0.0,
                    http_status INTEGER NOT NULL DEFAULT 0,
                    model_returned TEXT NOT NULL DEFAULT 'unknown',
                    active_lora_returned TEXT NOT NULL DEFAULT 'unknown',
                    error TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_budget_ts ON budget_ledger(ts);
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _with_lock(self, fn):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as fh:
            if os.name == "posix":
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            else:
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                return fn()
            finally:
                if os.name == "posix":
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                else:
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

    def rolling_usage(self, now: float | None = None) -> dict[str, Any]:
        t_now = time.time() if now is None else float(now)
        cutoff = t_now - self.window_seconds

        def _query() -> dict[str, Any]:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT status, est_tokens, actual_tokens FROM budget_ledger WHERE ts >= ?",
                    (cutoff,),
                ).fetchall()
                calls_used = 0
                tokens_used = 0
                succeeded = 0
                failed = 0
                for r in rows:
                    st = str(r["status"])
                    if st in ("reserved", "completed", "failed_after_send"):
                        calls_used += 1
                        tokens_used += int(r["actual_tokens"]) if st == "completed" else int(r["est_tokens"])
                    if st == "completed":
                        succeeded += 1
                    elif st == "failed_after_send":
                        failed += 1
                return {
                    "window_seconds": self.window_seconds,
                    "calls_used_1h": calls_used,
                    "tokens_used_1h": tokens_used,
                    "succeeded_1h": succeeded,
                    "failed_1h": failed,
                    "effective_max_calls": self.effective_max_calls,
                    "effective_max_tokens": self.effective_max_tokens,
                    "reserved_for_original_calls": self.reserve_original_calls,
                    "reserved_for_original_tokens": self.reserve_original_tokens,
                    "total_authorized_calls": self.total_hourly_calls,
                    "total_authorized_tokens": self.total_hourly_tokens,
                    "remaining_calls": max(0, self.effective_max_calls - calls_used),
                    "remaining_tokens": max(0, self.effective_max_tokens - tokens_used),
                }
            finally:
                conn.close()

        return self._with_lock(_query)

    def try_reserve(self, caller_id: str, request_tag: str, est_tokens: int = 120, now: float | None = None) -> tuple[int | None, dict[str, Any]]:
        t_now = time.time() if now is None else float(now)
        cutoff = t_now - self.window_seconds

        def _tx() -> tuple[int | None, dict[str, Any]]:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT status, est_tokens, actual_tokens FROM budget_ledger WHERE ts >= ?",
                    (cutoff,),
                ).fetchall()
                calls_used = 0
                tokens_used = 0
                for r in rows:
                    st = str(r["status"])
                    if st in ("reserved", "completed", "failed_after_send"):
                        calls_used += 1
                        tokens_used += int(r["actual_tokens"]) if st == "completed" else int(r["est_tokens"])
                if calls_used + 1 > self.effective_max_calls or tokens_used + int(est_tokens) > self.effective_max_tokens:
                    return None, {
                        "calls_used_1h": calls_used,
                        "tokens_used_1h": tokens_used,
                        "effective_max_calls": self.effective_max_calls,
                        "effective_max_tokens": self.effective_max_tokens,
                        "reason": "shared_hourly_budget_cap",
                    }
                cur = conn.execute(
                    "INSERT INTO budget_ledger(ts, caller_id, request_tag, status, est_tokens) VALUES (?, ?, ?, 'reserved', ?)",
                    (t_now, caller_id, request_tag, int(est_tokens)),
                )
                slot_id = int(cur.lastrowid)
                conn.commit()
                return slot_id, {
                    "calls_used_1h": calls_used + 1,
                    "tokens_used_1h": tokens_used + int(est_tokens),
                    "effective_max_calls": self.effective_max_calls,
                    "effective_max_tokens": self.effective_max_tokens,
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
                    UPDATE budget_ledger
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

    def recent_records(self, limit: int = 30) -> list[dict[str, Any]]:
        def _q() -> list[dict[str, Any]]:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM budget_ledger ORDER BY slot_id DESC LIMIT ?", (int(limit),)
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

        return self._with_lock(_q)


class VerifiedYi9BAdapter:
    """Honest, connectivity-verified read-only client for self-hosted 01-ai/Yi-1.5-9B (`/v1/completions`)."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model_requested: str = "01-ai/Yi-1.5-9B",
        *,
        budget_governor: SharedBudgetGovernor | None = None,
        caller_id: str = "r12_client",
        timeout_sec: float = 35.0,
        min_interval_sec: float = 1.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model_requested = model_requested
        self.budget = budget_governor
        self.caller_id = caller_id
        self.timeout_sec = float(timeout_sec)
        self.min_interval_sec = float(min_interval_sec)
        self._last_call_ts: float = 0.0
        # NEVER pretend online until an actual request succeeds!
        self.connectivity_verified: bool = False
        self.last_verified_utc: str = ""
        self.verified_model_id: str = "unverified"
        self.verified_active_lora: str = "unknown"
        self._cooldown_until: float = 0.0
        self._consecutive_failures: int = 0
        self._forced_offline: bool = False
        self._forced_timeout: bool = False

    def is_ready(self) -> bool:
        if self._forced_offline:
            return False
        if time.time() < self._cooldown_until:
            return False
        return True

    def force_fault_for_test(self, *, offline: bool = False, timeout: bool = False) -> None:
        self._forced_offline = bool(offline)
        self._forced_timeout = bool(timeout)

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 72,
        temperature: float = 0.0,
        top_p: float = 0.92,
        repetition_penalty: float = 1.05,
        stop: list[str] | None = None,
        request_tag: str = "research_call",
    ) -> VerifiedLLMResult:
        if self._forced_offline:
            return VerifiedLLMResult(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", backend_extra_keys=[],
                prompt_tokens=0, completion_tokens=0, total_tokens=0, latency_sec=0.0,
                finish_reason="", request_tag=request_tag, temperature=temperature,
                max_tokens=max_tokens, error="forced_offline_for_test",
            )
        if time.time() < self._cooldown_until:
            return VerifiedLLMResult(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", backend_extra_keys=[],
                prompt_tokens=0, completion_tokens=0, total_tokens=0, latency_sec=0.0,
                finish_reason="", request_tag=request_tag, temperature=temperature,
                max_tokens=max_tokens, error="circuit_breaker_open",
            )

        est_tokens = max(24, int(len(prompt) / 2.2) + int(max_tokens))
        slot_id: int | None = None
        if self.budget is not None:
            slot_id, info = self.budget.try_reserve(self.caller_id, request_tag, est_tokens=est_tokens)
            if slot_id is None:
                return VerifiedLLMResult(
                    ok=False, text="", raw_text_exact="", http_status=0,
                    model_requested=self.model_requested, model_returned="unknown",
                    active_lora_returned="unknown", backend_extra_keys=[],
                    prompt_tokens=0, completion_tokens=0, total_tokens=0, latency_sec=0.0,
                    finish_reason="", request_tag=request_tag, temperature=temperature,
                    max_tokens=max_tokens, error=info.get("reason", "shared_hourly_budget_cap"),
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
            return VerifiedLLMResult(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", backend_extra_keys=[],
                prompt_tokens=0, completion_tokens=0, total_tokens=0, latency_sec=0.01,
                finish_reason="", request_tag=request_tag, temperature=temperature,
                max_tokens=max_tokens, error="TimeoutError: forced_timeout_for_test",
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
        }
        if stop:
            payload["stop"] = list(stop)

        headers = {
            "Content-Type": "application/json",
            "User-Agent": "ZeroBot-R12-Replica/1.0",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        t0 = time.perf_counter()
        self._last_call_ts = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                http_status = int(getattr(resp, "status", 200))
                raw = resp.read().decode("utf-8", errors="replace")
            elapsed = round(time.perf_counter() - t0, 3)
            data = json.loads(raw)
            choice = (data.get("choices") or [{}])[0]
            raw_txt = str(choice.get("text", ""))
            txt = raw_txt.strip()
            usage = data.get("usage") or {}
            pt = int(usage.get("prompt_tokens", 0))
            ct = int(usage.get("completion_tokens", 0))
            tt = int(usage.get("total_tokens", pt + ct))
            model_ret = str(data.get("model") or "unknown")
            # Strictly report "unknown" unless the response itself exposes a verifiable LoRA identifier!
            lora_val = data.get("active_lora") or data.get("adapter") or data.get("lora")
            lora_ret = str(lora_val) if lora_val else "unknown"
            extra_keys = sorted([k for k in data.keys() if k not in ("choices", "usage", "id", "object", "created")])

            self.connectivity_verified = True
            self.last_verified_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.verified_model_id = model_ret
            self.verified_active_lora = lora_ret
            self._consecutive_failures = 0

            if self.budget is not None and slot_id is not None:
                self.budget.finalize_slot(
                    slot_id, ok=True, prompt_tokens=pt, completion_tokens=ct,
                    latency_sec=elapsed, http_status=http_status,
                    model_returned=model_ret, active_lora_returned=lora_ret,
                )
            return VerifiedLLMResult(
                ok=True, text=txt, raw_text_exact=raw_txt, http_status=http_status,
                model_requested=self.model_requested, model_returned=model_ret,
                active_lora_returned=lora_ret, backend_extra_keys=extra_keys,
                prompt_tokens=pt, completion_tokens=ct, total_tokens=tt,
                latency_sec=elapsed, finish_reason=str(choice.get("finish_reason", "")),
                request_tag=request_tag, temperature=float(temperature), max_tokens=int(max_tokens),
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 3)
            self._consecutive_failures += 1
            if self._consecutive_failures >= 2:
                self._cooldown_until = time.time() + min(120.0, 20.0 * self._consecutive_failures)
            err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
            if self.budget is not None and slot_id is not None:
                self.budget.finalize_slot(
                    slot_id, ok=False, prompt_tokens=0, completion_tokens=0,
                    latency_sec=elapsed, http_status=0, model_returned="unknown",
                    active_lora_returned="unknown", error=err_msg,
                )
            return VerifiedLLMResult(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", backend_extra_keys=[],
                prompt_tokens=0, completion_tokens=0, total_tokens=0,
                latency_sec=elapsed, finish_reason="", request_tag=request_tag,
                temperature=float(temperature), max_tokens=int(max_tokens), error=err_msg,
            )


class NoCallRecordingAdapter:
    """Zero-network diagnostic adapter recording exact prompts without calling any LLM (Items 5 & 7)."""

    def __init__(self) -> None:
        self.recorded_prompts: list[dict[str, Any]] = []
        self.connectivity_verified = False
        self.model_requested = "no_call_diagnostic_recorder"
        self.verified_model_id = "no_call_diagnostic_recorder"
        self.verified_active_lora = "none"

    def is_ready(self) -> bool:
        return True

    def complete(self, prompt: str, **kwargs: Any) -> VerifiedLLMResult:
        self.recorded_prompts.append({
            "ts": round(time.time(), 3),
            "prompt": prompt,
            "kwargs": {k: v for k, v in kwargs.items() if k != "stop"},
            "stop": kwargs.get("stop"),
        })
        return VerifiedLLMResult(
            ok=False, text="", raw_text_exact="", http_status=0,
            model_requested=self.model_requested, model_returned="no_call_recorded",
            active_lora_returned="none", backend_extra_keys=[],
            prompt_tokens=0, completion_tokens=0, total_tokens=0, latency_sec=0.0,
            finish_reason="forced_diagnostic_no_call",
            request_tag=str(kwargs.get("request_tag", "forced_diagnostic")),
            temperature=float(kwargs.get("temperature", 0.0)),
            max_tokens=int(kwargs.get("max_tokens", 0)),
            error="forced_diagnostic_no_call",
        )


def load_env_kv(env_path: Path) -> dict[str, str]:
    """Read key=value file strictly into memory without printing or logging secrets."""
    cfg: dict[str, str] = {}
    if not env_path.is_file():
        return cfg
    for ln in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg
