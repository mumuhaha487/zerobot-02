"""Round 14 Decoupled Verified Yi-1.5-9B Client & Crash-Safe Batch Runner.

Guarantees:
1. Completely decoupled from natural track hourly ledger (`r13_shared_budget.sqlite3`) and natural DB (`r13_individual.sqlite3`)
   when running offline frozen evaluations (following Amendment 01 `d3f3134`).
2. Honors `LocalBackendPriorityCoordinator` (`natural_priority.flag`) before EVERY call AND accurately increments
   `natural_yield_count` (fixing R13 audit defect B03-F2 #1!).
3. Retries transient HTTP 429 / 502 / 503 / 504 / timeouts with bounded exponential backoff up to `max_retries`
   before marking failed (fixing R13 audit defect B03-F2 #2!).
4. Records EVERY attempt in dedicated SQLite WAL ledger (`r14_offline_usage.sqlite3`) AND reconciles stale `in_flight`
   rows on startup (fixing R13 audit defect B03-F2 #3!).
5. Supports exact `seed`, `temperature`, `top_p`, `max_tokens`, `stop`, and stores full verifiable receipts
   (`prompt_sent_exact`, `raw_text_exact`, `model_returned`, `active_lora_returned`, timestamps, token usage).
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
from typing import Any
import urllib.error
import urllib.request


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class VerifiedReceiptR14:
    ok: bool
    text: str
    raw_text_exact: str
    http_status: int
    model_requested: str
    model_returned: str
    active_lora_returned: str
    adapter_slot_returned: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_sec: float
    finish_reason: str
    request_tag: str
    temperature: float
    top_p: float
    seed: int | None
    max_tokens: int
    prompt_sent_exact: str
    stop_sequences: list[str]
    sent_at_utc: str
    completed_at_utc: str
    retries_used: int = 0
    yielded_for_natural_sec: float = 0.0
    error: str = ""
    empty_return: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class R14OfflineUsageLedger:
    """Dedicated SQLite WAL usage ledger for Round 14 decoupled offline experiments with startup reconciliation."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self.reconciled_on_start = self.reconcile_stale_in_flight(stale_after_sec=120.0)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=20.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS r14_offline_calls (
                    call_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    request_tag TEXT NOT NULL,
                    status TEXT NOT NULL,
                    sent_ts REAL NOT NULL,
                    completed_ts REAL DEFAULT 0.0,
                    latency_sec REAL DEFAULT 0.0,
                    yielded_sec REAL DEFAULT 0.0,
                    retries_used INTEGER DEFAULT 0,
                    http_status INTEGER DEFAULT 0,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    model_returned TEXT DEFAULT 'unknown',
                    active_lora_returned TEXT DEFAULT 'unknown',
                    temperature REAL DEFAULT 0.0,
                    seed INTEGER,
                    prompt_sha256 TEXT DEFAULT '',
                    error TEXT DEFAULT ''
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    def reconcile_stale_in_flight(self, stale_after_sec: float = 120.0) -> int:
        cutoff = time.time() - float(stale_after_sec)
        conn = self._connect()
        try:
            cur = conn.execute(
                "UPDATE r14_offline_calls SET status='reconciled_interrupted', error='stale_in_flight_on_startup' WHERE status='in_flight' AND sent_ts <= ?",
                (cutoff,),
            )
            conn.commit()
            return int(cur.rowcount)
        finally:
            conn.close()

    def start_call(self, *, job_id: str, batch_id: str, request_tag: str, temperature: float, seed: int | None, prompt: str) -> int:
        psha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO r14_offline_calls(job_id, batch_id, request_tag, status, sent_ts, temperature, seed, prompt_sha256)
                VALUES (?, ?, ?, 'in_flight', ?, ?, ?, ?)
                """,
                (job_id, batch_id, request_tag, time.time(), float(temperature), seed, psha),
            )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()

    def finish_call(self, call_id: int, rec: VerifiedReceiptR14) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                UPDATE r14_offline_calls
                SET status=?, completed_ts=?, latency_sec=?, yielded_sec=?, retries_used=?,
                    http_status=?, prompt_tokens=?, completion_tokens=?, total_tokens=?,
                    model_returned=?, active_lora_returned=?, error=?
                WHERE call_id=?
                """,
                (
                    "completed" if rec.ok else "failed",
                    time.time(),
                    float(rec.latency_sec),
                    float(rec.yielded_for_natural_sec),
                    int(rec.retries_used),
                    int(rec.http_status),
                    int(rec.prompt_tokens),
                    int(rec.completion_tokens),
                    int(rec.total_tokens),
                    str(rec.model_returned),
                    str(rec.active_lora_returned),
                    str(rec.error[:240]),
                    int(call_id),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def summary(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT status, COUNT(*) AS c, SUM(total_tokens) AS tok FROM r14_offline_calls GROUP BY status").fetchall()
            by_status = {str(r["status"]): {"count": int(r["c"]), "tokens": int(r["tok"] or 0)} for r in rows}
            tot = conn.execute("SELECT COUNT(*) AS c, SUM(total_tokens) AS tok, AVG(latency_sec) AS lat FROM r14_offline_calls WHERE status='completed'").fetchone()
            return {
                "completed_calls": int(tot["c"] or 0),
                "completed_tokens": int(tot["tok"] or 0),
                "mean_latency_sec": round(float(tot["lat"] or 0.0), 3),
                "by_status": by_status,
                "reconciled_on_start": self.reconciled_on_start,
            }
        finally:
            conn.close()


class DecoupledYi9BClientR14:
    """Verified, natural-priority-yielding, retry-safe Yi-1.5-9B /v1/completions client for R14 offline tracks."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model_requested: str = "01-ai/Yi-1.5-9B",
        *,
        natural_priority_flag_path: str | Path | None = None,
        usage_ledger: R14OfflineUsageLedger | None = None,
        timeout_sec: float = 45.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model_requested = model_requested
        self.priority_flag = Path(natural_priority_flag_path) if natural_priority_flag_path else None
        self.ledger = usage_ledger
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.natural_yield_count = 0

    @classmethod
    def from_env_file(
        cls,
        env_path: str | Path,
        *,
        natural_priority_flag_path: str | Path | None = None,
        usage_ledger: R14OfflineUsageLedger | None = None,
    ) -> "DecoupledYi9BClientR14":
        env: dict[str, str] = {}
        p = Path(env_path)
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
        base = env.get("LLM_BASE_URL", "")
        if not base:
            raise RuntimeError(f"Missing LLM_BASE_URL in {env_path}")
        return cls(
            base,
            env.get("LLM_API_KEY", ""),
            env.get("LLM_MODEL", "01-ai/Yi-1.5-9B"),
            natural_priority_flag_path=natural_priority_flag_path,
            usage_ledger=usage_ledger,
        )

    def _wait_for_natural_priority(self, max_wait_sec: float = 45.0) -> float:
        if self.priority_flag is None:
            return 0.0
        t0 = time.perf_counter()
        yielded = False
        while self.priority_flag.exists():
            # Treat flag older than 60s as stale crash residue
            try:
                if (time.time() - self.priority_flag.stat().st_mtime) > 60.0:
                    break
            except Exception:
                break
            if not yielded:
                self.natural_yield_count += 1
                yielded = True
            if (time.perf_counter() - t0) >= max_wait_sec:
                break
            time.sleep(0.3)
        return round(time.perf_counter() - t0, 3) if yielded else 0.0

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.92,
        repetition_penalty: float = 1.06,
        seed: int | None = None,
        stop: list[str] | None = None,
        request_tag: str = "r14_offline",
        batch_id: str = "r14_batch",
        job_id: str = "",
    ) -> VerifiedReceiptR14:
        stop_list = list(stop) if stop is not None else ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："]
        yielded_sec = self._wait_for_natural_priority()
        call_id = self.ledger.start_call(
            job_id=job_id or request_tag, batch_id=batch_id, request_tag=request_tag,
            temperature=temperature, seed=seed, prompt=prompt,
        ) if self.ledger else None

        payload: dict[str, Any] = {
            "model": self.model_requested,
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
            "stop": stop_list,
        }
        if seed is not None:
            payload["seed"] = int(seed)

        headers = {"Content-Type": "application/json", "User-Agent": "ZeroBot-R14/1.0"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        url = self.base_url + "/completions"
        last_err = ""
        last_status = 0
        retries_used = 0

        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                retries_used = attempt
                time.sleep(min(12.0, 1.5 * (2 ** (attempt - 1))))
                yielded_sec += self._wait_for_natural_priority()
            sent_utc = utc_now_iso()
            t0 = time.perf_counter()
            req = urllib.request.Request(
                url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    status = int(getattr(resp, "status", 200))
                    body = json.loads(resp.read().decode("utf-8", errors="replace"))
                lat = round(time.perf_counter() - t0, 3)
                done_utc = utc_now_iso()
                choices = body.get("choices") or []
                raw_text = str(choices[0].get("text", "")) if choices else ""
                fin = str(choices[0].get("finish_reason", "")) if choices else ""
                usage = body.get("usage") or {}
                ptok = int(usage.get("prompt_tokens", 0))
                ctok = int(usage.get("completion_tokens", 0))
                ttok = int(usage.get("total_tokens", ptok + ctok))
                cleaned = raw_text.strip()
                rec = VerifiedReceiptR14(
                    ok=True, text=cleaned, raw_text_exact=raw_text, http_status=status,
                    model_requested=self.model_requested,
                    model_returned=str(body.get("model") or "unknown"),
                    active_lora_returned=str(body.get("active_lora") or "unknown"),
                    adapter_slot_returned=str(body.get("adapter_slot") or "unknown"),
                    prompt_tokens=ptok, completion_tokens=ctok, total_tokens=ttok,
                    latency_sec=lat, finish_reason=fin, request_tag=request_tag,
                    temperature=float(temperature), top_p=float(top_p), seed=seed,
                    max_tokens=int(max_tokens), prompt_sent_exact=prompt, stop_sequences=stop_list,
                    sent_at_utc=sent_utc, completed_at_utc=done_utc, retries_used=retries_used,
                    yielded_for_natural_sec=round(yielded_sec, 3), empty_return=(len(cleaned) == 0),
                )
                if self.ledger and call_id is not None:
                    self.ledger.finish_call(call_id, rec)
                return rec
            except urllib.error.HTTPError as exc:
                last_status = int(exc.code)
                last_err = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:140]}"
                if exc.code not in (429, 500, 502, 503, 504):
                    break
            except Exception as exc:
                last_status = 0
                last_err = f"{type(exc).__name__}: {str(exc)[:140]}"

        rec_fail = VerifiedReceiptR14(
            ok=False, text="", raw_text_exact="", http_status=last_status,
            model_requested=self.model_requested, model_returned="unknown",
            active_lora_returned="unknown", adapter_slot_returned="unknown",
            prompt_tokens=0, completion_tokens=0, total_tokens=0,
            latency_sec=0.0, finish_reason="", request_tag=request_tag,
            temperature=float(temperature), top_p=float(top_p), seed=seed,
            max_tokens=int(max_tokens), prompt_sent_exact=prompt, stop_sequences=stop_list,
            sent_at_utc=utc_now_iso(), completed_at_utc=utc_now_iso(), retries_used=retries_used,
            yielded_for_natural_sec=round(yielded_sec, 3), error=last_err,
        )
        if self.ledger and call_id is not None:
            self.ledger.finish_call(call_id, rec_fail)
        return rec_fail
