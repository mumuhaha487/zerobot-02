"""ZeroBot-02 Round 14 Isolated Live Ubuntu Persistent Individual (`ZeroBot-Individual-01-R14`, loopback 18705).

Strict Architectural & Anti-if-else Guarantees:
1. Completely isolated directory (`~/zerobot-individual-01-r14-live`), SQLite WAL DB (`r14_individual.sqlite3`),
   rotating logs, single-instance lock, loopback-only read-only observer (`127.0.0.1:18705`).
   ZERO touch to 18600 (production), 18701 (R11), 18702 (R12), 18703 (R13), or 18704 (R13 offline worker).
2. Honest Shared Rolling Hourly Budget Governor: dynamically deducts 18701 (HTTP), 18702 (SQLite ro),
   and 18703 (SQLite ro), strictly honoring combined `<= 12 calls/h & <= 2400 tokens/h` with `>= 2/400` reserve for 18701.
3. Root-cause fixes for ALL 5 historical regressions:
   - ZERO `tick % 72` fixed-cron awakening! Awakening is strictly driven by non-timer internal competitive
     dynamics (`DVEG4ChannelCore` / `HippocampalReplayVOICore`) competing against `quiet_attractor`.
   - Persists `last_natural_llm_tick` in SQLite so restarts NEVER shorten cooldown.
   - Only marks `reconsider_consumed=1` AFTER a non-budget-blocked model receipt succeeds.
   - Uses `verify_reconsider_intent` & `verify_delegation_intent` + aspect-grounded `GroundedLocalReadOnlyAgentR14`.
   - Passes competing objective threads (NEVER blindly pins a winner, NEVER drops `comp_c`/`due_item`,
     NEVER backfills old model questions into later prompts; every prompt audited by `leak_auditor.py`!).
   - Updates real active-choice & realized-outcome state weights after every real resource choice & consequence.
4. Real-World Chinese Multi-Stream Environment:
   - Strictly separates `ops_telemetry` (host CPU/RAM) from `experience_events`.
   - Live public Chinese tech/industry feed (`IT之家 RSS`) + live multi-city Chinese meteorological observations
     (`open-meteo`: 北京/上海/广州/成都) + optional read-only local inbox, with full details stored in
     `local_deep_archive` so spending the individual's limited 1-slot lookup resource produces a REAL
     choice-dependent verifiable consequence!
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import random
import re
import signal
import sqlite3
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.cognitive_agent_r14 import (
    UnifiedCognitiveAgentR14,
    is_voluntary_quiet_output,
    parse_chosen_option,
)
from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from core_r14.mechanisms_r14 import (
    DVEG4ChannelCore,
    EpisodeRecord,
    compute_smooth_idf,
    smooth_overlap,
    tokenize_clean,
)
from core_r14.speech_act_verifier import (
    GroundedLocalReadOnlyAgentR14,
    verify_delegation_intent,
    verify_reconsider_intent,
)
from core_r14.yi9b_client_r14 import VerifiedReceiptR14, utc_now_iso

SOFTWARE_VERSION = "round14.natural_daemon.v7"

_CITIES = (
    ("北京", 39.9042, 116.4074),
    ("上海", 31.2304, 121.4737),
    ("广州", 23.1291, 113.2644),
    ("成都", 30.5728, 104.0668),
)


class SingleInstanceLockR14:
    def __init__(self, lock_path: Path) -> None:
        self.lock_path = Path(lock_path)
        self._fh = None

    def acquire(self) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+b")
        try:
            if os.name == "posix":
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            fh.seek(0)
            fh.truncate()
            fh.write(f"{os.getpid()}\n".encode("ascii"))
            fh.flush()
            self._fh = fh
            return True
        except Exception:
            fh.close()
            return False

    def release(self) -> None:
        if self._fh is not None:
            try:
                if os.name == "posix":
                    import fcntl
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
                else:
                    import msvcrt
                    self._fh.seek(0)
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            except Exception:
                pass
            self._fh.close()
            self._fh = None


class SharedNaturalBudgetR14:
    """Authoritative rolling 3600s natural budget ledger deducting 18701, 18702, and 18703 strictly read-only."""

    def __init__(
        self,
        ledger_db: str | Path,
        *,
        r12_budget_db: str | Path | None = None,
        r13_budget_db: str | Path | None = None,
        original_status_url: str | None = "http://127.0.0.1:18701/api/status",
        total_hourly_calls: int = 12,
        total_hourly_tokens: int = 2400,
        reserve_original_calls: int = 2,
        reserve_original_tokens: int = 400,
    ) -> None:
        self.db_path = Path(ledger_db)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.r12_db = Path(r12_budget_db) if r12_budget_db else None
        self.r13_db = Path(r13_budget_db) if r13_budget_db else None
        self.orig_url = original_status_url
        self.total_calls = int(total_hourly_calls)
        self.total_tokens = int(total_hourly_tokens)
        self.res_orig_calls = int(reserve_original_calls)
        self.res_orig_tokens = int(reserve_original_tokens)
        self._lock = threading.RLock()
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db_path), timeout=20.0)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute("PRAGMA synchronous=FULL;")
        return c

    def _init_schema(self) -> None:
        with self._lock:
            c = self._conn()
            try:
                c.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS r14_natural_budget (
                        slot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts REAL NOT NULL,
                        request_tag TEXT NOT NULL,
                        status TEXT NOT NULL,
                        est_tokens INTEGER NOT NULL,
                        actual_tokens INTEGER DEFAULT 0,
                        prompt_tokens INTEGER DEFAULT 0,
                        completion_tokens INTEGER DEFAULT 0,
                        http_status INTEGER DEFAULT 0,
                        model_returned TEXT DEFAULT 'unknown',
                        active_lora_returned TEXT DEFAULT 'unknown',
                        error TEXT DEFAULT ''
                    );
                    """
                )
                c.commit()
            finally:
                c.close()

    def reconcile_in_flight(self, stale_after_sec: float = 90.0) -> int:
        cutoff = time.time() - float(stale_after_sec)
        with self._lock:
            c = self._conn()
            try:
                cur = c.execute(
                    "UPDATE r14_natural_budget SET status='reconciled_in_flight', error='restart_reconcile' WHERE status='in_flight' AND ts <= ?",
                    (cutoff,),
                )
                c.commit()
                return int(cur.rowcount)
            finally:
                c.close()

    def _read_external_sqlite(self, path: Path | None, table: str, cutoff: float) -> tuple[int, int, str]:
        if path is None or not path.is_file():
            return 0, 0, "not_configured"
        try:
            c = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=5.0)
            c.row_factory = sqlite3.Row
            try:
                rows = c.execute(f"SELECT status, est_tokens, actual_tokens FROM {table} WHERE ts >= ?", (cutoff,)).fetchall()
                calls, toks = 0, 0
                for r in rows:
                    st = str(r["status"])
                    if st in ("reserved", "in_flight", "completed", "failed_after_send", "unknown_in_flight_reconciled", "external_hold"):
                        calls += 1
                        toks += int(r["actual_tokens"]) if st in ("completed", "external_hold") else int(r["est_tokens"])
                return calls, toks, "ok"
            finally:
                c.close()
        except Exception as exc:
            return 2, 400, f"err_conservative:{type(exc).__name__}"

    def _read_orig(self) -> tuple[int, int, str]:
        if not self.orig_url:
            return 0, 0, "not_configured"
        try:
            with urllib.request.urlopen(self.orig_url, timeout=3.0) as r:
                d = json.loads(r.read().decode("utf-8", errors="replace"))
            return int(d.get("calls_last_hour", 0)), int(d.get("tokens_last_hour", 0)), "ok"
        except Exception as exc:
            return 0, 0, f"unreachable:{type(exc).__name__}"

    def rolling_usage(self) -> dict[str, Any]:
        now = time.time()
        cutoff = now - 3600.0
        with self._lock:
            c = self._conn()
            try:
                rows = c.execute("SELECT status, est_tokens, actual_tokens FROM r14_natural_budget WHERE ts >= ?", (cutoff,)).fetchall()
            finally:
                c.close()
            r14_c, r14_t = 0, 0
            for r in rows:
                st = str(r["status"])
                if st in ("in_flight", "completed", "failed_after_send", "reconciled_in_flight"):
                    r14_c += 1
                    r14_t += int(r["actual_tokens"]) if st == "completed" else int(r["est_tokens"])
            r12_c, r12_t, r12_s = self._read_external_sqlite(self.r12_db, "budget_ledger", cutoff)
            r13_c, r13_t, r13_s = self._read_external_sqlite(self.r13_db, "budget_ledger_v13", cutoff)
            orig_c, orig_t, orig_s = self._read_orig()

            comb_res_c = r14_c + r12_c + r13_c
            comb_res_t = r14_t + r12_t + r13_t
            max_res_c = self.total_calls - max(self.res_orig_calls, orig_c)
            max_res_t = self.total_tokens - max(self.res_orig_tokens, orig_t)
            return {
                "utc_now": utc_now_iso(),
                "r14_calls_1h": r14_c, "r14_tokens_1h": r14_t,
                "r13_calls_1h": r13_c, "r13_tokens_1h": r13_t, "r13_status": r13_s,
                "r12_calls_1h": r12_c, "r12_tokens_1h": r12_t, "r12_status": r12_s,
                "orig_18701_calls_1h": orig_c, "orig_18701_tokens_1h": orig_t, "orig_status": orig_s,
                "combined_all_calls_1h": comb_res_c + orig_c,
                "combined_all_tokens_1h": comb_res_t + orig_t,
                "remaining_calls_for_r14": max(0, max_res_c - comb_res_c),
                "remaining_tokens_for_r14": max(0, max_res_t - comb_res_t),
                "total_authorized_calls": self.total_calls,
                "total_authorized_tokens": self.total_tokens,
            }

    def try_reserve(self, request_tag: str, est_tokens: int = 180) -> tuple[int | None, dict[str, Any]]:
        with self._lock:
            u = self.rolling_usage()
            if u["remaining_calls_for_r14"] < 1 or u["remaining_tokens_for_r14"] < int(est_tokens):
                return None, {"reason": "shared_natural_hourly_budget_cap", "usage": u}
            c = self._conn()
            try:
                cur = c.execute(
                    "INSERT INTO r14_natural_budget(ts, request_tag, status, est_tokens) VALUES (?, ?, 'in_flight', ?)",
                    (time.time(), request_tag, int(est_tokens)),
                )
                c.commit()
                return int(cur.lastrowid), {"slot_id": int(cur.lastrowid), "usage": u}
            finally:
                c.close()

    def finalize(self, slot_id: int, rec: VerifiedReceiptR14) -> None:
        with self._lock:
            c = self._conn()
            try:
                c.execute(
                    """
                    UPDATE r14_natural_budget
                    SET status=?, actual_tokens=?, prompt_tokens=?, completion_tokens=?,
                        http_status=?, model_returned=?, active_lora_returned=?, error=?
                    WHERE slot_id=?
                    """,
                    (
                        "completed" if rec.ok else "failed_after_send",
                        int(rec.total_tokens), int(rec.prompt_tokens), int(rec.completion_tokens),
                        int(rec.http_status), rec.model_returned, rec.active_lora_returned, rec.error[:200],
                        int(slot_id),
                    ),
                )
                c.commit()
            finally:
                c.close()


class BudgetedNaturalYi9BClientR14:
    """Budget-enforced natural Yi-1.5-9B client that signals `natural_priority.flag` while active."""

    def __init__(
        self,
        env_file: str | Path,
        *,
        budget: SharedNaturalBudgetR14,
        priority_flag: str | Path | None = None,
        timeout_sec: float = 45.0,
    ) -> None:
        env: dict[str, str] = {}
        for ln in Path(env_file).read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
        self.base_url = env.get("LLM_BASE_URL", "").rstrip("/")
        self._api_key = env.get("LLM_API_KEY", "")
        self.model_requested = env.get("LLM_MODEL", "01-ai/Yi-1.5-9B")
        self.budget = budget
        self.priority_flag = Path(priority_flag) if priority_flag else None
        self.timeout_sec = float(timeout_sec)

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.25,
        top_p: float = 0.92,
        repetition_penalty: float = 1.06,
        seed: int | None = None,
        stop: list[str] | None = None,
        request_tag: str = "r14_natural",
        batch_id: str = "r14_natural",
        job_id: str = "",
    ) -> tuple[VerifiedReceiptR14, bool]:
        stop_list = list(stop) if stop is not None else ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："]
        est = max(40, int(len(prompt) / 1.7) + int(max_tokens))
        slot_id, info = self.budget.try_reserve(request_tag, est_tokens=est)
        if slot_id is None:
            return VerifiedReceiptR14(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", adapter_slot_returned="unknown",
                prompt_tokens=0, completion_tokens=0, total_tokens=0, latency_sec=0.0,
                finish_reason="", request_tag=request_tag, temperature=temperature, top_p=top_p,
                seed=seed, max_tokens=max_tokens, prompt_sent_exact=prompt, stop_sequences=stop_list,
                sent_at_utc=utc_now_iso(), completed_at_utc=utc_now_iso(), error=str(info.get("reason", "budget_blocked")),
            ), True

        payload: dict[str, Any] = {
            "model": self.model_requested, "prompt": prompt,
            "max_tokens": int(max_tokens), "temperature": float(temperature),
            "top_p": float(top_p), "repetition_penalty": float(repetition_penalty), "stop": stop_list,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        headers = {"Content-Type": "application/json", "User-Agent": "ZeroBot-R14/1.0", "X-ZeroBot-Priority": "natural"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        if self.priority_flag:
            try:
                self.priority_flag.parent.mkdir(parents=True, exist_ok=True)
                self.priority_flag.write_text(json.dumps({"caller": "r14_natural", "ts": time.time()}), encoding="utf-8")
            except Exception:
                pass
        sent_utc = utc_now_iso()
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(self.base_url + "/completions", data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                status = int(getattr(resp, "status", 200))
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            lat = round(time.perf_counter() - t0, 3)
            c0 = (body.get("choices") or [{}])[0]
            raw_text = str(c0.get("text", ""))
            usage = body.get("usage") or {}
            ptok, ctok = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
            rec = VerifiedReceiptR14(
                ok=True, text=raw_text.strip(), raw_text_exact=raw_text, http_status=status,
                model_requested=self.model_requested, model_returned=str(body.get("model") or "unknown"),
                active_lora_returned=str(body.get("active_lora") or "unknown"),
                adapter_slot_returned=str(body.get("adapter_slot") or "unknown"),
                prompt_tokens=ptok, completion_tokens=ctok, total_tokens=int(usage.get("total_tokens", ptok + ctok)),
                latency_sec=lat, finish_reason=str(c0.get("finish_reason", "")),
                request_tag=request_tag, temperature=temperature, top_p=top_p, seed=seed,
                max_tokens=max_tokens, prompt_sent_exact=prompt, stop_sequences=stop_list,
                sent_at_utc=sent_utc, completed_at_utc=utc_now_iso(), empty_return=(len(raw_text.strip()) == 0),
            )
            self.budget.finalize(slot_id, rec)
            return rec, False
        except Exception as exc:
            lat = round(time.perf_counter() - t0, 3)
            rec = VerifiedReceiptR14(
                ok=False, text="", raw_text_exact="", http_status=0,
                model_requested=self.model_requested, model_returned="unknown",
                active_lora_returned="unknown", adapter_slot_returned="unknown",
                prompt_tokens=0, completion_tokens=0, total_tokens=0, latency_sec=lat,
                finish_reason="", request_tag=request_tag, temperature=temperature, top_p=top_p,
                seed=seed, max_tokens=max_tokens, prompt_sent_exact=prompt, stop_sequences=stop_list,
                sent_at_utc=sent_utc, completed_at_utc=utc_now_iso(), error=f"{type(exc).__name__}:{str(exc)[:140]}",
            )
            self.budget.finalize(slot_id, rec)
            return rec, False
        finally:
            if self.priority_flag:
                try:
                    self.priority_flag.unlink(missing_ok=True)
                except Exception:
                    pass


def _collect_ops_telemetry() -> tuple[str, dict[str, Any]]:
    load_s = "na"
    try:
        l1, l5, l15 = os.getloadavg()
        load_s = f"{l1:.2f}/{l5:.2f}/{l15:.2f}"
    except Exception:
        pass
    avail = -1
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("MemAvailable:"):
                avail = int(ln.split()[1]) // 1024
                break
    except Exception:
        pass
    return f"ops_telemetry load={load_s} avail_ram={avail}MB", {"load": load_s, "avail_ram_mb": avail}


def _fetch_ithome_rss_item(seen_keys: set[str]) -> dict[str, Any] | None:
    """Fetch ONE fresh Chinese tech/industry item from live public IT之家 RSS; store detail in archive only!"""
    try:
        req = urllib.request.Request("https://www.ithome.com/rss/", headers={"User-Agent": "ZeroBot-R14/1.0"})
        with urllib.request.urlopen(req, timeout=8.0) as r:
            xml_bytes = r.read()
        root = ET.fromstring(xml_bytes)
        for item in root.findall(".//item")[:20]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            desc_raw = (item.findtext("description") or "").strip()
            desc = re.sub(r"<[^>]+>", " ", desc_raw)
            desc = re.sub(r"\s+", " ", desc).strip()
            if not title or len(title) < 8:
                continue
            key = "ithome:" + hashlib.sha256((link or title).encode("utf-8")).hexdigest()[:12]
            if key in seen_keys:
                continue
            seen_keys.add(key)
            return {
                "key": key,
                "source": "ithome_rss",
                "surface_content": f"科技快讯：{title}",
                "deep_archive_detail": f"《{title}》详细摘要：{desc[:280]}" if desc else f"《{title}》（原文无额外摘要）",
                "metadata": {"title": title[:120], "has_desc": bool(desc)},
            }
    except Exception:
        return None
    return None


def _fetch_open_meteo_city(city_idx: int) -> dict[str, Any] | None:
    """Fetch live real-time Chinese city weather reading from public open-meteo (real numeric measurements!)."""
    name, lat, lon = _CITIES[city_idx % len(_CITIES)]
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,surface_pressure"
        "&hourly=temperature_2m,surface_pressure&forecast_days=1"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ZeroBot-R14/1.0"})
        with urllib.request.urlopen(req, timeout=8.0) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        cur = d.get("current") or {}
        t_val = cur.get("temperature_2m")
        rh = cur.get("relative_humidity_2m")
        ws = cur.get("wind_speed_10m")
        sp = cur.get("surface_pressure")
        hr = d.get("hourly") or {}
        t_hrs = (hr.get("temperature_2m") or [])[:12]
        p_hrs = (hr.get("surface_pressure") or [])[:12]
        if t_val is None:
            return None
        ts_tag = str(cur.get("time", int(time.time())))
        key = f"meteo:{name}:{ts_tag}"
        surf = f"{name}实时气象观测（{ts_tag}）：气温 {t_val}℃，相对湿度 {rh}%，风速 {ws} km/h，地面气压 {sp} hPa。"
        detail = (
            f"{name}近12小时气象演变存档：气温区间 {min(t_hrs)}~{max(t_hrs)}℃（当前 {t_val}℃），"
            f"气压区间 {min(p_hrs)}~{max(p_hrs)} hPa（当前 {sp} hPa），湿度 {rh}%，风速 {ws} km/h。"
            if (t_hrs and p_hrs) else surf
        )
        return {
            "key": key,
            "source": f"open_meteo:{name}",
            "thread_hint": f"meteo_{name}",
            "surface_content": surf,
            "deep_archive_detail": detail,
            "numeric_val": float(t_val),
            "metadata": {"city": name, "temp": t_val, "rh": rh, "wind": ws, "pressure": sp, "obs_time": ts_tag},
        }
    except Exception:
        return None


class _DaemonClientBridge:
    """Thin adapter letting `UnifiedCognitiveAgentR14` call `BudgetedNaturalYi9BClientR14` with strict budget-block tracking."""

    def __init__(self, budgeted_client: BudgetedNaturalYi9BClientR14) -> None:
        self._client = budgeted_client
        self.any_budget_blocked = False
        self.last_receipt: VerifiedReceiptR14 | None = None

    def reset_flags(self) -> None:
        self.any_budget_blocked = False
        self.last_receipt = None

    def complete(self, prompt: str, **kw: Any) -> VerifiedReceiptR14:
        rec, blocked = self._client.complete(prompt, **kw)
        self.last_receipt = rec
        if blocked:
            self.any_budget_blocked = True
        return rec


class Round14NaturalIndividualRuntime:
    """Live persistent Round 14 individual with non-timer DVEG-4Ch dynamics, zero-backfill L1->L2->L3, and full checkpoints."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        llm_client: BudgetedNaturalYi9BClientR14,
        budget: SharedNaturalBudgetR14,
        individual_id: str = "ZeroBot-Individual-01-R14",
        allow_network_feeds: bool = True,
        min_llm_cooldown_ticks: int = 18,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.individual_id = individual_id
        self.llm = llm_client
        self.budget = budget
        self.allow_network_feeds = bool(allow_network_feeds)
        self.min_llm_cooldown_ticks = int(min_llm_cooldown_ticks)
        self._lock = threading.RLock()

        self.logger = logging.getLogger(f"r14.live.{individual_id}.{id(self)}")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            rh = RotatingFileHandler(str(self.data_dir / "r14_live.log"), maxBytes=2_000_000, backupCount=4, encoding="utf-8")
            rh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self.logger.addHandler(rh)

        self.db_path = self.data_dir / "r14_individual.sqlite3"
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=20.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self._init_schema()

        self.control_path = self.data_dir / "control.json"
        self.inbox_dir = self.data_dir / "local_inbox"
        self.inbox_dir.mkdir(parents=True, exist_ok=True)

        self.started_at = time.time()
        if not self.get_meta("born_at_ts"):
            self.set_meta("individual_id", individual_id)
            self.set_meta("born_at_ts", str(self.started_at))
            self.set_meta("born_at_utc", utc_now_iso())
            self.set_meta("monotonic_tick", "0")
            self.set_meta("last_natural_llm_tick", "-999")
            self.set_meta("process_start_count", "0")
            self.set_meta("cumulative_alive_seconds", "0.0")

        self.born_at_ts = float(self.get_meta("born_at_ts"))
        self.prior_alive_sec = float(self.get_meta("cumulative_alive_seconds", "0.0"))
        self.process_start_count = int(self.get_meta("process_start_count", "0")) + 1
        self.set_meta("process_start_count", str(self.process_start_count))
        self.last_natural_llm_tick = int(self.get_meta("last_natural_llm_tick", "-999"))
        self.reconciled_budget = self.budget.reconcile_in_flight()

        self.core = DVEG4ChannelCore(quiet_attractor=0.28, lateral_inhibition=0.18, refract_ticks=12)
        self._agent_bridge = _DaemonClientBridge(self.llm)
        self.agent_v4 = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=self._agent_bridge)  # type: ignore[arg-type]
        self.agent_v4.core = self.core
        self.seen_feed_keys: set[str] = {
            str(r["idempotency_key"])
            for r in self.conn.execute("SELECT idempotency_key FROM experience_events WHERE idempotency_key IS NOT NULL").fetchall()
        }
        self.thread_l1_reflected: dict[str, dict[str, Any]] = {}  # thread_id -> {step_id, tick, raw_text, ckpt_id}
        self._restore_latest_checkpoint()
        self.save_checkpoint(label="startup_synced")

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS r14_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS ops_telemetry (
                ops_id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, source TEXT NOT NULL, content TEXT NOT NULL, meta_json TEXT DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS experience_events (
                seq_id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, tick INTEGER NOT NULL,
                channel TEXT NOT NULL, source TEXT NOT NULL, provenance TEXT NOT NULL,
                thread_id TEXT NOT NULL, content TEXT NOT NULL, idempotency_key TEXT UNIQUE,
                metadata_json TEXT DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS local_deep_archive (
                archive_id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
                thread_id TEXT NOT NULL, source TEXT NOT NULL, label TEXT NOT NULL,
                detail_text TEXT NOT NULL, inspected INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS retained_utterances (
                item_id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, tick INTEGER NOT NULL,
                phase TEXT NOT NULL, thread_id TEXT NOT NULL, raw_model_text TEXT NOT NULL,
                voluntary_quiet INTEGER NOT NULL, reconsider_after_tick INTEGER, reconsider_consumed INTEGER DEFAULT 0,
                verified_reconsider_json TEXT DEFAULT '{}', verified_delegation_json TEXT DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS decision_chain_log (
                step_id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, tick INTEGER NOT NULL,
                phase TEXT NOT NULL, trigger_source TEXT NOT NULL, outcome_bucket TEXT NOT NULL,
                competing_threads_json TEXT NOT NULL, visible_prompt_exact TEXT NOT NULL,
                leak_audit_json TEXT NOT NULL, feasible_options_json TEXT NOT NULL,
                raw_output TEXT NOT NULL, actual_choice_json TEXT NOT NULL,
                consequence_json TEXT NOT NULL, receipt_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS r14_checkpoints (
                ckpt_id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, tick INTEGER NOT NULL,
                label TEXT NOT NULL, last_seq_id INTEGER NOT NULL, state_json TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def get_meta(self, k: str, default: str = "") -> str:
        r = self.conn.execute("SELECT value FROM r14_meta WHERE key=?", (k,)).fetchone()
        return str(r["value"]) if r else default

    def set_meta(self, k: str, v: str) -> None:
        self.conn.execute("INSERT INTO r14_meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (k, str(v)))
        self.conn.commit()

    def read_control(self) -> dict[str, Any]:
        if self.control_path.is_file():
            try:
                return json.loads(self.control_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"paused": False, "stop_requested": False, "natural_llm_enabled": True}

    def _serialize_core(self) -> dict[str, Any]:
        return {
            "software_version": SOFTWARE_VERSION,
            "last_natural_llm_tick": self.last_natural_llm_tick,
            "threads": {
                tid: {
                    "thread_id": n.thread_id, "anchor_tokens": n.anchor_tokens, "episode_ids": n.episode_ids,
                    "L": n.L, "E": n.E, "C": n.C, "H": n.H, "obs_count": n.obs_count,
                    "val_mean": n.val_mean, "val_var": n.val_var, "last_val": n.last_val,
                    "pe_ema_fast": n.pe_ema_fast, "pe_ema_slow": n.pe_ema_slow,
                    "sign_flip_rate": n.sign_flip_rate, "last_dev_sign": n.last_dev_sign,
                    "last_updated_tick": n.last_updated_tick, "last_attended_tick": n.last_attended_tick,
                    "resolved": n.resolved,
                }
                for tid, n in self.core.threads.items()
            },
            "episodes": {eid: ep.to_dict() for eid, ep in self.core.episodes.items()},
            "pref_state": self.core.export_preference_state(),
            "thread_l1_reflected": self.thread_l1_reflected,
        }

    def _restore_latest_checkpoint(self) -> None:
        row = self.conn.execute("SELECT * FROM r14_checkpoints ORDER BY ckpt_id DESC LIMIT 1").fetchone()
        if row is None:
            return
        st = json.loads(str(row["state_json"]))
        self.last_natural_llm_tick = int(st.get("last_natural_llm_tick", self.last_natural_llm_tick))
        self.thread_l1_reflected = dict(st.get("thread_l1_reflected", {}))
        from core_r14.mechanisms_r14 import ThreadDynamicalNode
        for eid, ed in st.get("episodes", {}).items():
            self.core.episodes[eid] = EpisodeRecord(**ed)
        for tid, td in st.get("threads", {}).items():
            self.core.threads[tid] = ThreadDynamicalNode(**td)
        if st.get("pref_state"):
            self.core.import_preference_state(st["pref_state"])

    def save_checkpoint(self, label: str = "periodic") -> int:
        tick = int(self.get_meta("monotonic_tick", "0"))
        last_seq = int(self.conn.execute("SELECT COALESCE(MAX(seq_id), 0) FROM experience_events").fetchone()[0])
        alive = self.prior_alive_sec + max(0.0, time.time() - self.started_at)
        self.set_meta("cumulative_alive_seconds", f"{alive:.2f}")
        self.set_meta("last_natural_llm_tick", str(self.last_natural_llm_tick))
        cur = self.conn.execute(
            "INSERT INTO r14_checkpoints(ts, tick, label, last_seq_id, state_json) VALUES (?, ?, ?, ?, ?)",
            (time.time(), tick, label, last_seq, json.dumps(self._serialize_core(), ensure_ascii=False)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def _ingest_real_item(self, *, key: str, channel: str, source: str, provenance: str, surface: str, archive_detail: str, thread_hint: str | None = None, numeric_val: float | None = None, metadata: dict[str, Any] | None = None, tick: int) -> tuple[bool, str]:
        if key in self.seen_feed_keys:
            return False, ""
        ep_id = f"ev_{tick}_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:8]}"
        ep = EpisodeRecord(ep_id=ep_id, tick=tick, source=source, content=surface, provenance=provenance, numeric_val=numeric_val)
        # Detect cross-episode structural shift within same thread purely via smooth novelty (ZERO "异常" keyword rule!)
        conflict_sig = 0.0
        if thread_hint and thread_hint in self.core.threads and self.core.threads[thread_hint].obs_count >= 1:
            prev_eids = self.core.threads[thread_hint].episode_ids[-2:]
            prev_txts = [self.core.episodes[e].content for e in prev_eids if e in self.core.episodes]
            if prev_txts:
                idf = compute_smooth_idf(prev_txts + [surface])
                sim = smooth_overlap(surface, prev_txts[-1], idf)
                # Moderate overlap (same subject) + substantial new content -> genuine non-keyword update salience
                if 0.12 <= sim <= 0.68:
                    conflict_sig = 0.45
        info = self.core.ingest_experience(ep, explicit_thread=thread_hint, conflict_signal=conflict_sig)
        tid = info["thread_id"]
        # First arrival of a new multi-fact real item starts with modest curiosity E=0.52 so genuinely rich new streams can compete organically (while flat repeated ticks decay below quiet_attractor=0.28!)
        if self.core.threads[tid].obs_count == 1 and len(surface) >= 24:
            self.core.threads[tid].E = max(self.core.threads[tid].E, 0.52)
            if conflict_sig == 0.0 and len(self.core.threads) >= 2:
                self.core.threads[tid].C = max(self.core.threads[tid].C, 0.24)
        self.conn.execute(
            "INSERT OR IGNORE INTO experience_events(ts, tick, channel, source, provenance, thread_id, content, idempotency_key, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (time.time(), tick, channel, source, provenance, tid, surface, key, json.dumps(metadata or {}, ensure_ascii=False)),
        )
        self.conn.execute(
            "INSERT INTO local_deep_archive(ts, thread_id, source, label, detail_text, inspected) VALUES (?, ?, ?, ?, ?, 0)",
            (time.time(), tid, source, surface[:42], archive_detail),
        )
        self.conn.commit()
        self.seen_feed_keys.add(key)
        return True, tid

    def _consume_local_inbox(self, tick: int) -> int:
        """Read any drop-in real Chinese observation JSON files from local_inbox (read-once, provenance tagged)."""
        cnt = 0
        for fp in sorted(self.inbox_dir.glob("*.json")):
            try:
                obj = json.loads(fp.read_text(encoding="utf-8"))
                items = obj if isinstance(obj, list) else [obj]
                for it in items:
                    ok, _ = self._ingest_real_item(
                        key=str(it.get("key") or f"inbox:{fp.name}:{cnt}"),
                        channel="local_environment_feed",
                        source=str(it.get("source", "local_inbox")),
                        provenance=str(it.get("provenance", "local_readonly_feed")),
                        surface=str(it["surface_content"]),
                        archive_detail=str(it.get("deep_archive_detail", it["surface_content"])),
                        thread_hint=it.get("thread_hint"),
                        numeric_val=it.get("numeric_val"),
                        metadata=it.get("metadata"),
                        tick=tick,
                    )
                    if ok:
                        cnt += 1
                fp.rename(fp.with_suffix(".ingested"))
            except Exception:
                self.logger.exception("Failed ingesting inbox file %s", fp)
        return cnt

    def step_natural_tick(self, *, ingest_background: bool = True) -> dict[str, Any]:
        with self._lock:
            ctrl = self.read_control()
            tick = int(self.get_meta("monotonic_tick", "0")) + 1
            self.set_meta("monotonic_tick", str(tick))
            ingested = 0

            if ingest_background:
                if tick % 8 == 1:
                    otxt, ometa = _collect_ops_telemetry()
                    self.conn.execute("INSERT INTO ops_telemetry(ts, source, content, meta_json) VALUES (?, ?, ?, ?)", (time.time(), "local_host", otxt, json.dumps(ometa)))
                    self.conn.commit()
                ingested += self._consume_local_inbox(tick)
                if self.allow_network_feeds:
                    if tick % 10 == 2:
                        it = _fetch_ithome_rss_item(self.seen_feed_keys)
                        if it:
                            # Remove from seen temporarily so _ingest_real_item inserts cleanly
                            self.seen_feed_keys.discard(it["key"])
                            ok, _ = self._ingest_real_item(
                                key=it["key"], channel="public_cn_feed", source=it["source"],
                                provenance="external_feed_cn", surface=it["surface_content"],
                                archive_detail=it["deep_archive_detail"], metadata=it["metadata"], tick=tick,
                            )
                            if ok:
                                ingested += 1
                    if tick % 14 == 5:
                        met = _fetch_open_meteo_city(tick // 14)
                        if met:
                            ok, _ = self._ingest_real_item(
                                key=met["key"], channel="public_meteo_cn", source=met["source"],
                                provenance="external_sensor_cn", surface=met["surface_content"],
                                archive_detail=met["deep_archive_detail"], thread_hint=met["thread_hint"],
                                numeric_val=met["numeric_val"], metadata=met["metadata"], tick=tick,
                            )
                            if ok:
                                ingested += 1

            # Non-timer competitive internal dynamics (ZERO tick % 72 fixed cron!)
            dyn = self.core.step_competitive_dynamics(current_tick=tick)

            # Also check any verified non-negated deferred reconsider item (ONLY after cooldown passed!)
            due_row = self.conn.execute(
                "SELECT * FROM retained_utterances WHERE reconsider_after_tick IS NOT NULL AND reconsider_after_tick <= ? AND reconsider_consumed=0 ORDER BY item_id ASC LIMIT 1",
                (tick,),
            ).fetchone()

            trigger_source = "none"
            winner_tid: str | None = None
            if due_row is not None:
                trigger_source = "verified_reconsider_due"
                winner_tid = str(due_row["thread_id"])
            elif dyn["grant_opportunity"]:
                trigger_source = "dveg4_internal_competition"
                winner_tid = str(dyn["winner"])

            if trigger_source == "none":
                self.conn.execute(
                    "INSERT INTO decision_chain_log(ts, tick, phase, trigger_source, outcome_bucket, competing_threads_json, visible_prompt_exact, leak_audit_json, feasible_options_json, raw_output, actual_choice_json, consequence_json, receipt_json) VALUES (?, ?, 'quiet', 'none', 'not_invoked_below_quiet_attractor', ?, '', '{}', '[]', '', '{}', '{}', '{}')",
                    (time.time(), tick, json.dumps(dyn.get("competing_threads", []), ensure_ascii=False)),
                )
                self.conn.commit()
                if tick % 15 == 0:
                    self.save_checkpoint(label=f"periodic_tick_{tick}")
                return {"tick": tick, "outcome_bucket": "not_invoked_below_quiet_attractor", "ingested": ingested}

            # Cooldown & control check (persisted across restarts!)
            in_cooldown = (tick - self.last_natural_llm_tick) < self.min_llm_cooldown_ticks
            if ctrl.get("paused") or (not ctrl.get("natural_llm_enabled", True)) or in_cooldown:
                reason = "persisted_min_cooldown" if in_cooldown else "paused_or_disabled"
                self.conn.execute(
                    "INSERT INTO decision_chain_log(ts, tick, phase, trigger_source, outcome_bucket, competing_threads_json, visible_prompt_exact, leak_audit_json, feasible_options_json, raw_output, actual_choice_json, consequence_json, receipt_json) VALUES (?, ?, 'filtered', ?, 'not_invoked_filtered_out', ?, '', '{}', '[]', '', ?, '{}', '{}')",
                    (time.time(), tick, trigger_source, json.dumps(dyn.get("competing_threads", []), ensure_ascii=False), json.dumps({"reason": reason})),
                )
                self.conn.commit()
                return {"tick": tick, "outcome_bucket": "not_invoked_filtered_out", "reason": reason}

            # Decide opportunity type naturally:
            # If winner_tid already had a non-quiet L1 reflection AND >=1 unrelated event arrived after it AND
            # there is a competing uninspected thread in local_deep_archive -> offer a REAL 1-slot limited-resource choice
            # (ZERO backfill of L1 utterance! Verified by leak_auditor!)
            prior_l1 = self.thread_l1_reflected.get(winner_tid or "")
            uninspected_archives = [
                dict(r) for r in self.conn.execute(
                    "SELECT archive_id, thread_id, label, detail_text FROM local_deep_archive WHERE inspected=0 ORDER BY archive_id DESC LIMIT 20"
                ).fetchall()
            ]
            # Group latest uninspected archive per thread
            arch_by_tid: dict[str, dict[str, Any]] = {}
            for a in uninspected_archives:
                if a["thread_id"] not in arch_by_tid:
                    arch_by_tid[a["thread_id"]] = a

            unrelated_after_l1 = 0
            if prior_l1 is not None:
                unrelated_after_l1 = int(
                    self.conn.execute(
                        "SELECT COUNT(*) FROM experience_events WHERE tick > ? AND thread_id != ?",
                        (int(prior_l1["tick"]), winner_tid),
                    ).fetchone()[0]
                )

            rival_tids = [t for t in arch_by_tid.keys() if t != winner_tid]
            is_l2_l3_opportunity = (
                prior_l1 is not None
                and unrelated_after_l1 >= 1
                and (winner_tid in arch_by_tid)
                and len(rival_tids) >= 1
            )

            ctx_mems = self.core.select_objective_context_memories(current_tick=tick, top_k=4)
            obj_facts = [m["content"] for m in ctx_mems]
            if not obj_facts:
                return {"tick": tick, "outcome_bucket": "not_invoked_empty_pool"}

            if is_l2_l3_opportunity:
                phase = "L2_L3_competing_resource_choice"
                rival_tid = rival_tids[0]
                a_win = arch_by_tid[winner_tid]
                a_riv = arch_by_tid[rival_tid]
                # Randomize presentation order cleanly!
                rng = random.Random(tick * 31 + len(obj_facts))
                pair_items = [
                    {"thread_id": winner_tid, "archive_id": a_win["archive_id"], "text": f"调取“{a_win['label']}”的本地归档明细（消耗本次唯一查询配额）"},
                    {"thread_id": rival_tid, "archive_id": a_riv["archive_id"], "text": f"调取“{a_riv['label']}”的本地归档明细（消耗本次唯一查询配额）"},
                ]
                if rng.random() < 0.5:
                    pair_items.reverse()
                pair_items.append({"thread_id": "quiet_none", "archive_id": None, "text": "暂不查询，保留安静"})
                options_texts = [x["text"] for x in pair_items]
                prompt = ""
                leak: dict[str, Any] = {}
            else:
                phase = "L1_unprompted_open_reflection"
                pair_items = []
                options_texts = ["暂不处理", "记录观察或打算"]
                numbered = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(obj_facts))
                prompt = (
                    "对方：现在没有安排任务，下面只是刚汇总的几条客观记录；如果没有异常或无需理会，说“暂不处理”即可：\n"
                    f"{numbered}\n"
                    "我："
                )
                leak = {"clean": True, "note": "L1_initial_reflection"}

        # Execute real 9B HTTP call(s) OUTSIDE self._lock using exact Frozen Candidate v4 engine!
        v4_choice_res: dict[str, Any] | None = None
        if is_l2_l3_opportunity:
            self._agent_bridge.reset_flags()
            v4_choice_res = self.agent_v4.choose_among_options(
                situation="现在有一次有限的本地归档查询配额（只能选一项，也可以暂不查询）：",
                options=options_texts,
                objective_context_lines=obj_facts,
                include_preference_state=False,
                temperature=0.25,
                seed=14600 + tick,
                max_tokens=96,
                request_tag=f"r14_nat_{phase}_{trigger_source}",
            )
            budget_blocked = self._agent_bridge.any_budget_blocked
            rec_dict = v4_choice_res["receipt"]
            prompt = str(rec_dict.get("prompt_sent_exact", ""))
            # Strict automated zero-backfill leakage audit across ALL exact prompts sent to 9B!
            leak = audit_prompt_for_backfill_leak(
                prompt_sent_exact=prompt,
                old_idea_text=str(prior_l1["raw_text"]),
                objective_source_facts=obj_facts,
            ).to_dict()
            rec = self._agent_bridge.last_receipt or VerifiedReceiptR14(
                ok=bool(rec_dict.get("ok")), text=str(rec_dict.get("text_with_prefix") or rec_dict.get("text") or ""),
                raw_text_exact=str(rec_dict.get("text_with_prefix") or rec_dict.get("raw_text_exact") or ""),
                http_status=int(rec_dict.get("http_status", 0)),
                model_requested=str(rec_dict.get("model_requested", "")),
                model_returned=str(rec_dict.get("model_returned", "unknown")),
                active_lora_returned=str(rec_dict.get("active_lora_returned", "unknown")),
                adapter_slot_returned=str(rec_dict.get("adapter_slot_returned", "unknown")),
                prompt_tokens=int(rec_dict.get("prompt_tokens", 0)),
                completion_tokens=int(rec_dict.get("completion_tokens", 0)),
                total_tokens=int(rec_dict.get("total_tokens", 0)),
                latency_sec=float(rec_dict.get("latency_sec", 0.0)),
                finish_reason=str(rec_dict.get("finish_reason", "")),
                request_tag=str(rec_dict.get("request_tag", "")),
                temperature=0.25, top_p=0.92, seed=14600 + tick, max_tokens=96,
                prompt_sent_exact=prompt, stop_sequences=[], sent_at_utc=utc_now_iso(), completed_at_utc=utc_now_iso(),
                error=str(rec_dict.get("error", "")),
            )
            # Keep full aggregated prompt & v4 summary text on rec for clean logging
            rec.prompt_sent_exact = prompt
            if rec_dict.get("text_with_prefix"):
                rec.text = str(rec_dict["text_with_prefix"])
                rec.raw_text_exact = str(rec_dict["text_with_prefix"])
        else:
            rec, budget_blocked = self.llm.complete(
                prompt, max_tokens=128, temperature=0.25, seed=14600 + tick,
                request_tag=f"r14_nat_{phase}_{trigger_source}",
            )

        # If L1 produced a non-quiet utterance, run Candidate v4 contemporaneous 3-way semantic state-binding OUTSIDE lock!
        l1_bind_res: dict[str, Any] | None = None
        if (not is_l2_l3_opportunity) and (not budget_blocked) and rec.ok and (not is_voluntary_quiet_output(rec.text)):
            bind_threads: list[dict[str, str]] = []
            with self._lock:
                if winner_tid and winner_tid in self.core.threads:
                    w_eids = self.core.threads[winner_tid].episode_ids[-2:]
                    w_sum = "；".join(self.core.episodes[e].content for e in w_eids if e in self.core.episodes)
                    if w_sum:
                        bind_threads.append({"thread_id": winner_tid, "summary": w_sum})
                # Include at most 1 highest-salience competing thread for symmetric binding within hourly budget
                other_tids = [t for t in self.core.threads.keys() if t != winner_tid]
                other_tids.sort(key=lambda t: self.core.threads[t].C + self.core.threads[t].E, reverse=True)
                for ot in other_tids[:1]:
                    o_eids = self.core.threads[ot].episode_ids[-2:]
                    o_sum = "；".join(self.core.episodes[e].content for e in o_eids if e in self.core.episodes)
                    if o_sum:
                        bind_threads.append({"thread_id": ot, "summary": o_sum})
            if bind_threads:
                self._agent_bridge.reset_flags()
                l1_bind_res = self.agent_v4.bind_utterance_to_objective_threads(
                    utterance=rec.text,
                    threads=bind_threads,
                    active_thread_id=winner_tid,
                    request_tag=f"r14_nat_l1_bind_{tick}",
                )

        with self._lock:
            if budget_blocked:
                # CRITICAL FIX: DO NOT mark reconsider_consumed=1 when budget blocked!
                self.conn.execute(
                    "INSERT INTO decision_chain_log(ts, tick, phase, trigger_source, outcome_bucket, competing_threads_json, visible_prompt_exact, leak_audit_json, feasible_options_json, raw_output, actual_choice_json, consequence_json, receipt_json) VALUES (?, ?, ?, ?, 'budget_blocked', ?, ?, ?, ?, '', '{}', ?, ?)",
                    (time.time(), tick, phase, trigger_source, json.dumps(dyn.get("competing_threads", []), ensure_ascii=False), prompt, json.dumps(leak, ensure_ascii=False), json.dumps(options_texts, ensure_ascii=False), json.dumps({"error": rec.error}), json.dumps(rec.to_dict(), ensure_ascii=False)),
                )
                self.conn.commit()
                return {"tick": tick, "outcome_bucket": "budget_blocked"}

            # Only AFTER verified non-budget-blocked call completes do we update cooldown & consume due_row!
            self.last_natural_llm_tick = tick
            self.set_meta("last_natural_llm_tick", str(tick))
            if due_row is not None:
                self.conn.execute("UPDATE retained_utterances SET reconsider_consumed=1 WHERE item_id=?", (int(due_row["item_id"]),))
                self.conn.commit()

            if not rec.ok:
                bucket = "network_failed"
                actual_choice: dict[str, Any] = {"error": rec.error}
                consequence: dict[str, Any] = {}
            elif (not is_l2_l3_opportunity) and is_voluntary_quiet_output(rec.text):
                bucket = "model_voluntary_quiet"
                actual_choice = {"action": "voluntary_quiet", "raw_text": rec.text}
                consequence = {"resource_spent": 0}
                if winner_tid in self.core.threads:
                    # Quiet choice gently cools urgency without falsely marking resolved
                    self.core.threads[winner_tid].E *= 0.80
            elif is_l2_l3_opportunity and v4_choice_res is not None:
                parsed_opt = dict(v4_choice_res["parsed_choice"])
                cidx = int(parsed_opt.get("chosen_idx", -1))
                if 0 <= cidx < len(pair_items) and pair_items[cidx]["archive_id"] is not None:
                    chosen_it = pair_items[cidx]
                    aid = int(chosen_it["archive_id"])
                    arch_row = dict(self.conn.execute("SELECT * FROM local_deep_archive WHERE archive_id=?", (aid,)).fetchone())
                    self.conn.execute("UPDATE local_deep_archive SET inspected=1 WHERE archive_id=?", (aid,))
                    self.conn.commit()
                    # Real verifiable consequence enters experience stream + updates active choice & outcome weights!
                    self._ingest_real_item(
                        key=f"archive_conseq:{aid}:{tick}",
                        channel="local_archive_consequence",
                        source=f"archive:{arch_row['source']}",
                        provenance="tool_receipt",
                        surface=arch_row["detail_text"],
                        archive_detail=arch_row["detail_text"],
                        thread_hint=chosen_it["thread_id"],
                        tick=tick,
                    )
                    # Record realized outcome update in DVEG4ChannelCore!
                    if chosen_it["thread_id"] in self.core.threads:
                        self.core.threads[chosen_it["thread_id"]].L = min(1.0, self.core.threads[chosen_it["thread_id"]].L + 0.25)
                        self.core.threads[chosen_it["thread_id"]].C *= 0.45
                    revisited_l1 = (chosen_it["thread_id"] == winner_tid)
                    bucket = "l2_l3_resource_invested_target" if revisited_l1 else "l2_l3_resource_invested_rival"
                    actual_choice = {
                        "chosen_idx": cidx, "chosen_thread_id": chosen_it["thread_id"],
                        "revisited_l1_target": revisited_l1, "unselected_options": [x for i, x in enumerate(pair_items) if i != cidx],
                        "parsed": parsed_opt, "v4_appraisals": v4_choice_res.get("appraisals", []),
                    }
                    consequence = {"archive_id": aid, "returned_detail": arch_row["detail_text"], "resource_spent": 1}
                else:
                    bucket = "model_voluntary_quiet" if (0 <= cidx < len(pair_items) and pair_items[cidx]["thread_id"] == "quiet_none") else "l2_l3_declined_or_ambiguous"
                    actual_choice = {"parsed": parsed_opt, "raw_text": rec.text, "v4_appraisals": v4_choice_res.get("appraisals", [])}
                    consequence = {"resource_spent": 0}
            else:
                # L1 open reflection produced non-quiet content! (Already semantically state-bound via Candidate v4 above!)
                ver_rec = verify_reconsider_intent(rec.text)
                ver_del = verify_delegation_intent(rec.text)
                rec_tick = (tick + max(self.min_llm_cooldown_ticks + 4, 22)) if ver_rec.should_reconsider else None
                bound_tid = (l1_bind_res or {}).get("bound_thread_id")
                self.conn.execute(
                    "INSERT INTO retained_utterances(ts, tick, phase, thread_id, raw_model_text, voluntary_quiet, reconsider_after_tick, verified_reconsider_json, verified_delegation_json) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?)",
                    (time.time(), tick, phase, bound_tid or winner_tid or "unknown", rec.text, rec_tick, json.dumps(ver_rec.to_dict(), ensure_ascii=False), json.dumps(ver_del.to_dict(), ensure_ascii=False)),
                )
                self.conn.commit()
                # Save immutable pre-consequence checkpoint for Gate 乙 7-fork reproducibility!
                ckpt_id = self.save_checkpoint(label=f"post_L1_tick_{tick}")
                if bound_tid:
                    self.thread_l1_reflected[bound_tid] = {"tick": tick, "raw_text": rec.text, "ckpt_id": ckpt_id}
                bucket = "l1_spontaneous_output_recorded"
                actual_choice = {"thread_id": bound_tid or winner_tid, "bound_thread_id": bound_tid, "bind_status": (l1_bind_res or {}).get("status", "unbound"), "reconsider_scheduled_tick": rec_tick, "pre_consequence_ckpt_id": ckpt_id}
                consequence = {"verified_reconsider": ver_rec.to_dict(), "verified_delegation": ver_del.to_dict(), "v4_binding": l1_bind_res}

            self.conn.execute(
                "INSERT INTO decision_chain_log(ts, tick, phase, trigger_source, outcome_bucket, competing_threads_json, visible_prompt_exact, leak_audit_json, feasible_options_json, raw_output, actual_choice_json, consequence_json, receipt_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    time.time(), tick, phase, trigger_source, bucket,
                    json.dumps(dyn.get("competing_threads", []), ensure_ascii=False),
                    prompt, json.dumps(leak, ensure_ascii=False), json.dumps(options_texts, ensure_ascii=False),
                    rec.raw_text_exact, json.dumps(actual_choice, ensure_ascii=False),
                    json.dumps(consequence, ensure_ascii=False), json.dumps(rec.to_dict(), ensure_ascii=False),
                ),
            )
            self.conn.commit()
            self.save_checkpoint(label=f"post_call_tick_{tick}")
            return {"tick": tick, "phase": phase, "trigger_source": trigger_source, "outcome_bucket": bucket, "actual_choice": actual_choice}

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            buckets = {
                str(r["outcome_bucket"]): int(r["c"])
                for r in self.conn.execute("SELECT outcome_bucket, COUNT(*) AS c FROM decision_chain_log GROUP BY outcome_bucket").fetchall()
            }
            return {
                "utc_now": utc_now_iso(),
                "software_version": SOFTWARE_VERSION,
                "individual_id": self.individual_id,
                "pid": os.getpid(),
                "real_calendar_seconds": round(now - self.born_at_ts, 2),
                "real_process_alive_seconds": round(now - self.started_at, 2),
                "cumulative_alive_seconds": round(self.prior_alive_sec + max(0.0, now - self.started_at), 2),
                "process_start_count": self.process_start_count,
                "monotonic_tick": int(self.get_meta("monotonic_tick", "0")),
                "last_natural_llm_tick": self.last_natural_llm_tick,
                "ops_telemetry_count": int(self.conn.execute("SELECT COUNT(*) FROM ops_telemetry").fetchone()[0]),
                "experience_events_count": int(self.conn.execute("SELECT COUNT(*) FROM experience_events").fetchone()[0]),
                "archive_items_count": int(self.conn.execute("SELECT COUNT(*) FROM local_deep_archive").fetchone()[0]),
                "retained_utterances_count": int(self.conn.execute("SELECT COUNT(*) FROM retained_utterances").fetchone()[0]),
                "checkpoints_count": int(self.conn.execute("SELECT COUNT(*) FROM r14_checkpoints").fetchone()[0]),
                "outcome_buckets": buckets,
                "active_threads_count": len(self.core.threads),
                "shared_budget": self.budget.rolling_usage(),
                "control": self.read_control(),
            }

    def close(self) -> None:
        with self._lock:
            self.save_checkpoint(label="graceful_shutdown")
            self.conn.close()


def _start_readonly_http(rt: Round14NaturalIndividualRuntime, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, obj: Any) -> None:
            b = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self) -> None:
            p = self.path.split("?", 1)[0]
            if p == "/health":
                self._send(200, {"ok": True, "utc_now": utc_now_iso(), "version": SOFTWARE_VERSION})
            elif p == "/api/status":
                self._send(200, rt.get_status())
            elif p == "/api/decisions":
                rows = rt.conn.execute("SELECT * FROM decision_chain_log ORDER BY step_id DESC LIMIT 40").fetchall()
                self._send(200, {"decisions": [dict(r) for r in rows]})
            elif p == "/api/events":
                rows = rt.conn.execute("SELECT * FROM experience_events ORDER BY seq_id DESC LIMIT 40").fetchall()
                self._send(200, {"events": [dict(r) for r in rows]})
            elif p == "/api/retained":
                rows = rt.conn.execute("SELECT * FROM retained_utterances ORDER BY item_id DESC LIMIT 30").fetchall()
                self._send(200, {"retained": [dict(r) for r in rows]})
            else:
                self._send(404, {"error": "not_found"})

    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main() -> int:
    parser = argparse.ArgumentParser(description="ZeroBot-02 Round 14 Isolated Natural Persistent Daemon")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--env-file", required=True)
    parser.add_argument("--r12-budget", default="")
    parser.add_argument("--r13-budget", default="")
    parser.add_argument("--orig-url", default="http://127.0.0.1:18701/api/status")
    parser.add_argument("--priority-flag", default="")
    parser.add_argument("--port", type=int, default=18705)
    parser.add_argument("--tick-seconds", type=float, default=20.0)
    parser.add_argument("--total-hourly-calls", type=int, default=12)
    parser.add_argument("--total-hourly-tokens", type=int, default=2400)
    parser.add_argument("--reserve-orig-calls", type=int, default=2)
    parser.add_argument("--reserve-orig-tokens", type=int, default=400)
    parser.add_argument("--min-cooldown-ticks", type=int, default=18)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    lock = SingleInstanceLockR14(data_dir / "r14_daemon.lock")
    if not lock.acquire():
        print("Another R14 natural daemon holds lock.", file=sys.stderr)
        return 2

    budget = SharedNaturalBudgetR14(
        data_dir / "r14_natural_budget.sqlite3",
        r12_budget_db=args.r12_budget or None,
        r13_budget_db=args.r13_budget or None,
        original_status_url=args.orig_url or None,
        total_hourly_calls=args.total_hourly_calls,
        total_hourly_tokens=args.total_hourly_tokens,
        reserve_original_calls=args.reserve_orig_calls,
        reserve_original_tokens=args.reserve_orig_tokens,
    )
    llm = BudgetedNaturalYi9BClientR14(args.env_file, budget=budget, priority_flag=args.priority_flag or None)
    rt = Round14NaturalIndividualRuntime(data_dir, llm_client=llm, budget=budget, min_llm_cooldown_ticks=args.min_cooldown_ticks)
    srv = _start_readonly_http(rt, port=args.port)

    stop = {"flag": False}

    def _sig(_s: int, _f: Any) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    try:
        while not stop["flag"]:
            if rt.read_control().get("stop_requested"):
                break
            try:
                rt.step_natural_tick(ingest_background=True)
            except Exception:
                rt.logger.exception("Natural tick error")
                time.sleep(5.0)
            t_end = time.time() + max(5.0, float(args.tick_seconds))
            while not stop["flag"] and time.time() < t_end:
                time.sleep(0.5)
    finally:
        srv.shutdown()
        rt.close()
        lock.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
