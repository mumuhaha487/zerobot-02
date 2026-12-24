"""Option-Free, Zero-Menu Persistent Natural Individual Daemon on Windows (`open_world_r14`, port 18706).

Runs IN PARALLEL with (never stops or modifies!) the original v7 `18705` daemon, implementing
the new open-world cognitive architecture discovered in Round 14 Phase B:
  1. Waking Gate: `PredictiveSurprisalCore` (ZERO `len>=24` hack, ZERO fixed timer!). Mundane
     tech RSS / routine telemetry stay silent; genuine cross-episode shifts or multi-fact
     discontinuities cross the adaptive homeostatic threshold `theta`.
  2. Memory & Re-Engagement: `ModernHopfieldAttractorCore` (stores ONLY continuous latent cue
     `u_latent in R^192`, ZERO text backfill of prior utterances — verified by `audit_prompt_for_backfill_leak`!).
  3. Open Action Space: `F1_open_workbench` (ZERO `A/B/C` menus, ZERO preset questions!).
     Real `01-ai/Yi-1.5-9B + v18` (with `X-ZeroBot-Priority: natural` fast lane on `127.0.0.1:18000`)
     freely stays quiet OR writes its own observation/plan (`记事`), open archive query (`查档`),
     arithmetic check (`计算`), or read-only helper inquiry (`问本地助手`) against its real
     accumulated Windows local deep archive!
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import sys
import threading
import time
from typing import Any
import urllib.request

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from daemon_r14.r14_natural_daemon import _collect_ops_telemetry, _fetch_ithome_rss_item, _fetch_open_meteo_city
from open_world_r14.open_mechanisms import (
    ModernHopfieldAttractorCore,
    OpenEpisode,
    PredictiveSurprisalCore,
    parse_open_action,
)
from open_world_r14.open_workbench_env import OpenWorkbenchEnv, build_open_prompt

SOFTWARE_VERSION = "round14.open_world_daemon.v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class OpenNaturalDaemonR14:
    """Zero-menu, predictive-surprisal + Modern Hopfield persistent natural individual on Windows."""

    def __init__(
        self,
        *,
        data_dir: str | Path,
        env_file: str | Path,
        port: int = 18706,
        tick_seconds: float = 12.0,
        hourly_call_cap: int = 24,
        min_cooldown_ticks: int = 8,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "r14_open_individual.sqlite3"
        self.inbox_dir = self.data_dir / "local_inbox"
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.port = int(port)
        self.tick_seconds = float(tick_seconds)
        self.hourly_call_cap = int(hourly_call_cap)
        self.min_cooldown_ticks = int(min_cooldown_ticks)
        self._lock = threading.RLock()
        self.stop_event = threading.Event()
        self.started_at = time.time()

        # Load LLM tunnel config (never saved to DB/logs)
        env: dict[str, str] = {}
        for ln in Path(env_file).read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
        self.base_url = env.get("LLM_BASE_URL", "http://127.0.0.1:18000").rstrip("/")
        self._api_key = env.get("LLM_API_KEY", "")
        self.model_requested = env.get("LLM_MODEL", "01-ai/Yi-1.5-9B")

        self.surprisal = PredictiveSurprisalCore(base_threshold=0.50, adapt_up=0.14, adapt_decay=0.90)
        self.hopfield = ModernHopfieldAttractorCore(beta=9.0, steps=4)
        self.seen_keys: set[str] = set()
        self.last_llm_tick: int = -999
        self.last_l1_utterance: str = ""

        self.conn = sqlite3.connect(str(self.db_path), timeout=20.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS open_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS open_events (
                seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                tick INTEGER NOT NULL,
                source TEXT NOT NULL,
                provenance TEXT NOT NULL,
                content TEXT NOT NULL,
                archive_detail TEXT NOT NULL,
                idempotency_key TEXT UNIQUE NOT NULL
            );
            CREATE TABLE IF NOT EXISTS open_decisions (
                step_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                tick INTEGER NOT NULL,
                trigger_source TEXT NOT NULL,
                outcome_bucket TEXT NOT NULL,
                peak_residual REAL NOT NULL,
                theta REAL NOT NULL,
                hopfield_mode TEXT NOT NULL,
                surfaced_ids_json TEXT NOT NULL,
                visible_prompt_exact TEXT NOT NULL,
                raw_output TEXT NOT NULL,
                parsed_action_json TEXT NOT NULL,
                execution_json TEXT NOT NULL,
                leak_audit_json TEXT NOT NULL,
                model_returned TEXT NOT NULL,
                active_lora_returned TEXT NOT NULL,
                total_tokens INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS open_budget (
                slot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                tag TEXT NOT NULL,
                ok INTEGER NOT NULL,
                tokens INTEGER NOT NULL
            );
            """
        )
        self.conn.commit()
        if not self._get_meta("first_started_at"):
            self._set_meta("first_started_at", f"{time.time():.3f}")
            self._set_meta("monotonic_tick", "0")
            self._set_meta("individual_id", "ZeroBot-Individual-02-OpenWorld-Win")
        self._set_meta("software_version", SOFTWARE_VERSION)
        for r in self.conn.execute("SELECT idempotency_key, seq_id, tick, source, content FROM open_events ORDER BY seq_id ASC").fetchall():
            self.seen_keys.add(str(r["idempotency_key"]))
            ep = OpenEpisode(f"ev_{r['seq_id']}", int(r["tick"]), str(r["source"]), str(r["content"]))
            self.surprisal.ingest(ep)
            self.hopfield.ingest(ep)

    def _get_meta(self, k: str, default: str = "") -> str:
        r = self.conn.execute("SELECT value FROM open_meta WHERE key=?", (k,)).fetchone()
        return str(r["value"]) if r else default

    def _set_meta(self, k: str, v: str) -> None:
        self.conn.execute("INSERT INTO open_meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (k, str(v)))
        self.conn.commit()

    def _calls_last_hour(self) -> int:
        cutoff = time.time() - 3600.0
        return int(self.conn.execute("SELECT COUNT(*) FROM open_budget WHERE ts >= ?", (cutoff,)).fetchone()[0])

    def _call_9b_natural(self, prompt: str, *, tag: str, seed: int) -> dict[str, Any]:
        payload = {
            "model": self.model_requested,
            "prompt": prompt,
            "max_tokens": 96,
            "temperature": 0.25,
            "top_p": 0.92,
            "repetition_penalty": 1.06,
            "seed": int(seed),
            "stop": ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
        }
        headers = {
            "Content-Type": "application/json",
            "X-ZeroBot-Priority": "natural",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        url = f"{self.base_url}/completions" if self.base_url.endswith("/v1") else f"{self.base_url}/v1/completions"
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            txt = str((body.get("choices") or [{}])[0].get("text") or "").strip()
            toks = int((body.get("usage") or {}).get("total_tokens", 0))
            self.conn.execute("INSERT INTO open_budget(ts, tag, ok, tokens) VALUES (?, ?, 1, ?)", (time.time(), tag, toks))
            self.conn.commit()
            return {
                "ok": True,
                "text": txt,
                "model_returned": str(body.get("model", "unknown")),
                "active_lora_returned": str(body.get("active_lora", "unknown")),
                "total_tokens": toks,
            }
        except Exception as exc:
            self.conn.execute("INSERT INTO open_budget(ts, tag, ok, tokens) VALUES (?, ?, 0, 0)", (time.time(), tag))
            self.conn.commit()
            return {"ok": False, "text": "", "model_returned": "error", "active_lora_returned": "unknown", "total_tokens": 0, "error": str(exc)}

    def _ingest_item(self, *, key: str, source: str, provenance: str, surface: str, detail: str, tick: int) -> bool:
        if key in self.seen_keys:
            return False
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO open_events(ts, tick, source, provenance, content, archive_detail, idempotency_key) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (time.time(), tick, source, provenance, surface, detail, key),
        )
        self.conn.commit()
        if cur.rowcount == 0:
            return False
        ep = OpenEpisode(f"ev_{cur.lastrowid}", tick, source, surface)
        self.surprisal.ingest(ep)
        self.hopfield.ingest(ep)
        self.seen_keys.add(key)
        return True

    def step_tick(self) -> dict[str, Any]:
        with self._lock:
            tick = int(self._get_meta("monotonic_tick", "0")) + 1
            self._set_meta("monotonic_tick", str(tick))
            ingested = 0

            # Read local drop-in inbox if present
            for fp in sorted(self.inbox_dir.glob("*.json")):
                try:
                    obj = json.loads(fp.read_text(encoding="utf-8"))
                    items = obj if isinstance(obj, list) else [obj]
                    for idx, it in enumerate(items):
                        if self._ingest_item(
                            key=str(it.get("key") or f"inbox:{fp.name}:{idx}"),
                            source=str(it.get("source", "local_inbox")),
                            provenance=str(it.get("provenance", "local_readonly_feed")),
                            surface=str(it["surface_content"]),
                            detail=str(it.get("deep_archive_detail", it["surface_content"])),
                            tick=tick,
                        ):
                            ingested += 1
                    fp.rename(fp.with_suffix(".ingested"))
                except Exception:
                    pass

            # Natural real-world Chinese public feeds (no keyword tagging!)
            if tick % 10 == 2:
                it = _fetch_ithome_rss_item(set(self.seen_keys))
                if it:
                    if self._ingest_item(key=it["key"], source=it["source"], provenance="external_feed_cn", surface=it["surface_content"], detail=it["deep_archive_detail"], tick=tick):
                        ingested += 1
            if tick % 14 == 5:
                met = _fetch_open_meteo_city(tick // 14)
                if met:
                    if self._ingest_item(key=met["key"], source=met["source"], provenance="external_sensor_cn", surface=met["surface_content"], detail=met["deep_archive_detail"], tick=tick):
                        ingested += 1

            # 1. Pure data-driven Predictive Surprisal wake check (NO len>=24 hack!)
            wake_info = self.surprisal.evaluate_wake_and_surface(top_k=3)
            hop_info = self.hopfield.quiet_attractor_recall(top_k=2)

            # Decide organically: either predictive surprisal crossed adaptive theta, OR Hopfield attractor is strongly locked during quiet interval after >= 1 new event
            trigger = "none"
            surfaced: list[OpenEpisode] = []
            if wake_info["wake"] and wake_info["surfaced_episodes"]:
                trigger = "predictive_surprisal_residual"
                surfaced = wake_info["surfaced_episodes"]
            elif hop_info["mode"] == "hopfield_attractor_converged" and (tick - self.last_llm_tick) >= (self.min_cooldown_ticks + 4):
                trigger = "hopfield_quiet_attractor_reengagement"
                surfaced = hop_info["recalled"]

            if trigger == "none":
                self.conn.execute(
                    "INSERT INTO open_decisions(ts, tick, trigger_source, outcome_bucket, peak_residual, theta, hopfield_mode, surfaced_ids_json, visible_prompt_exact, raw_output, parsed_action_json, execution_json, leak_audit_json, model_returned, active_lora_returned, total_tokens) VALUES (?, ?, 'none', 'quiet_below_surprisal_theta', ?, ?, ?, '[]', '', '', '{}', '{}', '{}', '', '', 0)",
                    (time.time(), tick, wake_info["peak_residual"], wake_info["theta"], hop_info["mode"]),
                )
                self.conn.commit()
                return {"tick": tick, "outcome_bucket": "quiet_below_surprisal_theta", "ingested": ingested}

            if (tick - self.last_llm_tick) < self.min_cooldown_ticks or self._calls_last_hour() >= self.hourly_call_cap:
                bucket = "filtered_cooldown_or_budget"
                self.conn.execute(
                    "INSERT INTO open_decisions(ts, tick, trigger_source, outcome_bucket, peak_residual, theta, hopfield_mode, surfaced_ids_json, visible_prompt_exact, raw_output, parsed_action_json, execution_json, leak_audit_json, model_returned, active_lora_returned, total_tokens) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', '', '{}', '{}', '{}', '', '', 0)",
                    (time.time(), tick, trigger, bucket, wake_info["peak_residual"], wake_info["theta"], hop_info["mode"], json.dumps([e.ep_id for e in surfaced])),
                )
                self.conn.commit()
                return {"tick": tick, "outcome_bucket": bucket, "ingested": ingested}

            obj_lines = [e.content for e in surfaced]
            # Two-Stage Decoupled Open Cognition (discovered in open_exp_01):
            # Stage 1 uses pure non-inducing F2_minimal_raw (zero tool-syntax induction on mundane items!)
            prompt = build_open_prompt(
                objective_lines=obj_lines,
                prompt_format="F2_minimal_raw",
            )
            leak = (
                audit_prompt_for_backfill_leak(
                    prompt_sent_exact=prompt,
                    old_idea_text=self.last_l1_utterance,
                    objective_source_facts=[e.content for e in self.hopfield.episodes],
                ).to_dict()
                if self.last_l1_utterance
                else {"clean": True, "note": "first_open_call"}
            )

        # Stage 1: Call real 9B outside lock!
        res = self._call_9b_natural(prompt, tag=f"open_win_s1_{trigger}_t{tick}", seed=16500 + tick)
        raw_s1 = res.get("text", "") if res.get("ok") else ""
        act_s1 = parse_open_action(raw_s1)
        s1_is_quiet = (not res.get("ok")) or (act_s1.action_type == "quiet") or (
            len(raw_s1.strip()) <= 18 and any(w in raw_s1 for w in ("暂不处理", "收到", "好的", "谢谢", "明白"))
        )
        # Stage 2: ONLY if Stage 1 articulated genuine non-quiet concern -> offer open F1 workbench!
        raw_txt = raw_s1
        if res.get("ok") and not s1_is_quiet:
            p2 = build_open_prompt(
                objective_lines=obj_lines,
                prompt_format="F1_open_workbench",
                situation_note="你刚才已对上述记录产生进一步关注（若需调用本地只读工具查证可直接写出，否则说“暂不处理”即可）：",
            )
            res2 = self._call_9b_natural(p2, tag=f"open_win_s2_{trigger}_t{tick}", seed=16600 + tick)
            if res2.get("ok") and res2.get("text", "").strip():
                raw_txt = f"{raw_s1}\n{res2['text'].strip()}"
                res["total_tokens"] = int(res.get("total_tokens", 0)) + int(res2.get("total_tokens", 0))
                prompt = prompt + "\n---STAGE2---\n" + p2

        with self._lock:
            self.last_llm_tick = tick
            raw_txt = res.get("text", "")
            act = parse_open_action(raw_txt if res.get("ok") else "")

            # Build real live archive catalog from THIS individual's accumulated local events!
            live_docs = [
                {"doc_id": f"live_{r['seq_id']}", "title": str(r["content"])[:32], "body": str(r["archive_detail"])}
                for r in self.conn.execute("SELECT seq_id, content, archive_detail FROM open_events ORDER BY seq_id DESC LIMIT 40").fetchall()
            ]
            wb = OpenWorkbenchEnv(extra_docs=live_docs, resource_credits=1)
            ex = wb.execute_action(act)

            if not res.get("ok"):
                bucket = "llm_call_failed"
            elif act.action_type == "quiet":
                bucket = "model_voluntary_quiet"
                self.hopfield.bind_open_engagement_latent(engaged=False, context_episodes=[])
            elif ex["executed"] and ex["credits_consumed"] >= 1:
                bucket = f"open_action_executed_{act.action_type}"
                # Mark surfaced episodes inspected & settle attractor after real inspection!
                for e in surfaced:
                    e.inspected = True
                self.hopfield.bind_open_engagement_latent(engaged=False, context_episodes=[])
            else:
                bucket = "open_spontaneous_thought_recorded"
                self.last_l1_utterance = raw_txt
                # Store ONLY continuous latent vector u_latent (ZERO text backfill!)
                self.hopfield.bind_open_engagement_latent(engaged=True, context_episodes=surfaced, utterance_text=raw_txt)

            self.conn.execute(
                "INSERT INTO open_decisions(ts, tick, trigger_source, outcome_bucket, peak_residual, theta, hopfield_mode, surfaced_ids_json, visible_prompt_exact, raw_output, parsed_action_json, execution_json, leak_audit_json, model_returned, active_lora_returned, total_tokens) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    time.time(), tick, trigger, bucket, wake_info["peak_residual"], wake_info["theta"], hop_info["mode"],
                    json.dumps([e.ep_id for e in surfaced]), prompt, raw_txt,
                    json.dumps(act.to_dict(), ensure_ascii=False), json.dumps(ex, ensure_ascii=False),
                    json.dumps(leak, ensure_ascii=False), res.get("model_returned", "unknown"),
                    res.get("active_lora_returned", "unknown"), int(res.get("total_tokens", 0)),
                ),
            )
            self.conn.commit()
            return {"tick": tick, "outcome_bucket": bucket, "trigger": trigger, "action_type": act.action_type}

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            buckets = {
                str(r["outcome_bucket"]): int(r["c"])
                for r in self.conn.execute("SELECT outcome_bucket, COUNT(*) AS c FROM open_decisions GROUP BY outcome_bucket").fetchall()
            }
            ev_cnt = int(self.conn.execute("SELECT COUNT(*) FROM open_events").fetchone()[0])
            return {
                "utc_now": _utc_now(),
                "software_version": SOFTWARE_VERSION,
                "individual_id": self._get_meta("individual_id"),
                "monotonic_tick": int(self._get_meta("monotonic_tick", "0")),
                "real_calendar_seconds": round(max(0.0, time.time() - float(self._get_meta("first_started_at", str(self.started_at)))), 2),
                "events_count": ev_cnt,
                "calls_last_hour": self._calls_last_hour(),
                "hourly_call_cap": self.hourly_call_cap,
                "surprisal_theta": round(self.surprisal.theta, 4),
                "hopfield_attractor_gain": round(self.hopfield.attractor_gain, 4),
                "outcome_buckets": buckets,
            }

    def serve_forever(self) -> None:
        daemon = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/api/status":
                    body = json.dumps(daemon.status_snapshot(), ensure_ascii=False).encode("utf-8")
                elif self.path == "/api/decisions":
                    rows = [dict(r) for r in daemon.conn.execute("SELECT * FROM open_decisions WHERE raw_output != '' OR outcome_bucket != 'quiet_below_surprisal_theta' ORDER BY step_id DESC LIMIT 30").fetchall()]
                    body = json.dumps({"decisions": rows}, ensure_ascii=False).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        t_http = threading.Thread(target=srv.serve_forever, daemon=True)
        t_http.start()
        try:
            while not self.stop_event.is_set():
                t0 = time.time()
                self.step_tick()
                wait_s = max(0.5, self.tick_seconds - (time.time() - t0))
                self.stop_event.wait(wait_s)
        finally:
            srv.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=r"D:\project\zerobot-r14-win-open-live")
    parser.add_argument("--env-file", default=r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    parser.add_argument("--port", type=int, default=18706)
    parser.add_argument("--tick-seconds", type=float, default=12.0)
    args = parser.parse_args()
    d = OpenNaturalDaemonR14(data_dir=args.data_dir, env_file=args.env_file, port=args.port, tick_seconds=args.tick_seconds)
    d.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
