"""Decontaminated Open-V2 Persistent Natural Individual Daemon on Windows (`open_v2_r14`, port 18706).

Strictly obeys ALL Round 14 Major Course-Correction Directives:
  - ZERO explicit or implicit multiple-choice menus!
  - ZERO covert stage gate (`_is_stage1_quiet_or_ack` deleted!) and ZERO `"你刚才已产生进一步关注"` induction!
  - ZERO regex guessing on free prose to fire tool side effects (`parse_explicit_protocol_call` ONLY)!
  - ZERO pre-bound `ctx_vec` shortcut (`PureUtteranceHopfieldCore`, 0% `ctx_vec` — recall driven strictly by 9B's own thought!)
  - Dedicated natural hourly budget completely separate from offline T4 experiments!
  - Every natural inference call verifies `t4_exact_input_verified == True` (client SHA-256 == T4 server SHA-256)
    and stores `t4_received_prompt_exact`, `raw_model_output_exact`, `program_interpretation`, and `program_executed_result`
    in strictly separate SQLite columns!
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import sys
import threading
import time
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from daemon_r14.r14_natural_daemon import _fetch_ithome_rss_item, _fetch_open_meteo_city
from open_v2_r14.decontaminated_mechanisms import (
    ObjectiveEpisode,
    PureUtteranceHopfieldCore,
    cos_sim,
    normalize_vec,
    parse_explicit_protocol_call,
)
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt
from open_world_r14.open_mechanisms import OpenEpisode, PredictiveSurprisalCore
from open_world_r14.open_workbench_env import OpenWorkbenchEnv, _safe_eval_arithmetic

SOFTWARE_VERSION = "round14.open_v2_neural_l18_daemon.v3"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class OpenV2NaturalDaemon:
    def __init__(
        self,
        *,
        data_dir: str | Path,
        env_file: str | Path,
        port: int = 18706,
        tick_seconds: float = 12.0,
        dedicated_natural_hourly_cap: int = 36,
        min_cooldown_ticks: int = 8,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "r14_open_v2_individual.sqlite3"
        self.inbox_dir = self.data_dir / "local_inbox"
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.port = int(port)
        self.tick_seconds = float(tick_seconds)
        self.hourly_cap = int(dedicated_natural_hourly_cap)
        self.min_cooldown_ticks = int(min_cooldown_ticks)
        self._lock = threading.RLock()
        self.stop_event = threading.Event()
        self.started_at = time.time()

        self.client = T4AuditedYi9BClient(env_file)
        self.surprisal = PredictiveSurprisalCore(base_threshold=0.50, adapt_up=0.14, adapt_decay=0.90)
        self.hopfield = PureUtteranceHopfieldCore(beta=5.0, steps=2, min_basin_cos=0.14)
        # L18-NRD v2: Two-Axis Centered Layer-18 Neural Memory Gate (0% ctx_vec, zero text backfill!)
        self._l18_mean: list[float] | None = None
        self._l18_d_open: list[float] | None = None
        self._l18_ep_vecs: dict[str, list[float]] = {}
        self._l18_ep_syn_gain: dict[str, float] = {}  # R7 LIF-SNN synaptic habituation prevents rumination loops!
        self._l18_thought_vec: list[float] | None = None
        self._l18_thought_open_proj: float = 0.0
        self._l18_quiet_energy: float = 0.0
        self.seen_keys: set[str] = set()
        self.last_llm_tick: int = -999
        self.last_raw_utterance: str = ""

        self.conn = sqlite3.connect(str(self.db_path), timeout=20.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta_v2 (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events_v2 (
                seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                tick INTEGER NOT NULL,
                source TEXT NOT NULL,
                provenance TEXT NOT NULL,
                content TEXT NOT NULL,
                archive_detail TEXT NOT NULL,
                idempotency_key TEXT UNIQUE NOT NULL
            );
            CREATE TABLE IF NOT EXISTS decisions_v2 (
                step_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                tick INTEGER NOT NULL,
                trigger_source TEXT NOT NULL,
                outcome_bucket TEXT NOT NULL,
                boundary_mode TEXT NOT NULL,
                peak_residual REAL NOT NULL,
                theta REAL NOT NULL,
                hopfield_mode TEXT NOT NULL,
                surfaced_ids_json TEXT NOT NULL,
                t4_exact_input_verified INTEGER NOT NULL,
                client_prompt_sha256 TEXT NOT NULL,
                t4_prompt_sha256_received TEXT NOT NULL,
                t4_received_prompt_exact TEXT NOT NULL,
                raw_model_output_exact TEXT NOT NULL,
                program_interpretation_json TEXT NOT NULL,
                program_executed_result_json TEXT NOT NULL,
                leak_audit_json TEXT NOT NULL,
                t4_server_audit_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dedicated_natural_budget_v2 (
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
            self._set_meta("individual_id", "ZeroBot-Individual-02-OpenV2-Win")
        self._set_meta("software_version", SOFTWARE_VERSION)
        for r in self.conn.execute("SELECT seq_id, tick, source, content, idempotency_key FROM events_v2 ORDER BY seq_id ASC").fetchall():
            self.seen_keys.add(str(r["idempotency_key"]))
            self.surprisal.ingest(OpenEpisode(f"ev_{r['seq_id']}", int(r["tick"]), str(r["source"]), str(r["content"])))
            self.hopfield.ingest(ObjectiveEpisode(f"ev_{r['seq_id']}", int(r["tick"]), str(r["source"]), str(r["content"])))

    def _get_meta(self, k: str, default: str = "") -> str:
        r = self.conn.execute("SELECT value FROM meta_v2 WHERE key=?", (k,)).fetchone()
        return str(r["value"]) if r else default

    def _set_meta(self, k: str, v: str) -> None:
        self.conn.execute("INSERT INTO meta_v2(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (k, str(v)))
        self.conn.commit()

    def _ensure_l18_axes(self) -> bool:
        if self._l18_mean is not None and self._l18_d_open is not None:
            return True
        try:
            refs = [self.client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
            dim = len(refs[0])
            mean18 = [sum(v[i] for v in refs) / len(refs) for i in range(dim)]
            o_raw = [self.client.extract_hidden(t, layer_idx=18)["vector"] for t in GENERIC_OPEN_ANCHORS]
            c_raw = [self.client.extract_hidden(t, layer_idx=18)["vector"] for t in GENERIC_CLOSED_ANCHORS]
            o_vecs = [normalize_vec([v[i] - mean18[i] for i in range(dim)]) for v in o_raw]
            c_vecs = [normalize_vec([v[i] - mean18[i] for i in range(dim)]) for v in c_raw]
            self._l18_mean = mean18
            self._l18_d_open = normalize_vec([sum(x[i] for x in o_vecs) / len(o_vecs) - sum(x[i] for x in c_vecs) / len(c_vecs) for i in range(dim)])
            print(f"[18706] L18 Two-Axis calibrated cleanly in {len(refs)+len(o_raw)+len(c_raw)} calls (dim={dim})", flush=True)
            return True
        except Exception as exc:
            print(f"[18706] L18 calibration error: {exc}", flush=True)
            return False

    def _l18_embed(self, text: str) -> list[float] | None:
        if not self._ensure_l18_axes() or self._l18_mean is None:
            return None
        try:
            v = self.client.extract_hidden(text, layer_idx=18)["vector"]
            return normalize_vec([v[i] - self._l18_mean[i] for i in range(len(v))])
        except Exception:
            return None

    def _l18_quiet_recall(self, top_k: int = 2) -> dict[str, Any]:
        """Two-Axis Layer-18 Neural Memory Recall (0% ctx_vec, zero text backfill!)."""
        if self._l18_thought_vec is None or self._l18_thought_open_proj <= 0.0:
            return {"mode": "l18_no_open_thought", "recalled": [], "open_proj": round(self._l18_thought_open_proj, 4)}
        scored: list[tuple[float, ObjectiveEpisode]] = []
        for ep in self.hopfield.episodes[-24:]:
            if ep.ep_id not in self._l18_ep_vecs:
                ev = self._l18_embed(ep.content)
                if ev is not None:
                    self._l18_ep_vecs[ep.ep_id] = ev
            ev = self._l18_ep_vecs.get(ep.ep_id)
            if ev is not None:
                scored.append((cos_sim(ev, self._l18_thought_vec), ep))
        if not scored:
            return {"mode": "l18_empty_pool", "recalled": [], "open_proj": round(self._l18_thought_open_proj, 4)}
        scored.sort(key=lambda p: p[0], reverse=True)
        peak = scored[0][0]
        if peak < 0.21:
            return {"mode": "l18_below_entity_basin", "recalled": [], "max_cos": round(peak, 4), "open_proj": round(self._l18_thought_open_proj, 4)}
        chosen = [ep for sc, ep in scored if sc >= max(0.18, 0.72 * peak)][:top_k]
        chosen.sort(key=lambda e: e.tick)
        return {"mode": "l18_two_axis_neural_recalled", "recalled": chosen, "max_cos": round(peak, 4), "open_proj": round(self._l18_thought_open_proj, 4)}

    def _calls_1h(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM dedicated_natural_budget_v2 WHERE ts >= ?", (time.time() - 3600.0,)).fetchone()[0])

    def _ingest_item(self, *, key: str, source: str, provenance: str, surface: str, detail: str, tick: int) -> bool:
        if key in self.seen_keys:
            return False
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO events_v2(ts, tick, source, provenance, content, archive_detail, idempotency_key) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (time.time(), tick, source, provenance, surface, detail, key),
        )
        self.conn.commit()
        if cur.rowcount == 0:
            return False
        eid = f"ev_{cur.lastrowid}"
        self.surprisal.ingest(OpenEpisode(eid, tick, source, surface))
        self.hopfield.ingest(ObjectiveEpisode(eid, tick, source, surface))
        self.seen_keys.add(key)
        return True

    def step_tick(self) -> dict[str, Any]:
        with self._lock:
            tick = int(self._get_meta("monotonic_tick", "0")) + 1
            self._set_meta("monotonic_tick", str(tick))
            ingested = 0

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

            if tick % 10 == 2:
                it = _fetch_ithome_rss_item(set(self.seen_keys))
                if it and self._ingest_item(key=it["key"], source=it["source"], provenance="external_feed_cn", surface=it["surface_content"], detail=it["deep_archive_detail"], tick=tick):
                    ingested += 1
            if tick % 14 == 5:
                met = _fetch_open_meteo_city(tick // 14)
                if met and self._ingest_item(key=met["key"], source=met["source"], provenance="external_sensor_cn", surface=met["surface_content"], detail=met["deep_archive_detail"], tick=tick):
                    ingested += 1

            wake = self.surprisal.evaluate_wake_and_surface(top_k=3)
            need_l18_recall = (self._l18_thought_vec is not None and self._l18_thought_open_proj > 0.0)
            recent_eps_snap = list(self.hopfield.episodes[-24:]) if need_l18_recall else []

        # Run any Layer-18 T4 embedding lookups STRICTLY OUTSIDE self._lock so /api/status never blocks!
        hop: dict[str, Any] = {"mode": "l18_no_open_thought", "recalled": [], "open_proj": round(self._l18_thought_open_proj, 4)}
        if need_l18_recall and self._l18_quiet_energy >= 0.35:
            scored: list[tuple[float, float, ObjectiveEpisode]] = []
            for ep in recent_eps_snap:
                if ep.ep_id not in self._l18_ep_vecs:
                    ev = self._l18_embed(ep.content)
                    if ev is not None:
                        self._l18_ep_vecs[ep.ep_id] = ev
                ev = self._l18_ep_vecs.get(ep.ep_id)
                if ev is not None and self._l18_thought_vec is not None:
                    raw_c = cos_sim(ev, self._l18_thought_vec)
                    syn = self._l18_ep_syn_gain.get(ep.ep_id, 1.0)
                    eff_c = raw_c * syn * self._l18_quiet_energy
                    scored.append((eff_c, raw_c, ep))
            if scored:
                scored.sort(key=lambda p: p[0], reverse=True)
                peak_eff, peak_raw, _ = scored[0]
                if peak_eff >= 0.26 and peak_raw >= 0.26:
                    chosen = [ep for eff, raw, ep in scored if eff >= max(0.22, 0.78 * peak_eff)][:2]
                    chosen.sort(key=lambda e: e.tick)
                    hop = {"mode": "l18_two_axis_neural_recalled", "recalled": chosen, "max_eff": round(peak_eff, 4), "max_cos": round(peak_raw, 4), "open_proj": round(self._l18_thought_open_proj, 4)}
                else:
                    hop = {"mode": "l18_below_habituated_basin", "recalled": [], "max_eff": round(peak_eff, 4), "max_cos": round(peak_raw, 4), "open_proj": round(self._l18_thought_open_proj, 4)}

        with self._lock:
            trigger = "none"
            surfaced_lines: list[str] = []
            surfaced_ids: list[str] = []
            if wake["wake"] and wake["surfaced_episodes"]:
                trigger = "predictive_surprisal_residual"
                surfaced_lines = [e.content for e in wake["surfaced_episodes"]]
                surfaced_ids = [e.ep_id for e in wake["surfaced_episodes"]]
            elif hop["mode"] == "l18_two_axis_neural_recalled" and hop["recalled"] and (tick - self.last_llm_tick) >= (self.min_cooldown_ticks + 4):
                trigger = "l18_two_axis_neural_quiet_recall"
                surfaced_lines = [e.content for e in hop["recalled"]]
                surfaced_ids = [e.ep_id for e in hop["recalled"]]

            if trigger == "none":
                self.conn.execute(
                    "INSERT INTO decisions_v2(ts, tick, trigger_source, outcome_bucket, boundary_mode, peak_residual, theta, hopfield_mode, surfaced_ids_json, t4_exact_input_verified, client_prompt_sha256, t4_prompt_sha256_received, t4_received_prompt_exact, raw_model_output_exact, program_interpretation_json, program_executed_result_json, leak_audit_json, t4_server_audit_json) VALUES (?, ?, 'none', 'quiet_below_surprisal_theta', '', ?, ?, ?, '[]', 0, '', '', '', '', '{}', '{}', '{}', '{}')",
                    (time.time(), tick, wake["peak_residual"], wake["theta"], hop["mode"]),
                )
                self.conn.commit()
                return {"tick": tick, "outcome_bucket": "quiet_below_surprisal_theta", "ingested": ingested}

            if (tick - self.last_llm_tick) < self.min_cooldown_ticks or self._calls_1h() >= self.hourly_cap:
                bucket = "filtered_cooldown_or_dedicated_budget"
                self.conn.execute(
                    "INSERT INTO decisions_v2(ts, tick, trigger_source, outcome_bucket, boundary_mode, peak_residual, theta, hopfield_mode, surfaced_ids_json, t4_exact_input_verified, client_prompt_sha256, t4_prompt_sha256_received, t4_received_prompt_exact, raw_model_output_exact, program_interpretation_json, program_executed_result_json, leak_audit_json, t4_server_audit_json) VALUES (?, ?, ?, ?, '', ?, ?, ?, ?, 0, '', '', '', '', '{}', '{}', '{}', '{}')",
                    (time.time(), tick, trigger, bucket, wake["peak_residual"], wake["theta"], hop["mode"], json.dumps(surfaced_ids)),
                )
                self.conn.commit()
                return {"tick": tick, "outcome_bucket": bucket, "ingested": ingested}

            # Pure N0_no_boundary (R1/R4/R5 & tick=52/140 proved N1 induces base-9B meta-echo!)
            bmode = "N0_no_boundary"
            prompt = build_pure_open_prompt(objective_lines=surfaced_lines, boundary_mode=bmode)
            leak = (
                audit_prompt_for_backfill_leak(
                    prompt_sent_exact=prompt,
                    old_idea_text=self.last_raw_utterance,
                    objective_source_facts=[e.content for e in self.hopfield.episodes],
                ).to_dict()
                if self.last_raw_utterance
                else {"clean": True, "note": "first_open_v2_call"}
            )

        # Real T4 audited natural-priority call + Layer-18 thought embedding OUTSIDE lock!
        resp = self.client.complete(prompt, max_tokens=110, temperature=0.25, seed=18500 + tick, is_natural=True, request_tag=f"nat_v2_{trigger}_t{tick}")
        raw_out = resp["raw_model_output_exact"]
        pc = parse_explicit_protocol_call(raw_out)
        tv_computed: list[float] | None = None
        proj_computed: float = 0.0
        if resp["ok"] and (not pc.is_tool_call) and raw_out.strip():
            tv_computed = self._l18_embed(raw_out)
            if tv_computed is not None and self._l18_d_open is not None:
                proj_computed = cos_sim(tv_computed, self._l18_d_open)

        with self._lock:
            self.last_llm_tick = tick
            toks = int((resp.get("usage") or {}).get("total_tokens", 0))
            self.conn.execute("INSERT INTO dedicated_natural_budget_v2(ts, tag, ok, tokens) VALUES (?, ?, ?, ?)", (time.time(), f"t{tick}_{trigger}", 1 if resp["ok"] else 0, toks))

            exec_res: dict[str, Any] = {"executed": False}
            if not resp["ok"]:
                bucket = "llm_request_failed"  # NEVER miscounted as voluntary quiet!
            elif pc.is_tool_call:
                live_docs = [
                    {"doc_id": f"live_{r['seq_id']}", "title": str(r["content"])[:32], "body": str(r["archive_detail"])}
                    for r in self.conn.execute("SELECT seq_id, content, archive_detail FROM events_v2 ORDER BY seq_id DESC LIMIT 40").fetchall()
                ]
                wb = OpenWorkbenchEnv(extra_docs=live_docs, resource_credits=1)
                if pc.tool_name == "archive":
                    hits = wb.search_archive(pc.argument, top_k=2)
                    exec_res = {"executed": True, "tool": "archive", "hits": hits}
                elif pc.tool_name == "calc":
                    ok_c, msg_c = _safe_eval_arithmetic(pc.argument)
                    exec_res = {"executed": True, "tool": "calc", "calc_ok": ok_c, "result": msg_c}
                else:
                    exec_res = {"executed": False, "status": "pending_unauthorized_external_agent", "argument": pc.argument}
                bucket = f"explicit_protocol_{pc.tool_name}"
                self._l18_thought_vec = None
                self._l18_thought_open_proj = 0.0
            elif not raw_out.strip():
                bucket = "model_empty_output"
                self._l18_thought_vec = None
                self._l18_thought_open_proj = 0.0
            else:
                bucket = "open_natural_speech_recorded"
                self.last_raw_utterance = raw_out
                # R7 Synaptic Habituation on surfaced episodes so already-revisited events don't trap a periodic loop!
                for sid in surfaced_ids:
                    self._l18_ep_syn_gain[sid] = max(0.15, self._l18_ep_syn_gain.get(sid, 1.0) * 0.45)
                # Two-Axis Layer-18 Pure-Thought State ONLY (0% ctx_vec, zero text backfill!)
                self._l18_thought_open_proj = proj_computed
                if tv_computed is not None and proj_computed > 0.0:
                    self._l18_thought_vec = tv_computed
                    # Fresh external surprisal resets quiet energy to 1.0; unrefreshed quiet recall decays energy!
                    self._l18_quiet_energy = 1.0 if trigger == "predictive_surprisal_residual" else round(self._l18_quiet_energy * 0.45, 4)
                else:
                    self._l18_thought_vec = None
                    self._l18_quiet_energy = 0.0

            self.conn.execute(
                """
                INSERT INTO decisions_v2(
                    ts, tick, trigger_source, outcome_bucket, boundary_mode, peak_residual, theta, hopfield_mode,
                    surfaced_ids_json, t4_exact_input_verified, client_prompt_sha256, t4_prompt_sha256_received,
                    t4_received_prompt_exact, raw_model_output_exact, program_interpretation_json,
                    program_executed_result_json, leak_audit_json, t4_server_audit_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(), tick, trigger, bucket, bmode, wake["peak_residual"], wake["theta"], hop["mode"],
                    json.dumps(surfaced_ids), 1 if resp["t4_exact_input_verified"] else 0,
                    resp["client_prompt_sha256"], resp["t4_prompt_sha256_received"], prompt, raw_out,
                    json.dumps(pc.to_dict(), ensure_ascii=False), json.dumps(exec_res, ensure_ascii=False),
                    json.dumps(leak, ensure_ascii=False), json.dumps(resp["t4_server_audit"], ensure_ascii=False),
                ),
            )
            self.conn.commit()
            return {"tick": tick, "outcome_bucket": bucket, "t4_verified": resp["t4_exact_input_verified"]}

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            buckets = {
                str(r["outcome_bucket"]): int(r["c"])
                for r in self.conn.execute("SELECT outcome_bucket, COUNT(*) AS c FROM decisions_v2 GROUP BY outcome_bucket").fetchall()
            }
            ev_cnt = int(self.conn.execute("SELECT COUNT(*) FROM events_v2").fetchone()[0])
            ver_cnt = int(self.conn.execute("SELECT COUNT(*) FROM decisions_v2 WHERE t4_exact_input_verified=1").fetchone()[0])
            return {
                "utc_now": _utc_now(),
                "software_version": SOFTWARE_VERSION,
                "individual_id": self._get_meta("individual_id"),
                "monotonic_tick": int(self._get_meta("monotonic_tick", "0")),
                "real_calendar_seconds": round(max(0.0, time.time() - float(self._get_meta("first_started_at", str(self.started_at)))), 2),
                "events_count": ev_cnt,
                "dedicated_natural_calls_1h": self._calls_1h(),
                "dedicated_natural_hourly_cap": self.hourly_cap,
                "t4_verified_calls_total": ver_cnt,
                "surprisal_theta": round(self.surprisal.theta, 4),
                "hopfield_active": bool(self.hopfield.active),
                "l18_axes_calibrated": bool(self._l18_mean is not None),
                "l18_thought_active": bool(self._l18_thought_vec is not None),
                "l18_thought_open_proj": round(self._l18_thought_open_proj, 4),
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
                    rows = [dict(r) for r in daemon.conn.execute("SELECT * FROM decisions_v2 WHERE outcome_bucket != 'quiet_below_surprisal_theta' ORDER BY step_id DESC LIMIT 30").fetchall()]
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
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            while not self.stop_event.is_set():
                t0 = time.time()
                try:
                    res = self.step_tick()
                    if res.get("outcome_bucket") != "quiet_below_surprisal_theta":
                        print(f"[18706] tick={res.get('tick')} outcome={res.get('outcome_bucket')} t4={res.get('t4_verified')}", flush=True)
                except Exception as exc:
                    print(f"[18706] step_tick error: {type(exc).__name__}: {exc}", flush=True)
                self.stop_event.wait(max(0.5, self.tick_seconds - (time.time() - t0)))
        finally:
            srv.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=r"D:\project\zerobot-r14-win-open-v2-live")
    parser.add_argument("--env-file", default=r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    parser.add_argument("--port", type=int, default=18706)
    parser.add_argument("--tick-seconds", type=float, default=12.0)
    args = parser.parse_args()
    OpenV2NaturalDaemon(data_dir=args.data_dir, env_file=args.env_file, port=args.port, tick_seconds=args.tick_seconds).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
