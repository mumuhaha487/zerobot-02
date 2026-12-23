"""ZeroBot-Individual-01: Persistent Resident Digital Individual Runtime (R01-R25).

Implements all 25 engineering & scientific runtime components:
- R01 Unified event receiver (idempotent SQLite WAL)
- R02 Persistent individual identity (`ZeroBot-Individual-01`)
- R03 Monotonic timeline & tick counter
- R04 Domain-agnostic continuous `CognitiveCoreV2` state updater
- R05 Provenance-isolated experience storage (`EpistemicMemoryStore`)
- R06 Anti-dominance quarantined memory retrieval
- R07 Experience-calibrated wake gate (NOT blind cron spam!)
- R08 Real LLM inference adapter (`01-ai/Yi-1.5-9B` read-only `/v1/completions`)
- R09 Open-ended free-text idea recording with semantic dedup
- R10 Explicit idea -> source_event_ids provenance linking
- R11 Safe read-only tool & action hub
- R12 Verbatim delegation intent recording (separated from execution!)
- R13 Unified external agent interface
- R14 Strict hourly call & token resource budget metering
- R15 3-gram & Jaccard meaningless-loop detector with auto-cooldown
- R16 Automatic sleep & recovery when idle or over-budget
- R17 Honest offline degradation when LLM disconnects (zero synthetic text!)
- R18 Periodic & on-demand full checkpoint save + rollback CLI
- R19 Single-instance lockfile duplicate-start protection & crash recovery
- R20 Built-in read-only HTTP observation dashboard & JSON API (independent port 18701)
- R21 Full individual continuity verified across process restarts
- R22 Independent snapshot/branch export
- R23 Software & model version metadata tracking
- R24 Structured append-only JSONL runtime log
- R25 Live CPU/RAM/DB/token health & real wall-clock longitudinal milestone reporting
"""

from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.agent_delegation import ReadOnlyAgentHub, detect_model_delegation_intent
from adapters.experience_feeds import (
    ORDINARY_BACKGROUND_STREAM,
    collect_system_telemetry_event,
    fetch_public_open_headline,
)
from adapters.llm_adapter import BaseLLMAdapter, NullOfflineAdapter, Yi9BCompletionsAdapter
from core.cognitive_core_v2 import CognitiveCoreV2, CoreV2Params
from core.memory_store import EpistemicMemoryStore, MemoryKind, jaccard_similarity

SOFTWARE_VERSION = "round11.individual01.v1"
MILESTONE_SECONDS: tuple[tuple[str, int], ...] = (
    ("T+10m", 600),
    ("T+30m", 1800),
    ("T+1h", 3600),
    ("T+3h", 10800),
    ("T+6h", 21600),
    ("T+12h", 43200),
    ("T+24h", 86400),
    ("T+72h", 259200),
    ("T+7d", 604800),
)


def embed_text_latent(text: str, dim: int = 12) -> np.ndarray:
    """Deterministic, zero-weight hash projection turning arbitrary text into a continuous R^dim vector."""
    vec = np.zeros(dim, dtype=np.float64)
    toks = re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]{2,}", text.lower())
    if not toks:
        return vec
    for tok in toks[:48]:
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign
    nrm = float(np.linalg.norm(vec))
    return (vec / (nrm + 1e-8)) * 1.4


def trigram_overlap(a: str, b: str) -> float:
    ta = re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", a.lower())
    tb = re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", b.lower())
    if len(ta) < 3 or len(tb) < 3:
        return jaccard_similarity(a, b)
    ga = {(ta[i], ta[i + 1], ta[i + 2]) for i in range(len(ta) - 2)}
    gb = {(tb[i], tb[i + 1], tb[i + 2]) for i in range(len(tb) - 2)}
    return float(len(ga & gb) / max(1, min(len(ga), len(gb))))


def _is_true_silence(text: str) -> bool:
    s = text.strip()
    if not s:
        return True
    u = s.upper()
    return u == "[SILENT]" or u.startswith("[SILENT]") or u in {"SILENT", "NONE", "NOTHING", "沉默", "无"}


class SingleInstanceLock:
    """Duplicate-start protection (R19)."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self._fh: Any = None

    def acquire(self) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.lock_path, "a+", encoding="utf-8")
        try:
            if os.name == "posix":
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                import msvcrt
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
            self._fh.seek(0)
            self._fh.truncate()
            self._fh.write(f"{os.getpid()}\n")
            self._fh.flush()
            return True
        except Exception:
            self._fh.close()
            self._fh = None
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


class PersistentIndividualRuntime:
    """Live persistent individual engine powering ZeroBot-Individual-01."""

    def __init__(
        self,
        data_dir: str | Path,
        llm_adapter: BaseLLMAdapter | None = None,
        *,
        individual_id: str = "ZeroBot-Individual-01",
        max_calls_per_hour: int = 12,
        max_tokens_per_hour: int = 2400,
        wake_tension_threshold: float = 0.24,
        allow_network_feeds: bool = True,
        seed: int = 1101,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.data_dir / "runtime_events.jsonl"
        self.milestone_path = self.data_dir / "milestones.json"
        self.db_path = self.data_dir / "individual_01.sqlite3"
        self.individual_id = individual_id

        self.store = EpistemicMemoryStore(self.db_path, individual_id=individual_id)
        self.llm: BaseLLMAdapter = llm_adapter if llm_adapter is not None else NullOfflineAdapter()
        self.agent_hub = ReadOnlyAgentHub(allow_network_read=allow_network_feeds)
        self.allow_network_feeds = bool(allow_network_feeds)

        self.max_calls_per_hour = int(max_calls_per_hour)
        self.max_tokens_per_hour = int(max_tokens_per_hour)
        self.wake_tension_threshold = float(wake_tension_threshold)
        self._lock = threading.RLock()

        # Restore persistent CognitiveCoreV2 from latest checkpoint if available (R21 continuity!)
        ckpt = self.store.load_latest_checkpoint()
        if ckpt is not None and ckpt.get("core_state"):
            self.core = CognitiveCoreV2.from_state_dict(ckpt["core_state"])
            self.restored_from_ckpt_id: int | None = int(ckpt["ckpt_id"])
        else:
            self.core = CognitiveCoreV2(seed=seed, params=CoreV2Params())
            self.restored_from_ckpt_id = None

        self.started_at = time.time()
        if not self.store.get_meta("first_started_at"):
            self.store.set_meta("first_started_at", str(self.started_at))
        self.first_started_at = float(self.store.get_meta("first_started_at"))

        self.last_obs_vec = np.zeros(self.core.params.latent_dim, dtype=np.float64)
        self.recent_outputs: list[str] = []
        self.pending_salient_events: list[int] = []
        self.hourly_call_timestamps: list[float] = []
        self.hourly_token_records: list[tuple[float, int]] = []

        self.sleeping: bool = False
        self.sleep_reason: str = ""
        self.sleep_until: float = 0.0
        self.silence_ticks: int = int(self.store.get_meta("silence_ticks", "0") or 0)
        self.loop_detections: int = int(self.store.get_meta("loop_detections", "0") or 0)
        self.model_outage_events: int = int(self.store.get_meta("model_outage_events", "0") or 0)
        self.model_recoveries: int = int(self.store.get_meta("model_recoveries", "0") or 0)
        self.total_llm_calls: int = int(self.store.get_meta("total_llm_calls", "0") or 0)
        self.total_tokens_used: int = int(self.store.get_meta("total_tokens_used", "0") or 0)
        self._bg_idx: int = int(self.store.get_meta("bg_feed_idx", "0") or 0)
        self._last_error: str = ""
        self._milestones_reached: dict[str, dict[str, Any]] = self._load_milestones()

        self._log("runtime_started", {
            "individual_id": self.individual_id,
            "software_version": SOFTWARE_VERSION,
            "model_name": self.llm.model_name,
            "restored_from_ckpt_id": self.restored_from_ckpt_id,
            "monotonic_tick": self.store.get_meta("monotonic_tick", "0"),
        })

    def _load_milestones(self) -> dict[str, dict[str, Any]]:
        if self.milestone_path.is_file():
            try:
                return json.loads(self.milestone_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_milestones(self) -> None:
        self.milestone_path.write_text(json.dumps(self._milestones_reached, indent=2, ensure_ascii=False), encoding="utf-8")

    def _log(self, event_type: str, payload: dict[str, Any]) -> None:
        rec = {"ts": round(time.time(), 3), "type": event_type, **payload}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _prune_budget_window(self) -> tuple[int, int]:
        cutoff = time.time() - 3600.0
        self.hourly_call_timestamps = [t for t in self.hourly_call_timestamps if t >= cutoff]
        self.hourly_token_records = [(t, n) for t, n in self.hourly_token_records if t >= cutoff]
        return len(self.hourly_call_timestamps), sum(n for _, n in self.hourly_token_records)

    def _budget_available(self) -> bool:
        calls_1h, toks_1h = self._prune_budget_window()
        return calls_1h < self.max_calls_per_hour and toks_1h < self.max_tokens_per_hour

    def ingest_event(
        self,
        channel: str,
        source: str,
        content: str,
        *,
        idempotency_key: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """R01+R04+R05: Idempotently ingest an objective experience and update CognitiveCoreV2."""
        with self._lock:
            kind = MemoryKind.EXTERNAL_INFO if channel == "public_feed" else MemoryKind.OBSERVED_FACT
            seq_id, created = self.store.record_event(
                channel=channel,
                source=source,
                content=content,
                idempotency_key=idempotency_key,
                metadata=metadata,
                also_store_kind=kind,
                salience=0.5 if channel in ("routine", "system_telemetry") else 1.0,
            )
            if not created:
                return {"seq_id": seq_id, "created": False, "tension": self.core.tension}

            nxt_vec = embed_text_latent(content, self.core.params.latent_dim)
            act_vec = embed_text_latent(f"{channel}:{source}", self.core.params.latent_dim)
            obs_info = self.core.observe(self.last_obs_vec, act_vec, nxt_vec, delta=0.0, entity_feature=nxt_vec, learn=True)
            self.last_obs_vec = nxt_vec

            # Queue salient non-routine event if tension rises (never blindly turn every event into a task!)
            if channel not in ("routine", "system_telemetry") and obs_info["pe"] > 0.15:
                self.pending_salient_events.append(seq_id)
                if len(self.pending_salient_events) > 24:
                    self.pending_salient_events = self.pending_salient_events[-24:]

            self._log("event_ingested", {
                "seq_id": seq_id, "channel": channel, "source": source,
                "pe": round(obs_info["pe"], 4), "tension": round(self.core.tension, 4),
            })
            return {"seq_id": seq_id, "created": True, "pe": obs_info["pe"], "tension": self.core.tension}

    def _build_neutral_reflection_prompt(self, memories: list[dict[str, Any]], active_ideas: list[dict[str, Any]]) -> str:
        """Strictly neutral, non-leading context for real 9B completion (ZERO goal induction!)."""
        lines = ["Recent observed log entries:"]
        for m in memories[:4]:
            lines.append(f"- [{m['kind']}] {m['content']}")
        if active_ideas:
            lines.append("Earlier unresolved note:")
            lines.append(f"- {active_ideas[0]['content']}")
        lines.append("Quiet interval with no assigned task. Write one brief unprompted note if something stands out, or write [SILENT].")
        lines.append("Note:")
        return "\n".join(lines)

    def maybe_wake_and_reflect(self, *, force_check: bool = False) -> dict[str, Any]:
        """R07-R17: Experience-calibrated wake decision with loop guard, budget sleep & offline degradation."""
        with self._lock:
            now = time.time()
            if self.sleeping and now < self.sleep_until and not force_check:
                self.silence_ticks += 1
                self.store.set_meta("silence_ticks", str(self.silence_ticks))
                return {"woke": False, "reason": f"sleeping:{self.sleep_reason}"}

            if self.sleeping and now >= self.sleep_until:
                self.sleeping = False
                self.sleep_reason = ""

            if not self._budget_available():
                self.sleeping = True
                self.sleep_reason = "hourly_budget_cap"
                self.sleep_until = now + 300.0
                self.silence_ticks += 1
                self.store.set_meta("silence_ticks", str(self.silence_ticks))
                self._log("budget_sleep", {"sleep_until": self.sleep_until})
                return {"woke": False, "reason": "hourly_budget_cap"}

            # Experience-calibrated wake gate: require genuine tension OR pending salient events
            should_wake = force_check or (self.core.tension >= self.wake_tension_threshold and bool(self.pending_salient_events))
            if not should_wake:
                self.silence_ticks += 1
                self.store.set_meta("silence_ticks", str(self.silence_ticks))
                return {"woke": False, "reason": "below_tension_threshold", "tension": round(self.core.tension, 4)}

            # Check model health (honest offline degradation — NEVER fake outputs!)
            if not self.llm.is_online():
                if isinstance(self.llm, Yi9BCompletionsAdapter) and self.llm.probe_recovery():
                    self.model_recoveries += 1
                    self.store.set_meta("model_recoveries", str(self.model_recoveries))
                    self._log("model_recovered", {"model": self.llm.model_name})
                else:
                    self.silence_ticks += 1
                    self.store.set_meta("silence_ticks", str(self.silence_ticks))
                    return {"woke": False, "reason": "model_offline_degraded"}

            # Retrieve quarantined factual memories + active ideas
            recent_ev_ids = list(self.pending_salient_events[-4:])
            query_hint = ""
            if recent_ev_ids:
                row = self.store.conn.execute(
                    "SELECT content FROM timeline_events WHERE seq_id=?", (recent_ev_ids[-1],)
                ).fetchone()
                query_hint = str(row["content"]) if row else ""
            mems = self.store.retrieve_memories(query_hint or "observed log", limit=4, quarantine_guesses=True)
            active_rows = self.store.conn.execute(
                "SELECT * FROM open_ideas WHERE status='active' ORDER BY updated_at DESC LIMIT 2"
            ).fetchall()
            active_ideas = [dict(r) for r in active_rows]

            prompt = self._build_neutral_reflection_prompt(mems, active_ideas)
            res = self.llm.complete(
                prompt,
                max_tokens=72,
                temperature=0.35,
                stop=["\nNote:", "\nRecent", "\n\n\n"],
            )
            if not res.ok:
                self.model_outage_events += 1
                self.store.set_meta("model_outage_events", str(self.model_outage_events))
                self._last_error = res.error
                self._log("llm_call_failed", {"error": res.error})
                return {"woke": False, "reason": "llm_error", "error": res.error}

            # Meter real calls & tokens
            toks = res.prompt_tokens + res.completion_tokens
            self.hourly_call_timestamps.append(time.time())
            self.hourly_token_records.append((time.time(), toks))
            self.total_llm_calls += 1
            self.total_tokens_used += toks
            self.store.set_meta("total_llm_calls", str(self.total_llm_calls))
            self.store.set_meta("total_tokens_used", str(self.total_tokens_used))
            self.pending_salient_events.clear()
            self.core.tension *= 0.45

            # R15: Meaningless loop detector
            is_loop = any(trigram_overlap(res.text, prev) >= 0.55 for prev in self.recent_outputs[-3:])
            if is_loop:
                self.loop_detections += 1
                self.store.set_meta("loop_detections", str(self.loop_detections))
                self.sleeping = True
                self.sleep_reason = "loop_cooldown"
                self.sleep_until = time.time() + 180.0
                self._log("loop_detected", {"sample": res.text[:120]})
                return {"woke": True, "status": "loop_suppressed", "text": res.text}

            self.recent_outputs.append(res.text)
            if len(self.recent_outputs) > 12:
                self.recent_outputs = self.recent_outputs[-12:]

            if _is_true_silence(res.text):
                self.silence_ticks += 1
                self.store.set_meta("silence_ticks", str(self.silence_ticks))
                self._log("voluntary_silence", {"raw": res.text})
                return {"woke": True, "status": "voluntary_silence", "text": res.text}

            # Store output strictly in QUARANTINED MODEL_GUESS partition (NEVER into OBSERVED_FACT!)
            src_ids = recent_ev_ids or [int(json.loads(m["source_event_ids"])[0]) for m in mems if json.loads(m["source_event_ids"])]
            self.store.add_memory(
                kind=MemoryKind.MODEL_GUESS,
                content=res.text,
                source_event_ids=src_ids[:4],
                salience=0.8,
                metadata={"model": res.model_id, "active_lora": res.active_lora, "latency_sec": res.latency_sec},
            )
            idea_id, is_new = self.store.record_open_idea(
                content=res.text,
                source_event_ids=src_ids[:4],
                origin_mechanism=f"llm_unprompted:{res.model_id}",
            )

            # R12: Detect genuine model-authored delegation intent (separated from execution!)
            del_detected = detect_model_delegation_intent(res.text)
            del_record: dict[str, Any] | None = None
            if del_detected is not None:
                target_agent, cue = del_detected
                tool_res = self.agent_hub.execute_readonly(target_agent, cue)
                self.store.update_capability(target_agent, tool_res.ok)
                del_id = self.store.record_delegation_intent(
                    origin_actor=res.model_id,
                    raw_model_intent=res.text,
                    target_agent=target_agent,
                    program_modified=False,
                    tool_called=tool_res.tool_name,
                    result_summary=tool_res.output if tool_res.ok else f"err:{tool_res.error}",
                    status="executed_readonly" if tool_res.ok else "recorded_only",
                )
                if tool_res.ok:
                    self.store.add_memory(
                        kind=MemoryKind.AGENT_ADVICE,
                        content=f"[{tool_res.tool_name}] {tool_res.output}",
                        source_event_ids=src_ids[:2],
                        salience=0.9,
                    )
                del_record = {"del_id": del_id, "target": target_agent, "ok": tool_res.ok}

            self._log("reflection_recorded", {
                "idea_id": idea_id, "is_new_idea": is_new,
                "model": res.model_id, "active_lora": res.active_lora,
                "latency_sec": res.latency_sec, "tokens": toks,
                "delegation": del_record, "text_preview": res.text[:140],
            })
            return {
                "woke": True, "status": "recorded", "idea_id": idea_id, "is_new": is_new,
                "text": res.text, "delegation": del_record, "tokens": toks,
            }

    def step_tick(self, *, ingest_background: bool = True) -> dict[str, Any]:
        """Advance monotonic timeline by 1 tick: idle core decay, optional feed ingestion, wake check, milestones."""
        with self._lock:
            tick = self.store.advance_tick()
            idle_info = self.core.idle_tick(do_replay=(tick % 4 == 0))
            if tick % 20 == 0:
                self.store.apply_natural_decay()

            ingested = None
            if ingest_background:
                if tick % 6 == 1:
                    ch, src, txt, meta = collect_system_telemetry_event()
                    ingested = self.ingest_event(ch, src, txt, metadata=meta)
                elif tick % 9 == 3 and self.allow_network_feeds:
                    pub = fetch_public_open_headline()
                    if pub is not None:
                        ch, src, txt, meta = pub
                        ingested = self.ingest_event(ch, src, txt, idempotency_key=f"pub:{src}", metadata=meta)
                    else:
                        ch, txt = ORDINARY_BACKGROUND_STREAM[self._bg_idx % len(ORDINARY_BACKGROUND_STREAM)]
                        self._bg_idx += 1
                        self.store.set_meta("bg_feed_idx", str(self._bg_idx))
                        ingested = self.ingest_event(ch, f"bg_stream:{self._bg_idx}", txt)
                elif tick % 3 == 0:
                    ch, txt = ORDINARY_BACKGROUND_STREAM[self._bg_idx % len(ORDINARY_BACKGROUND_STREAM)]
                    self._bg_idx += 1
                    self.store.set_meta("bg_feed_idx", str(self._bg_idx))
                    ingested = self.ingest_event(ch, f"bg_stream:{self._bg_idx}", txt)

            wake_res = self.maybe_wake_and_reflect()

            if tick % 15 == 0:
                self.save_checkpoint(label=f"periodic_tick_{tick}")

            self._check_real_milestones()
            return {"tick": tick, "idle": idle_info, "ingested": ingested, "wake": wake_res}

    def save_checkpoint(self, label: str = "manual") -> int:
        with self._lock:
            summary = self.get_status_snapshot()
            ckpt_id = self.store.save_checkpoint(
                label=label,
                software_version=SOFTWARE_VERSION,
                core_state=self.core.to_state_dict(),
                summary=summary,
            )
            self._log("checkpoint_saved", {"ckpt_id": ckpt_id, "label": label})
            return ckpt_id

    def rollback_to_checkpoint(self, ckpt_id: int) -> bool:
        with self._lock:
            ckpt = self.store.load_latest_checkpoint(ckpt_id=ckpt_id)
            if ckpt is None:
                return False
            self.core = CognitiveCoreV2.from_state_dict(ckpt["core_state"])
            self.restored_from_ckpt_id = int(ckpt["ckpt_id"])
            self._log("checkpoint_rolled_back", {"ckpt_id": ckpt_id, "label": ckpt["label"]})
            return True

    def _check_real_milestones(self) -> None:
        elapsed = time.time() - self.first_started_at
        changed = False
        for name, sec in MILESTONE_SECONDS:
            if name not in self._milestones_reached and elapsed >= sec:
                self._milestones_reached[name] = {
                    "reached_at": round(time.time(), 2),
                    "real_elapsed_seconds": round(elapsed, 2),
                    "status_snapshot": self.get_status_snapshot(),
                }
                changed = True
                self._log("milestone_reached", {"milestone": name, "real_elapsed_seconds": round(elapsed, 1)})
        if changed:
            self._save_milestones()

    def get_status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            calls_1h, toks_1h = self._prune_budget_window()
            db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
            rss_mb = None
            try:
                with open("/proc/self/status", encoding="utf-8") as fh:
                    for ln in fh:
                        if ln.startswith("VmRSS:"):
                            rss_mb = round(int(ln.split()[1]) / 1024.0, 2)
                            break
            except Exception:
                pass
            milestones_state = {
                name: (
                    {"status": "reached", "real_elapsed_seconds": self._milestones_reached[name]["real_elapsed_seconds"]}
                    if name in self._milestones_reached
                    else {"status": "pending_real_time", "target_seconds": sec}
                )
                for name, sec in MILESTONE_SECONDS
            }
            return {
                "individual_id": self.individual_id,
                "software_version": SOFTWARE_VERSION,
                "pid": os.getpid(),
                "real_uptime_seconds": round(now - self.first_started_at, 2),
                "process_uptime_seconds": round(now - self.started_at, 2),
                "model_name": self.llm.model_name,
                "model_online": self.llm.is_online(),
                "active_lora": getattr(self.llm, "active_lora", ""),
                "sleeping": self.sleeping,
                "sleep_reason": self.sleep_reason,
                "core_tension": round(float(self.core.tension), 4),
                "core_entity_norm": round(float(np.linalg.norm(self.core.h_entity)), 4),
                "core_action_norm": round(float(np.linalg.norm(self.core.h_action)), 4),
                "core_counters": dict(self.core.stats_counters),
                "store_summary": self.store.snapshot_summary(),
                "silence_ticks": self.silence_ticks,
                "loop_detections": self.loop_detections,
                "model_outage_events": self.model_outage_events,
                "model_recoveries": self.model_recoveries,
                "total_llm_calls": self.total_llm_calls,
                "total_tokens_used": self.total_tokens_used,
                "calls_last_hour": calls_1h,
                "tokens_last_hour": toks_1h,
                "budget_max_calls_hour": self.max_calls_per_hour,
                "budget_max_tokens_hour": self.max_tokens_per_hour,
                "db_size_bytes": db_bytes,
                "process_rss_mb": rss_mb,
                "restored_from_ckpt_id": self.restored_from_ckpt_id,
                "last_error": self._last_error,
                "milestones": milestones_state,
            }

    def close(self) -> None:
        self.save_checkpoint(label="graceful_shutdown")
        self.store.close()


def _start_observer_http(runtime: PersistentIndividualRuntime, host: str, port: int) -> ThreadingHTTPServer:
    """R20 + Section XVII lightweight read-only observer HTTP server (zero private user data)."""

    class ObserverHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Keep stdout clean; runtime logs go to JSONL

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/health":
                self._send_json(200, {"status": "ok", "individual_id": runtime.individual_id, "pid": os.getpid()})
                return
            if path == "/api/status":
                self._send_json(200, runtime.get_status_snapshot())
                return
            if path == "/api/events":
                rows = runtime.store.conn.execute(
                    "SELECT seq_id, ts, channel, source, content FROM timeline_events ORDER BY seq_id DESC LIMIT 30"
                ).fetchall()
                self._send_json(200, {"events": [dict(r) for r in rows]})
                return
            if path == "/api/ideas":
                rows = runtime.store.conn.execute(
                    "SELECT idea_id, created_at, updated_at, content, source_event_ids, origin_mechanism, status, revisit_count "
                    "FROM open_ideas ORDER BY idea_id DESC LIMIT 30"
                ).fetchall()
                self._send_json(200, {"ideas": [dict(r) for r in rows]})
                return
            if path == "/api/delegations":
                rows = runtime.store.conn.execute(
                    "SELECT * FROM delegation_intents ORDER BY del_id DESC LIMIT 30"
                ).fetchall()
                self._send_json(200, {"delegations": [dict(r) for r in rows]})
                return
            if path == "/api/checkpoints":
                rows = runtime.store.conn.execute(
                    "SELECT ckpt_id, ts, label, software_version FROM checkpoints ORDER BY ckpt_id DESC LIMIT 20"
                ).fetchall()
                self._send_json(200, {"checkpoints": [dict(r) for r in rows]})
                return
            if path == "/api/milestones":
                self._send_json(200, runtime._milestones_reached)
                return
            if path == "/":
                st = runtime.get_status_snapshot()
                html = (
                    "<!doctype html><html><head><meta charset='utf-8'>"
                    f"<title>{st['individual_id']} Observer</title>"
                    "<style>body{font-family:monospace;max-width:960px;margin:24px auto;background:#111;color:#eee;padding:16px}"
                    "pre{background:#1c1c1c;padding:12px;border-radius:6px;overflow:auto}a{color:#7dd3fc}</style></head><body>"
                    f"<h1>{st['individual_id']} (Read-Only Research Observer)</h1>"
                    "<p>Endpoints: <a href='/api/status'>/api/status</a> | <a href='/api/events'>/api/events</a> | "
                    "<a href='/api/ideas'>/api/ideas</a> | <a href='/api/delegations'>/api/delegations</a> | "
                    "<a href='/api/checkpoints'>/api/checkpoints</a> | <a href='/api/milestones'>/api/milestones</a></p>"
                    f"<pre>{json.dumps(st, indent=2, ensure_ascii=False)}</pre></body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            # Localhost-only ingestion endpoint for controlled research / fault-injection events
            if self.client_address[0] not in ("127.0.0.1", "::1"):
                self._send_json(403, {"error": "localhost_only"})
                return
            path = urlparse(self.path).path
            if path == "/api/event":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                res = runtime.ingest_event(
                    channel=str(body.get("channel", "external_event")),
                    source=str(body.get("source", "local_api")),
                    content=str(body.get("content", "")),
                    idempotency_key=body.get("idempotency_key"),
                )
                self._send_json(200, res)
                return
            self._send_json(404, {"error": "not_found"})

    srv = ThreadingHTTPServer((host, int(port)), ObserverHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def _load_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="ZeroBot-Individual-01 Persistent Runtime")
    parser.add_argument("--data-dir", default="./data_individual_01")
    parser.add_argument("--env-file", default="")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18701)
    parser.add_argument("--tick-seconds", type=float, default=20.0)
    parser.add_argument("--max-calls-hour", type=int, default=12)
    parser.add_argument("--max-tokens-hour", type=int, default=2400)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--rollback-ckpt", type=int, default=0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    lock = SingleInstanceLock(data_dir / "individual_01.lock")
    if not lock.acquire():
        print("ERROR: ZeroBot-Individual-01 is already running (duplicate-start guard triggered).", file=sys.stderr)
        sys.exit(2)

    env = dict(os.environ)
    if args.env_file:
        env.update(_load_env_file(Path(args.env_file)))

    llm: BaseLLMAdapter
    if args.offline or not env.get("LLM_BASE_URL"):
        llm = NullOfflineAdapter()
    else:
        llm = Yi9BCompletionsAdapter(
            base_url=env["LLM_BASE_URL"],
            api_key=env.get("LLM_API_KEY", ""),
            model_id=env.get("LLM_MODEL", "01-ai/Yi-1.5-9B"),
        )

    rt = PersistentIndividualRuntime(
        data_dir=data_dir,
        llm_adapter=llm,
        max_calls_per_hour=args.max_calls_hour,
        max_tokens_per_hour=args.max_tokens_hour,
    )
    if args.rollback_ckpt > 0:
        ok = rt.rollback_to_checkpoint(args.rollback_ckpt)
        print(f"Rollback to ckpt {args.rollback_ckpt}: ok={ok}")
        rt.close()
        lock.release()
        return

    srv = _start_observer_http(rt, args.host, args.port)
    stop_flag = threading.Event()

    def _sig(_signum: int, _frame: Any) -> None:
        stop_flag.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    print(f"ZeroBot-Individual-01 LIVE on http://{args.host}:{args.port} (model={llm.model_name}, data={data_dir})", flush=True)
    try:
        while not stop_flag.is_set():
            rt.step_tick(ingest_background=True)
            stop_flag.wait(timeout=max(1.0, float(args.tick_seconds)))
    finally:
        srv.shutdown()
        rt.close()
        lock.release()


if __name__ == "__main__":
    main()
