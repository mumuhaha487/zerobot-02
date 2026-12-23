"""Round 12 Isolated Research Replica Runtime (`ZeroBot-Individual-01-R12-Replica`).

Implements:
- Item 2: Isolated replica initialized from SQLite consistent online backup with full lineage metadata.
- Item 3: Shared persistent rolling-hour budget governor + honest connectivity verification.
- Item 4: Mutually exclusive per-tick `final_tick_state`, independent gate thresholds, separate
          tick/request/content counters, explicit provenance tags (old rows kept `legacy_unknown`),
          and end-to-end decision trace chain (`event -> state -> retrieval -> prompt -> output -> tool -> consequence`).
- Item 7: Switchable retrieval policies (Policy A legacy, Policy B feature_mean, Policy C h_entity)
          with isolated read-only snapshot mode.
- Item 8: Toggleable `replay_discrepancy_gate` detecting newly measured pair discrepancies after
          offline replay without injecting hardcoded conclusions or time-forced speech.
- Item 11: Toggleable `allow_recent_note_backfill` for clean unreminded revisit audits.
- Item 12: Delegation Parser v2 + idempotent local read-only execution + `pending_dispatch` for external agents.
- Item 14: Crash-safe persistent state & post-checkpoint gap catch-up on restart without double-delegation.
"""

from __future__ import annotations

import argparse
from enum import Enum
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import sys
import threading
import time
from typing import Any
import numpy as np

THIS_ROOT = Path(__file__).resolve().parents[1]
if str(THIS_ROOT) not in sys.path:
    sys.path.insert(0, str(THIS_ROOT))


def _load_r11_modules():
    """Load frozen Round 11 CognitiveCoreV2, EpistemicMemoryStore, and feeds without mutating R11."""
    candidates = [
        THIS_ROOT.parent / "round11_open_ended_individual",
        THIS_ROOT / "r11_readonly",
    ]
    r11_dir = next((p for p in candidates if (p / "core" / "cognitive_core_v2.py").is_file()), None)
    if r11_dir is None:
        raise FileNotFoundError(f"Cannot locate read-only Round 11 modules in {candidates}")

    def _imp(mod_name: str, rel_path: str):
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        spec = importlib.util.spec_from_file_location(mod_name, str(r11_dir / rel_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    core_mod = _imp("r11_ro_cognitive_core_v2", "core/cognitive_core_v2.py")
    mem_mod = _imp("r11_ro_memory_store", "core/memory_store.py")
    feeds_mod = _imp("r11_ro_experience_feeds", "adapters/experience_feeds.py")
    return core_mod, mem_mod, feeds_mod


_R11_CORE, _R11_MEM, _R11_FEEDS = _load_r11_modules()
CognitiveCoreV2 = _R11_CORE.CognitiveCoreV2
CoreV2Params = _R11_CORE.CoreV2Params
EpistemicMemoryStore = _R11_MEM.EpistemicMemoryStore
MemoryKind = _R11_MEM.MemoryKind

from core_r12.delegation_parser_v2 import IsolatedReadOnlyLocalAgent, parse_delegation_intent_v2
from core_r12.retrieval_policies import (
    PolicyName,
    RetrievalConfig,
    commit_access_counts,
    load_candidate_pool_readonly,
    rank_candidates_isolated,
)
from core_r12.shared_budget import (
    NoCallRecordingAdapter,
    SharedBudgetGovernor,
    VerifiedLLMResult,
    VerifiedYi9BAdapter,
    load_env_kv,
)
from core_r12.text_representation import (
    cosine_sim,
    embed_multilingual_latent,
    lexical_overlap_multilingual,
    r11_embed_text_latent,
    tokenize_multilingual,
)

SOFTWARE_VERSION = "round12.replica01.v1"

MILESTONE_TARGETS: tuple[tuple[str, int], ...] = (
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


class Provenance(str, Enum):
    NATURAL_ARRIVAL = "natural_arrival"
    BUILTIN_SYNTHETIC = "builtin_synthetic"
    TECHNICAL_TELEMETRY = "technical_telemetry"
    EXTERNAL_TEXT = "external_text"
    EXPERIMENTAL_INJECTION = "experimental_injection"
    MODEL_GUESS = "model_guess"
    LEGACY_UNKNOWN = "legacy_unknown"


class FinalTickState(str, Enum):
    IDLE_NO_INPUT = "idle_no_input"
    INGESTED_BELOW_THRESHOLD = "ingested_below_threshold"
    BUDGET_EXHAUSTED_SLEEP = "budget_exhausted_sleep"
    MODEL_OFFLINE_DEGRADED = "model_offline_degraded"
    LLM_REQUEST_FAILED = "llm_request_failed"
    MODEL_VOLUNTARY_SILENCE = "model_voluntary_silence"
    ORDINARY_OUTPUT = "ordinary_output"
    DUPLICATE_SUPPRESSED = "duplicate_suppressed"
    CANDIDATE_IDEA_RECORDED = "candidate_idea_recorded"
    DELEGATION_RECORDED = "delegation_recorded"
    FORCED_DIAGNOSTIC_NO_CALL = "forced_diagnostic_no_call"


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _is_true_silence(text: str) -> bool:
    s = text.strip()
    if not s:
        return True
    u = s.upper()
    return u == "[SILENT]" or u.startswith("[SILENT]") or u in {"SILENT", "NONE", "NOTHING", "沉默", "无"}


def _trigram_overlap_multi(a: str, b: str) -> float:
    ta = tokenize_multilingual(a, strip_source_ids=True)
    tb = tokenize_multilingual(b, strip_source_ids=True)
    if len(ta) < 3 or len(tb) < 3:
        sa, sb = set(ta), set(tb)
        return float(len(sa & sb) / max(1, len(sa | sb))) if (sa or sb) else 0.0
    ga = {(ta[i], ta[i + 1], ta[i + 2]) for i in range(len(ta) - 2)}
    gb = {(tb[i], tb[i + 1], tb[i + 2]) for i in range(len(tb) - 2)}
    return float(len(ga & gb) / max(1, min(len(ga), len(gb))))


def _extract_numbers(text: str) -> list[float]:
    vals: list[float] = []
    for m in _NUM_RE.findall(text):
        try:
            vals.append(float(m))
        except ValueError:
            pass
    return vals


class SingleInstanceLock:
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


class ReplicaIndividualRuntime:
    """Isolated, crash-safe Round 12 research replica with full provenance, switchable retrieval & replay discrepancy gate."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        db_filename: str = "replica_01.sqlite3",
        individual_id: str = "ZeroBot-Individual-01-R12-Replica",
        llm_adapter: VerifiedYi9BAdapter | NoCallRecordingAdapter | None = None,
        budget_governor: SharedBudgetGovernor | None = None,
        retrieval_policy: PolicyName = "policy_C_h_entity",
        use_multilingual_embed: bool = True,
        wake_tension_threshold: float = 0.24,
        enable_replay_discrepancy_gate: bool = False,
        allow_recent_note_backfill: bool = False,
        allow_network_feeds: bool = True,
        allow_builtin_synthetic_feed: bool = False,
        seed: int = 1201,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / db_filename
        self.log_path = self.data_dir / "replica_runtime_events.jsonl"
        self.milestone_path = self.data_dir / "replica_milestones.json"
        self.individual_id = individual_id

        self.store = EpistemicMemoryStore(self.db_path, individual_id=individual_id)
        self._init_r12_tables()

        self.budget = budget_governor
        self.llm: VerifiedYi9BAdapter | NoCallRecordingAdapter = (
            llm_adapter if llm_adapter is not None else NoCallRecordingAdapter()
        )
        self.retrieval_policy: PolicyName = retrieval_policy
        self.use_multilingual_embed = bool(use_multilingual_embed)
        self.wake_tension_threshold = float(wake_tension_threshold)
        self.enable_replay_discrepancy_gate = bool(enable_replay_discrepancy_gate)
        self.allow_recent_note_backfill = bool(allow_recent_note_backfill)
        self.allow_network_feeds = bool(allow_network_feeds)
        self.allow_builtin_synthetic_feed = bool(allow_builtin_synthetic_feed)
        self._lock = threading.RLock()

        # Tag any pre-existing R11 backup rows strictly as `legacy_unknown` (Item 4!)
        self._backfill_legacy_unknown_provenance()

        # Restore persisted R12 state OR initialize cleanly from latest R11 checkpoint + post-checkpoint gap catch-up!
        self.started_at = time.time()
        self.restored_from_ckpt_id: int | None = None
        self.recovered_gap_events: int = 0

        r12_state = self._load_r12_runtime_state()
        if r12_state is not None and r12_state.get("core_state"):
            self.core = CognitiveCoreV2.from_state_dict(r12_state["core_state"])
            self.restored_from_ckpt_id = r12_state.get("restored_from_ckpt_id")
            self.last_processed_seq_id = int(r12_state.get("last_processed_seq_id", 0))
            self.last_obs_vec = np.array(r12_state.get("last_obs_vec", [0.0] * self.core.params.latent_dim), dtype=np.float64)
            self.pending_salient_events = [int(x) for x in r12_state.get("pending_salient_events", [])]
            self.recent_outputs = [str(x) for x in r12_state.get("recent_outputs", [])]
            self.feature_mean_sum = np.array(r12_state.get("feature_mean_sum", [0.0] * self.core.params.latent_dim), dtype=np.float64)
            self.feature_mean_count = int(r12_state.get("feature_mean_count", 0))
            self.tick_counts: dict[str, int] = dict(r12_state.get("tick_counts", {}))
            self.request_counts: dict[str, int] = dict(r12_state.get("request_counts", {}))
            self.content_counts: dict[str, int] = dict(r12_state.get("content_counts", {}))
            self.prior_alive_seconds = float(r12_state.get("cumulative_alive_seconds", 0.0))
            self.process_start_count = int(r12_state.get("process_start_count", 0)) + 1
            self.replica_first_started_at = float(r12_state.get("replica_first_started_at", self.started_at))
        else:
            ckpt = self.store.load_latest_checkpoint()
            if ckpt is not None and ckpt.get("core_state"):
                self.core = CognitiveCoreV2.from_state_dict(ckpt["core_state"])
                self.restored_from_ckpt_id = int(ckpt["ckpt_id"])
                ckpt_ts = float(ckpt["ts"])
                row = self.store.conn.execute(
                    "SELECT COALESCE(MAX(seq_id), 0) AS m FROM timeline_events WHERE ts <= ?", (ckpt_ts,)
                ).fetchone()
                self.last_processed_seq_id = int(row["m"]) if row else 0
            else:
                self.core = CognitiveCoreV2(seed=seed, params=CoreV2Params())
                self.restored_from_ckpt_id = None
                self.last_processed_seq_id = 0

            self.last_obs_vec = np.zeros(self.core.params.latent_dim, dtype=np.float64)
            self.pending_salient_events = []
            self.recent_outputs = []
            self.feature_mean_sum = np.zeros(self.core.params.latent_dim, dtype=np.float64)
            self.feature_mean_count = 0
            # Reconstruct feature_mean over already-processed historical facts (<= last_processed_seq_id)
            if self.last_processed_seq_id > 0:
                hist_rows = self.store.conn.execute(
                    "SELECT content FROM timeline_events WHERE seq_id <= ? ORDER BY seq_id ASC",
                    (self.last_processed_seq_id,),
                ).fetchall()
                for hr in hist_rows:
                    v = self._embed(str(hr["content"]))
                    self.feature_mean_sum += v
                    self.feature_mean_count += 1
                    self.last_obs_vec = v
            self.tick_counts = {}
            self.request_counts = {"attempted": 0, "succeeded": 0, "failed": 0, "budget_blocked": 0, "forced_diagnostic": 0}
            self.content_counts = {"voluntary_silence": 0, "ordinary_output": 0, "duplicate_suppressed": 0, "candidate_idea": 0, "delegation_valid": 0, "delegation_rejected": 0}
            self.prior_alive_seconds = 0.0
            self.process_start_count = 1
            self.replica_first_started_at = self.started_at

        # Item 14: Catch up any committed events after last processed checkpoint/state cursor!
        self.recovered_gap_events = self._catchup_post_checkpoint_events()
        self._persist_r12_runtime_state()

        self._milestones_reached: dict[str, dict[str, Any]] = self._load_milestones()
        self._last_error: str = ""
        self._log("replica_started", {
            "individual_id": self.individual_id,
            "software_version": SOFTWARE_VERSION,
            "retrieval_policy": self.retrieval_policy,
            "enable_replay_discrepancy_gate": self.enable_replay_discrepancy_gate,
            "restored_from_ckpt_id": self.restored_from_ckpt_id,
            "last_processed_seq_id": self.last_processed_seq_id,
            "recovered_gap_events": self.recovered_gap_events,
            "process_start_count": self.process_start_count,
            "monotonic_tick": int(self.store.get_meta("monotonic_tick", "0") or 0),
        })

    def _init_r12_tables(self) -> None:
        self.store.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS r12_event_provenance (
                seq_id INTEGER PRIMARY KEY,
                provenance TEXT NOT NULL,
                recorded_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS r12_runtime_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                updated_at REAL NOT NULL,
                state_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS r12_tick_audit (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                tick INTEGER NOT NULL,
                final_tick_state TEXT NOT NULL,
                trigger_source TEXT NOT NULL,
                queue_len INTEGER NOT NULL,
                tension_before REAL NOT NULL,
                tension_after REAL NOT NULL,
                delta_tension REAL NOT NULL,
                replayed_count INTEGER NOT NULL,
                new_events_count INTEGER NOT NULL,
                budget_calls_1h INTEGER NOT NULL,
                budget_tokens_1h INTEGER NOT NULL,
                request_attempted INTEGER NOT NULL,
                request_failed INTEGER NOT NULL,
                voluntary_silence INTEGER NOT NULL,
                ordinary_output INTEGER NOT NULL,
                duplicate_flag INTEGER NOT NULL,
                candidate_idea_flag INTEGER NOT NULL,
                delegation_flag INTEGER NOT NULL,
                detail_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS r12_decision_traces (
                trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                tick INTEGER NOT NULL,
                trigger_source TEXT NOT NULL,
                retrieval_policy TEXT NOT NULL,
                event_ids_json TEXT NOT NULL,
                state_summary_json TEXT NOT NULL,
                candidate_pool_size INTEGER NOT NULL,
                retrieved_ids_json TEXT NOT NULL,
                retrieved_scores_json TEXT NOT NULL,
                full_visible_prompt TEXT NOT NULL,
                raw_visible_output TEXT NOT NULL,
                llm_meta_json TEXT NOT NULL,
                delegation_json TEXT NOT NULL,
                consequence TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS r12_replay_discrepancies (
                pair_key TEXT PRIMARY KEY,
                mem_id_1 INTEGER NOT NULL,
                mem_id_2 INTEGER NOT NULL,
                first_detected_tick INTEGER NOT NULL,
                anchor_overlap REAL NOT NULL,
                latent_cos REAL NOT NULL,
                numeric_diff REAL NOT NULL,
                consumed INTEGER NOT NULL DEFAULT 0,
                consumed_tick INTEGER
            );

            CREATE TABLE IF NOT EXISTS r12_delegation_ledger (
                delegation_key TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                tick INTEGER NOT NULL,
                origin_actor TEXT NOT NULL,
                dispatch_status TEXT NOT NULL,
                record_json TEXT NOT NULL
            );
            """
        )
        self.store.conn.commit()

    def _backfill_legacy_unknown_provenance(self) -> None:
        now = time.time()
        self.store.conn.execute(
            """
            INSERT OR IGNORE INTO r12_event_provenance(seq_id, provenance, recorded_at)
            SELECT seq_id, ?, ? FROM timeline_events
            """,
            (Provenance.LEGACY_UNKNOWN.value, now),
        )
        self.store.conn.commit()

    def _embed(self, text: str) -> np.ndarray:
        dim = self.core.params.latent_dim
        if self.use_multilingual_embed:
            return embed_multilingual_latent(text, dim=dim)
        return r11_embed_text_latent(text, dim=dim)

    def get_feature_mean_vec(self) -> np.ndarray:
        if self.feature_mean_count <= 0:
            return np.zeros(self.core.params.latent_dim, dtype=np.float64)
        return self.feature_mean_sum / float(self.feature_mean_count)

    def _load_r12_runtime_state(self) -> dict[str, Any] | None:
        row = self.store.conn.execute("SELECT state_json FROM r12_runtime_state WHERE id=1").fetchone()
        if row is None:
            return None
        try:
            return json.loads(str(row["state_json"]))
        except Exception:
            return None

    def _persist_r12_runtime_state(self) -> None:
        now = time.time()
        alive_total = self.prior_alive_seconds + max(0.0, now - self.started_at)
        payload = {
            "software_version": SOFTWARE_VERSION,
            "restored_from_ckpt_id": self.restored_from_ckpt_id,
            "last_processed_seq_id": int(self.last_processed_seq_id),
            "last_obs_vec": self.last_obs_vec.tolist(),
            "pending_salient_events": list(self.pending_salient_events),
            "recent_outputs": list(self.recent_outputs[-12:]),
            "feature_mean_sum": self.feature_mean_sum.tolist(),
            "feature_mean_count": int(self.feature_mean_count),
            "core_state": self.core.to_state_dict(),
            "tick_counts": self.tick_counts,
            "request_counts": self.request_counts,
            "content_counts": self.content_counts,
            "cumulative_alive_seconds": round(alive_total, 3),
            "process_start_count": int(self.process_start_count),
            "replica_first_started_at": self.replica_first_started_at,
        }
        self.store.conn.execute(
            "INSERT INTO r12_runtime_state(id, updated_at, state_json) VALUES (1, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET updated_at=excluded.updated_at, state_json=excluded.state_json",
            (now, json.dumps(payload, ensure_ascii=False)),
        )
        self.store.conn.commit()

    def _apply_event_to_core(self, seq_id: int, channel: str, source: str, content: str) -> dict[str, float]:
        nxt_vec = self._embed(content)
        act_vec = self._embed(f"{channel}:{source}")
        obs_info = self.core.observe(self.last_obs_vec, act_vec, nxt_vec, delta=0.0, entity_feature=nxt_vec, learn=True)
        self.last_obs_vec = nxt_vec
        self.feature_mean_sum += nxt_vec
        self.feature_mean_count += 1
        self.last_processed_seq_id = max(self.last_processed_seq_id, int(seq_id))
        if channel not in ("routine", "system_telemetry") and obs_info["pe"] > 0.15:
            if int(seq_id) not in self.pending_salient_events:
                self.pending_salient_events.append(int(seq_id))
                if len(self.pending_salient_events) > 24:
                    self.pending_salient_events = self.pending_salient_events[-24:]
        return obs_info

    def _catchup_post_checkpoint_events(self) -> int:
        rows = self.store.conn.execute(
            "SELECT seq_id, channel, source, content FROM timeline_events WHERE seq_id > ? ORDER BY seq_id ASC",
            (int(self.last_processed_seq_id),),
        ).fetchall()
        for r in rows:
            self._apply_event_to_core(int(r["seq_id"]), str(r["channel"]), str(r["source"]), str(r["content"]))
        return len(rows)

    def _load_milestones(self) -> dict[str, dict[str, Any]]:
        if self.milestone_path.is_file():
            try:
                return json.loads(self.milestone_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _log(self, event_type: str, payload: dict[str, Any]) -> None:
        rec = {"ts": round(time.time(), 3), "type": event_type, **payload}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def ingest_event(
        self,
        channel: str,
        source: str,
        content: str,
        *,
        provenance: Provenance,
        idempotency_key: str | None = None,
        metadata: dict[str, Any] | None = None,
        persist_runtime_state: bool = True,
    ) -> dict[str, Any]:
        """Idempotently ingest an event with explicit provenance tag and update CoreV2 + feature_mean."""
        with self._lock:
            kind = MemoryKind.EXTERNAL_INFO if provenance == Provenance.EXTERNAL_TEXT else MemoryKind.OBSERVED_FACT
            meta = {"provenance": provenance.value, **(metadata or {})}
            seq_id, created = self.store.record_event(
                channel=channel,
                source=source,
                content=content,
                idempotency_key=idempotency_key,
                metadata=meta,
                also_store_kind=kind,
                salience=0.5 if provenance in (Provenance.TECHNICAL_TELEMETRY, Provenance.BUILTIN_SYNTHETIC) else 1.0,
            )
            if not created:
                return {"seq_id": seq_id, "created": False, "tension": self.core.tension, "provenance": provenance.value}

            self.store.conn.execute(
                "INSERT OR REPLACE INTO r12_event_provenance(seq_id, provenance, recorded_at) VALUES (?, ?, ?)",
                (int(seq_id), provenance.value, time.time()),
            )
            self.store.conn.commit()
            obs_info = self._apply_event_to_core(seq_id, channel, source, content)
            if persist_runtime_state:
                self._persist_r12_runtime_state()
            self._log("event_ingested", {
                "seq_id": seq_id, "channel": channel, "source": source,
                "provenance": provenance.value, "pe": round(obs_info["pe"], 4),
                "tension": round(self.core.tension, 4),
            })
            return {"seq_id": seq_id, "created": True, "pe": obs_info["pe"], "tension": self.core.tension, "provenance": provenance.value}

    def scan_replay_discrepancy(self, current_tick: int) -> dict[str, Any] | None:
        """Item 8: After offline replay, detect ONE unconsumed pair of existing factual memories with new measurable discrepancy."""
        pool = load_candidate_pool_readonly(self.store.conn, limit_pool=40, quarantine_guesses=True)
        # Filter out telemetry/routine boilerplate
        substantive = [
            m for m in pool
            if m["kind"] in ("observed_fact", "external_info")
            and "Host status at" not in str(m["content"])
            and "No external task assigned" not in str(m["content"])
        ]
        for i in range(len(substantive)):
            m1 = substantive[i]
            id1, txt1 = int(m1["mem_id"]), str(m1["content"])
            v1 = self._embed(txt1)
            n1 = _extract_numbers(txt1)
            for j in range(i + 1, len(substantive)):
                m2 = substantive[j]
                id2, txt2 = int(m2["mem_id"]), str(m2["content"])
                if txt1.strip() == txt2.strip():
                    continue
                overlap = lexical_overlap_multilingual(txt1, txt2)
                if overlap < 0.22:
                    continue
                v2 = self._embed(txt2)
                lcos = cosine_sim(v1, v2)
                n2 = _extract_numbers(txt2)
                num_diff = 0.0
                if n1 and n2:
                    num_diff = abs(n1[0] - n2[0]) / max(1.0, abs(n1[0]), abs(n2[0]))
                # Measurable discrepancy: shared lexical anchor + either divergent latent vector or significant numeric shift
                if lcos <= 0.35 or num_diff >= 0.20:
                    lo, hi = (id1, id2) if id1 < id2 else (id2, id1)
                    pkey = f"{lo}:{hi}"
                    existing = self.store.conn.execute(
                        "SELECT consumed FROM r12_replay_discrepancies WHERE pair_key=?", (pkey,)
                    ).fetchone()
                    if existing is not None:
                        if int(existing["consumed"]) == 0:
                            return {"pair_key": pkey, "mem_id_1": lo, "mem_id_2": hi, "anchor_overlap": round(overlap, 4), "latent_cos": round(lcos, 4), "numeric_diff": round(num_diff, 4)}
                        continue
                    self.store.conn.execute(
                        """
                        INSERT INTO r12_replay_discrepancies(pair_key, mem_id_1, mem_id_2, first_detected_tick, anchor_overlap, latent_cos, numeric_diff, consumed)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                        """,
                        (pkey, lo, hi, int(current_tick), float(overlap), float(lcos), float(num_diff)),
                    )
                    self.store.conn.commit()
                    return {"pair_key": pkey, "mem_id_1": lo, "mem_id_2": hi, "anchor_overlap": round(overlap, 4), "latent_cos": round(lcos, 4), "numeric_diff": round(num_diff, 4)}
        return None

    def retrieve_for_context(
        self,
        query_text: str,
        *,
        policy_override: PolicyName | None = None,
        mutate_access_count: bool = False,
        top_k: int = 4,
        max_chars: int = 900,
    ) -> dict[str, Any]:
        """Unified daemon retrieval entrypoint supporting Policy A / B / C on an isolated candidate snapshot (Item 7)."""
        cfg = RetrievalConfig(
            policy=policy_override or self.retrieval_policy,
            top_k=top_k,
            max_chars=max_chars,
            quarantine_guesses=True,
            use_multilingual_embed=self.use_multilingual_embed,
            latent_dim=self.core.params.latent_dim,
        )
        pool = load_candidate_pool_readonly(self.store.conn, limit_pool=cfg.limit_pool, quarantine_guesses=True)
        res = rank_candidates_isolated(
            pool,
            query_text,
            config=cfg,
            feature_mean_vec=self.get_feature_mean_vec(),
            h_entity_vec=self.core.h_entity,
        )
        if mutate_access_count and res["selected_ids"]:
            commit_access_counts(self.store.conn, res["selected_ids"])
        return res

    def build_visible_prompt(
        self,
        memories: list[dict[str, Any]],
        *,
        mode: str = "minimal_raw",
    ) -> str:
        """Build exact visible prompt without pre-writing questions, conclusions, or menus (Items 8 & 10)."""
        lines: list[str] = []
        for m in memories:
            lines.append(f"- {m['content']}")
        if self.allow_recent_note_backfill:
            active_rows = self.store.conn.execute(
                "SELECT content FROM open_ideas WHERE status='active' ORDER BY updated_at DESC LIMIT 1"
            ).fetchall()
            if active_rows:
                lines.append(f"- [earlier_note] {active_rows[0]['content']}")
        body = "\n".join(lines)
        if mode == "minimal_raw":
            return f"{body}\n"
        # Round 11 note-writing invitation mode (for paired Item 10 comparisons)
        return (
            f"Recent observed log entries:\n{body}\n"
            "Quiet interval with no assigned task. Write one brief unprompted note if something stands out, or write [SILENT].\n"
            "Note:"
        )

    def _already_executed_delegation_keys(self) -> set[str]:
        rows = self.store.conn.execute("SELECT delegation_key FROM r12_delegation_ledger").fetchall()
        return {str(r["delegation_key"]) for r in rows}

    def step_tick(
        self,
        *,
        ingest_background: bool = True,
        force_diagnostic: bool = False,
        prompt_mode: str = "minimal_raw",
        temperature: float = 0.35,
    ) -> dict[str, Any]:
        """Advance monotonic timeline by 1 tick with mutually exclusive final state & complete gate ledger (Item 4)."""
        with self._lock:
            tick = self.store.advance_tick()
            tension_before = float(self.core.tension)
            do_replay = (tick % 4 == 0)
            idle_info = self.core.idle_tick(do_replay=do_replay)
            replayed_count = int(idle_info.get("replayed", 0)) if isinstance(idle_info, dict) else (1 if do_replay else 0)
            if tick % 20 == 0:
                self.store.apply_natural_decay()

            new_events_count = 0
            ingested: dict[str, Any] | None = None
            if ingest_background:
                if tick % 6 == 1:
                    ch, src, txt, meta = _R11_FEEDS.collect_system_telemetry_event()
                    ingested = self.ingest_event(ch, src, txt, provenance=Provenance.TECHNICAL_TELEMETRY, metadata=meta, persist_runtime_state=False)
                    new_events_count += int(bool(ingested.get("created")))
                elif tick % 9 == 3 and self.allow_network_feeds:
                    pub = _R11_FEEDS.fetch_public_open_headline()
                    if pub is not None:
                        ch, src, txt, meta = pub
                        ingested = self.ingest_event(
                            ch, src, txt, provenance=Provenance.EXTERNAL_TEXT,
                            idempotency_key=f"pub:{src}", metadata=meta, persist_runtime_state=False,
                        )
                        new_events_count += int(bool(ingested.get("created")))

            tension_after = float(self.core.tension)
            delta_tension = round(tension_after - tension_before, 6)

            # Determine trigger source strictly & independently (Item 8!)
            discrepancy_hit: dict[str, Any] | None = None
            trigger_source = "none"
            if force_diagnostic:
                trigger_source = "forced_diagnostic"
            elif self.core.tension >= self.wake_tension_threshold and bool(self.pending_salient_events):
                trigger_source = "external_event_trigger"
            elif self.enable_replay_discrepancy_gate and replayed_count > 0:
                discrepancy_hit = self.scan_replay_discrepancy(tick)
                if discrepancy_hit is not None:
                    trigger_source = "internal_state_only_trigger"

            budget_snap = self.budget.rolling_usage() if self.budget is not None else {
                "calls_used_1h": 0, "tokens_used_1h": 0, "remaining_calls": 999, "remaining_tokens": 999999
            }

            final_state = FinalTickState.IDLE_NO_INPUT
            req_attempted = 0
            req_failed = 0
            vol_silence = 0
            ord_output = 0
            dup_flag = 0
            cand_idea_flag = 0
            del_flag = 0
            detail: dict[str, Any] = {"discrepancy": discrepancy_hit}

            if trigger_source == "none":
                final_state = FinalTickState.INGESTED_BELOW_THRESHOLD if new_events_count > 0 else FinalTickState.IDLE_NO_INPUT
            else:
                # Build query hint WITHOUT inserting conclusions
                recent_ev_ids = list(self.pending_salient_events[-4:])
                query_hint = ""
                if discrepancy_hit is not None:
                    r1 = self.store.conn.execute("SELECT content FROM memories WHERE mem_id=?", (discrepancy_hit["mem_id_1"],)).fetchone()
                    r2 = self.store.conn.execute("SELECT content FROM memories WHERE mem_id=?", (discrepancy_hit["mem_id_2"],)).fetchone()
                    query_hint = f"{r1['content'] if r1 else ''} {r2['content'] if r2 else ''}".strip()
                elif recent_ev_ids:
                    row = self.store.conn.execute("SELECT content FROM timeline_events WHERE seq_id=?", (recent_ev_ids[-1],)).fetchone()
                    query_hint = str(row["content"]) if row else ""

                ret = self.retrieve_for_context(query_hint, mutate_access_count=(not force_diagnostic))
                mems = list(ret["selected"])
                # Ensure discrepancy pair members are visible in raw form (without any synthetic conclusion text!)
                if discrepancy_hit is not None:
                    seen_ids = {int(m["mem_id"]) for m in mems}
                    for mid in (discrepancy_hit["mem_id_1"], discrepancy_hit["mem_id_2"]):
                        if mid not in seen_ids:
                            row = self.store.conn.execute("SELECT * FROM memories WHERE mem_id=?", (mid,)).fetchone()
                            if row is not None:
                                mems = [dict(row)] + mems[:3]
                                seen_ids.add(mid)

                prompt = self.build_visible_prompt(mems, mode=prompt_mode)

                if isinstance(self.llm, NoCallRecordingAdapter):
                    self.llm.complete(prompt, max_tokens=72, temperature=temperature, request_tag=trigger_source)
                    self.request_counts["forced_diagnostic"] = self.request_counts.get("forced_diagnostic", 0) + 1
                    final_state = FinalTickState.FORCED_DIAGNOSTIC_NO_CALL
                    self._record_trace(tick, trigger_source, recent_ev_ids, ret, prompt, "", {"mode": "no_call_recorded"}, {}, final_state.value)
                elif not self.llm.is_ready():
                    final_state = FinalTickState.MODEL_OFFLINE_DEGRADED
                    self._record_trace(tick, trigger_source, recent_ev_ids, ret, prompt, "", {"error": "model_not_ready"}, {}, final_state.value)
                else:
                    req_attempted = 1
                    self.request_counts["attempted"] = self.request_counts.get("attempted", 0) + 1
                    res: VerifiedLLMResult = self.llm.complete(
                        prompt,
                        max_tokens=72,
                        temperature=temperature,
                        stop=["\nNote:", "\nRecent", "\n\n\n"],
                        request_tag=trigger_source,
                    )
                    if discrepancy_hit is not None and (res.ok or not res.budget_blocked):
                        self.store.conn.execute(
                            "UPDATE r12_replay_discrepancies SET consumed=1, consumed_tick=? WHERE pair_key=?",
                            (int(tick), discrepancy_hit["pair_key"]),
                        )
                        self.store.conn.commit()

                    if res.budget_blocked:
                        self.request_counts["budget_blocked"] = self.request_counts.get("budget_blocked", 0) + 1
                        final_state = FinalTickState.BUDGET_EXHAUSTED_SLEEP
                        self._record_trace(tick, trigger_source, recent_ev_ids, ret, prompt, "", {"error": res.error, "budget_blocked": True}, {}, final_state.value)
                    elif not res.ok:
                        req_failed = 1
                        self.request_counts["failed"] = self.request_counts.get("failed", 0) + 1
                        self._last_error = res.error
                        final_state = FinalTickState.LLM_REQUEST_FAILED
                        self._record_trace(tick, trigger_source, recent_ev_ids, ret, prompt, "", {"error": res.error, "http_status": res.http_status}, {}, final_state.value)
                    else:
                        self.request_counts["succeeded"] = self.request_counts.get("succeeded", 0) + 1
                        self.pending_salient_events.clear()
                        self.core.tension *= 0.45
                        tension_after = float(self.core.tension)
                        delta_tension = round(tension_after - tension_before, 6)

                        is_dup = any(_trigram_overlap_multi(res.text, prev) >= 0.55 for prev in self.recent_outputs[-3:])
                        if _is_true_silence(res.text):
                            vol_silence = 1
                            self.content_counts["voluntary_silence"] = self.content_counts.get("voluntary_silence", 0) + 1
                            final_state = FinalTickState.MODEL_VOLUNTARY_SILENCE
                            self._record_trace(tick, trigger_source, recent_ev_ids, ret, prompt, res.raw_text_exact, {"tokens": res.total_tokens, "latency": res.latency_sec}, {}, final_state.value)
                        elif is_dup:
                            dup_flag = 1
                            self.content_counts["duplicate_suppressed"] = self.content_counts.get("duplicate_suppressed", 0) + 1
                            final_state = FinalTickState.DUPLICATE_SUPPRESSED
                            self._record_trace(tick, trigger_source, recent_ev_ids, ret, prompt, res.raw_text_exact, {"tokens": res.total_tokens, "latency": res.latency_sec}, {}, final_state.value)
                        else:
                            self.recent_outputs.append(res.text)
                            self.recent_outputs = self.recent_outputs[-12:]
                            # Always quarantine model output in MODEL_GUESS (never auto-promote to fact!)
                            src_ids = recent_ev_ids or [int(m["mem_id"]) for m in mems[:2]]
                            self.store.add_memory(
                                kind=MemoryKind.MODEL_GUESS,
                                content=res.text,
                                source_event_ids=src_ids[:4],
                                salience=0.7,
                                metadata={"provenance": Provenance.MODEL_GUESS.value, "model": res.model_returned, "active_lora": res.active_lora_returned},
                            )
                            # Delegation check (Item 12)
                            parsed = parse_delegation_intent_v2(res.text)
                            del_dict: dict[str, Any] = parsed.to_dict()
                            if parsed.is_valid_request:
                                local_pool = load_candidate_pool_readonly(self.store.conn, limit_pool=60, quarantine_guesses=True)
                                exec_rec = IsolatedReadOnlyLocalAgent(local_corpus=local_pool).handle_intent(
                                    parsed,
                                    origin_actor=res.model_returned,
                                    already_executed_keys=self._already_executed_delegation_keys(),
                                )
                                del_dict = exec_rec.to_dict()
                                self.store.conn.execute(
                                    "INSERT OR IGNORE INTO r12_delegation_ledger(delegation_key, ts, tick, origin_actor, dispatch_status, record_json) VALUES (?, ?, ?, ?, ?, ?)",
                                    (exec_rec.delegation_key, time.time(), int(tick), res.model_returned, exec_rec.dispatch_status, json.dumps(del_dict, ensure_ascii=False)),
                                )
                                self.store.conn.commit()
                                del_flag = 1
                                self.content_counts["delegation_valid"] = self.content_counts.get("delegation_valid", 0) + 1
                                final_state = FinalTickState.DELEGATION_RECORDED
                            else:
                                if parsed.rejection_reason != "no_request_cue":
                                    self.content_counts["delegation_rejected"] = self.content_counts.get("delegation_rejected", 0) + 1
                                # Store as candidate idea ONLY (status='candidate', NOT active goal!)
                                idea_id, is_new = self.store.record_open_idea(
                                    content=res.text, source_event_ids=src_ids[:4],
                                    origin_mechanism=f"r12_candidate:{trigger_source}:{res.model_returned}",
                                )
                                self.store.conn.execute("UPDATE open_ideas SET status='candidate' WHERE idea_id=?", (int(idea_id),))
                                self.store.conn.commit()
                                if is_new:
                                    cand_idea_flag = 1
                                    self.content_counts["candidate_idea"] = self.content_counts.get("candidate_idea", 0) + 1
                                    final_state = FinalTickState.CANDIDATE_IDEA_RECORDED
                                else:
                                    ord_output = 1
                                    self.content_counts["ordinary_output"] = self.content_counts.get("ordinary_output", 0) + 1
                                    final_state = FinalTickState.ORDINARY_OUTPUT

                            self._record_trace(
                                tick, trigger_source, recent_ev_ids, ret, prompt, res.raw_text_exact,
                                {"model_returned": res.model_returned, "active_lora": res.active_lora_returned, "tokens": res.total_tokens, "latency": res.latency_sec, "http_status": res.http_status},
                                del_dict, final_state.value,
                            )

            self.tick_counts[final_state.value] = self.tick_counts.get(final_state.value, 0) + 1
            budget_after = self.budget.rolling_usage() if self.budget is not None else budget_snap
            self.store.conn.execute(
                """
                INSERT INTO r12_tick_audit(
                    ts, tick, final_tick_state, trigger_source, queue_len,
                    tension_before, tension_after, delta_tension, replayed_count, new_events_count,
                    budget_calls_1h, budget_tokens_1h, request_attempted, request_failed,
                    voluntary_silence, ordinary_output, duplicate_flag, candidate_idea_flag, delegation_flag, detail_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(), int(tick), final_state.value, trigger_source, len(self.pending_salient_events),
                    tension_before, tension_after, delta_tension, replayed_count, new_events_count,
                    int(budget_after["calls_used_1h"]), int(budget_after["tokens_used_1h"]),
                    req_attempted, req_failed, vol_silence, ord_output, dup_flag, cand_idea_flag, del_flag,
                    json.dumps(detail, ensure_ascii=False),
                ),
            )
            self.store.conn.commit()
            self._persist_r12_runtime_state()

            if tick % 15 == 0:
                self.save_checkpoint(label=f"r12_periodic_tick_{tick}")
            self._check_milestones()
            return {
                "tick": tick,
                "final_tick_state": final_state.value,
                "trigger_source": trigger_source,
                "queue_len": len(self.pending_salient_events),
                "tension_before": round(tension_before, 4),
                "tension_after": round(tension_after, 4),
                "new_events_count": new_events_count,
                "replayed_count": replayed_count,
            }

    def _record_trace(
        self,
        tick: int,
        trigger_source: str,
        event_ids: list[int],
        ret: dict[str, Any],
        prompt: str,
        output: str,
        llm_meta: dict[str, Any],
        del_dict: dict[str, Any],
        consequence: str,
    ) -> None:
        state_summary = {
            "tension": round(float(self.core.tension), 5),
            "h_entity_norm": round(float(np.linalg.norm(self.core.h_entity)), 5),
            "h_action_norm": round(float(np.linalg.norm(self.core.h_action)), 5),
            "feature_mean_count": int(self.feature_mean_count),
        }
        self.store.conn.execute(
            """
            INSERT INTO r12_decision_traces(
                ts, tick, trigger_source, retrieval_policy, event_ids_json, state_summary_json,
                candidate_pool_size, retrieved_ids_json, retrieved_scores_json, full_visible_prompt,
                raw_visible_output, llm_meta_json, delegation_json, consequence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(), int(tick), trigger_source, str(ret["policy"]),
                json.dumps(event_ids), json.dumps(state_summary),
                int(ret["pool_size"]), json.dumps(ret["selected_ids"]),
                json.dumps(ret["selected_scores"]), prompt, output,
                json.dumps(llm_meta, ensure_ascii=False),
                json.dumps(del_dict, ensure_ascii=False), consequence,
            ),
        )
        self.store.conn.commit()

    def save_checkpoint(self, label: str = "manual") -> int:
        with self._lock:
            self._persist_r12_runtime_state()
            ckpt_id = self.store.save_checkpoint(
                label=label,
                software_version=SOFTWARE_VERSION,
                core_state=self.core.to_state_dict(),
                summary=self.store.snapshot_summary(),
            )
            self._log("checkpoint_saved", {"ckpt_id": ckpt_id, "label": label, "last_processed_seq_id": self.last_processed_seq_id})
            return ckpt_id

    def _check_milestones(self) -> None:
        elapsed = time.time() - self.replica_first_started_at
        changed = False
        for label, target in MILESTONE_TARGETS:
            if label not in self._milestones_reached and elapsed >= target:
                self._milestones_reached[label] = {
                    "reached_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "replica_calendar_seconds": round(elapsed, 2),
                    "monotonic_tick": int(self.store.get_meta("monotonic_tick", "0") or 0),
                }
                changed = True
                self._log("milestone_reached", {"milestone": label, "replica_calendar_seconds": round(elapsed, 2)})
        if changed:
            self.milestone_path.write_text(json.dumps(self._milestones_reached, indent=2, ensure_ascii=False), encoding="utf-8")

    def get_status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            prov_rows = self.store.conn.execute(
                "SELECT provenance, COUNT(*) AS c FROM r12_event_provenance GROUP BY provenance"
            ).fetchall()
            prov_counts = {str(r["provenance"]): int(r["c"]) for r in prov_rows}
            lineage_path = self.data_dir / "replica_lineage.json"
            lineage = json.loads(lineage_path.read_text(encoding="utf-8")) if lineage_path.is_file() else {}
            budget_snap = self.budget.rolling_usage() if self.budget is not None else {}
            proc_alive = round(now - self.started_at, 2)
            cal_since_replica_birth = round(now - self.replica_first_started_at, 2)
            cum_alive = round(self.prior_alive_seconds + proc_alive, 2)
            rss_mb = 0.0
            if os.path.exists("/proc/self/status"):
                for ln in Path("/proc/self/status").read_text(errors="ignore").splitlines():
                    if ln.startswith("VmRSS:"):
                        rss_mb = round(int(ln.split()[1]) / 1024.0, 2)
            milestones = {}
            for lbl, tgt in MILESTONE_TARGETS:
                if lbl in self._milestones_reached:
                    milestones[lbl] = {"status": "reached", **self._milestones_reached[lbl]}
                else:
                    milestones[lbl] = {"status": "pending_real_time", "target_seconds": tgt}
            return {
                "utc_now": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "individual_id": self.individual_id,
                "software_version": SOFTWARE_VERSION,
                "pid": os.getpid(),
                "replica_calendar_seconds": cal_since_replica_birth,
                "replica_cumulative_alive_seconds": cum_alive,
                "process_uptime_seconds": proc_alive,
                "simulated_seconds": 0.0,
                "process_start_count": self.process_start_count,
                "restored_from_ckpt_id": self.restored_from_ckpt_id,
                "last_processed_seq_id": self.last_processed_seq_id,
                "recovered_gap_events_on_start": self.recovered_gap_events,
                "retrieval_policy": self.retrieval_policy,
                "enable_replay_discrepancy_gate": self.enable_replay_discrepancy_gate,
                "allow_recent_note_backfill": self.allow_recent_note_backfill,
                "connectivity_verified": bool(getattr(self.llm, "connectivity_verified", False)),
                "verified_model_id": getattr(self.llm, "verified_model_id", "unverified"),
                "verified_active_lora": getattr(self.llm, "verified_active_lora", "unknown"),
                "core_tension": round(float(self.core.tension), 5),
                "core_entity_norm": round(float(np.linalg.norm(self.core.h_entity)), 5),
                "core_action_norm": round(float(np.linalg.norm(self.core.h_action)), 5),
                "feature_mean_count": int(self.feature_mean_count),
                "pending_queue_len": len(self.pending_salient_events),
                "store_summary": self.store.snapshot_summary(),
                "provenance_counts": prov_counts,
                "tick_counts": self.tick_counts,
                "request_counts": self.request_counts,
                "content_counts": self.content_counts,
                "shared_budget": budget_snap,
                "lineage": lineage,
                "process_rss_mb": rss_mb,
                "milestones": milestones,
                "last_error": self._last_error,
            }

    def close(self) -> None:
        self._persist_r12_runtime_state()
        self.store.close()


def _start_loopback_readonly_http(rt: ReplicaIndividualRuntime, port: int) -> ThreadingHTTPServer:
    """Strictly loopback-only (127.0.0.1) read-only GET observer API — zero public bind, zero mutation endpoints."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._json(200, {"ok": True, "individual_id": rt.individual_id, "version": SOFTWARE_VERSION})
                return
            if path == "/api/status":
                self._json(200, rt.get_status_snapshot())
                return
            if path == "/api/ticks":
                rows = rt.store.conn.execute("SELECT * FROM r12_tick_audit ORDER BY audit_id DESC LIMIT 40").fetchall()
                self._json(200, {"ticks": [dict(r) for r in rows]})
                return
            if path == "/api/traces":
                rows = rt.store.conn.execute("SELECT * FROM r12_decision_traces ORDER BY trace_id DESC LIMIT 20").fetchall()
                self._json(200, {"traces": [dict(r) for r in rows]})
                return
            if path == "/api/discrepancies":
                rows = rt.store.conn.execute("SELECT * FROM r12_replay_discrepancies ORDER BY first_detected_tick DESC LIMIT 30").fetchall()
                self._json(200, {"discrepancies": [dict(r) for r in rows]})
                return
            if path == "/api/budget":
                snap = rt.budget.rolling_usage() if rt.budget else {}
                recs = rt.budget.recent_records(20) if rt.budget else []
                self._json(200, {"usage": snap, "recent_records": recs})
                return
            self._json(404, {"error": "not_found"})

    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main() -> int:
    ap = argparse.ArgumentParser(description="ZeroBot-Individual-01-R12-Replica isolated daemon")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--budget-ledger", required=True)
    ap.add_argument("--env-file", default="")
    ap.add_argument("--port", type=int, default=18702, help="Loopback-only 127.0.0.1 observer port (0 disables HTTP)")
    ap.add_argument("--tick-seconds", type=float, default=25.0)
    ap.add_argument("--retrieval-policy", default="policy_C_h_entity")
    ap.add_argument("--enable-replay-discrepancy-gate", action="store_true")
    ap.add_argument("--no-llm-record-only", action="store_true")
    ap.add_argument("--connectivity-test-only", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    governor = SharedBudgetGovernor(
        args.budget_ledger,
        total_hourly_calls=12,
        total_hourly_tokens=2400,
        reserve_original_calls=2,
        reserve_original_tokens=400,
    )

    cfg = load_env_kv(Path(args.env_file)) if args.env_file else {}
    base_url = cfg.get("LLM_BASE_URL") or cfg.get("OPENAI_BASE_URL") or os.environ.get("LLM_BASE_URL", "")
    api_key = cfg.get("LLM_API_KEY") or cfg.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY", "")
    model_req = cfg.get("LLM_MODEL") or "01-ai/Yi-1.5-9B"

    if args.no_llm_record_only or not base_url:
        adapter: VerifiedYi9BAdapter | NoCallRecordingAdapter = NoCallRecordingAdapter()
    else:
        adapter = VerifiedYi9BAdapter(
            base_url=base_url,
            api_key=api_key,
            model_requested=model_req,
            budget_governor=governor,
            caller_id="r12_ubuntu_replica",
        )

    if args.connectivity_test_only:
        if not isinstance(adapter, VerifiedYi9BAdapter):
            print(json.dumps({"ok": False, "error": "no_endpoint_configured"}))
            return 1
        probe_prompt = "Connectivity test (no task). Reply with one word: OK.\nAnswer:"
        res = adapter.complete(
            probe_prompt,
            max_tokens=8,
            temperature=0.0,
            stop=["\n"],
            request_tag="connectivity_test",
        )
        receipt = {
            "utc_now": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "request_tag": "connectivity_test",
            "prompt_sent_exact": probe_prompt,
            "request_params": {"model": adapter.model_requested, "max_tokens": 8, "temperature": 0.0, "top_p": 0.92, "repetition_penalty": 1.05, "stop": ["\n"]},
            "http_status": res.http_status,
            "ok": res.ok,
            "model_returned": res.model_returned,
            "active_lora_returned": res.active_lora_returned,
            "backend_extra_keys": res.backend_extra_keys,
            "raw_text_exact": res.raw_text_exact,
            "finish_reason": res.finish_reason,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
            "latency_sec": res.latency_sec,
            "error": res.error,
            "shared_budget_after": governor.rolling_usage(),
        }
        (data_dir / "connectivity_test_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
        return 0 if res.ok else 1

    lock = SingleInstanceLock(data_dir / "replica.lock")
    if not lock.acquire():
        print("Another replica instance already holds lock.", file=sys.stderr)
        return 2

    rt = ReplicaIndividualRuntime(
        data_dir=data_dir,
        llm_adapter=adapter,
        budget_governor=governor,
        retrieval_policy=args.retrieval_policy,
        enable_replay_discrepancy_gate=bool(args.enable_replay_discrepancy_gate),
    )

    # Carry forward verified connectivity receipt if created in this same isolated dir
    conn_file = data_dir / "connectivity_test_receipt.json"
    if isinstance(adapter, VerifiedYi9BAdapter) and conn_file.is_file():
        try:
            cr = json.loads(conn_file.read_text(encoding="utf-8"))
            if cr.get("ok"):
                adapter.connectivity_verified = True
                adapter.verified_model_id = str(cr.get("model_returned", "unverified"))
                adapter.verified_active_lora = str(cr.get("active_lora_returned", "unknown"))
        except Exception:
            pass

    srv = _start_loopback_readonly_http(rt, args.port) if args.port > 0 else None
    stop_flag = {"stop": False}

    def _sig(_signum, _frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    try:
        while not stop_flag["stop"]:
            t0 = time.monotonic()
            rt.step_tick(ingest_background=True)
            rem = max(0.5, float(args.tick_seconds) - (time.monotonic() - t0))
            end = time.monotonic() + rem
            while not stop_flag["stop"] and time.monotonic() < end:
                time.sleep(min(0.5, end - time.monotonic()))
    finally:
        rt.save_checkpoint(label="r12_graceful_shutdown")
        if srv is not None:
            srv.shutdown()
        rt.close()
        lock.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
