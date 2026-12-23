"""Channel-separated persistent SQLite WAL store for Round 13 (Items 2, 6, 7, 14, 17).

Strict architectural separations:
1. `ops_telemetry`: host CPU/RAM/heartbeat/maintenance records (NEVER mixed into experience retrieval unless explicitly linked).
2. `experience_events` + `experience_memories`: real individual experiences with explicit provenance & lineage.
3. `model_self_retained_items` (Mechanism D): verbatim model-authored notes/hypotheses/reconsider-later schedules — NEVER
   auto-promoted to factual experience, NEVER auto-classified as `candidate_idea` merely for being first non-duplicate text.
4. `decision_chain_log`: step-by-step causal audit (visible materials, feasible options, filtered-out items & reasons,
   actual choice, trigger_source, content_origin, consequence).
5. `backup_lineage`: exact source commit, backup UTC, cutoff seq_id/mem_id/ckpt_id, and explicit backup_type
   (`initial_hot_backup` | `post_run_replica` | `empty_db` | `single_class_removed` | `random_matched_removed`).
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Sequence


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ExperienceProvenance(str, Enum):
    NATURAL_ARRIVAL = "natural_arrival"
    EXTERNAL_FEED = "external_feed"
    LOCAL_SANDBOX_ENV = "local_sandbox_env"
    EXPERIMENTAL_BRANCH = "experimental_branch"
    MODEL_SELF_NOTE = "model_self_note"
    TOOL_RECEIPT = "tool_receipt"
    LEGACY_BACKUP_UNKNOWN = "legacy_backup_unknown"


class OutcomeBucket(str, Enum):
    """Mutually exclusive accounting buckets (Item 7)."""
    NOT_INVOKED_NO_OPPORTUNITY = "not_invoked_no_opportunity"
    NOT_INVOKED_FILTERED_OUT = "not_invoked_filtered_out"
    BUDGET_BLOCKED = "budget_blocked"
    NETWORK_FAILED = "network_failed"
    EMPTY_RETURN = "empty_return"
    MODEL_VOLUNTARY_NO_ACTION = "model_voluntary_no_action"
    POST_FILTER_INTERCEPTED = "post_filter_intercepted"
    VISIBLE_OUTPUT_RECORDED = "visible_output_recorded"
    DELEGATION_INTENT_ONLY = "delegation_intent_only"
    DELEGATION_EXECUTED_LOCAL = "delegation_executed_local"
    FORCED_DIAGNOSTIC_NO_CALL = "forced_diagnostic_no_call"


class ChannelSeparatedStore:
    """Persistent SQLite WAL store keeping ops telemetry strictly out of individual experience channels."""

    def __init__(self, db_path: str | Path, *, individual_id: str = "ZeroBot-Individual-01-R13") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.individual_id = individual_id
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=20.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self._init_schema()
        if not self.get_meta("individual_id"):
            self.set_meta("individual_id", individual_id)
            self.set_meta("born_at_utc", _utc_iso())
            self.set_meta("born_at_ts", str(time.time()))
            self.set_meta("monotonic_tick", "0")

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS r13_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ops_telemetry (
                ops_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS experience_events (
                seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                channel TEXT NOT NULL,
                source TEXT NOT NULL,
                provenance TEXT NOT NULL,
                content TEXT NOT NULL,
                idempotency_key TEXT UNIQUE,
                origin_seq_ref INTEGER,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS experience_memories (
                mem_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                kind TEXT NOT NULL,
                provenance TEXT NOT NULL,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                source_seq_ids_json TEXT NOT NULL,
                salience REAL NOT NULL DEFAULT 1.0,
                decay REAL NOT NULL DEFAULT 1.0,
                access_count INTEGER NOT NULL DEFAULT 0,
                passive_exposures INTEGER NOT NULL DEFAULT 1,
                active_selections INTEGER NOT NULL DEFAULT 0,
                outcome_value REAL NOT NULL DEFAULT 0.0,
                fingerprint TEXT NOT NULL,
                falsified INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS model_self_retained_items (
                item_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_ts REAL NOT NULL,
                updated_ts REAL NOT NULL,
                status TEXT NOT NULL,  -- retained_unclassified | reconsidered | revised | rejected | abandoned
                origin_actor TEXT NOT NULL,
                trigger_source TEXT NOT NULL,
                source_seq_ids_json TEXT NOT NULL,
                raw_model_text TEXT NOT NULL,
                reconsider_after_tick INTEGER,
                reconsider_consumed INTEGER NOT NULL DEFAULT 0,
                history_json TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS decision_chain_log (
                step_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                tick INTEGER NOT NULL,
                track TEXT NOT NULL,  -- natural_observation | branch_control | sandbox_env | queue_experiment
                mechanism TEXT NOT NULL,
                trigger_source TEXT NOT NULL,
                content_origin TEXT NOT NULL,
                outcome_bucket TEXT NOT NULL,
                visible_materials_json TEXT NOT NULL,
                feasible_options_json TEXT NOT NULL,
                filtered_out_json TEXT NOT NULL,
                actual_choice_json TEXT NOT NULL,
                consequence_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS r13_checkpoints (
                ckpt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                tick INTEGER NOT NULL,
                label TEXT NOT NULL,
                last_processed_seq_id INTEGER NOT NULL,
                state_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS r13_delegation_ledger (
                delegation_key TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                tick INTEGER NOT NULL,
                origin_actor TEXT NOT NULL,
                dispatch_status TEXT NOT NULL,
                record_json TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def get_meta(self, key: str, default: str = "") -> str:
        r = self.conn.execute("SELECT value FROM r13_meta WHERE key=?", (key,)).fetchone()
        return str(r["value"]) if r is not None else default

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO r13_meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )
        self.conn.commit()

    def advance_tick(self) -> int:
        nxt = int(self.get_meta("monotonic_tick", "0") or 0) + 1
        self.set_meta("monotonic_tick", str(nxt))
        return nxt

    def record_ops_telemetry(self, source: str, content: str, metadata: dict[str, Any] | None = None) -> int:
        """Store host/ops telemetry strictly in ops_telemetry (NEVER enters experience_memories by default)."""
        cur = self.conn.execute(
            "INSERT INTO ops_telemetry(ts, source, content, metadata_json) VALUES (?, ?, ?, ?)",
            (time.time(), source, content, json.dumps(metadata or {}, ensure_ascii=False)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def record_experience(
        self,
        *,
        channel: str,
        source: str,
        provenance: ExperienceProvenance,
        content: str,
        idempotency_key: str | None = None,
        kind: str = "experience_fact",
        salience: float = 1.0,
        origin_seq_ref: int | None = None,
        metadata: dict[str, Any] | None = None,
        ts: float | None = None,
    ) -> tuple[int, int | None, bool]:
        """Idempotently record a real experience event + memory entry."""
        t_now = time.time() if ts is None else float(ts)
        if idempotency_key:
            ex = self.conn.execute(
                "SELECT seq_id FROM experience_events WHERE idempotency_key=?", (idempotency_key,)
            ).fetchone()
            if ex is not None:
                return int(ex["seq_id"]), None, False

        cur = self.conn.execute(
            """
            INSERT INTO experience_events(ts, channel, source, provenance, content, idempotency_key, origin_seq_ref, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                t_now, channel, source, provenance.value, content, idempotency_key,
                origin_seq_ref, json.dumps(metadata or {}, ensure_ascii=False),
            ),
        )
        seq_id = int(cur.lastrowid)
        fp = hashlib.sha256(content.strip().lower().encode("utf-8")).hexdigest()[:16]
        ex_mem = self.conn.execute(
            "SELECT mem_id FROM experience_memories WHERE fingerprint=? AND kind=?",
            (fp, kind),
        ).fetchone()
        if ex_mem is not None:
            mem_id = int(ex_mem["mem_id"])
            self.conn.execute(
                "UPDATE experience_memories SET passive_exposures=passive_exposures+1, ts=? WHERE mem_id=?",
                (t_now, mem_id),
            )
        else:
            mcur = self.conn.execute(
                """
                INSERT INTO experience_memories(
                    ts, kind, provenance, source, content, source_seq_ids_json, salience, decay,
                    access_count, passive_exposures, active_selections, outcome_value, fingerprint, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1.0, 0, 1, 0, 0.0, ?, ?)
                """,
                (
                    t_now, kind, provenance.value, source, content, json.dumps([seq_id]),
                    float(salience), fp, json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )
            mem_id = int(mcur.lastrowid)
        self.conn.commit()
        return seq_id, mem_id, True

    def import_from_r11_backup_readonly(
        self,
        r11_backup_db: str | Path,
        *,
        source_commit: str,
        backup_type: str = "initial_hot_backup",
        exclude_telemetry: bool = True,
        drop_random_count: int = 0,
        random_seed: int = 1301,
    ) -> dict[str, Any]:
        """Import experiences cleanly from a read-only R11 SQLite backup, routing ops telemetry to ops_telemetry."""
        import numpy as np
        bpath = Path(r11_backup_db)
        uri = f"file:{bpath.as_posix()}?mode=ro"
        src = sqlite3.connect(uri, uri=True, timeout=10.0)
        src.row_factory = sqlite3.Row
        try:
            events = [dict(r) for r in src.execute("SELECT * FROM timeline_events ORDER BY seq_id ASC").fetchall()]
            mems = [dict(r) for r in src.execute("SELECT * FROM memories ORDER BY mem_id ASC").fetchall()]
            ckpts = [dict(r) for r in src.execute("SELECT * FROM checkpoints ORDER BY ckpt_id ASC").fetchall()]
            ideas_cnt = int(src.execute("SELECT COUNT(*) FROM open_ideas").fetchone()[0])
            src_tick = int(
                (src.execute("SELECT value FROM runtime_meta WHERE key='monotonic_tick'").fetchone() or {"value": "0"})["value"]
            )
        finally:
            src.close()

        # Optionally drop matched random events (for Item 14 single-class vs random-matched removal control!)
        drop_seq_ids: set[int] = set()
        if drop_random_count > 0 and events:
            rng = np.random.default_rng(int(random_seed))
            pick = rng.choice(len(events), size=min(int(drop_random_count), len(events)), replace=False).tolist()
            drop_seq_ids = {int(events[i]["seq_id"]) for i in pick}

        ops_routed = 0
        exp_imported = 0
        dropped = 0
        for ev in events:
            sid = int(ev["seq_id"])
            if sid in drop_seq_ids:
                dropped += 1
                continue
            ch = str(ev["channel"])
            txt = str(ev["content"])
            is_ops = (ch in ("system_telemetry", "routine")) or ("Host status at" in txt) or ("heartbeat" in txt.lower())
            if exclude_telemetry and is_ops:
                self.record_ops_telemetry(
                    source=str(ev["source"]),
                    content=txt,
                    metadata={"legacy_seq_id": sid, "legacy_channel": ch, "legacy_ts": float(ev["ts"])},
                )
                ops_routed += 1
            else:
                prov = ExperienceProvenance.EXTERNAL_FEED if ch == "public_feed" else ExperienceProvenance.LEGACY_BACKUP_UNKNOWN
                self.record_experience(
                    channel=ch,
                    source=str(ev["source"]),
                    provenance=prov,
                    content=txt,
                    idempotency_key=f"legacy_r11_seq:{sid}",
                    kind="external_feed" if ch == "public_feed" else "experience_fact",
                    salience=1.0,
                    origin_seq_ref=sid,
                    metadata={"legacy_seq_id": sid, "legacy_channel": ch},
                    ts=float(ev["ts"]),
                )
                exp_imported += 1

        lineage = {
            "source_backup_file": bpath.name,
            "source_commit": source_commit,
            "backup_type": backup_type,
            "imported_at_utc": _utc_iso(),
            "source_max_seq_id": max((int(e["seq_id"]) for e in events), default=0),
            "source_max_mem_id": max((int(m["mem_id"]) for m in mems), default=0),
            "source_max_ckpt_id": max((int(c["ckpt_id"]) for c in ckpts), default=0),
            "source_monotonic_tick": src_tick,
            "source_open_ideas_count": ideas_cnt,
            "exclude_telemetry": bool(exclude_telemetry),
            "drop_random_count": int(drop_random_count),
            "ops_telemetry_routed": ops_routed,
            "experience_events_imported": exp_imported,
            "random_dropped": dropped,
        }
        self.set_meta("backup_lineage_json", json.dumps(lineage, ensure_ascii=False))
        return lineage

    def load_factual_pool_readonly(self, limit: int = 250) -> list[dict[str, Any]]:
        """Read-only snapshot of non-quarantined, non-falsified experience memories (ZERO ops_telemetry, ZERO access mutation)."""
        rows = self.conn.execute(
            """
            SELECT * FROM experience_memories
            WHERE kind IN ('experience_fact', 'external_feed', 'tool_receipt')
              AND falsified = 0
            ORDER BY mem_id DESC LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]

    def record_model_self_retained(
        self,
        *,
        origin_actor: str,
        trigger_source: str,
        source_seq_ids: Sequence[int],
        raw_model_text: str,
        reconsider_after_tick: int | None = None,
    ) -> int:
        now = time.time()
        cur = self.conn.execute(
            """
            INSERT INTO model_self_retained_items(
                created_ts, updated_ts, status, origin_actor, trigger_source,
                source_seq_ids_json, raw_model_text, reconsider_after_tick, reconsider_consumed, history_json
            ) VALUES (?, ?, 'retained_unclassified', ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                now, now, origin_actor, trigger_source, json.dumps(list(source_seq_ids)),
                raw_model_text, reconsider_after_tick,
                json.dumps([{"ts": now, "event": "created", "trigger": trigger_source}], ensure_ascii=False),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def update_retained_status(self, item_id: int, new_status: str, note: str = "") -> None:
        row = self.conn.execute("SELECT history_json FROM model_self_retained_items WHERE item_id=?", (int(item_id),)).fetchone()
        if row is None:
            return
        hist = json.loads(str(row["history_json"]))
        hist.append({"ts": time.time(), "event": new_status, "note": note[:180]})
        self.conn.execute(
            "UPDATE model_self_retained_items SET status=?, updated_ts=?, history_json=? WHERE item_id=?",
            (new_status, time.time(), json.dumps(hist, ensure_ascii=False), int(item_id)),
        )
        self.conn.commit()

    def log_decision_chain(
        self,
        *,
        tick: int,
        track: str,
        mechanism: str,
        trigger_source: str,
        content_origin: str,
        outcome_bucket: OutcomeBucket,
        visible_materials: Any,
        feasible_options: Any,
        filtered_out: Any,
        actual_choice: Any,
        consequence: Any,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO decision_chain_log(
                ts, tick, track, mechanism, trigger_source, content_origin, outcome_bucket,
                visible_materials_json, feasible_options_json, filtered_out_json, actual_choice_json, consequence_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(), int(tick), track, mechanism, trigger_source, content_origin, outcome_bucket.value,
                json.dumps(visible_materials, ensure_ascii=False),
                json.dumps(feasible_options, ensure_ascii=False),
                json.dumps(filtered_out, ensure_ascii=False),
                json.dumps(actual_choice, ensure_ascii=False),
                json.dumps(consequence, ensure_ascii=False),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def save_checkpoint(self, tick: int, label: str, last_processed_seq_id: int, state: dict[str, Any]) -> int:
        cur = self.conn.execute(
            "INSERT INTO r13_checkpoints(ts, tick, label, last_processed_seq_id, state_json) VALUES (?, ?, ?, ?, ?)",
            (time.time(), int(tick), label, int(last_processed_seq_id), json.dumps(state, ensure_ascii=False)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def load_latest_checkpoint(self) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM r13_checkpoints ORDER BY ckpt_id DESC LIMIT 1").fetchone()
        if r is None:
            return None
        d = dict(r)
        d["state"] = json.loads(str(d.pop("state_json")))
        return d

    def summary(self) -> dict[str, Any]:
        ops_cnt = int(self.conn.execute("SELECT COUNT(*) FROM ops_telemetry").fetchone()[0])
        ev_cnt = int(self.conn.execute("SELECT COUNT(*) FROM experience_events").fetchone()[0])
        mem_cnt = int(self.conn.execute("SELECT COUNT(*) FROM experience_memories").fetchone()[0])
        ret_cnt = int(self.conn.execute("SELECT COUNT(*) FROM model_self_retained_items").fetchone()[0])
        del_cnt = int(self.conn.execute("SELECT COUNT(*) FROM r13_delegation_ledger").fetchone()[0])
        ckpt_cnt = int(self.conn.execute("SELECT COUNT(*) FROM r13_checkpoints").fetchone()[0])
        buckets = {
            str(r["outcome_bucket"]): int(r["c"])
            for r in self.conn.execute("SELECT outcome_bucket, COUNT(*) AS c FROM decision_chain_log GROUP BY outcome_bucket").fetchall()
        }
        prov = {
            str(r["provenance"]): int(r["c"])
            for r in self.conn.execute("SELECT provenance, COUNT(*) AS c FROM experience_events GROUP BY provenance").fetchall()
        }
        lineage = json.loads(self.get_meta("backup_lineage_json", "{}") or "{}")
        return {
            "individual_id": self.individual_id,
            "monotonic_tick": int(self.get_meta("monotonic_tick", "0") or 0),
            "ops_telemetry_count": ops_cnt,
            "experience_events_count": ev_cnt,
            "experience_memories_count": mem_cnt,
            "model_self_retained_count": ret_cnt,
            "delegation_ledger_count": del_cnt,
            "checkpoints_count": ckpt_cnt,
            "outcome_buckets": buckets,
            "provenance_counts": prov,
            "backup_lineage": lineage,
        }

    def close(self) -> None:
        self.conn.close()
