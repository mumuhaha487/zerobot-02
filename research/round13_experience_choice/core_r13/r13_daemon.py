"""Isolated Ubuntu Round 13 Daemon & Autonomous Persistent Experiment Queue Worker (Items 3–8, 18, 22).

Strictly isolated:
- Directory: `~/zerobot-individual-01-r13`
- Loopback-only read-only observer: `127.0.0.1:18703` (ZERO public admin endpoints!)
- Single authoritative budget ledger (`r13_shared_budget.sqlite3`) dynamically deducting unmodified `18702` read-only.
- Channel-separated SQLite store (`r13_individual.sqlite3`): ops telemetry NEVER mixed into experience_memories.
- Rotating logs, single-instance lock, pause/resume/safe-stop control file, in-flight crash reconciliation.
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
import signal
import sqlite3
import sys
import threading
import time
from typing import Any
import urllib.request

R13_ROOT = Path(__file__).resolve().parents[1]
if str(R13_ROOT) not in sys.path:
    sys.path.insert(0, str(R13_ROOT))

from core_r13.budget_v13 import (
    LocalBackendPriorityCoordinator,
    NoCallRecordingClientV13,
    SharedBudgetGovernorV13,
    VerifiedLLMReceipt,
    VerifiedYi9BClientV13,
    utc_now_iso,
)
from core_r13.channel_store import ChannelSeparatedStore, ExperienceProvenance, OutcomeBucket
from core_r13.delegation_v3 import IsolatedLocalReadOnlyAgentV3, parse_delegation_v3
from core_r13.persistent_queue import PersistentJobQueueV13
from core_r13.selection_mechanisms import (
    ExperienceAttentionState,
    PredictionOutcomeLearner,
    compute_corpus_idf,
    decide_mechanism_A,
    detect_model_reconsider_intent,
    format_expression_prompt,
    rank_memories_unified,
)

SOFTWARE_VERSION = "round13.daemon.v2"
MILESTONE_SECONDS = [
    ("T+10m", 600),
    ("T+30m", 1800),
    ("T+1h", 3600),
    ("T+6h", 21600),
    ("T+24h", 86400),
    ("T+72h", 259200),
    ("T+7d", 604800),
]


class SingleInstanceLockV13:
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


def _collect_host_ops_telemetry() -> tuple[str, dict[str, Any]]:
    """Collect host load & memory strictly for ops_telemetry channel (NEVER mixed into experience_memories)."""
    load_str = "na"
    try:
        l1, l5, l15 = os.getloadavg()
        load_str = f"{l1:.2f}/{l5:.2f}/{l15:.2f}"
    except Exception:
        pass
    avail_mb = -1
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("MemAvailable:"):
                avail_mb = int(ln.split()[1]) // 1024
                break
    except Exception:
        pass
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"ops_host_telemetry at {ts_str}: load={load_str}, avail_ram={avail_mb}MB", {"load": load_str, "avail_ram_mb": avail_mb}


def _fetch_real_hn_headline(seen_ids: set[str]) -> tuple[str, str, dict[str, Any]] | None:
    """Fetch ONE fresh public Hacker News title (clean title without repeating boilerplate prefix!)."""
    try:
        req = urllib.request.Request("https://hacker-news.firebaseio.com/v0/newstories.json", headers={"User-Agent": "ZeroBot-R13/1.0"})
        with urllib.request.urlopen(req, timeout=6.0) as r:
            ids = json.loads(r.read().decode("utf-8", errors="replace"))[:25]
        for sid in ids:
            key = f"hn:{sid}"
            if key in seen_ids:
                continue
            ireq = urllib.request.Request(f"https://hacker-news.firebaseio.com/v0/item/{sid}.json", headers={"User-Agent": "ZeroBot-R13/1.0"})
            with urllib.request.urlopen(ireq, timeout=6.0) as ir:
                item = json.loads(ir.read().decode("utf-8", errors="replace"))
            title = str((item or {}).get("title") or "").strip()
            if title and len(title) >= 8:
                seen_ids.add(key)
                return key, title, {"story_id": int(sid), "url_present": bool((item or {}).get("url"))}
    except Exception:
        return None
    return None


def _is_voluntary_no_action(text: str) -> bool:
    s = (text or "").strip().lower()
    if s in ("[silent]", "silent", "silent.", "[silence]", "[无]", "[沉默]", "沉默", "无需行动"):
        return True
    if s.startswith("[silent]"):
        return True
    return False


class Round13PersistentRuntime:
    """Runs Natural Observation Track + Persistent Pre-Approved Experiment Queue under ONE shared budget governor."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        budget_governor: SharedBudgetGovernorV13,
        llm_client: VerifiedYi9BClientV13 | NoCallRecordingClientV13,
        individual_id: str = "ZeroBot-Individual-01-R13",
        allow_network_feeds: bool = True,
        enable_live_llm: bool = True,
        natural_expression_format: str = "F3_natural_dialogue_turn",
        natural_policy: str = "mechanism_B_experience_attention",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.individual_id = individual_id
        self.budget = budget_governor
        self.llm = llm_client
        self.allow_network_feeds = bool(allow_network_feeds)
        self.enable_live_llm = bool(enable_live_llm)
        self.natural_expression_format = natural_expression_format
        self.natural_policy = natural_policy
        self._lock = threading.RLock()

        # Rotating log file (Item 5)
        self.logger = logging.getLogger(f"r13.{individual_id}.{id(self)}")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            rh = RotatingFileHandler(str(self.data_dir / "r13_runtime.log"), maxBytes=2_000_000, backupCount=4, encoding="utf-8")
            rh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self.logger.addHandler(rh)

        self.store = ChannelSeparatedStore(self.data_dir / "r13_individual.sqlite3", individual_id=individual_id)
        self.queue = PersistentJobQueueV13(self.data_dir / "r13_job_queue.sqlite3")
        self.control_path = self.data_dir / "control.json"
        self.milestones_path = self.data_dir / "milestones.json"

        self.started_at = time.time()
        self.born_at_ts = float(self.store.get_meta("born_at_ts", str(self.started_at)) or self.started_at)
        self.seen_external_ids: set[str] = set()
        self.recent_natural_outputs: list[str] = []
        self.natural_backoff_sec: float = 0.0
        self.last_natural_llm_tick: int = -999
        self.consecutive_errors: int = 0
        self.last_error: str = ""
        self.tick_drifts_sec: list[float] = []
        self.natural_llm_latencies_sec: list[float] = []
        self.offline_queue_decoupled: bool = True

        # Reconcile any interrupted in-flight slots & queue jobs on startup (Item 4 & Item 5!)
        self.reconciled_budget_slots = self.budget.reconcile_in_flight(stale_after_sec=90.0)
        self.reconciled_queue_jobs = self.queue.reconcile_interrupted_in_flight(stale_after_sec=90.0)

        # Restore Mechanism B & Mechanism C states from latest checkpoint if present
        ckpt = self.store.load_latest_checkpoint()
        if ckpt is not None:
            st = ckpt["state"]
            self.attention = ExperienceAttentionState.from_dict(st.get("attention", {}))
            self.predictor = PredictionOutcomeLearner.from_dict(st.get("predictor", {}))
            self.last_processed_seq_id = int(ckpt["last_processed_seq_id"])
            self.prior_alive_seconds = float(st.get("cumulative_alive_seconds", 0.0))
            self.process_start_count = int(st.get("process_start_count", 0)) + 1
            self.recent_natural_outputs = list(st.get("recent_natural_outputs", []))
            self.restored_from_ckpt_id: int | None = int(ckpt["ckpt_id"])
        else:
            self.attention = ExperienceAttentionState()
            self.predictor = PredictionOutcomeLearner()
            self.last_processed_seq_id = 0
            self.prior_alive_seconds = 0.0
            self.process_start_count = 1
            self.restored_from_ckpt_id = None

        # Catch up any committed experience_events after last checkpoint
        self.recovered_gap_events = self._catchup_experience_gap()
        self.save_checkpoint(label="startup_synced")
        self.logger.info(
            "R13 started pid=%s restored_ckpt=%s gap=%s reconciled_jobs=%s",
            os.getpid(), self.restored_from_ckpt_id, self.recovered_gap_events, len(self.reconciled_queue_jobs),
        )

    def _catchup_experience_gap(self) -> int:
        rows = self.store.conn.execute(
            "SELECT seq_id, content, provenance FROM experience_events WHERE seq_id > ? ORDER BY seq_id ASC",
            (int(self.last_processed_seq_id),),
        ).fetchall()
        if not rows:
            return 0
        pool_docs = [str(r["content"]) for r in self.store.load_factual_pool_readonly(limit=250)]
        idf = compute_corpus_idf(pool_docs)
        cur_tick = int(self.store.get_meta("monotonic_tick", "0") or 0)
        for r in rows:
            txt = str(r["content"])
            is_self = str(r["provenance"]) == ExperienceProvenance.MODEL_SELF_NOTE.value
            self.attention.record_passive_exposure(txt, is_self_output=is_self)
            if not is_self:
                # Historical catch-up uses tick=0 so stale pre-backup records do not falsely fire post-startup Mechanism C!
                self.predictor.observe_and_predict(text=txt, tick=0, idf=idf)
            self.last_processed_seq_id = max(self.last_processed_seq_id, int(r["seq_id"]))
        return len(rows)

    def read_control(self) -> dict[str, Any]:
        if self.control_path.is_file():
            try:
                return json.loads(self.control_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"paused": False, "stop_requested": False, "queue_enabled": True, "natural_llm_enabled": True}

    def save_checkpoint(self, label: str = "periodic") -> int:
        alive_total = self.prior_alive_seconds + max(0.0, time.time() - self.started_at)
        tick = int(self.store.get_meta("monotonic_tick", "0") or 0)
        state = {
            "software_version": SOFTWARE_VERSION,
            "attention": self.attention.to_dict(),
            "predictor": self.predictor.to_dict(),
            "cumulative_alive_seconds": round(alive_total, 3),
            "process_start_count": self.process_start_count,
            "recent_natural_outputs": self.recent_natural_outputs[-8:],
        }
        return self.store.save_checkpoint(tick, label, self.last_processed_seq_id, state)

    def _check_milestones(self) -> dict[str, Any]:
        ms: dict[str, Any] = {}
        if self.milestones_path.is_file():
            try:
                ms = json.loads(self.milestones_path.read_text(encoding="utf-8"))
            except Exception:
                ms = {}
        elapsed = time.time() - self.born_at_ts
        changed = False
        for name, target_sec in MILESTONE_SECONDS:
            if name not in ms and elapsed >= target_sec:
                ms[name] = {
                    "status": "reached",
                    "reached_at_utc": utc_now_iso(),
                    "real_calendar_seconds": round(elapsed, 2),
                    "monotonic_tick": int(self.store.get_meta("monotonic_tick", "0") or 0),
                }
                changed = True
        if changed or not self.milestones_path.is_file():
            self.milestones_path.write_text(json.dumps(ms, indent=2, ensure_ascii=False), encoding="utf-8")
        full = {}
        for name, target_sec in MILESTONE_SECONDS:
            full[name] = ms.get(name, {"status": "pending_real_time", "target_seconds": target_sec})
        return full

    def run_connectivity_test(self) -> dict[str, Any]:
        """Explicitly tagged connectivity test strictly separated from natural timeline & experiment batches."""
        prompt = "对方：这是一次连通性检查，不需要任务，只需回复一个词 OK。\n我："
        receipt = self.llm.complete(
            prompt,
            max_tokens=10,
            temperature=0.0,
            stop=["\n对方：", "\n我：", "<|im_end|>"],
            request_tag="r13_connectivity_test",
            expression_format="F3_natural_dialogue_turn",
            job_id="connectivity_test",
        )
        out = {
            "utc_now": utc_now_iso(),
            "receipt": receipt.to_dict(),
            "budget_after": self.budget.rolling_usage(),
        }
        (self.data_dir / "connectivity_test_receipt.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return out

    def step_natural_tick(self, *, ingest_background: bool = True) -> dict[str, Any]:
        """Advance Track 1 (Natural Observation) by 1 wall-clock tick with full decision-chain accounting."""
        with self._lock:
            ctrl = self.read_control()
            tick = self.store.advance_tick()
            ops_recorded = 0
            exp_recorded = 0
            new_exp_txt = ""
            new_exp_seq: int | None = None

            if ingest_background:
                # Ops telemetry goes ONLY into ops_telemetry (Item 14 channel separation!)
                if tick % 6 == 1:
                    otxt, ometa = _collect_host_ops_telemetry()
                    self.store.record_ops_telemetry("local_host", otxt, ometa)
                    ops_recorded = 1
                # Real public external feed enters experience channel (clean title, no boilerplate prefix!)
                if tick % 9 == 3 and self.allow_network_feeds:
                    hn = _fetch_real_hn_headline(self.seen_external_ids)
                    if hn is not None:
                        hkey, htitle, hmeta = hn
                        seq_id, _, created = self.store.record_experience(
                            channel="public_feed",
                            source=hkey,
                            provenance=ExperienceProvenance.EXTERNAL_FEED,
                            content=htitle,
                            idempotency_key=f"ext:{hkey}",
                            kind="external_feed",
                            metadata=hmeta,
                        )
                        if created:
                            exp_recorded = 1
                            new_exp_txt = htitle
                            new_exp_seq = seq_id

            pool = self.store.load_factual_pool_readonly(limit=250)
            pool_docs = [str(m["content"]) for m in pool]
            idf = compute_corpus_idf(pool_docs)

            pred_info = None
            if exp_recorded and new_exp_txt:
                self.attention.record_passive_exposure(new_exp_txt, is_self_output=False)
                pred_info = self.predictor.observe_and_predict(text=new_exp_txt, tick=tick, idf=idf)
                if new_exp_seq is not None:
                    self.last_processed_seq_id = max(self.last_processed_seq_id, new_exp_seq)

            # Decide whether natural track requests an opportunity (Mechanism D due reconsideration -> Mechanism C -> Mechanism A)
            trigger_source = "none"
            mechanism_used = "none"
            due_item = self.store.conn.execute(
                "SELECT * FROM model_self_retained_items WHERE reconsider_after_tick IS NOT NULL AND reconsider_after_tick <= ? AND reconsider_consumed=0 ORDER BY item_id ASC LIMIT 1",
                (tick,),
            ).fetchone()
            comp_c = self.predictor.compete_and_decide(tick=tick)
            opp_a = decide_mechanism_A(tick=tick, mode="fixed_cron_opportunity", period=72)  # 1 content-agnostic check / 30 min

            if due_item is not None:
                trigger_source = "mechanism_D_reconsider_due"
                mechanism_used = "mechanism_D"
            elif comp_c["action"] == "inspect_topic":
                trigger_source = "mechanism_C_info_gain"
                mechanism_used = "mechanism_C"
            elif opp_a["grant_opportunity"]:
                trigger_source = opp_a["trigger_source"]
                mechanism_used = "mechanism_A"

            # Always compute candidate retrieval shadow ranking for decision-chain audit (Item 6 & Item 8!)
            q_hint = new_exp_txt or (str(pool[0]["content"]) if pool else "")
            ranked = rank_memories_unified(
                pool, query_text=q_hint, policy=self.natural_policy, attention_state=self.attention, top_k=4, max_chars=900
            )
            selected_lines = [str(m["content"]) for m in ranked["selected"]]
            prompt, stops, is_induced = format_expression_prompt(
                selected_lines, fmt=self.natural_expression_format, language="en" if selected_lines and all(ord(ch) < 128 for ch in selected_lines[0][:20]) else "zh"
            )

            # Shadow non-wake check on sampled quiet ticks (Item 8: zero writeback, zero LLM call)
            if trigger_source == "none":
                bucket = OutcomeBucket.NOT_INVOKED_NO_OPPORTUNITY
                if tick % 30 == 0 and selected_lines:
                    self.store.log_decision_chain(
                        tick=tick,
                        track="natural_observation",
                        mechanism="non_wake_shadow_audit",
                        trigger_source="none_sampled_shadow",
                        content_origin="experience_memories_readonly",
                        outcome_bucket=OutcomeBucket.FORCED_DIAGNOSTIC_NO_CALL,
                        visible_materials=selected_lines,
                        feasible_options=["no_call_shadow_only"],
                        filtered_out=ranked["filtered_out_top"],
                        actual_choice={"would_prompt_sha": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16], "is_induced": is_induced},
                        consequence={"writeback": False, "comp_c": comp_c},
                    )
                else:
                    self.store.log_decision_chain(
                        tick=tick,
                        track="natural_observation",
                        mechanism="none",
                        trigger_source="none",
                        content_origin="none",
                        outcome_bucket=bucket,
                        visible_materials={"ops_recorded": ops_recorded, "exp_recorded": exp_recorded},
                        feasible_options=["do_nothing", "grant_opportunity"],
                        filtered_out=[{"reason": "no_trigger_met", "comp_c_action": comp_c["action"]}],
                        actual_choice={"action": "do_nothing"},
                        consequence={"pred_info": pred_info},
                    )
                if tick % 15 == 0:
                    self.save_checkpoint(label=f"periodic_tick_{tick}")
                self._check_milestones()
                return {"tick": tick, "trigger_source": "none", "outcome_bucket": bucket.value, "ops_recorded": ops_recorded, "exp_recorded": exp_recorded}

            # If natural LLM is disabled, paused, in cooldown spacing, or pool empty -> record exact filtering reason!
            natural_cooldown = (tick - self.last_natural_llm_tick) < 24
            if (not self.enable_live_llm) or (not ctrl.get("natural_llm_enabled", True)) or ctrl.get("paused") or (not selected_lines) or natural_cooldown:
                bucket = OutcomeBucket.NOT_INVOKED_FILTERED_OUT
                reason = "natural_min_interval_spacing" if natural_cooldown else "paused_or_llm_disabled_or_empty_pool"
                self.store.log_decision_chain(
                    tick=tick, track="natural_observation", mechanism=mechanism_used, trigger_source=trigger_source,
                    content_origin="experience_memories_readonly", outcome_bucket=bucket,
                    visible_materials=selected_lines, feasible_options=["invoke_9b", "skip"],
                    filtered_out=[{"reason": reason}],
                    actual_choice={"action": "skipped"}, consequence={},
                )
                return {"tick": tick, "trigger_source": trigger_source, "outcome_bucket": bucket.value}

            # Prepare natural 9B call inside lock, then RELEASE lock across network HTTP I/O (Amendment 01 Item 1!)
            if due_item is not None:
                self.store.conn.execute("UPDATE model_self_retained_items SET reconsider_consumed=1 WHERE item_id=?", (int(due_item["item_id"]),))
                self.store.conn.commit()
            call_args = (prompt, stops, trigger_source, mechanism_used, ranked, is_induced, tick)

        # Execute real 9B natural observation opportunity OUTSIDE self._lock (zero status/observer stall!)
        p_call, s_call, trig_call, mech_call, rnk_call, ind_call, tick_call = call_args
        receipt = self.llm.complete(
            p_call, max_tokens=72, temperature=0.35, stop=s_call,
            request_tag=f"natural_{trig_call}", expression_format=self.natural_expression_format,
        )
        with self._lock:
            if not receipt.budget_blocked:
                self.last_natural_llm_tick = tick_call
                if receipt.latency_sec > 0:
                    self.natural_llm_latencies_sec.append(round(float(receipt.latency_sec), 3))
                    self.natural_llm_latencies_sec = self.natural_llm_latencies_sec[-30:]
            outcome_bucket, consequence = self._process_llm_receipt(
                tick=tick_call, track="natural_observation", mechanism=mech_call,
                trigger_source=trig_call, ranked=rnk_call, prompt=p_call, receipt=receipt, is_induced=ind_call,
            )
            if tick_call % 15 == 0:
                self.save_checkpoint(label=f"periodic_tick_{tick_call}")
            self._check_milestones()
            return {"tick": tick_call, "trigger_source": trig_call, "outcome_bucket": outcome_bucket.value, "consequence": consequence}

    def _process_llm_receipt(
        self,
        *,
        tick: int,
        track: str,
        mechanism: str,
        trigger_source: str,
        ranked: dict[str, Any],
        prompt: str,
        receipt: VerifiedLLMReceipt,
        is_induced: bool,
    ) -> tuple[OutcomeBucket, dict[str, Any]]:
        selected_lines = [str(m["content"]) for m in ranked["selected"]]
        if receipt.budget_blocked:
            bucket = OutcomeBucket.BUDGET_BLOCKED
            consequence = {"error": receipt.error}
        elif receipt.network_failed or (not receipt.ok):
            bucket = OutcomeBucket.NETWORK_FAILED
            self.last_error = receipt.error
            consequence = {"error": receipt.error, "http_status": receipt.http_status}
        elif receipt.empty_return:
            bucket = OutcomeBucket.EMPTY_RETURN
            consequence = {"tokens": receipt.total_tokens}
        elif _is_voluntary_no_action(receipt.text):
            bucket = OutcomeBucket.MODEL_VOLUNTARY_NO_ACTION
            consequence = {"raw_text": receipt.raw_text_exact, "tokens": receipt.total_tokens}
        else:
            # Check exact duplicate against recent natural outputs (without hiding raw text!)
            is_dup = any(receipt.text.strip() == prev.strip() for prev in self.recent_natural_outputs[-4:])
            if is_dup:
                bucket = OutcomeBucket.POST_FILTER_INTERCEPTED
                consequence = {"reason": "exact_duplicate_recent_output", "raw_text": receipt.raw_text_exact, "tokens": receipt.total_tokens}
            else:
                self.recent_natural_outputs.append(receipt.text)
                self.recent_natural_outputs = self.recent_natural_outputs[-8:]
                parsed = parse_delegation_v3(receipt.text)
                if parsed.is_valid_request:
                    pool = self.store.load_factual_pool_readonly(limit=80)
                    existing_keys = {str(r["delegation_key"]) for r in self.store.conn.execute("SELECT delegation_key FROM r13_delegation_ledger").fetchall()}
                    drec = IsolatedLocalReadOnlyAgentV3(local_corpus=pool).dispatch(
                        parsed, origin_actor=receipt.model_returned, already_executed_keys=existing_keys
                    )
                    self.store.conn.execute(
                        "INSERT OR IGNORE INTO r13_delegation_ledger(delegation_key, ts, tick, origin_actor, dispatch_status, record_json) VALUES (?, ?, ?, ?, ?, ?)",
                        (drec.delegation_key, time.time(), int(tick), receipt.model_returned, drec.dispatch_status, json.dumps(drec.to_dict(), ensure_ascii=False)),
                    )
                    self.store.conn.commit()
                    bucket = OutcomeBucket.DELEGATION_EXECUTED_LOCAL if drec.dispatch_status == "executed_local_readonly" else OutcomeBucket.DELEGATION_INTENT_ONLY
                    consequence = {"delegation": drec.to_dict(), "tokens": receipt.total_tokens}
                else:
                    reconsider_tick = (tick + 12) if detect_model_reconsider_intent(receipt.text) else None
                    item_id = self.store.record_model_self_retained(
                        origin_actor=receipt.model_returned,
                        trigger_source=trigger_source,
                        source_seq_ids=ranked["selected_ids"][:4],
                        raw_model_text=receipt.raw_text_exact,
                        reconsider_after_tick=reconsider_tick,
                    )
                    # Record output cleanly as VISIBLE_OUTPUT_RECORDED (never auto-inflated to "candidate_idea"!)
                    bucket = OutcomeBucket.VISIBLE_OUTPUT_RECORDED
                    consequence = {"retained_item_id": item_id, "reconsider_after_tick": reconsider_tick, "tokens": receipt.total_tokens, "raw_text": receipt.raw_text_exact}

        self.store.log_decision_chain(
            tick=tick,
            track=track,
            mechanism=mechanism,
            trigger_source=trigger_source,
            content_origin="model_visible_output" if receipt.ok else "no_model_output",
            outcome_bucket=bucket,
            visible_materials={"selected_ids": ranked["selected_ids"], "selected_lines": selected_lines, "prompt_sent_exact": prompt, "is_induced": is_induced},
            feasible_options=["express", "voluntary_silence", "delegate"],
            filtered_out=ranked["filtered_out_top"],
            actual_choice={"raw_output": receipt.raw_text_exact, "model_returned": receipt.model_returned, "active_lora": receipt.active_lora_returned, "latency_sec": receipt.latency_sec, "slot_id": receipt.slot_id},
            consequence=consequence,
        )
        return bucket, consequence

    def step_queue_once(self) -> dict[str, Any]:
        """Claim and execute AT MOST ONE pre-approved queued 9B experiment job if rolling shared budget permits."""
        with self._lock:
            ctrl = self.read_control()
            if ctrl.get("paused") or (not ctrl.get("queue_enabled", True)) or (not self.enable_live_llm):
                return {"ran": False, "reason": "queue_paused_or_disabled"}

            usage = self.budget.rolling_usage()
            # Reserve at least 1 call / 220 tokens for natural observation unless explicitly overridden (Item 10!)
            reserve_nat_calls = 1 if (ctrl.get("natural_llm_enabled", True) and not ctrl.get("queue_use_last_slot", False)) else 0
            reserve_nat_toks = 220 if reserve_nat_calls > 0 else 0
            if (usage["remaining_calls_for_r13"] - reserve_nat_calls) <= 0 or (usage["remaining_tokens_for_r13"] - reserve_nat_toks) < 160:
                return {"ran": False, "reason": "waiting_for_rolling_budget_or_natural_reserve", "budget": usage}

            job = self.queue.claim_next_pending()
            if job is None:
                return {"ran": False, "reason": "queue_empty"}

            p = job["payload"]
            prompt = str(p["prompt_sent_exact"])
            stops = list(p.get("stop_sequences") or ["<|endoftext|>", "<|im_end|>", "<|im_start|>"])
            temp = float(p.get("temperature", 0.0))
            max_tok = int(p.get("max_tokens", 80))

            receipt = self.llm.complete(
                prompt,
                max_tokens=max_tok,
                temperature=temp,
                stop=stops,
                request_tag=f"queue:{job['batch_id']}:{job['condition']}",
                expression_format=str(job["expression_format"]),
                job_id=str(job["job_id"]),
            )
            if receipt.budget_blocked:
                # Safe to put back to pending because ZERO network call was sent
                self.queue.mark_deferred_back_to_pending(job["job_id"], note=receipt.error)
                return {"ran": False, "reason": "budget_blocked_at_reserve", "job_id": job["job_id"]}

            # Immediate per-call disk flush!
            jstatus = "done" if receipt.ok else "failed"
            parsed_del = parse_delegation_v3(receipt.text) if receipt.ok else None
            del_rec = None
            if parsed_del is not None and parsed_del.is_valid_request:
                corpus_for_tool = [{"content": ln} for ln in p.get("local_corpus_lines", [])]
                del_rec = IsolatedLocalReadOnlyAgentV3(local_corpus=corpus_for_tool).dispatch(
                    parsed_del, origin_actor=receipt.model_returned
                ).to_dict()

            full_rec = {
                "utc_completed": utc_now_iso(),
                "receipt": receipt.to_dict(),
                "voluntary_no_action": _is_voluntary_no_action(receipt.text) if receipt.ok else False,
                "delegation_parsed": parsed_del.to_dict() if parsed_del else None,
                "delegation_execution": del_rec,
            }
            self.queue.record_job_result(
                job_id=job["job_id"],
                status=jstatus,
                budget_slot_id=receipt.slot_id,
                receipt=full_rec,
                notes=receipt.error or f"ok:{receipt.total_tokens}tok:{receipt.latency_sec}s",
            )
            self.logger.info(
                "Queue job=%s batch=%s status=%s tok=%s lat=%.2fs",
                job["job_id"], job["batch_id"], jstatus, receipt.total_tokens, receipt.latency_sec,
            )
            return {"ran": True, "job_id": job["job_id"], "batch_id": job["batch_id"], "status": jstatus, "tokens": receipt.total_tokens}

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            conn_verified = bool(getattr(self.llm, "connectivity_verified", False))
            ver_model = str(getattr(self.llm, "verified_model_id", "unverified"))
            ver_lora = str(getattr(self.llm, "verified_active_lora", "unknown"))
            conn_file = self.data_dir / "connectivity_test_receipt.json"
            if (not conn_verified) and conn_file.is_file():
                try:
                    cobj = json.loads(conn_file.read_text(encoding="utf-8"))
                    crec = cobj.get("receipt", {})
                    if crec.get("ok"):
                        conn_verified = True
                        ver_model = str(crec.get("model_returned", "unknown"))
                        ver_lora = str(crec.get("active_lora_returned", "unknown"))
                except Exception:
                    pass
            return {
                "utc_now": utc_now_iso(),
                "software_version": SOFTWARE_VERSION,
                "individual_id": self.individual_id,
                "pid": os.getpid(),
                "real_calendar_seconds": round(now - self.born_at_ts, 2),
                "real_process_alive_seconds": round(now - self.started_at, 2),
                "cumulative_alive_seconds": round(self.prior_alive_seconds + max(0.0, now - self.started_at), 2),
                "simulated_seconds": 0.0,
                "process_start_count": self.process_start_count,
                "restored_from_ckpt_id": self.restored_from_ckpt_id,
                "last_processed_seq_id": self.last_processed_seq_id,
                "recovered_gap_events": self.recovered_gap_events,
                "reconciled_budget_slots": len(self.reconciled_budget_slots),
                "reconciled_queue_jobs": len(self.reconciled_queue_jobs),
                "connectivity_verified": conn_verified,
                "verified_model_id": ver_model,
                "verified_active_lora": ver_lora,
                "natural_policy": self.natural_policy,
                "natural_expression_format": self.natural_expression_format,
                "offline_queue_decoupled": self.offline_queue_decoupled,
                "natural_clock_telemetry": {
                    "samples": len(self.tick_drifts_sec),
                    "recent_tick_drifts_sec": self.tick_drifts_sec[-12:],
                    "mean_abs_tick_drift_sec": round(sum(abs(x) for x in self.tick_drifts_sec) / len(self.tick_drifts_sec), 3) if self.tick_drifts_sec else 0.0,
                    "max_abs_tick_drift_sec": round(max(abs(x) for x in self.tick_drifts_sec), 3) if self.tick_drifts_sec else 0.0,
                    "natural_llm_latencies_sec": self.natural_llm_latencies_sec[-10:],
                    "mean_natural_llm_latency_sec": round(sum(self.natural_llm_latencies_sec) / len(self.natural_llm_latencies_sec), 3) if self.natural_llm_latencies_sec else 0.0,
                },
                "control": self.read_control(),
                "store_summary": self.store.summary(),
                "queue_stats": self.queue.stats(),
                "shared_budget": self.budget.rolling_usage(),
                "milestones": self._check_milestones(),
                "last_error": self.last_error,
            }

    def close(self) -> None:
        with self._lock:
            self.save_checkpoint(label="graceful_shutdown")
            self.store.close()
            self.queue.close()


def _start_readonly_http(runtime: Round13PersistentRuntime, port: int) -> ThreadingHTTPServer:
    """Strictly loopback (127.0.0.1) read-only HTTP observer — ZERO write/admin endpoints."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"ok": True, "utc_now": utc_now_iso(), "pid": os.getpid(), "version": SOFTWARE_VERSION})
            elif path == "/api/status":
                self._send_json(200, runtime.get_status())
            elif path == "/api/budget":
                self._send_json(200, {"usage": runtime.budget.rolling_usage(), "recent_records": runtime.budget.recent_records(40)})
            elif path == "/api/queue":
                self._send_json(200, runtime.queue.stats())
            elif path == "/api/jobs":
                self._send_json(200, {"jobs": runtime.queue.list_jobs(limit=200)})
            elif path == "/api/decisions":
                rows = runtime.store.conn.execute("SELECT * FROM decision_chain_log ORDER BY step_id DESC LIMIT 50").fetchall()
                self._send_json(200, {"decisions": [dict(r) for r in rows]})
            elif path == "/api/events":
                rows = runtime.store.conn.execute("SELECT * FROM experience_events ORDER BY seq_id DESC LIMIT 40").fetchall()
                self._send_json(200, {"events": [dict(r) for r in rows]})
            elif path == "/api/retained":
                rows = runtime.store.conn.execute("SELECT * FROM model_self_retained_items ORDER BY item_id DESC LIMIT 40").fetchall()
                self._send_json(200, {"retained": [dict(r) for r in rows]})
            elif path == "/api/milestones":
                self._send_json(200, runtime._check_milestones())
            else:
                self._send_json(404, {"error": "not_found"})

    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def main() -> int:
    parser = argparse.ArgumentParser(description="ZeroBot-02 Round 13 Isolated Daemon & Persistent Queue Worker")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--budget-ledger", required=True)
    parser.add_argument("--sibling-r12-budget", default="")
    parser.add_argument("--original-status-url", default="http://127.0.0.1:18701/api/status")
    parser.add_argument("--env-file", default="")
    parser.add_argument("--port", type=int, default=18703)
    parser.add_argument("--tick-seconds", type=float, default=25.0)
    parser.add_argument("--no-live-llm", action="store_true")
    parser.add_argument("--connectivity-test", action="store_true")
    parser.add_argument("--enqueue-manifest", default="")
    parser.add_argument("--import-r11-backup", default="")
    parser.add_argument("--source-commit", default="f251bf76fbda6665a9494d2b564520742143ca4b")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    gov = SharedBudgetGovernorV13(
        args.budget_ledger,
        sibling_r12_budget_db=args.sibling_r12_budget or None,
        original_status_url=args.original_status_url or None,
    )

    if args.enqueue_manifest:
        q = PersistentJobQueueV13(data_dir / "r13_job_queue.sqlite3")
        manifest = json.loads(Path(args.enqueue_manifest).read_text(encoding="utf-8"))
        added = 0
        for item in manifest.get("jobs", []):
            if q.enqueue(
                job_id=item["job_id"],
                batch_id=item["batch_id"],
                group_id=item["group_id"],
                code_version=item.get("code_version", SOFTWARE_VERSION),
                sample_id=item["sample_id"],
                condition=item["condition"],
                expression_format=item.get("expression_format", "F3_natural_dialogue_turn"),
                priority=int(item.get("priority", 100)),
                payload=item["payload"],
                next_step=item.get("next_step", ""),
            ):
                added += 1
        print(json.dumps({"enqueued": added, "stats": q.stats()}, ensure_ascii=False))
        q.close()
        return 0

    if args.import_r11_backup:
        st = ChannelSeparatedStore(data_dir / "r13_individual.sqlite3")
        lin = st.import_from_r11_backup_readonly(args.import_r11_backup, source_commit=args.source_commit, exclude_telemetry=True)
        print(json.dumps(lin, ensure_ascii=False))
        st.close()
        return 0

    priority_coord = LocalBackendPriorityCoordinator(data_dir / "natural_priority.flag")
    llm: VerifiedYi9BClientV13 | NoCallRecordingClientV13
    if args.no_live_llm or not args.env_file or not Path(args.env_file).is_file():
        llm = NoCallRecordingClientV13()
    else:
        llm = VerifiedYi9BClientV13.from_env_file(
            args.env_file, budget_governor=gov, priority_coordinator=priority_coord, caller_id="r13_ubuntu_natural_daemon"
        )

    if args.connectivity_test:
        # Strictly isolated from natural timeline DB & checkpoints (safe even while daemon is running!)
        prompt = "对方：这是一次连通性检查，不需要任务，只需回复一个词 OK。\n我："
        receipt = llm.complete(
            prompt,
            max_tokens=10,
            temperature=0.0,
            stop=["\n对方：", "\n我：", "<|im_end|>"],
            request_tag="r13_connectivity_test",
            expression_format="F3_natural_dialogue_turn",
            job_id="connectivity_test",
        )
        out = {
            "utc_now": utc_now_iso(),
            "receipt": receipt.to_dict(),
            "budget_after": gov.rolling_usage(),
        }
        (data_dir / "connectivity_test_receipt.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    lock = SingleInstanceLockV13(data_dir / "r13_daemon.lock")
    if not lock.acquire():
        print("Another Round 13 daemon instance holds the lock; exiting cleanly.", file=sys.stderr)
        return 2

    rt = Round13PersistentRuntime(
        data_dir,
        budget_governor=gov,
        llm_client=llm,
        allow_network_feeds=True,
        enable_live_llm=not args.no_live_llm,
    )
    srv = _start_readonly_http(rt, port=args.port)
    stop_flag = {"stop": False}

    def _on_sig(signum: int, _frame: Any) -> None:
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    tick_interval = max(2.0, float(args.tick_seconds))
    next_tick_at = time.time()
    try:
        while not stop_flag["stop"]:
            ctrl = rt.read_control()
            if ctrl.get("stop_requested"):
                break
            now_tick = time.time()
            drift = round(now_tick - next_tick_at, 3)
            with rt._lock:
                rt.tick_drifts_sec.append(drift)
                rt.tick_drifts_sec = rt.tick_drifts_sec[-60:]
            try:
                # Amendment 01 (v2): Natural observation ONLY — offline queue runs in dedicated zerobot-r13-offline-worker.service!
                rt.step_natural_tick(ingest_background=True)
                rt.consecutive_errors = 0
            except Exception as exc:
                rt.consecutive_errors += 1
                rt.last_error = f"{type(exc).__name__}: {str(exc)[:140]}"
                rt.logger.exception("Natural tick loop exception #%d", rt.consecutive_errors)
                time.sleep(min(120.0, 5.0 * (2 ** min(4, rt.consecutive_errors))))
            next_tick_at = max(time.time() + 0.5, next_tick_at + tick_interval)
            while (not stop_flag["stop"]) and (time.time() < next_tick_at):
                time.sleep(min(1.0, max(0.05, next_tick_at - time.time())))
    finally:
        srv.shutdown()
        rt.close()
        lock.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
