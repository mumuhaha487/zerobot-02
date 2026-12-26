"""Runtime orchestrating read-only public web experiences, isolated subject KV/SNN,
explicit out-of-band requests/receipts, versioned works, and pause/resume/stop controls.

Design guarantees:
- Private model prose is NEVER scanned for keywords, URLs, or requests, and NEVER executes actions.
- Manual browsing lane and team diagnostic inbox (e.g. manual relay tests) NEVER feed into subject memory.
- Cold-start encounters log both selected and unselected candidates (using persisted RNG, no topic/reward bias).
- Non-forced opportunity gate read-only reuses `island_free_life.free_engine.FreeLifeRunner`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
import secrets
import sys
import threading
import time
from typing import Any
import urllib.parse

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
FREE_ROOT = R14_ROOT / "island_free_life"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(FREE_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from free_engine import (  # type: ignore
    SAMPLING_NATIVE,
    FreeLifeRunner,
    FreeLifeStore,
    _assoc_to_arrays,
    make_free_config,
)
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from scene_memory import CenteredDeltaState  # type: ignore

from internet_store import InternetStore, utc_now
from release_gate_r6 import classify_stop_cause
from web_fetcher import (
    DEFAULT_VIEWPORT_CHARS,
    PUBLIC_SOURCES,
    FetchBlockedError,
    PublicSource,
    PublicWebFetcher,
    compute_text_diff,
    compute_unseen_intervals,
    merge_intervals,
    parse_html_page,
    parse_rss_or_atom,
    slice_exact_segment,
    slice_viewport,
)

# Natural-language independent request channel note (documentation only; NOT fed into models as prompt/task).
INDEPENDENT_REQUEST_CHANNEL_SPEC = (
    "如需向助手递交查证请求，必须通过独立的带外自然语言请求通道单独提交原文并附有效运行绑定授权凭据；"
    "私下思考文字、引用/假设、网页正文、网友留言或调用者自填布尔标记绝不会自动转发或视作授权。"
)
MISSING_HOP_BASE9B_NOTE = "model_emitted_out_of_band_channel_not_present_on_base_9b_decoding"
VALID_PHYSICAL_ACTIONS = frozenset({
    "assistant_query",
    "continue_reading",
    "revisit_reading",
    "retract_reading",
    "retract_request",
})


class IslandInternetRuntime:
    """Cohesive coordinator for public web reading + optional continuous subject model."""

    def __init__(
        self,
        home_dir: str | Path,
        *,
        fetcher: PublicWebFetcher | None = None,
        rng_seed: int = 1402026,
        control_signal_file: str | Path | None = None,
    ) -> None:
        self.home_dir = Path(home_dir).resolve()
        self.home_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir = self.home_dir / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.subject_dir = self.home_dir / "subject"
        self.control_signal_file = Path(control_signal_file).resolve() if control_signal_file else None
        self.store = InternetStore(self.home_dir / "internet.sqlite3")
        self.fetcher = fetcher or PublicWebFetcher()

        saved_rng = self.store.get_state("serendipity_rng_state")
        if saved_rng:
            bg = np.random.PCG64()
            bg.state = json.loads(saved_rng)
            self._rng = np.random.Generator(bg)
        else:
            self._rng = np.random.Generator(np.random.PCG64(int(rng_seed)))
            self._persist_rng()

        self._candidate_pool: list[dict[str, Any]] = self._load_candidates()
        self._free_store: FreeLifeStore | None = None
        self._runner: FreeLifeRunner | None = None
        self._backend: Any = None
        self._helper_executor: Any = None
        self._op_lock = threading.RLock()
        self._recent_exp_ids: list[int] = self._load_recent_exp_ids()
        self._exp_token_spans: list[dict[str, int]] = self._load_exp_token_spans()

    def _persist_rng(self) -> None:
        self.store.set_state("serendipity_rng_state", json.dumps(self._rng.bit_generator.state, sort_keys=True))

    def _load_candidates(self) -> list[dict[str, Any]]:
        raw = self.store.get_state("candidate_pool_json", "[]")
        try:
            data = json.loads(raw)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_candidates(self) -> None:
        self.store.set_state("candidate_pool_json", json.dumps(self._candidate_pool, ensure_ascii=False))

    def _load_recent_exp_ids(self) -> list[int]:
        raw = self.store.get_state("recent_exp_ids_json", "[]")
        try:
            vals = json.loads(raw)
            return [int(x) for x in vals] if isinstance(vals, list) else []
        except Exception:
            return []

    def _append_recent_exp_id(self, exp_id: int) -> None:
        eid = int(exp_id)
        if eid not in self._recent_exp_ids:
            self._recent_exp_ids.append(eid)
            self.store.set_state("recent_exp_ids_json", json.dumps(self._recent_exp_ids))

    def _load_exp_token_spans(self) -> list[dict[str, int]]:
        raw = self.store.get_state("exp_token_spans_json", "[]")
        try:
            vals = json.loads(raw)
            return vals if isinstance(vals, list) else []
        except Exception:
            return []

    def _record_exp_token_span(
        self,
        exp_id: int,
        start_abs: int,
        end_abs: int,
        *,
        ctx_start_at_perception: int | None = None,
        ctx_end_at_perception: int | None = None,
    ) -> None:
        entry = {
            "exp_id": int(exp_id),
            "start_abs_pos": int(start_abs),
            "end_abs_pos": int(end_abs),
        }
        if ctx_start_at_perception is not None:
            entry["ctx_start_at_perception"] = int(ctx_start_at_perception)
        if ctx_end_at_perception is not None:
            entry["ctx_end_at_perception"] = int(ctx_end_at_perception)
        # Deduplicate by exp_id so recovery/reconciliation never records duplicate spans!
        self._exp_token_spans = [sp for sp in self._exp_token_spans if int(sp["exp_id"]) != int(exp_id)]
        self._exp_token_spans.append(entry)
        self._exp_token_spans.sort(key=lambda s: int(s["exp_id"]))
        self.store.set_state("exp_token_spans_json", json.dumps(self._exp_token_spans))

    def _lookup_subject_external_event(self, event_id: str) -> dict[str, Any] | None:
        """Read subject DB `external_events` directly for cross-DB crash deduplication."""
        if self._free_store is None or getattr(self._free_store, "conn", None) is None:
            return None
        try:
            row = self._free_store.conn.execute(
                "SELECT event_id, status, consumed_tokens, total_tokens, error FROM external_events WHERE event_id=?",
                (str(event_id),),
            ).fetchone()
            return dict(row) if row else None
        except Exception:
            return None

    def _pending_deferral_threshold(self) -> int:
        return 3

    def _bump_pending_pause_state(self, *, gen_seq: int | None = None, total_gen_tokens: int | None = None, prev_ids_len: int | None = None) -> tuple[int, int]:
        """Track total wall-limit continuations separately from genuine no-progress stalls.

        Returns `(total_pause_count, no_progress_count)`.
        """
        same_gen = (
            gen_seq is not None
            and self.store.get_state("pending_gen_last_gen_seq", "") == str(int(gen_seq))
        )
        cnt = (int(self.store.get_state("pending_gen_pause_count", "0") or "0") + 1) if same_gen else 1
        prev_no_prog = int(self.store.get_state("pending_gen_no_progress_count", "0") or "0") if same_gen else 0
        if total_gen_tokens is not None and prev_ids_len is not None:
            made_progress = int(total_gen_tokens) > int(prev_ids_len)
        elif same_gen and total_gen_tokens is not None:
            last_raw = self.store.get_state("pending_gen_last_tokens_len", "")
            made_progress = (int(total_gen_tokens) > int(last_raw)) if last_raw != "" else True
        else:
            made_progress = True
        no_prog_cnt = 0 if made_progress else (prev_no_prog + 1)
        self.store.set_state("pending_gen_pause_count", str(cnt))
        self.store.set_state("pending_gen_no_progress_count", str(no_prog_cnt))
        if gen_seq is not None:
            self.store.set_state("pending_gen_last_gen_seq", str(int(gen_seq)))
        if total_gen_tokens is not None:
            self.store.set_state("pending_gen_last_tokens_len", str(int(total_gen_tokens)))
        if not self.store.get_state("pending_gen_first_paused_utc", ""):
            self.store.set_state("pending_gen_first_paused_utc", utc_now())
        return cnt, no_prog_cnt

    def _clear_pending_pause_state(self) -> None:
        self.store.set_state("pending_gen_pause_count", "0")
        self.store.set_state("pending_gen_no_progress_count", "0")
        self.store.set_state("pending_gen_last_gen_seq", "")
        self.store.set_state("pending_gen_last_tokens_len", "")
        self.store.set_state("pending_gen_first_paused_utc", "")

    def _has_recorded_model_output(
        self,
        *,
        gen_seq: int,
        resumed_from_len: int,
        total_token_ids_len: int,
        total_token_ids_sha256: str,
        finish_reason: str,
    ) -> int | None:
        """Deduplicate ONLY exact identical segment replays (never drop 5+0+4+2 segments!)."""
        rows = self.store.conn.execute(
            "SELECT output_id, decision_source, finish_reason, tokens_count, context_scope_json FROM model_outputs WHERE gen_seq=?",
            (int(gen_seq),),
        ).fetchall()
        for r in rows:
            try:
                sc = json.loads(r["context_scope_json"] or "{}")
                if not isinstance(sc, dict):
                    sc = {}
            except Exception:
                sc = {}
            if "prev_ids_len" in sc and "total_token_ids_len" in sc and "total_token_ids_sha256" in sc:
                if (
                    int(sc["prev_ids_len"]) == int(resumed_from_len)
                    and int(sc["total_token_ids_len"]) == int(total_token_ids_len)
                    and str(sc["total_token_ids_sha256"]) == str(total_token_ids_sha256)
                    and str(r["finish_reason"] or "") == str(finish_reason)
                ):
                    return int(r["output_id"])
            else:
                # Backward-compat only for legacy rows lacking explicit segment range fields:
                # require matching delta token count too so 5+0+4 can NEVER collapse!
                suffix = f"|resumed_from_{int(resumed_from_len)}" if int(resumed_from_len) > 0 else ""
                src = str(r["decision_source"] or "")
                same_seg = src.endswith(suffix) if suffix else ("|resumed_from_" not in src)
                delta_len = max(0, int(total_token_ids_len) - int(resumed_from_len))
                if same_seg and str(r["finish_reason"] or "") == str(finish_reason) and int(r["tokens_count"] or 0) == delta_len:
                    return int(r["output_id"])
        return None

    def _compute_context_scope(self) -> dict[str, Any]:
        """Distinguish ALL historically perceived exp_ids from those actually inside active KV window."""
        if self._runner is None:
            return {
                "context_start_abs_pos": None,
                "context_end_abs_pos": None,
                "all_perceived_exp_ids": list(self._recent_exp_ids),
                "effective_active_ctx_exp_ids": [],
                "evicted_exp_ids": [],
                "scope_source": "no_runner_attached",
            }
        ctx_start = int(getattr(self._runner, "context_start_abs_pos", 0))
        ctx_end = ctx_start + len(getattr(self._runner, "active_context_ids", []))
        if not self._exp_token_spans:
            return {
                "context_start_abs_pos": ctx_start,
                "context_end_abs_pos": ctx_end,
                "all_perceived_exp_ids": list(self._recent_exp_ids),
                "effective_active_ctx_exp_ids": [],
                "evicted_exp_ids": [],
                "scope_source": "spans_unavailable_do_not_conflate_history_with_active_ctx",
            }
        eff: list[int] = []
        evicted: list[int] = []
        for sp in self._exp_token_spans:
            eid = int(sp["exp_id"])
            if int(sp["end_abs_pos"]) > ctx_start and int(sp["start_abs_pos"]) < ctx_end:
                eff.append(eid)
            else:
                evicted.append(eid)
        return {
            "context_start_abs_pos": ctx_start,
            "context_end_abs_pos": ctx_end,
            "all_perceived_exp_ids": list(self._recent_exp_ids),
            "effective_active_ctx_exp_ids": eff,
            "evicted_exp_ids": evicted,
            "scope_source": "exact_token_span_overlap",
        }

    def close(self) -> None:
        if self._free_store is not None:
            try:
                self._free_store.close()
            except Exception:
                pass
            self._free_store = None
            self._runner = None
        self.store.close()

    # ---------- Control flags ----------
    def request_pause(self) -> None:
        self.store.set_state("pause_requested", "1")
        if self.store.get_state("stop_requested", "0") != "1" and self.store.get_state("status") in ("running", "idle"):
            self.store.set_state("status", "paused")

    def clear_pause(self) -> None:
        self.store.set_state("pause_requested", "0")
        if self.store.get_state("stop_requested", "0") != "1" and self.store.get_state("status") == "paused":
            self.store.set_state("status", "idle")

    def request_stop(self) -> None:
        self.store.set_state("stop_requested", "1")
        self.store.set_state("status", "stopped")

    def clear_stop(self) -> None:
        """Explicit user-only reset of stop_requested; NEVER called automatically on startup."""
        self.store.set_state("stop_requested", "0")
        if self.store.get_state("pause_requested", "0") == "1":
            if self.store.get_state("status") == "stopped":
                self.store.set_state("status", "paused")
        elif self.store.get_state("status") == "stopped":
            self.store.set_state("status", "idle")

    def _read_external_control_signal_file(self) -> str | None:
        """Read optional side-channel pause/stop JSON (stop > pause, honors expiry, never auto-clears)."""
        p = self.control_signal_file
        if p is None or not p.is_file():
            return None
        try:
            raw = p.read_text(encoding="utf-8", errors="replace").strip()
            if not raw:
                return None
            if raw.lower() in ("pause", "stop"):
                return raw.lower()
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                return None
            exp = str(obj.get("expires_utc") or "").strip()
            if exp and utc_now() > exp:
                return None
            act = str(obj.get("action") or obj.get("signal") or "").strip().lower()
            return act if act in ("pause", "stop") else None
        except Exception:
            return None

    def _is_paused_or_stopped(self) -> str | None:
        file_sig = self._read_external_control_signal_file()
        db_stop = self.store.get_state("stop_requested", "0") == "1"
        db_pause = self.store.get_state("pause_requested", "0") == "1"
        if db_stop or file_sig == "stop":
            return "stop"
        if db_pause or file_sig == "pause":
            return "pause"
        return None

    def _map_control_signal(self) -> str | None:
        sig = self._is_paused_or_stopped()
        if sig == "stop":
            return "stopped_by_user"
        if sig == "pause":
            return "paused_by_user"
        return None

    def _lookup_subject_perception_span(self, event_id: str) -> tuple[int, int, int | None, int | None] | None:
        """Look up exact recorded absolute token span from subject `timeline` for cross-DB reconcile."""
        if self._free_store is None or getattr(self._free_store, "conn", None) is None:
            return None
        try:
            rows = self._free_store.conn.execute(
                "SELECT detail_json FROM timeline WHERE event_kind='perception' ORDER BY seq DESC LIMIT 200"
            ).fetchall()
            for row in rows:
                try:
                    det = json.loads(row["detail_json"] or "{}")
                except Exception:
                    continue
                if isinstance(det, dict) and str(det.get("event_id") or "") == str(event_id):
                    s = det.get("input_span_start_abs_pos")
                    e = det.get("input_span_end_abs_pos")
                    if isinstance(s, int) and not isinstance(s, bool) and isinstance(e, int) and not isinstance(e, bool):
                        cs = det.get("context_start_abs_pos")
                        ce = det.get("context_end_abs_pos")
                        cs_i = int(cs) if (isinstance(cs, int) and not isinstance(cs, bool)) else None
                        ce_i = int(ce) if (isinstance(ce, int) and not isinstance(ce, bool)) else None
                        return int(s), int(e), cs_i, ce_i
        except Exception:
            return None
        return None

    def _active_pending_queue_count(self) -> int:
        return int(
            self.store.conn.execute(
                "SELECT COUNT(*) FROM pending_subject_queue WHERE status IN ('queued', 'processing', 'partial_pending')"
            ).fetchone()[0]
        )

    def resume_pending_generation(
        self,
        *,
        per_gen_wall_sec: float | None = 90.0,
        drain_queue: bool = True,
    ) -> dict[str, Any]:
        """Resume a technically paused generation WITHOUT redrawing its gate or splicing new pages.

        After the paused utterance finishes (no longer pending), optionally drains eligible rows
        from `pending_subject_queue` in original `exp_id` order.
        """
        sig = self._is_paused_or_stopped()
        if sig is not None:
            return {
                "status": "blocked_by_user_control",
                "control": sig,
                "inference_called": False,
                "gate_redrawn": False,
                "page_inserted": False,
                "queue_drain": None,
            }
        if self._runner is None or getattr(self._runner, "pending_gen", None) is None:
            q_drain = self.drain_pending_subject_queue(per_gen_wall_sec=per_gen_wall_sec) if (drain_queue and self._runner is not None) else None
            rc_flush = self.flush_undelivered_subject_receipts(per_gen_wall_sec=per_gen_wall_sec) if (drain_queue and self._runner is not None and getattr(self._runner, "pending_gen", None) is None) else None
            return {
                "status": "no_pending_generation",
                "inference_called": False,
                "gate_redrawn": False,
                "page_inserted": False,
                "queue_drain": q_drain,
                "receipts_flush": rc_flush,
            }
        gen = self._run_and_record_generation(
            decision_source="technical_pause_resume",
            per_gen_wall_sec=per_gen_wall_sec,
        )
        still_pending = getattr(self._runner, "pending_gen", None) is not None
        if still_pending:
            p_cnt, no_prog_cnt = self._bump_pending_pause_state(
                gen_seq=int(gen.get("gen_seq", 0)),
                total_gen_tokens=int(gen.get("total_gen_tokens", 0)),
                prev_ids_len=int(gen.get("resumed_from_len", 0)),
            )
            queued_n = self._active_pending_queue_count()
            # Separate queue waiting behind a progressing generation from a genuine no-progress stall!
            queue_waiting = bool(queued_n > 0 and no_prog_cnt < self._pending_deferral_threshold())
            stalled_no_prog = bool(no_prog_cnt >= self._pending_deferral_threshold())
            starved = bool(queued_n > 0 and stalled_no_prog)
            return {
                "status": "resumed_but_paused_again",
                "inference_called": True,
                "gate_redrawn": False,
                "page_inserted": False,
                "pending_gen_pause_count": p_cnt,
                "pending_gen_no_progress_count": no_prog_cnt,
                "queue_waiting_behind_progressing_gen": queue_waiting,
                "generation_stalled_no_progress": stalled_no_prog,
                "queued_count": queued_n,
                "starvation_alarm": starved,
                "generation": gen,
                "queue_drain": {
                    "status": "deferred_behind_pending_gen",
                    "processed_count": 0,
                    "consumed_exp_ids": [],
                    "reconciled_exp_ids": [],
                    "skipped": [],
                    "deferred_behind_pending": True,
                    "pending_gen_pause_count": p_cnt,
                    "pending_gen_no_progress_count": no_prog_cnt,
                    "queue_waiting_behind_progressing_gen": queue_waiting,
                    "starvation_alarm": starved,
                },
            }
        self._clear_pending_pause_state()
        q_drain = self.drain_pending_subject_queue(per_gen_wall_sec=per_gen_wall_sec) if drain_queue else None
        rc_flush = self.flush_undelivered_subject_receipts(per_gen_wall_sec=per_gen_wall_sec) if (drain_queue and getattr(self._runner, "pending_gen", None) is None) else None
        return {
            "status": "resumed_pending_generation",
            "inference_called": True,
            "gate_redrawn": False,
            "page_inserted": False,
            "pending_gen_pause_count": 0,
            "pending_gen_no_progress_count": 0,
            "starvation_alarm": False,
            "generation": gen,
            "queue_drain": q_drain,
            "receipts_flush": rc_flush,
        }

    def _load_group_acc(self, group_id: str) -> dict[str, Any] | None:
        if not group_id:
            return None
        raw = self.store.get_state(f"group_acc_json:{group_id}", "")
        if not raw:
            return None
        try:
            d = json.loads(raw)
            return d if isinstance(d, dict) and int(d.get("count") or 0) > 0 else None
        except Exception:
            return None

    def _save_group_acc(self, group_id: str, acc: dict[str, Any] | None) -> None:
        if not group_id:
            return
        self.store.set_state(f"group_acc_json:{group_id}", "" if not acc else json.dumps(acc))

    def _load_group_mod(self, group_id: str) -> dict[str, Any] | None:
        if not group_id:
            return None
        raw = self.store.get_state(f"group_mod_json:{group_id}", "")
        if not raw:
            return None
        try:
            d = json.loads(raw)
            return d if isinstance(d, dict) and d.get("v_read") is not None else None
        except Exception:
            return None

    def _save_group_mod(self, group_id: str, mod: dict[str, Any] | None) -> None:
        if not group_id:
            return
        self.store.set_state(f"group_mod_json:{group_id}", "" if not mod else json.dumps(mod))

    def _pop_group_acc(self, group_id: str) -> dict[str, Any] | None:
        acc = self._load_group_acc(group_id)
        if acc is not None:
            self.store.set_state(f"group_acc_json:{group_id}", "")
        self.store.set_state(f"group_mod_json:{group_id}", "")
        return acc

    def _has_following_active_group_segment(self, group_id: str, current_exp_id: int) -> bool:
        if not group_id:
            return False
        row = self.store.query_one(
            "SELECT queue_id FROM pending_subject_queue "
            "WHERE reading_group_id=? AND original_exp_id>? AND retracted=0 "
            "AND status IN ('queued','processing','partial_pending') LIMIT 1",
            (str(group_id), int(current_exp_id)),
        )
        return row is not None

    def reconcile_cross_db_state(self) -> dict[str, Any]:
        """Reconcile dual DBs after crash/restart so read ranges, incomplete seg0, receipts, requests & notes stay coherent."""
        if self._free_store is None or getattr(self._free_store, "conn", None) is None:
            return {"reconciled_exp_ids": [], "reconciled_retracted_ids": [], "reconciled_incomplete_ids": []}
        reconciled_consumed: list[int] = []
        reconciled_retracted: list[int] = []
        reconciled_incomplete: list[int] = []
        ee_cols = {str(r[1]) for r in self._free_store.conn.execute("PRAGMA table_info(external_events)").fetchall()}
        sel_text = "text" if "text" in ee_cols else "'' AS text"
        sel_label = "label" if "label" in ee_cols else "'' AS label"
        ev_rows = self._free_store.conn.execute(
            f"SELECT event_id, status, consumed_tokens, total_tokens, {sel_text}, {sel_label} FROM external_events WHERE event_id LIKE 'web_exp_%'"
        ).fetchall()
        for ev in ev_rows:
            ev_id = str(ev["event_id"])
            try:
                exp_id = int(ev_id.split("web_exp_", 1)[1])
            except Exception:
                continue
            ev_st = str(ev["status"] or "")
            tok_n = int(ev["consumed_tokens"] or 0)
            tot_n = int(ev["total_tokens"] or 0)
            exp_row = self.store.query_one("SELECT * FROM experience_events WHERE exp_id=?", (exp_id,))
            if exp_row is None:
                continue
            if ev_st == "consumed" and tok_n > 0 and int(exp_row["consumed_by_subject"] or 0) == 0:
                span_info = self._lookup_subject_perception_span(ev_id)
                with self.store._tx():
                    self.store.conn.execute(
                        "UPDATE experience_events SET consumed_by_subject=1, note=note || '|reconciled_from_subject_db' WHERE exp_id=?",
                        (exp_id,),
                    )
                    if span_info is not None:
                        s_abs, e_abs, cs_abs, ce_abs = span_info
                        self.store.conn.execute(
                            "UPDATE pending_subject_queue SET status='consumed', reconciled_from_subject_db=1, consumed_tokens=?, input_span_start_abs_pos=?, input_span_end_abs_pos=?, updated_utc=? WHERE original_exp_id=?",
                            (tok_n, s_abs, e_abs, utc_now(), exp_id),
                        )
                    else:
                        self.store.conn.execute(
                            "UPDATE pending_subject_queue SET status='consumed', reconciled_from_subject_db=1, consumed_tokens=?, skip_reason='reconciled_span_unavailable', updated_utc=? WHERE original_exp_id=?",
                            (tok_n, utc_now(), exp_id),
                        )
                if span_info is not None:
                    self._record_exp_token_span(exp_id, span_info[0], span_info[1], ctx_start_at_perception=span_info[2], ctx_end_at_perception=span_info[3])
                self._refresh_reading_status_after_consume(exp_id)
                self._append_recent_exp_id(exp_id)
                reconciled_consumed.append(exp_id)
            elif ev_st == "consumed" and tok_n > 0 and int(exp_row["consumed_by_subject"] or 0) == 1:
                # Only heal rows whose reading_status or receipt flag was left unfinalized by a crash!
                cur_rs = str(exp_row.get("reading_status") or "").strip()
                if cur_rs in ("", "pending_continuation", "fragment_not_perceived"):
                    self._refresh_reading_status_after_consume(exp_id)
                else:
                    try:
                        sel = json.loads(exp_row.get("selected_json") or "{}")
                        if isinstance(sel, dict) and sel.get("receipt_id"):
                            rc_cur = self.store.query_one(
                                "SELECT not_consumed_by_9b FROM assistant_receipts WHERE receipt_id=?", (str(sel["receipt_id"]),)
                            )
                            if rc_cur and int(rc_cur["not_consumed_by_9b"] or 0) == 1:
                                self.store.mark_receipt_consumed_by_subject(str(sel["receipt_id"]), int(exp_id))
                    except Exception:
                        pass
            elif ev_st in ("pending", "in_progress") and int(exp_row["consumed_by_subject"] or 0) == 0:
                # Hard kill while seg0 (or any queued seg) was pending/in_progress in subject DB MUST recover into queue!
                q_row = self.store.query_one(
                    "SELECT queue_id, status, retracted, consumed_tokens FROM pending_subject_queue WHERE original_exp_id=?",
                    (exp_id,),
                )
                if q_row is None:
                    ev_text = str(ev["text"] or "")
                    if not ev_text:
                        ev_text = str(exp_row.get("visible_text") or "")
                    qid_rec, _ = self.store.enqueue_pending_subject(
                        original_exp_id=exp_id,
                        action_kind=str(exp_row.get("action_kind") or ev["label"] or "program_snapshot_presentation"),
                        title=str(exp_row.get("title") or ""),
                        perception_text=ev_text,
                        reading_group_id=str(exp_row.get("reading_group_id") or ""),
                        segment_start_char=exp_row.get("presented_start_char"),
                        segment_end_char=exp_row.get("presented_end_char"),
                    )
                    with self.store._tx():
                        self.store.conn.execute(
                            "UPDATE pending_subject_queue SET status='partial_pending', consumed_tokens=?, total_tokens=?, pause_reason='reconciled_incomplete_after_crash', updated_utc=? WHERE queue_id=?",
                            (tok_n, tot_n, utc_now(), qid_rec),
                        )
                        self.store.conn.execute(
                            "UPDATE experience_events SET reading_status='pending_continuation', note=note || ? WHERE exp_id=?",
                            (f"|reconciled_incomplete_to_queue:{tok_n}/{tot_n}"[:400], exp_id),
                        )
                    reconciled_incomplete.append(exp_id)
                elif int(q_row["retracted"] or 0) == 0 and str(q_row["status"]) in ("processing", "queued", "partial_pending"):
                    eff_c = max(tok_n, int(q_row["consumed_tokens"] or 0))
                    if str(q_row["status"]) != "partial_pending" or eff_c != int(q_row["consumed_tokens"] or 0):
                        with self.store._tx():
                            self.store.conn.execute(
                                "UPDATE pending_subject_queue SET status='partial_pending', consumed_tokens=?, total_tokens=?, pause_reason='reconciled_incomplete_after_crash', updated_utc=? WHERE queue_id=?",
                                (eff_c, tot_n, utc_now(), int(q_row["queue_id"])),
                            )
                        reconciled_incomplete.append(exp_id)
            elif ev_st in ("partial_retracted", "retracted"):
                q_row = self.store.query_one(
                    "SELECT status, retracted FROM pending_subject_queue WHERE original_exp_id=?", (exp_id,)
                )
                if q_row is not None and str(q_row["status"]) in ("queued", "processing", "partial_pending"):
                    self.store.retract_pending_subject(exp_id, reason="reconciled_subject_retraction", preserved_consumed_tokens=tok_n)
                    reconciled_retracted.append(exp_id)
        return {
            "reconciled_exp_ids": reconciled_consumed,
            "reconciled_retracted_ids": reconciled_retracted,
            "reconciled_incomplete_ids": reconciled_incomplete,
        }

    def drain_pending_subject_queue(self, *, per_gen_wall_sec: float | None = 90.0) -> dict[str, Any]:
        """Drain durably queued subject experiences in original `exp_id` order with cross-DB dedup."""
        if self._runner is None:
            return {"status": "no_subject_attached", "processed_count": 0, "consumed_exp_ids": [], "reconciled_exp_ids": [], "skipped": []}
        sig = self._is_paused_or_stopped()
        if sig is not None:
            return {
                "status": f"blocked_by_user_control:{sig}",
                "processed_count": 0,
                "consumed_exp_ids": [],
                "reconciled_exp_ids": [],
                "skipped": [],
            }
        if getattr(self._runner, "pending_gen", None) is not None:
            p_cnt = int(self.store.get_state("pending_gen_pause_count", "0") or "0")
            no_prog_cnt = int(self.store.get_state("pending_gen_no_progress_count", "0") or "0")
            q_cnt = self._active_pending_queue_count()
            return {
                "status": "deferred_behind_pending_gen",
                "processed_count": 0,
                "consumed_exp_ids": [],
                "reconciled_exp_ids": [],
                "skipped": [],
                "deferred_behind_pending": True,
                "pending_gen_pause_count": p_cnt,
                "pending_gen_no_progress_count": no_prog_cnt,
                "queue_waiting_behind_progressing_gen": bool(q_cnt > 0 and no_prog_cnt < self._pending_deferral_threshold()),
                "queued_count": q_cnt,
                "starvation_alarm": bool(q_cnt > 0 and no_prog_cnt >= self._pending_deferral_threshold()),
            }

        pre_rec = self.reconcile_cross_db_state()
        rows = self.store.conn.execute(
            "SELECT * FROM pending_subject_queue WHERE status IN ('queued', 'processing', 'partial_pending') ORDER BY original_exp_id ASC"
        ).fetchall()
        consumed_ids: list[int] = []
        reconciled_ids: list[int] = list(pre_rec.get("reconciled_exp_ids") or [])
        skipped: list[dict[str, Any]] = []
        opportunities: list[dict[str, Any]] = []
        deferred_behind_new_pending = False
        now_utc = utc_now()

        for r in rows:
            sig_loop = self._is_paused_or_stopped()
            if sig_loop is not None:
                return {
                    "status": f"interrupted_by_user_control:{sig_loop}",
                    "processed_count": len(consumed_ids) + len(reconciled_ids),
                    "consumed_exp_ids": consumed_ids,
                    "reconciled_exp_ids": reconciled_ids,
                    "skipped": skipped,
                    "opportunities": opportunities,
                }
            if getattr(self._runner, "pending_gen", None) is not None:
                deferred_behind_new_pending = True
                break

            qid = int(r["queue_id"])
            exp_id = int(r["original_exp_id"])
            event_key = str(r["event_key"])
            action_kind = str(r["action_kind"])
            perception_text = str(r["perception_text"])

            # 1) Never blindly drain retracted / superseded / expired items
            if int(r["retracted"] or 0) == 1:
                self.store.conn.execute(
                    "UPDATE pending_subject_queue SET status='skipped_retracted', skip_reason='retracted', updated_utc=? WHERE queue_id=?",
                    (utc_now(), qid),
                )
                self.store.conn.execute(
                    "UPDATE experience_events SET consumed_by_subject=0, note=note || '|drain_skipped_retracted' WHERE exp_id=?",
                    (exp_id,),
                )
                self.store.conn.commit()
                skipped.append({"exp_id": exp_id, "reason": "retracted"})
                continue
            if r["superseded_by_exp_id"] is not None:
                self.store.conn.execute(
                    "UPDATE pending_subject_queue SET status='skipped_superseded', skip_reason='superseded', updated_utc=? WHERE queue_id=?",
                    (utc_now(), qid),
                )
                self.store.conn.commit()
                skipped.append({"exp_id": exp_id, "reason": "superseded"})
                continue
            exp_utc = str(r["expires_utc"] or "").strip()
            if exp_utc and exp_utc < now_utc:
                self.store.conn.execute(
                    "UPDATE pending_subject_queue SET status='skipped_stale', skip_reason=?, updated_utc=? WHERE queue_id=?",
                    (f"expired:{exp_utc}", utc_now(), qid),
                )
                self.store.conn.execute(
                    "UPDATE experience_events SET consumed_by_subject=0, note=note || '|drain_skipped_stale' WHERE exp_id=?",
                    (exp_id,),
                )
                self.store.conn.commit()
                skipped.append({"exp_id": exp_id, "reason": "stale_expired"})
                continue

            # 2) Cross-DB dedup: if subject DB already consumed `web_exp_<exp_id>`, reconcile DB 1 with exact recorded span AND refresh intervals/receipts!
            subj_ev = self._lookup_subject_external_event(event_key)
            if subj_ev is not None and str(subj_ev.get("status")) in ("partial_retracted", "retracted"):
                tok_p = int(subj_ev.get("consumed_tokens") or 0)
                self.store.retract_pending_subject(exp_id, reason="reconciled_subject_retraction", preserved_consumed_tokens=tok_p)
                skipped.append({"exp_id": exp_id, "reason": str(subj_ev.get("status"))})
                continue
            if subj_ev is not None and str(subj_ev.get("status")) == "consumed" and int(subj_ev.get("consumed_tokens") or 0) > 0:
                tok_n = int(subj_ev["consumed_tokens"])
                span_info = self._lookup_subject_perception_span(event_key)
                if span_info is not None:
                    s_abs, e_abs, cs_abs, ce_abs = span_info
                    self.store.conn.execute(
                        "UPDATE experience_events SET consumed_by_subject=1, note=note || '|reconciled_from_subject_db' WHERE exp_id=?",
                        (exp_id,),
                    )
                    self.store.conn.execute(
                        "UPDATE pending_subject_queue SET status='consumed', reconciled_from_subject_db=1, consumed_tokens=?, input_span_start_abs_pos=?, input_span_end_abs_pos=?, updated_utc=? WHERE queue_id=?",
                        (tok_n, s_abs, e_abs, utc_now(), qid),
                    )
                    self.store.conn.commit()
                    self._record_exp_token_span(
                        exp_id,
                        s_abs,
                        e_abs,
                        ctx_start_at_perception=cs_abs,
                        ctx_end_at_perception=ce_abs,
                    )
                else:
                    self.store.conn.execute(
                        "UPDATE experience_events SET consumed_by_subject=1, note=note || '|reconciled_from_subject_db|span_unavailable' WHERE exp_id=?",
                        (exp_id,),
                    )
                    self.store.conn.execute(
                        "UPDATE pending_subject_queue SET status='consumed', reconciled_from_subject_db=1, consumed_tokens=?, skip_reason='reconciled_span_unavailable', updated_utc=? WHERE queue_id=?",
                        (tok_n, utc_now(), qid),
                    )
                    self.store.conn.commit()
                self._refresh_reading_status_after_consume(exp_id)
                self._append_recent_exp_id(exp_id)
                reconciled_ids.append(exp_id)
                continue

            # Check if this row is an intermediate technical segment of a multi-segment `full_segmented` read.
            # Technical splitting MUST NOT repeat source headers, inflate modulations, extra-wake, or duplicate assoc writebacks!
            grp_id_q = str(r["reading_group_id"] or "")
            is_tech_seg = (action_kind == "reading_continuation_segment")
            has_more_grp_segs = bool(grp_id_q and self._has_following_active_group_segment(grp_id_q, exp_id))
            defer_wb = bool(has_more_grp_segs and (is_tech_seg or self._is_full_segmented_exp(exp_id)))
            seg_sel: dict[str, Any] = {}
            exp_sel_row = self.store.query_one("SELECT selected_json FROM experience_events WHERE exp_id=?", (exp_id,))
            if exp_sel_row:
                try:
                    parsed_sel = json.loads(exp_sel_row.get("selected_json") or "{}")
                    if isinstance(parsed_sel, dict):
                        seg_sel = parsed_sel
                except Exception:
                    seg_sel = {}
            is_log_start = bool(seg_sel.get("is_logical_event_start", not is_tech_seg))
            # Dynamic logical end: if tail segment was retracted first, middle segment becomes the actual logical end!
            is_log_end = (
                (not has_more_grp_segs)
                if (grp_id_q and (is_tech_seg or self._is_full_segmented_exp(exp_id)))
                else bool(seg_sel.get("is_logical_event_end", not defer_wb))
            )
            pre_toks_raw = seg_sel.get("precomputed_token_ids")
            pre_toks = [int(t) for t in pre_toks_raw] if isinstance(pre_toks_raw, list) else None
            prior_grp_acc = self._load_group_acc(grp_id_q) if (grp_id_q and (is_tech_seg or defer_wb)) else None
            prior_grp_mod = self._load_group_mod(grp_id_q) if (grp_id_q and not is_log_start) else None

            # 3) Real perception attempt with pre-write context snapshot, UI control callback & original exp_id
            ctx_start_before = int(getattr(self._runner, "context_start_abs_pos", 0))
            ctx_end_before = ctx_start_before + len(getattr(self._runner, "active_context_ids", []))
            self.store.conn.execute(
                "UPDATE pending_subject_queue SET status='processing', attempts=attempts+1, pre_perceive_ctx_start=?, pre_perceive_ctx_end=?, updated_utc=? WHERE queue_id=?",
                (ctx_start_before, ctx_end_before, utc_now(), qid),
            )
            self.store.conn.commit()
            try:
                perc = self._runner.perceive_external_text(
                    perception_text,
                    label=action_kind,
                    event_id=event_key,
                    external_interrupt_cb=lambda _n: self._map_control_signal(),
                    defer_assoc_writeback=defer_wb,
                    external_group_acc=prior_grp_acc,
                    is_logical_event_start=is_log_start,
                    is_logical_event_end=is_log_end,
                    external_pending_mod=prior_grp_mod,
                    precomputed_token_ids=pre_toks,
                )
            except KeyboardInterrupt:
                self.store.conn.execute(
                    "UPDATE pending_subject_queue SET status='partial_pending', pause_reason='paused_by_user', updated_utc=? WHERE queue_id=?",
                    (utc_now(), qid),
                )
                self.store.conn.execute(
                    "UPDATE experience_events SET consumed_by_subject=0, note=note || '|drain_partial_pending:paused_by_user' WHERE exp_id=?",
                    (exp_id,),
                )
                self.store.conn.commit()
                return {
                    "status": "interrupted_by_keyboard",
                    "processed_count": len(consumed_ids) + len(reconciled_ids),
                    "consumed_exp_ids": consumed_ids,
                    "reconciled_exp_ids": reconciled_ids,
                    "skipped": skipped,
                    "opportunities": opportunities,
                }
            except Exception as exc:
                self.store.conn.execute(
                    "UPDATE pending_subject_queue SET status='skipped_failed', skip_reason=?, updated_utc=? WHERE queue_id=?",
                    (f"perception_failed:{type(exc).__name__}", utc_now(), qid),
                )
                self.store.conn.execute(
                    "UPDATE experience_events SET consumed_by_subject=0, note=note || ? WHERE exp_id=?",
                    (f"|drain_perception_failed:{type(exc).__name__}", exp_id),
                )
                self.store.conn.commit()
                raise

            # Interrupted perception MUST NOT be mislabeled empty (`skipped_empty`)! Keep cursor for resume.
            if bool((perc or {}).get("paused") is True) or (
                isinstance(perc, dict) and perc.get("ok") is False and perc.get("pause_reason")
            ):
                p_cur = int(perc.get("consumed_tokens") or 0)
                p_tot = int(perc.get("total_tokens") or 0)
                p_rsn = str(perc.get("pause_reason") or "paused")
                self.store.conn.execute(
                    "UPDATE pending_subject_queue SET status='partial_pending', consumed_tokens=?, total_tokens=?, pause_reason=?, updated_utc=? WHERE queue_id=?",
                    (p_cur, p_tot, p_rsn[:100], utc_now(), qid),
                )
                self.store.conn.execute(
                    "UPDATE experience_events SET consumed_by_subject=0, note=note || ? WHERE exp_id=?",
                    (f"|drain_partial_pending:{p_cur}/{p_tot}:{p_rsn}"[:400], exp_id),
                )
                self.store.conn.commit()
                return {
                    "status": f"paused_mid_perception:{p_rsn}",
                    "paused_exp_id": exp_id,
                    "consumed_tokens_cursor": p_cur,
                    "total_tokens": p_tot,
                    "processed_count": len(consumed_ids) + len(reconciled_ids),
                    "consumed_exp_ids": consumed_ids,
                    "reconciled_exp_ids": reconciled_ids,
                    "skipped": skipped,
                    "opportunities": opportunities,
                }

            tok_n = int((perc or {}).get("tokens") or 0)
            if tok_n <= 0:
                is_nonempty_payload = bool(perception_text.strip())
                if is_nonempty_payload:
                    # Non-empty content MUST NEVER silently disappear into `skipped_empty` and drop deferred acc/mod/closeout!
                    sk_rsn = (
                        "nonempty_technical_segment_zero_tokens"
                        if (is_tech_seg or not is_log_start or prior_grp_acc is not None or prior_grp_mod is not None)
                        else "nonempty_event_zero_tokens"
                    )
                    note_tag = "|nonempty_zero_token_unclosed_alert"
                    if is_log_end and not has_more_grp_segs:
                        if prior_grp_acc is not None and self._runner is not None:
                            self._runner.flush_group_accumulator(prior_grp_acc, label=f"empty_tail_flush:{grp_id_q}")
                            note_tag += "|flushed_prior_acc_once"
                        if prior_grp_mod is not None:
                            note_tag += "|deferred_mod_unapplied_no_token"
                        if grp_id_q:
                            self._save_group_acc(grp_id_q, None)
                            self._save_group_mod(grp_id_q, None)
                    self.store.conn.execute(
                        "UPDATE pending_subject_queue SET status='skipped_empty', skip_reason=?, consumed_tokens=0, updated_utc=? WHERE queue_id=?",
                        (sk_rsn, utc_now(), qid),
                    )
                    self.store.conn.execute(
                        "UPDATE experience_events SET consumed_by_subject=0, note=note || ? WHERE exp_id=?",
                        (note_tag, exp_id),
                    )
                    self.store.conn.commit()
                    skipped.append({"exp_id": exp_id, "reason": sk_rsn, "nonempty_unclosed_alert": True})
                    continue
                self.store.conn.execute(
                    "UPDATE pending_subject_queue SET status='skipped_empty', skip_reason='perception_zero_tokens', consumed_tokens=0, updated_utc=? WHERE queue_id=?",
                    (utc_now(), qid),
                )
                self.store.conn.execute(
                    "UPDATE experience_events SET consumed_by_subject=0, note=note || '|drain_zero_tokens' WHERE exp_id=?",
                    (exp_id,),
                )
                self.store.conn.commit()
                skipped.append({"exp_id": exp_id, "reason": "zero_tokens"})
                continue

            ctx_start_after = int(getattr(self._runner, "context_start_abs_pos", 0))
            ctx_end_after = ctx_start_after + len(getattr(self._runner, "active_context_ids", []))
            span_end = ctx_end_after if ctx_end_after >= tok_n else (ctx_end_before + tok_n)
            span_start = span_end - tok_n if ctx_end_after > ctx_end_before else ctx_end_before
            if ctx_end_after == ctx_end_before:
                # Stub or non-advancing runner: record declared range starting at pre-perceive end
                span_start = ctx_end_before
                span_end = ctx_end_before + tok_n
            self.store.conn.execute(
                "UPDATE experience_events SET consumed_by_subject=1, note=note || '|drained_after_pending_gen' WHERE exp_id=?",
                (exp_id,),
            )
            self.store.conn.execute(
                """
                UPDATE pending_subject_queue
                SET status='consumed', consumed_tokens=?, input_span_start_abs_pos=?, input_span_end_abs_pos=?, updated_utc=?
                WHERE queue_id=?
                """,
                (tok_n, span_start, span_end, utc_now(), qid),
            )
            self.store.conn.commit()
            self._refresh_reading_status_after_consume(exp_id)
            self._append_recent_exp_id(exp_id)
            self._record_exp_token_span(
                exp_id,
                span_start,
                span_end,
                ctx_start_at_perception=ctx_start_after,
                ctx_end_at_perception=ctx_end_after,
            )
            if defer_wb:
                self._save_group_acc(grp_id_q, perc.get("deferred_acc"))
            elif grp_id_q and prior_grp_acc is not None:
                self._save_group_acc(grp_id_q, None)
            if not is_log_end:
                if perc.get("deferred_mod") is not None:
                    self._save_group_mod(grp_id_q, perc.get("deferred_mod"))
            elif grp_id_q:
                self._save_group_mod(grp_id_q, None)
                self.store.set_state(f"group_prefix_closed:{grp_id_q}", "1")

            consumed_ids.append(exp_id)

            sig_post = self._is_paused_or_stopped()
            if sig_post is not None:
                opportunities.append({"exp_id": exp_id, "interrupted_by": sig_post, "gate": None, "generation": None})
                return {
                    "status": f"interrupted_by_user_control:{sig_post}",
                    "processed_count": len(consumed_ids) + len(reconciled_ids),
                    "consumed_exp_ids": consumed_ids,
                    "reconciled_exp_ids": reconciled_ids,
                    "skipped": skipped,
                    "opportunities": opportunities,
                }
            if defer_wb:
                # Technical intermediate segment: NO extra wake draw!
                opportunities.append({"exp_id": exp_id, "tokens": tok_n, "span": [span_start, span_end], "gate": None, "generation": None, "technical_segment_deferred_wake": True})
                continue
            # `free_engine.perceive_external_event_row` already merged `external_group_acc["spikes"]` into `perc["spikes"]`!
            agg_spikes = int(perc.get("spikes", 0))
            gate = self._runner.decide_opportunity(spikes=agg_spikes, is_post_event=True)
            gen_res = None
            if gate.get("gate_opened"):
                gen_res = self._run_and_record_generation(
                    decision_source=str(gate["decision_source"]),
                    per_gen_wall_sec=per_gen_wall_sec,
                )
            opportunities.append({"exp_id": exp_id, "tokens": tok_n, "span": [span_start, span_end], "gate": gate, "generation": gen_res})

        # Verify no subject-side `web_exp_%` row remains stuck in pending/in_progress before claiming `drained`!
        unresolved_ids: list[int] = []
        if not deferred_behind_new_pending and self._free_store is not None and getattr(self._free_store, "conn", None) is not None:
            for urow in self._free_store.conn.execute(
                "SELECT event_id FROM external_events WHERE event_id LIKE 'web_exp_%' AND status IN ('pending', 'in_progress')"
            ).fetchall():
                try:
                    ueid = int(str(urow["event_id"]).split("web_exp_", 1)[1])
                except Exception:
                    continue
                qr = self.store.query_one("SELECT status, retracted FROM pending_subject_queue WHERE original_exp_id=?", (ueid,))
                if qr is None or (int(qr["retracted"] or 0) == 0 and str(qr["status"]) not in ("skipped_retracted", "skipped_superseded", "skipped_stale", "skipped_empty", "skipped_failed", "consumed")):
                    unresolved_ids.append(ueid)
        if deferred_behind_new_pending:
            final_status = "deferred_behind_new_pending_gen"
        elif unresolved_ids:
            final_status = "incomplete_unreconciled"
        else:
            final_status = "drained"
        return {
            "status": final_status,
            "processed_count": len(consumed_ids) + len(reconciled_ids),
            "consumed_exp_ids": consumed_ids,
            "reconciled_exp_ids": reconciled_ids,
            "skipped": skipped,
            "opportunities": opportunities,
            "deferred_behind_pending": deferred_behind_new_pending,
            "unresolved_subject_events": unresolved_ids,
            "starvation_alarm": False,
        }

    # ---------- Optional subject attachment (read-only reuse of FreeLifeRunner) ----------
    def attach_subject(self, backend: Any, *, proto_path: str | Path | None = None, enable_layer18_mod: bool = True) -> dict[str, Any]:
        """Initialize or resume isolated continuous KV/SNN subject inside `<home>/subject`."""
        self.subject_dir.mkdir(parents=True, exist_ok=True)
        if proto_path is None:
            proto = load_protocol()
        else:
            p = Path(proto_path)
            if not p.is_file():
                raise FileNotFoundError(f"未找到 SNN 协议配置：{p}")
            proto = load_protocol(p)
        maps = build_shared_maps(
            hidden_dim=int(backend.hidden_size),
            seeds=proto.seeds,
            snn=proto.snn,
            branch=proto.branch,
        )
        # Fix Item 16: single source of truth for initial RNG seeds so declared config == actual PCG64 state!
        init_decode_seed = 141001
        init_noise_seed = 141501
        init_gate_seed = 141901
        cfg = make_free_config(
            backend_kind=str(backend.backend_kind),
            sampling_mode=SAMPLING_NATIVE,
            model_max_ctx=int(backend.model_max_ctx),
            chunk_size=256,
            layer_index=int(backend.layer_index),
            proto=proto,
            maps=maps,
            enable_layer18_mod=bool(enable_layer18_mod),
            decode_seed=init_decode_seed,
            noise_seed=init_noise_seed,
            gate_seed=init_gate_seed,
        )
        ident = backend.identity()
        fstore = FreeLifeStore(self.subject_dir)
        if fstore.exists_db():
            st = fstore.open_for_resume(
                expected_backend_kind=str(backend.backend_kind),
                expected_is_formal=bool(backend.is_formal),
                expected_identity=ident,
                expected_config=cfg,
            )
            mode = "resumed"
        else:
            snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
            assoc = CenteredDeltaState.zeros(int(proto.snn.n_neurons), int(backend.hidden_size))
            snn_arrays = {
                "w_rec": snn.w_rec,
                "input_weights": snn.input_weights,
                "v_mem": snn.v_mem,
                "refractory": snn.refractory,
                "last_spikes": snn.last_spikes,
                "pre_trace": snn.pre_trace,
                "post_trace": snn.post_trace,
                "r_trace": snn.r_trace,
            }
            st = fstore.init_new(
                run_id=f"web14_subj_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{secrets.token_hex(6)}",
                backend_kind=str(backend.backend_kind),
                is_formal=bool(backend.is_formal),
                identity=ident,
                config=cfg,
                snn_arrays=snn_arrays,
                assoc_arrays=_assoc_to_arrays(assoc),
                decode_rng_state=np.random.PCG64(init_decode_seed).state,
                noise_rng_state=np.random.PCG64(init_noise_seed).state,
                gate_rng_state=np.random.PCG64(init_gate_seed).state,
            )
            mode = "created"
        self._free_store = fstore
        self._backend = backend
        self._runner = FreeLifeRunner(fstore, backend, proto, maps, st)
        self.store.set_state("backend_kind", str(backend.backend_kind))
        self.store.set_state("is_formal", "1" if backend.is_formal else "0")
        self.store.set_state("model_identity_json", json.dumps(ident, ensure_ascii=False))
        ex_subj_run = self.store.get_state("subject_run_id", "")
        if ex_subj_run and ex_subj_run != str(st["run_id"]):
            raise RuntimeError(f"subject_run_id_conflict:{ex_subj_run}!={st['run_id']}")
        self.store.set_state("subject_run_id", str(st["run_id"]))
        run_nonce = str(st.get("run_genesis_nonce") or "")
        if not run_nonce:
            raise RuntimeError("legacy_v1_archive_readonly_missing_run_genesis_nonce")
        self.store.bind_run_genesis_nonce(str(st["run_id"]), run_nonce)
        if st.get("run_genesis_schema"):
            self.store.set_state("subject_run_genesis_schema", str(st["run_genesis_schema"]))
        if st.get("run_genesis_binding_sha256"):
            self.store.set_state("subject_run_genesis_binding_sha256", str(st["run_genesis_binding_sha256"]))
        # Record a fresh independent load instance on every start/restart without altering prior request bindings.
        load_rec: dict[str, Any] | None = None
        mk_load = getattr(backend, "create_load_instance_record", None)
        if callable(mk_load):
            load_rec = mk_load(
                run_id=str(st["run_id"]),
                mode=mode,
                model_identity_sha256=str(st["identity_sha256"]),
                run_genesis_nonce=run_nonce,
            )
            fstore.record_load_instance(load_rec)
            self.store.record_load_instance(load_rec)
            self.store.set_state("active_load_instance_id", str(load_rec["load_instance_id"]))
            self.store.set_state("active_load_attestation_sha256", str(load_rec["attestation_sha256"]))
            self._runner.active_load_instance_id = str(load_rec["load_instance_id"])
        # Match free_engine.make_free_config canonical *_seed_init keys (no aliases!)
        self.store.set_state(
            "effective_seeds_json",
            json.dumps(
                {
                    "decode_seed_init": int(cfg["decode_seed_init"]),
                    "noise_seed_init": int(cfg["noise_seed_init"]),
                    "gate_seed_init": int(cfg["gate_seed_init"]),
                },
                sort_keys=True,
            ),
        )
        # Recover any dual-DB partial state left by a crash right after subject write!
        reconcile_info = self.reconcile_cross_db_state()
        return {
            "mode": mode,
            "run_id": st["run_id"],
            "run_genesis_schema": str(st.get("run_genesis_schema") or ""),
            "backend_kind": backend.backend_kind,
            "is_formal": bool(backend.is_formal),
            "load_instance_id": None if load_rec is None else str(load_rec["load_instance_id"]),
            "reconciled_on_attach": reconcile_info,
        }

    # ---------- Raw web capture helper ----------
    def _save_raw_file(self, sha256: str, ext: str, data: bytes) -> str:
        name = f"{sha256[:16]}.{ext}"
        p = self.snapshots_dir / name
        if not p.exists():
            p.write_bytes(data)
        return name

    def _fetch_and_store_page(
        self,
        *,
        source_id: str,
        url: str,
        check_robots: bool = True,
    ) -> tuple[int, dict[str, Any]]:
        res = self.fetcher.fetch(url, check_robots=check_robots)
        parsed = parse_html_page(
            res.raw_bytes,
            content_type=res.content_type,
            final_url=res.final_url,
            allowed_hosts=self.fetcher.allowed_hosts,
        )
        prev = self.store.latest_snapshot_for_url(res.final_url)
        diff_status, diff_summary = compute_text_diff(prev["parsed_text"] if prev else None, parsed["text"])
        raw_file = self._save_raw_file(res.sha256, "html", res.raw_bytes)
        snap_id = self.store.record_snapshot(
            source_id=source_id,
            requested_url=res.requested_url,
            final_url=res.final_url,
            http_status=res.status,
            content_type=res.content_type,
            raw_sha256=res.sha256,
            raw_bytes_len=len(res.raw_bytes),
            fetched_utc=res.fetched_utc,
            robots_allowed=res.robots_allowed,
            content_signals=res.content_signals,
            redirects=res.redirects,
            title=parsed["title"],
            parsed_text=parsed["text"],
            links=parsed["links"],
            pagination=parsed["pagination_links"],
            comments=parsed["comments"],
            diff_status=diff_status,
            diff_summary=diff_summary,
            parent_snapshot_id=int(prev["snapshot_id"]) if prev else None,
            snapshot_file=raw_file,
        )
        snap_row = self.store.conn.execute("SELECT * FROM web_snapshots WHERE snapshot_id=?", (snap_id,)).fetchone()
        return snap_id, dict(snap_row)

    # ---------- RSS refresh ----------
    def refresh_sources(self, sources: tuple[PublicSource, ...] = PUBLIC_SOURCES) -> dict[str, Any]:
        """Refresh public RSS feeds and record candidate items without erasing prior history."""
        sig = self._is_paused_or_stopped()
        if sig is not None:
            return {"status": "blocked_by_user_control", "control": sig, "fetched": False, "sources": [], "candidate_count": len(self._candidate_pool)}
        results: list[dict[str, Any]] = []
        new_pool: list[dict[str, Any]] = []
        for s in sources:
            try:
                res = self.fetcher.fetch(s.feed_url, check_robots=True)
                items = parse_rss_or_atom(
                    res.raw_bytes,
                    content_type=res.content_type,
                    source_url=res.final_url,
                    allowed_hosts=self.fetcher.allowed_hosts,
                )
                prev = self.store.latest_snapshot_for_url(res.final_url)
                summary_text = "\n".join(f"- {it['title']} ({it['url']})" for it in items)
                diff_status, diff_summary = compute_text_diff(prev["parsed_text"] if prev else None, summary_text)
                raw_file = self._save_raw_file(res.sha256, "xml", res.raw_bytes)
                snap_id = self.store.record_snapshot(
                    source_id=s.source_id,
                    requested_url=res.requested_url,
                    final_url=res.final_url,
                    http_status=res.status,
                    content_type=res.content_type,
                    raw_sha256=res.sha256,
                    raw_bytes_len=len(res.raw_bytes),
                    fetched_utc=res.fetched_utc,
                    robots_allowed=res.robots_allowed,
                    content_signals=res.content_signals,
                    redirects=res.redirects,
                    title=s.name,
                    parsed_text=summary_text,
                    links=[{"url": it["url"], "label": it["title"]} for it in items if it["url"]],
                    pagination=[],
                    comments=[],
                    diff_status=diff_status,
                    diff_summary=diff_summary,
                    parent_snapshot_id=int(prev["snapshot_id"]) if prev else None,
                    snapshot_file=raw_file,
                )
                for it in items:
                    new_pool.append({
                        "source_id": s.source_id,
                        "source_name": s.name,
                        "source_kind": s.kind,
                        "feed_snapshot_id": snap_id,
                        **it,
                    })
                self.store.update_source_status(s.source_id, f"ok_{res.status}")
                results.append({"source_id": s.source_id, "status": "ok", "http": res.status, "items": len(items), "snapshot_id": snap_id, "sha256": res.sha256})
            except Exception as exc:
                self.store.update_source_status(s.source_id, "error", f"{type(exc).__name__}: {exc}")
                results.append({"source_id": s.source_id, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
        if new_pool:
            self._candidate_pool = new_pool
            self._save_candidates()
        return {"fetched_utc": utc_now(), "sources": results, "candidate_count": len(self._candidate_pool)}

    # ---------- Reading helpers (effective token/context budget, consumed vs in-flight ledger, cursor) ----------
    def _effective_segment_char_budget(self, requested_chars: int | None = None) -> int:
        """Compute segment char budget from actual effective model context window (no giant dead cap)."""
        if requested_chars is not None and int(requested_chars) > 0:
            return int(requested_chars)
        if self._runner is not None:
            max_ctx = int(getattr(self._runner, "_model_max_ctx", 2048))
            avail_toks = max(32, max_ctx // 2)
            return max(32, avail_toks)
        return int(DEFAULT_VIEWPORT_CHARS)

    def _split_text_into_segments(
        self,
        full_text: str,
        *,
        scroll_offset: int,
        title: str,
        exact_segment_chars: int | None,
    ) -> list[dict[str, Any]]:
        """Lossless non-overlapping partition respecting exact char budget OR real effective token budget."""
        total = len(full_text)
        cur_off = max(0, int(scroll_offset))
        if cur_off >= total:
            raise ValueError(f"reading_offset_out_of_range:{cur_off}>={total}")
        if exact_segment_chars is not None and int(exact_segment_chars) > 0:
            seg_budget = int(exact_segment_chars)
            segments: list[dict[str, Any]] = []
            while cur_off < total:
                sl = slice_exact_segment(full_text, offset=cur_off, segment_chars=seg_budget)
                segments.append(sl)
                cur_off = int(sl["end_char"])
            return segments
        # Token-accurate sizing using real backend tokenizer when attached!
        tok_fn = getattr(self._backend, "tokenize_raw", None) if self._backend is not None else None
        if self._runner is not None and callable(tok_fn):
            max_ctx = int(getattr(self._runner, "_model_max_ctx", 2048))
            header_toks = len(tok_fn(f"来源：{title}\n"))
            tok_budget = max(16, (max_ctx // 2) - header_toks)
            segments = []
            while cur_off < total:
                # Binary search largest end_char <= total whose token count fits within tok_budget (>= 1 char).
                lo = cur_off + 1
                hi = min(total, cur_off + max(tok_budget * 4, 64))
                if len(tok_fn(full_text[cur_off:hi])) <= tok_budget:
                    best = hi
                else:
                    best = lo
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        if len(tok_fn(full_text[cur_off:mid])) <= tok_budget:
                            best = mid
                            lo = mid + 1
                        else:
                            hi = mid - 1
                sl = slice_exact_segment(full_text, offset=cur_off, segment_chars=max(1, best - cur_off))
                segments.append(sl)
                cur_off = int(sl["end_char"])
            return segments
        # Fallback to effective char budget when no tokenizer attached
        seg_budget = self._effective_segment_char_budget(None)
        segments = []
        while cur_off < total:
            sl = slice_exact_segment(full_text, offset=cur_off, segment_chars=seg_budget)
            segments.append(sl)
            cur_off = int(sl["end_char"])
        return segments

    def _is_full_segmented_exp(self, exp_id: int) -> bool:
        row = self.store.query_one("SELECT selected_json FROM experience_events WHERE exp_id=?", (int(exp_id),))
        if not row:
            return False
        try:
            sel = json.loads(row.get("selected_json") or "{}")
            return isinstance(sel, dict) and sel.get("read_mode") == "full_segmented"
        except Exception:
            return False

    def _compute_interval_ledger_for_group(
        self,
        *,
        lane: str,
        group_id: str,
        snapshot_id: int | None,
        url: str,
        total_chars: int,
    ) -> dict[str, Any]:
        """Separate consumed intervals from active in-flight queued/partial intervals."""
        if group_id:
            rows = self.store.query_all(
                "SELECT exp_id, consumed_by_subject, presented_start_char, presented_end_char, total_chars FROM experience_events WHERE lane=? AND reading_group_id=?",
                (lane, group_id),
            )
            q_rows = self.store.query_all(
                "SELECT original_exp_id, segment_start_char, segment_end_char, status, retracted FROM pending_subject_queue "
                "WHERE reading_group_id=? AND retracted=0 AND status IN ('queued','processing','partial_pending')",
                (group_id,),
            ) if lane == "subject" else []
        elif snapshot_id is not None:
            rows = self.store.query_all(
                "SELECT exp_id, consumed_by_subject, presented_start_char, presented_end_char, total_chars FROM experience_events WHERE lane=? AND snapshot_id=?",
                (lane, int(snapshot_id)),
            )
            q_rows = []
        elif url:
            rows = self.store.query_all(
                "SELECT exp_id, consumed_by_subject, presented_start_char, presented_end_char, total_chars FROM experience_events WHERE lane=? AND url=?",
                (lane, url),
            )
            q_rows = []
        else:
            rows = []
            q_rows = []
        consumed: list[list[int]] = []
        for r in rows:
            if int(r["consumed_by_subject"] or 0) == 1:
                ps = int(r["presented_start_char"] or 0)
                pe = int(r["presented_end_char"] or 0)
                if pe > ps:
                    consumed.append([ps, pe])
        in_flight: list[list[int]] = []
        for qr in q_rows:
            s_c = qr.get("segment_start_char")
            e_c = qr.get("segment_end_char")
            if s_c is not None and e_c is not None and int(e_c) > int(s_c):
                in_flight.append([int(s_c), int(e_c)])
        merged_consumed = merge_intervals(consumed, total_chars)
        merged_in_flight = merge_intervals(in_flight, total_chars)
        merged_covered = merge_intervals(merged_consumed + merged_in_flight, total_chars)
        return {
            "is_first": len(rows) == 0,
            "consumed_intervals": merged_consumed,
            "in_flight_intervals": merged_in_flight,
            "covered_intervals": merged_covered,
            "unseen_excluding_inflight": compute_unseen_intervals(total_chars, merged_consumed),
            "unread_gaps": compute_unseen_intervals(total_chars, merged_covered),
        }

    def _compute_seen_intervals_for_group(self, *, lane: str, group_id: str, snapshot_id: int | None, url: str) -> tuple[list[list[int]], bool]:
        """Return (consumed_intervals_so_far, is_first_presentation) strictly for same lane."""
        ledger = self._compute_interval_ledger_for_group(
            lane=lane, group_id=group_id, snapshot_id=snapshot_id, url=url, total_chars=10**9
        )
        return ledger["consumed_intervals"], bool(ledger["is_first"])

    def _refresh_reading_status_after_consume(self, exp_id: int) -> None:
        """Update reading_status and cumulative unseen intervals accurately AFTER real consumption."""
        row = self.store.query_one("SELECT * FROM experience_events WHERE exp_id=?", (int(exp_id),))
        if not row:
            return
        total = int(row["total_chars"] or 0)
        grp = str(row.get("reading_group_id") or "")
        seen, _ = self._compute_seen_intervals_for_group(
            lane=str(row["lane"]),
            group_id=grp,
            snapshot_id=row.get("snapshot_id"),
            url=str(row.get("url") or ""),
        )
        unseen = compute_unseen_intervals(total, seen)
        status = "complete_text_perceived" if (total == 0 or len(unseen) == 0) else "partial_fragment_perceived"
        next_cur = unseen[0][0] if unseen else None
        with self.store._tx():
            self.store.conn.execute(
                "UPDATE experience_events SET reading_status=?, unseen_intervals_json=?, next_cursor_char=? WHERE exp_id=?",
                (status, json.dumps(unseen), next_cur, int(exp_id)),
            )
        # If this experience carried an assistant receipt delivery, flip not_consumed_by_9b=0 ONLY NOW!
        try:
            sel = json.loads(row.get("selected_json") or "{}")
            if isinstance(sel, dict) and sel.get("receipt_id"):
                rc_cur = self.store.query_one(
                    "SELECT not_consumed_by_9b FROM assistant_receipts WHERE receipt_id=?", (str(sel["receipt_id"]),)
                )
                if rc_cur and int(rc_cur["not_consumed_by_9b"] or 0) == 1:
                    self.store.mark_receipt_consumed_by_subject(str(sel["receipt_id"]), int(exp_id))
        except Exception:
            pass

    def _build_link_candidates_ref(self, snap: dict[str, Any] | None) -> dict[str, Any]:
        if not snap:
            return {}
        try:
            links = json.loads(snap.get("links_json") or "[]")
            lcnt = len(links) if isinstance(links, list) else 0
        except Exception:
            lcnt = 0
        return {
            "snapshot_id": snap.get("snapshot_id"),
            "links_count": lcnt,
            "rebuild_source": "web_snapshots.links_json",
        }

    # ---------- Encounter / browser actions ----------
    def _align_and_coalesce_segments(
        self,
        *,
        title: str,
        segments: list[dict[str, Any]],
        total_chars: int,
    ) -> tuple[list[dict[str, Any]], list[list[int]] | None, dict[str, Any]]:
        """Tokenize `来源：<title>\\n` + full segment text ONCE, align to exact full_ids prefixes, and coalesce empty-token segments.

        Guarantees whenever `len(full_ids) >= 1`:
        - Every emitted segment has `len(tok_slice) >= 1` (never drops tail modulation/writeback/gate!).
        - `concat(tok_slices) == full_ids` bit-for-bit (never re-tokenizes per segment, never duplicates or splits merged tokens!).
        - `concat(seg["visible_text"]) == "".join(orig_texts)` bit-for-bit (zero swallowed tail!).
        """
        tok_fn = getattr(self._backend, "tokenize_raw", None) if self._backend is not None else None
        if not callable(tok_fn) or not segments:
            return segments, None, {"coalesced_empty_segments": 0, "merged_boundary_shifts": 0, "full_tokens": None}
        header = f"来源：{title}\n"
        pieces = [str(s["visible_text"]) for s in segments]
        joined_body = "".join(pieces)
        full_ids = [int(x) for x in tok_fn(header + joined_body)]
        total_tok = len(full_ids)
        if total_tok == 0:
            return segments, [[] for _ in segments], {"coalesced_empty_segments": 0, "merged_boundary_shifts": 0, "full_tokens": 0}
        if len(segments) == 1:
            return segments, [full_ids], {"coalesced_empty_segments": 0, "merged_boundary_shifts": 0, "full_tokens": total_tok}

        # Exact longest-common-prefix alignment handles cross-boundary Chinese merged tokens cleanly:
        # if boundary char merges with the next char into one token, `lcp` cleanly assigns the merged token
        # to the NEXT segment (never duplicating or splitting it!).
        cuts = [0]
        shifts = 0
        pref = header
        for piece in pieces[:-1]:
            pref += piece
            pref_ids = [int(x) for x in tok_fn(pref)]
            lcp = 0
            lim = min(len(pref_ids), total_tok)
            while lcp < lim and pref_ids[lcp] == full_ids[lcp]:
                lcp += 1
            if lcp != len(pref_ids):
                shifts += 1
            p_len = min(total_tok, max(cuts[-1], lcp))
            cuts.append(p_len)
        cuts.append(total_tok)
        raw_slices = [full_ids[cuts[i]:cuts[i + 1]] for i in range(len(segments))]

        # Coalesce pure technical zero-token segments:
        # - forward into the next segment when one exists (matches `lcp` pushing merged token forward!)
        # - backward into the previous non-empty segment when at tail (e.g. final char absorbed by prior token!)
        def _merge_two(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
            ra = list(a.get("merged_char_ranges") or [[int(a["start_char"]), int(a["end_char"])]])
            rb = list(b.get("merged_char_ranges") or [[int(b["start_char"]), int(b["end_char"])]])
            vis = str(a["visible_text"]) + str(b["visible_text"])
            sc = min(int(a["start_char"]), int(b["start_char"]))
            ec = max(int(a["end_char"]), int(b["end_char"]))
            out_s = {
                **a,
                "visible_text": vis,
                "start_char": sc,
                "end_char": ec,
                "scroll_offset": sc,
                "viewport_chars": len(vis),
                "total_chars": int(total_chars),
                "has_more": bool(ec < int(total_chars)),
                "next_cursor_char": (ec if ec < int(total_chars) else None),
            }
            if ra[-1][1] == rb[0][0]:
                merged_ranges = ra[:-1] + [[ra[-1][0], rb[0][1]]] + rb[1:]
            else:
                merged_ranges = ra + rb
            if len(merged_ranges) > 1 or "merged_char_ranges" in a or "merged_char_ranges" in b:
                out_s["merged_char_ranges"] = merged_ranges
            return out_s

        out_segs: list[dict[str, Any]] = []
        out_toks: list[list[int]] = []
        pending_empty: dict[str, Any] | None = None
        coalesced = 0
        for seg, toks in zip(segments, raw_slices):
            cur = dict(seg)
            if len(toks) == 0:
                coalesced += 1
                pending_empty = cur if pending_empty is None else _merge_two(pending_empty, cur)
                continue
            if pending_empty is not None:
                cur = _merge_two(pending_empty, cur)
                pending_empty = None
            out_segs.append(cur)
            out_toks.append(toks)
        if pending_empty is not None:
            if out_segs:
                out_segs[-1] = _merge_two(out_segs[-1], pending_empty)
            else:
                out_segs.append(pending_empty)
                out_toks.append(full_ids)

        # Hard invariants: zero token loss/dup, zero text loss/dup, every segment non-empty!
        assert [t for sl in out_toks for t in sl] == full_ids, "token_partition_invariant_broken"
        assert "".join(str(s["visible_text"]) for s in out_segs) == joined_body, "text_partition_invariant_broken"
        assert all(len(sl) >= 1 for sl in out_toks), "empty_technical_segment_survived"

        # Compute exact token-aligned body character spans using backend decode_tokens when available
        # so a cross-boundary merged Chinese char is NOT counted as consumed while the next segment is pending!
        decode_fn = getattr(self._backend, "decode_tokens", None) if self._backend is not None else None
        base_body_offset = int(segments[0]["start_char"])
        token_aligned_used = False
        if callable(decode_fn):
            try:
                cum_tok = 0
                prev_char = base_body_offset
                aligned_ok = True
                aligned_pairs: list[tuple[int, int]] = []
                for idx_s, sl in enumerate(out_toks):
                    cum_tok += len(sl)
                    if idx_s == len(out_toks) - 1:
                        end_c = int(out_segs[idx_s]["end_char"])
                    else:
                        dec = str(decode_fn(full_ids[:cum_tok]))
                        if "\ufffd" in dec:
                            aligned_ok = False
                            break
                        if header.startswith(dec):
                            # Merged token even absorbed trailing header char (e.g. `\n`) forward into next segment!
                            end_c = base_body_offset
                        elif dec.startswith(header):
                            body_pref = dec[len(header):]
                            if not joined_body.startswith(body_pref):
                                aligned_ok = False
                                break
                            end_c = min(int(total_chars), max(prev_char, base_body_offset + len(body_pref)))
                        else:
                            aligned_ok = False
                            break
                    aligned_pairs.append((prev_char, end_c))
                    prev_char = end_c
                if aligned_ok:
                    token_aligned_used = True
                    for seg_d, (al_s, al_e) in zip(out_segs, aligned_pairs):
                        seg_d["planned_start_char"] = int(seg_d["start_char"])
                        seg_d["planned_end_char"] = int(seg_d["end_char"])
                        seg_d["token_aligned_start_char"] = int(al_s)
                        seg_d["token_aligned_end_char"] = int(al_e)
                        if al_s != int(seg_d["start_char"]) or al_e != int(seg_d["end_char"]):
                            seg_d["cross_boundary_shift_chars"] = {
                                "planned": [int(seg_d["start_char"]), int(seg_d["end_char"])],
                                "token_aligned": [int(al_s), int(al_e)],
                            }
            except Exception:
                token_aligned_used = False

        meta = {
            "coalesced_empty_segments": coalesced,
            "merged_boundary_shifts": shifts,
            "orig_segment_count": len(segments),
            "final_segment_count": len(out_segs),
            "full_tokens": total_tok,
            "token_aligned_char_spans_verified": token_aligned_used,
        }
        return out_segs, out_toks, meta

    def _partition_logical_token_stream(
        self,
        *,
        title: str,
        full_text: str,
        scroll_offset: int,
        segments: list[dict[str, Any]],
    ) -> list[list[int]] | None:
        del full_text, scroll_offset
        _segs, toks, _meta = self._align_and_coalesce_segments(
            title=title, segments=segments, total_chars=max((int(s["end_char"]) for s in segments), default=0)
        )
        return toks

    def _record_and_optionally_perceive(
        self,
        *,
        lane: str,
        action_kind: str,
        snap_id: int | None,
        snap: dict[str, Any] | None,
        url: str,
        title: str,
        full_text: str,
        scroll_offset: int,
        viewport_chars: int | None,
        selected: dict[str, Any],
        unselected_candidates: list[dict[str, Any]],
        search_mode: str = "",
        note: str = "",
        per_gen_wall_sec: float | None = 45.0,
        expires_utc: str | None = None,
        acquisition_kind: str = "",
        presentation_origin: str = "",
        snapshot_fetched_utc: str = "",
        read_mode: str = "fragment_browse",
        reading_group_id: str = "",
        enqueue_only: bool = False,
        exact_segment_chars: int | None = None,
        presentation_id: str = "",
        on_presentation_bound: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        import hashlib as _hashlib

        full_s = full_text or ""
        total = len(full_s)
        eff_acq = acquisition_kind or ("live_http_fetch" if (snap and snap.get("http_status")) else "local_pre_fetched_snapshot")
        eff_origin = presentation_origin or ("operator_isolated_manual" if lane != "subject" else "program_snapshot_feed")
        eff_fetched_utc = snapshot_fetched_utc or (str(snap.get("fetched_utc") or "") if snap else "")
        pres_tag = f"_{_hashlib.sha256(presentation_id.encode('utf-8')).hexdigest()[:8]}" if presentation_id else ""
        grp_id = reading_group_id or (
            f"rg_{snap_id}_{_hashlib.sha256((url + '|' + title).encode('utf-8')).hexdigest()[:8]}{pres_tag}"
            if (snap_id is not None or url)
            else f"rg_text_{_hashlib.sha256(full_s[:200].encode('utf-8')).hexdigest()[:8]}{pres_tag}"
        )
        link_ref = self._build_link_candidates_ref(snap)

        if read_mode == "full_segmented" and total > 0:
            segments = self._split_text_into_segments(
                full_s,
                scroll_offset=scroll_offset,
                title=title,
                exact_segment_chars=(exact_segment_chars or viewport_chars),
            )
            seg_tok_slices: list[list[int]] | None = None
            align_meta: dict[str, Any] = {}
            if lane == "subject" and self._runner is not None:
                segments, seg_tok_slices, align_meta = self._align_and_coalesce_segments(
                    title=title, segments=segments, total_chars=total
                )
            first_seg = segments[0]
            multi_seg = bool(lane == "subject" and len(segments) > 1)
            pres_meta = {"presentation_id": presentation_id} if presentation_id else {}
            queued_segs: list[dict[str, Any]] = []
            pre_seg0_exp_id: int | None = None
            pre_seg0_qid: int | None = None
            seg_exp_ids: list[int] = []

            # Order 57 fix: for multi-segment live subject perception, durably pre-create seg0 (processing)
            # AND enqueue ALL tail segments seg1..segN (queued) AND bind `presentation_id` -> `exp_id`
            # STRICTLY BEFORE executing seg0's very first forward pass!
            if multi_seg and not enqueue_only and self._runner is not None and str(first_seg["visible_text"]).strip():
                sig_pre_m = self._is_paused_or_stopped()
                blocked_m = (
                    sig_pre_m is not None
                    or getattr(self._runner, "pending_gen", None) is not None
                    or self._active_pending_queue_count() > 0
                )
                if not blocked_m:
                    s0_vis = str(first_seg["visible_text"])
                    s0_p_start = int(first_seg.get("token_aligned_start_char", first_seg["start_char"]))
                    s0_p_end = int(first_seg.get("token_aligned_end_char", first_seg["end_char"]))
                    s0_sel = {
                        **selected,
                        **pres_meta,
                        "read_mode": "full_segmented",
                        "segment_index": 0,
                        "segment_count": len(segments),
                        "is_group_final_segment": False,
                        "is_logical_event_start": True,
                        "is_logical_event_end": False,
                        "precomputed_token_ids": (seg_tok_slices[0] if seg_tok_slices is not None else None),
                        **({"token_align_meta": align_meta} if align_meta else {}),
                    }
                    if "token_aligned_start_char" in first_seg or "token_aligned_end_char" in first_seg:
                        s0_sel["planned_char_range"] = [int(first_seg.get("planned_start_char", first_seg["start_char"])), int(first_seg.get("planned_end_char", first_seg["end_char"]))]
                        s0_sel["token_aligned_char_range"] = [s0_p_start, s0_p_end]
                        if "cross_boundary_shift_chars" in first_seg:
                            s0_sel["cross_boundary_shift_chars"] = first_seg["cross_boundary_shift_chars"]
                    prior_seen0, is_first0 = self._compute_seen_intervals_for_group(
                        lane=lane, group_id=grp_id, snapshot_id=snap_id, url=url
                    )
                    unseen0 = compute_unseen_intervals(total, prior_seen0)
                    pre_seg0_exp_id = self.store.record_experience(
                        lane=lane, action_kind=action_kind, snapshot_id=snap_id, url=url, title=title,
                        scroll_offset=int(first_seg["scroll_offset"]), viewport_chars=int(first_seg["viewport_chars"]),
                        total_chars=int(total), visible_text=s0_vis, selected=s0_sel,
                        unselected_candidates=unselected_candidates,
                        change_status=str(snap["diff_status"]) if snap else "n/a",
                        diff_summary=str(snap["diff_summary"]) if snap else "",
                        search_mode=search_mode, consumed_by_subject=False, note=note,
                        acquisition_kind=eff_acq, presentation_origin=eff_origin,
                        snapshot_fetched_utc=eff_fetched_utc, presented_utc=utc_now(),
                        presented_start_char=s0_p_start, presented_end_char=s0_p_end,
                        unseen_intervals=unseen0, next_cursor_char=(unseen0[0][0] if unseen0 else None),
                        reading_status="pending_continuation", is_first_presentation=is_first0,
                        reading_group_id=grp_id, link_candidates_ref=link_ref,
                    )
                    s0_ptxt = f"来源：{title}\n{s0_vis}"
                    pre_seg0_qid, _ = self.store.enqueue_pending_subject(
                        original_exp_id=pre_seg0_exp_id, action_kind=action_kind, title=title,
                        perception_text=s0_ptxt, expires_utc=expires_utc,
                        reading_group_id=grp_id, segment_start_char=s0_p_start, segment_end_char=s0_p_end,
                    )
                    seg_exp_ids.append(int(pre_seg0_exp_id))
                    for s_idx, seg in enumerate(segments[1:], start=1):
                        is_last = (s_idx == len(segments) - 1)
                        q_res = self._record_single_segment(
                            lane=lane, action_kind="reading_continuation_segment", snap_id=snap_id, snap=snap,
                            url=url, title=title, total_chars=total, seg=seg,
                            selected={
                                **pres_meta,
                                "read_mode": "full_segmented", "segment_index": s_idx,
                                "segment_count": len(segments), "reading_group_id": grp_id,
                                "is_group_final_segment": is_last, "is_logical_event_start": False,
                                "is_logical_event_end": is_last,
                                "precomputed_token_ids": (seg_tok_slices[s_idx] if seg_tok_slices is not None else None),
                            },
                            unselected_candidates=[], search_mode=search_mode,
                            note=f"{note}|seg_{s_idx}_of_{len(segments)}", per_gen_wall_sec=per_gen_wall_sec,
                            expires_utc=expires_utc, acquisition_kind=eff_acq, presentation_origin=eff_origin,
                            snapshot_fetched_utc=eff_fetched_utc, reading_group_id=grp_id,
                            link_candidates_ref=link_ref, enqueue_only=True, defer_group_wb_and_wake=False,
                            include_source_header=False, is_logical_event_start=False, is_logical_event_end=is_last,
                            precomputed_token_ids=(seg_tok_slices[s_idx] if seg_tok_slices is not None else None),
                        )
                        seg_exp_ids.append(int(q_res["exp_id"]))
                        queued_segs.append({"exp_id": q_res["exp_id"], "start_char": seg["start_char"], "end_char": seg["end_char"], "queue_id": q_res.get("queue_id")})
                    if on_presentation_bound is not None:
                        on_presentation_bound({
                            "presentation_id": presentation_id,
                            "exp_id": int(pre_seg0_exp_id),
                            "reading_group_id": grp_id,
                            "segment_exp_ids": list(seg_exp_ids),
                            "segment_count": len(segments),
                        })

            first_res = self._record_single_segment(
                lane=lane,
                action_kind=action_kind,
                snap_id=snap_id,
                snap=snap,
                url=url,
                title=title,
                total_chars=total,
                seg=first_seg,
                selected={
                    **selected,
                    **pres_meta,
                    "read_mode": "full_segmented",
                    "segment_index": 0,
                    "segment_count": len(segments),
                    "is_group_final_segment": not multi_seg,
                    "is_logical_event_start": True,
                    "is_logical_event_end": not multi_seg,
                    "precomputed_token_ids": (seg_tok_slices[0] if seg_tok_slices is not None else None),
                    **({"token_align_meta": align_meta} if align_meta else {}),
                },
                unselected_candidates=unselected_candidates,
                search_mode=search_mode,
                note=note,
                per_gen_wall_sec=per_gen_wall_sec,
                expires_utc=expires_utc,
                acquisition_kind=eff_acq,
                presentation_origin=eff_origin,
                snapshot_fetched_utc=eff_fetched_utc,
                reading_group_id=grp_id,
                link_candidates_ref=link_ref,
                enqueue_only=enqueue_only,
                defer_group_wb_and_wake=multi_seg,
                include_source_header=True,
                is_logical_event_start=True,
                is_logical_event_end=not multi_seg,
                precomputed_token_ids=(seg_tok_slices[0] if seg_tok_slices is not None else None),
                pre_enqueued_exp_id=pre_seg0_exp_id,
                pre_enqueued_queue_id=pre_seg0_qid,
                has_following_segs_override=multi_seg if pre_seg0_exp_id is not None else None,
                on_presentation_bound=(on_presentation_bound if pre_seg0_exp_id is None else None),
                presentation_id=presentation_id,
            )
            if multi_seg and pre_seg0_exp_id is None:
                # Queue remaining segments durably when seg0 was deferred/paused/enqueue_only!
                seg_exp_ids.append(int(first_res["exp_id"]))
                for s_idx, seg in enumerate(segments[1:], start=1):
                    is_last = (s_idx == len(segments) - 1)
                    q_res = self._record_single_segment(
                        lane=lane,
                        action_kind="reading_continuation_segment",
                        snap_id=snap_id,
                        snap=snap,
                        url=url,
                        title=title,
                        total_chars=total,
                        seg=seg,
                        selected={
                            **pres_meta,
                            "read_mode": "full_segmented",
                            "segment_index": s_idx,
                            "segment_count": len(segments),
                            "reading_group_id": grp_id,
                            "is_group_final_segment": is_last,
                            "is_logical_event_start": False,
                            "is_logical_event_end": is_last,
                            "precomputed_token_ids": (seg_tok_slices[s_idx] if seg_tok_slices is not None else None),
                        },
                        unselected_candidates=[],
                        search_mode=search_mode,
                        note=f"{note}|seg_{s_idx}_of_{len(segments)}",
                        per_gen_wall_sec=per_gen_wall_sec,
                        expires_utc=expires_utc,
                        acquisition_kind=eff_acq,
                        presentation_origin=eff_origin,
                        snapshot_fetched_utc=eff_fetched_utc,
                        reading_group_id=grp_id,
                        link_candidates_ref=link_ref,
                        enqueue_only=True,
                        defer_group_wb_and_wake=False,
                        include_source_header=False,
                        is_logical_event_start=False,
                        is_logical_event_end=is_last,
                        precomputed_token_ids=(seg_tok_slices[s_idx] if seg_tok_slices is not None else None),
                    )
                    seg_exp_ids.append(int(q_res["exp_id"]))
                    queued_segs.append({"exp_id": q_res["exp_id"], "start_char": seg["start_char"], "end_char": seg["end_char"], "queue_id": q_res.get("queue_id")})
                if on_presentation_bound is not None:
                    on_presentation_bound({
                        "presentation_id": presentation_id,
                        "exp_id": int(first_res["exp_id"]),
                        "reading_group_id": grp_id,
                        "segment_exp_ids": list(seg_exp_ids),
                        "segment_count": len(segments),
                    })
            first_res["reading_group_id"] = grp_id
            first_res["read_mode"] = "full_segmented"
            first_res["segment_count"] = len(segments)
            first_res["queued_continuation_segments"] = queued_segs
            if presentation_id:
                first_res["presentation_id"] = presentation_id
            if align_meta:
                first_res["token_align_meta"] = align_meta
            return first_res

        # Default fragment_browse: ONLY present this requested segment; NEVER auto-stuff remaining text or links!
        if exact_segment_chars is not None:
            sl = slice_exact_segment(full_s, offset=scroll_offset, segment_chars=exact_segment_chars)
        else:
            vp = slice_viewport(full_s, offset=scroll_offset, viewport_chars=(viewport_chars or DEFAULT_VIEWPORT_CHARS))
            sl = {
                "visible_text": vp["visible_text"],
                "start_char": vp["scroll_offset"],
                "end_char": vp["end_offset"],
                "scroll_offset": vp["scroll_offset"],
                "viewport_chars": vp["viewport_chars"],
                "total_chars": vp["total_chars"],
                "has_more": vp["has_more"],
                "next_cursor_char": vp["next_offset"],
            }
        pres_sel = {**selected, "presentation_id": presentation_id} if presentation_id else selected
        res = self._record_single_segment(
            lane=lane,
            action_kind=action_kind,
            snap_id=snap_id,
            snap=snap,
            url=url,
            title=title,
            total_chars=total,
            seg=sl,
            selected=pres_sel,
            unselected_candidates=unselected_candidates,
            search_mode=search_mode,
            note=note,
            per_gen_wall_sec=per_gen_wall_sec,
            expires_utc=expires_utc,
            acquisition_kind=eff_acq,
            presentation_origin=eff_origin,
            snapshot_fetched_utc=eff_fetched_utc,
            reading_group_id=grp_id,
            link_candidates_ref=link_ref,
            enqueue_only=enqueue_only,
            on_presentation_bound=on_presentation_bound,
            presentation_id=presentation_id,
        )
        res["reading_group_id"] = grp_id
        res["read_mode"] = "fragment_browse"
        if presentation_id:
            res["presentation_id"] = presentation_id
        return res

    def _record_single_segment(
        self,
        *,
        lane: str,
        action_kind: str,
        snap_id: int | None,
        snap: dict[str, Any] | None,
        url: str,
        title: str,
        total_chars: int,
        seg: dict[str, Any],
        selected: dict[str, Any],
        unselected_candidates: list[dict[str, Any]],
        search_mode: str,
        note: str,
        per_gen_wall_sec: float | None,
        expires_utc: str | None,
        acquisition_kind: str,
        presentation_origin: str,
        snapshot_fetched_utc: str,
        reading_group_id: str,
        link_candidates_ref: dict[str, Any],
        enqueue_only: bool = False,
        defer_group_wb_and_wake: bool = False,
        include_source_header: bool = True,
        is_logical_event_start: bool = True,
        is_logical_event_end: bool = True,
        precomputed_token_ids: list[int] | None = None,
        pre_enqueued_exp_id: int | None = None,
        pre_enqueued_queue_id: int | None = None,
        has_following_segs_override: bool | None = None,
        on_presentation_bound: Callable[[dict[str, Any]], None] | None = None,
        presentation_id: str = "",
    ) -> dict[str, Any]:
        p_start = int(seg.get("token_aligned_start_char", seg["start_char"]))
        p_end = int(seg.get("token_aligned_end_char", seg["end_char"]))
        if "token_aligned_start_char" in seg or "token_aligned_end_char" in seg:
            selected = {
                **selected,
                "planned_char_range": [int(seg.get("planned_start_char", seg["start_char"])), int(seg.get("planned_end_char", seg["end_char"]))],
                "token_aligned_char_range": [p_start, p_end],
                **({"cross_boundary_shift_chars": seg["cross_boundary_shift_chars"]} if "cross_boundary_shift_chars" in seg else {}),
            }
        vis_txt = str(seg["visible_text"])
        prior_seen, is_first = self._compute_seen_intervals_for_group(
            lane=lane, group_id=reading_group_id, snapshot_id=snap_id, url=url
        )
        unseen_before = compute_unseen_intervals(total_chars, prior_seen)
        next_cur_init = unseen_before[0][0] if unseen_before else None
        presented_utc = utc_now()
        init_status = "pending_continuation" if (enqueue_only or pre_enqueued_exp_id is not None) else "fragment_not_perceived"
        attempt_subject = lane == "subject" and self._runner is not None
        if pre_enqueued_exp_id is not None:
            exp_id = int(pre_enqueued_exp_id)
        else:
            exp_id = self.store.record_experience(
                lane=lane,
                action_kind=action_kind,
                snapshot_id=snap_id,
                url=url,
                title=title,
                scroll_offset=int(seg["scroll_offset"]),
                viewport_chars=int(seg["viewport_chars"]),
                total_chars=int(total_chars),
                visible_text=vis_txt,
                selected=selected,
                unselected_candidates=unselected_candidates,
                change_status=str(snap["diff_status"]) if snap else "n/a",
                diff_summary=str(snap["diff_summary"]) if snap else "",
                search_mode=search_mode,
                consumed_by_subject=False,
                note=note,
                acquisition_kind=acquisition_kind,
                presentation_origin=presentation_origin,
                snapshot_fetched_utc=snapshot_fetched_utc,
                presented_utc=presented_utc,
                presented_start_char=p_start,
                presented_end_char=p_end,
                unseen_intervals=unseen_before,
                next_cursor_char=next_cur_init,
                reading_status=init_status,
                is_first_presentation=is_first,
                reading_group_id=reading_group_id,
                link_candidates_ref=link_candidates_ref,
            )
        if has_following_segs_override is not None:
            defer_group_wb_and_wake = bool(has_following_segs_override)
        out: dict[str, Any] = {
            "exp_id": exp_id,
            "lane": lane,
            "action_kind": action_kind,
            "acquisition_kind": acquisition_kind,
            "presentation_origin": presentation_origin,
            "snapshot_fetched_utc": snapshot_fetched_utc,
            "presented_utc": presented_utc,
            "is_first_presentation": is_first,
            "snapshot_id": snap_id,
            "url": url,
            "title": title,
            "viewport": {
                "visible_text": vis_txt,
                "scroll_offset": p_start,
                "end_offset": p_end,
                "viewport_chars": len(vis_txt),
                "total_chars": int(total_chars),
                "has_more": bool(p_end < total_chars),
                "next_offset": int(seg["next_cursor_char"]) if seg.get("next_cursor_char") is not None else None,
            },
            "presented_interval": [p_start, p_end],
            "unseen_intervals": unseen_before,
            "next_cursor_char": next_cur_init,
            "reading_status": init_status,
            "link_candidates_ref": link_candidates_ref,
            "change_status": str(snap["diff_status"]) if snap else "n/a",
            "diff_summary": str(snap["diff_summary"]) if snap else "",
            "subject_perceived": False,
            "gate": None,
            "generation": None,
        }
        if attempt_subject and vis_txt.strip():
            # Wrap source header ONLY on logical event start (never repeat `"来源：<title>\n"` per technical slice!).
            perception_text = f"来源：{title}\n{vis_txt}" if include_source_header else vis_txt
            if enqueue_only:
                qid, _qnew = self.store.enqueue_pending_subject(
                    original_exp_id=exp_id,
                    action_kind=action_kind,
                    title=title,
                    perception_text=perception_text,
                    expires_utc=expires_utc,
                    reading_group_id=reading_group_id,
                    segment_start_char=p_start,
                    segment_end_char=p_end,
                )
                out["queued_continuation"] = True
                out["queue_id"] = qid
                return out
            if pre_enqueued_queue_id is None:
                sig_pre = self._is_paused_or_stopped()
                if sig_pre is not None:
                    qid, _qnew = self.store.enqueue_pending_subject(
                        original_exp_id=exp_id,
                        action_kind=action_kind,
                        title=title,
                        perception_text=perception_text,
                        expires_utc=expires_utc,
                        reading_group_id=reading_group_id,
                        segment_start_char=p_start,
                        segment_end_char=p_end,
                    )
                    with self.store._tx():
                        self.store.conn.execute(
                            "UPDATE pending_subject_queue SET pause_reason=?, updated_utc=? WHERE queue_id=? AND status='queued'",
                            (f"arrived_while_{sig_pre}", utc_now(), qid),
                        )
                        self.store.conn.execute(
                            "UPDATE experience_events SET consumed_by_subject=0, reading_status='pending_continuation', note=? WHERE exp_id=?",
                            (f"{note}|queued_while_user_{sig_pre}:q{qid}"[:400], exp_id),
                        )
                    if on_presentation_bound is not None:
                        on_presentation_bound({"presentation_id": presentation_id, "exp_id": int(exp_id), "reading_group_id": reading_group_id, "segment_exp_ids": [int(exp_id)], "segment_count": 1})
                    out["interrupted_by"] = sig_pre
                    out["queued_while_paused"] = True
                    out["queue_id"] = qid
                    out["reading_status"] = "pending_continuation"
                    return out
                if getattr(self._runner, "pending_gen", None) is not None or self._active_pending_queue_count() > 0:
                    qid, _qnew = self.store.enqueue_pending_subject(
                        original_exp_id=exp_id,
                        action_kind=action_kind,
                        title=title,
                        perception_text=perception_text,
                        expires_utc=expires_utc,
                        reading_group_id=reading_group_id,
                        segment_start_char=p_start,
                        segment_end_char=p_end,
                    )
                    tag = "queued_behind_pending_gen" if getattr(self._runner, "pending_gen", None) is not None else "queued_behind_active_queue"
                    with self.store._tx():
                        self.store.conn.execute(
                            "UPDATE experience_events SET consumed_by_subject=0, reading_status='pending_continuation', note=? WHERE exp_id=?",
                            (f"{note}|{tag}:q{qid}"[:400], exp_id),
                        )
                    if on_presentation_bound is not None:
                        on_presentation_bound({"presentation_id": presentation_id, "exp_id": int(exp_id), "reading_group_id": reading_group_id, "segment_exp_ids": [int(exp_id)], "segment_count": 1})
                    out[tag] = True
                    out["queued_behind_pending_gen"] = getattr(self._runner, "pending_gen", None) is not None
                    out["queue_id"] = qid
                    out["reading_status"] = "pending_continuation"
                    return out
            ctx_start_before = int(getattr(self._runner, "context_start_abs_pos", 0))
            ctx_end_before = ctx_start_before + len(getattr(self._runner, "active_context_ids", []))
            # Durably enqueue seg0 as `processing` BEFORE calling perceive_external_text so a hard kill
            # mid-forward can NEVER leave an empty queue with an unrecoverable 0/N `in_progress` row!
            if pre_enqueued_queue_id is not None:
                qid_seg0 = int(pre_enqueued_queue_id)
            else:
                qid_seg0, _ = self.store.enqueue_pending_subject(
                    original_exp_id=exp_id, action_kind=action_kind, title=title, perception_text=perception_text, expires_utc=expires_utc,
                    reading_group_id=reading_group_id, segment_start_char=p_start, segment_end_char=p_end,
                )
            with self.store._tx():
                self.store.conn.execute(
                    "UPDATE pending_subject_queue SET status='processing', attempts=attempts+1, pre_perceive_ctx_start=?, pre_perceive_ctx_end=?, updated_utc=? WHERE queue_id=?",
                    (ctx_start_before, ctx_end_before, utc_now(), qid_seg0),
                )
            if on_presentation_bound is not None:
                on_presentation_bound({"presentation_id": presentation_id, "exp_id": int(exp_id), "reading_group_id": reading_group_id, "segment_exp_ids": [int(exp_id)], "segment_count": 1})
            try:
                perc = self._runner.perceive_external_text(
                    perception_text,
                    label=action_kind,
                    event_id=f"web_exp_{exp_id}",
                    external_interrupt_cb=lambda _n: self._map_control_signal(),
                    defer_assoc_writeback=defer_group_wb_and_wake,
                    is_logical_event_start=is_logical_event_start,
                    is_logical_event_end=is_logical_event_end,
                    precomputed_token_ids=precomputed_token_ids,
                )
            except KeyboardInterrupt:
                with self.store._tx():
                    self.store.conn.execute(
                        "UPDATE pending_subject_queue SET status='partial_pending', pause_reason='paused_by_user', updated_utc=? WHERE queue_id=?",
                        (utc_now(), qid_seg0),
                    )
                    self.store.conn.execute(
                        "UPDATE experience_events SET consumed_by_subject=0, reading_status='pending_continuation', note=? WHERE exp_id=?",
                        (f"{note}|perception_partial_pending:paused_by_user"[:400], exp_id),
                    )
                out["interrupted_by"] = "paused_by_user"
                out["partial_pending"] = True
                out["queue_id"] = qid_seg0
                out["reading_status"] = "pending_continuation"
                return out
            except Exception as exc:
                with self.store._tx():
                    self.store.conn.execute(
                        "UPDATE pending_subject_queue SET status='skipped_failed', skip_reason=?, updated_utc=? WHERE queue_id=?",
                        (f"perception_failed:{type(exc).__name__}", utc_now(), qid_seg0),
                    )
                    self.store.conn.execute(
                        "UPDATE experience_events SET consumed_by_subject=0, note=? WHERE exp_id=?",
                        (f"{note}|perception_failed:{type(exc).__name__}"[:400], exp_id),
                    )
                raise
            if bool((perc or {}).get("paused") is True) or (
                isinstance(perc, dict) and perc.get("ok") is False and perc.get("pause_reason")
            ):
                p_cur = int(perc.get("consumed_tokens") or 0)
                p_tot = int(perc.get("total_tokens") or 0)
                p_rsn = str(perc.get("pause_reason") or "paused")
                with self.store._tx():
                    self.store.conn.execute(
                        "UPDATE pending_subject_queue SET status='partial_pending', consumed_tokens=?, total_tokens=?, pause_reason=?, updated_utc=? WHERE queue_id=?",
                        (p_cur, p_tot, p_rsn[:100], utc_now(), qid_seg0),
                    )
                    self.store.conn.execute(
                        "UPDATE experience_events SET consumed_by_subject=0, reading_status='pending_continuation', note=? WHERE exp_id=?",
                        (f"{note}|perception_partial_pending:{p_cur}/{p_tot}:{p_rsn}"[:400], exp_id),
                    )
                out["partial_pending"] = True
                out["consumed_tokens_cursor"] = p_cur
                out["total_tokens"] = p_tot
                out["interrupted_by"] = p_rsn
                out["queue_id"] = qid_seg0
                out["reading_status"] = "pending_continuation"
                return out
            tok_n = int((perc or {}).get("tokens") or 0)
            if tok_n <= 0:
                is_ne = bool(perception_text.strip())
                with self.store._tx():
                    self.store.conn.execute(
                        "UPDATE pending_subject_queue SET status='skipped_empty', skip_reason=?, consumed_tokens=0, updated_utc=? WHERE queue_id=?",
                        ("nonempty_event_zero_tokens" if is_ne else "perception_zero_tokens", utc_now(), qid_seg0),
                    )
                    self.store.conn.execute(
                        "UPDATE experience_events SET consumed_by_subject=0, note=? WHERE exp_id=?",
                        (f"{note}|perception_zero_tokens"[:400], exp_id),
                    )
                return out
            ctx_start_after = int(getattr(self._runner, "context_start_abs_pos", 0))
            ctx_end_after = ctx_start_after + len(getattr(self._runner, "active_context_ids", []))
            if ctx_end_after > ctx_end_before:
                span_end = ctx_end_after
                span_start = span_end - tok_n
            else:
                span_start = ctx_end_before
                span_end = ctx_end_before + tok_n
            with self.store._tx():
                self.store.conn.execute(
                    "UPDATE experience_events SET consumed_by_subject=1 WHERE exp_id=?",
                    (exp_id,),
                )
                self.store.conn.execute(
                    "UPDATE pending_subject_queue SET status='consumed', consumed_tokens=?, input_span_start_abs_pos=?, input_span_end_abs_pos=?, updated_utc=? WHERE queue_id=?",
                    (tok_n, span_start, span_end, utc_now(), qid_seg0),
                )
            self._refresh_reading_status_after_consume(exp_id)
            updated_exp = self.store.query_one(
                "SELECT reading_status, unseen_intervals_json, next_cursor_char FROM experience_events WHERE exp_id=?", (exp_id,)
            ) or {}
            out["reading_status"] = str(updated_exp.get("reading_status") or "")
            out["unseen_intervals"] = json.loads(updated_exp.get("unseen_intervals_json") or "[]")
            out["next_cursor_char"] = updated_exp.get("next_cursor_char")
            self._append_recent_exp_id(exp_id)
            self._record_exp_token_span(
                exp_id,
                span_start,
                span_end,
                ctx_start_at_perception=ctx_start_after,
                ctx_end_at_perception=ctx_end_after,
            )
            if defer_group_wb_and_wake:
                self._save_group_acc(reading_group_id, perc.get("deferred_acc"))
            if not is_logical_event_end and perc.get("deferred_mod") is not None:
                self._save_group_mod(reading_group_id, perc.get("deferred_mod"))
            out["subject_perceived"] = True
            out["perception"] = {"tokens": tok_n, "spikes": perc.get("spikes")}
            sig = self._is_paused_or_stopped()
            if sig is not None:
                out["interrupted_by"] = sig
                return out
            if defer_group_wb_and_wake:
                out["technical_segment_deferred_wake"] = True
                return out
            gate = self._runner.decide_opportunity(spikes=int(perc.get("spikes", 0)), is_post_event=True)
            out["gate"] = gate
            if gate.get("gate_opened"):
                out["generation"] = self._run_and_record_generation(
                    decision_source=str(gate["decision_source"]),
                    per_gen_wall_sec=per_gen_wall_sec,
                )
        return out

    def continue_reading(
        self,
        exp_id_or_group: int | str,
        *,
        lane: str = "subject",
        read_mode: str = "fragment_browse",
        segment_chars: int | None = None,
        per_gen_wall_sec: float | None = 45.0,
    ) -> dict[str, Any]:
        """Continue reading ONLY uncovered unread gaps (subtracts consumed AND in-flight intervals; dedups concurrent/paused repeats)."""
        with self._op_lock:
            if isinstance(exp_id_or_group, int) or str(exp_id_or_group).isdigit():
                base = self.store.query_one("SELECT * FROM experience_events WHERE exp_id=?", (int(exp_id_or_group),))
            else:
                base = self.store.query_one(
                    "SELECT * FROM experience_events WHERE reading_group_id=? ORDER BY exp_id DESC LIMIT 1",
                    (str(exp_id_or_group),),
                )
            if not base:
                raise ValueError(f"未找到可续读记录：{exp_id_or_group}")
            snap_id = base.get("snapshot_id")
            if snap_id is None:
                raise ValueError("该记录无关联快照，无法续读。")
            snap = self.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (int(snap_id),))
            if not snap:
                raise ValueError(f"未找到快照：{snap_id}")
            grp = str(base.get("reading_group_id") or "")
            full_text = str(snap["parsed_text"])
            ledger = self._compute_interval_ledger_for_group(
                lane=lane,
                group_id=grp,
                snapshot_id=int(snap_id),
                url=str(snap["final_url"]),
                total_chars=len(full_text),
            )
            gaps = ledger["unread_gaps"]
            if not gaps:
                if ledger["in_flight_intervals"]:
                    return {
                        "status": "already_queued_dedup",
                        "reading_group_id": grp,
                        "snapshot_id": int(snap_id),
                        "consumed_intervals": ledger["consumed_intervals"],
                        "in_flight_intervals": ledger["in_flight_intervals"],
                        "unread_gaps": [],
                    }
                return {
                    "status": "already_complete",
                    "reading_group_id": grp,
                    "snapshot_id": int(snap_id),
                    "consumed_intervals": ledger["consumed_intervals"],
                    "in_flight_intervals": [],
                    "unseen_intervals": [],
                }
            if read_mode == "full_segmented":
                # Split ONLY uncovered gaps — NEVER re-feed already-consumed or already-queued middle intervals!
                all_segs: list[dict[str, Any]] = []
                for g_start, g_end in gaps:
                    sub_txt = full_text[int(g_start):int(g_end)]
                    sub_segs = self._split_text_into_segments(
                        sub_txt,
                        scroll_offset=0,
                        title=str(snap["title"]),
                        exact_segment_chars=segment_chars,
                    )
                    for ss in sub_segs:
                        all_segs.append({
                            **ss,
                            "start_char": int(g_start) + int(ss["start_char"]),
                            "end_char": int(g_start) + int(ss["end_char"]),
                            "scroll_offset": int(g_start) + int(ss["start_char"]),
                        })
                gap_tok_slices: list[list[int]] | None = None
                gap_align_meta: dict[str, Any] = {}
                if lane == "subject" and self._runner is not None and all_segs:
                    all_segs, gap_tok_slices, gap_align_meta = self._align_and_coalesce_segments(
                        title=str(snap["title"]), segments=all_segs, total_chars=len(full_text)
                    )
                multi_gap = bool(lane == "subject" and len(all_segs) > 1)
                link_ref = self._build_link_candidates_ref(snap)
                first_res = self._record_single_segment(
                    lane=lane,
                    action_kind="continue_reading",
                    snap_id=int(snap_id),
                    snap=snap,
                    url=str(snap["final_url"]),
                    title=str(snap["title"]),
                    total_chars=len(full_text),
                    seg=all_segs[0],
                    selected={
                        "snapshot_id": int(snap_id), "read_mode": "full_segmented", "gap_fill_only": True,
                        "segment_index": 0, "segment_count": len(all_segs), "reading_group_id": grp,
                        "is_group_final_segment": not multi_gap,
                        "is_logical_event_start": True,
                        "is_logical_event_end": not multi_gap,
                        "precomputed_token_ids": (gap_tok_slices[0] if gap_tok_slices is not None else None),
                    },
                    unselected_candidates=[],
                    search_mode="",
                    note=f"continue_reading_gap_0_of_{len(all_segs)}",
                    per_gen_wall_sec=per_gen_wall_sec,
                    expires_utc=None,
                    acquisition_kind="local_pre_fetched_snapshot",
                    presentation_origin="subject_explicit_request" if lane == "subject" else "operator_isolated_manual",
                    snapshot_fetched_utc=str(snap.get("fetched_utc") or ""),
                    reading_group_id=grp,
                    link_candidates_ref=link_ref,
                    enqueue_only=False,
                    defer_group_wb_and_wake=multi_gap,
                    include_source_header=True,
                    is_logical_event_start=True,
                    is_logical_event_end=not multi_gap,
                    precomputed_token_ids=(gap_tok_slices[0] if gap_tok_slices is not None else None),
                )
                queued_segs: list[dict[str, Any]] = []
                if multi_gap:
                    for s_idx, seg in enumerate(all_segs[1:], start=1):
                        is_last = (s_idx == len(all_segs) - 1)
                        qr = self._record_single_segment(
                            lane=lane,
                            action_kind="reading_continuation_segment",
                            snap_id=int(snap_id),
                            snap=snap,
                            url=str(snap["final_url"]),
                            title=str(snap["title"]),
                            total_chars=len(full_text),
                            seg=seg,
                            selected={
                                "snapshot_id": int(snap_id), "read_mode": "full_segmented", "gap_fill_only": True,
                                "segment_index": s_idx, "segment_count": len(all_segs), "reading_group_id": grp,
                                "is_group_final_segment": is_last,
                                "is_logical_event_start": False,
                                "is_logical_event_end": is_last,
                                "precomputed_token_ids": (gap_tok_slices[s_idx] if gap_tok_slices is not None else None),
                            },
                            unselected_candidates=[],
                            search_mode="",
                            note=f"continue_reading_gap_{s_idx}_of_{len(all_segs)}",
                            per_gen_wall_sec=per_gen_wall_sec,
                            expires_utc=None,
                            acquisition_kind="local_pre_fetched_snapshot",
                            presentation_origin="subject_explicit_request" if lane == "subject" else "operator_isolated_manual",
                            snapshot_fetched_utc=str(snap.get("fetched_utc") or ""),
                            reading_group_id=grp,
                            link_candidates_ref=link_ref,
                            enqueue_only=True,
                            include_source_header=False,
                            is_logical_event_start=False,
                            is_logical_event_end=is_last,
                            precomputed_token_ids=(gap_tok_slices[s_idx] if gap_tok_slices is not None else None),
                        )
                        queued_segs.append({"exp_id": qr["exp_id"], "start_char": seg["start_char"], "end_char": seg["end_char"], "queue_id": qr.get("queue_id")})
                first_res["reading_group_id"] = grp
                first_res["read_mode"] = "full_segmented"
                first_res["gap_fill_intervals"] = [[s["start_char"], s["end_char"]] for s in all_segs]
                first_res["segment_count"] = len(all_segs)
                first_res["queued_continuation_segments"] = queued_segs
                return first_res

            # fragment_browse: preserve TRUE full_text length & trailing unread ranges (NEVER slice full_text[:g0_end]!)
            g0_start, g0_end = int(gaps[0][0]), int(gaps[0][1])
            gap_len = g0_end - g0_start
            eff_len = gap_len if segment_chars is None else min(gap_len, int(segment_chars))
            return self._record_and_optionally_perceive(
                lane=lane,
                action_kind="continue_reading",
                snap_id=int(snap_id),
                snap=snap,
                url=str(snap["final_url"]),
                title=str(snap["title"]),
                full_text=full_text,
                scroll_offset=g0_start,
                viewport_chars=eff_len,
                exact_segment_chars=eff_len,
                selected={"snapshot_id": int(snap_id), "continued_from_char": g0_start, "gap_end_char": g0_end, "gap_fill_only": True, "reading_group_id": grp},
                unselected_candidates=[],
                note=f"continue_reading_gap_{g0_start}_{g0_start + eff_len}",
                per_gen_wall_sec=per_gen_wall_sec,
                acquisition_kind="local_pre_fetched_snapshot",
                presentation_origin="subject_explicit_request" if lane == "subject" else "operator_isolated_manual",
                snapshot_fetched_utc=str(snap.get("fetched_utc") or ""),
                read_mode="fragment_browse",
                reading_group_id=grp,
            )

    def revisit_reading(
        self,
        snapshot_id: int,
        *,
        offset: int = 0,
        viewport_chars: int | None = None,
        lane: str = "subject",
        per_gen_wall_sec: float | None = 45.0,
    ) -> dict[str, Any]:
        """Explicitly revisit a snapshot interval (marks is_first_presentation=False, keeps original snapshot)."""
        snap = self.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (int(snapshot_id),))
        if not snap:
            raise ValueError(f"未找到快照：{snapshot_id}")
        return self._record_and_optionally_perceive(
            lane=lane,
            action_kind="revisit_reading",
            snap_id=int(snapshot_id),
            snap=snap,
            url=str(snap["final_url"]),
            title=str(snap["title"]),
            full_text=str(snap["parsed_text"]),
            scroll_offset=int(offset),
            viewport_chars=viewport_chars,
            exact_segment_chars=viewport_chars,
            selected={"snapshot_id": int(snapshot_id), "revisit_offset": int(offset)},
            unselected_candidates=[],
            note=f"revisit_snapshot_{int(snapshot_id)}_at_{int(offset)}",
            per_gen_wall_sec=per_gen_wall_sec,
            acquisition_kind="local_pre_fetched_snapshot",
            presentation_origin="subject_explicit_request" if lane == "subject" else "operator_isolated_manual",
            snapshot_fetched_utc=str(snap.get("fetched_utc") or ""),
            read_mode="fragment_browse",
        )

    def retract_reading(self, reading_group_id_or_exp_id: int | str, *, reason: str = "retracted_by_request") -> dict[str, Any]:
        """Cross-DB partial retraction: retract ONLY unread remainder, keep consumed prefix & leave zero orphan `in_progress`."""
        with self._op_lock:
            if isinstance(reading_group_id_or_exp_id, int) or str(reading_group_id_or_exp_id).isdigit():
                eid = int(reading_group_id_or_exp_id)
                er = self.store.query_one("SELECT reading_group_id FROM experience_events WHERE exp_id=?", (eid,))
                target_eids = [eid]
                grp = str((er or {}).get("reading_group_id") or "")
            else:
                grp = str(reading_group_id_or_exp_id)
                rows = self.store.query_all(
                    "SELECT original_exp_id FROM pending_subject_queue WHERE reading_group_id=? AND status IN ('queued','processing','partial_pending') ORDER BY original_exp_id ASC",
                    (grp,),
                )
                target_eids = [int(r["original_exp_id"]) for r in rows]
            retracted_ids: list[int] = []
            preserved_partial_ids: list[int] = []
            subject_retracted_states: dict[int, str] = {}
            retracted_pending_accs: list[dict[str, Any]] = []
            for eid in target_eids:
                c_tok = 0
                if self._free_store is not None and getattr(self._free_store, "conn", None) is not None:
                    sr = self._free_store.retract_external_event_remainder(event_id=f"web_exp_{eid}", reason=reason)
                    c_tok = int(sr.get("consumed_tokens") or 0)
                    if sr.get("found"):
                        subject_retracted_states[eid] = str(sr["status"])
                    if isinstance(sr.get("pending_acc"), dict) and int(sr["pending_acc"].get("count") or 0) > 0:
                        retracted_pending_accs.append(sr["pending_acc"])
                ok = self.store.retract_pending_subject(eid, reason=reason, preserved_consumed_tokens=c_tok)
                if ok:
                    retracted_ids.append(eid)
                    if c_tok > 0:
                        preserved_partial_ids.append(eid)
            # Commit any deferred / mid-segment accumulator + close deferred mod + draw opportunity ONCE
            # when tail retraction makes the consumed prefix the new actual end of the logical event!
            flushed_acc = False
            mod_closure_info: dict[str, Any] | None = None
            tail_opportunity: dict[str, Any] | None = None
            tail_generation: dict[str, Any] | None = None
            already_closed = bool(grp and self.store.get_state(f"group_prefix_closed:{grp}", "") == "1")
            if grp and self._runner is not None:
                rem_active = self.store.query_one(
                    "SELECT queue_id FROM pending_subject_queue WHERE reading_group_id=? AND status IN ('queued','processing','partial_pending') LIMIT 1",
                    (grp,),
                )
                if rem_active is None:
                    g_mod = self._load_group_mod(grp)
                    g_acc = self._pop_group_acc(grp)
                else:
                    g_mod = None
                    g_acc = self._load_group_acc(grp)
                merged_acc: dict[str, Any] | None = None
                for acc_item in ([g_acc] if g_acc is not None else []) + retracted_pending_accs:
                    if merged_acc is None:
                        merged_acc = {
                            "sum_raw_phi": np.asarray(acc_item["sum_raw_phi"], dtype=np.float64).copy(),
                            "sum_h": np.asarray(acc_item["sum_h"], dtype=np.float64).copy(),
                            "count": int(acc_item["count"]),
                            "spikes": int(acc_item.get("spikes") or 0),
                        }
                    else:
                        merged_acc["sum_raw_phi"] = merged_acc["sum_raw_phi"] + np.asarray(acc_item["sum_raw_phi"], dtype=np.float64)
                        merged_acc["sum_h"] = merged_acc["sum_h"] + np.asarray(acc_item["sum_h"], dtype=np.float64)
                        merged_acc["count"] += int(acc_item["count"])
                        merged_acc["spikes"] += int(acc_item.get("spikes") or 0)
                if rem_active is None and not already_closed:
                    if g_mod is not None and callable(getattr(self._runner, "record_deferred_mod_tail_closure", None)):
                        mod_closure_info = self._runner.record_deferred_mod_tail_closure(
                            group_id=grp,
                            deferred_mod=g_mod,
                            reason="tail_retracted_no_refeed",
                        )
                    if merged_acc is not None and int(merged_acc["count"]) > 0:
                        self._runner.flush_group_accumulator(merged_acc, label=f"retract_flush:{grp}")
                        flushed_acc = True
                        self.store.set_state(f"group_prefix_closed:{grp}", "1")
                        if self._is_paused_or_stopped() is None and getattr(self._runner, "pending_gen", None) is None:
                            tail_opportunity = self._runner.decide_opportunity(
                                spikes=int(merged_acc["spikes"]), is_post_event=True
                            )
                            if tail_opportunity.get("gate_opened"):
                                tail_generation = self._run_and_record_generation(
                                    decision_source=str(tail_opportunity["decision_source"]),
                                    per_gen_wall_sec=45.0,
                                )
                    elif g_mod is not None:
                        self.store.set_state(f"group_prefix_closed:{grp}", "1")
                elif rem_active is not None and retracted_pending_accs and merged_acc is not None:
                    self._save_group_acc(grp, {
                        "sum_raw_phi": merged_acc["sum_raw_phi"].tolist(),
                        "sum_h": merged_acc["sum_h"].tolist(),
                        "count": int(merged_acc["count"]),
                        "spikes": int(merged_acc["spikes"]),
                    })
            elif retracted_pending_accs and self._runner is not None:
                for p_acc in retracted_pending_accs:
                    self._runner.flush_group_accumulator(p_acc, label=f"retract_flush_partial:{grp or 'single'}")
                    flushed_acc = True
            return {
                "reading_group_id": grp,
                "retracted_count": len(retracted_ids),
                "retracted_exp_ids": retracted_ids,
                "preserved_partial_exp_ids": preserved_partial_ids,
                "subject_retracted_states": subject_retracted_states,
                "flushed_prefix_accumulator": flushed_acc,
                "deferred_mod_closure": mod_closure_info,
                "tail_opportunity": tail_opportunity,
                "tail_generation": tail_generation,
                "prefix_already_closed": already_closed,
            }

    def _run_and_record_generation(
        self,
        *,
        decision_source: str,
        per_gen_wall_sec: float | None,
    ) -> dict[str, Any]:
        assert self._runner is not None and self._backend is not None
        # Capture ACTUAL effective input scope BEFORE generation runs (never rely solely on post-gen ctx!)
        pre_gen_scope = self._compute_context_scope()
        prev_pg = getattr(self._runner, "pending_gen", None)
        prev_ids_len = len(prev_pg.get("emitted_token_ids", [])) if isinstance(prev_pg, dict) else 0
        deadline = (time.monotonic() + float(per_gen_wall_sec)) if per_gen_wall_sec else None
        gen = self._runner.generate_until_eos_or_boundary(
            decision_source=decision_source,
            deadline_mono=deadline,
            external_interrupt_cb=lambda _n: self._map_control_signal(),
        )
        import hashlib as _hashlib

        all_ids = [int(x) for x in gen.get("output_token_ids", [])]
        full_decoded_exact = str(gen.get("raw_output_text", gen.get("private_text", "")))
        if all_ids:
            try:
                re_decoded = self._backend.decode_tokens(all_ids)
                if re_decoded:
                    full_decoded_exact = str(re_decoded)
            except Exception:
                pass
        if prev_ids_len > 0 and len(all_ids) >= prev_ids_len:
            delta_ids = all_ids[prev_ids_len:]
            delta_txt = self._backend.decode_tokens(delta_ids) if delta_ids else ""
            rec_source = f"{decision_source}|resumed_from_{prev_ids_len}"
            rec_tok_count = len(delta_ids)
        else:
            delta_ids = all_ids
            delta_txt = full_decoded_exact
            rec_source = decision_source
            rec_tok_count = len(all_ids)
        has_utf8_repl = ("\ufffd" in delta_txt) and ("\ufffd" not in full_decoded_exact)
        post_gen_scope = self._compute_context_scope()
        # Keep effective input span anchored to pre-gen active window, while preserving post-gen context!
        scope = dict(post_gen_scope)
        scope["pre_gen_context_start_abs_pos"] = pre_gen_scope["context_start_abs_pos"]
        scope["pre_gen_context_end_abs_pos"] = pre_gen_scope["context_end_abs_pos"]
        scope["pre_gen_effective_active_ctx_exp_ids"] = pre_gen_scope["effective_active_ctx_exp_ids"]
        scope["pre_gen_evicted_exp_ids"] = pre_gen_scope["evicted_exp_ids"]
        scope["post_gen_context_start_abs_pos"] = post_gen_scope["context_start_abs_pos"]
        scope["post_gen_context_end_abs_pos"] = post_gen_scope["context_end_abs_pos"]
        scope["delta_token_ids"] = delta_ids
        scope["prev_ids_len"] = prev_ids_len
        scope["total_token_ids_len"] = len(all_ids)
        scope["total_token_ids_sha256"] = _hashlib.sha256(json.dumps(all_ids).encode("utf-8")).hexdigest()
        delta_sha = _hashlib.sha256(json.dumps(delta_ids).encode("utf-8")).hexdigest()
        scope["delta_token_ids_sha256"] = delta_sha
        target_gen_seq_tmp = int(gen.get("gen_seq", self._runner.next_gen_seq - 1))
        scope["segment_key"] = f"{target_gen_seq_tmp}:{prev_ids_len}:{len(all_ids)}:{scope['total_token_ids_sha256']}:{str(gen.get('finish_reason', 'unknown'))}:{delta_sha}"
        # Lossless full-sequence decode preserved alongside partial delta chunk (protects split multi-byte UTF-8!)
        scope["full_decoded_exact"] = full_decoded_exact
        scope["full_decoded_exact_sha256"] = _hashlib.sha256(full_decoded_exact.encode("utf-8")).hexdigest()
        scope["partial_decode_utf8_split_detected"] = has_utf8_repl
        scope["preview_truncated"] = False

        raw_fin = str(gen.get("finish_reason", "unknown"))
        matched_stop_str = gen.get("matched_stop_string")
        matched_tok_raw = gen.get("matched_stop_token_id")
        matched_tok_id = int(matched_tok_raw) if (isinstance(matched_tok_raw, int) and not isinstance(matched_tok_raw, bool)) else None
        stop_source = str(gen.get("stop_source") or "").strip() or None
        forced_stop_raw = gen.get("forced_stop")
        forced_stop = forced_stop_raw if isinstance(forced_stop_raw, bool) else None
        snap_ids_raw = gen.get("stop_token_ids_snapshot")
        snap_ids = (
            [int(x) for x in snap_ids_raw if isinstance(x, int) and not isinstance(x, bool)]
            if isinstance(snap_ids_raw, (list, tuple))
            else []
        )
        # Strict evidence ONLY: never trust finish_reason label or non-empty _stop_set alone!
        eos_verified = bool(
            matched_tok_id is not None
            and stop_source == "tokenizer_eos_token_id"
            and forced_stop is False
            and not matched_stop_str
            and matched_tok_id in snap_ids
        )
        stop_cause = classify_stop_cause(
            raw_fin,
            eos_token_id_matched=eos_verified,
            matched_stop_token_id=matched_tok_id,
            stop_source=stop_source,
            forced_stop=forced_stop,
            matched_stop_string=str(matched_stop_str) if matched_stop_str else None,
        )
        scope["finish_reason_raw"] = raw_fin
        scope["matched_stop_token_id"] = matched_tok_id
        scope["stop_source"] = stop_source
        scope["forced_stop"] = forced_stop
        scope["stop_token_ids_snapshot"] = snap_ids
        scope["eos_token_id_verified"] = eos_verified
        scope["matched_stop_string"] = str(matched_stop_str) if matched_stop_str else None
        scope["stop_cause"] = stop_cause
        scope["model_kind"] = str(self._backend.backend_kind)
        scope["is_formal"] = bool(self._backend.is_formal)
        scope["run_id"] = str(self.store.get_state("subject_run_id", "") or self.store.get_state("run_id", ""))
        run_nonce_s = str(self.store.get_state("subject_run_genesis_nonce", "") or "")
        if run_nonce_s:
            scope["run_genesis_nonce"] = run_nonce_s
        scope["zero_token_eos_native"] = bool(
            len(all_ids) == 0 and eos_verified and raw_fin in ("eos", "native_eos")
        )
        active_load_id = str(self.store.get_state("active_load_instance_id", "") or "")
        active_load_sha = str(self.store.get_state("active_load_attestation_sha256", "") or "")
        if active_load_id:
            scope["load_instance_id"] = active_load_id
        if active_load_sha:
            scope["load_attestation_sha256"] = active_load_sha
        b_ident = self._backend.identity() if callable(getattr(self._backend, "identity", None)) else {}
        if isinstance(b_ident, dict):
            if b_ident.get("manifest_sha256"):
                scope["manifest_sha256"] = str(b_ident["manifest_sha256"])
            if b_ident.get("baseline_sha256"):
                scope["baseline_sha256"] = str(b_ident["baseline_sha256"])
            if b_ident.get("revision"):
                scope["base_revision"] = str(b_ident["revision"])
            adps = b_ident.get("active_adapters")
            if isinstance(adps, list) and len(adps) == 1:
                scope["active_adapter"] = str(adps[0])
        target_gen_seq = int(gen.get("gen_seq", self._runner.next_gen_seq - 1))
        existing_oid = self._has_recorded_model_output(
            gen_seq=target_gen_seq,
            resumed_from_len=prev_ids_len,
            total_token_ids_len=len(all_ids),
            total_token_ids_sha256=scope["total_token_ids_sha256"],
            finish_reason=raw_fin,
        )
        if existing_oid is not None:
            out_id = existing_oid
            dedup_reused = True
        else:
            dedup_reused = False
            out_id = self.store.record_model_output(
                gen_seq=target_gen_seq,
                model_kind=str(self._backend.backend_kind),
                is_formal=bool(self._backend.is_formal),
                decision_source=rec_source,
                finish_reason=raw_fin,
                tokens_count=rec_tok_count,
                active_ctx_tokens=len(self._runner.active_context_ids),
                perceived_exp_ids=list(self._recent_exp_ids),
                raw_text=delta_txt,
                context_scope=scope,
            )
        return {
            "output_id": out_id,
            "dedup_reused": dedup_reused,
            "gen_seq": target_gen_seq,
            "finish_reason": raw_fin,
            "stop_cause": stop_cause,
            "matched_stop_token_id": matched_tok_id,
            "stop_source": stop_source,
            "forced_stop": forced_stop,
            "eos_token_id_verified": eos_verified,
            "tokens": rec_tok_count,
            "total_gen_tokens": len(all_ids),
            "resumed_from_len": prev_ids_len,
            "visibility": "private_only",
            "raw_text": delta_txt,
            "full_decoded_exact": full_decoded_exact,
            "partial_decode_utf8_split_detected": has_utf8_repl,
            "pre_gen_effective_active_ctx_exp_ids": pre_gen_scope["effective_active_ctx_exp_ids"],
        }

    def serendipity_encounter(
        self,
        *,
        lane: str = "subject",
        viewport_chars: int | None = DEFAULT_VIEWPORT_CHARS,
        fetch_article: bool = True,
        per_gen_wall_sec: float | None = 45.0,
        read_mode: str = "fragment_browse",
        exact_segment_chars: int | None = None,
    ) -> dict[str, Any]:
        """Randomly pick one candidate from public pool (content-free RNG); record unselected items."""
        if lane == "subject":
            sig = self._is_paused_or_stopped()
            if sig is not None:
                return {"status": "blocked_by_user_control", "control": sig, "fetched": False, "rng_drawn": False, "subject_perceived": False}
        if not self._candidate_pool:
            self.refresh_sources()
        if not self._candidate_pool:
            raise RuntimeError("没有可用公开候选条目（RSS 均失败或为空）。")
        idx = int(self._rng.integers(0, len(self._candidate_pool)))
        self._persist_rng()
        chosen = self._candidate_pool[idx]
        # Fix Item 12: record ALL unselected candidates (never silently chop at [:20]!)
        unselected = [
            {"source_id": x["source_id"], "title": x["title"], "url": x["url"]}
            for i, x in enumerate(self._candidate_pool)
            if i != idx
        ]

        snap_id: int | None = int(chosen["feed_snapshot_id"]) if chosen.get("feed_snapshot_id") else None
        snap: dict[str, Any] | None = None
        full_text = str(chosen.get("summary") or chosen.get("title") or "")
        title = str(chosen.get("title") or "")
        url = str(chosen.get("url") or "")
        note = "rss_summary_only"

        if fetch_article and url:
            try:
                snap_id, snap = self._fetch_and_store_page(source_id=str(chosen["source_id"]), url=url)
                if snap and len(str(snap["parsed_text"]).strip()) >= 40:
                    full_text = str(snap["parsed_text"])
                    title = str(snap["title"] or title)
                    note = "full_page_fetched"
                else:
                    note = "page_short_kept_rss_summary"
            except Exception as exc:
                note = f"article_fetch_fallback_to_rss:{type(exc).__name__}"

        return self._record_and_optionally_perceive(
            lane=lane,
            action_kind="serendipity_cold_start",
            snap_id=snap_id,
            snap=snap,
            url=url,
            title=title,
            full_text=full_text,
            scroll_offset=0,
            viewport_chars=viewport_chars,
            selected={"source_id": chosen["source_id"], "title": title, "url": url, "pool_index": idx, "pool_size": len(self._candidate_pool)},
            unselected_candidates=unselected,
            note=note,
            per_gen_wall_sec=per_gen_wall_sec,
            acquisition_kind=("live_http_fetch" if note in ("full_page_fetched", "page_short_kept_rss_summary") else "live_rss_summary"),
            presentation_origin=("live_serendipity_fetch" if lane == "subject" else "operator_isolated_manual"),
            snapshot_fetched_utc=str(snap.get("fetched_utc") or "") if snap else "",
            read_mode=read_mode,
            exact_segment_chars=exact_segment_chars,
        )

    def browse_url(
        self,
        url: str,
        *,
        lane: str = "manual_browser_isolated",
        action_kind: str = "open_url",
        source_id: str = "manual_url",
        scroll_offset: int = 0,
        viewport_chars: int = DEFAULT_VIEWPORT_CHARS,
        per_gen_wall_sec: float | None = 45.0,
    ) -> dict[str, Any]:
        """Real read-only page open / follow_link / pagination / revisit / open_comments.

        Project (`lane='subject'`) requests never issue new network fetches while user pause/stop is active;
        isolated manual diagnostics (`lane='manual_browser_isolated'`) remain independent of subject state.
        """
        if lane == "subject":
            sig = self._is_paused_or_stopped()
            if sig is not None:
                return {
                    "status": "blocked_by_user_control",
                    "control": sig,
                    "fetched": False,
                    "subject_perceived": False,
                    "lane": lane,
                    "url": url,
                }
        snap_id, snap = self._fetch_and_store_page(source_id=source_id, url=url, check_robots=True)
        return self._record_and_optionally_perceive(
            lane=lane,
            action_kind=action_kind,
            snap_id=snap_id,
            snap=snap,
            url=str(snap["final_url"]),
            title=str(snap["title"]),
            full_text=str(snap["parsed_text"]),
            scroll_offset=scroll_offset,
            viewport_chars=viewport_chars,
            selected={"url": str(snap["final_url"]), "title": str(snap["title"])},
            unselected_candidates=[],
            note=f"http_{snap['http_status']}",
            per_gen_wall_sec=per_gen_wall_sec,
            acquisition_kind="live_http_fetch",
            presentation_origin=("subject_explicit_request" if lane == "subject" else "operator_isolated_manual"),
            snapshot_fetched_utc=str(snap.get("fetched_utc") or ""),
        )

    def scroll_snapshot(
        self,
        snapshot_id: int,
        *,
        offset: int,
        lane: str = "manual_browser_isolated",
        viewport_chars: int = DEFAULT_VIEWPORT_CHARS,
        per_gen_wall_sec: float | None = 45.0,
    ) -> dict[str, Any]:
        row = self.store.conn.execute("SELECT * FROM web_snapshots WHERE snapshot_id=?", (int(snapshot_id),)).fetchone()
        if not row:
            raise ValueError(f"未找到快照：{snapshot_id}")
        snap = dict(row)
        return self._record_and_optionally_perceive(
            lane=lane,
            action_kind="scroll_viewport",
            snap_id=int(snapshot_id),
            snap=snap,
            url=str(snap["final_url"]),
            title=str(snap["title"]),
            full_text=str(snap["parsed_text"]),
            scroll_offset=offset,
            viewport_chars=viewport_chars,
            selected={"snapshot_id": int(snapshot_id), "offset": int(offset)},
            unselected_candidates=[],
            note="scroll_local_snapshot",
            per_gen_wall_sec=per_gen_wall_sec,
            acquisition_kind="local_pre_fetched_snapshot",
            presentation_origin=("subject_explicit_request" if lane == "subject" else "operator_isolated_manual"),
            snapshot_fetched_utc=str(snap.get("fetched_utc") or ""),
        )

    def search_public(
        self,
        query: str,
        *,
        lane: str = "manual_browser_isolated",
        try_live_tangshuang: bool = True,
        per_gen_wall_sec: float | None = 45.0,
    ) -> dict[str, Any]:
        """Try compliant public WordPress search; explicitly fall back to offline cache if blocked/failed."""
        q = str(query or "").strip()
        if not q:
            raise ValueError("搜索词不能为空。")
        if lane == "subject":
            sig = self._is_paused_or_stopped()
            if sig is not None:
                return {
                    "status": "blocked_by_user_control",
                    "control": sig,
                    "fetched": False,
                    "subject_perceived": False,
                    "lane": lane,
                    "query": q,
                }
        if try_live_tangshuang:
            search_url = f"https://www.tangshuang.net/?s={urllib.parse.quote(q)}"
            try:
                snap_id, snap = self._fetch_and_store_page(source_id="tangshuang_posts", url=search_url, check_robots=True)
                return self._record_and_optionally_perceive(
                    lane=lane,
                    action_kind="search_live",
                    snap_id=snap_id,
                    snap=snap,
                    url=str(snap["final_url"]),
                    title=f"实时站内检索：{q}",
                    full_text=str(snap["parsed_text"]),
                    scroll_offset=0,
                    viewport_chars=DEFAULT_VIEWPORT_CHARS,
                    selected={"query": q, "search_url": search_url},
                    unselected_candidates=[],
                    search_mode="live_public_site_search",
                    note="live_public_html_search",
                    per_gen_wall_sec=per_gen_wall_sec,
                )
            except Exception as exc:
                fallback_note = f"live_search_unavailable({type(exc).__name__}:{exc}) -> offline_cache_fallback"
        else:
            fallback_note = "offline_cache_fallback_requested"

        hits = self.store.search_offline_cache(q, limit=8)
        rendered = (
            f"【离线缓存检索回退，非实时联网】查询：{q}，命中 {len(hits)} 条历史快照\n"
            + "\n".join(f"- [{h['title']}] {h['final_url']}\n  {h['excerpt'][:180]}" for h in hits)
            if hits
            else f"【离线缓存检索回退，非实时联网】查询：{q}，历史快照中无匹配。"
        )
        exp_id = self.store.record_experience(
            lane=lane,
            action_kind="search_offline_fallback",
            snapshot_id=int(hits[0]["snapshot_id"]) if hits else None,
            url="",
            title=f"离线缓存检索：{q}",
            scroll_offset=0,
            viewport_chars=len(rendered),
            total_chars=len(rendered),
            visible_text=rendered,
            selected={"query": q, "hit_count": len(hits)},
            unselected_candidates=[],
            change_status="n/a",
            diff_summary="",
            search_mode="offline_cache_fallback",
            consumed_by_subject=False,
            note=fallback_note,
        )
        return {"exp_id": exp_id, "search_mode": "offline_cache_fallback", "hits": hits, "note": fallback_note}

    def step_quiet_subject(self, *, snn_steps: int = 1, per_gen_wall_sec: float | None = 45.0) -> dict[str, Any]:
        """Content-free quiet SNN evolution allowing silence (`quiet_no_call`) or non-spike opportunities."""
        if self._runner is None:
            return {"status": "no_subject_attached"}
        sig = self._is_paused_or_stopped()
        if sig is not None:
            return {"status": "blocked_by_user_control", "control": sig, "gate": None, "generation": None}
        if getattr(self._runner, "pending_gen", None) is not None:
            return self.resume_pending_generation(per_gen_wall_sec=per_gen_wall_sec)
        pending_q = int(
            self.store.conn.execute(
                "SELECT COUNT(*) FROM pending_subject_queue WHERE status IN ('queued', 'processing', 'partial_pending')"
            ).fetchone()[0]
        )
        if pending_q > 0:
            qd = self.drain_pending_subject_queue(per_gen_wall_sec=per_gen_wall_sec)
            return {"status": "drained_pending_queue", "queue_drain": qd, "gate": None, "generation": None}
        rc_flush = self.flush_undelivered_subject_receipts(per_gen_wall_sec=per_gen_wall_sec)
        if rc_flush.get("delivered_count", 0) > 0:
            return {"status": "delivered_pending_receipts", "receipts_flush": rc_flush, "gate": None, "generation": None}
        ob_tick = self.process_outbound_requests_tick(per_gen_wall_sec=per_gen_wall_sec)
        if ob_tick.get("processed_count", 0) > 0:
            return {"status": "processed_outbound_requests", "outbound_tick": ob_tick, "gate": None, "generation": None}
        gate = self._runner.step_quiet_and_decide(snn_steps=snn_steps)
        res: dict[str, Any] = {"gate": gate, "generation": None}
        if gate.get("gate_opened"):
            res["generation"] = self._run_and_record_generation(
                decision_source=str(gate["decision_source"]),
                per_gen_wall_sec=per_gen_wall_sec,
            )
        return res

    # ---------- Manual relay receipt import (strictly isolated, idempotent once-only) ----------
    def ingest_relay_receipt(self, receipt_path: str | Path) -> dict[str, Any]:
        """Import a team manual relay receipt (e.g. W14-RELAY-H01) into isolated diagnostic inbox ONCE."""
        p = Path(receipt_path).resolve()
        data = json.loads(p.read_text(encoding="utf-8"))
        task_id = str(data["task_id"])
        # Hard provenance fence: manual import-relay may NEVER self-claim subject origin!
        claimed_origin = str(data.get("origin") or "research_team_manual_relay").strip()
        if claimed_origin == "subject_explicit_channel":
            raise ValueError("人工 import-relay 无权自报本人来源 subject_explicit_channel（仅允许 research_team_manual_relay）。")
        origin = "research_team_manual_relay"
        requester = "operator_manual_test_not_9b"
        req_text = str(data["original_request_verbatim"])
        findings = data.get("findings") or {}
        quotes = []
        if findings.get("target_text"):
            quotes.append(f"[{findings.get('target_author', '')}] {findings['target_text']}")
        if findings.get("reply_text"):
            quotes.append(f"[{findings.get('reply_author', '')}] {findings['reply_text']}")
        findings_text = (
            f"在《{data.get('article', {}).get('title', '')}》({data.get('article', {}).get('url', '')}) "
            f"找到留言 {findings.get('target_comment', '')}：『{findings.get('target_text', '')}』；"
            f"同文章下{'存在' if findings.get('reply_found') else '未见'}回复 {findings.get('reply_comment', '')}："
            f"『{findings.get('reply_text', '')}』（标记 bypostauthor={findings.get('reply_is_marked_bypostauthor')}）。"
            f"本条为人工通路测试，未送入任何 9B 或被测个体。"
        )
        rid, req_new = self.store.submit_explicit_request(
            request_id=f"relay_{re.sub(r'[^A-Za-z0-9_]+', '_', task_id)}",
            origin=origin,
            requester=requester,
            verbatim_text=req_text,
            source_event_ref=f"receipt_file:{p.name}",
            delegation_mode="whole_task",
            idempotency_key=f"relay::{task_id}",
        )
        rc_id, rc_new = self.store.record_assistant_receipt(
            receipt_id=f"rc_{re.sub(r'[^A-Za-z0-9_]+', '_', task_id)}",
            request_id=rid,
            executor=str(data.get("executor") or "manual_window_readonly_fetch"),
            status="ok",
            delegation_mode="whole_task",
            sources=list(data.get("sources") or []),
            verbatim_quotes=quotes,
            findings_text=findings_text,
            uncertainties=list(findings.get("uncertainties") or []),
            target_lane="team_diagnostic_isolated",
            not_consumed_by_9b=True,
        )
        existing_note = self.store.conn.execute(
            "SELECT note_id FROM derived_notes WHERE provenance_kind='assistant_summary' AND source_table='assistant_receipts' AND source_id=?",
            (rc_id,),
        ).fetchone()
        note_created = False
        if existing_note is None:
            self.store.add_derived_note(
                provenance_kind="assistant_summary",
                source_table="assistant_receipts",
                source_id=rc_id,
                title=f"人工通路核对摘要（{task_id}，未喂给模型）",
                body=findings_text,
                is_replay_copy=False,
            )
            note_created = True
        return {
            "request_id": rid,
            "request_created": req_new,
            "receipt_id": rc_id,
            "inbox_delivered_new": rc_new,
            "derived_note_created": note_created,
            "not_consumed_by_9b": True,
        }

    # ---------- Physical out-of-band grant registry & explicit action/receipt lifecycle ----------
    def mount_helper_executor(self, helper_fn: Any) -> None:
        self._helper_executor = helper_fn

    def unmount_helper_executor(self) -> None:
        self._helper_executor = None

    def _load_outbound_grants(self) -> dict[str, dict[str, Any]]:
        raw = self.store.get_state("outbound_grants_json", "{}")
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_outbound_grants(self, grants: dict[str, dict[str, Any]]) -> None:
        self.store.set_state("outbound_grants_json", json.dumps(grants, sort_keys=True))

    def issue_outbound_grant(
        self,
        *,
        origin: str = "subject_explicit_channel",
        initiator_kind: str = "isolated_engineering_fixture",
        allowed_actions: set[str] | frozenset[str] = VALID_PHYSICAL_ACTIONS,
        grant_id: str | None = None,
        secret_token: str | None = None,
    ) -> dict[str, Any]:
        """Issue a run-bound SHA-256 hashed capability token (plaintext secret returned ONCE, never stored).

        `initiator_kind` explicitly separates `"subject_model_port"` (currently unavailable on bare Yi-1.5-9B Base),
        `"operator_manual"`, and `"isolated_engineering_fixture"`. A non-model grant can NEVER label a request as
        autonomous 9B first-hop!
        """
        run_id = self.store.get_state("subject_run_id", "")
        run_nonce = self.store.get_state("subject_run_genesis_nonce", "")
        if not run_id or not run_nonce:
            raise RuntimeError("尚未绑定运行实例（缺少 run_id / run_genesis_nonce），无法签发物理发送授权。")
        if origin != "subject_explicit_channel":
            raise ValueError(f"非法物理外发通道来源：{origin}")
        ik = str(initiator_kind or "").strip()
        if ik not in ("subject_model_port", "operator_manual", "isolated_engineering_fixture"):
            raise ValueError(f"非法发起身份类别：{ik}")
        acts = frozenset(str(x) for x in allowed_actions)
        if not acts or not acts.issubset(VALID_PHYSICAL_ACTIONS):
            raise ValueError(f"非法授权动作集合：{sorted(acts)}")
        gid = str(grant_id or f"grant_{secrets.token_hex(6)}")
        tok = str(secret_token or secrets.token_urlsafe(24))
        tok_sha = hashlib.sha256(tok.encode("utf-8")).hexdigest()
        grants = self._load_outbound_grants()
        grants[gid] = {
            "grant_id": gid,
            "run_id": run_id,
            "run_genesis_nonce": run_nonce,
            "origin": origin,
            "initiator_kind": ik,
            "allowed_actions": sorted(acts),
            "token_sha256": tok_sha,
            "revoked": False,
        }
        self._save_outbound_grants(grants)
        return {"grant_id": gid, "auth_token": tok, "run_id": run_id, "initiator_kind": ik, "allowed_actions": sorted(acts)}

    def revoke_outbound_grant(self, grant_id: str) -> bool:
        grants = self._load_outbound_grants()
        rec = grants.get(str(grant_id))
        if not rec:
            return False
        rec["revoked"] = True
        self._save_outbound_grants(grants)
        return True

    def _verify_outbound_grant(
        self,
        *,
        grant_id: str | None,
        auth_token: str | None,
        action_kind: str,
        origin: str = "subject_explicit_channel",
    ) -> tuple[bool, str, str]:
        if not grant_id or not auth_token:
            return False, "missing_outbound_grant_or_token", ""
        grants = self._load_outbound_grants()
        rec = grants.get(str(grant_id))
        if not rec:
            return False, "unknown_outbound_grant", ""
        if rec.get("revoked") is True:
            return False, "outbound_grant_revoked", ""
        if str(rec.get("origin")) != str(origin):
            return False, "outbound_grant_origin_mismatch", ""
        cur_run = self.store.get_state("subject_run_id", "")
        cur_nonce = self.store.get_state("subject_run_genesis_nonce", "")
        if not cur_run or not cur_nonce or str(rec.get("run_id")) != cur_run or str(rec.get("run_genesis_nonce")) != cur_nonce:
            return False, "outbound_grant_run_binding_mismatch", ""
        tok_sha = hashlib.sha256(str(auth_token).encode("utf-8")).hexdigest()
        if tok_sha != str(rec.get("token_sha256")):
            return False, "outbound_grant_token_invalid", ""
        if action_kind not in set(rec.get("allowed_actions") or []):
            return False, f"outbound_grant_action_denied:{action_kind}", ""
        return True, "ok", str(rec.get("initiator_kind") or "isolated_engineering_fixture")

    def submit_operator_manual_request(
        self,
        *,
        verbatim_text: str,
        action_params: dict[str, Any] | None = None,
        executor_fn: Any = None,
        task_label: str = "manual_local_diag",
    ) -> dict[str, Any]:
        """Execute ONE explicit human/operator diagnostic request strictly inside `team_diagnostic_isolated`.

        NEVER enters `subject_explicit_channel`, NEVER writes natural subject memory, and NEVER claims 9B delegation!
        """
        text = str(verbatim_text or "").strip()
        if not text:
            raise ValueError("人工诊断请求原文不能为空。")
        rid, created = self.store.submit_explicit_request(
            origin="research_team_manual_relay",
            requester="operator_manual_diagnostic_not_9b",
            verbatim_text=text,
            source_event_ref=f"manual_cli:{task_label}",
            delegation_mode="whole_task",
            emit_action="operator_manual_readonly",
            correlation_key=f"man_{secrets.token_hex(6)}",
            status="pending",
            authorization_source="operator_cli_explicit",
            action_kind="assistant_query",
            action_params=action_params or {},
            origin_actor="operator_manual",
        )
        helper = executor_fn or self._helper_executor
        if helper is None:
            return {
                "request_id": rid,
                "created_new": created,
                "origin": "research_team_manual_relay",
                "status": "pending_unmounted_executor",
                "executed": False,
                "reason": "assistant_bridge_not_mounted",
                "not_consumed_by_9b": True,
                "real_9b_delegation_verified": False,
            }
        if not self.store.claim_request_for_dispatch(rid):
            existing_rc = self.store.query_one("SELECT * FROM assistant_receipts WHERE request_id=? ORDER BY created_utc DESC LIMIT 1", (rid,))
            return {
                "request_id": rid,
                "created_new": False,
                "origin": "research_team_manual_relay",
                "executed": False,
                "receipt_id": (existing_rc["receipt_id"] if existing_rc else None),
                "status": (existing_rc["status"] if existing_rc else "already_claimed"),
                "not_consumed_by_9b": True,
                "real_9b_delegation_verified": False,
            }
        req_row = self.store.query_one("SELECT * FROM explicit_requests WHERE request_id=?", (rid,))
        try:
            hres = helper(dict(req_row or {"request_id": rid, "verbatim_text": text, "action_params_json": json.dumps(action_params or {})}))
        except (ValueError, FileNotFoundError, PermissionError) as exc:
            hres = {
                "status": "failed",
                "executor": "manual_bridge_exception",
                "sources": [], "verbatim_quotes": [], "findings_text": "",
                "incomplete_items": [f"执行失败：{type(exc).__name__}"],
                "uncertainties": [], "error": f"{type(exc).__name__}: {exc}",
                "raw_roundtrip": {"exception_kind": "deterministic_failed", "error": f"{type(exc).__name__}: {exc}"},
            }
        except Exception as exc:
            hres = {
                "status": "outcome_unknown",
                "executor": "manual_bridge_exception",
                "sources": [], "verbatim_quotes": [], "findings_text": "",
                "incomplete_items": ["执行中断，结果未知，未盲重派"],
                "uncertainties": [f"{type(exc).__name__}: {exc}"], "error": f"{type(exc).__name__}: {exc}",
                "raw_roundtrip": {"exception_kind": "outcome_unknown", "error": f"{type(exc).__name__}: {exc}"},
            }
        rc_status = str(hres.get("status") or "failed")
        rc_id, _ = self.store.record_assistant_receipt(
            request_id=rid,
            executor=str(hres.get("executor") or "local_isolated_readonly_bridge_v1"),
            status=rc_status,
            delegation_mode="whole_task",
            sources=list(hres.get("sources") or []),
            verbatim_quotes=list(hres.get("verbatim_quotes") or []),
            findings_text=str(hres.get("findings_text") or ""),
            uncertainties=list(hres.get("uncertainties") or []),
            incomplete_items=list(hres.get("incomplete_items") or []),
            target_lane="team_diagnostic_isolated",
            error=str(hres.get("error") or ""),
            not_consumed_by_9b=True,
            raw_roundtrip=dict(hres.get("raw_roundtrip") or {}),
            delivery_policy="audit_only",
        )
        return {
            "request_id": rid,
            "receipt_id": rc_id,
            "origin": "research_team_manual_relay",
            "status": rc_status,
            "executed": True,
            "error": str(hres.get("error") or ""),
            "findings_text": str(hres.get("findings_text") or ""),
            "raw_roundtrip": dict(hres.get("raw_roundtrip") or {}),
            "not_consumed_by_9b": True,
            "real_9b_delegation_verified": False,
        }

    def submit_natural_port_envelope(
        self,
        *,
        source_output_id: int | None,
        output_span: list[int] | None,
        verbatim_text: str,
        payload_sha256: str | None = None,
        action_kind: str = "assistant_query",
        action_params: dict[str, Any] | None = None,
        origin_actor: str = "unknown",
        grant_id: str | None = None,
        auth_token: str | None = None,
        is_quoted_or_relay: bool = False,
        from_web_content: bool = False,
        from_private_prose: bool = False,
    ) -> dict[str, Any]:
        """Minimal local isolated receiver accepting full natural Chinese without keywords/guesses/secret codes.

        Clearly labels who produced each hop (`hop1_emitter`, `hop2_receiver`, `hop3_executor`).
        Because bare Yi-1.5-9B Base lacks a model-emitted out-of-band port today, any envelope without a
        verified `subject_model_port` emission stays strictly held (`held_no_verified_first_hop`).
        """
        eff_sha = (
            payload_sha256
            if payload_sha256 is not None
            else hashlib.sha256(str(verbatim_text or "").encode("utf-8")).hexdigest()
        )
        res = self.submit_subject_explicit_request(
            source_output_id=source_output_id,
            output_span=output_span,
            payload_sha256=eff_sha,
            verbatim_text=verbatim_text,
            emit_action="subject_out_of_band_send",
            action_kind=action_kind,
            action_params=action_params,
            origin_actor=origin_actor,
            grant_id=grant_id,
            auth_token=auth_token,
            is_quote_or_hypothetical=is_quoted_or_relay,
            from_web_content=from_web_content,
            from_private_prose=from_private_prose,
        )
        res["hops"] = {
            "hop1_emitter": (
                "missing_on_base_9b_decoding"
                if origin_actor != "isolated_engineering_fixture"
                else "isolated_engineering_fixture_not_9b"
            ),
            "hop2_receiver": "SubjectOutboundReceiver",
            "hop3_executor": getattr(self._helper_executor, "executor_name", "mounted_callable" if self._helper_executor else "unmounted"),
        }
        return res

    def submit_subject_explicit_request(
        self,
        *,
        source_output_id: int | None,
        verbatim_text: str,
        emit_action: str = "",
        action_kind: str = "assistant_query",
        action_params: dict[str, Any] | None = None,
        grant_id: str | None = None,
        auth_token: str | None = None,
        origin_actor: str = "isolated_engineering_fixture",
        output_span: list[int] | tuple[int, int] | None = None,
        payload_sha256: str | None = None,
        authorization_source: str = "",
        authorization_verified: bool | None = None,  # Explicitly IGNORED for authorization!
        is_quote_or_hypothetical: bool = False,
        from_web_content: bool = False,
        from_private_prose: bool = False,
        ambiguous_reason: str = "",
        delegation_mode: str = "stepwise",
        correlation_key: str | None = None,
        expires_utc: str = "",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Record an explicit out-of-band request with strict per-emission binding & user/subject separation.

        Rejected/held as unauthorized:
        - empty `source_output_id` (even with a valid grant!)
        - caller-passed `authorization_verified=True` boolean
        - `origin_actor` of user/operator/researcher/web/quote/unknown
        - missing or mismatched `payload_sha256` or invalid/out-of-range `output_span`
        - private prose, quotes/hypotheses/relays, or webpage content
        - grant whose `initiator_kind` is `"operator_manual"` (user grant can NEVER become subject send!)
        """
        text = str(verbatim_text or "").strip()
        if not text:
            raise ValueError("显式请求原文不能为空。")
        ea = str(emit_action or "").strip()
        ak = str(action_kind or "assistant_query").strip()
        if ak not in VALID_PHYSICAL_ACTIONS:
            raise ValueError(f"不支持的物理动作类型：{ak}")
        actual_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        src_ref = f"output_{int(source_output_id)}" if source_output_id is not None else ""
        out_row: dict[str, Any] | None = None
        if src_ref:
            out_row = self.store.query_one(
                "SELECT output_id, visibility, tokens_count, context_scope_json FROM model_outputs WHERE output_id=?",
                (int(source_output_id),),
            )
            if not out_row:
                raise ValueError(f"未找到来源输出：{src_ref}")
        corr = str(correlation_key or f"corr_{secrets.token_hex(8)}")
        actor = str(origin_actor or "").strip()
        span_list = [int(output_span[0]), int(output_span[1])] if (isinstance(output_span, (list, tuple)) and len(output_span) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in output_span)) else []

        if from_private_prose or ea != "subject_out_of_band_send":
            hold_rsn = "private_prose_not_authorizable" if from_private_prose else f"not_explicit_send_action:{ea or 'private_only'}"
            status = "private_only_not_dispatched"
        elif from_web_content:
            hold_rsn = "web_content_not_authorizable"
            status = "blocked_unauthorized"
        elif is_quote_or_hypothetical:
            hold_rsn = "quote_or_hypothetical_held"
            status = "held_ambiguous_not_executed"
        elif ambiguous_reason:
            hold_rsn = f"ambiguous_held:{ambiguous_reason[:200]}"
            status = "held_ambiguous_not_executed"
        elif actor not in ("isolated_engineering_fixture", "subject_model_port"):
            hold_rsn = f"non_subject_or_unknown_origin_actor_rejected:{actor or 'empty'}"
            status = "blocked_unauthorized"
        else:
            ok_g, g_rsn, g_init_kind = self._verify_outbound_grant(
                grant_id=grant_id,
                auth_token=auth_token,
                action_kind=ak,
                origin="subject_explicit_channel",
            )
            if not ok_g:
                if authorization_verified is True:
                    hold_rsn = f"caller_boolean_not_valid_auth:{g_rsn}"
                else:
                    hold_rsn = f"authorization_unverified_held:{g_rsn}"
                status = "blocked_unauthorized"
            elif g_init_kind == "operator_manual":
                hold_rsn = "user_grant_cannot_authorize_subject_send"
                status = "blocked_unauthorized"
            elif not src_ref or out_row is None:
                hold_rsn = "empty_source_event_ref_held"
                status = "blocked_unauthorized"
            elif payload_sha256 is not None and str(payload_sha256).strip() != actual_sha:
                hold_rsn = "payload_sha256_binding_mismatch"
                status = "blocked_unauthorized"
            elif output_span is not None and (
                len(span_list) != 2
                or span_list[0] < 0
                or span_list[1] < span_list[0]
                or span_list[1] > max(0, int(out_row.get("tokens_count") or 0))
            ):
                hold_rsn = "output_span_out_of_bounds_or_invalid"
                status = "blocked_unauthorized"
            elif actor == "subject_model_port" and g_init_kind != "subject_model_port":
                hold_rsn = "no_verified_first_hop_model_port_binding"
                status = "held_no_verified_first_hop"
            else:
                # Verify source output belongs to the same active run_id/nonce when scope carries them
                cur_run = self.store.get_state("subject_run_id", "")
                cur_nonce = self.store.get_state("subject_run_genesis_nonce", "")
                try:
                    o_sc = json.loads(out_row.get("context_scope_json") or "{}")
                except Exception:
                    o_sc = {}
                if o_sc.get("run_id") and cur_run and str(o_sc["run_id"]) != cur_run:
                    hold_rsn = "source_output_run_id_mismatch"
                    status = "blocked_unauthorized"
                elif o_sc.get("run_genesis_nonce") and cur_nonce and str(o_sc["run_genesis_nonce"]) != cur_nonce:
                    hold_rsn = "source_output_nonce_mismatch"
                    status = "blocked_unauthorized"
                else:
                    hold_rsn = ""
                    status = "pending"

        idem = idempotency_key or hashlib.sha256(
            f"subject_explicit_channel|{src_ref}|{ea}|{ak}|{corr}|{text}|{status}|{actor}|{span_list}".encode("utf-8")
        ).hexdigest()
        rid, created = self.store.submit_explicit_request(
            origin="subject_explicit_channel",
            requester="subject_explicit_envelope",
            verbatim_text=text,
            source_event_ref=src_ref,
            delegation_mode=delegation_mode,
            idempotency_key=idem,
            emit_action=ea,
            correlation_key=corr,
            expires_utc=expires_utc,
            status=status,
            authorization_source=(f"grant:{grant_id}" if status == "pending" else str(authorization_source or "")),
            hold_reason=hold_rsn,
            action_kind=ak,
            action_params=action_params or {},
            grant_id=(str(grant_id) if status == "pending" and grant_id else ""),
            origin_actor=actor,
            output_span=span_list,
            payload_sha256=actual_sha,
        )
        return {
            "request_id": rid,
            "created_new": created,
            "action_kind": ak,
            "origin_actor": actor,
            "output_span": span_list,
            "payload_sha256": actual_sha,
            "status": status,
            "dispatched": False,
            "hold_reason": hold_rsn,
            "correlation_key": corr,
            "source_event_ref": src_ref,
            "missing_hop": MISSING_HOP_BASE9B_NOTE,
            "real_9b_first_hop": False,
            "real_9b_delegation_verified": False,
        }

    def persist_incoming_receipt(
        self,
        *,
        request_id: str,
        executor: str,
        status: str,
        findings_text: str,
        sources: list[dict[str, Any]] | None = None,
        verbatim_quotes: list[str] | None = None,
        uncertainties: list[str] | None = None,
        incomplete_items: list[str] | None = None,
        error: str = "",
        correlation_key: str = "",
        receipt_id: str | None = None,
        raw_roundtrip: dict[str, Any] | None = None,
        delivery_policy: str = "deliver_to_subject",
        target_lane: str = "subject",
    ) -> dict[str, Any]:
        """Persist a receipt arriving while unmounted/paused/stopped (never claims 9B perceived it yet)."""
        req = self.store.query_one("SELECT * FROM explicit_requests WHERE request_id=?", (str(request_id),))
        if not req:
            raise ValueError(f"未找到显式请求：{request_id}")
        if target_lane == "subject" and str(req["origin"]) != "subject_explicit_channel":
            raise ValueError("仅接受归属 subject_explicit_channel 的回执（人工隔离回执不得混入）。")
        req_corr = str(req.get("correlation_key") or "")
        eff_corr = str(correlation_key or req_corr)
        if req_corr and eff_corr != req_corr:
            raise ValueError(f"receipt_correlation_key_mismatch:{eff_corr}!={req_corr}")
        rc_id, rc_new = self.store.record_assistant_receipt(
            request_id=str(request_id),
            executor=str(executor or "authorized_local_helper"),
            status=str(status or "failed"),
            delegation_mode=str(req["delegation_mode"]),
            sources=list(sources or []),
            verbatim_quotes=list(verbatim_quotes or []),
            findings_text=str(findings_text or ""),
            uncertainties=list(uncertainties or []),
            incomplete_items=list(incomplete_items or []),
            target_lane=target_lane,
            error=str(error or ""),
            not_consumed_by_9b=True,
            receipt_id=receipt_id,
            correlation_key=eff_corr,
            raw_roundtrip=raw_roundtrip,
            delivery_policy=delivery_policy,
        )
        if delivery_policy == "deliver_to_subject":
            ex_note = self.store.query_one(
                "SELECT note_id FROM derived_notes WHERE provenance_kind='assistant_summary' AND source_table='assistant_receipts' AND source_id=?",
                (rc_id,),
            )
            if ex_note is None:
                note_body = self._format_receipt_for_subject(
                    findings_text=str(findings_text or ""),
                    status=str(status or "failed"),
                    error=str(error or ""),
                    sources=list(sources or []),
                    incomplete_items=list(incomplete_items or []),
                    uncertainties=list(uncertainties or []),
                )
                self.store.add_derived_note(
                    provenance_kind="assistant_summary",
                    source_table="assistant_receipts",
                    source_id=rc_id,
                    title=f"助手回执摘要（{rc_id}，待送达/核验）",
                    body=note_body,
                    is_replay_copy=False,
                )
        return {
            "receipt_id": rc_id,
            "receipt_created": rc_new,
            "not_consumed_by_9b": True,
            "delivery_policy": delivery_policy,
            "request_status": self.store.query_one("SELECT status FROM explicit_requests WHERE request_id=?", (str(request_id),))["status"],
        }

    @staticmethod
    def _format_receipt_for_subject(
        *,
        findings_text: str,
        status: str,
        error: str,
        sources: list[dict[str, Any]],
        incomplete_items: list[str],
        uncertainties: list[str],
    ) -> str:
        """Render objective receipt text so sources, incomplete items, and uncertainties are actually reachable."""
        parts = [findings_text.strip()] if findings_text.strip() else []
        if status == "outcome_unknown":
            parts.insert(0, f"执行结果未知（未自动重试）：{error or '异常中断'}")
        elif status != "ok" and error:
            parts.insert(0, f"未完成：{error}")
        if sources:
            s_lines = [str(s.get("url") or s.get("ref") or s) if isinstance(s, dict) else str(s) for s in sources]
            parts.append("来源：" + "；".join(s_lines))
        if incomplete_items:
            parts.append("未完成项：" + "；".join(str(x) for x in incomplete_items))
        if uncertainties:
            parts.append("不确定处：" + "；".join(str(x) for x in uncertainties))
        return "\n".join(parts).strip()

    def execute_and_deliver_subject_request(
        self,
        request_id: str,
        *,
        helper_fn: Any,
        per_gen_wall_sec: float | None = 45.0,
    ) -> dict[str, Any]:
        """Execute verified `pending` subject requests AT MOST ONCE, blocking new dispatch under pause/stop/retract."""
        req = self.store.query_one("SELECT * FROM explicit_requests WHERE request_id=?", (str(request_id),))
        if not req:
            raise ValueError(f"未找到显式请求：{request_id}")
        if str(req["origin"]) != "subject_explicit_channel":
            raise ValueError("非个体显式通道请求，拒绝回送个体记忆。")
        if str(req["emit_action"] or "") != "subject_out_of_band_send":
            return {"request_id": str(request_id), "executed": False, "reason": "not_explicit_send_action", "status": str(req["status"])}
        st_cur = str(req["status"])
        if st_cur in (
            "held_ambiguous_not_executed", "held_no_verified_first_hop", "private_only_not_dispatched",
            "blocked_unauthorized", "retracted", "retracted_after_dispatch", "cancelled", "rejected",
            "expired", "outcome_unknown", "failed",
        ):
            return {"request_id": str(request_id), "executed": False, "reason": f"held_or_blocked:{st_cur}", "hold_reason": str(req.get("hold_reason") or "")}
        exp_utc = str(req.get("expires_utc") or "").strip()
        if exp_utc and utc_now() > exp_utc:
            with self.store._tx():
                self.store.conn.execute("UPDATE explicit_requests SET status='expired', hold_reason='expired_before_exec' WHERE request_id=?", (str(request_id),))
            return {"request_id": str(request_id), "executed": False, "reason": "expired_before_exec"}

        existing_rc = self.store.query_one(
            "SELECT * FROM assistant_receipts WHERE request_id=? ORDER BY created_utc DESC LIMIT 1",
            (str(request_id),),
        )
        if existing_rc is not None:
            if str(existing_rc.get("delivery_policy") or "deliver_to_subject") == "audit_only":
                return {
                    "request_id": str(request_id),
                    "executed": False,
                    "receipt_id": str(existing_rc["receipt_id"]),
                    "reused_existing_receipt": True,
                    "delivery": {"delivered": False, "reason": "audit_only_receipt"},
                }
            if self._runner is None:
                return {
                    "request_id": str(request_id),
                    "executed": False,
                    "receipt_id": str(existing_rc["receipt_id"]),
                    "reused_existing_receipt": True,
                    "delivery": {"delivered": False, "deferred_until_runner_mounted": True},
                }
            deliv = self.deliver_receipt_to_subject(str(existing_rc["receipt_id"]), per_gen_wall_sec=per_gen_wall_sec)
            return {
                "request_id": str(request_id),
                "executed": False,
                "receipt_id": str(existing_rc["receipt_id"]),
                "reused_existing_receipt": True,
                "delivery": deliv,
            }

        ctrl = self._is_paused_or_stopped()
        if ctrl is not None:
            return {"request_id": str(request_id), "executed": False, "reason": f"blocked_by_user_control:{ctrl}", "status": st_cur}

        if not self.store.claim_request_for_dispatch(str(request_id)):
            return {"request_id": str(request_id), "executed": False, "reason": "already_claimed_or_not_pending"}

        ak = str(req.get("action_kind") or "assistant_query")
        if ak in ("continue_reading", "revisit_reading", "retract_reading", "retract_request"):
            params = json.loads(req.get("action_params_json") or "{}")
            try:
                if ak == "continue_reading":
                    ares = self.continue_reading(params["target"], lane="subject", read_mode=str(params.get("read_mode") or "fragment_browse"), segment_chars=params.get("segment_chars"), per_gen_wall_sec=per_gen_wall_sec)
                elif ak == "revisit_reading":
                    ares = self.revisit_reading(int(params["snapshot_id"]), offset=int(params.get("offset", 0)), viewport_chars=params.get("viewport_chars"), lane="subject", per_gen_wall_sec=per_gen_wall_sec)
                elif ak == "retract_reading":
                    ares = self.retract_reading(params["target"], reason=str(params.get("reason") or "subject_explicit_retract"))
                else:
                    ares = self.store.retract_explicit_request(str(params["target_request_id"]), reason="subject_explicit_retract")
                # Audit-only receipt: NEVER stuff debug status strings or duplicate success receipts into subject input!
                rc_info = self.persist_incoming_receipt(
                    request_id=str(request_id),
                    executor="local_runtime_reading_action",
                    status="ok",
                    findings_text=f"{ak}:ok",
                    sources=[{"action": ak}],
                    uncertainties=[],
                    raw_roundtrip={"action_result": ares},
                    delivery_policy="audit_only",
                    target_lane="team_diagnostic_isolated",
                )
                return {"request_id": str(request_id), "executed": True, "action_kind": ak, "action_result": ares, "receipt_id": rc_info["receipt_id"], "delivery_policy": "audit_only"}
            except Exception as exc:
                brief_err = f"{ak}未完成：{type(exc).__name__}"
                rc_info = self.persist_incoming_receipt(
                    request_id=str(request_id),
                    executor="local_runtime_reading_action",
                    status="failed",
                    findings_text="",
                    error=brief_err,
                    sources=[{"action": ak}],
                    uncertainties=[],
                    raw_roundtrip={"error": f"{type(exc).__name__}: {exc}"},
                    delivery_policy="deliver_to_subject" if self._runner is not None else "audit_only",
                    target_lane="subject" if self._runner is not None else "team_diagnostic_isolated",
                )
                if self._runner is not None and self._is_paused_or_stopped() is None:
                    self.deliver_receipt_to_subject(rc_info["receipt_id"], per_gen_wall_sec=per_gen_wall_sec)
                return {"request_id": str(request_id), "executed": False, "action_kind": ak, "status": "failed", "error": brief_err, "receipt_id": rc_info["receipt_id"]}

        # Wrap external helper call so exceptions NEVER leave request stuck in `dispatched_in_flight`!
        try:
            res = helper_fn(dict(req))
        except (ValueError, FileNotFoundError, PermissionError) as exc:
            res = {
                "status": "failed",
                "executor": "helper_exception",
                "sources": [], "verbatim_quotes": [], "findings_text": "",
                "incomplete_items": [f"执行失败：{type(exc).__name__}"],
                "uncertainties": [], "error": f"{type(exc).__name__}: {exc}",
                "raw_roundtrip": {"exception_kind": "deterministic_failed", "error": f"{type(exc).__name__}: {exc}"},
            }
        except Exception as exc:
            res = {
                "status": "outcome_unknown",
                "executor": "helper_exception",
                "sources": [], "verbatim_quotes": [], "findings_text": "",
                "incomplete_items": ["执行异常中断，结果未知，未盲重派"],
                "uncertainties": [f"{type(exc).__name__}: {exc}"], "error": f"{type(exc).__name__}: {exc}",
                "raw_roundtrip": {"exception_kind": "outcome_unknown", "error": f"{type(exc).__name__}: {exc}"},
            }

        rc_info = self.persist_incoming_receipt(
            request_id=str(request_id),
            executor=str(res.get("executor") or "isolated_helper"),
            status=str(res.get("status") or "failed"),
            findings_text=str(res.get("findings_text") or ""),
            sources=list(res.get("sources") or []),
            verbatim_quotes=list(res.get("verbatim_quotes") or []),
            uncertainties=list(res.get("uncertainties") or []),
            incomplete_items=list(res.get("incomplete_items") or []),
            error=str(res.get("error") or ""),
            correlation_key=str(req.get("correlation_key") or ""),
            raw_roundtrip=dict(res.get("raw_roundtrip") or {}),
        )
        req_after = self.store.query_one("SELECT status FROM explicit_requests WHERE request_id=?", (str(request_id),))
        if req_after and str(req_after["status"]) == "retracted_after_dispatch":
            return {
                "request_id": str(request_id),
                "executed": True,
                "receipt_id": rc_info["receipt_id"],
                "preserved_after_retract": True,
                "delivery": {"delivered": False, "reason": "retracted_after_dispatch_preserved_for_audit"},
            }
        if self._runner is None:
            # Do NOT create a dead unqueued `experience_events` row while unmounted — flush delivers ONCE on mount!
            return {
                "request_id": str(request_id),
                "executed": str(res.get("status")) == "ok",
                "status": str(res.get("status") or "failed"),
                "receipt_id": rc_info["receipt_id"],
                "receipt_created": rc_info["receipt_created"],
                "delivery": {"delivered": False, "deferred_until_runner_mounted": True},
            }
        deliv = self.deliver_receipt_to_subject(rc_info["receipt_id"], per_gen_wall_sec=per_gen_wall_sec)
        return {
            "request_id": str(request_id),
            "executed": str(res.get("status")) == "ok",
            "status": str(res.get("status") or "failed"),
            "receipt_id": rc_info["receipt_id"],
            "receipt_created": rc_info["receipt_created"],
            "delivery": deliv,
        }

    def flush_undelivered_subject_receipts(self, *, per_gen_wall_sec: float | None = 45.0) -> dict[str, Any]:
        """Deliver receipts persisted while unmounted/paused ONCE after subject mounts & resumes (skips audit_only!)."""
        if self._runner is None:
            return {"delivered_count": 0, "receipt_ids": [], "status": "no_subject_attached"}
        ctrl = self._is_paused_or_stopped()
        if ctrl is not None:
            return {"delivered_count": 0, "receipt_ids": [], "status": f"blocked_by_user_control:{ctrl}"}
        if getattr(self._runner, "pending_gen", None) is not None:
            return {"delivered_count": 0, "receipt_ids": [], "status": "deferred_behind_pending_gen"}
        rows = self.store.query_all(
            "SELECT ar.receipt_id, er.status AS req_status FROM assistant_receipts ar "
            "JOIN explicit_requests er ON er.request_id=ar.request_id "
            "JOIN diagnostic_inbox di ON di.receipt_id=ar.receipt_id AND di.target_lane='subject' "
            "WHERE er.origin='subject_explicit_channel' AND ar.not_consumed_by_9b=1 "
            "AND ar.delivery_policy='deliver_to_subject' "
            "AND er.status NOT IN ('retracted','retracted_after_dispatch') ORDER BY ar.created_utc ASC"
        )
        delivered: list[str] = []
        skipped_dup: list[str] = []
        for r in rows:
            if self._is_paused_or_stopped() is not None or getattr(self._runner, "pending_gen", None) is not None:
                break
            d = self.deliver_receipt_to_subject(str(r["receipt_id"]), per_gen_wall_sec=per_gen_wall_sec)
            if d.get("deduplicated"):
                skipped_dup.append(str(r["receipt_id"]))
            else:
                delivered.append(str(r["receipt_id"]))
        return {"delivered_count": len(delivered), "receipt_ids": delivered, "deduplicated_ids": skipped_dup}

    def process_outbound_requests_tick(self, *, per_gen_wall_sec: float | None = 45.0) -> dict[str, Any]:
        """Event-loop tick dispatching authorized `pending` actions cleanly when unpaused."""
        ctrl = self._is_paused_or_stopped()
        if ctrl is not None:
            return {"processed_count": 0, "status": f"blocked_by_user_control:{ctrl}", "results": []}
        rows = self.store.query_all(
            "SELECT request_id, action_kind FROM explicit_requests "
            "WHERE origin='subject_explicit_channel' AND status='pending' AND emit_action='subject_out_of_band_send' "
            "ORDER BY created_utc ASC"
        )
        results: list[dict[str, Any]] = []
        for r in rows:
            if self._is_paused_or_stopped() is not None:
                break
            ak = str(r.get("action_kind") or "assistant_query")
            if ak == "assistant_query" and self._helper_executor is None:
                results.append({"request_id": str(r["request_id"]), "executed": False, "reason": "helper_executor_not_mounted"})
                continue
            results.append(self.execute_and_deliver_subject_request(str(r["request_id"]), helper_fn=self._helper_executor, per_gen_wall_sec=per_gen_wall_sec))
        return {"processed_count": sum(1 for x in results if x.get("executed")), "results": results}

    def deliver_receipt_to_subject(
        self,
        receipt_id: str,
        *,
        per_gen_wall_sec: float | None = 45.0,
    ) -> dict[str, Any]:
        """Deliver an immutable assistant receipt ONCE into the subject's next effective input.

        Dedup NEVER swallows an unconsumed pre-mount row!
        """
        rc = self.store.query_one("SELECT * FROM assistant_receipts WHERE receipt_id=?", (str(receipt_id),))
        if not rc:
            raise ValueError(f"未找到助手回执：{receipt_id}")
        if str(rc.get("delivery_policy") or "deliver_to_subject") == "audit_only":
            return {"receipt_id": str(receipt_id), "exp_id": None, "deduplicated": False, "subject_perceived": False, "audit_only": True}
        req = self.store.query_one("SELECT * FROM explicit_requests WHERE request_id=?", (str(rc["request_id"]),))
        if not req or str(req["origin"]) != "subject_explicit_channel":
            raise ValueError("仅允许向个体投递源于 subject_explicit_channel 的回执（人工隔离回执严禁混入）。")
        if str(req.get("status") or "") in ("retracted", "retracted_after_dispatch"):
            return {"receipt_id": str(receipt_id), "exp_id": None, "deduplicated": False, "subject_perceived": False, "held_retracted": True}
        rc_sha = str(rc.get("content_sha256") or "")
        if not rc_sha:
            rc_sha = hashlib.sha256(str(rc.get("findings_text") or "").encode("utf-8")).hexdigest()
        body = self._format_receipt_for_subject(
            findings_text=str(rc.get("findings_text") or ""),
            status=str(rc.get("status") or "failed"),
            error=str(rc.get("error") or ""),
            sources=json.loads(rc.get("sources_json") or "[]"),
            incomplete_items=json.loads(rc.get("incomplete_items_json") or "[]"),
            uncertainties=json.loads(rc.get("uncertainties_json") or "[]"),
        )
        # Idempotent check: ONLY deduplicate if already CONSUMED (or already actively queued)!
        ex_rows = self.store.query_all(
            "SELECT exp_id, consumed_by_subject, selected_json, title FROM experience_events WHERE lane='subject' AND action_kind='assistant_receipt_delivery'"
        )
        unconsumed_match_eid: int | None = None
        for er in ex_rows:
            try:
                sel = json.loads(er.get("selected_json") or "{}")
            except Exception:
                sel = {}
            if isinstance(sel, dict) and str(sel.get("receipt_id") or "") == str(receipt_id) and str(sel.get("content_sha256") or "") == rc_sha:
                if int(er["consumed_by_subject"] or 0) == 1:
                    return {
                        "receipt_id": str(receipt_id),
                        "exp_id": int(er["exp_id"]),
                        "deduplicated": True,
                        "subject_perceived": True,
                    }
                q_ex = self.store.query_one(
                    "SELECT status FROM pending_subject_queue WHERE original_exp_id=?", (int(er["exp_id"]),)
                )
                if q_ex and str(q_ex["status"]) in ("queued", "processing", "partial_pending"):
                    return {
                        "receipt_id": str(receipt_id),
                        "exp_id": int(er["exp_id"]),
                        "deduplicated": False,
                        "already_queued_pending_consume": True,
                        "subject_perceived": False,
                    }
                unconsumed_match_eid = int(er["exp_id"])
                break

        if unconsumed_match_eid is not None:
            if self._runner is None:
                return {"receipt_id": str(receipt_id), "exp_id": unconsumed_match_eid, "deduplicated": False, "subject_perceived": False, "deferred_until_runner_mounted": True}
            # Reuse the exact unconsumed pre-mount experience row instead of swallowing or duplicating it!
            self.store.enqueue_pending_subject(
                original_exp_id=unconsumed_match_eid,
                action_kind="assistant_receipt_delivery",
                title=f"助手回执:{receipt_id}",
                perception_text=f"来源：助手回执:{receipt_id}\n{body}",
                reading_group_id=f"rg_rc_{receipt_id}",
                segment_start_char=0,
                segment_end_char=len(body),
            )
            qd = self.drain_pending_subject_queue(per_gen_wall_sec=per_gen_wall_sec)
            er_now = self.store.query_one("SELECT consumed_by_subject FROM experience_events WHERE exp_id=?", (unconsumed_match_eid,))
            return {
                "receipt_id": str(receipt_id),
                "exp_id": unconsumed_match_eid,
                "deduplicated": False,
                "reused_unconsumed_row": True,
                "subject_perceived": bool(er_now and int(er_now["consumed_by_subject"] or 0) == 1),
                "queue_drain": qd,
            }

        deliv_res = self._record_and_optionally_perceive(
            lane="subject",
            action_kind="assistant_receipt_delivery",
            snap_id=None,
            snap=None,
            url="",
            title=f"助手回执:{receipt_id}",
            full_text=body,
            scroll_offset=0,
            viewport_chars=None,
            exact_segment_chars=max(1, len(body)) if body else 1,
            selected={
                "receipt_id": str(receipt_id),
                "request_id": str(rc["request_id"]),
                "correlation_key": str(rc.get("correlation_key") or ""),
                "content_sha256": rc_sha,
            },
            unselected_candidates=[],
            note=f"assistant_receipt_delivery:{receipt_id}",
            per_gen_wall_sec=per_gen_wall_sec,
            acquisition_kind="assistant_receipt_delivery",
            presentation_origin="assistant_receipt_delivery",
            snapshot_fetched_utc=str(rc.get("created_utc") or ""),
            read_mode="fragment_browse",
            reading_group_id=f"rg_rc_{receipt_id}",
        )
        return {
            "receipt_id": str(receipt_id),
            "exp_id": deliv_res["exp_id"],
            "deduplicated": False,
            "subject_perceived": bool(deliv_res.get("subject_perceived")),
            "queued_behind_pending_gen": bool(deliv_res.get("queued_behind_pending_gen") or deliv_res.get("queued_while_paused")),
            "content_sha256": rc_sha,
            "delivery_result": deliv_res,
        }
