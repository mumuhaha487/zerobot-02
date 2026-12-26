"""Formal Yi-1.5-9B Base + NF4 + verified v18 LoRA internet verification runner (two separate OS processes).

Strictly uses ONLY verified 01-ai/Yi-1.5-9B Base (revision 80d5471b1eae28beae33e06eadbd4b48e74d4ce1)
with NF4 double quantization, verified v18 LoRA adapter, and external trusted SHA-256 manifest.
Bare Base and small-model fallbacks are permanently revoked. Default stdout omits private prose.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
for _p in (str(HERE), str(R14_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from local_assistant_bridge import LocalIsolatedReadonlyBridge
from model_bridge import FormalYi9BInternetAdapter, reject_disallowed_backend
from release_gate_r6 import compute_health_from_home, run_startup_preflight_gate
from runtime import IslandInternetRuntime
from web_fetcher import compute_text_diff, parse_html_page, parse_rss_or_atom, slice_viewport
from yi9b_guard import ALLOWED_REVISION  # type: ignore


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _store_raw_snapshot(rt: IslandInternetRuntime, item: dict[str, Any], raw_dir: Path) -> tuple[int, dict[str, Any]]:
    raw_path = raw_dir / str(item["raw_file"])
    raw = raw_path.read_bytes()
    got = _sha256(raw)
    if got != str(item["raw_sha256"]):
        raise RuntimeError(f"raw public web SHA-256 mismatch on {item['raw_file']}: {got} != {item['raw_sha256']}")
    ctype = str(item.get("content_type") or "text/html; charset=utf-8")
    url = str(item["url"])
    ext = "xml" if raw_path.suffix.lower() == ".xml" else "html"
    snap_file = rt._save_raw_file(got, ext, raw)
    prev = rt.store.latest_snapshot_for_url(url)
    if ext == "xml":
        entries = parse_rss_or_atom(raw, content_type=ctype, source_url=url)
        title = str(item["source_id"])
        text = "\n".join(f"- {e['title']} ({e['url']})" for e in entries)
        links = [{"url": e["url"], "label": e["title"]} for e in entries if e["url"]]
        pag: list[dict[str, str]] = []
        comments: list[dict[str, Any]] = []
    else:
        parsed = parse_html_page(raw, content_type=ctype, final_url=url)
        title = parsed["title"]
        text = parsed["text"]
        links = parsed["links"]
        pag = parsed["pagination_links"]
        comments = parsed["comments"]
    diff_status, diff_summary = compute_text_diff(prev["parsed_text"] if prev else None, text)
    snap_id = rt.store.record_snapshot(
        source_id=str(item["source_id"]),
        requested_url=url,
        final_url=url,
        http_status=int(item.get("http_status", 200)),
        content_type=ctype,
        raw_sha256=got,
        raw_bytes_len=len(raw),
        fetched_utc=str(item.get("fetched_utc", "")),
        robots_allowed=True,
        content_signals=[],
        redirects=[],
        title=title,
        parsed_text=text,
        links=links,
        pagination=pag,
        comments=comments,
        diff_status=diff_status,
        diff_summary=diff_summary,
        parent_snapshot_id=int(prev["snapshot_id"]) if prev else None,
        snapshot_file=snap_file,
    )
    row = rt.store.conn.execute("SELECT * FROM web_snapshots WHERE snapshot_id=?", (snap_id,)).fetchone()
    return snap_id, dict(row)


def _compute_batch_manifest_identity(manifest: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Build deterministic ordered batch manifest identity (supports fresh phase1 articles without mislabeling replay!)."""
    ordered: list[dict[str, Any]] = []
    p1_key = "fresh_phase1_articles" if (manifest.get("fresh_phase1_articles") or []) else "replay_items"
    for ph_name, key in (("phase1", p1_key), ("phase2", "fresh_articles")):
        for idx, it in enumerate(manifest.get(key) or []):
            ordered.append({
                "phase": ph_name,
                "bucket": key,
                "index": idx,
                "source_id": str(it.get("source_id") or ""),
                "url": str(it.get("url") or ""),
                "raw_file": str(it.get("raw_file") or ""),
                "raw_sha256": str(it.get("raw_sha256") or ""),
                "action_kind": str(it.get("action_kind") or ""),
                "role": str(it.get("role") or ""),
            })
    digest = _sha256(json.dumps(ordered, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return digest, ordered


def _load_or_init_batch_plan(rt: IslandInternetRuntime, manifest: dict[str, Any], phase: str) -> dict[str, Any]:
    """Persist ordered batch plan & next-item state; strictly refuse silent manifest mismatch across resumes!"""
    mf_sha, ordered = _compute_batch_manifest_identity(manifest)
    raw_saved = rt.store.get_state("batch_plan_json", "")
    if raw_saved:
        plan = json.loads(raw_saved)
        if str(plan.get("batch_manifest_sha256") or "") != mf_sha:
            raise RuntimeError(
                f"batch_manifest_mismatch: persisted={plan.get('batch_manifest_sha256')} != incoming={mf_sha}（拒绝静默错配批次）"
            )
        return plan
    if phase == "phase2":
        # Backward compat only if phase1 predated batch_plan_json: seed phase1 items explicitly as unknown_pre_plan.
        plan = {
            "schema": "zb02_batch_plan_v2",
            "batch_manifest_sha256": mf_sha,
            "items": [
                {
                    **x,
                    "presentation_id": f"pres_{mf_sha[:12]}_{x['phase']}_{i}",
                    "state": ("unpresented" if x["phase"] == "phase2" else "legacy_unknown_pre_plan"),
                    "exp_id": None,
                }
                for i, x in enumerate(ordered)
            ],
            "next_item_index": sum(1 for x in ordered if x["phase"] == "phase1"),
        }
    else:
        plan = {
            "schema": "zb02_batch_plan_v2",
            "batch_manifest_sha256": mf_sha,
            "items": [
                {**x, "presentation_id": f"pres_{mf_sha[:12]}_{x['phase']}_{i}", "state": "unpresented", "exp_id": None}
                for i, x in enumerate(ordered)
            ],
            "next_item_index": 0,
        }
    rt.store.set_state("batch_plan_json", json.dumps(plan, ensure_ascii=False))
    return plan


def _save_batch_plan(rt: IslandInternetRuntime, plan: dict[str, Any]) -> None:
    items = plan.get("items") or []
    nxt = next((i for i, it in enumerate(items) if it.get("state") == "unpresented"), len(items))
    plan["next_item_index"] = int(nxt)
    rt.store.set_state("batch_plan_json", json.dumps(plan, ensure_ascii=False))


def _sync_batch_plan_states_from_db(rt: IslandInternetRuntime, plan: dict[str, Any]) -> None:
    """Distinguish unpresented vs queued/partial_pending vs retracted/unclosed_alert vs COMPLETE perceived from DB facts.

    Matches ONLY by `exp_id` or exact `presentation_id` (NEVER URL/title/content, allowing intentional revisits!).
    """
    mf_sha = str(plan.get("batch_manifest_sha256") or "")
    for i, it in enumerate(plan.get("items") or []):
        if not it.get("presentation_id") and mf_sha:
            it["presentation_id"] = f"pres_{mf_sha[:12]}_{it.get('phase')}_{i}"
        eid = it.get("exp_id")
        if eid is None and it.get("presentation_id"):
            pres_id = str(it["presentation_id"])
            matched = rt.store.query_one(
                "SELECT exp_id, reading_group_id FROM experience_events "
                "WHERE json_extract(selected_json, '$.presentation_id')=? "
                "ORDER BY exp_id ASC LIMIT 1",
                (pres_id,),
            )
            if matched:
                eid = int(matched["exp_id"])
                it["exp_id"] = eid
                it["reading_group_id"] = str(matched.get("reading_group_id") or "")
        if eid is None:
            continue
        row = rt.store.query_one(
            "SELECT reading_group_id, consumed_by_subject, reading_status, note FROM experience_events WHERE exp_id=?",
            (int(eid),),
        )
        if not row:
            continue
        grp_id = str(row.get("reading_group_id") or "")
        if grp_id:
            g_exps = rt.store.query_all(
                "SELECT exp_id, consumed_by_subject, reading_status, note FROM experience_events WHERE reading_group_id=? ORDER BY exp_id ASC",
                (grp_id,),
            )
            g_qs = rt.store.query_all(
                "SELECT status, skip_reason FROM pending_subject_queue WHERE reading_group_id=? ORDER BY original_exp_id ASC",
                (grp_id,),
            )
            q_statuses = [str(x["status"] or "") for x in g_qs]
            q_reasons = [str(x["skip_reason"] or "") for x in g_qs]
            rs_set = {str(x.get("reading_status") or "") for x in g_exps}
            notes_join = " ".join(str(x.get("note") or "") for x in g_exps)
            if any(st == "partial_pending" for st in q_statuses):
                it["state"] = "partial_pending"
            elif any(st in ("queued", "processing") for st in q_statuses):
                it["state"] = "queued"
            elif any("nonempty_zero_token" in rsn for rsn in q_reasons) or "nonempty_zero_token" in notes_join or any(st == "skipped_failed" for st in q_statuses):
                it["state"] = "unclosed_alert"
            elif "partial_perceived_remainder_retracted" in rs_set or "partial_retracted" in q_statuses:
                it["state"] = "partial_retracted"
            elif "retracted" in rs_set and all(int(x["consumed_by_subject"] or 0) == 0 for x in g_exps):
                it["state"] = "retracted"
            elif (
                int(row["consumed_by_subject"] or 0) == 1
                and all(st == "consumed" for st in q_statuses)
                and (
                    "complete_text_perceived" in rs_set
                    or (len(g_qs) == 0 and len(g_exps) == 1)
                    or all(int(x["consumed_by_subject"] or 0) == 1 for x in g_exps)
                )
            ):
                # Fragment browse single-segment read may intentionally leave tail unread; keep distinct if partial!
                if "partial_fragment_perceived" in rs_set and "complete_text_perceived" not in rs_set and len(g_qs) == 0:
                    it["state"] = "partial_perceived"
                else:
                    it["state"] = "perceived"
            else:
                it["state"] = "queued"
        elif int(row["consumed_by_subject"] or 0) == 1:
            it["state"] = "perceived"
        elif str(row.get("reading_status") or "") == "partial_perceived_remainder_retracted":
            it["state"] = "partial_retracted"
        elif str(row.get("reading_status") or "") == "retracted":
            it["state"] = "retracted"
    _save_batch_plan(rt, plan)


def _feed_item_to_subject(
    rt: IslandInternetRuntime,
    item: dict[str, Any],
    raw_dir: Path,
    *,
    per_gen_wall_sec: float,
    read_mode: str = "full_segmented",
    viewport_chars: int | None = None,
    presentation_id: str = "",
    on_presentation_bound: Any = None,
) -> dict[str, Any]:
    snap_id, snap = _store_raw_snapshot(rt, item, raw_dir)
    # Never let manifest role prose spoof live fetching! Local raw_files/* are ALWAYS local pre-fetched snapshots.
    manifest_role = str(item.get("role") or "")
    src_bucket = str(item.get("_bucket") or "")
    is_replay = (src_bucket == "replay_items") or (str(item.get("action_kind") or "") == "revisit")
    pres_origin = "program_scheduled_replay" if is_replay else "program_snapshot_feed"
    eff_action = str(item.get("action_kind") or "program_snapshot_presentation")
    if eff_action in ("fresh_public_encounter", ""):
        eff_action = "program_snapshot_presentation"
    res = rt._record_and_optionally_perceive(
        lane="subject",
        action_kind=eff_action,
        snap_id=snap_id,
        snap=snap,
        url=str(snap["final_url"]),
        title=str(snap["title"]),
        full_text=str(snap["parsed_text"]),
        scroll_offset=int(item.get("scroll_offset", 0)),
        viewport_chars=viewport_chars,
        exact_segment_chars=viewport_chars,
        selected={"manifest_role": manifest_role, "url": str(snap["final_url"]), "raw_sha256": str(item["raw_sha256"])},
        unselected_candidates=[{"note": "see_raw_rss_snapshot", "unselected_count": int(item.get("unselected_sample_count", 0))}]
        if item.get("unselected_sample_count")
        else [],
        note=f"{pres_origin}:local_pre_fetched_snapshot",
        per_gen_wall_sec=per_gen_wall_sec,
        acquisition_kind="local_pre_fetched_snapshot",
        presentation_origin=pres_origin,
        snapshot_fetched_utc=str(item.get("fetched_utc") or ""),
        read_mode=read_mode,
        presentation_id=presentation_id,
        on_presentation_bound=on_presentation_bound,
    )
    # Compact stdout line without leaking private model prose
    g = res.get("generation")
    gate = res.get("gate") or {}
    print(
        f"[web14_yi9b] exp={res['exp_id']} act={res['action_kind']} acq={res.get('acquisition_kind')} "
        f"rs={res.get('reading_status')} segs={res.get('segment_count', 1)} "
        f"change={res['change_status']} tok_in={(res.get('perception') or {}).get('tokens')} "
        f"gate={gate.get('decision_source')} gen_fin={(g or {}).get('finish_reason')} "
        f"gen_delta_tok={(g or {}).get('tokens')} gen_total_tok={(g or {}).get('total_gen_tokens')}",
        flush=True,
    )
    upstream_acq = str(item.get("acquisition_kind") or "unspecified_local_snapshot")
    return {
        "exp_id": res["exp_id"],
        "action_kind": res["action_kind"],
        "presentation_action_kind": eff_action,
        "acquisition_kind": res.get("acquisition_kind"),
        "upstream_acquisition_kind": upstream_acq,
        "presentation_origin": res.get("presentation_origin"),
        "snapshot_fetched_utc": res.get("snapshot_fetched_utc"),
        "presented_utc": res.get("presented_utc"),
        "presented_interval": res.get("presented_interval"),
        "unseen_intervals": res.get("unseen_intervals"),
        "next_cursor_char": res.get("next_cursor_char"),
        "reading_status": res.get("reading_status"),
        "segment_count": res.get("segment_count", 1),
        "subject_perceived": bool(res.get("subject_perceived", False)),
        "partial_pending": bool(res.get("partial_pending", False)),
        "consumed_tokens_cursor": res.get("consumed_tokens_cursor"),
        "total_tokens": res.get("total_tokens"),
        "interrupted_by": res.get("interrupted_by"),
        "queued_continuation_segments": res.get("queued_continuation_segments") or [],
        "queued_while_paused": bool(res.get("queued_while_paused", False)),
        "queued_behind_pending_gen": bool(res.get("queued_behind_pending_gen", False)),
        "queue_id": res.get("queue_id"),
        "role": manifest_role,
        "url": res["url"],
        "title": res["title"],
        "snapshot_id": snap_id,
        "raw_sha256": item["raw_sha256"],
        "change_status": res["change_status"],
        "perception": res.get("perception"),
        "gate": res.get("gate"),
        "generation": None
        if not g
        else {k: g.get(k) for k in ("output_id", "gen_seq", "finish_reason", "tokens", "total_gen_tokens", "resumed_from_len", "visibility")},
    }


def _drain_pending_first(rt: IslandInternetRuntime, *, per_gen_wall_sec: float) -> dict[str, Any]:
    """Always finish existing in-flight generation, segmented continuations, receipts, and authorized outbound actions first."""
    resumed = rt.resume_pending_generation(per_gen_wall_sec=per_gen_wall_sec, drain_queue=True)
    outbound = None
    if (
        rt._is_paused_or_stopped() is None
        and getattr(rt._runner, "pending_gen", None) is None
        and rt._active_pending_queue_count() == 0
    ):
        outbound = rt.process_outbound_requests_tick(per_gen_wall_sec=per_gen_wall_sec)
        # If an authorized continue_reading/revisit_reading queued segments, drain them right away too!
        if (
            rt._is_paused_or_stopped() is None
            and getattr(rt._runner, "pending_gen", None) is None
            and rt._active_pending_queue_count() > 0
        ):
            rt.drain_pending_subject_queue(per_gen_wall_sec=per_gen_wall_sec)
    return {
        "resumed_pending": resumed,
        "outbound_tick": outbound,
        "remaining_pending_gen": getattr(rt._runner, "pending_gen", None) is not None,
        "remaining_pending_queue_count": rt._active_pending_queue_count(),
        "control": rt._is_paused_or_stopped(),
    }


def _has_active_pending(rt: IslandInternetRuntime) -> bool:
    return bool(getattr(rt._runner, "pending_gen", None) is not None or rt._active_pending_queue_count() > 0)


def _persist_ctrl_signal_to_db(rt: IslandInternetRuntime, sig: str) -> None:
    """Persist user/operator pause or stop in DB so restart stays locked even if side-channel file vanishes/expires."""
    if sig == "stop":
        rt.request_stop()
    elif sig == "pause":
        rt.request_pause()


def run_phase(args: argparse.Namespace) -> int:
    payload_dir = Path(args.payload_dir).resolve()
    raw_dir = payload_dir / "raw_files"
    manifest = json.loads((payload_dir / "payload_manifest.json").read_text(encoding="utf-8"))
    home = Path(args.out_dir).resolve() / "home"
    t0 = time.monotonic()

    # Check backend policy, phase/existing DB state & user pause/stop BEFORE loading any model!
    reject_disallowed_backend(args.backend)
    rt = IslandInternetRuntime(
        home,
        rng_seed=1409001,
        control_signal_file=getattr(args, "control_signal_file", None) or None,
    )
    try:
        if args.phase == "phase1" and (home / "subject" / "free_life.sqlite3").exists():
            raise RuntimeError("phase1 必须使用全新纯净存档，禁止继承既有状态。")
        if args.phase == "phase2" and not (home / "subject" / "free_life.sqlite3").exists():
            raise RuntimeError("phase2 必须跨进程续接 phase1 的纯净存档。")
        if getattr(args, "assistant_bridge", "none") == "local_isolated_readonly":
            rt.mount_helper_executor(LocalIsolatedReadonlyBridge(rt.store))
        ctrl_sig = rt._is_paused_or_stopped()
        if ctrl_sig is not None:
            _persist_ctrl_signal_to_db(rt, ctrl_sig)
            arch_st = "no_archive_yet" if not (home / "subject" / "free_life.sqlite3").exists() else "existing_archive_untouched"
            print(json.dumps({
                "phase": args.phase,
                "status": "blocked_by_user_control",
                "exit_reason": "cooperative_control_exit",
                "control": ctrl_sig,
                "db_persisted_control": True,
                "archive_state": arch_st,
                "inference_called": False,
            }, ensure_ascii=False), flush=True)
            return 2

        preflight = run_startup_preflight_gate(
            backend_name=args.backend,
            home_dir=home,
            model_path=args.model_dir,
            adapter_path=args.adapter_dir,
            trusted_manifest_path=args.trusted_manifest,
            source_revision=args.source_revision,
        )
        cache_root = Path(args.out_dir).resolve() / "_hf_cache"
        backend = FormalYi9BInternetAdapter(
            model_path=args.model_dir,
            adapter_path=args.adapter_dir,
            trusted_manifest_path=args.trusted_manifest,
            out_dir=cache_root,
            source_revision=args.source_revision,
            device=args.device,
        )
        load_sec = round(time.monotonic() - t0, 2)
        print(
            f"[load] OK phase={args.phase} sec={load_sec} layers={backend.num_layers} hidden={backend.hidden_size} "
            f"max_ctx={backend.model_max_ctx} stop={backend.stop_token_ids} vram={backend.cuda_telemetry()}",
            flush=True,
        )

        # Re-check pause/stop RIGHT AFTER model load (before creating subject DB or setting status='running')!
        ctrl_post_load = rt._is_paused_or_stopped()
        if ctrl_post_load is not None:
            _persist_ctrl_signal_to_db(rt, ctrl_post_load)
            arch_st = "no_archive_yet" if not (home / "subject" / "free_life.sqlite3").exists() else "existing_archive_untouched"
            print(json.dumps({
                "phase": args.phase,
                "status": "blocked_by_user_control",
                "exit_reason": "cooperative_control_exit",
                "control": ctrl_post_load,
                "blocked_stage": "post_model_load",
                "db_persisted_control": True,
                "archive_state": arch_st,
                "inference_called": False,
            }, ensure_ascii=False), flush=True)
            return 2

        attached = rt.attach_subject(backend, enable_layer18_mod=True)
        # Validate phase vs DB mode BEFORE mutating status (NEVER auto-clear user pause_requested / stop_requested!).
        if args.phase == "phase1" and attached["mode"] != "created":
            raise RuntimeError("phase1 必须使用全新纯净存档，禁止继承既有状态。")
        if args.phase == "phase2" and attached["mode"] != "resumed":
            raise RuntimeError("phase2 必须跨进程续接 phase1 的纯净存档。")
        start_tot_perc = int(rt._runner.total_tokens_perceived) if rt._runner else 0
        if rt._is_paused_or_stopped() is None:
            rt.store.set_state("status", "running")

        events_out: list[dict[str, Any]] = []
        quiet_out: list[dict[str, Any]] = []
        relay_out: dict[str, Any] | None = None
        search_out: dict[str, Any] | None = None

        resumed_pending_info = None
        drain_steps: list[dict[str, Any]] = []
        plan = _load_or_init_batch_plan(rt, manifest, args.phase)
        _sync_batch_plan_states_from_db(rt, plan)

        def _raw_item_for(plan_item: dict[str, Any]) -> dict[str, Any]:
            src_key = str(plan_item.get("bucket") or ("replay_items" if plan_item["phase"] == "phase1" else "fresh_articles"))
            raw_obj = dict((manifest.get(src_key) or [])[int(plan_item["index"])])
            raw_obj["_bucket"] = src_key
            return raw_obj

        def _run_plan_phases(allowed_phases: tuple[str, ...]) -> None:
            for p_it in plan["items"]:
                if p_it["phase"] not in allowed_phases or p_it["state"] != "unpresented":
                    continue
                if rt._is_paused_or_stopped() is not None:
                    break
                if _has_active_pending(rt):
                    dr = _drain_pending_first(rt, per_gen_wall_sec=args.per_gen_wall_sec)
                    drain_steps.append(dr)
                    _sync_batch_plan_states_from_db(rt, plan)
                    if dr["control"] is not None or dr["remaining_pending_gen"] or dr["remaining_pending_queue_count"] > 0:
                        break
                raw_it = _raw_item_for(p_it)
                pres_id = str(p_it.get("presentation_id") or f"pres_{plan['batch_manifest_sha256'][:12]}_{p_it['phase']}_{p_it['index']}")
                p_it["presentation_id"] = pres_id

                def _bind_before_forward(binfo: dict[str, Any], _pit: dict[str, Any] = p_it) -> None:
                    _pit["exp_id"] = int(binfo["exp_id"])
                    _pit["reading_group_id"] = str(binfo.get("reading_group_id") or "")
                    _pit["segment_exp_ids"] = list(binfo.get("segment_exp_ids") or [int(binfo["exp_id"])])
                    _pit["segment_count"] = int(binfo.get("segment_count") or 1)
                    _pit["state"] = "queued"
                    _save_batch_plan(rt, plan)

                ev_res = _feed_item_to_subject(
                    rt, raw_it, raw_dir,
                    per_gen_wall_sec=args.per_gen_wall_sec,
                    read_mode=args.read_mode,
                    viewport_chars=args.viewport_chars,
                    presentation_id=pres_id,
                    on_presentation_bound=_bind_before_forward,
                )
                events_out.append(ev_res)
                p_it["exp_id"] = int(ev_res["exp_id"])
                has_more_segs = bool(ev_res.get("queued_continuation_segments"))
                if ev_res.get("partial_pending"):
                    p_it["state"] = "partial_pending"
                elif has_more_segs or ev_res.get("queued_while_paused") or ev_res.get("queued_behind_pending_gen") or not ev_res.get("perception"):
                    p_it["state"] = "queued"
                elif ev_res.get("reading_status") == "partial_fragment_perceived":
                    p_it["state"] = "partial_perceived"
                else:
                    p_it["state"] = "perceived"
                _save_batch_plan(rt, plan)
                _sync_batch_plan_states_from_db(rt, plan)
                # Drain any continuations of this item right after presenting it (never wait for quiet steps or next phase!).
                if rt._is_paused_or_stopped() is None and _has_active_pending(rt):
                    dr_after = _drain_pending_first(rt, per_gen_wall_sec=args.per_gen_wall_sec)
                    drain_steps.append(dr_after)
                    _sync_batch_plan_states_from_db(rt, plan)
                    if dr_after["control"] is not None or dr_after["remaining_pending_gen"] or dr_after["remaining_pending_queue_count"] > 0:
                        break

        if args.phase == "phase1":
            for rss in manifest.get("historical_rss_raw", []):
                _store_raw_snapshot(rt, rss, raw_dir)
            if rt._is_paused_or_stopped() is None and _has_active_pending(rt):
                dr0 = _drain_pending_first(rt, per_gen_wall_sec=args.per_gen_wall_sec)
                drain_steps.append(dr0)
                resumed_pending_info = dr0["resumed_pending"]
                _sync_batch_plan_states_from_db(rt, plan)
            if rt._is_paused_or_stopped() is None and not _has_active_pending(rt):
                _run_plan_phases(("phase1",))
            if rt._is_paused_or_stopped() is None and _has_active_pending(rt):
                dr_end = _drain_pending_first(rt, per_gen_wall_sec=args.per_gen_wall_sec)
                drain_steps.append(dr_end)
                resumed_pending_info = resumed_pending_info or dr_end["resumed_pending"]
                _sync_batch_plan_states_from_db(rt, plan)
            rem_unpres_p1 = sum(1 for x in plan["items"] if x["phase"] == "phase1" and x["state"] == "unpresented")
            has_unclosed_p1 = any(x["state"] in ("queued", "partial_pending", "unclosed_alert") for x in plan["items"] if x["phase"] == "phase1")
            if rt._is_paused_or_stopped() is None:
                rt.store.set_state("status", "paused_with_pending_work" if (_has_active_pending(rt) or rem_unpres_p1 > 0 or has_unclosed_p1) else "idle")
            rt.store.set_state("technical_handoff_phase1", "1")
        elif args.phase == "phase2":
            # Resume existing pending_gen / queue / receipts FIRST — THEN finish any unpresented phase1 items BEFORE fresh_articles!
            dr0 = _drain_pending_first(rt, per_gen_wall_sec=args.per_gen_wall_sec)
            drain_steps.append(dr0)
            resumed_pending_info = dr0["resumed_pending"]
            _sync_batch_plan_states_from_db(rt, plan)
            for rss in manifest.get("fresh_feeds", []):
                if rss.get("raw_file"):
                    _store_raw_snapshot(rt, rss, raw_dir)
            if dr0["control"] is None and not dr0["remaining_pending_gen"] and dr0["remaining_pending_queue_count"] == 0:
                _run_plan_phases(("phase1", "phase2"))
            if rt._is_paused_or_stopped() is None and _has_active_pending(rt):
                dr_pre_q = _drain_pending_first(rt, per_gen_wall_sec=args.per_gen_wall_sec)
                drain_steps.append(dr_pre_q)
                _sync_batch_plan_states_from_db(rt, plan)
            rem_unpres_all = sum(1 for x in plan["items"] if x["state"] == "unpresented")
            for i in range(int(args.quiet_steps)):
                if rt._is_paused_or_stopped() is not None or _has_active_pending(rt) or rem_unpres_all > 0:
                    break
                q = rt.step_quiet_subject(snn_steps=1, per_gen_wall_sec=args.per_gen_wall_sec)
                if q.get("status") == "blocked_by_user_control":
                    break
                g = q.get("generation")
                gate_d = q.get("gate") or {}
                print(
                    f"[web14_yi9b] quiet#{i} gate={gate_d.get('decision_source')} spikes={gate_d.get('spike_activity')} "
                    f"p={gate_d.get('p_opp')} u={gate_d.get('u_draw')} gen_fin={(g or {}).get('finish_reason')} gen_delta_tok={(g or {}).get('tokens')}",
                    flush=True,
                )
                quiet_out.append({
                    "step": i,
                    "gate": q.get("gate"),
                    "status": q.get("status"),
                    "generation": None
                    if not g
                    else {k: g.get(k) for k in ("output_id", "gen_seq", "finish_reason", "tokens", "total_gen_tokens", "resumed_from_len", "visibility")},
                })
            if args.search_query:
                search_out = rt.search_public(args.search_query, lane="manual_browser_isolated", try_live_tangshuang=False)
            if args.relay_receipt:
                r1 = rt.ingest_relay_receipt(args.relay_receipt)
                r2 = rt.ingest_relay_receipt(args.relay_receipt)
                relay_out = {"import_1": r1, "import_2": r2}
            if rt._is_paused_or_stopped() is None:
                has_unclosed_all = any(x["state"] in ("queued", "partial_pending", "unclosed_alert") for x in plan["items"])
                rt.store.set_state("status", "paused_with_pending_work" if (_has_active_pending(rt) or rem_unpres_all > 0 or has_unclosed_all) else "idle")
        else:
            raise ValueError(f"unknown phase: {args.phase}")

        ctrl_end = rt._is_paused_or_stopped()
        if ctrl_end is not None:
            _persist_ctrl_signal_to_db(rt, ctrl_end)
        rem_pg = getattr(rt._runner, "pending_gen", None) is not None
        rem_q = rt._active_pending_queue_count()
        rem_unpres = sum(1 for x in plan["items"] if (args.phase == "phase2" or x["phase"] == "phase1") and x["state"] == "unpresented")
        unclosed_cnt = sum(1 for x in plan["items"] if x["state"] in ("unclosed_alert", "partial_pending"))
        finite_pending = bool(rem_pg or rem_q > 0 or rem_unpres > 0 or unclosed_cnt > 0)
        health_live = compute_health_from_home(home, process_alive=False)
        acct = health_live.get("accounting") or {}
        perc_tok_completed_ev = sum(int((e.get("perception") or {}).get("tokens") or 0) for e in events_out)
        partial_tok_cursor_ev = sum(int(e.get("consumed_tokens_cursor") or 0) for e in events_out if e.get("partial_pending"))
        gen_att_raw = acct.get("generation_attempts")
        gen_att = int(gen_att_raw) if isinstance(gen_att_raw, (int, float)) else None
        real_mo_raw = acct.get("real_formal_model_outputs")
        real_mo = int(real_mo_raw) if isinstance(real_mo_raw, (int, float)) else None
        nat_eos_raw = acct.get("native_eos_count")
        nat_eos = int(nat_eos_raw) if isinstance(nat_eos_raw, (int, float)) else None
        tot_perc_n = int(rt._runner.total_tokens_perceived) if rt._runner else 0
        tot_gen_n = int(rt._runner.total_tokens_generated) if rt._runner else 0
        delta_perc_this_phase = max(0, tot_perc_n - start_tot_perc)
        # Never report 0 when partial mid-perception forwarded 256 tokens before pause!
        perc_tok_this_phase = max(delta_perc_this_phase, perc_tok_completed_ev + partial_tok_cursor_ev)
        inf_called_val: bool | None
        if gen_att is not None:
            inf_called_val = bool(gen_att > 0 or tot_perc_n > 0)
        elif tot_perc_n > 0:
            inf_called_val = True
        else:
            inf_called_val = None
        summary = {
            "phase": args.phase,
            "cache_root_fixed": str(cache_root),
            "assistant_bridge": str(getattr(args, "assistant_bridge", "none")),
            "process_started": True,
            "paused_by_control": ctrl_end is not None,
            "control_signal": ctrl_end,
            "exit_reason": "cooperative_control_exit" if ctrl_end is not None else "completed",
            "phase_counters": {
                "process_started": True,
                "perception_forward_tokens_this_phase": perc_tok_this_phase,
                "perception_forward_tokens_completed_events": perc_tok_completed_ev,
                "partial_pending_tokens_cursor": partial_tok_cursor_ev,
                "total_tokens_perceived": tot_perc_n,
                "generation_attempts": gen_att,
                "verified_model_outputs": real_mo,
                "actual_generated_tokens": tot_gen_n,
                "native_eos_count": nat_eos,
                "inference_called": inf_called_val,
                "zero_demand_no_prompt": bool(gen_att == 0 and tot_perc_n > 0),
            },
            "batch_plan": {
                "batch_manifest_sha256": plan["batch_manifest_sha256"],
                "next_item_index": plan["next_item_index"],
                "unpresented_count": sum(1 for x in plan["items"] if x["state"] == "unpresented"),
                "queued_count": sum(1 for x in plan["items"] if x["state"] == "queued"),
                "partial_pending_count": sum(1 for x in plan["items"] if x["state"] == "partial_pending"),
                "partial_perceived_count": sum(1 for x in plan["items"] if x["state"] == "partial_perceived"),
                "perceived_count": sum(1 for x in plan["items"] if x["state"] == "perceived"),
                "partial_retracted_count": sum(1 for x in plan["items"] if x["state"] == "partial_retracted"),
                "unclosed_alert_count": sum(1 for x in plan["items"] if x["state"] == "unclosed_alert"),
                "items": plan["items"],
            },
            "preflight": {"preflight_ok": preflight["preflight_ok"], "code_sha256": preflight["code_sha256"]},
            "attached": attached,
            "resumed_pending": resumed_pending_info,
            "drain_steps_count": len(drain_steps),
            "finite_batch_ended_with_pending": finite_pending,
            "remaining_pending_gen": rem_pg,
            "remaining_pending_queue_count": rem_q,
            "remaining_unpresented_count": rem_unpres,
            "is_formal": True,
            "model_identity": backend.identity(),
            "load_sec": load_sec,
            "total_elapsed_sec": round(time.monotonic() - t0, 2),
            "cuda_telemetry": backend.cuda_telemetry(),
            "events": events_out,
            "quiet_steps": quiet_out,
            "search_manual_isolated": None if not search_out else {"exp_id": search_out["exp_id"], "search_mode": search_out["search_mode"], "hits_count": len(search_out.get("hits", []))},
            "relay_isolated_check": relay_out,
            "subject_db_stats": {
                "active_context_tokens": len(rt._runner.active_context_ids) if rt._runner else 0,
                "total_tokens_perceived": rt._runner.total_tokens_perceived if rt._runner else 0,
                "total_tokens_generated": rt._runner.total_tokens_generated if rt._runner else 0,
                "total_context_rollovers": rt._runner.total_context_rollovers if rt._runner else 0,
                "has_pending_gen": rem_pg,
                "modulation_events": int(rt._free_store.conn.execute("SELECT COUNT(*) FROM modulation_events").fetchone()[0]) if rt._free_store else 0,
                "utterances_completed": int(rt._free_store.conn.execute("SELECT COUNT(*) FROM utterances").fetchone()[0]) if rt._free_store else 0,
            },
            "health_live": health_live,
            "accounting": health_live.get("accounting"),
            "overview": rt.store.overview(),
        }
        out_p = Path(args.out_dir).resolve() / f"summary_{args.phase}.json"
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"=== END {args.phase} elapsed={summary['total_elapsed_sec']}s counts={summary['overview']['counts']} ===", flush=True)
        return 0
    finally:
        rt.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Formal Yi-1.5-9B NF4 + v18 internet verification runner")
    ap.add_argument("phase", choices=("phase1", "phase2"))
    ap.add_argument("--backend", default="formal_yi9b")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--trusted-manifest", required=True)
    ap.add_argument("--source-revision", default=None, help="不得用默认修订掩盖缺失实测；留空时仅核对实际清单/快照。")
    ap.add_argument("--payload-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--per-gen-wall-sec", type=float, default=90.0)
    ap.add_argument("--quiet-steps", type=int, default=6)
    ap.add_argument("--read-mode", choices=("fragment_browse", "full_segmented"), default="full_segmented")
    ap.add_argument("--viewport-chars", type=int, default=None, help="留空时由模型实际有效上下文预算决定分段大小。")
    ap.add_argument("--assistant-bridge", choices=("none", "local_isolated_readonly"), default="none", help="可选挂载本机只读隔离助手桥（不联网、不调强模型）。")
    ap.add_argument("--relay-receipt", default=None)
    ap.add_argument("--search-query", default=None)
    ap.add_argument("--control-signal-file", default=None, help="可选的同会话 pause/stop 信号文件路径。")
    return run_phase(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
