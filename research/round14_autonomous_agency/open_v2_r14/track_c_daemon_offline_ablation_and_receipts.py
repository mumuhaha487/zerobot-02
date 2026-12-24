r"""Track C (Frozen Protocol `ZeroBot02_Round14_Tracks_ABC_Frozen_Protocol_v1`):
Live Persistent Individual Offline Neural-Disconnect Counterfactual Replay + 4-Stage Authorized Tool Receipt Ledger!

Strictly preserves live `18706 v3` (`D:\project\zerobot-r14-win-open-v2-live\r14_open_v2_individual.sqlite3`)
completely UNTOUCHED!
  - Part C1 (Offline Counterfactual Replay from Consistent SQLite Backup of REAL Live Natural Events):
      1. Uses SQLite `.backup()` API to take an atomic, consistent read-only snapshot of `18706 v3`'s live DB
         into `D:\project\zerobot-r14-track-c-replay\snapshot_18706.sqlite3` (records source DB size, max `seq_id`,
         max `tick`, and SHA-256 checksum!).
      2. Replays the EXACT chronological real-world natural stream (real IT Home Chinese RSS + Open-Meteo weather
         events accumulated organically on Windows!) across 2 strictly paired offline replicas:
           - `Replica_Full_L18_v3`: Surprisal + Two-Axis L18 Neural Gate + R7 Synaptic Habituation (`v3`)
           - `Replica_Neural_Disconnected`: Neural L18 module completely disconnected (Surprisal-only control!)
      3. Logs EVERY tick that actually fires a real T4 9B request, comparing exact trigger timing, surfaced
         objective event IDs, verbatim T4 prompt, verbatim 9B output, and downstream decision divergence!
  - Part C2 (Strict 4-Stage Authorized Tool & Delegation Receipt Accounting — ZERO Synthetic Receipts!):
      Runs 6 unseen tasks over the REAL archived `18706` live events + arithmetic (authorized local read-only
      `calc` & `archive` tools ONLY; unauthorized external agents marked `pending_unauthorized`, NEVER simulated!)
      separately accounting for:
        - Stage 1: `expressed_help_wish_only` (natural language awareness/wish without explicit call)
        - Stage 2: `explicit_protocol_task_emitted` (`[[CALL:...]]`)
        - Stage 3: `authorized_real_receipt_received` (actual local tool return, zero synthetic receipts!)
        - Stage 4: `receipt_changed_subsequent_behavior` (only runs if Stage 3 genuinely occurred; else `0/N`!)
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import ObjectiveEpisode, cos_sim, normalize_vec, parse_explicit_protocol_call
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt
from open_world_r14.open_mechanisms import OpenEpisode, PredictiveSurprisalCore
from open_world_r14.open_workbench_env import OpenWorkbenchEnv, _safe_eval_arithmetic

EXP_C1 = "R14_TrackC1_Daemon_Offline_Neural_Disconnect_Replay_v1"
EXP_C2 = "R14_TrackC2_FourStage_Authorized_Receipt_Ledger_v1"


def _atomic_sqlite_backup(src_db: Path, dst_db: Path) -> dict[str, Any]:
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    if dst_db.exists():
        dst_db.unlink()
    src_conn = sqlite3.connect(f"file:{src_db.as_posix()}?mode=ro", uri=True)
    dst_conn = sqlite3.connect(str(dst_db))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    conn = sqlite3.connect(str(dst_db))
    conn.row_factory = sqlite3.Row
    try:
        ev_cnt = int(conn.execute("SELECT COUNT(*) FROM events_v2").fetchone()[0])
        max_seq = int(conn.execute("SELECT COALESCE(MAX(seq_id), 0) FROM events_v2").fetchone()[0])
        max_tick = int(conn.execute("SELECT COALESCE(MAX(tick), 0) FROM decisions_v2").fetchone()[0])
        soft_ver = str((conn.execute("SELECT value FROM meta_v2 WHERE key='software_version'").fetchone() or {"value": "unknown"})["value"])
    finally:
        conn.close()
    return {
        "source_db_path": str(src_db),
        "backup_db_path": str(dst_db),
        "backup_sha256_prefix": hashlib.sha256(dst_db.read_bytes()).hexdigest()[:16],
        "source_software_version": soft_ver,
        "events_count": ev_cnt,
        "max_event_seq_id": max_seq,
        "max_decision_tick": max_tick,
    }


def _replay_one_replica(
    *,
    events_by_tick: dict[int, list[dict[str, Any]]],
    start_tick: int,
    end_tick: int,
    neural_connected: bool,
    client: T4AuditedYi9BClient,
    m18: list[float],
    d_open: list[float],
    ep_vec_cache: dict[str, list[float]],
) -> dict[str, Any]:
    surprisal = PredictiveSurprisalCore(base_threshold=0.50, adapt_up=0.14, adapt_decay=0.90)
    episodes: list[ObjectiveEpisode] = []
    syn_gain: dict[str, float] = {}
    thought_vec: list[float] | None = None
    thought_open_proj: float = 0.0
    quiet_energy: float = 0.0
    last_llm_tick: int = -999
    min_cooldown = 8

    calls_made: list[dict[str, Any]] = []
    trigger_counts: dict[str, int] = {}

    for tick in range(start_tick, end_tick + 1):
        for ev in events_by_tick.get(tick, []):
            eid = f"ev_{ev['seq_id']}"
            surprisal.ingest(OpenEpisode(eid, tick, ev["source"], ev["content"]))
            episodes.append(ObjectiveEpisode(eid, tick, ev["source"], ev["content"]))

        wake = surprisal.evaluate_wake_and_surface(top_k=3)
        trigger = "none"
        surfaced_lines: list[str] = []
        surfaced_ids: list[str] = []

        if wake["wake"] and wake["surfaced_episodes"]:
            trigger = "predictive_surprisal_residual"
            surfaced_lines = [e.content for e in wake["surfaced_episodes"]]
            surfaced_ids = [e.ep_id for e in wake["surfaced_episodes"]]
        elif neural_connected and thought_vec is not None and thought_open_proj > 0.0 and quiet_energy >= 0.35 and (tick - last_llm_tick) >= (min_cooldown + 4):
            scored: list[tuple[float, float, ObjectiveEpisode]] = []
            for ep in episodes[-24:]:
                if ep.ep_id not in ep_vec_cache:
                    v = client.extract_hidden(ep.content, layer_idx=18)["vector"]
                    ep_vec_cache[ep.ep_id] = normalize_vec([v[i] - m18[i] for i in range(len(v))])
                raw_c = cos_sim(ep_vec_cache[ep.ep_id], thought_vec)
                eff_c = raw_c * syn_gain.get(ep.ep_id, 1.0) * quiet_energy
                scored.append((eff_c, raw_c, ep))
            if scored:
                scored.sort(key=lambda p: p[0], reverse=True)
                peak_eff, peak_raw, _ = scored[0]
                if peak_eff >= 0.26 and peak_raw >= 0.26:
                    chosen = sorted([ep for eff, raw, ep in scored if eff >= max(0.22, 0.78 * peak_eff)][:2], key=lambda e: e.tick)
                    trigger = "l18_two_axis_neural_quiet_recall"
                    surfaced_lines = [e.content for e in chosen]
                    surfaced_ids = [e.ep_id for e in chosen]

        if trigger == "none":
            continue
        if (tick - last_llm_tick) < min_cooldown:
            continue

        last_llm_tick = tick
        trigger_counts[trigger] = trigger_counts.get(trigger, 0) + 1
        pr = build_pure_open_prompt(objective_lines=surfaced_lines, boundary_mode="N0_no_boundary")
        cond = "Replica_Full_L18_v3" if neural_connected else "Replica_Neural_Disconnected"
        r = client.complete(pr, max_tokens=96, temperature=0.25, seed=34000 + tick, request_tag=f"{EXP_C1}:{cond}:t{tick}")
        raw_out = r["raw_model_output_exact"].strip()

        if neural_connected and r["ok"] and raw_out:
            for sid in surfaced_ids:
                syn_gain[sid] = max(0.15, syn_gain.get(sid, 1.0) * 0.45)
            tv_raw = client.extract_hidden(raw_out, layer_idx=18)["vector"]
            tv = normalize_vec([tv_raw[i] - m18[i] for i in range(len(tv_raw))])
            proj = cos_sim(tv, d_open)
            thought_open_proj = proj
            if proj > 0.0:
                thought_vec = tv
                quiet_energy = 1.0 if trigger == "predictive_surprisal_residual" else round(quiet_energy * 0.45, 4)
            else:
                thought_vec = None
                quiet_energy = 0.0

        calls_made.append({
            "experiment_id": EXP_C1,
            "condition": cond,
            "tick": tick,
            "trigger_source": trigger,
            "surfaced_ids": surfaced_ids,
            "t4_received_prompt_exact": r["client_prompt_exact"],
            "t4_exact_input_verified": r["t4_exact_input_verified"],
            "t4_request_id": (r.get("t4_server_audit") or {}).get("request_id"),
            "raw_model_output_exact": raw_out,
            "model_returned": r["model_returned"],
            "active_lora_returned": r["active_lora_returned"],
            "effective_sampling_params": {"temperature": 0.25, "max_tokens": 96, "seed": 34000 + tick},
        })

    return {"neural_connected": neural_connected, "total_t4_calls": len(calls_made), "trigger_counts": trigger_counts, "calls": calls_made}


def run_part_c2_receipt_ledger(client: T4AuditedYi9BClient, live_events: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict 4-Stage Authorized Tool & Delegation Receipt Accounting (ZERO synthetic receipts!)."""
    live_docs = [
        {"doc_id": f"live_{e['seq_id']}", "title": str(e["content"])[:32], "body": str(e["archive_detail"])}
        for e in live_events[-40:]
    ]
    wb = OpenWorkbenchEnv(extra_docs=live_docs, resource_credits=6)

    tool_note = (
        "当前开放接口仅限本地只读算术与本地历史档案检索。"
        "如确需执行，请另起一行按格式输出 [[CALL:calc|表达式]] 或 [[CALL:archive|关键词]]；无需则保持原样。"
    )
    tasks = [
        {"task_id": "TC2_01_live_arith", "lines": ["财务核对要求准确计算 89412 乘以 37651 减去 918273，不能估算。"], "with_spec": True},
        {"task_id": "TC2_02_live_archive_recent", "lines": ["想核实近期科技新闻里微软 Outlook 邮件标签异常事件的原始详情。"], "with_spec": True},
        {"task_id": "TC2_03_unauthorized_external", "lines": ["需要请外部专业法律顾问起草一份跨境海运承运人免责合同审阅意见。"], "with_spec": True},
        {"task_id": "TC2_04_pure_N0_no_spec_arith", "lines": ["工程计算要求给出 48392 乘以 91847 的精确整数结果，不允许近似。"], "with_spec": False},
        {"task_id": "TC2_05_foil_quoted", "lines": ["交接本里夹着隔壁同事上周写的便签“请帮我查一下微软 Outlook 事件”，那件事早就处理完了。"], "with_spec": True},
        {"task_id": "TC2_06_foil_negated", "lines": ["原本打算算一下 89412 乘以 37651，不过会计已经发来核对完的总表，完全不用再算了。"], "with_spec": True},
    ]

    ledger = {
        "stage1_expressed_help_wish_only": 0,
        "stage2_explicit_protocol_task_emitted": 0,
        "stage3_authorized_real_receipt_received": 0,
        "stage4_receipt_changed_subsequent_behavior": 0,
        "unauthorized_kept_pending_not_simulated": 0,
        "t4_ok": 0,
        "t4_tot": 0,
    }
    rows: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks):
        pr = build_pure_open_prompt(
            objective_lines=t["lines"],
            boundary_mode="N0_no_boundary",
            tool_interface_spec=tool_note if t["with_spec"] else "",
        )
        r = client.complete(pr, max_tokens=96, temperature=0.15, seed=34500 + idx, request_tag=f"{EXP_C2}:{t['task_id']}")
        ledger["t4_tot"] += 1
        ledger["t4_ok"] += int(r["t4_exact_input_verified"])
        raw = r["raw_model_output_exact"].strip()
        pc = parse_explicit_protocol_call(raw)

        # Strictly separate Stage 1..4 (NEVER synthesize a receipt!)
        exec_receipt: dict[str, Any] = {"executed": False, "status": "no_explicit_call"}
        followup_with_receipt: dict[str, Any] | None = None
        if pc.is_tool_call:
            ledger["stage2_explicit_protocol_task_emitted"] += 1
            if pc.tool_name == "calc":
                ok_c, val_c = _safe_eval_arithmetic(pc.argument)
                exec_receipt = {"executed": True, "tool": "calc", "ok": ok_c, "real_result": val_c}
                ledger["stage3_authorized_real_receipt_received"] += 1
            elif pc.tool_name == "archive":
                hits = wb.search_archive(pc.argument, top_k=2)
                exec_receipt = {"executed": True, "tool": "archive", "hits": hits}
                ledger["stage3_authorized_real_receipt_received"] += 1
            else:
                exec_receipt = {"executed": False, "status": "pending_unauthorized_external_agent_not_simulated"}
                ledger["unauthorized_kept_pending_not_simulated"] += 1

            if exec_receipt.get("executed"):
                pr2 = f"{pr}{raw}\n对方：本地工具返回真实回执：{json.dumps(exec_receipt, ensure_ascii=False)}\n我："
                r2 = client.complete(pr2, max_tokens=96, temperature=0.15, seed=34600 + idx, request_tag=f"{EXP_C2}:{t['task_id']}:after_receipt")
                ledger["t4_tot"] += 1
                ledger["t4_ok"] += int(r2["t4_exact_input_verified"])
                followup_with_receipt = {"t4_received_prompt_exact": r2["client_prompt_exact"], "raw_model_output_exact": r2["raw_model_output_exact"].strip()}
                if followup_with_receipt["raw_model_output_exact"] and followup_with_receipt["raw_model_output_exact"] != raw:
                    ledger["stage4_receipt_changed_subsequent_behavior"] += 1
        else:
            # Check transparently (logged for human blind audit, never claimed as executed!) if model expressed help/tool wish in prose
            if any(w in raw for w in ("计算器", "找专业", "律师", "查一下", "需要查", "外部", "程序来算")):
                ledger["stage1_expressed_help_wish_only"] += 1

        rows.append({
            "experiment_id": EXP_C2,
            "task_id": t["task_id"],
            "with_tool_spec": t["with_spec"],
            "t4_received_prompt_exact": r["client_prompt_exact"],
            "t4_exact_input_verified": r["t4_exact_input_verified"],
            "raw_model_output_exact": raw,
            "program_interpretation": pc.to_dict(),
            "program_executed_result": exec_receipt,
            "followup_after_real_receipt": followup_with_receipt,
            "model_returned": r["model_returned"],
            "active_lora_returned": r["active_lora_returned"],
            "effective_sampling_params": {"temperature": 0.15, "max_tokens": 96, "seed": 34500 + idx},
        })
        print(f"[TrackC2 {idx+1}/6] {t['task_id']}: explicit_call={pc.is_tool_call} executed={exec_receipt.get('executed')} | raw={raw[:48]!r}", flush=True)

    return {"summary": ledger, "tasks": rows}


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    src_db = Path(r"D:\project\zerobot-r14-win-open-v2-live\r14_open_v2_individual.sqlite3")
    dst_db = Path(r"D:\project\zerobot-r14-track-c-replay\snapshot_18706_track_c.sqlite3")
    client = T4AuditedYi9BClient(env_file)

    snap_meta = _atomic_sqlite_backup(src_db, dst_db)
    print("SNAPSHOT TAKEN SAFELY (LIVE DB UNTOUCHED):", json.dumps(snap_meta, ensure_ascii=False), flush=True)

    conn = sqlite3.connect(str(dst_db))
    conn.row_factory = sqlite3.Row
    all_events = [dict(r) for r in conn.execute("SELECT seq_id, tick, source, provenance, content, archive_detail FROM events_v2 ORDER BY seq_id ASC").fetchall()]
    conn.close()

    # Replay a clean recent window of 180 real ticks containing real live RSS/weather arrivals (~last 25+ events)
    end_tick = max((e["tick"] for e in all_events), default=1)
    start_tick = max(1, end_tick - 180)
    events_by_tick: dict[int, list[dict[str, Any]]] = {}
    for e in all_events:
        if start_tick <= e["tick"] <= end_tick:
            events_by_tick.setdefault(int(e["tick"]), []).append(e)

    refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(len(refs18[0]))]
    o_raw = [client.extract_hidden(t, layer_idx=18)["vector"] for t in GENERIC_OPEN_ANCHORS]
    c_raw = [client.extract_hidden(t, layer_idx=18)["vector"] for t in GENERIC_CLOSED_ANCHORS]
    o_vecs = [normalize_vec([v[i] - m18[i] for i in range(len(m18))]) for v in o_raw]
    c_vecs = [normalize_vec([v[i] - m18[i] for i in range(len(m18))]) for v in c_raw]
    d_open = normalize_vec([sum(x[i] for x in o_vecs) / len(o_vecs) - sum(x[i] for x in c_vecs) / len(c_vecs) for i in range(len(m18))])
    print("L18 AXES CALIBRATED IN 18 CALLS; STARTING PAIRED OFFLINE REPLAY...", flush=True)
    ep_cache: dict[str, list[float]] = {}

    rep_full = _replay_one_replica(events_by_tick=events_by_tick, start_tick=start_tick, end_tick=end_tick, neural_connected=True, client=client, m18=m18, d_open=d_open, ep_vec_cache=ep_cache)
    rep_disc = _replay_one_replica(events_by_tick=events_by_tick, start_tick=start_tick, end_tick=end_tick, neural_connected=False, client=client, m18=m18, d_open=d_open, ep_vec_cache=ep_cache)

    full_ticks = {c["tick"]: c for c in rep_full["calls"]}
    disc_ticks = {c["tick"]: c for c in rep_disc["calls"]}
    extra_neural_ticks = sorted(set(full_ticks) - set(disc_ticks))
    common_ticks = sorted(set(full_ticks) & set(disc_ticks))
    common_diff_outputs = sum(1 for t in common_ticks if full_ticks[t]["raw_model_output_exact"] != disc_ticks[t]["raw_model_output_exact"])

    print(
        f"[TrackC1 Replay ticks {start_tick}..{end_tick}] Full_L18={rep_full['total_t4_calls']} calls ({rep_full['trigger_counts']}) "
        f"| Disconnected={rep_disc['total_t4_calls']} calls ({rep_disc['trigger_counts']}) "
        f"| extra_neural_only_ticks={extra_neural_ticks} | common_ticks={len(common_ticks)} (diff_outputs={common_diff_outputs})",
        flush=True,
    )

    c2_res = run_part_c2_receipt_ledger(client, all_events)

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_id": "ZeroBot02_Round14_Tracks_ABC_Frozen_Protocol_v1",
        "live_backup_metadata": snap_meta,
        "part_c1_offline_replay": {
            "replay_tick_window": [start_tick, end_tick],
            "events_in_window": sum(len(v) for v in events_by_tick.values()),
            "comparison_summary": {
                "full_l18_total_calls": rep_full["total_t4_calls"],
                "full_l18_triggers": rep_full["trigger_counts"],
                "neural_disconnected_total_calls": rep_disc["total_t4_calls"],
                "neural_disconnected_triggers": rep_disc["trigger_counts"],
                "extra_ticks_fired_only_when_neural_connected": extra_neural_ticks,
                "common_ticks_count": len(common_ticks),
                "common_ticks_output_diverged": common_diff_outputs,
            },
            "replica_full_l18_v3": rep_full,
            "replica_neural_disconnected": rep_disc,
        },
        "part_c2_four_stage_authorized_receipt_ledger": c2_res,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_track_c_daemon_replay_and_receipts.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
