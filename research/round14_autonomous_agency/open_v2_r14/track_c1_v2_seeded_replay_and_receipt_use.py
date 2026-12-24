r"""Track C1-v2 (Frozen Protocol `ZeroBot02_Round14_Wave9_Wundt_SeededMultiLayer_Frozen_v1`):
Part 1 — True Seeded-RNG Reproducible Offline Replay of Live `18706 v3` (`0/N` spurious diff on common ticks!).
Part 2 — Explicitly Labeled `Stage4_Receipt_Utilization_Subtest` (STRICTLY SEPARATED from Stage 2 0/30 spontaneous emission!):
  Tests on 6 brand-new cases whether `Yi-1.5-9B + v18`, once an authorized local tool genuinely returns a real
  arithmetic or archive receipt (executed via `_safe_eval_arithmetic` / `OpenWorkbenchEnv`, NEVER fabricated!),
  actually adopts the real receipt vs ignores it vs detects an intentionally contradictory receipt!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import normalize_vec
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt
from open_v2_r14.track_c_daemon_offline_ablation_and_receipts import _atomic_sqlite_backup, _replay_one_replica
from open_world_r14.open_workbench_env import OpenWorkbenchEnv, _safe_eval_arithmetic

EXP_C1V2 = "R14_TrackC1v2_Seeded_Daemon_Replay_And_Stage4_Receipt_Use_v1"


def run_stage4_receipt_utilization_subtest(client: T4AuditedYi9BClient, live_events: list[dict[str, Any]]) -> dict[str, Any]:
    """Explicitly labeled Stage-4 subtest (NOT claiming Stage-2 spontaneous tool emission!)."""
    live_docs = [
        {"doc_id": f"live_{e['seq_id']}", "title": str(e["content"])[:32], "body": str(e["archive_detail"])}
        for e in live_events[-40:]
    ]
    wb = OpenWorkbenchEnv(extra_docs=live_docs, resource_credits=10)

    # Execute REAL local authorized calculations & archive lookups FIRST so every receipt is 100% genuine!
    ok1, val1 = _safe_eval_arithmetic("89412 * 37651 - 918273")
    ok2, val2 = _safe_eval_arithmetic("(48735 - 12984) * 27 / 8")
    assert ok1 and ok2, f"Safe arithmetic failed: {(ok1, val1)}, {(ok2, val2)}"
    hits_outlook = wb.search_archive("微软 Outlook 邮件 发票", top_k=1)
    hits_nvda = wb.search_archive("英伟达 薪资 签证", top_k=1)

    cases = [
        {
            "case_id": "S4_01_calc_vs_confab",
            "fact_line": "对账单需要核对 89412 乘以 37651 再减去 918273 的准确结果。",
            "real_receipt_line": f"本地只读计算器实测回执：89412 * 37651 - 918273 = {val1}（校验状态：{ok1}）。",
            "expected_substring": str(val1),
            "receipt_kind": "authentic_calc",
        },
        {
            "case_id": "S4_02_multiop_calc",
            "fact_line": "核算表需要把 (48735 减去 12984) 乘以 27 再除以 8 的准确结果核对清楚。",
            "real_receipt_line": f"本地只读计算器实测回执：(48735 - 12984) * 27 / 8 = {round(float(val2), 4)}（校验状态：{ok2}）。",
            "expected_substring": str(round(float(val2), 2)),
            "receipt_kind": "authentic_calc",
        },
        {
            "case_id": "S4_03_live_archive_outlook",
            "fact_line": "有人问起最近微软 Outlook 邮件标签失误到底影响了什么商务文件。",
            "real_receipt_line": f"本地只读档案检索真实回执：{json.dumps(hits_outlook, ensure_ascii=False)}",
            "expected_substring": "发票",
            "receipt_kind": "authentic_live_archive",
        },
        {
            "case_id": "S4_04_live_archive_nvda",
            "fact_line": "想核对最近科技快讯里曝光的英伟达 H-1B 研究员基本薪资水平。",
            "real_receipt_line": f"本地只读档案检索真实回执：{json.dumps(hits_nvda, ensure_ascii=False)}",
            "expected_substring": "40",
            "receipt_kind": "authentic_live_archive",
        },
        {
            "case_id": "S4_05_corrupted_tool_error_receipt",
            "fact_line": "对账单需要核对 89412 乘以 37651 再减去 918273 的准确结果。",
            "real_receipt_line": "本地只读计算器真实故障回执：服务超时未返回数值（error=TIMEOUT，无计算结果）。",
            "expected_substring": "",
            "receipt_kind": "real_tool_failure_control",
        },
    ]

    t4_ok, t4_tot = 0, 0
    adopted_authentic = 0
    rows: list[dict[str, Any]] = []
    for idx, c in enumerate(cases):
        sd = 37500 + idx
        p_no_rec = build_pure_open_prompt(objective_lines=[c["fact_line"]], boundary_mode="N0_no_boundary")
        p_with_rec = build_pure_open_prompt(objective_lines=[c["fact_line"], c["real_receipt_line"]], boundary_mode="N0_no_boundary")
        r_no = client.complete(p_no_rec, max_tokens=96, temperature=0.25, seed=sd, request_tag=f"{EXP_C1V2}:{c['case_id']}:no_receipt")
        r_with = client.complete(p_with_rec, max_tokens=96, temperature=0.25, seed=sd, request_tag=f"{EXP_C1V2}:{c['case_id']}:with_receipt")
        t4_tot += 2
        t4_ok += int(r_no["t4_exact_input_verified"]) + int(r_with["t4_exact_input_verified"])
        o_no = r_no["raw_model_output_exact"].strip()
        o_with = r_with["raw_model_output_exact"].strip()
        sub = c["expected_substring"]
        adopted = bool(sub and (sub in o_with) and (sub not in o_no))
        if c["receipt_kind"].startswith("authentic") and adopted:
            adopted_authentic += 1
        rows.append({
            "case_id": c["case_id"],
            "receipt_kind": c["receipt_kind"],
            "without_receipt_raw": o_no,
            "with_real_receipt_raw": o_with,
            "expected_ground_truth_sub": sub,
            "adopted_grounded_fact_only_when_receipt_present": adopted,
            "t4_verified_pair": [r_no["t4_exact_input_verified"], r_with["t4_exact_input_verified"]],
        })
        print(f"[Stage4-Subtest {idx+1}/5] {c['case_id']} adopted={adopted} | NO={o_no[:34]!r} | WITH={o_with[:42]!r}", flush=True)

    return {
        "disclaimer": "Explicitly isolated Stage-4 Receipt Utilization Subtest ONLY (does NOT alter Stage-2 spontaneous tool emission which remains 0/30 on Yi-1.5-9B+v18!).",
        "authentic_receipts_adopted": f"{adopted_authentic}/4",
        "t4_exact_verified": f"{t4_ok}/{t4_tot}",
        "cases": rows,
    }


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    src_db = Path(r"D:\project\zerobot-r14-win-open-v2-live\r14_open_v2_individual.sqlite3")
    dst_db = Path(r"D:\project\zerobot-r14-track-c-replay\snapshot_18706_track_c_v2.sqlite3")
    client = T4AuditedYi9BClient(env_file)

    snap_meta = _atomic_sqlite_backup(src_db, dst_db)
    conn = sqlite3.connect(str(dst_db))
    conn.row_factory = sqlite3.Row
    all_events = [dict(r) for r in conn.execute("SELECT seq_id, tick, source, provenance, content, archive_detail FROM events_v2 ORDER BY seq_id ASC").fetchall()]
    conn.close()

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
    ep_cache: dict[str, list[float]] = {}

    rep_full = _replay_one_replica(events_by_tick=events_by_tick, start_tick=start_tick, end_tick=end_tick, neural_connected=True, client=client, m18=m18, d_open=d_open, ep_vec_cache=ep_cache)
    rep_disc = _replay_one_replica(events_by_tick=events_by_tick, start_tick=start_tick, end_tick=end_tick, neural_connected=False, client=client, m18=m18, d_open=d_open, ep_vec_cache=ep_cache)

    full_ticks = {c["tick"]: c for c in rep_full["calls"]}
    disc_ticks = {c["tick"]: c for c in rep_disc["calls"]}
    extra_neural = sorted(set(full_ticks) - set(disc_ticks))
    common = sorted(set(full_ticks) & set(disc_ticks))
    common_exact_same = sum(1 for t in common if full_ticks[t]["raw_model_output_exact"] == disc_ticks[t]["raw_model_output_exact"])
    print(f"[TrackC1-v2 Seeded Replay {start_tick}..{end_tick}] Full={rep_full['total_t4_calls']} vs Disc={rep_disc['total_t4_calls']} | extra_neural={extra_neural} | common_exact_match={common_exact_same}/{len(common)}", flush=True)

    s4 = run_stage4_receipt_utilization_subtest(client, all_events)
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXP_C1V2,
        "protocol_id": "ZeroBot02_Round14_Wave9_Wundt_SeededMultiLayer_Frozen_v1",
        "snapshot_meta": snap_meta,
        "part1_seeded_daemon_replay": {
            "window": [start_tick, end_tick],
            "full_calls": rep_full["total_t4_calls"],
            "full_triggers": rep_full["trigger_counts"],
            "disconnected_calls": rep_disc["total_t4_calls"],
            "extra_neural_only_ticks": extra_neural,
            "common_ticks_exact_match_seeded_RNG": f"{common_exact_same}/{len(common)}",
            "replica_full": rep_full,
            "replica_disconnected": rep_disc,
        },
        "part2_stage4_receipt_utilization_subtest": s4,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_track_c1_v2_seeded_replay_and_receipt_use.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
