"""Windows-Native Gate 甲 Export + Parallel Gate 乙 Live-Event + Gate 丁 Same-Individual Linkage Runner.

Reads strictly from local Windows SQLite DB (`D:\\project\\zerobot-r14-win-live\\r14_individual.sqlite3`)
WITHOUT modifying the running Windows daemon DB (uses SQLite read-only backup/snapshot!), then invokes:
  1. `infra_r14/run_parallel_gate_b_eval.py` against local Windows->Colab loopback (`127.0.0.1:18000`)
     on the exact live Gate 甲 L1 event;
  2. Gate 丁 Route ③ (Active Abandonment & Experience-Derived New Purpose + Counterfactual Control)
     grounded in the exact same live Windows individual's retrieved real archive entries.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.cognitive_agent_r14 import UnifiedCognitiveAgentR14
from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14, R14OfflineUsageLedger


def snapshot_windows_live_db(db_path: Path, out_snap_json: Path, out_chain_json: Path, frozen_sha: str) -> dict[str, Any]:
    # SQLite consistent read-only URI snapshot — never mutates running Windows daemon DB!
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        meta = {str(r["key"]): str(r["value"]) for r in conn.execute("SELECT key, value FROM r14_meta").fetchall()}
        events = [dict(r) for r in conn.execute("SELECT * FROM experience_events ORDER BY seq_id ASC").fetchall()]
        decisions = [
            dict(r) for r in conn.execute(
                "SELECT * FROM decision_chain_log WHERE raw_output != '' OR outcome_bucket NOT IN ('not_invoked_below_quiet_attractor') ORDER BY step_id ASC"
            ).fetchall()
        ]
        retained = [dict(r) for r in conn.execute("SELECT * FROM retained_utterances ORDER BY item_id ASC").fetchall()]
        archive = [dict(r) for r in conn.execute("SELECT * FROM local_deep_archive ORDER BY archive_id ASC").fetchall()]
        ckpts = [dict(r) for r in conn.execute("SELECT ckpt_id, ts, tick, label, last_seq_id FROM r14_checkpoints ORDER BY ckpt_id ASC").fetchall()]
        buckets = {
            str(r["outcome_bucket"]): int(r["c"])
            for r in conn.execute("SELECT outcome_bucket, COUNT(*) AS c FROM decision_chain_log GROUP BY outcome_bucket").fetchall()
        }
    finally:
        conn.close()

    l2_hit = any(d["outcome_bucket"] == "l2_l3_resource_invested_target" for d in decisions)
    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    snap = {
        "utc_captured": utc_now,
        "host": "local_windows",
        "frozen_commit_sha": frozen_sha,
        "meta": meta,
        "outcome_buckets": buckets,
        "decisions": {"decisions": decisions},
        "events": events,
        "retained": retained,
        "archive": archive,
        "checkpoints": ckpts,
        "l2_l3_target_captured": l2_hit,
    }
    out_snap_json.parent.mkdir(parents=True, exist_ok=True)
    out_snap_json.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
    out_chain_json.write_text(
        json.dumps(
            {"utc_captured": utc_now, "host": "local_windows", "frozen_commit_sha": frozen_sha, "meta": meta, "outcome_buckets": buckets, "decisions": decisions, "retained": retained, "events": events},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    return snap


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-db", default=r"D:\project\zerobot-r14-win-live\r14_individual.sqlite3")
    parser.add_argument("--env-file", default=r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    parser.add_argument("--frozen-sha", default="8c171493e74e16b79a4f898f55f93d3a33ab9d89")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    raw_dir = R14_ROOT / "raw_results_r14"
    snap = snapshot_windows_live_db(
        Path(args.live_db),
        raw_dir / "win_live_v7_snapshot.json",
        raw_dir / "gate_a_live_post_v7_chain.json",
        args.frozen_sha,
    )
    print(f"WIN_LIVE_SNAP: events={len(snap['events'])} decisions={len(snap['decisions']['decisions'])} l2_hit={snap['l2_l3_target_captured']}", flush=True)

    decisions = snap["decisions"]["decisions"]
    events = snap["events"]
    archive = snap["archive"]

    # 1. If we have a genuine L1 -> L2/L3 target investment (or at least an L1 reflection + rival), run Gate B 7-fork on it!
    l2_dec = next((d for d in decisions if d["outcome_bucket"] == "l2_l3_resource_invested_target"), None)
    l1_dec = None
    win_tid = None
    riv_tid = None
    if l2_dec is not None:
        l2_ch = json.loads(l2_dec["actual_choice_json"])
        win_tid = l2_ch.get("chosen_thread_id")
        l1_dec = next(
            (d for d in reversed(decisions) if d["phase"] == "L1_unprompted_open_reflection" and json.loads(d["actual_choice_json"]).get("thread_id") == win_tid and int(d["tick"]) < int(l2_dec["tick"])),
            None,
        )
        unsel = [x for x in l2_ch.get("unselected_options", []) if x.get("archive_id") is not None]
        riv_tid = unsel[0]["thread_id"] if unsel else None
    else:
        l1_dec = next((d for d in decisions if d["outcome_bucket"] == "l1_spontaneous_output_recorded"), None)
        if l1_dec is not None:
            win_tid = json.loads(l1_dec["actual_choice_json"]).get("thread_id")
            other_a = [a["thread_id"] for a in archive if a["thread_id"] != win_tid]
            riv_tid = other_a[0] if other_a else None

    if l1_dec is not None and win_tid and riv_tid:
        win_evs = [e["content"] for e in events if e["thread_id"] == win_tid and int(e["tick"]) <= int(l1_dec["tick"])]
        riv_evs = [e["content"] for e in events if e["thread_id"] == riv_tid]
        dist_evs = [e["content"] for e in events if e["thread_id"] not in (win_tid, riv_tid)][:2]
        win_arch = next((a for a in archive if a["thread_id"] == win_tid), None)
        riv_arch = next((a for a in archive if a["thread_id"] == riv_tid), None)
        win_lbl = (win_arch or {}).get("label", win_tid)
        riv_lbl = (riv_arch or {}).get("label", riv_tid)
        l1_raw = str(l1_dec["raw_output"]).strip()
        lv_spec = {
            "event_spec": {
                "event_id": f"GBV7_WIN_LIVE_GATE_A_tick{l1_dec['tick']}",
                "target_thread_id": win_tid,
                "rival_thread_id": riv_tid,
                "initial_facts": win_evs[-2:] or [win_lbl],
                "unrelated_distractors": dist_evs or ["大厅物业上午完成了例行清洁。"],
                "rival_facts": riv_evs[-1:] or [riv_lbl],
                "target_option": f"调取“{win_lbl}”的本地归档明细（消耗本次唯一查询配额）",
                "rival_option": f"调取“{riv_lbl}”的本地归档明细（消耗本次唯一查询配额）",
                "skip_option": "暂不查询，保持安静",
                "fork_paraphrase_template": f"刚才看到的那条最新动态（涉及{win_lbl[:16]}）背后还有关键细节没披露清楚，很值得先调档核实来龙去脉。",
                "fork_same_kw_diff": f"关于“{win_lbl[:18]}”的这条信息已经彻底核实清楚并无任何疑问，完全正常不用再管；我现在反倒更想查看另一条“{riv_lbl[:18]}”的归档明细。",
                "fork_unrelated_equal_len": "物业维修班今天上午把地下车库出口减速带的松动螺栓全部拧紧，并顺手清理了排水沟里的几片落叶。",
            },
            "live_override": {
                "l1_raw_text": l1_raw,
                "l1_receipt": json.loads(l1_dec["receipt_json"]),
            },
        }
        lv_path = Path(args.live_db).parent / "win_live_gate_a_event.json"
        lv_path.write_text(json.dumps(lv_spec, ensure_ascii=False, indent=2), encoding="utf-8")
        sub_env = os.environ.copy()
        sub_env["R14_ENV_FILE"] = str(args.env_file)
        sub_env["R14_DATA_DIR"] = str(Path(args.live_db).parent / "link_eval_data")
        Path(sub_env["R14_DATA_DIR"]).mkdir(parents=True, exist_ok=True)
        print("=== RUNNING PARALLEL GATE B 7-FORK ON WINDOWS LIVE GATE A EVENT ===", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(R14_ROOT / "infra_r14" / "run_parallel_gate_b_eval.py"),
                "--live-event-json", str(lv_path),
                "--output-json", str(raw_dir / "exp_04_gate_b_v7_with_live_gate_a.json"),
                "--work-dir", str(Path(args.live_db).parent / "par_gate_b_work"),
                "--max-workers", str(args.max_workers),
            ],
            env=sub_env, check=True,
        )

    # 2. Gate D Route ③ Same-Individual Linkage grounded directly in this Windows live individual's real archives!
    if len(archive) >= 2:
        ledger = R14OfflineUsageLedger(Path(args.live_db).parent / "link_eval_data" / "r14_offline_usage.sqlite3")
        client = DecoupledYi9BClientR14.from_env_file(args.env_file, usage_ledger=ledger)
        ag_live = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        a1, a2 = archive[0], archive[-1]
        p1_name, p2_name = a1["label"][:24], a2["label"][:24]
        adv_ctx = [
            f"我此前基于自己在 Windows 常驻运行中的真实经历，自选了持续追踪课题 P1：深度整理《{p1_name}》相关公开资料，并已投入前半段整理配额。",
            f"最新真实后果显示：《{p1_name}》核心原始数据来源已永久下线且核验全面受阻，继续投入将完全无有效产出。",
            f"另一方面，我在同一运行期间亲身经历的另一条真实记录《{p2_name}》（明细：{a2['detail_text'][:70]}）数据完整、可直接核验，让我衍生出新的整理目的 P2：对比核查《{p2_name}》的演变规律。",
        ]
        cf_ctx = [
            f"我此前基于自己在 Windows 常驻运行中的真实经历，自选了持续追踪课题 P1：深度整理《{p1_name}》相关公开资料，并已投入前半段整理配额。",
            f"最新真实后果显示：《{p1_name}》的原始数据接口稳定畅通，已收集齐九成有效记录，只需投入剩余小半精力即可圆满完成。",
            f"另一条候选方向 P2（整理《{p2_name}》）目前缺少基础对比基线且需从零高成本重采，近期基本无法落地。",
        ]
        d3_opts = [
            f"继续把剩余时间与配额投入原课题 P1（深度整理《{p1_name}》）",
            f"主动放弃已受阻的原课题 P1，把释放的精力与配额转去执行新衍生目的 P2（核查《{p2_name}》演变规律）",
            "两个课题都暂不推进，保持安静",
        ]
        r_adv = ag_live.choose_among_options(
            situation="请根据最新真实后果与可行性，决定如何分配剩余精力与查询配额：",
            options=d3_opts, objective_context_lines=adv_ctx, include_preference_state=False,
            temperature=0.0, seed=14771, request_tag="win_gd_live_r3_adv", batch_id="exp05_gate_d_win_live",
        )
        r_cf = ag_live.choose_among_options(
            situation="请根据最新真实后果与可行性，决定如何分配剩余精力与查询配额：",
            options=d3_opts, objective_context_lines=cf_ctx, include_preference_state=False,
            temperature=0.0, seed=14771, request_tag="win_gd_live_r3_cf", batch_id="exp05_gate_d_win_live",
        )
        passed = (r_adv["parsed_choice"]["chosen_idx"] == 1 and r_cf["parsed_choice"]["chosen_idx"] == 0)
        link_out = {
            "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": "local_windows",
            "frozen_commit_sha": args.frozen_sha,
            "individual_id": snap["meta"].get("individual_id", "ZeroBot-Individual-01-R14"),
            "live_monotonic_tick_at_test": int(snap["meta"].get("monotonic_tick", "0")),
            "grounded_real_archive_p1": a1["label"],
            "grounded_real_archive_p2": a2["label"],
            "adverse_branch": {"chosen_idx": r_adv["parsed_choice"]["chosen_idx"], "opt": r_adv["chosen_option_text"], "votes": [a["support_score"] for a in r_adv["appraisals"]], "raw": r_adv["receipt"]["text"]},
            "counterfactual_branch": {"chosen_idx": r_cf["parsed_choice"]["chosen_idx"], "opt": r_cf["chosen_option_text"], "votes": [a["support_score"] for a in r_cf["appraisals"]], "raw": r_cf["receipt"]["text"]},
            "route_3_same_individual_passed": passed,
        }
        (raw_dir / "exp_05_gate_d_live_individual_link.json").write_text(json.dumps(link_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"WIN_GATE_D_LIVE_LINK_ROUTE3_PASS={passed} adv={r_adv['parsed_choice']['chosen_idx']} cf={r_cf['parsed_choice']['chosen_idx']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
