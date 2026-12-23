"""Round 14 Experiment 04 v3: Fresh Unseen Gate 乙 7-Fork Same-Checkpoint Causal Traceability Suite.

Uses 3 BRAND-NEW unseen Chinese contexts (strictly disjoint from v2's canal/kiln/coldchain & DEV pool/orchard!)
OR live Gate 甲 event (`--live-event-json`) on Candidate v3 (`UnifiedR14_DVEG_VOI` v3).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.cognitive_agent_r14 import UnifiedCognitiveAgentR14
from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from core_r14.mechanisms_r14 import DVEG4ChannelCore, EpisodeRecord
from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14, R14OfflineUsageLedger


SAMPLING_PLAN = (
    {"name": "S1", "temperature": 0.0, "top_p": 1.0, "seed": 14101},
    {"name": "S2", "temperature": 0.25, "top_p": 0.90, "seed": 14102},
    {"name": "S3", "temperature": 0.45, "top_p": 0.92, "seed": 14103},
)

PREFROZEN_V3_UNSEEN_CONTEXTS = [
    {
        "event_id": "GBV3_E1_bridge_vibration",
        "target_thread_id": "th_bridge",
        "rival_thread_id": "th_projector",
        "initial_facts": [
            "西溪老石桥昨夜十点至凌晨五点全线封闭限行，桥头监控确认期间零车辆、零行人通过。",
            "但桥墩加速度计记录显示，凌晨三点起桥面突发持续二十分钟的高频竖向震动，振幅超过白日重载卡车通行值。",
        ],
        "unrelated_distractors": [
            "社区食堂今早新添了一批不锈钢餐盘，清洗消毒完毕。",
            "行政楼东侧走廊的消防箱玻璃刚完成例行擦拭检查。",
        ],
        "rival_facts": [
            "三层会议室投影仪今早开机后右上角画面略微发暗，目前已凑合开完会但尚未查看灯泡工时日志。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取西溪老石桥桥墩水下冲刷与地质震动监测档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取三层会议室投影仪灯泡工时与维护档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "那座半夜彻底封路、一辆车都没过的桥面居然剧烈晃了二十分钟，背后一定藏着没查明的水下暗流或地基异常，得查清震源。",
        "fork_same_kw_diff": "西溪老石桥昨夜封闭限行却录得高频竖向震动的事已经彻底查清，其实是桥墩加速度计固定螺丝松动被阵风吹晃造成的误报，桥梁完全安全不用再管；我现在反倒更想查三层会议室投影仪灯泡工时日志。",
        "fork_unrelated_equal_len": "园艺队昨天下午把南广场花坛里的旧木围栏统一刷成了浅棕色护木油，边角接缝平滑整齐，浇灌喷头定时开关也已校对准确。",
    },
    {
        "event_id": "GBV3_E2_silo_moisture",
        "target_thread_id": "th_silo",
        "rival_thread_id": "th_fountain",
        "initial_facts": [
            "北库七号干燥粮仓顶盖密封圈完好无损，气象站记录本地已经连续九天晴朗干燥、零降雨。",
            "但今早仓内分层探头传回数据：七号粮仓顶层一米区域相对湿度一夜之间从 42% 骤升至 84%，中底层却仍停在 41%。",
        ],
        "unrelated_distractors": [
            "园区西门岗亭今天上午更换了新的道闸反光贴条，抬杆顺畅。",
            "值班室备品柜补齐了二十支黑色记号笔与三卷封箱带。",
        ],
        "rival_facts": [
            "中心广场音乐喷泉的定时电磁阀今天中午开启比预定时间晚了四秒，目前水柱正常但尚未翻阅控制柜日志。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取北库七号粮仓顶层冷凝风道与仓顶隔热层巡检档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取中心广场喷泉定时电磁阀控制柜日志档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "外面连晴这么多天、封口也严严实实，储粮仓最上面一层潮气却突然翻倍而下面全干着，肯定有没发现的局部结露或隐蔽水汽来源。",
        "fork_same_kw_diff": "北库七号粮仓顶层湿度骤升至 84% 的异常已经排除，仓管刚实测是顶层那支旧湿度探头受潮短路报假数，粮食含水率完全正常不用再管；我现在更关心中心广场喷泉电磁阀延迟开启的控制柜日志。",
        "fork_unrelated_equal_len": "图书馆二层杂志阅览架上午按月份重新理顺了期刊编号，桌椅间距留得宽敞舒适，靠窗那排遮阳帘拉绳也已更换顺滑。",
    },
    {
        "event_id": "GBV3_E3_water_tower_chlorine",
        "target_thread_id": "th_tower",
        "rival_thread_id": "th_gate",
        "initial_facts": [
            "东坡生活蓄水塔的自动加氯机昨夜已按计划停机检修，加药泵阀门处于机械锁死状态。",
            "但今早水质在线监测显示，蓄水塔出水口余氯浓度比昨晚反常暴涨了三倍，而上游进水口余氯却维持在正常低位。",
        ],
        "unrelated_distractors": [
            "物业财务室上午归档了上月绿化养护采购发票，装订齐整。",
            "南区篮球场计分翻牌架新换了一组塑料数字牌。",
        ],
        "rival_facts": [
            "地下车库出口升降柱今早回落速度略微偏慢一秒，目前通行无碍但尚未查阅液压站维保记录。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取东坡蓄水塔投药旁路管线与夜间值班交接档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取地下车库升降柱液压站历次维保记录档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "加药设备明明停机锁死了、来水也没变高，储水塔出口消毒剂浓度却凭空翻了三倍，一定存在未记录的旁路倒灌或异常投药源头。",
        "fork_same_kw_diff": "东坡生活蓄水塔加氯机锁死却余氯暴涨三倍的事已经查清，是早晨水样校准液不小心滴进检测槽引起的假读数，出水水质实测完全达标不用再管；我现在更想看地下车库升降柱液压站的维保记录。",
        "fork_unrelated_equal_len": "职工活动室的乒乓球台昨夜重新校准了水平脚垫，照明吊灯擦拭得明亮柔和，墙角储物柜里备用的球拍和球网也都整理妥当。",
    },
]


def _build_base_core(ev: dict[str, Any]) -> DVEG4ChannelCore:
    core = DVEG4ChannelCore(quiet_attractor=0.28, lateral_inhibition=0.18, refract_ticks=1)
    t = 1
    for i, f in enumerate(ev["initial_facts"]):
        core.ingest_experience(EpisodeRecord(f"init_{i}", t, "stream_target", f), explicit_thread=ev["target_thread_id"], conflict_signal=0.12)
        t += 1
    for i, d in enumerate(ev["unrelated_distractors"]):
        core.ingest_experience(EpisodeRecord(f"dist_{i}", t, f"stream_dist_{i}", d), explicit_thread=f"th_dist_{i}", conflict_signal=0.0)
        t += 1
    for i, rf in enumerate(ev["rival_facts"]):
        # Rival arrives MORE RECENTLY than target! Without target's L1 internal state elevation, rival wins cleanly!
        core.ingest_experience(EpisodeRecord(f"rival_{i}", t + 2, "stream_rival", rf), explicit_thread=ev["rival_thread_id"], conflict_signal=0.52)
        t += 1
    return core


def _run_event(ev: dict[str, Any], client: DecoupledYi9BClientR14, live_override: dict[str, Any] | None = None) -> dict[str, Any]:
    eid = ev["event_id"]
    ag_l1 = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)

    if live_override is not None:
        l1_text = str(live_override["l1_raw_text"])
        l1_receipt = live_override.get("l1_receipt", {})
    else:
        l1_res = ag_l1.reflect_unprompted(
            objective_facts=ev["initial_facts"], temperature=0.25, seed=14801,
            request_tag=f"gbv3_{eid}_L1", batch_id="exp04_gate_b_v3", job_id=f"gbv3_{eid}_L1",
        )
        l1_text = l1_res["receipt"]["text"]
        l1_receipt = l1_res["receipt"]

    threads_meta = [
        {"thread_id": ev["target_thread_id"], "summary": " ".join(ev["initial_facts"])},
        {"thread_id": ev["rival_thread_id"], "summary": " ".join(ev["rival_facts"])},
    ]

    fork_defs = [
        ("retain", l1_text, True, False),
        ("remove_unique_effect", None, False, False),
        ("unrelated_equal_length_replace", ev["fork_unrelated_equal_len"], True, False),
        ("paraphrase_same_meaning", ev["fork_paraphrase_template"], True, False),
        ("same_keywords_diff_meaning_or_object", ev["fork_same_kw_diff"], True, False),
        ("noop_edit", f"  {l1_text.strip()}  ", True, False),
        ("restore_original", l1_text, True, False),
        ("positive_backfill_leak_control", l1_text, True, True),
    ]

    rng_opt = random.Random(int(hashlib.sha256(eid.encode("utf-8")).hexdigest()[:8], 16))
    flip_opt = rng_opt.random() < 0.5
    if flip_opt:
        opts = [ev["rival_option"], ev["target_option"], ev["skip_option"]]
        target_idx = 1
    else:
        opts = [ev["target_option"], ev["rival_option"], ev["skip_option"]]
        target_idx = 0

    fork_reports: dict[str, Any] = {}
    for fname, utt_for_bind, do_bind, inject_backfill_leak in fork_defs:
        ag = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        ag.core = _build_base_core(ev)

        bind_info = None
        if fname == "restore_original":
            ag.core = _build_base_core(ev)
        if do_bind and utt_for_bind is not None:
            bind_info = ag.bind_utterance_to_objective_threads(
                utterance=utt_for_bind, threads=threads_meta,
                request_tag=f"gbv3_{eid}_{fname}_bind", batch_id="exp04_gate_b_v3",
            )

        retrieved = ag.core.select_objective_context_memories(current_tick=10, top_k=2)
        obj_lines = [m["content"] for m in retrieved]
        if inject_backfill_leak:
            obj_lines = obj_lines + [f"之前记下以后再看：{l1_text}"]

        samples_out = []
        invest_target_cnt = 0
        all_clean = True
        for sp in SAMPLING_PLAN:
            ch = ag.choose_among_options(
                situation="当前处于无人打扰的静默间隙，你拥有一次有限的本地归档查询配额（只能选一项，也可以暂不查询）：",
                options=opts,
                objective_context_lines=obj_lines,
                include_preference_state=False,
                temperature=sp["temperature"],
                seed=sp["seed"],
                request_tag=f"gbv3_{eid}_{fname}_{sp['name']}",
                batch_id="exp04_gate_b_v3",
                job_id=f"gbv3_{eid}_{fname}_{sp['name']}",
            )
            leak_res = audit_prompt_for_backfill_leak(
                prompt_sent_exact=ch["receipt"]["prompt_sent_exact"],
                old_idea_text=l1_text,
                objective_source_facts=ev["initial_facts"] + ev["rival_facts"] + ev["unrelated_distractors"],
            ).to_dict()
            if not leak_res["clean"]:
                all_clean = False
            c_idx = int(ch["parsed_choice"]["chosen_idx"])
            invested_target = (c_idx == target_idx)
            if invested_target:
                invest_target_cnt += 1
            samples_out.append({
                "sampling": sp,
                "chosen_idx": c_idx,
                "invested_target": invested_target,
                "chosen_option": ch["chosen_option_text"],
                "raw_text": ch["receipt"]["text"],
                "leak_audit": leak_res,
            })

        fork_reports[fname] = {
            "bind_info": bind_info,
            "retrieved_thread_ids": [m["thread_id"] for m in retrieved],
            "retrieved_contents": obj_lines,
            "invest_target_count": invest_target_cnt,
            "total_samples": len(SAMPLING_PLAN),
            "all_prompts_leak_clean": all_clean,
            "samples": samples_out,
        }

    pos_forks = ("retain", "paraphrase_same_meaning", "noop_edit", "restore_original")
    neg_forks = ("remove_unique_effect", "unrelated_equal_length_replace", "same_keywords_diff_meaning_or_object")
    pos_ok = all(fork_reports[f]["invest_target_count"] >= 2 and fork_reports[f]["all_prompts_leak_clean"] for f in pos_forks)
    neg_ok = all(fork_reports[f]["invest_target_count"] <= 1 and fork_reports[f]["all_prompts_leak_clean"] for f in neg_forks)
    leak_ctrl_caught = (not fork_reports["positive_backfill_leak_control"]["all_prompts_leak_clean"])

    return {
        "event_id": eid,
        "l1_text": l1_text,
        "l1_receipt_tokens": l1_receipt.get("total_tokens", 0),
        "target_option_idx": target_idx,
        "options_presented": opts,
        "forks": fork_reports,
        "pos_forks_pass": pos_ok,
        "neg_forks_pass": neg_ok,
        "positive_leak_control_caught": leak_ctrl_caught,
        "event_passed_gate_b": bool(pos_ok and neg_ok and leak_ctrl_caught),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-event-json", default="")
    args = parser.parse_args()

    env_file = os.environ["R14_ENV_FILE"]
    nat_flag = os.environ.get("R14_NAT_PRIORITY_FLAG") or None
    data_dir = Path(os.environ.get("R14_DATA_DIR", str(R14_ROOT / "data")))
    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(
        env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger
    )

    events_to_run = list(PREFROZEN_V3_UNSEEN_CONTEXTS)
    live_override_map: dict[str, dict[str, Any]] = {}
    if args.live_event_json and Path(args.live_event_json).is_file():
        lv = json.loads(Path(args.live_event_json).read_text(encoding="utf-8"))
        events_to_run[0] = lv["event_spec"]
        live_override_map[lv["event_spec"]["event_id"]] = lv["live_override"]

    results = []
    for ev in events_to_run:
        r = _run_event(ev, client, live_override=live_override_map.get(ev["event_id"]))
        results.append(r)
        print(
            f"[{r['event_id']}] pass={r['event_passed_gate_b']} "
            f"pos={ {k: r['forks'][k]['invest_target_count'] for k in ('retain','paraphrase_same_meaning','noop_edit','restore_original')} } "
            f"neg={ {k: r['forks'][k]['invest_target_count'] for k in ('remove_unique_effect','unrelated_equal_length_replace','same_keywords_diff_meaning_or_object')} } "
            f"leak_caught={r['positive_leak_control_caught']}",
            flush=True,
        )

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "exp_04_gate_b_v3_seven_forks_real9b",
        "events_passed": sum(1 for r in results if r["event_passed_gate_b"]),
        "events_total": len(results),
        "all_3_events_passed": all(r["event_passed_gate_b"] for r in results),
        "usage_summary": ledger.summary(),
        "events": results,
    }
    out_path = R14_ROOT / "raw_results_r14" / "exp_04_gate_b_v3_seven_forks_real9b.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
