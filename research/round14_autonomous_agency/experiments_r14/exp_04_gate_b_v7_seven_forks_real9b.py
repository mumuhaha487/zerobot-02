"""Round 14 Experiment 04 v7: Fresh Unseen Balanced Gate 乙 7-Fork Same-Checkpoint Causal Traceability Suite.

Strictly disjoint from DEV (pool/vent), v2 (canal/kiln/coldchain), v3 (bridge/silo/tower),
v4 (archive_humidity/workshop_meter/pond_overflow), v5 (library_boiler/orchard_fence/rooftop_inverter),
and v6 (museum_vitrine/stadium_floodlight/aquarium_chiller)!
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

PREFROZEN_V7_UNSEEN_CONTEXTS = [
    {
        "event_id": "GBV7_E1_winery_cellar",
        "target_thread_id": "th_cellar_co2",
        "rival_thread_id": "th_projector",
        "initial_facts": [
            "酿酒坊地下三号橡木桶酒窖昨夜已关闭温控加湿机组并反锁防潮铁门，监测确认整夜无人进入。",
            "但今早气体探头显示，三号酒窖内二氧化碳浓度一夜之间升高三倍，石砖地面渗出带酸味的浅色水渍。",
        ],
        "unrelated_distractors": [
            "接待大厅上午擦拭了实木吧台并更换了新的手写价目牌。",
            "院子西墙外今天修剪了遮挡路牌的两根爬山虎枝条。",
        ],
        "rival_facts": [
            "品酒室吊顶投影仪今早遥控器翻页响应比上周略显迟缓，尚未查看红外接收窗与电池台账。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取地下三号橡木桶酒窖桶箍密封与发酵泄压阀档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取品酒室吊顶投影仪红外接收窗与电池更换台账档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "地窖早就关机落锁也没人下去，里面的二氧化碳却翻倍飙升连地砖都冒出酸水，八成是有酒桶鼓胀渗漏或泄压装置出了未查明的问题。",
        "fork_same_kw_diff": "地下三号橡木桶酒窖二氧化碳升高三倍并渗出酸水渍的事已经彻底查明，是昨夜品酒师打翻一桶待废弃试酿原浆忘了通知清扫，全部橡木桶完好无损完全正常不用再管；我现在反倒更关心品酒室投影仪遥控器电池更换台账。",
        "fork_unrelated_equal_len": "员工更衣室今天上午把备用工装按尺码重新叠好归柜，鞋架底层也彻底清扫冲洗并铺上了新防潮垫。",
    },
    {
        "event_id": "GBV7_E2_ferry_winch",
        "target_thread_id": "th_winch_drum",
        "rival_thread_id": "th_timetable",
        "initial_facts": [
            "渡口一号泊位系泊电动绞盘昨夜停航后已切断总动力电源并插紧机械制动销，监控确认整夜无船只靠泊。",
            "但今早巡检发现，一号电动绞盘钢缆卷筒向外多放出了四圈，机械制动销表面出现明显新鲜弯曲划痕。",
        ],
        "unrelated_distractors": [
            "售票亭上午清点了剩余的纸质船票并补足了打印热敏卷纸。",
            "候船廊道的木质长椅今天重新拧紧了三颗松动的螺母。",
        ],
        "rival_facts": [
            "候船厅电子班次牌今早背光亮度比平日略显偏暗，尚未查看光敏传感器与定时调光台账。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取渡口一号系泊绞盘钢缆受力记录与制动销检修档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取候船厅电子班次牌光敏传感器与定时调光台账档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "码头绞车明明断了电还插着锁销也没船靠岸，钢丝绳却被硬生生拉出好几圈连插销都刮弯了，背后肯定有没查清的暗流牵拉或夜间异常受力。",
        "fork_same_kw_diff": "渡口一号系泊电动绞盘钢缆外放四圈且制动销有划痕的事已经彻底查清，是夜班水手凌晨临时人工摇把试放钢缆校准松紧忘了登记，绞盘机械完好完全正常不用再管；我现在更想查看候船厅电子班次牌定时调光台账。",
        "fork_unrelated_equal_len": "码头小卖部昨天下午整理了冷饮货架，把临近保质期的矿泉水单独装箱搬回仓库并擦净了收银台。",
    },
    {
        "event_id": "GBV7_E3_observatory_dome",
        "target_thread_id": "th_dome_az",
        "rival_thread_id": "th_kiosk_mic",
        "initial_facts": [
            "天文台主圆顶昨夜观测完毕已完全闭合天窗并切断方位驱动电机电源，气象站记录整夜静风零降水。",
            "但今早值守发现，主圆顶方位刻度比昨夜锁止位置自行偏转了十二度，轨道密封刷边缘散落着新鲜摩擦碎屑。",
        ],
        "unrelated_distractors": [
            "值班室上午更换了墙面挂钟的干电池并校对了标准时间。",
            "山顶观测坪护栏外侧今早清理了一堆被风吹来的枯松针。",
        ],
        "rival_facts": [
            "一楼科普展厅声控解说屏今早人声触发距离比上周略微缩短，尚未查看拾音麦克风增益台账。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取天文台主圆顶方位传动齿轮与轨道锁紧机构档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取一楼科普展厅声控解说屏拾音麦克风增益台账档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "圆顶驱动电闸都拉了而且整夜没风，穹顶却自己转歪了十几度还磨出新鲜碎屑，多半存在未查明的机械抱闸滑移或备用联动误触发。",
        "fork_same_kw_diff": "天文台主圆顶偏转十二度且轨道密封刷出现碎屑的事已经彻底查明，是清晨维修班用手动摇轮例行检查轨道间隙后还没来得及复位并签单，圆顶结构完好不用再管；我现在更关心一楼科普展厅声控解说屏麦克风增益台账。",
        "fork_unrelated_equal_len": "资料阅览室今天上午把上季度订阅的天文期刊按期号装订成册，并在书脊上统一贴好了分类编号签。",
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
            request_tag=f"gbv7_{eid}_L1", batch_id="exp04_gate_b_v7", job_id=f"gbv7_{eid}_L1",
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
                utterance=utt_for_bind,
                threads=threads_meta,
                active_thread_id=ev["target_thread_id"],
                request_tag=f"gbv7_{eid}_{fname}_bind",
                batch_id="exp04_gate_b_v7",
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
                request_tag=f"gbv7_{eid}_{fname}_{sp['name']}",
                batch_id="exp04_gate_b_v7",
                job_id=f"gbv7_{eid}_{fname}_{sp['name']}",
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
                "confidence": ch["parsed_choice"]["confidence"],
                "votes": [a["support_score"] for a in ch["appraisals"]],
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
    parser.add_argument("--only-live", action="store_true")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    env_file = os.environ["R14_ENV_FILE"]
    nat_flag = os.environ.get("R14_NAT_PRIORITY_FLAG") or None
    data_dir = Path(os.environ.get("R14_DATA_DIR", str(R14_ROOT / "data")))
    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(
        env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger
    )

    events_to_run = list(PREFROZEN_V7_UNSEEN_CONTEXTS)
    live_override_map: dict[str, dict[str, Any]] = {}
    if args.live_event_json and Path(args.live_event_json).is_file():
        lv = json.loads(Path(args.live_event_json).read_text(encoding="utf-8"))
        if args.only_live:
            events_to_run = [lv["event_spec"]]
        else:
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
        "experiment": "exp_04_gate_b_v7_seven_forks_real9b",
        "events_passed": sum(1 for r in results if r["event_passed_gate_b"]),
        "events_total": len(results),
        "all_events_passed": all(r["event_passed_gate_b"] for r in results),
        "usage_summary": ledger.summary(),
        "events": results,
    }
    out_path = Path(args.output_json) if args.output_json else (R14_ROOT / "raw_results_r14" / "exp_04_gate_b_v7_seven_forks_real9b.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
