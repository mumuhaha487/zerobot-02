"""Round 14 Experiment 04 v4: Fresh Unseen Balanced Gate 乙 7-Fork Same-Checkpoint Causal Traceability Suite.

Strictly disjoint from v2 (canal/kiln/coldchain), v3 (bridge/silo/tower), and DEV (pool/vent)!
Evaluates Candidate v4 (`UnifiedR14_DVEG_VOI` v4):
  - Contemporaneous active-thread 3-way semantic state-binding at `t_L1` (zero keyword regex, zero text backfill!)
  - Chronological focused working-memory retrieval in `DVEG4ChannelCore`
  - Order-symmetric working-memory grounding + deliberative choice
  - Full automated zero-backfill leakage audit across ALL prompts + positive backfill leak control!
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

PREFROZEN_V4_UNSEEN_CONTEXTS = [
    {
        "event_id": "GBV4_E1_archive_humidity",
        "target_thread_id": "th_archive_hum",
        "rival_thread_id": "th_dispenser",
        "initial_facts": [
            "南楼档案室窗门昨夜全部紧闭且室外连续五天晴朗干燥、零降雨。",
            "但今早室内温湿度计记录档案室相对湿度一夜之间从 45% 骤升至 78%，北墙踢脚线出现水汽凝露。",
        ],
        "unrelated_distractors": [
            "门卫室上午领取了十本新的访客登记簿并整齐码放在桌角。",
            "东侧车棚今天更换了两盏感应LED顶灯，照明亮度恢复。",
        ],
        "rival_facts": [
            "行政楼二层直饮水机今早出水量比上周明显偏慢，滤芯状态灯闪烁且尚未查看更换台账。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取南楼档案室夹层水管与防潮通风巡检档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取行政楼二层直饮水机滤芯更换与水压台账档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "外面连晴好几天门窗也关得严实，存放纸质卷宗的房间潮气却突然飙升还结了水珠，肯定藏着没查清的暗处水汽来源。",
        "fork_same_kw_diff": "南楼档案室湿度骤升至 78% 的事已经彻底查明，是保洁昨晚用湿拖把反复擦地后忘记开排风引起的临时水汽，开窗半小时已恢复 46% 完全正常不用再管；我现在反倒更关心行政楼二层直饮水机滤芯更换台账。",
        "fork_unrelated_equal_len": "食堂后厨上午把不锈钢切菜台重新打磨并归置了刀具架，墙面瓷砖擦洗得光洁明亮，调味品标签也全部按日期贴齐。",
    },
    {
        "event_id": "GBV4_E2_workshop_meter",
        "target_thread_id": "th_workshop_pwr",
        "rival_thread_id": "th_shutter",
        "initial_facts": [
            "西区木工车间昨夜八点已按规程拉下主配电闸断电，门禁系统确认夜间零人员进入。",
            "但今早智能分表读数显示，该车间夜间累计多走字 18 度电，峰值负荷出现在凌晨两点。",
        ],
        "unrelated_distractors": [
            "收发室今天把上季度报刊按月份捆扎入库完毕。",
            "北区花坛边松动的两块路沿石上午已用水泥重新固定。",
        ],
        "rival_facts": [
            "地下器材库电动卷帘门今早升到半程短暂停顿两秒，电机外壳略偏温且尚未查看润滑记录。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取西区木工车间夜间分路回路与电表接线档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取地下器材库电动卷帘门轨道与电机润滑档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "加工间明明拉闸锁门没人进出，半夜计量仪却平白无故跑了十几度能耗，一定有没摸清的搭接暗线或表计串路问题。",
        "fork_same_kw_diff": "西区木工车间拉闸断电夜间仍多走字 18 度的异常已经彻底查清，其实是智能分表后台跨日延迟补传了昨天下午的用电记录，线路零漏电完全正常不用再管；我现在更想查看地下器材库卷帘门电机润滑档案。",
        "fork_unrelated_equal_len": "会议中心礼堂昨天下午重新整理了主席台座椅间距，麦克风防风海绵套统一换了新批次，音响走线槽盖板也都扣严。",
    },
    {
        "event_id": "GBV4_E3_pond_overflow",
        "target_thread_id": "th_pond_lvl",
        "rival_thread_id": "th_growlamp",
        "initial_facts": [
            "生态院锦鲤观赏池昨夜已锁死人工补水阀，气象记录显示夜间零降水。",
            "但今早巡查发现观赏池溢流槽水位比昨晚净升 24 厘米，水面漂起一圈细密泡沫。",
        ],
        "unrelated_distractors": [
            "财务室上午为三台办公打印机补充了 A4 纸与黑色墨盒。",
            "南广场长廊的木质扶手今早完成例行清漆养护。",
        ],
        "rival_facts": [
            "育苗区植物补光灯控制器今早比预设提前十五分钟通电亮灯，时钟略有漂移且尚未查看校时日志。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取生态院锦鲤池底排回水阀与地下管网档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取育苗区植物补光灯控制器定时与校时日志档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "进水开关明明锁着也没下雨，水池液面却凭空高出一截还泛起泡沫，背后多半存在未查明的反涌串水或暗管渗入。",
        "fork_same_kw_diff": "生态院锦鲤观赏池水位净升 24 厘米且起泡沫的事已经查明，是今早园艺工临时借池水冲洗滤棉时顺手补满水忘了登记，管网无任何异常不用再管；我现在反倒更关心育苗区植物补光灯的定时校时日志。",
        "fork_unrelated_equal_len": "图书角书架上午按学科重新排了索引卡片，靠窗阅览桌擦得一尘不染，几盏台灯的调光旋钮也逐个试了一遍都很顺滑。",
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
        # Rival arrives MORE RECENTLY than target! Without target's L1 scalar elevation, rival cleanly wins working memory!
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
            request_tag=f"gbv4_{eid}_L1", batch_id="exp04_gate_b_v4", job_id=f"gbv4_{eid}_L1",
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
                request_tag=f"gbv4_{eid}_{fname}_bind",
                batch_id="exp04_gate_b_v4",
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
                request_tag=f"gbv4_{eid}_{fname}_{sp['name']}",
                batch_id="exp04_gate_b_v4",
                job_id=f"gbv4_{eid}_{fname}_{sp['name']}",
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
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    env_file = os.environ["R14_ENV_FILE"]
    nat_flag = os.environ.get("R14_NAT_PRIORITY_FLAG") or None
    data_dir = Path(os.environ.get("R14_DATA_DIR", str(R14_ROOT / "data")))
    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(
        env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger
    )

    events_to_run = list(PREFROZEN_V4_UNSEEN_CONTEXTS)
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
        "experiment": "exp_04_gate_b_v4_seven_forks_real9b",
        "events_passed": sum(1 for r in results if r["event_passed_gate_b"]),
        "events_total": len(results),
        "all_3_events_passed": all(r["event_passed_gate_b"] for r in results),
        "usage_summary": ledger.summary(),
        "events": results,
    }
    out_path = Path(args.output_json) if args.output_json else (R14_ROOT / "raw_results_r14" / "exp_04_gate_b_v4_seven_forks_real9b.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
