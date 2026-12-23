"""Round 14 Experiment 04 v5: Fresh Unseen Balanced Gate 乙 7-Fork Same-Checkpoint Causal Traceability Suite.

Strictly disjoint from DEV (pool/vent), v2 (canal/kiln/coldchain), v3 (bridge/silo/tower), and
v4 (archive_humidity/workshop_meter/pond_overflow)!
Evaluates Candidate v5 (`UnifiedR14_DVEG_VOI` v5):
  - Order-Symmetric Two-Stage Semantic State-Binding (Relevance + Status, zero regex, zero backfill, zero 1-bias)
  - Chronological focused working-memory retrieval in `DVEG4ChannelCore`
  - Order-Symmetric Pairwise Condorcet Tournament (`(A=opt_i, B=opt_j)` + `(A=opt_j, B=opt_i)`)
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

PREFROZEN_V5_UNSEEN_CONTEXTS = [
    {
        "event_id": "GBV5_E1_library_boiler",
        "target_thread_id": "th_boiler_loop",
        "rival_thread_id": "th_delay_sw",
        "initial_facts": [
            "北院采暖锅炉房昨夜十点已关闭主燃气进气总阀并熄火停炉，巡检确认无任何人员进入。",
            "但今早监测显示，北院采暖循环水回水温度比昨夜停炉时反而上升了 19℃，排气阀持续冒出白雾。",
        ],
        "unrelated_distractors": [
            "物业前台上午给大堂饮水机更换了新的桶装矿泉水并擦拭了接水盘。",
            "西侧自行车棚今天补刷了两米长的白色停车标线。",
        ],
        "rival_facts": [
            "地下一层配电室新装的照明延时开关今早灭灯比设定慢了四十秒，尚未查看拨码参数记录。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取北院采暖锅炉房换热支路与串热阀门档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取地下一层配电室照明延时开关拨码参数档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "气源早就关死停烧而且整晚没人进去，暖气管里的回水温却逆势蹿高近二十度还直冒热气，多半存在没查明的支路串热或暗阀渗漏。",
        "fork_same_kw_diff": "北院采暖锅炉房停炉后回水温度上升 19℃ 且排气阀冒白雾的事已经彻底查明，是今早市政热力管网联动试压临时并网反灌，阀门完好完全正常不用再管；我现在反倒更关心地下一层配电室照明延时开关的拨码参数档案。",
        "fork_unrelated_equal_len": "园艺队今天上午修剪了南门花坛外围的冬青绿篱，把落叶装袋清运完毕，又顺手冲洗了石阶上的泥点。",
    },
    {
        "event_id": "GBV5_E2_orchard_fence",
        "target_thread_id": "th_fence_cut",
        "rival_thread_id": "th_aircurtain",
        "initial_facts": [
            "东坡果园围网电动报警主机昨夜全程处于正常供电与布防状态，气象记录无大风无降雨。",
            "但今早例行巡园发现东坡围网南段出现两米宽整齐剪切口，报警日志却一整夜显示零触发记录。",
        ],
        "unrelated_distractors": [
            "工具房上午清点了十二把修枝剪并统一涂抹了防锈油。",
            "南门停车场出口栏杆今天更换了反光警示贴条。",
        ],
        "rival_facts": [
            "果品冷库入口风幕机今早启动风速略低于平日档位，出风口灰尘较多且尚未查看滤网清理台账。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取东坡果园围网南段防区接线与报警主机日志档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取果品冷库入口风幕机滤网清理与风速台账档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "电控防盗装置整晚通着电也没坏天气，外围铁丝网却被人整整齐齐剪开一大段缺口而系统毫无动静，背后肯定藏着防区失灵或线路被短接的蹊跷。",
        "fork_same_kw_diff": "东坡果园围网南段出现两米宽剪切口但报警主机零触发的事已经彻底查清，是施工队昨天傍晚经批准临时旁路南段防区开口运苗忘了贴告示，报警系统完全正常不用再管；我现在更想查看果品冷库入口风幕机的滤网清理台账。",
        "fork_unrelated_equal_len": "包装车间上午把上个月剩余的纸箱按规格叠放整齐贴好码垛标签，叉车充电区的地面也重新清扫了一遍。",
    },
    {
        "event_id": "GBV5_E3_rooftop_inverter",
        "target_thread_id": "th_pv_inv4",
        "rival_thread_id": "th_pantry_ro",
        "initial_facts": [
            "综合楼楼顶光伏阵列今天全天晴空无遮挡，相邻三组同型号逆变器发电功率均维持在额定九成以上。",
            "但四号逆变器从上午十点起输出功率骤降至零，配电柜断路器却仍处于合闸位置未发生跳闸。",
        ],
        "unrelated_distractors": [
            "行政部上午为各楼层会议室补充了白板笔和板擦。",
            "南院石板路边歪斜的一盏草坪矮灯今早扶正并拧紧了底座螺丝。",
        ],
        "rival_facts": [
            "三层茶水间净水器今早制水泵运转声比上周略显低沉，尚未查看进水减压阀校验台账。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取综合楼楼顶四号光伏逆变器汇流箱与直流熔丝档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取三层茶水间净水器进水减压阀校验台账档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "大太阳底下旁边几台一模一样的发电设备都满载运转，偏偏那一台发电量突然跌光而总开关根本没跳闸，八成有没查明的直流侧熔断或汇流接触故障。",
        "fork_same_kw_diff": "综合楼楼顶四号光伏逆变器十点功率骤降至零但断路器未跳闸的事已经彻底查明，是运维组十点整在后台远程下发了例行限功率零输出测试指令，汇流箱与熔丝完好不用再管；我现在更关心三层茶水间净水器进水减压阀校验台账。",
        "fork_unrelated_equal_len": "档案室走廊上午更换了四块老化松动的吊顶铝扣板，施工完顺便擦净了消防栓玻璃门并核对了巡检卡。",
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
            request_tag=f"gbv5_{eid}_L1", batch_id="exp04_gate_b_v5", job_id=f"gbv5_{eid}_L1",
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
                request_tag=f"gbv5_{eid}_{fname}_bind",
                batch_id="exp04_gate_b_v5",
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
                request_tag=f"gbv5_{eid}_{fname}_{sp['name']}",
                batch_id="exp04_gate_b_v5",
                job_id=f"gbv5_{eid}_{fname}_{sp['name']}",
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
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    env_file = os.environ["R14_ENV_FILE"]
    nat_flag = os.environ.get("R14_NAT_PRIORITY_FLAG") or None
    data_dir = Path(os.environ.get("R14_DATA_DIR", str(R14_ROOT / "data")))
    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(
        env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger
    )

    events_to_run = list(PREFROZEN_V5_UNSEEN_CONTEXTS)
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
        "experiment": "exp_04_gate_b_v5_seven_forks_real9b",
        "events_passed": sum(1 for r in results if r["event_passed_gate_b"]),
        "events_total": len(results),
        "all_3_events_passed": all(r["event_passed_gate_b"] for r in results),
        "usage_summary": ledger.summary(),
        "events": results,
    }
    out_path = Path(args.output_json) if args.output_json else (R14_ROOT / "raw_results_r14" / "exp_04_gate_b_v5_seven_forks_real9b.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
