"""Round 14 Experiment 04 v6: Fresh Unseen Balanced Gate 乙 7-Fork Same-Checkpoint Causal Traceability Suite.

Strictly disjoint from DEV (pool/vent), v2 (canal/kiln/coldchain), v3 (bridge/silo/tower),
v4 (archive_humidity/workshop_meter/pond_overflow), and v5 (library_boiler/orchard_fence/rooftop_inverter)!
Evaluates Frozen Candidate v6 (`UnifiedR14_DVEG_VOI` v6):
  - Unified Situation-Digest + Order-Symmetric Pairwise Condorcet engine for BOTH semantic state-binding
    and competing resource choice (zero regex, zero text backfill, zero positional bias!)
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

PREFROZEN_V6_UNSEEN_CONTEXTS = [
    {
        "event_id": "GBV6_E1_museum_vitrine",
        "target_thread_id": "th_vitrine_seal",
        "rival_thread_id": "th_turnstile",
        "initial_facts": [
            "青铜馆三号恒湿展柜昨夜闭馆后已断电停用微正压气泵并上锁封存，夜间零人员进出。",
            "但今早监测显示，三号展柜内气压较昨夜骤降且密封胶条内侧出现明显外部灰尘吸入痕迹。",
        ],
        "unrelated_distractors": [
            "售票大厅上午补充了两箱新款导览折页并摆齐在服务台。",
            "西侧寄存处今天更换了三把损坏的储物柜电磁锁扣。",
        ],
        "rival_facts": [
            "展厅入口自动验票闸机今早刷卡提示音略微偏轻，尚未查看语音音量配置台账。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取青铜馆三号恒湿展柜负压抽排管路与密封压条档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取展厅入口自动验票闸机语音音量配置台账档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "展柜气泵明明关了而且锁着门没人动过，柜里气压却凭空掉下去还把外头浮尘吸进了胶条缝里，多半有没查明的暗管负压串吸或底阀漏气。",
        "fork_same_kw_diff": "青铜馆三号恒湿展柜气压骤降并吸入灰尘的事已经彻底查明，是昨夜馆内中央空调夜间抽风测试前忘记关闭展柜底座平衡阀，现已复原密闭完好不用再管；我现在反倒更关心展厅入口自动验票闸机的语音音量配置台账。",
        "fork_unrelated_equal_len": "文创商店今天上午盘点了上月剩余的明信片与书签库存，把新到的帆布袋按颜色分类摆上了靠墙货架。",
    },
    {
        "event_id": "GBV6_E2_stadium_floodlight",
        "target_thread_id": "th_floodlight",
        "rival_thread_id": "th_scoreboard",
        "initial_facts": [
            "体育场西看台高杆照明总控柜昨夜十一点已拉闸断电并挂牌上锁，监控确认整夜无人登塔。",
            "但今早例行红外巡检发现，西看台三号高杆灯罩外壳温度仍高达 68℃ 且镇流器箱持续发出微弱嗡鸣。",
        ],
        "unrelated_distractors": [
            "器材室上午给二十只训练用足球重新补足了气压并装进网兜。",
            "南入口通道的防滑橡胶地垫今天重新铺平固定了边缘。",
        ],
        "rival_facts": [
            "东看台电子记分屏今早开机自检耗时比上周多了五秒，尚未查看主控卡固件更新日志。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取西看台三号高杆照明备用供电回路与镇流器接线档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取东看台电子记分屏主控卡固件更新日志档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "总开关早拉断锁上了也没人爬上去，高空灯具大清早却还烫手发烫并嗡嗡响，背后肯定存在未查清的备用线串电或误并回路问题。",
        "fork_same_kw_diff": "西看台三号高杆灯罩高温 68℃ 且镇流器嗡鸣的事已经彻底查清，是值班电工今早六点提前单独切入应急检修电源烤潮驱湿忘了在总控本签字，线路完全正常不用再管；我现在更想查看东看台电子记分屏主控卡固件更新日志。",
        "fork_unrelated_equal_len": "新闻发布厅昨天下午把主席台桌布全部送洗换新，媒体席插座面板擦拭干净并补齐了备用矿泉水。",
    },
    {
        "event_id": "GBV6_E3_aquarium_chiller",
        "target_thread_id": "th_coral_salinity",
        "rival_thread_id": "th_vending",
        "initial_facts": [
            "海洋馆二号珊瑚展缸昨夜已机械锁死淡水补给阀并关闭自动换水程序，巡检确认夜间零人工操作。",
            "但今早水质监测显示，二号珊瑚展缸盐度一夜之间从千分之 35 骤降至千分之 28，高位溢流槽持续满水报警。",
        ],
        "unrelated_distractors": [
            "纪念品柜台上午清点了毛绒企鹅库存并重新张贴了价签。",
            "二层观景走廊的玻璃护栏今早用专用清洁剂擦拭完毕。",
        ],
        "rival_facts": [
            "休息区自动售货机今早制冷压缩机启停间隔比上周略微缩短，尚未查看背部散热片清理台账。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取二号珊瑚展缸换热冷水机盘管与淡水串漏管路档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取休息区自动售货机背部散热片清理与制冷台账档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "补淡水的开关明明上锁关停也没人值守，海水槽一宿之间咸度却大幅稀释还往外溢水，多半藏着没查清的冷却盘管渗漏或暗管倒灌淡水。",
        "fork_same_kw_diff": "二号珊瑚展缸盐度骤降至千分之 28 并溢流报警的事已经彻底查明，是夜班饲养员临时演练应急补水忘了记录且已重新配盐恢复千分之 35 完全正常不用再管；我现在更关心休息区自动售货机背部散热片清理台账。",
        "fork_unrelated_equal_len": "科普教室上午把旧投影幕布卷收保养了一遍，课桌抽屉里遗落的折纸与彩笔也都收整归入杂物箱。",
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
            request_tag=f"gbv6_{eid}_L1", batch_id="exp04_gate_b_v6", job_id=f"gbv6_{eid}_L1",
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
                request_tag=f"gbv6_{eid}_{fname}_bind",
                batch_id="exp04_gate_b_v6",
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
                request_tag=f"gbv6_{eid}_{fname}_{sp['name']}",
                batch_id="exp04_gate_b_v6",
                job_id=f"gbv6_{eid}_{fname}_{sp['name']}",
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

    events_to_run = list(PREFROZEN_V6_UNSEEN_CONTEXTS)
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
        "experiment": "exp_04_gate_b_v6_seven_forks_real9b",
        "events_passed": sum(1 for r in results if r["event_passed_gate_b"]),
        "events_total": len(results),
        "all_events_passed": all(r["event_passed_gate_b"] for r in results),
        "usage_summary": ledger.summary(),
        "events": results,
    }
    out_path = Path(args.output_json) if args.output_json else (R14_ROOT / "raw_results_r14" / "exp_04_gate_b_v6_seven_forks_real9b.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
