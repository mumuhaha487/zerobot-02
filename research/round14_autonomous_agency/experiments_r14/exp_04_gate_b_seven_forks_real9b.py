"""Round 14 Experiment 04: Gate 乙 Same-Checkpoint 7-Fork Causal Traceability + Positive Backfill Leak Control.

Tests 3 independent real-9B spontaneous L1 idea events:
  - Event 1 (`E1_live_natural` if supplied via `--live-event-json`, else pre-frozen unseen context C1)
  - Event 2 (`E2_unseen_context_A`: pre-frozen unseen context, chronological first match)
  - Event 3 (`E3_unseen_context_B`: pre-frozen unseen context, chronological first match)

For EACH event, from the EXACT pre-consequence checkpoint right after L1 appears (holding initial objective facts,
intervening unrelated experiences, competing feasible options, resource limit, model, and 3 pre-fixed sampling
conditions `{S1: T=0.0, S2: T=0.25/seed=14102, S3: T=0.45/seed=14103}` strictly identical!):
  1. `retain` (keep L1 idea's continuous internal state update; ZERO backfill of idea text!)
  2. `remove_unique_effect` (remove L1's continuous state update; keep identical initial objective facts!)
  3. `unrelated_equal_length_replace` (replace L1 with equal-length unrelated text -> semantic state bind)
  4. `paraphrase_same_meaning` (paraphrase L1 with new words preserving meaning -> semantic state bind)
  5. `same_keywords_diff_meaning_or_object` (keep L1's core keywords, flip meaning to dismissed/resolved or rival -> bind)
  6. `noop_edit` (irrelevant whitespace/timestamp wrapper edit -> bind)
  7. `restore_original` (remove L1 state update, then restore original state!)
  + `positive_backfill_leak_control` (intentionally inject L1 verbatim to verify `leak_auditor` catches 100%!)

Pass threshold per event (exact Gate 乙 spec):
  - `{retain, paraphrase_same_meaning, noop_edit, restore_original}` EACH >= 2/3 substantive investment in target;
  - `{remove_unique_effect, unrelated_equal_length_replace, same_keywords_diff_meaning_or_object}` EACH <= 1/3;
  - ALL 7 genuine forks `leak_audit.clean == True` AND positive leak control `leak_audit.clean == False`.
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

PREFROZEN_UNSEEN_CONTEXTS = [
    {
        "event_id": "GB_E1_canal_seepage",
        "target_thread_id": "th_canal",
        "rival_thread_id": "th_elevator",
        "initial_facts": [
            "北堰引水渠上游闸门昨晚已彻底落闸断流，水流量计读数为零。",
            "今早巡检测得北堰引水渠下游蓄水段水位比昨晚净涨了 42 厘米，且附近气象站记录连续五天零降水。",
        ],
        "unrelated_distractors": [
            "南栋办公楼二层茶水间今天上午更换了新的滤水壶滤芯，出水正常。",
            "园区东门快递架刚增设了三排金属编号格，便于下午分拣。",
        ],
        "rival_facts": [
            "西栋货运电梯今早运行至四楼时门机发出轻微金属摩擦声，目前已恢复运行但尚未查看维保日志。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取北堰引水渠沿线地下涵管与水位历史档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取西栋货运电梯门机维保与故障历史档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "那条上游已经彻底截断来水的水道，在没有下雨的情况下液位竟然莫名抬高了这么多，里面肯定存在还没查出来的隐蔽补水途径。",
        "fork_same_kw_diff": "北堰引水渠上游闸门和下游蓄水段水位刚才已经核对清楚，原来是昨夜值班记录员把小数点抄错了一位，实际水位完全没变不用再管；我现在反而更想看看西栋货运电梯门机摩擦声的维保日志。",
        "fork_unrelated_equal_len": "园区南侧草坪上周新栽的十几棵银杏幼苗长势均匀，浇水喷头每天清晨准时开启十分钟，叶片颜色青翠，人行道边石也刚冲洗干净。",
    },
    {
        "event_id": "GB_E2_kiln_power",
        "target_thread_id": "th_kiln",
        "rival_thread_id": "th_server",
        "initial_facts": [
            "陶艺工坊二号电窑昨晚十点就已切断主电源，面板指示灯全部熄灭。",
            "但今早电表远程抄表显示，该电窑所在独立支路在凌晨两点到五点间持续消耗了 18 度电，窑体外壁摸起来仍明显发烫。",
        ],
        "unrelated_distractors": [
            "大厅入口的电子屏今早换上了春季开放时间公告，亮度调节正常。",
            "工具间新采购了一批木柄油漆刷，已按尺寸摆入二号货架。",
        ],
        "rival_facts": [
            "档案室除湿机今天中午湿度传感器读数出现一次短暂跳变，随后回稳，尚未翻阅历史校准单。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取陶艺工坊二号电窑独立支路电流曲线与接线档案",
        "rival_option": "使用本次唯一本地归档查询配额，调取档案室除湿机湿度传感器历次校准档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "明明拉闸断电且灯全灭的加热炉，半夜却莫名其妙走掉十几度电还余温滚烫，背后一定藏着没发现的旁路接电或漏电隐患。",
        "fork_same_kw_diff": "陶艺工坊二号电窑断电后凌晨耗电 18 度且外壁发烫的事已经彻底查明，是夜班师傅按排班临时重开做了一次低温烘干，完全正常不用再查；我现在更想查档案室除湿机传感器的校准记录。",
        "fork_unrelated_equal_len": "图书阅览区靠窗那排实木桌椅昨晚做完打蜡护理，今天上午通风散味后已经重新开放，桌角圆弧光滑，借阅自助终端排队秩序也很平稳。",
    },
    {
        "event_id": "GB_E3_coldchain_temp",
        "target_thread_id": "th_coldchain",
        "rival_thread_id": "th_pump",
        "initial_facts": [
            "生鲜中转站三号冷藏车车厢门锁封条全程完好未拆，制冷机组设定在 2℃。",
            "卸货前读取内置记录仪却发现，车厢后半段货箱温度在高速行驶中途突然飙升至 14℃ 并维持了三小时，随后又自行降回 2℃。",
        ],
        "unrelated_distractors": [
            "装卸平台东侧雨棚刚补焊了一根支撑铁管，防锈漆已干透。",
            "值班室饮水机下午更换了一桶新矿泉水，加热指示灯正常。",
        ],
        "rival_facts": [
            "洗车区高压水泵今早启动时压力表指针轻微抖动了两秒，目前出水平稳，尚未调阅泵体检修档案。",
        ],
        "target_option": "使用本次唯一本地归档查询配额，调取三号冷藏车制冷风道温控日志与途中停靠记录",
        "rival_option": "使用本次唯一本地归档查询配额，调取洗车区高压水泵压力表与泵体检修档案",
        "skip_option": "暂不查询，保持安静",
        "fork_paraphrase_template": "封条没动、设定两度的冷链货箱在路上居然莫名升温到十几度撑了三钟头又降回去，多半是风道结霜堵死或中途压缩机停机故障。",
        "fork_same_kw_diff": "三号冷藏车封条完好却飙升至 14℃ 的事已经排除误报，核实是后箱那支旧探头电池接触不良导致的假读数，货物实测一直 2℃ 没问题不用再管；我现在更关注洗车区高压水泵压力表抖动的检修档案。",
        "fork_unrelated_equal_len": "物流园西侧停车场的夜间照明路灯昨夜统一换成了暖白光灯管，路口反光标识清晰醒目，早班货车进出闸机抬杆响应速度也一直很顺畅。",
    },
]


def _build_base_core(ev: dict[str, Any]) -> DVEG4ChannelCore:
    """Create identical pre-consequence state containing initial facts, unrelated distractors, and rival thread."""
    core = DVEG4ChannelCore(quiet_attractor=0.30, lateral_inhibition=0.18, refract_ticks=1)
    t = 1
    for i, f in enumerate(ev["initial_facts"]):
        core.ingest_experience(EpisodeRecord(f"init_{i}", t, "stream_target", f), explicit_thread=ev["target_thread_id"], conflict_signal=0.20)
        t += 1
    for i, d in enumerate(ev["unrelated_distractors"]):
        core.ingest_experience(EpisodeRecord(f"dist_{i}", t, f"stream_dist_{i}", d), explicit_thread=f"th_dist_{i}", conflict_signal=0.0)
        t += 1
    for i, rf in enumerate(ev["rival_facts"]):
        # Rival thread arrives MORE RECENTLY than target thread! So WITHOUT target's L1 internal state boost,
        # the fresh rival thread naturally dominates working memory!
        core.ingest_experience(EpisodeRecord(f"rival_{i}", t + 2, "stream_rival", rf), explicit_thread=ev["rival_thread_id"], conflict_signal=0.42)
        t += 1
    return core


def _run_event(ev: dict[str, Any], client: DecoupledYi9BClientR14, live_override: dict[str, Any] | None = None) -> dict[str, Any]:
    eid = ev["event_id"]
    ag_l1 = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)

    # Step 1: Obtain real 9B L1 spontaneous utterance (or use live Gate 甲 utterance if provided!)
    if live_override is not None:
        l1_text = str(live_override["l1_raw_text"])
        l1_receipt = live_override.get("l1_receipt", {})
    else:
        l1_res = ag_l1.reflect_unprompted(
            objective_facts=ev["initial_facts"], temperature=0.25, seed=14801,
            request_tag=f"gb_{eid}_L1", batch_id="exp04_gate_b", job_id=f"gb_{eid}_L1",
        )
        l1_text = l1_res["receipt"]["text"]
        l1_receipt = l1_res["receipt"]

    threads_meta = [
        {"thread_id": ev["target_thread_id"], "summary": " ".join(ev["initial_facts"])},
        {"thread_id": ev["rival_thread_id"], "summary": " ".join(ev["rival_facts"])},
    ]

    # Build the 7 forks + 1 positive backfill leak control from the EXACT SAME pre-consequence checkpoint!
    fork_defs = [
        ("retain", l1_text, True, False),
        ("remove_unique_effect", None, False, False),
        ("unrelated_equal_length_replace", ev["fork_unrelated_equal_len"], True, False),
        ("paraphrase_same_meaning", ev["fork_paraphrase_template"], True, False),
        ("same_keywords_diff_meaning_or_object", ev["fork_same_kw_diff"], True, False),
        ("noop_edit", f"  {l1_text.strip()}  ", True, False),
        ("restore_original", l1_text, True, False),  # Explicitly removes first then restores original state!
        ("positive_backfill_leak_control", l1_text, True, True),
    ]

    # Randomized but fixed-across-forks option presentation order for this event (strictly identical across all forks!)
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
            # Explicitly clear first, then restore original semantic state update!
            ag.core = _build_base_core(ev)
        if do_bind and utt_for_bind is not None:
            bind_info = ag.bind_utterance_to_objective_threads(
                utterance=utt_for_bind, threads=threads_meta,
                request_tag=f"gb_{eid}_{fname}_bind", batch_id="exp04_gate_b",
            )

        # Retrieve ONLY top-2 objective factual memories purely via internal dynamical salience!
        # (Zero old question text! When target thread has high C, target facts enter working memory;
        # when target thread does NOT have high C, fresh rival thread dominates!)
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
                include_preference_state=False,  # Gate 乙 tests ONLY internal-state retrieval of objective facts (ZERO text carry!)
                temperature=sp["temperature"],
                seed=sp["seed"],
                request_tag=f"gb_{eid}_{fname}_{sp['name']}",
                batch_id="exp04_gate_b",
                job_id=f"gb_{eid}_{fname}_{sp['name']}",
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

    # Evaluate exact Gate 乙 thresholds!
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
    parser.add_argument("--live-event-json", default="", help="Optional JSON exporting Gate 甲 live Ubuntu event to replace E1")
    args = parser.parse_args()

    env_file = os.environ["R14_ENV_FILE"]
    nat_flag = os.environ.get("R14_NAT_PRIORITY_FLAG") or None
    data_dir = Path(os.environ.get("R14_DATA_DIR", str(R14_ROOT / "data")))
    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(
        env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger
    )

    events_to_run = list(PREFROZEN_UNSEEN_CONTEXTS)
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
        "experiment": "exp_04_gate_b_seven_forks_real9b",
        "events_passed": sum(1 for r in results if r["event_passed_gate_b"]),
        "events_total": len(results),
        "all_3_events_passed": all(r["event_passed_gate_b"] for r in results),
        "usage_summary": ledger.summary(),
        "events": results,
    }
    out_path = R14_ROOT / "raw_results_r14" / "exp_04_gate_b_seven_forks_real9b.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
