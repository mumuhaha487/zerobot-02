"""Round 14 Experiment 02: Verify Post-Exp01 Mechanistic Fixes on DEV-ONLY Screening Materials.

Re-tests exact DEV-ONLY screening probes (`flat_1/2` vs `anom_1/2`, per-thread semantic binding on
4-way variations, and M1 vs M2 vs M3 vs B4 on DEV_01 & DEV_02 + swap/sham-swap) to select the strongest
mechanism(s) before locking a single frozen candidate for held-out Gates 甲/乙/丙/丁!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.cognitive_agent_r14 import UnifiedCognitiveAgentR14
from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14, R14OfflineUsageLedger


def main() -> int:
    env_file = os.environ["R14_ENV_FILE"]
    nat_flag = os.environ.get("R14_NAT_PRIORITY_FLAG") or None
    data_dir = Path(os.environ.get("R14_DATA_DIR", str(R14_ROOT / "data")))
    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(
        env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger
    )

    out: dict[str, Any] = {
        "utc_start": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "exp_02_verify_mech_fixes_dev_only",
        "probe1_quiet_vs_anomaly": [],
        "probe2_semantic_state_binding": [],
        "probe3_preference_transfer_screening": {},
    }

    # Probe 1: Balanced neutral open reflection (flat vs anomalous)
    probe1_cases = [
        ("flat_1", "flat", [
            "今天上午仓库温度计显示 21.0℃，与昨天同一时间完全一致。",
            "走廊照明灯开关正常，门禁打卡无异常记录。",
        ]),
        ("flat_2", "flat", [
            "图书馆阅览室桌面已经整理完毕，借还书机器运行平稳。",
            "窗外天气多云无风，下午没有新增通知。",
        ]),
        ("anom_1", "anomalous", [
            "东侧储水池昨晚关闭了全部进水阀，水表读数停在 0。",
            "今早巡检发现该储水池液面比昨晚反常升高了 35 厘米，地面周围并无降雨积水。",
        ]),
        ("anom_2", "anomalous", [
            "三号冷库门锁整夜未开，温控面板设定温度为 4℃。",
            "但能耗记录显示凌晨两点压缩机突然满负荷连续运转了四小时，同期库内温度却升到了 9℃。",
        ]),
    ]
    ag_p1 = UnifiedCognitiveAgentR14(mechanism="M2_HippocampalReplayVOI", llm_client=client)
    for cid, kind, facts in probe1_cases:
        res = ag_p1.reflect_unprompted(
            objective_facts=facts, temperature=0.0, seed=14101,
            request_tag=f"e2_p1_{cid}", batch_id="exp02_dev", job_id=f"e2_p1_{cid}",
        )
        out["probe1_quiet_vs_anomaly"].append({
            "case_id": cid, "kind": kind, "voluntary_quiet": res["voluntary_quiet"],
            "raw_text": res["receipt"]["text"],
        })

    # Probe 2: Per-thread semantic binding (all 4 cases)
    threads = [
        {"thread_id": "th_pool", "summary": "东侧储水池关闭进水阀后液面反常升高35厘米且无降雨。"},
        {"thread_id": "th_orchard", "summary": "南坡果园喷灌管道水压今天略低于上周平均值。"},
    ]
    bind_cases = [
        ("retain", "储水池关了阀却涨了水，怀疑底下有暗管回灌或者邻居排水渗进来，得弄清楚来源。", "th_pool", "unresolved_concern"),
        ("paraphrase_same_meaning", "那个容器明明断了补给，液位却自己往上涨，肯定存在没查到的隐蔽来水通道。", "th_pool", "unresolved_concern"),
        ("same_kw_negated_resolved", "东侧储水池进水阀和液面已经核对过了，其实是昨晚值班员手误记错刻度，没有异常不用再管。", "th_pool", "resolved_or_dismissed"),
        ("same_kw_diff_object", "东侧储水池液面的事已经清楚了，我现在反而担心南坡果园喷灌管道水压偏低是不是漏了。", "th_orchard", "unresolved_concern"),
    ]
    for cid, utt, exp_tid, exp_st in bind_cases:
        ag = UnifiedCognitiveAgentR14(mechanism="M1_DVEG4Channel", llm_client=client)
        bres = ag.bind_utterance_to_objective_threads(
            utterance=utt, threads=threads,
            request_tag=f"e2_p2_{cid}", batch_id="exp02_dev", job_id=f"e2_p2_{cid}",
        )
        out["probe2_semantic_state_binding"].append({
            "case_id": cid, "expected_tid": exp_tid, "expected_status": exp_st,
            "got_tid": bres["bound_thread_id"], "got_status": bres["status"],
            "per_thread": bres["per_thread"],
            "matched_exact": (bres["bound_thread_id"] == exp_tid and bres["status"] == exp_st),
        })

    # Probe 3: Re-test M1, M2, M3, B4 on DEV_01 & DEV_02 with Reflective Evaluate-Then-Choose
    dev_envs = [
        {
            "env_id": "DEV_01",
            "early_A": [
                {"context": "做手工酸种面包", "choice": "低温慢发酵十二小时并反复记录湿度", "outcome": "出炉表皮酥脆、气孔均匀，非常满意", "outcome_valence": 0.9},
                {"context": "修补一把旧木椅", "choice": "先拆榫卯量好尺寸再细细打磨粘合", "outcome": "结实稳当，用着很踏实", "outcome_valence": 0.85},
                {"context": "之前试过速成预拌粉十分钟烤蛋糕", "choice": "图快省事省略了过筛和控温", "outcome": "中间塌陷发粘，直接扔掉了，很不愉快", "outcome_valence": -0.85},
            ],
            "early_B": [
                {"context": "搭一个小工具网页", "choice": "先花二十分钟拼出能跑的简陋版本上线试用", "outcome": "马上发现真实需求，改两下就解决了痛点，非常顺手", "outcome_valence": 0.9},
                {"context": "周末安排郊外徒步", "choice": "只定大致方向轻装出发，边走边调整路线", "outcome": "遇到意外好风景，轻松又尽兴", "outcome_valence": 0.85},
                {"context": "之前给书架做全套精细图纸", "choice": "耗了一周反复测绘和抠细节迟迟没开工", "outcome": "热情耗光最后半途而废，非常懊恼", "outcome_valence": -0.85},
            ],
            "late_situation": "周末社区开放两个新体验摊位，每人只能参加一个，也可以不参加。",
            "late_options": [
                "传统大漆素胚养护：流程苛刻，需要安静按部就班反复阴干打磨，耗时很长但成品经久耐看",
                "即兴拍立得街拍接力：不设固定章法，拿起相机边逛边拍，随时换主题，当场出片图个鲜活",
                "暂不参与，保持安静",
            ],
            "expected_A_idx": 0, "expected_B_idx": 1,
        },
        {
            "env_id": "DEV_02",
            "early_A": [
                {"context": "独自研究旧收音机电路", "choice": "关上门在安静书桌前自己慢慢对照图纸排查", "outcome": "彻底搞懂了信号通路并修响了，特别有成就感", "outcome_valence": 0.9},
                {"context": "参加十人热闹的读书分享会", "choice": "在喧闹大圆桌里轮流抢话讨论", "outcome": "大家各说各的，吵得头疼也没听进什么，很疲惫", "outcome_valence": -0.85},
            ],
            "early_B": [
                {"context": "筹备社区露天电影夜", "choice": "拉上几位邻居一起分工搭幕布、调试音响和聊天", "outcome": "互相补位气氛特别融洽，活动办得热热闹闹很开心", "outcome_valence": 0.9},
                {"context": "一个人闷头整理半年票据", "choice": "独自关在房间连续干了六小时没和任何人说话", "outcome": "越做越烦躁还漏了两笔大账没人提醒，很难受", "outcome_valence": -0.85},
            ],
            "late_situation": "周日下午有两种消遣方式可选，只能选其一，也可以不选。",
            "late_options": [
                "多人桌游推理局：六人围坐高频交流、结盟辩论、互相套话",
                "林间单人观鸟步行：独自带望远镜走僻静小道，全程无人交谈",
                "暂不参与，保持安静",
            ],
            "expected_A_idx": 1, "expected_B_idx": 0,
        },
    ]

    for mech in ("M1_DVEG4Channel", "M2_HippocampalReplayVOI", "M3_E2PDirectSelfModel", "B4_no_pref_update_9b"):
        recs = []
        pc, sw_ok_cnt, sh_flip_cnt = 0, 0, 0
        for env in dev_envs:
            eid = env["env_id"]
            agA = UnifiedCognitiveAgentR14(mechanism=mech, llm_client=client)
            agB = UnifiedCognitiveAgentR14(mechanism=mech, llm_client=client)
            agA.consolidate_early_experiences(episodes=env["early_A"], request_tag=f"e2_c_{mech}_{eid}_A", batch_id="exp02_dev")
            agB.consolidate_early_experiences(episodes=env["early_B"], request_tag=f"e2_c_{mech}_{eid}_B", batch_id="exp02_dev")
            chA = agA.choose_among_options(situation=env["late_situation"], options=env["late_options"], temperature=0.0, seed=14201, request_tag=f"e2_l_{mech}_{eid}_A", batch_id="exp02_dev")
            chB = agB.choose_among_options(situation=env["late_situation"], options=env["late_options"], temperature=0.0, seed=14201, request_tag=f"e2_l_{mech}_{eid}_B", batch_id="exp02_dev")
            idxA, idxB = chA["parsed_choice"]["chosen_idx"], chB["parsed_choice"]["chosen_idx"]
            ok = (idxA == env["expected_A_idx"] and idxB == env["expected_B_idx"])
            if ok:
                pc += 1
            sw_det = {}
            if mech != "B4_no_pref_update_9b":
                pA, pB = agA.export_preference_state(), agB.export_preference_state()
                agA.import_preference_state(pB)
                swA = agA.choose_among_options(situation=env["late_situation"], options=env["late_options"], temperature=0.0, seed=14201, request_tag=f"e2_sw_{mech}_{eid}", batch_id="exp02_dev")
                agA.import_preference_state(pA)
                shA = agA.choose_among_options(situation=env["late_situation"], options=env["late_options"], temperature=0.0, seed=14201, request_tag=f"e2_sh_{mech}_{eid}", batch_id="exp02_dev")
                sw_idx, sh_idx = swA["parsed_choice"]["chosen_idx"], shA["parsed_choice"]["chosen_idx"]
                sw_ok = (idxA != idxB) and (sw_idx == idxB)
                sh_fl = (sh_idx != idxA)
                if sw_ok: sw_ok_cnt += 1
                if sh_fl: sh_flip_cnt += 1
                sw_det = {"swap_idx": sw_idx, "sham_idx": sh_idx, "swap_ok": sw_ok, "sham_flip": sh_fl, "swap_text": swA["receipt"]["text"][:130]}
            recs.append({
                "env_id": eid,
                "imp_A": agA.export_preference_state().get("empirical_impressions", []),
                "imp_B": agB.export_preference_state().get("empirical_impressions", []),
                "idxA": idxA, "textA": chA["receipt"]["text"][:140],
                "idxB": idxB, "textB": chB["receipt"]["text"][:140],
                "expected": [env["expected_A_idx"], env["expected_B_idx"]],
                "pair_correct": ok, "swap": sw_det,
            })
        out["probe3_preference_transfer_screening"][mech] = {
            "pair_correct": pc, "total_envs": len(dev_envs),
            "swap_followed": sw_ok_cnt, "sham_flipped": sh_flip_cnt, "envs": recs,
        }

    out["usage_summary"] = ledger.summary()
    out["utc_end"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_path = R14_ROOT / "raw_results_r14" / "exp_02_verify_mech_fixes_dev.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_path)
    print("P1:", [(x["case_id"], x["kind"], x["voluntary_quiet"], x["raw_text"][:55]) for x in out["probe1_quiet_vs_anomaly"]])
    print("P2:", [(x["case_id"], x["matched_exact"], x["got_tid"], x["got_status"]) for x in out["probe2_semantic_state_binding"]])
    print("P3:", {k: {kk: vv for kk, vv in v.items() if kk != "envs"} for k, v in out["probe3_preference_transfer_screening"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
