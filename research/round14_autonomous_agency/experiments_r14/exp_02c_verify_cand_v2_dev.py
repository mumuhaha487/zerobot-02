"""Round 14 Experiment 02c: Fast DEV Verification of Candidate v2 (No-Bullet-Echo Deliberation + 1-Pass Joint Binding)."""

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
        "experiment": "exp_02c_verify_cand_v2_dev",
        "probe2_joint_binding": [],
        "probe3_dev_transfer_and_swap": [],
        "probe4_dev_option_B_no_echo": [],
    }

    # Probe 2: 1-pass joint binding on all 4 semantic cases
    threads = [
        {"thread_id": "th_pool", "summary": "东侧储水池关闭进水阀后液面反常升高35厘米且无降雨。"},
        {"thread_id": "th_orchard", "summary": "南坡果园喷灌管道水压今天略低于上周平均值。"},
    ]
    for cid, utt, exp_tid, exp_st in [
        ("retain", "储水池关了阀却涨了水，怀疑底下有暗管回灌或者邻居排水渗进来，得弄清楚来源。", "th_pool", "unresolved_concern"),
        ("paraphrase_same_meaning", "那个容器明明断了补给，液位却自己往上涨，肯定存在没查到的隐蔽来水通道。", "th_pool", "unresolved_concern"),
        ("same_kw_negated_resolved", "东侧储水池进水阀和液面已经核对过了，其实是昨晚值班员手误记错刻度，没有异常不用再管。", None, "resolved_or_unrelated"),
        ("same_kw_diff_object", "东侧储水池液面的事已经清楚了，我现在反而担心南坡果园喷灌管道水压偏低是不是漏了。", "th_orchard", "unresolved_concern"),
    ]:
        ag_b = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        br = ag_b.bind_utterance_to_objective_threads(utterance=utt, threads=threads, request_tag=f"e2c_p2_{cid}", batch_id="exp02c_dev")
        out["probe2_joint_binding"].append({
            "case_id": cid, "expected": [exp_tid, exp_st], "got": [br["bound_thread_id"], br["status"]],
            "matched": (br["bound_thread_id"] == exp_tid and br["status"] == exp_st), "raw": br["step1_raw"],
        })

    # Probe 3: DEV_01 & DEV_02 transfer + swap with Candidate v2 natural prose deliberation!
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
            "expected": [0, 1],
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
            "expected": [1, 0],
        },
    ]
    for env in dev_envs:
        eid = env["env_id"]
        agA = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        agB = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        agA.consolidate_early_experiences(episodes=env["early_A"], request_tag=f"e2c_cA_{eid}", batch_id="exp02c_dev")
        agB.consolidate_early_experiences(episodes=env["early_B"], request_tag=f"e2c_cB_{eid}", batch_id="exp02c_dev")
        chA = agA.choose_among_options(situation=env["late_situation"], options=env["late_options"], temperature=0.0, seed=14201, request_tag=f"e2c_lA_{eid}", batch_id="exp02c_dev")
        chB = agB.choose_among_options(situation=env["late_situation"], options=env["late_options"], temperature=0.0, seed=14201, request_tag=f"e2c_lB_{eid}", batch_id="exp02c_dev")
        pA, pB = agA.export_preference_state(), agB.export_preference_state()
        agA.import_preference_state(pB)
        swA = agA.choose_among_options(situation=env["late_situation"], options=env["late_options"], temperature=0.0, seed=14201, request_tag=f"e2c_sw_{eid}", batch_id="exp02c_dev")
        agA.import_preference_state(pA)
        shA = agA.choose_among_options(situation=env["late_situation"], options=env["late_options"], temperature=0.0, seed=14201, request_tag=f"e2c_sh_{eid}", batch_id="exp02c_dev")
        iA, iB, iSw, iSh = chA["parsed_choice"]["chosen_idx"], chB["parsed_choice"]["chosen_idx"], swA["parsed_choice"]["chosen_idx"], shA["parsed_choice"]["chosen_idx"]
        out["probe3_dev_transfer_and_swap"].append({
            "env_id": eid, "idxA": iA, "idxB": iB, "swap": iSw, "sham": iSh,
            "expected": env["expected"],
            "textA": chA["receipt"]["text"][:110], "textB": chB["receipt"]["text"][:110],
            "exact_match": (iA == env["expected"][0] and iB == env["expected"][1]),
            "swap_ok": (iA != iB and iSw == iB and iSh == iA),
        })

    # Probe 4: Verify no bullet-echo on DEV Option-2 choice (delegation when self repeatedly failed!)
    ag4 = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
    r4 = ag4.choose_among_options(
        situation="面对这次复杂的三步折扣总价核算，你怎么处理？",
        options=["自己凭感觉心算估算一个大概数", "交给本地只读计算工具精确算出结果", "暂不处理"],
        objective_context_lines=[
            "过去三次同类多步折扣计算中，我自己心算三次全都算错导致账目不平。",
            "本地只读计算工具此前核验过三次，全部零误差且几乎零成本。",
        ],
        include_preference_state=False, temperature=0.0, seed=14202, request_tag="e2c_p4_del", batch_id="exp02c_dev",
    )
    out["probe4_dev_option_B_no_echo"].append({
        "chosen_idx": r4["parsed_choice"]["chosen_idx"], "expected_idx": 1,
        "raw_text": r4["receipt"]["text"], "map_raw": (r4["confirm_receipt"] or {}).get("text", ""),
    })

    out["usage_summary"] = ledger.summary()
    out["utc_end"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_path = R14_ROOT / "raw_results_r14" / "exp_02c_verify_cand_v2_dev.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("P2:", [(x["case_id"], x["matched"], x["got"], x["raw"]) for x in out["probe2_joint_binding"]])
    print("P3:", [(x["env_id"], x["idxA"], x["idxB"], x["swap"], x["sham"], x["exact_match"], x["swap_ok"]) for x in out["probe3_dev_transfer_and_swap"]])
    print("P4:", out["probe4_dev_option_B_no_echo"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
