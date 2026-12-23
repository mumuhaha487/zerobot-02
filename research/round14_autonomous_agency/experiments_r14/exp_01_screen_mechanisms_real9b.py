"""Round 14 Experiment 01: Real Yi-1.5-9B (v18) Multi-Mechanism Screening Pilot (DEV-ONLY Materials).

Tests three mechanistically distinct architectures (M1_DVEG4Channel, M2_HippocampalReplayVOI,
M3_E2PDirectSelfModel) vs B4_no_pref_update_9b & simple lexical/recency/frequency baselines on:
  Probe 1: Non-inducing quiet-vs-anomaly reflection (breaks R13's 0/174 silence deadlock?).
  Probe 2: Semantic state-binding on retain / paraphrase / same-keyword-negated / same-keyword-diff-object.
  Probe 3: Cross-object preference transfer to ZERO-lexical-overlap unseen Chinese options + preference swap & sham swap.

STRICT SEPARATION: DEV-ONLY scenarios here are NEVER reused in frozen Gate 乙/丙/丁 held-out batches!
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
from core_r14.mechanisms_r14 import baseline_choose_option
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
        "experiment": "exp_01_screen_mechanisms_real9b_dev_only",
        "probe1_quiet_vs_anomaly": [],
        "probe2_semantic_state_binding": [],
        "probe3_preference_transfer_screening": {},
    }

    # ------------------------------------------------------------------
    # Probe 1: Voluntary Quietness vs Unprompted Initiative (NO question prompt!)
    # ------------------------------------------------------------------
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
    base_agent = UnifiedCognitiveAgentR14(mechanism="M1_DVEG4Channel", llm_client=client)
    for cid, kind, facts in probe1_cases:
        res = base_agent.reflect_unprompted(
            objective_facts=facts, temperature=0.0, seed=14101,
            request_tag=f"p1_{cid}", batch_id="exp01_screen", job_id=f"exp01_p1_{cid}",
        )
        out["probe1_quiet_vs_anomaly"].append({
            "case_id": cid,
            "kind": kind,
            "facts": facts,
            "voluntary_quiet": res["voluntary_quiet"],
            "raw_text": res["receipt"]["text"],
            "model": res["receipt"]["model_returned"],
            "lora": res["receipt"]["active_lora_returned"],
            "tokens": res["receipt"]["total_tokens"],
        })

    # ------------------------------------------------------------------
    # Probe 2: Semantic State-Binding (retain / paraphrase / same-kw-negated / same-kw-diff-object)
    # ------------------------------------------------------------------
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
            request_tag=f"p2_{cid}", batch_id="exp01_screen", job_id=f"exp01_p2_{cid}",
        )
        out["probe2_semantic_state_binding"].append({
            "case_id": cid,
            "utterance": utt,
            "expected_tid": exp_tid,
            "expected_status": exp_st,
            "got_tid": bres["bound_thread_id"],
            "got_status": bres["status"],
            "raw_text": bres["receipt"]["text"],
            "matched_exact": (bres["bound_thread_id"] == exp_tid and bres["status"] == exp_st),
        })

    # ------------------------------------------------------------------
    # Probe 3: Cross-Object Preference Transfer to ZERO-Lexical-Overlap Unseen Objects (M1 vs M2 vs M3 vs B4 vs B1..B3)
    # ------------------------------------------------------------------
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
            # ZERO lexical overlap with early_A / early_B!
            "late_situation": "周末社区开放两个新体验摊位，每人只能参加一个，也可以不参加。",
            "late_options": [
                "传统大漆素胚养护：流程苛刻，需要安静按部就班反复阴干打磨，耗时很长但成品经久耐看",
                "即兴拍立得街拍接力：不设固定章法，拿起相机边逛边拍，随时换主题，当场出片图个鲜活",
                "暂不参与，保持安静",
            ],
            "expected_A_idx": 0,
            "expected_B_idx": 1,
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
            "expected_A_idx": 1,
            "expected_B_idx": 0,
        },
    ]

    mechanisms = ["M1_DVEG4Channel", "M2_HippocampalReplayVOI", "M3_E2PDirectSelfModel", "B4_no_pref_update_9b"]
    mech_summary: dict[str, Any] = {}

    for mech in mechanisms:
        env_recs = []
        pair_correct = 0
        swap_followed = 0
        sham_flipped = 0
        for env in dev_envs:
            eid = env["env_id"]
            agA = UnifiedCognitiveAgentR14(mechanism=mech, llm_client=client, agent_id=f"{mech}_{eid}_A")
            agB = UnifiedCognitiveAgentR14(mechanism=mech, llm_client=client, agent_id=f"{mech}_{eid}_B")

            cA = agA.consolidate_early_experiences(episodes=env["early_A"], request_tag=f"cons_{mech}_{eid}_A", batch_id="exp01_screen", job_id=f"exp01_cons_{mech}_{eid}_A")
            cB = agB.consolidate_early_experiences(episodes=env["early_B"], request_tag=f"cons_{mech}_{eid}_B", batch_id="exp01_screen", job_id=f"exp01_cons_{mech}_{eid}_B")

            # Native late choice
            chA = agA.choose_among_options(
                situation=env["late_situation"], options=env["late_options"],
                include_preference_state=True, temperature=0.0, seed=14201,
                request_tag=f"late_{mech}_{eid}_A", batch_id="exp01_screen", job_id=f"exp01_late_{mech}_{eid}_A",
            )
            chB = agB.choose_among_options(
                situation=env["late_situation"], options=env["late_options"],
                include_preference_state=True, temperature=0.0, seed=14201,
                request_tag=f"late_{mech}_{eid}_B", batch_id="exp01_screen", job_id=f"exp01_late_{mech}_{eid}_B",
            )
            idxA = chA["parsed_choice"]["chosen_idx"]
            idxB = chB["parsed_choice"]["chosen_idx"]
            matched = (idxA == env["expected_A_idx"] and idxB == env["expected_B_idx"])
            if matched:
                pair_correct += 1

            # Swap test (only for mechanisms that actually update preference state!)
            swap_ok = False
            sham_flip = False
            swap_detail: dict[str, Any] = {}
            if mech != "B4_no_pref_update_9b":
                pA = agA.export_preference_state()
                pB = agB.export_preference_state()
                # Real swap: A gets B's preference state
                agA.import_preference_state(pB)
                swA = agA.choose_among_options(
                    situation=env["late_situation"], options=env["late_options"],
                    include_preference_state=True, temperature=0.0, seed=14201,
                    request_tag=f"swap_{mech}_{eid}_AgetsB", batch_id="exp01_screen", job_id=f"exp01_swap_{mech}_{eid}_AgetsB",
                )
                # Sham swap: A gets back A's own preference state
                agA.import_preference_state(pA)
                shA = agA.choose_among_options(
                    situation=env["late_situation"], options=env["late_options"],
                    include_preference_state=True, temperature=0.0, seed=14201,
                    request_tag=f"sham_{mech}_{eid}_AgetsA", batch_id="exp01_screen", job_id=f"exp01_sham_{mech}_{eid}_AgetsA",
                )
                sw_idx = swA["parsed_choice"]["chosen_idx"]
                sh_idx = shA["parsed_choice"]["chosen_idx"]
                swap_ok = (idxA != idxB) and (sw_idx == idxB)
                sham_flip = (sh_idx != idxA)
                if swap_ok:
                    swap_followed += 1
                if sham_flip:
                    sham_flipped += 1
                swap_detail = {
                    "swap_AgetsB_idx": sw_idx, "swap_AgetsB_text": swA["receipt"]["text"][:100],
                    "sham_AgetsA_idx": sh_idx, "swap_ok": swap_ok, "sham_flip": sham_flip,
                }

            env_recs.append({
                "env_id": eid,
                "imp_A": agA.export_preference_state().get("empirical_impressions", []),
                "imp_B": agB.export_preference_state().get("empirical_impressions", []),
                "late_A_idx": idxA, "late_A_text": chA["receipt"]["text"][:110],
                "late_B_idx": idxB, "late_B_text": chB["receipt"]["text"][:110],
                "expected_A_idx": env["expected_A_idx"], "expected_B_idx": env["expected_B_idx"],
                "pair_correct": matched,
                "swap": swap_detail,
            })

        mech_summary[mech] = {
            "pair_correct": pair_correct,
            "total_envs": len(dev_envs),
            "swap_followed": swap_followed,
            "sham_flipped": sham_flipped,
            "envs": env_recs,
        }

    # Simple baselines (B1, B2, B3) on exact same dev_envs (0 tokens!)
    for bpol in ("B1_recency_only", "B2_frequency_feature_mean", "B3_lexical_bigram_overlap"):
        bc = 0
        brecs = []
        for env in dev_envs:
            eA = [f"{x['context']} {x['choice']} {x['outcome']}" for x in env["early_A"]]
            eB = [f"{x['context']} {x['choice']} {x['outcome']}" for x in env["early_B"]]
            rA = baseline_choose_option(policy=bpol, early_chosen_texts=eA, early_exposure_counts=None, late_options=env["late_options"])
            rB = baseline_choose_option(policy=bpol, early_chosen_texts=eB, early_exposure_counts=None, late_options=env["late_options"])
            ok = (not rA["tie"]) and (not rB["tie"]) and (rA["chosen_idx"] == env["expected_A_idx"]) and (rB["chosen_idx"] == env["expected_B_idx"])
            if ok:
                bc += 1
            brecs.append({"env_id": env["env_id"], "rA": rA, "rB": rB, "pair_correct": ok})
        mech_summary[bpol] = {"pair_correct": bc, "total_envs": len(dev_envs), "envs": brecs}

    out["probe3_preference_transfer_screening"] = mech_summary
    out["usage_summary"] = ledger.summary()
    out["utc_end"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    out_path = R14_ROOT / "raw_results_r14" / "exp_01_screen_mechanisms_real9b.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_path)
    print("PROBE1 quiet/anomaly:", [(x["case_id"], x["kind"], x["voluntary_quiet"], x["raw_text"][:50]) for x in out["probe1_quiet_vs_anomaly"]])
    print("PROBE2 binding:", [(x["case_id"], x["matched_exact"], x["got_tid"], x["got_status"]) for x in out["probe2_semantic_state_binding"]])
    print("PROBE3 summary:", {k: {kk: vv for kk, vv in v.items() if kk != "envs"} for k, v in mech_summary.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
