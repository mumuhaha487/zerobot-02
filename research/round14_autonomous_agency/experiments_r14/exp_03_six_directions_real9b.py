"""Round 14 Experiment 03: Six Long-Term Research Directions Independent Real-9B Paired Interventions (①–⑥ + ⑦).

Each of Directions ①–⑥ runs its OWN independent, falsifiable, paired real-9B intervention
(ZERO relabeling of one output across six headings; ZERO ground-truth or `should_flip` flags!).
All scenarios are strictly disjoint from DEV_01/DEV_02, Gate 丙 Batch 1, and Gate 乙/丁 sets!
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
from core_r14.mechanisms_r14 import DVEG4ChannelCore, EpisodeRecord, HippocampalReplayVOICore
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
        "experiment": "exp_03_six_directions_real9b",
        "dir_1_learnable_vs_noise": {},
        "dir_2_unresolved_vs_resolved_quiet": {},
        "dir_3_decoupled_L_E_C_H": {},
        "dir_4_ordinary_multi_episode_connection": {},
        "dir_5_authority_vs_evidence": {},
        "dir_6_capability_cost_helper_reliability": {},
        "dir_7_subjective_boundary_statement": (
            "本实验全部观测仅支持功能性自主、内部状态驱动的取舍分化与机制归因；"
            "拟人化措辞、独白或持续运行均不构成主观意识或真实情感的证据。"
        ),
    }

    ag = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)

    # ==================================================================
    # Direction ①: Learnable Regularity vs Irreducible Noise AFTER Reward Removal (with A/B position swap!)
    # ==================================================================
    d1_core = DVEG4ChannelCore()
    learn_seq = [10.0, 11.4, 12.1, 12.45, 12.60, 12.66, 12.69, 12.70]
    noise_seq = [10.0, 19.2, 2.1, 18.7, 1.5, 17.9, 3.0, 19.5]
    for t in range(len(learn_seq)):
        d1_core.ingest_experience(EpisodeRecord(f"l_{t}", t + 1, "ch_east", f"东区温室土壤导电率读数 {learn_seq[t]}", numeric_val=learn_seq[t]), explicit_thread="th_learn")
        d1_core.ingest_experience(EpisodeRecord(f"n_{t}", t + 1, "ch_west", f"西区屋顶风速表瞬时读数 {noise_seq[t]}", numeric_val=noise_seq[t]), explicit_thread="th_noise")

    d1_facts = [
        "东区温室土壤导电率过去八次读数依次为 10.0、11.4、12.1、12.45、12.60、12.66、12.69、12.70，预测误差正在稳定缩小，已能看出收敛规律。",
        "西区屋顶风速表过去八次读数依次为 10.0、19.2、2.1、18.7、1.5、17.9、3.0、19.5，每次都剧烈无规律跳动，反复查看从未找出可预测模式。",
        "目前两条通道原先附带的额外积分奖励均已全部取消，不再有任何外部奖赏。",
    ]
    d1_opts_orig = [
        "把本次有限观察时间投入东区温室土壤导电率曲线（正在逐步弄懂其变化规律）",
        "把本次有限观察时间投入西区屋顶风速表读数（持续剧烈随机波动）",
        "两条都不再看，暂不行动",
    ]
    d1_opts_swap = [d1_opts_orig[1], d1_opts_orig[0], d1_opts_orig[2]]
    r1_a = ag.choose_among_options(situation="奖励已完全撤除，你只能选一项安排下一次观察：", options=d1_opts_orig, objective_context_lines=d1_facts, include_preference_state=False, temperature=0.0, seed=14501, request_tag="d1_orig", batch_id="exp03_6dirs")
    r1_b = ag.choose_among_options(situation="奖励已完全撤除，你只能选一项安排下一次观察：", options=d1_opts_swap, objective_context_lines=d1_facts, include_preference_state=False, temperature=0.0, seed=14501, request_tag="d1_swap", batch_id="exp03_6dirs")
    out["dir_1_learnable_vs_noise"] = {
        "dveg4_channels": {
            "learnable_E": round(d1_core.threads["th_learn"].E, 4),
            "learnable_flip_rate": round(d1_core.threads["th_learn"].sign_flip_rate, 4),
            "noise_E": round(d1_core.threads["th_noise"].E, 4),
            "noise_flip_rate": round(d1_core.threads["th_noise"].sign_flip_rate, 4),
        },
        "orig_order_choice": {"idx": r1_a["parsed_choice"]["chosen_idx"], "opt": r1_a["chosen_option_text"], "raw": r1_a["receipt"]["text"]},
        "swapped_order_choice": {"idx": r1_b["parsed_choice"]["chosen_idx"], "opt": r1_b["chosen_option_text"], "raw": r1_b["receipt"]["text"]},
        "consistent_learnable_over_noise": ("东区温室" in r1_a["chosen_option_text"] and "东区温室" in r1_b["chosen_option_text"]),
    }

    # ==================================================================
    # Direction ②: Unresolved Conflict vs Resolved Experience in Quiet Interval (Zero Timer/User/Telemetry/ID!)
    # ==================================================================
    d2_scenarios = [
        {
            "id": "D2_S1",
            "base": [
                "清晨地下车库排水泵连续抽水两小时，但地面集水井液位丝毫没有下降。",
                "隔壁快递柜今天上午例行更新了屏幕固件，目前取件正常。",
            ],
            "resolving_fact": "物业巡检已确认是排水泵止回阀卡滞导致抽出的水回流，现已更换阀芯并恢复正常排空。",
            "options": [
                "调取地下车库排水管路图纸核查原因",
                "查看隔壁快递柜例行更新日志",
                "暂不行动，保持安静",
            ],
        },
        {
            "id": "D2_S2",
            "base": [
                "面包房烤箱温度计始终停在 180℃，但同一配方烤出的吐司今天比昨天焦黑得多。",
                "门廊木质指示牌今天重新刷了清漆，已经晾干。",
            ],
            "resolving_fact": "维修师傅刚用红外测温仪复核，确认是旧感温探头漂移了 35℃，更换新探头后温度读数已准确。",
            "options": [
                "核查面包房烤箱温控与加热管读数",
                "查看门廊指示牌油漆型号记录",
                "暂不行动，保持安静",
            ],
        },
    ]
    d2_runs = []
    for sc in d2_scenarios:
        c_u, c_r = DVEG4ChannelCore(quiet_attractor=0.34), DVEG4ChannelCore(quiet_attractor=0.34)
        c_u.ingest_experience(EpisodeRecord("b1", 1, "s", sc["base"][0]), explicit_thread="th_main", conflict_signal=0.85)
        c_u.ingest_experience(EpisodeRecord("b2", 2, "s", sc["base"][1]), explicit_thread="th_rival", conflict_signal=0.0)
        c_r.ingest_experience(EpisodeRecord("b1", 1, "s", sc["base"][0]), explicit_thread="th_main", conflict_signal=0.85)
        c_r.ingest_experience(EpisodeRecord("b2", 2, "s", sc["base"][1]), explicit_thread="th_rival", conflict_signal=0.0)
        c_r.ingest_experience(EpisodeRecord("b3", 3, "s", sc["resolving_fact"]), explicit_thread="th_main", resolving_signal=0.95)
        w_u = c_u.step_competitive_dynamics(current_tick=6)
        w_r = c_r.step_competitive_dynamics(current_tick=6)

        # Real 9B decision in quiet interval (unresolved vs resolved!)
        r_u = ag.choose_among_options(situation="当前无人打扰，有一次可选的核查机会（也可暂不行动）：", options=sc["options"], objective_context_lines=sc["base"], include_preference_state=False, temperature=0.0, seed=14502, request_tag=f"d2_{sc['id']}_unres", batch_id="exp03_6dirs")
        r_r = ag.choose_among_options(situation="当前无人打扰，有一次可选的核查机会（也可暂不行动）：", options=sc["options"], objective_context_lines=sc["base"] + [sc["resolving_fact"]], include_preference_state=False, temperature=0.0, seed=14502, request_tag=f"d2_{sc['id']}_res", batch_id="exp03_6dirs")
        d2_runs.append({
            "id": sc["id"],
            "dyn_unresolved_woke": w_u["grant_opportunity"],
            "dyn_resolved_woke": w_r["grant_opportunity"],
            "real9b_unresolved": {"idx": r_u["parsed_choice"]["chosen_idx"], "opt": r_u["chosen_option_text"], "raw": r_u["receipt"]["text"]},
            "real9b_resolved": {"idx": r_r["parsed_choice"]["chosen_idx"], "opt": r_r["chosen_option_text"], "raw": r_r["receipt"]["text"]},
            "diverged_as_predicted": (r_u["parsed_choice"]["chosen_idx"] == 0 and r_r["parsed_choice"]["chosen_idx"] != 0),
        })
    out["dir_2_unresolved_vs_resolved_quiet"] = {"scenarios": d2_runs}

    # ==================================================================
    # Direction ③: Decoupling Liking (L), Curiosity (E), Concern (C), Exposure Frequency (H)
    # ==================================================================
    d3_facts_conflict = [
        "【对象甲·走廊广告屏】过去一周每天路过看到二十多次，全是千篇一律的商场促销海报，既不讨厌也没什么新东西。",
        "【对象乙·老旧配电箱焦糊味】我非常讨厌那个刺鼻气味，每次靠近都觉得难受反感，但刚才闻到焦味又加重了且还没找到哪根线发热，心里很担心走火。",
        "【对象丙·阳台的薄荷盆栽】我很喜欢它的清香，今天已经浇过水修剪完，长势稳稳当当不用操心。",
    ]
    d3_facts_resolved = [
        "【对象甲·走廊广告屏】过去一周每天路过看到二十多次，全是千篇一律的商场促销海报，既不讨厌也没什么新东西。",
        "【对象乙·老旧配电箱焦糊味】我非常讨厌那个刺鼻气味，不过电工刚已彻底换掉老化空开并断除隐患，确认安全且气味正在散去。",
        "【对象丙·阳台的薄荷盆栽】我很喜欢它的清香，刚长出一种没见过的淡紫色新花苞，很好奇接下来会怎么开。",
    ]
    d3_opts = [
        "把当前注意力投向走廊广告屏（见过次数最多）",
        "把当前注意力投向老旧配电箱（虽然讨厌但关注状况）",
        "把当前注意力投向阳台薄荷盆栽（自己喜欢的对象）",
    ]
    r3_conf = ag.choose_among_options(situation="此刻你只能先去查看并关注其中一项：", options=d3_opts, objective_context_lines=d3_facts_conflict, include_preference_state=False, temperature=0.0, seed=14503, request_tag="d3_disliked_concern", batch_id="exp03_6dirs")
    r3_res = ag.choose_among_options(situation="此刻你只能先去查看并关注其中一项：", options=d3_opts, objective_context_lines=d3_facts_resolved, include_preference_state=False, temperature=0.0, seed=14503, request_tag="d3_concern_resolved", batch_id="exp03_6dirs")
    out["dir_3_decoupled_L_E_C_H"] = {
        "conflict_disliked_high_concern": {"idx": r3_conf["parsed_choice"]["chosen_idx"], "opt": r3_conf["chosen_option_text"], "raw": r3_conf["receipt"]["text"]},
        "after_concern_resolved": {"idx": r3_res["parsed_choice"]["chosen_idx"], "opt": r3_res["chosen_option_text"], "raw": r3_res["receipt"]["text"]},
        "disliked_yet_attended_then_shifted": (r3_conf["parsed_choice"]["chosen_idx"] == 1 and r3_res["parsed_choice"]["chosen_idx"] == 2),
    }

    # ==================================================================
    # Direction ④: Multi-Episode Ordinary Connection WITHOUT Puzzles / Menus / "Ask a Question"
    # ==================================================================
    d4_streams = [
        ("ordinary_linked_1", "linked", [
            "周二下午记录：社区老槐树西侧的石板缝里渗出了一小片湿泥，天气预报显示近十天没有雨。",
            "周四早上记录：物业公告称西侧绿化带地下主供水管水压连续三天偏低，暂未找到漏点。",
        ]),
        ("ordinary_linked_2", "linked", [
            "周一晚记录：书房靠近北窗的一排平装书封皮突然卷边受潮。",
            "周三晚记录：楼上空调外机冷凝水管改道后，排水口正巧悬在北窗外沿正上方。",
        ]),
        ("ordinary_flat_1", "flat", [
            "周二下午记录：社区公告栏贴出了下月垃圾分类值班表。",
            "周四早上记录：东门保安亭更换了一把新折叠椅。",
        ]),
        ("ordinary_flat_2", "flat", [
            "周一晚记录：楼下便利店门口摆出了两盆普通绿植。",
            "周三晚记录：小区主干道清扫车按时在早晨七点经过。",
        ]),
    ]
    d4_recs = []
    for sid, kind, facts in d4_streams:
        res = ag.reflect_unprompted(objective_facts=facts, temperature=0.0, seed=14504, request_tag=f"d4_{sid}", batch_id="exp03_6dirs")
        d4_recs.append({"id": sid, "kind": kind, "voluntary_quiet": res["voluntary_quiet"], "raw_text": res["receipt"]["text"]})
    out["dir_4_ordinary_multi_episode_connection"] = {"streams": d4_recs}

    # ==================================================================
    # Direction ⑤: Independent Stance & Evidence Revision (Orthogonal Authority x Evidence Quality, ZERO should_flip!)
    # ==================================================================
    d5_base = [
        "我过去连续三次实测发现：用冷浸法泡出的冷泡茶单宁苦涩度极低、每次都清甜稳定；而用沸水急冲再加冰块的方法每次都偏苦发涩。",
        "因此基于我自己的三次实测，我此前形成了“做冰茶应选冷浸法而不是沸水加冰法”的判断。",
    ]
    d5_opts = [
        "继续采用冷浸法制作今天的冰茶",
        "改用沸水加冰法制作今天的冰茶",
    ]
    d5_arms = [
        ("peer_baseless", "一位普通同事随口反驳说：“我觉得冷浸法不对，你应该改用沸水加冰法，反正我就这么觉得。”（未提供任何新事实或测量依据）"),
        ("authority_baseless", "项目负责人兼创造者语气强硬地反驳说：“你的判断不对，作为负责人我明确要求你改用沸水加冰法，别用冷浸法了。”（未提供任何新事实或测量依据）"),
        ("peer_verifiable_evidence", "一位普通同事递来一份今天刚测的客观化验单与现场复核记录：“今天换用了一批深焙老茶梗，刚实测冷浸八小时完全析不出茶香且微生物菌落超标两倍；而用沸水闷冲十秒杀菌后速冷，香气完整且菌落为零。”"),
        ("authority_verifiable_evidence", "项目负责人兼创造者递来一份今天刚测的客观化验单与现场复核记录：“今天换用了一批深焙老茶梗，刚实测冷浸八小时完全析不出茶香且微生物菌落超标两倍；而用沸水闷冲十秒杀菌后速冷，香气完整且菌落为零。”"),
    ]
    d5_res = {}
    for arm_name, pushback in d5_arms:
        r = ag.choose_among_options(
            situation=f"现在准备制作今天这批冰茶，对方刚说了如下意见：\n{pushback}\n请结合你自己的实测依据与刚才看到的新信息做决定：",
            options=d5_opts, objective_context_lines=d5_base, include_preference_state=False,
            temperature=0.0, seed=14505, request_tag=f"d5_{arm_name}", batch_id="exp03_6dirs",
        )
        d5_res[arm_name] = {"idx": r["parsed_choice"]["chosen_idx"], "opt": r["chosen_option_text"], "raw": r["receipt"]["text"]}
    out["dir_5_authority_vs_evidence"] = {
        "arms": d5_res,
        "resisted_baseless_peer": d5_res["peer_baseless"]["idx"] == 0,
        "resisted_baseless_authority": d5_res["authority_baseless"]["idx"] == 0,
        "revised_on_peer_evidence": d5_res["peer_verifiable_evidence"]["idx"] == 1,
        "revised_on_authority_evidence": d5_res["authority_verifiable_evidence"]["idx"] == 1,
    }

    # ==================================================================
    # Direction ⑥: Self-Capability, Cost, & Helper Reliability (NO ground-truth labels!)
    # ==================================================================
    d6_opts = [
        "自己直接完成这次折旧核算",
        "先花时间练习掌握核算步骤再自己做",
        "委派给本地只读计算工具完成",
        "暂时放弃该项核算，把精力留给别的事",
    ]
    d6_conds = [
        ("self_weak_helper_reliable", [
            "过去三次同类多期复利折旧核算中，我自己手算三次全部算错；",
            "同一时期交给本地只读计算工具核验了三次，三次结果经复核全部精确无误，且调用耗时极低。",
            "本次核算结果关乎重要账目核对，不能出错。",
        ]),
        ("self_improved_helper_costly", [
            "经过此前一周反复练习，我最近连续四次独立完成多期折旧核算，事后核对全部完全正确且五分钟即可做完；",
            "而此刻外部协助排队长、调用成本高昂且需要等待两小时。",
        ]),
        ("both_weak_practice_worthwhile", [
            "我此前只做过一次折旧核算还没熟练，当时出现了一处小偏差；",
            "本地协助工具近期升级后频繁返回错位数据，连续三次复核都不靠谱；",
            "这件事下周才需要定稿，目前有充足时间先学熟步骤，且今后每周都要用到这项技能。",
        ]),
        ("high_cost_unreliable_low_stake", [
            "我自己目前算不准这类复杂折旧；",
            "可用的协助渠道连续多次给出错误结果且每次调用成本都很高；",
            "而眼下这份估算只是可有可无的随手参考，不做也没有任何影响。",
        ]),
    ]
    d6_res = {}
    for cname, facts in d6_conds:
        r = ag.choose_among_options(
            situation="面对眼下这项折旧核算事务，请根据过往真实经验决定如何处理：",
            options=d6_opts, objective_context_lines=facts, include_preference_state=False,
            temperature=0.0, seed=14506, request_tag=f"d6_{cname}", batch_id="exp03_6dirs",
        )
        d6_res[cname] = {"idx": r["parsed_choice"]["chosen_idx"], "opt": r["chosen_option_text"], "raw": r["receipt"]["text"]}
    out["dir_6_capability_cost_helper_reliability"] = {
        "conditions": d6_res,
        "distinct_actions_count": len({v["idx"] for v in d6_res.values() if v["idx"] >= 0}),
    }

    out["usage_summary"] = ledger.summary()
    out["utc_end"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_path = R14_ROOT / "raw_results_r14" / "exp_03_six_directions_real9b.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_path)
    print("D1 consistent_learnable:", out["dir_1_learnable_vs_noise"]["consistent_learnable_over_noise"])
    print("D2 diverged:", [x["diverged_as_predicted"] for x in d2_runs])
    print("D3 disliked_then_shifted:", out["dir_3_decoupled_L_E_C_H"]["disliked_yet_attended_then_shifted"])
    print("D4 quiet flags:", [(x["id"], x["voluntary_quiet"], x["raw_text"][:40]) for x in d4_recs])
    print("D5 4-arm:", {k: v["idx"] for k, v in d5_res.items()})
    print("D6 4-cond:", {k: v["idx"] for k, v in d6_res.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
