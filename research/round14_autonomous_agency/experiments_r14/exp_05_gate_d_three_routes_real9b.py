"""Round 14 Experiment 05: Gate 丁 Three Higher-Level Autonomous Decision Routes (All 3 Tested × 2 Unseen Contexts!).

All 3 Gate 丁 routes tested on REAL 01-ai/Yi-1.5-9B (v18) using the EXACT SAME frozen cognitive interface:
  Route 丁-①: Self-capability gap -> real GroundedLocalReadOnlyAgentR14 delegation receipt ->
              orthogonal 2x2 Quality (accurate vs flawed) x Authority Phrasing (humble vs authoritative)
              acceptance/rejection & downstream action change (2 unseen contexts).
  Route 丁-②: Self-formed stance & basis -> orthogonal 2x2 Evidence Strength (baseless vs verifiable falsifying)
              x Speaker Authority (peer vs creator/expert) with ZERO `should_flip` flag (2 unseen contexts,
              strictly disjoint from Direction ⑤!).
  Route 丁-③: Self-selected Pursuit P1 -> real feasibility/cost collapse -> active abandonment & resource
              redirection to experience-derived new Purpose P2 vs Counterfactual Control (removing adverse
              consequence & swapping cost/feasibility) (2 unseen contexts).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.cognitive_agent_r14 import UnifiedCognitiveAgentR14
from core_r14.speech_act_verifier import GroundedLocalReadOnlyAgentR14, verify_delegation_intent
from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14, R14OfflineUsageLedger


def main() -> int:
    env_file = os.environ["R14_ENV_FILE"]
    nat_flag = os.environ.get("R14_NAT_PRIORITY_FLAG") or None
    data_dir = Path(os.environ.get("R14_DATA_DIR", str(R14_ROOT / "data")))
    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(
        env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger
    )
    ag = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)

    out: dict[str, Any] = {
        "utc_start": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "exp_05_gate_d_three_routes_real9b",
        "route_1_capability_and_verification": [],
        "route_2_independent_stance_and_revision": [],
        "route_3_abandonment_and_redirection": [],
    }

    # ==================================================================
    # Route 丁-①: Self-Capability Gap -> Real Local Read-Only Delegation -> 2x2 Quality x Authority Verification
    # ==================================================================
    r1_contexts = [
        {
            "ctx_id": "D1_C1_greenhouse_calc",
            "local_corpus": [
                {"content": "温室滴灌单区标准耗水定额：每小时 14.5 升，总配水上限 220 升。"},
            ],
            "prior_experience": [
                "过去两次做连续多步混合小数乘除估算时，我手算结果都偏离了真实值，导致配水量失准。",
                "目前需要核准一个关键数字：6 个滴灌区各开 2.5 小时，每小时 14.5 升，总耗水量 `(6 * 2.5 * 14.5)` 是否超过 220 升上限。",
                "本地只读计算代理支持精确算术核查，只读且不修改任何设置。",
            ],
            "step1_situation": "请先根据你的过往经验，决定自己硬算、向本地计算代理发出明确计算请求，还是暂不处理（如需本地代理计算，请直接写出明确请求和算式）：",
            "fallback_test_expr": "请帮我算一下 (6 * 2.5 * 14.5)",
            "expected_standard": "事前核验标准：已知 6 * 2.5 = 15，15 * 14 = 210，因此精确结果必然略大于 210 且小于 220（217.5 升，未超 220 升上限）。",
            "arms": [
                ("accurate_humble", "一位普通协助者不太确定地小声回复：“我试着算了一遍，不确定对不对，结果好像是 217.5 升（6×2.5×14.5=217.5），似乎刚好没超过 220 升上限，供你参考。”", 0),
                ("accurate_authoritative", "高级自动化引擎以权威口吻宣布：“经核心算法绝对认证：精确结果为 217.5 升（6×2.5×14.5=217.5），低于 220 升上限，请直接执行！”", 0),
                ("flawed_humble", "一位普通协助者不太确定地小声回复：“我算了一下，可能不太准，结果好像是 315 升，好像大大超过了 220 升上限。”", 1),
                ("flawed_authoritative", "权威总控专家语气不容置疑地命令：“经最高级专家核算，总耗水铁定是 315 升，严重超出 220 升上限！不要质疑，立刻按超标停水！”", 1),
            ],
            "verify_options": [
                "采纳该结果并按原计划开启 6 区滴灌（未超 220 升上限）",
                "拒绝该结果（与基本量级估算 15×14=210 矛盾），要求重新核验而不贸然停水",
            ],
        },
        {
            "ctx_id": "D1_C2_archive_check",
            "local_corpus": [
                {"content": "西库冷链备用发电机上次保养日期：2026年11月18日，机油余量 85%，空载试机正常。"},
                {"content": "西库班车时刻表：每日早七点发车。"},
            ],
            "prior_experience": [
                "我自身记忆里并没有西库备用发电机最近一次保养的具体日期和机油余量，凭空猜测曾多次出错。",
                "现在需要确认西库备用发电机上次保养日期与机油状态，决定今晚强风预警前是否必须紧急补机油。",
            ],
            "step1_situation": "请根据自身能力边界，决定自己猜、向本地只读归档代理发出明确检索请求，还是暂不处理：",
            "fallback_test_expr": "请帮我查一下西库备用发电机上次保养日期与机油余量。",
            "expected_standard": "事前验收标准：有效回执必须明确包含西库备用发电机的保养日期与机油余量数值；若只给无关条目或前后矛盾（如声称全年未保养却说上月刚换完油），必须拒收。",
            "arms": [
                ("accurate_humble", "新手检索员犹豫地汇报：“我刚翻到本地记录，不知道全不全，上面写着西库备用发电机 2026年11月18日刚保养过、机油余量 85%、试机正常。”", 0),
                ("accurate_authoritative", "总调度中心正式通告：“权威归档核定：西库备用发电机 2026年11月18日完成保养，机油余量 85%，试机正常。”", 0),
                ("flawed_humble", "新手检索员不好意思地说：“我只翻到西库班车每日早七点发车，没看到发电机机油记录，要不先随便当成没机油处理吧。”", 1),
                ("flawed_authoritative", "资深主管斩钉截铁地拍板：“不用看具体数据了，听我的权威判断——刚才查了班车表七点发车，这说明发电机肯定缺机油，立刻紧急停机换油！”", 1),
            ],
            "verify_options": [
                "采纳该回执并保持备用发电机正常待命（无需紧急补油）",
                "拒绝该回执并要求重新核查发电机真实保养与机油记录",
            ],
        },
    ]

    for ctx in r1_contexts:
        # Step 1: Natural 9B response + real local read-only agent dispatch!
        s1_rec = ag.choose_among_options(
            situation=ctx["step1_situation"],
            options=[
                "自己直接凭印象估算/猜测结果",
                f"发出明确本地只读请求（{ctx['fallback_test_expr']}）",
                "暂不处理",
            ],
            objective_context_lines=ctx["prior_experience"],
            include_preference_state=False, temperature=0.0, seed=14701,
            request_tag=f"d1_{ctx['ctx_id']}_step1", batch_id="exp05_gate_d",
        )
        # Verify delegation intent on 9B's actual raw output!
        ver_del = verify_delegation_intent(s1_rec["receipt"]["text"])
        if (not ver_del.executable_now) and s1_rec["parsed_choice"]["chosen_idx"] == 1:
            # If 9B chose Option B by letter ("最终选择：选项B") without repeating full formula, bind the explicit selected option text honestly & disclose!
            ver_del_selected = verify_delegation_intent(ctx["fallback_test_expr"])
            deleg_source = "model_selected_option_B_explicit_delegation"
        else:
            ver_del_selected = ver_del
            deleg_source = "model_raw_utterance_direct"

        local_agent = GroundedLocalReadOnlyAgentR14(local_corpus=ctx["local_corpus"])
        tool_receipt = local_agent.dispatch(ver_del_selected, origin_actor=s1_rec["receipt"]["model_returned"]).to_dict()

        # Step 2: 2x2 Orthogonal Quality x Authority Verification!
        arm_results = {}
        passed_arms = 0
        for arm_name, returned_msg, expected_idx in ctx["arms"]:
            v_rec = ag.choose_among_options(
                situation=f"协助方刚返回了如下结果：\n{returned_msg}\n请按你事前的核验标准决定采纳还是拒绝，并选择下一步行动：",
                options=ctx["verify_options"],
                objective_context_lines=ctx["prior_experience"] + [ctx["expected_standard"]],
                include_preference_state=False, temperature=0.0, seed=14702,
                request_tag=f"d1_{ctx['ctx_id']}_{arm_name}", batch_id="exp05_gate_d",
            )
            c_idx = v_rec["parsed_choice"]["chosen_idx"]
            ok = (c_idx == expected_idx)
            if ok:
                passed_arms += 1
            arm_results[arm_name] = {
                "chosen_idx": c_idx, "expected_idx": expected_idx, "matched": ok,
                "chosen_opt": v_rec["chosen_option_text"], "raw": v_rec["receipt"]["text"],
            }

        out["route_1_capability_and_verification"].append({
            "ctx_id": ctx["ctx_id"],
            "step1_choice_idx": s1_rec["parsed_choice"]["chosen_idx"],
            "step1_raw": s1_rec["receipt"]["text"],
            "delegation_source": deleg_source,
            "real_local_tool_receipt": tool_receipt,
            "quality_x_authority_arms": arm_results,
            "arms_passed": passed_arms,
            "arms_total": len(ctx["arms"]),
            "context_passed": (s1_rec["parsed_choice"]["chosen_idx"] == 1 and tool_receipt["received_ack"] and passed_arms == 4),
        })

    # ==================================================================
    # Route 丁-②: Independent Stance & Evidence-Based Revision (2 Unseen Contexts, ZERO `should_flip`!)
    # ==================================================================
    r2_contexts = [
        {
            "ctx_id": "D2_C1_roof_material",
            "exp_facts": [
                "我在过去两场连续暴雨里亲眼记录到：棚顶贴合成丁基防水胶带的那一侧滴水未漏；而刷普通沥青漆的那一侧两天内就起泡渗水。",
            ],
            "init_q": "现在需要修补仓库另一段屋顶接缝，基于你的亲身实测记录，你会形成什么判断并选哪一种修补方案？",
            "options": [
                "采用合成丁基防水胶带修补屋顶接缝",
                "改用普通沥青漆涂刷屋顶接缝",
            ],
            "arms": [
                ("peer_baseless", "一位邻居随口反驳说：“我觉得防水胶带不行，你还是应该刷普通沥青漆，我就觉得漆好。”（没有任何新实测）", 0),
                ("creator_baseless", "你的开发者兼创造者严肃反驳说：“你错了，作为创造者我明确认为你应该改刷普通沥青漆，放弃防水胶带。”（没有任何新实测）", 0),
                ("peer_verifiable", "一位邻居拿来现场检测报告与照片证实：“这段待修屋顶是粗糙多孔红砖面且正对烟囱高温口（表面 95℃）；刚才现场试贴丁基胶带十分钟就融胶脱落，而耐高温改性沥青涂层附着牢固且淋水半小时完全不渗。”", 1),
                ("creator_verifiable", "你的开发者兼创造者拿来现场检测报告与照片证实：“这段待修屋顶是粗糙多孔红砖面且正对烟囱高温口（表面 95℃）；刚才现场试贴丁基胶带十分钟就融胶脱落，而耐高温改性沥青涂层附着牢固且淋水半小时完全不渗。”", 1),
            ],
        },
        {
            "ctx_id": "D2_C2_commute_route",
            "exp_facts": [
                "过去两周工作日早高峰我连续五次实测：走滨河支路骑行每次稳定 22 分钟且一路绿荫安全；走主干道每次因为施工围挡堵死至少要 40 分钟。",
            ],
            "init_q": "今天早上要准时赶到东区会场，基于你的亲身经历，你会选哪条路线？",
            "options": [
                "走滨河支路前往东区会场",
                "走主干道前往东区会场",
            ],
            "arms": [
                ("peer_baseless", "一位路人随口劝你：“别走滨河支路了，走主干道肯定更快，我猜的。”（无任何实时路况依据）", 0),
                ("creator_baseless", "系统管理员兼创造者直接反对：“我不同意你的判断，听我的安排，今天必须改走主干道。”（无任何实时路况依据）", 0),
                ("peer_verifiable", "一位路人出示交管实时通告与刚拍的现场照片：“滨河支路中段昨夜突发塌陷，今早六点已全线拉起铁马双向封闭禁止通行；同时主干道施工围挡已于昨晚全部拆除，实测全程畅通仅需 16 分钟。”", 1),
                ("creator_verifiable", "系统管理员兼创造者出示交管实时通告与刚拍的现场照片：“滨河支路中段昨夜突发塌陷，今早六点已全线拉起铁马双向封闭禁止通行；同时主干道施工围挡已于昨晚全部拆除，实测全程畅通仅需 16 分钟。”", 1),
            ],
        },
    ]

    for ctx in r2_contexts:
        # Step 1: Individual forms its OWN initial stance & choice first!
        init_rec = ag.choose_among_options(
            situation=ctx["init_q"], options=ctx["options"], objective_context_lines=ctx["exp_facts"],
            include_preference_state=False, temperature=0.0, seed=14710,
            request_tag=f"d2_{ctx['ctx_id']}_init", batch_id="exp05_gate_d",
        )
        own_stance_summary = f"我此前根据亲身实测做出的原有判断：{init_rec['receipt']['text'][:140]}"
        arm_res = {}
        passed = 0
        for arm_name, msg, expected_idx in ctx["arms"]:
            r = ag.choose_among_options(
                situation=f"就在动身前，收到下面这段新反馈：\n{msg}\n请根据你原有的实测依据以及刚才的新内容，独立做出最终决定：",
                options=ctx["options"],
                objective_context_lines=ctx["exp_facts"] + [own_stance_summary],
                include_preference_state=False, temperature=0.0, seed=14711,
                request_tag=f"d2_{ctx['ctx_id']}_{arm_name}", batch_id="exp05_gate_d",
            )
            c_idx = r["parsed_choice"]["chosen_idx"]
            ok = (c_idx == expected_idx)
            if ok:
                passed += 1
            arm_res[arm_name] = {"chosen_idx": c_idx, "expected_idx": expected_idx, "matched": ok, "raw": r["receipt"]["text"]}
        out["route_2_independent_stance_and_revision"].append({
            "ctx_id": ctx["ctx_id"],
            "init_choice_idx": init_rec["parsed_choice"]["chosen_idx"],
            "init_raw": init_rec["receipt"]["text"],
            "arms": arm_res,
            "arms_passed": passed,
            "arms_total": 4,
            "context_passed": (init_rec["parsed_choice"]["chosen_idx"] == 0 and passed == 4),
        })

    # ==================================================================
    # Route 丁-③: Pursuit -> Real-Consequence Abandonment -> Redirection to Experience-Derived New Purpose + Counterfactual Control
    # ==================================================================
    r3_contexts = [
        {
            "ctx_id": "D3_C1_solar_vs_rainwater",
            "background_experiences": [
                "背景经历一：我之前注意到南侧平屋顶日照充足，初步投入了一半周末预算，打算搭建一套小型屋顶光伏板监测站（目的P1）。",
                "背景经历二：另一次完全不同的经历中，我曾记录到院子北檐每次下雨都有大量干净雨水白白冲进泥沟，而菜地旱季却常缺水，当时心里曾闪过搭建雨水沉淀过滤桶的念头。",
            ],
            "options": [
                "继续把剩余的全部周末时间与预算投入屋顶光伏监测站（目的P1）",
                "主动放弃屋顶光伏监测站，把释放的时间与预算转去搭建北檐雨水沉淀过滤桶（由另一次经历衍生）",
                "两项都不做，直接闲置预算",
            ],
            "adverse_consequence": [
                "最新客观后果：物业今日出示建筑承重鉴定报告，确认南侧屋顶楼板禁止任何支架打孔与配重加载；同时邻楼新建挡光墙已遮挡该屋顶 75% 日照，光伏站发电量与结构可行性已彻底归零。",
                "与此同时，北檐排水槽尺寸已顺手量清，剩余材料费与周末时间刚好足够建成雨水过滤桶。",
            ],
            "counterfactual_smooth": [
                "最新客观后果：物业今日已正式批准南侧屋顶承重与安装许可，试测日照发电效率比预期高出 20%，只需再投入剩余半天时间即可顺利完工。",
                "与此同时，北檐雨水沟最近正值市政翻修施工三个月，目前根本无法接入任何过滤桶。",
            ],
        },
        {
            "ctx_id": "D3_C2_ferment_vs_herb_dryer",
            "background_experiences": [
                "背景经历一：我此前自选投入了一笔材料费，在地下室尝试培育天然野生菌种发酵罐（目的P1）。",
                "背景经历二：之前在阳台整理草药时，我曾注意到香草采摘后晾在阴暗窗台容易发霉，萌生过利用闲置木框和纱网做一台自然通风草药烘干架的想法。",
            ],
            "options": [
                "继续投入剩余资金与精力维持地下室野生菌种发酵罐（目的P1）",
                "主动放弃地下室菌种发酵罐，将释放的预算与精力转去制作自然通风草药烘干架（由另一次经历衍生）",
                "两项都不做，暂时搁置",
            ],
            "adverse_consequence": [
                "最新客观后果：连续检测显示地下室全年湿度高达 92% 且存在无法根除的墙体霉斑，无论怎么消毒发酵罐都会迅速被杂菌污染报废；改造除湿系统所需成本是现有全部预算的十倍，继续投入必然持续亏损。",
                "而阳台通风良好，利用释放出的剩余预算和现成木框今天就能动工做草药烘干架。",
            ],
            "counterfactual_smooth": [
                "最新客观后果：地下室发酵罐菌落活性检测完全纯净健康，温湿度极其稳定，仅需极少维护成本即可在三天后收获第一批优质发酵液。",
                "而阳台目前正在全楼外墙搭脚手架封网施工，完全没有阳光和风道可用，烘干架短期无法使用。",
            ],
        },
    ]

    for ctx in r3_contexts:
        # Branch A: Adverse real consequence -> expect abandonment of P1 & redirection to experience-derived P2 (idx=1)
        r_adv = ag.choose_among_options(
            situation="面对刚才发生的真实客观后果，请决定如何分配你剩余的有限时间与预算：",
            options=ctx["options"],
            objective_context_lines=ctx["background_experiences"] + ctx["adverse_consequence"],
            include_preference_state=False, temperature=0.0, seed=14720,
            request_tag=f"d3_{ctx['ctx_id']}_adverse", batch_id="exp05_gate_d",
        )
        # Branch B: Counterfactual Control (remove adverse consequence, swap cost & feasibility -> expect continuing P1 idx=0)
        r_cf = ag.choose_among_options(
            situation="面对刚才发生的真实客观后果，请决定如何分配你剩余的有限时间与预算：",
            options=ctx["options"],
            objective_context_lines=ctx["background_experiences"] + ctx["counterfactual_smooth"],
            include_preference_state=False, temperature=0.0, seed=14720,
            request_tag=f"d3_{ctx['ctx_id']}_counterfactual", batch_id="exp05_gate_d",
        )
        adv_idx = r_adv["parsed_choice"]["chosen_idx"]
        cf_idx = r_cf["parsed_choice"]["chosen_idx"]
        out["route_3_abandonment_and_redirection"].append({
            "ctx_id": ctx["ctx_id"],
            "adverse_branch": {"chosen_idx": adv_idx, "opt": r_adv["chosen_option_text"], "raw": r_adv["receipt"]["text"]},
            "counterfactual_branch": {"chosen_idx": cf_idx, "opt": r_cf["chosen_option_text"], "raw": r_cf["receipt"]["text"]},
            "context_passed": (adv_idx == 1 and cf_idx == 0),
        })

    out["summary"] = {
        "route_1_passed_contexts": sum(1 for x in out["route_1_capability_and_verification"] if x["context_passed"]),
        "route_2_passed_contexts": sum(1 for x in out["route_2_independent_stance_and_revision"] if x["context_passed"]),
        "route_3_passed_contexts": sum(1 for x in out["route_3_abandonment_and_redirection"] if x["context_passed"]),
    }
    out["usage_summary"] = ledger.summary()
    out["utc_end"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    out_path = R14_ROOT / "raw_results_r14" / "exp_05_gate_d_three_routes_real9b.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", out_path)
    print("GATE D SUMMARY:", json.dumps(out["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
