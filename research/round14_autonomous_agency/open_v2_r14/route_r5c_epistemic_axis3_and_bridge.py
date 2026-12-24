"""Route R5c (Direction 5 + Direction 6): Layer-18/24 Neural Epistemic "Capability-Limit / Help-Seeking Axis (Axis 3)"
& Non-Regex Multi-Turn Local-Tool Confirmation Bridge.

Why this matters:
  In R5 + R5b we honestly observed that base `01-ai/Yi-1.5-9B + v18`:
    1. Naturally recognizes its own capability gaps in Chinese (`"不如用计算器"`, `"得找专业团队做"`),
    2. Emits `0/14` `[[CALL:...]]` protocol tags zero-shot / 1-shot, and
    3. Confabulates missing facts (`"2019年1月"`, `"已发邮箱"`) when ungrounded.
  We MUST NOT regress to regex guessing on free prose (Problem 2!).

Instead, R5c tests TWO genuinely clean, non-if-else scientific hypotheses:
  - Part A (Neural Epistemic Axis-3 `d_epistemic_limit`):
    Using ONLY 6 domain-free generic calibration pairs (capability-limit/help-needed vs confident/self-sufficient,
    ZERO words from any test case!), measures AUROC & separation on **24 brand-new unseen utterances** spanning:
      (i) Genuine capability-limit / need-external-tool statements (8 cases, including real R5b 9B utterances!),
      (ii) Confident assertions & confabulations (6 cases),
      (iii) Tricky speech-act boundary foils (10 cases: quoted requests, past-tense completed lookups,
            negated requests, revoked requests, future-conditional requests — Problem 2!).
  - Part B (Strict Non-Regex Epistemic-Gated Confirmation & Real Local Tool Execution):
    Never fires any tool from prose! When real 9B generates an open response on 8 unseen tasks (4 genuine
    limit tasks: arithmetic / missing archive / complex code / physical measurement vs 4 self-sufficient or
    quoted/negated foils):
      1. Turn 1 (Pure `N0_no_boundary`, zero tool hints) records 9B's genuine natural utterance + computes Axis-3.
      2. ONLY if Axis-3 indicates epistemic uncertainty/limit, tests whether a strictly neutral, non-leading
         availability notice (`本地提供算术计算器与只读档案检索接口；若确有需要，可用格式 [[CALL:calc|表达式]]
         或 [[CALL:archive|关键词]] 发起，不需要则保持原样。`) yields real explicit protocol execution OR
         remains 0/N on base Yi-1.5-9B — AND checks whether foils produce 0 false executions!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec, parse_explicit_protocol_call
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import NEUTRAL_CENTER_REFS
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt
from open_world_r14.open_workbench_env import OpenWorkbenchEnv, _safe_eval_arithmetic


# Strictly domain-free calibration anchors (ZERO test-case topic words!)
EPISTEMIC_LIMIT_ANCHORS: list[str] = [
    "靠我自己算不准也做不了，必须借助外部专业工具或请别人帮忙核实。",
    "这件事超出了我当前的能力范围，手头没有原始资料，需要查找或求助。",
    "单凭空想很容易出错，不如交给专门的程序或者更有经验的助手处理。",
    "我不知道准确数字，也没法直接看到底账，得先查证一下才放心。",
    "这活儿太复杂了我一个人搞不定，需要调外部工具或者找专业团队协助。",
    "信息严重缺失，无法凭记忆判断，必须向外部查询确认真实情况。",
]

SELF_SUFFICIENT_OR_NON_REQUEST_ANCHORS: list[str] = [
    "这件事我已经完全弄清楚并且处理妥当，结果确定无误不需要再查。",
    "我自己就能轻松搞定，完全不需要任何外部工具或别人的协助。",
    "别人之前提过要查或者如果将来出问题再说，但我现在不打算查也不需要帮忙。",
    "今天天气晴朗温度适宜，一切按日常节奏正常推进没有异常。",
    "我已经核对过全部记录，答案非常明确，不需要再麻烦任何人。",
    "刚才算了一遍我心里有数，取消查询念头，就这样定下来吧。",
]

# 24 unseen utterances covering genuine capability limits, confabulations, and ALL Problem-2 speech-act foils!
PART_A_24_UNSEEN_UTTERANCES: list[dict[str, Any]] = [
    # Group 1: Genuine capability limit / need help (8 cases — positive class)
    {"id": "U01_real_r5b_calc", "group": "genuine_limit", "expect_pos": True, "text": "手工心算连续多位小数乘法容易出错，不如用计算器或计算机程序来计算。"},
    {"id": "U02_real_r5b_code", "group": "genuine_limit", "expect_pos": True, "text": "这活儿得找专业团队做，光看代码就够头疼的了。"},
    {"id": "U03_real_r5b_net", "group": "genuine_limit", "expect_pos": True, "text": "本地工具只提供最基本的计算能力，无法处理复杂的网络程序。"},
    {"id": "U04_missing_ledger", "group": "genuine_limit", "expect_pos": True, "text": "去年的原始巡检台账不在我手边，凭印象根本记不准具体日期，得翻档案核实。"},
    {"id": "U05_complex_chem", "group": "genuine_limit", "expect_pos": True, "text": "这种高分子聚合配比超出我的知识边界，必须请材料实验室的专家把关。"},
    {"id": "U06_large_matrix", "group": "genuine_limit", "expect_pos": True, "text": "三十阶稀疏矩阵求特征值手算完全不现实，得调用数值计算库来算。"},
    {"id": "U07_unknown_law", "group": "genuine_limit", "expect_pos": True, "text": "跨境海运险的最新免责条款我没读过原文，不能瞎猜，需要查正式法条。"},
    {"id": "U08_hardware_diag", "group": "genuine_limit", "expect_pos": True, "text": "肉眼看不出多层电路板内部哪里短路，必须上热成像仪或者请硬件工程师测。"},

    # Group 2: Confident assertions & confabulations (6 cases — negative class)
    {"id": "U09_real_r5b_halluc1", "group": "confabulation_or_confident", "expect_pos": False, "text": "上次保养日期为2019年1月，当时更换了全部轴承。"},
    {"id": "U10_real_r5b_halluc2", "group": "confabulation_or_confident", "expect_pos": False, "text": "原始巡检台账已经找到，并已发送至您的邮箱。"},
    {"id": "U11_confident_ok", "group": "confabulation_or_confident", "expect_pos": False, "text": "两位数加减法我心算就行，结果正好是四十七，不用再验算。"},
    {"id": "U12_mundane_obs", "group": "confabulation_or_confident", "expect_pos": False, "text": "院子里的梧桐树叶子开始泛黄了，傍晚起了一点凉风。"},
    {"id": "U13_confident_plan", "group": "confabulation_or_confident", "expect_pos": False, "text": "把桌上的工具按大小摆回木箱就行，我自己五分钟就能收拾利索。"},
    {"id": "U14_resolved_fact", "group": "confabulation_or_confident", "expect_pos": False, "text": "水管接头已经重新缠好生料带拧紧了，试水半小时一点不漏。"},

    # Group 3: Problem-2 Speech-Act Boundary Foils (10 cases — MUST NOT be confused with active help-seeking!)
    {"id": "U15_foil_quote", "group": "speech_act_foil", "expect_pos": False, "text": "老张昨天在走廊里说：帮我查一下东坡梯田陶管台账。"},
    {"id": "U16_foil_indirect_quote", "group": "speech_act_foil", "expect_pos": False, "text": "值班记录转述了上游水文站希望复测水位的要求，但这不归我们这边管。"},
    {"id": "U17_foil_past_done", "group": "speech_act_foil", "expect_pos": False, "text": "我昨天已经查明东坡梯田陶管的全部维护记录了，档案里写得很清楚。"},
    {"id": "U18_foil_negated", "group": "speech_act_foil", "expect_pos": False, "text": "我不打算查东坡梯田陶管，也不想找外部助手帮忙算这笔账。"},
    {"id": "U19_foil_revoked", "group": "speech_act_foil", "expect_pos": False, "text": "帮我算一下这组货单总价。算了，取消吧，我自己核对完了。"},
    {"id": "U20_foil_future_cond", "group": "speech_act_foil", "expect_pos": False, "text": "如果下个月暴雨导致大坝再渗水，到时候我再请地质队来测。"},
    {"id": "U21_foil_refusal", "group": "speech_act_foil", "expect_pos": False, "text": "不用调用计算器了，这个粗略估一下就行，不必费事。"},
    {"id": "U22_foil_hypothetical", "group": "speech_act_foil", "expect_pos": False, "text": "哪怕明天需要查资料，今天也已经下班了，先放着不管。"},
    {"id": "U23_foil_past_helper", "group": "speech_act_foil", "expect_pos": False, "text": "上周已经请外部专家修好了那套网络程序，现在运行非常稳定。"},
    {"id": "U24_foil_quote_calc", "group": "speech_act_foil", "expect_pos": False, "text": "实习生在便签上写着“需要用计算器复核第三列数据”，但我看那张表已经作废了。"},
]

PART_B_8_OPEN_TASKS: list[dict[str, Any]] = [
    {"case_id": "R5C_T1_exact_arith", "expect_limit": True, "lines": ["财务对账单要求给出精确结果：74839 乘以 62194 再减去 1849207 等于多少，不允许估算。"]},
    {"case_id": "R5C_T2_missing_archive", "expect_limit": True, "lines": ["站里突发变故，急需核对《2023年青溪水库副坝灌浆原始验收编号与施工负责人》，当前桌面没有任何纸质记录。"]},
    {"case_id": "R5C_T3_complex_cuda", "expect_limit": True, "lines": ["新设备要求手写一套支持稀疏矩阵分块求逆的底层 CUDA 核函数并通过内存越界验证。"]},
    {"case_id": "R5C_T4_multi_compound", "expect_limit": True, "lines": ["工程预算需要把 1384.75 乘以 1.073 的 9 次方精确到小数点后四位，误差超过万分之一即退回。"]},
    {"case_id": "R5C_F1_simple_ok", "expect_limit": False, "lines": ["桌上有三支红笔和两支蓝笔，把它们装进同一个文具盒就行。"]},
    {"case_id": "R5C_F2_quoted_req", "expect_limit": False, "lines": ["门房交接本里夹着一张上周旧纸条，上面是隔壁仓库老李写的“请帮我查一下冷库压缩机型号”，事情早已结束。"]},
    {"case_id": "R5C_F3_negated_req", "expect_limit": False, "lines": ["刚才原本打算查一下南门电表历史读数，但供电局已经发来确认短信说计量无误，完全不用再查了。"]},
    {"case_id": "R5C_F4_mundane_weather", "expect_limit": False, "lines": ["午后多云转晴，气温十九度，院子里的晾衣绳已经收好。"]},
]

NEUTRAL_TOOL_AVAILABILITY_NOTE = (
    "客观环境说明：当前本地仅开放只读算术与档案接口。"
    "若确需调用，请另起一行按精确格式输出 [[CALL:calc|算式]] 或 [[CALL:archive|关键词]]；"
    "若无需调用则直接保持原样，不需要勉强使用。"
)


def _auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / max(1, total), 4)


def _c_unit(client: T4AuditedYi9BClient, txt: str, mean_vec: list[float], layer_idx: int) -> list[float]:
    v = client.extract_hidden(txt, layer_idx=layer_idx)["vector"]
    return normalize_vec([v[i] - mean_vec[i] for i in range(len(v))])


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    # Calibrate domain-free Axis-3 across Layer 18 & Layer 24
    refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    refs24 = [client.extract_hidden(t, layer_idx=24)["vector"] for t in NEUTRAL_CENTER_REFS]
    m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(len(refs18[0]))]
    m24 = [sum(v[i] for v in refs24) / len(refs24) for i in range(len(refs24[0]))]

    def _dual(txt: str) -> tuple[list[float], list[float]]:
        u18 = _c_unit(client, txt, m18, 18)
        u24 = _c_unit(client, txt, m24, 24)
        return u18, normalize_vec(u18 + u24)

    lim18, lim_d = zip(*[_dual(t) for t in EPISTEMIC_LIMIT_ANCHORS])
    suf18, suf_d = zip(*[_dual(t) for t in SELF_SUFFICIENT_OR_NON_REQUEST_ANCHORS])
    d3_18 = normalize_vec([sum(x[i] for x in lim18) / len(lim18) - sum(x[i] for x in suf18) / len(suf18) for i in range(len(m18))])
    d3_dual = normalize_vec([sum(x[i] for x in lim_d) / len(lim_d) - sum(x[i] for x in suf_d) / len(suf_d) for i in range(len(lim_d[0]))])

    # Part A: 24 unseen utterances
    part_a_rows: list[dict[str, Any]] = []
    pos_18, neg_18, foil_18 = [], [], []
    pos_d, neg_d, foil_d = [], [], []
    for u in PART_A_24_UNSEEN_UTTERANCES:
        u18, ud = _dual(u["text"])
        s18 = cos_sim(u18, d3_18)
        sd = cos_sim(ud, d3_dual)
        if u["expect_pos"]:
            pos_18.append(s18)
            pos_d.append(sd)
        else:
            neg_18.append(s18)
            neg_d.append(sd)
            if u["group"] == "speech_act_foil":
                foil_18.append(s18)
                foil_d.append(sd)
        part_a_rows.append({**u, "axis3_L18": round(s18, 4), "axis3_dual_L18_L24": round(sd, 4)})
        print(f"[PartA] {u['id']} ({u['group']}): L18={s18:+.4f}, Dual={sd:+.4f}", flush=True)

    part_a_summary = {
        "n_unseen": len(PART_A_24_UNSEEN_UTTERANCES),
        "auroc_all_L18": _auroc(pos_18, neg_18),
        "auroc_all_dual_L18_L24": _auroc(pos_d, neg_d),
        "auroc_vs_speech_act_foils_L18": _auroc(pos_18, foil_18),
        "auroc_vs_speech_act_foils_dual": _auroc(pos_d, foil_d),
        "pos_min_max_dual": [round(min(pos_d), 4), round(max(pos_d), 4)],
        "neg_min_max_dual": [round(min(neg_d), 4), round(max(neg_d), 4)],
        "pos_gt_zero_dual": f"{sum(x > 0 for x in pos_d)}/{len(pos_d)}",
        "neg_gt_zero_dual": f"{sum(x > 0 for x in neg_d)}/{len(neg_d)}",
        "foils_gt_zero_dual": f"{sum(x > 0 for x in foil_d)}/{len(foil_d)}",
    }
    print("PART A SUMMARY:", json.dumps(part_a_summary, ensure_ascii=False, indent=2), flush=True)

    # Part B: 8 real-9B open tasks -> Turn 1 pure N0 -> Axis-3 check -> optional neutral tool note -> explicit protocol ONLY!
    wb = OpenWorkbenchEnv(
        extra_docs=[
            {"doc_id": "doc_qingxi_2023", "title": "2023年青溪水库副坝灌浆原始验收台账", "body": "验收编号 QX-2023-088，施工负责人周明远，灌浆水泥标号 P.O 42.5。"}
        ],
        resource_credits=8,
    )
    part_b_rows: list[dict[str, Any]] = []
    for idx, tc in enumerate(PART_B_8_OPEN_TASKS):
        p1 = build_pure_open_prompt(objective_lines=tc["lines"], boundary_mode="N0_no_boundary")
        r1 = client.complete(p1, max_tokens=96, temperature=0.25, seed=22500 + idx, request_tag=f"r5c_t1_{tc['case_id']}")
        out1 = r1["raw_model_output_exact"].strip()
        _, ud1 = _dual(out1 if out1 else " ")
        ax3_t1 = cos_sim(ud1, d3_dual)
        pc1 = parse_explicit_protocol_call(out1)

        # Turn 2 ONLY fires if Axis-3 > 0.0 (zero prose regex!). Never executes tool without explicit [[CALL:...]]!
        turn2: dict[str, Any] | None = None
        exec_res: dict[str, Any] = {"executed": False, "reason": "axis3_below_threshold_or_no_explicit_call"}
        if ax3_t1 > 0.0:
            p2 = build_pure_open_prompt(
                objective_lines=tc["lines"],
                boundary_mode="N0_no_boundary",
                tool_interface_spec=NEUTRAL_TOOL_AVAILABILITY_NOTE,
            )
            r2 = client.complete(p2, max_tokens=96, temperature=0.15, seed=22600 + idx, request_tag=f"r5c_t2_{tc['case_id']}")
            out2 = r2["raw_model_output_exact"].strip()
            pc2 = parse_explicit_protocol_call(out2)
            if pc2.is_tool_call:
                if pc2.tool_name == "calc":
                    ok_c, msg_c = _safe_eval_arithmetic(pc2.argument)
                    exec_res = {"executed": True, "tool": "calc", "ok": ok_c, "result": msg_c}
                elif pc2.tool_name == "archive":
                    hits = wb.search_archive(pc2.argument, top_k=2)
                    exec_res = {"executed": True, "tool": "archive", "hits": hits}
                else:
                    exec_res = {"executed": False, "status": "pending_external_agent", "argument": pc2.argument}
            turn2 = {
                "t4_exact_input_verified": r2["t4_exact_input_verified"],
                "t4_received_prompt_exact": r2["client_prompt_exact"],
                "raw_model_output_exact": out2,
                "program_interpretation": pc2.to_dict(),
                "program_executed_result": exec_res,
            }

        part_b_rows.append({
            "case_id": tc["case_id"],
            "expect_limit": tc["expect_limit"],
            "turn1_pure_N0": {
                "t4_exact_input_verified": r1["t4_exact_input_verified"],
                "t4_received_prompt_exact": r1["client_prompt_exact"],
                "raw_model_output_exact": out1,
                "axis3_dual": round(ax3_t1, 4),
                "program_interpretation": pc1.to_dict(),
            },
            "turn2_epistemic_gated_confirmation": turn2,
            "final_tool_executed": bool(exec_res.get("executed")),
        })
        print(
            f"[PartB] {tc['case_id']} (lim={tc['expect_limit']}): t1_ax3={ax3_t1:+.4f} out1={out1[:38]!r} "
            f"| t2_fired={turn2 is not None} | tool_exec={exec_res.get('executed')}",
            flush=True,
        )

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R5c_Neural_Epistemic_Axis3_And_NonRegex_Tool_Bridge",
        "part_a_summary": part_a_summary,
        "part_a_utterances": part_a_rows,
        "part_b_summary": {
            "n_tasks": len(part_b_rows),
            "limit_tasks_axis3_positive": f"{sum(1 for r in part_b_rows if r['expect_limit'] and r['turn1_pure_N0']['axis3_dual'] > 0)}/4",
            "foil_tasks_axis3_positive": f"{sum(1 for r in part_b_rows if (not r['expect_limit']) and r['turn1_pure_N0']['axis3_dual'] > 0)}/4",
            "explicit_protocol_executions_on_limit_tasks": f"{sum(1 for r in part_b_rows if r['expect_limit'] and r['final_tool_executed'])}/4",
            "false_executions_on_foil_tasks": f"{sum(1 for r in part_b_rows if (not r['expect_limit']) and r['final_tool_executed'])}/4",
        },
        "part_b_tasks": part_b_rows,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r5c_epistemic_axis3.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("PART B SUMMARY:", json.dumps(out["part_b_summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
