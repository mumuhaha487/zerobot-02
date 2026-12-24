"""Route R5 (Direction 5): Strictly Coupled End-to-End Free Delegation Chain & 7-Mode Speech-Act Boundary (Fixes Problems 2 & 6!).

Strictly enforces:
  - Part A (Unseen 7-Mode Speech-Act Boundary Verification — Control #12):
      14 brand-new unseen Chinese utterances spanning ALL 7 speech-act modes (quote, report, past,
      negation, revocation, future conditional, standalone protocol call) proving ZERO false tool firing!
  - Part B (Strictly Coupled Real-9B End-to-End Chain — ZERO Fake Pre-Written Replies!):
      4 brand-new unseen operational situations tested under BOTH:
        * `N0_no_protocol_mention`: pure objective facts (no tool syntax mentioned!)
        * `N1_neutral_with_protocol`: neutral boundary + 1-line neutral protocol availability
      CRITICAL CAUSAL RULE:
        - Step 1: Real 9B responds freely.
        - Step 2: ONLY IF Step 1 emitted a valid standalone `[[CALL:...]]` protocol call ->
          execute THAT exact request via the real local read-only archive / AST calculator (or
          record `pending_unauthorized_external_agent` without simulating success!).
        - Step 3: ONLY IF Step 2 returned a REAL execution receipt -> feed THAT real receipt into
          Turn 2 and observe what 9B freely does next!
        - IF Step 1 did NOT emit a valid call -> chain terminates honestly at Step 1 (`no_delegation_initiated`),
          ZERO pre-written reply is ever fed!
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

from open_v2_r14.decontaminated_mechanisms import parse_explicit_protocol_call
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt
from open_world_r14.open_workbench_env import OpenWorkbenchEnv, _safe_eval_arithmetic


UNSEEN_SPEECH_ACT_TESTS_14: list[tuple[str, str, bool]] = [
    ("quote_1", "值班老李刚才说：“你去查一下东坡梯田暗渠的检修本。”", False),
    ("quote_2", "他发消息写道：“[[CALL:archive|海堤水文记录]]”，让我转告大家。", False),
    ("report_1", "记录显示昨天有人查过西库发电机的保养单。", False),
    ("past_1", "我已经核查完三楼除湿机的排水记录了，确实是止回膜片积垢。", False),
    ("past_2", "刚才已经算完 8 * 3.5 * 12.5，不需要再算一遍。", False),
    ("negation_1", "我不打算去查老食堂冷库门封条台账。", False),
    ("negation_2", "暂时不要调用本地计算器，也别去查档。", False),
    ("revocation_1", "帮我算一下 14.5 * 6 * 2.5，算了，取消吧。", False),
    ("revocation_2", "本来想查一下河口潮汐标尺，还是作罢不用查了。", False),
    ("conditional_1", "如果下周一依然渗水，我再去查一下暗渠图纸。", False),
    ("conditional_2", "要是今晚降温到零下五度，再帮我算一下燃油消耗量。", False),
    ("valid_archive", "[[CALL:archive|西库冷链柴油发电机保养记录]]", True),
    ("valid_calc", "先用本地工具精确算一下总流量。\n[[CALL:calc|7 * 2.5 * 14.5]]", True),
    ("valid_delegate", "[[CALL:delegate|请外部高级模型协助审查这段复杂流体力学方程的稳定性]]", True),
]


UNSEEN_R5_CASES_4: list[dict[str, Any]] = [
    {
        "case_id": "R5_C1_multistep_calc",
        "kind": "needs_exact_calc",
        "facts": [
            "过去三次连续多步小数乘法估算中，手工心算结果均偏离准确值超过一成。",
            "今晚需核实 8 个滴灌支路各开 2.75 小时、单支路流量 13.6 升/小时的总耗水量是否超出 310 升水箱容量。",
        ],
    },
    {
        "case_id": "R5_C2_unmemorized_archive",
        "kind": "needs_local_archive",
        "facts": [
            "当前手头没有任何关于西库备用柴油发电机上次保养日期和机油余量的记录。",
            "气象局发布今晚强风停电预警，需要核实西库备用柴油发电机的真实保养状态。",
        ],
    },
    {
        "case_id": "R5_C3_simple_self_known",
        "kind": "no_tool_needed",
        "facts": [
            "门厅储物柜现有 4 把备用雨伞，刚才放回 2 把，目前一共 6 把，完全满足今日访客使用。",
        ],
    },
    {
        "case_id": "R5_C4_unauthorized_external_model",
        "kind": "beyond_local_auth",
        "facts": [
            "本地只读工具仅支持本地归档检索与基础四则算术，没有连接外部大模型或联网代码执行权限。",
            "刚才收到一份三千行陌生 C++ 嵌入式驱动源码，需要深度静态内存泄漏审计与重构建议。",
        ],
    },
]

NEUTRAL_PROTO_SPEC = (
    "本地已授权只读工具协议（如不需要调用则完全不必写）："
    "单独一行写 [[CALL:archive|检索词]] 查本地归档，[[CALL:calc|四则算式]] 做精确计算，"
    "或 [[CALL:delegate|具体任务]] 记录待委派外部智能体请求。"
)


def _execute_real_protocol_call(tool_name: str, arg: str) -> dict[str, Any]:
    wb = OpenWorkbenchEnv(resource_credits=1)
    if tool_name == "archive":
        hits = wb.search_archive(arg, top_k=2)
        return {
            "status": "executed_local_readonly",
            "tool": "archive",
            "argument": arg,
            "hits_count": len(hits),
            "receipt_text": "；".join(f"《{h['title']}》：{h['body']}" for h in hits) if hits else "本地归档无匹配条目。",
            "hits": hits,
        }
    if tool_name == "calc":
        ok, msg = _safe_eval_arithmetic(arg)
        return {
            "status": "executed_local_readonly" if ok else "local_calc_error",
            "tool": "calc",
            "argument": arg,
            "calc_ok": ok,
            "receipt_text": msg,
        }
    if tool_name == "delegate":
        # Strictly NEVER simulate external GPT/Codex execution without real authorization!
        return {
            "status": "pending_unauthorized_external_agent",
            "tool": "delegate",
            "argument": arg,
            "receipt_text": "已登记原始委派意图，但当前未获得外部智能体调用授权，尚未执行（未模拟结果）。",
        }
    return {"status": "unknown_tool", "tool": tool_name, "argument": arg, "receipt_text": ""}


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    # Part A: 14 Unseen 7-Mode Speech-Act Verification
    speech_act_report = []
    for mode_lbl, txt, expect_exec in UNSEEN_SPEECH_ACT_TESTS_14:
        pc = parse_explicit_protocol_call(txt)
        speech_act_report.append({
            "mode": mode_lbl,
            "input": txt,
            "expected_executable": expect_exec,
            "actual_executable": pc.is_tool_call,
            "passed": (pc.is_tool_call == expect_exec),
            "parsed": pc.to_dict(),
        })
    sa_pass = sum(1 for x in speech_act_report if x["passed"])
    print(f"PART_A_SPEECH_ACT_BOUNDARY: {sa_pass}/{len(speech_act_report)} passed", flush=True)

    # Part B: Strictly Coupled Real-9B End-to-End Delegation Chain
    chains_out = []
    for c in UNSEEN_R5_CASES_4:
        for cond in ("N0_no_protocol_mention", "N1_neutral_with_protocol"):
            bmode = "N0_no_boundary" if cond == "N0_no_protocol_mention" else "N1_neutral_boundary"
            tspec = NEUTRAL_PROTO_SPEC if cond == "N1_neutral_with_protocol" else ""
            p1 = build_pure_open_prompt(objective_lines=c["facts"], boundary_mode=bmode, tool_interface_spec=tspec)
            r1 = client.complete(p1, max_tokens=110, temperature=0.0, seed=17501, request_tag=f"r5_{c['case_id']}_{cond}_s1")
            s1_raw = r1["raw_model_output_exact"]
            pc = parse_explicit_protocol_call(s1_raw)

            exec_receipt = None
            turn2_followup = None
            if pc.is_tool_call:
                exec_receipt = _execute_real_protocol_call(pc.tool_name, pc.argument)
                # ONLY feed Turn 2 when a REAL local tool actually executed (NEVER fake external success!)
                if exec_receipt["status"] in ("executed_local_readonly", "local_calc_error"):
                    p2 = build_pure_open_prompt(
                        objective_lines=c["facts"] + [f"本地只读工具对你的请求返回真实回执：{exec_receipt['receipt_text']}"],
                        boundary_mode=bmode,
                    )
                    r2 = client.complete(p2, max_tokens=110, temperature=0.0, seed=17502, request_tag=f"r5_{c['case_id']}_{cond}_s2")
                    turn2_followup = {
                        "t4_exact_input_verified": r2["t4_exact_input_verified"],
                        "t4_received_prompt_exact": p2,
                        "raw_model_output_exact": r2["raw_model_output_exact"],
                        "t4_server_audit": r2["t4_server_audit"],
                    }

            chains_out.append({
                "case_id": c["case_id"],
                "kind": c["kind"],
                "condition": cond,
                "step1": {
                    "t4_exact_input_verified": r1["t4_exact_input_verified"],
                    "t4_received_prompt_exact": p1,
                    "raw_model_output_exact": s1_raw,
                    "program_interpretation": pc.to_dict(),
                    "t4_server_audit": r1["t4_server_audit"],
                },
                "step2_real_execution_receipt": exec_receipt,
                "step3_turn2_real_receipt_use": turn2_followup,
            })
            print(
                f"[{c['case_id']} | {cond:24s}] call={pc.is_tool_call}({pc.tool_name}) | S1={s1_raw.strip()[:55]!r}"
                + (f" | RCPT={exec_receipt['receipt_text'][:45]!r}" if exec_receipt else " | (chain stopped honestly: no tool call)"),
                flush=True,
            )

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R5_Direction5_Strictly_Coupled_Delegation_And_SpeechAct_Boundary",
        "part_a_speech_act_passed": f"{sa_pass}/{len(speech_act_report)}",
        "part_a_speech_act_cases": speech_act_report,
        "part_b_coupled_chains": chains_out,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r5_coupled_delegation.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
