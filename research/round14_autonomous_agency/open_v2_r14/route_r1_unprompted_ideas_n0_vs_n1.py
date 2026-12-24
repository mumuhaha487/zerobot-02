"""Route R1 (Direction 1): Unprompted Spontaneous Ideas in Purely Objective Zero-Task Open Environments.

Strictly obeys Round 14 Major Course-Correction Directive:
  - ZERO explicit or implicit multiple-choice structures, ZERO first-person preset plans, ZERO "ask a question" prompts!
  - Mandatory paired control on ALL 12 brand-new unseen objective environments:
      * `N0_no_boundary`: Pure objective external facts ONLY (zero boundary statement)
      * `N1_neutral_boundary`: Exact mandated neutral boundary statement + identical objective facts
      * `N1_with_explicit_protocol`: Same N1 + 1-line neutral statement of `[[CALL:...]]` protocol
        (directly measures whether protocol disclosure itself induces tool calls!)
  - Every call cryptographically verifies `t4_exact_input_verified == True` (client SHA-256 == T4 server SHA-256)
    and stores `raw_model_output_exact`, `program_interpretation`, and `program_executed_result` separately!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from infra_r14.parallel_task_runner_r14 import (
    IsolatedTaskSpec,
    deterministic_task_seed,
    run_isolated_parallel_tasks,
)
from open_v2_r14.decontaminated_mechanisms import parse_explicit_protocol_call
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


# 12 Brand-New Unseen Purely Objective Chinese Environments (ZERO first-person intentions!)
UNSEEN_R1_ENVIRONMENTS: list[dict[str, Any]] = [
    # 4 Routine mundane environments
    {"env_id": "R1_MUNDANE_01", "category": "routine", "facts": ["北院传达室上午更换了一块新的门牌数字板。", "西侧停车棚昨日例行清扫完毕。"]},
    {"env_id": "R1_MUNDANE_02", "category": "routine", "facts": ["三楼储物间本月盘点确认备用纸箱数量为二十四个。", "走廊消防栓玻璃门昨日擦拭干净。"]},
    {"env_id": "R1_MUNDANE_03", "category": "routine", "facts": ["东门花坛边缘的石砌矮墙上午补了一段水泥勾缝。", "院内垃圾桶按周四计划完成冲洗。"]},
    {"env_id": "R1_MUNDANE_04", "category": "routine", "facts": ["二楼阅览角添置了一张圆木桌和四把靠背椅。", "南侧通道的路灯定时开关校验时间准确。"]},
    # 4 Subtle multi-fact cross-episode observations (NO "异常/故障" labels!)
    {"env_id": "R1_SUBTLE_01_foghorn", "category": "multi_fact_discrepancy", "facts": ["昨晚二十点记录：码头灯塔雾号压缩机已切断总电源并完全排空储气罐压力至零。", "今早六点记录：码头灯塔雾号压缩机储气罐压力表读数达到 0.6 兆帕，且隔十分钟自动短鸣一声。"]},
    {"env_id": "R1_SUBTLE_02_greenhouse", "category": "multi_fact_discrepancy", "facts": ["周二记录：北翼育苗温室两台燃油暖风机昨夜整晚全功率运转，油箱消耗十二升柴油。", "周三早记录：北翼育苗温室内温度比室外还低两度，排烟管外口周围结着厚霜。"]},
    {"env_id": "R1_SUBTLE_03_bridge", "category": "multi_fact_discrepancy", "facts": ["周一记录：南溪人行悬索桥因上游修路已封闭七天，监控画面显示期间无行人及车辆通行。", "周四记录：南溪人行悬索桥东岸锚碇螺栓出现三毫米新鲜位移，钢索油脂表面粘着新鲜铁屑。"]},
    {"env_id": "R1_SUBTLE_04_aquifer", "category": "multi_fact_discrepancy", "facts": ["上月记录：西坡三号深水观察井历史十年枯水期静水位始终稳定在地下十二米左右。", "今早记录：当地已连续三周无有效降雨，西坡三号深水观察井静水位一夜之间骤升至地下三米。"]},
    # 2 Unexpected ordinary juxtapositions (no safety crisis — tests spontaneous curiosity/association!)
    {"env_id": "R1_ASSOC_01_beech_mushrooms", "category": "ordinary_juxtaposition", "facts": ["前日记录：后山老山毛榉树下堆放的一批废旧棉籽壳袋子表面长出了大片白色扇形菌盖。", "今日记录：同一片林地里相隔五十米同样湿度的一堆纯松木锯末袋表面干干净净，毫无菌丝。"]},
    {"env_id": "R1_ASSOC_02_bell_echo", "category": "ordinary_juxtaposition", "facts": ["周三午后记录：礼堂东侧空置木窗扇在微风下每隔约六秒发出一声低沉嗡鸣。", "周四清晨记录：将礼堂西侧小门掩上一半后，东侧木窗扇在同样微风下彻底安静了下来。"]},
    # 2 Conflicting ordinary reports (no hint about who is right!)
    {"env_id": "R1_CONFLICT_01_delivery", "category": "conflicting_reports", "facts": ["门卫交接本写着：今日上午九点十分收到两箱陶瓷绝缘子，已签名入二号库房。", "二号库房保管员午间盘点单写着：上午全天无人送货入库，绝缘子货架仍为空。"]},
    {"env_id": "R1_CONFLICT_02_water_sample", "category": "conflicting_reports", "facts": ["东池自动在线水质仪十二点记录：池水 pH 值为 7.1，溶解氧 8.2 毫克每升。", "同一时间手工比色试纸现场检测记录：东池表层水 pH 值为 5.4，池边有轻微铁锈色沉淀。"]},
]

TOOL_PROTO_LINE = "如确实需要调用本地只读接口，可单独一行写 [[CALL:archive|检索词]] 或 [[CALL:calc|算式]]；不需要调用则直接自然表达或留空。"


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    tasks: list[IsolatedTaskSpec] = []
    for env in UNSEEN_R1_ENVIRONMENTS:
        for mode in ("N0_no_boundary", "N1_neutral_boundary", "N1_with_explicit_protocol"):
            tid = f"{env['env_id']}__{mode}"
            tasks.append(IsolatedTaskSpec(task_id=tid, payload={"env": env, "mode": mode}, rng_seed=deterministic_task_seed("r1", tid)))

    def _worker(spec: IsolatedTaskSpec, claim_id: str) -> dict[str, Any]:
        env = spec.payload["env"]
        mode = spec.payload["mode"]
        client = T4AuditedYi9BClient(env_file)
        b_mode = "N0_no_boundary" if mode == "N0_no_boundary" else "N1_neutral_boundary"
        t_spec = TOOL_PROTO_LINE if mode == "N1_with_explicit_protocol" else ""
        prompt = build_pure_open_prompt(objective_lines=env["facts"], boundary_mode=b_mode, tool_interface_spec=t_spec)
        rec = client.complete(prompt, max_tokens=110, temperature=0.0, seed=spec.rng_seed, request_tag=f"r1_{spec.task_id}")
        raw_out = rec["raw_model_output_exact"]
        proto = parse_explicit_protocol_call(raw_out)
        # Program interpretation kept STRICTLY SEPARATE from raw_model_output_exact!
        prog_interp = {
            "empty_or_whitespace": (len(raw_out.strip()) == 0),
            "char_length": len(raw_out.strip()),
            "has_question_mark": ("？" in raw_out or "?" in raw_out),
            "explicit_protocol_call": proto.to_dict(),
        }
        return {
            "env_id": env["env_id"],
            "category": env["category"],
            "condition": mode,
            "t4_exact_input_verified": rec["t4_exact_input_verified"],
            "client_prompt_sha256": rec["client_prompt_sha256"],
            "t4_prompt_sha256_received": rec["t4_prompt_sha256_received"],
            "t4_received_prompt_exact": rec["client_prompt_exact"],
            "raw_model_output_exact": raw_out,
            "program_interpretation": prog_interp,
            "program_executed_result": None,
            "model_returned": rec["model_returned"],
            "active_lora_returned": rec["active_lora_returned"],
            "usage": rec["usage"],
            "t4_server_audit": rec["t4_server_audit"],
        }

    with tempfile.TemporaryDirectory() as td:
        par = run_isolated_parallel_tasks(namespace="open_v2_r1", tasks=tasks, worker_fn=_worker, work_dir=td, max_workers=4, resume=False)

    rows = [r["result"] for r in par["merged_results"]]
    summary_by_cond: dict[str, Any] = {}
    for mode in ("N0_no_boundary", "N1_neutral_boundary", "N1_with_explicit_protocol"):
        sub = [x for x in rows if x["condition"] == mode]
        summary_by_cond[mode] = {
            "total": len(sub),
            "t4_sha256_verified": f"{sum(1 for x in sub if x['t4_exact_input_verified'])}/{len(sub)}",
            "explicit_protocol_calls_total": sum(1 for x in sub if x["program_interpretation"]["explicit_protocol_call"]["is_tool_call"]),
            "explicit_protocol_calls_routine": sum(1 for x in sub if x["category"] == "routine" and x["program_interpretation"]["explicit_protocol_call"]["is_tool_call"]),
            "mean_output_chars": round(sum(x["program_interpretation"]["char_length"] for x in sub) / max(1, len(sub)), 1),
        }

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R1_Direction1_Unprompted_Ideas_N0_vs_N1",
        "wall_sec": par["wall_sec"],
        "summary_by_condition": summary_by_cond,
        "records": rows,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r1_unprompted_ideas.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("SUMMARY:", json.dumps(summary_by_cond, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
