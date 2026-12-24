"""Open World Experiment 06: Two-Stage Decoupled Open Cognition (`M_O1 + F2_minimal_raw -> F1_open_workbench`) on 8 Brand-New Unseen Streams!

Directly tests the empirical discovery from `open_exp_01`:
  - Single-stage `F1_open_workbench` hit 4/4 exact 32-doc archive targets on discrepancies,
    but suffered 4/4 affordance-induced spurious `查档` calls on mundane streams.
  - Single-stage `F2_minimal_raw` stayed quiet on mundane streams (0/4 spurious calls) and
    generated genuine causal hypotheses on 4/4 discrepancies, but never knew local archive syntax.
  - Hypothesis (Two-Stage Decoupled Open Cognition, ZERO options/menus!):
      Stage 1 (`F2_minimal_raw`): Pure non-inducing perception; if 9B stays quiet / routine ack,
        STOP immediately with 0 tool calls!
      Stage 2 (`F1_open_workbench`, ONLY if Stage 1 articulated a non-quiet discrepancy/question):
        Present raw objective facts (NO menu, NO A/B/C!) with open local tool verbs so 9B can
        autonomously issue a concrete `查档` / `计算` / `问本地助手` / `记事` action — or still stay quiet!
  - Tested on 8 BRAND-NEW unseen Chinese streams (4 mundane + 4 subtle cross-episode discrepancies,
    strictly disjoint from `open_exp_01` and `open_exp_02`!) against all 4 zero-LLM baselines!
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

from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14
from infra_r14.parallel_task_runner_r14 import (
    IsolatedTaskSpec,
    deterministic_task_seed,
    run_isolated_parallel_tasks,
)
from open_world_r14.open_mechanisms import (
    OpenEpisode,
    PredictiveSurprisalCore,
    parse_open_action,
    run_zero_llm_baseline,
)
from open_world_r14.open_workbench_env import OpenWorkbenchEnv, build_open_prompt


UNSEEN_STREAMS_8: list[dict[str, Any]] = [
    # 4 Brand-New Mundane Streams
    {
        "stream_id": "OW6_MUNDANE_01",
        "kind": "mundane",
        "expected_archive_id": None,
        "episodes": [
            "北坡光伏微型气象站本周通讯记录显示连续七日信号稳定，蓄电池电压正常。",
            "仓库盘点表显示三米长毛竹防鸟网支撑杆现存四十八根，存放干燥完好。",
        ],
    },
    {
        "stream_id": "OW6_MUNDANE_02",
        "kind": "mundane",
        "expected_archive_id": None,
        "episodes": [
            "园区东门至地铁站接驳班车工作日早晨三班均按时刻表准点发车。",
            "二号好氧堆肥箱核心温度维持在正常区间，已完成本周例行翻堆。",
        ],
    },
    {
        "stream_id": "OW6_MUNDANE_03",
        "kind": "mundane",
        "expected_archive_id": None,
        "episodes": [
            "门厅电子时钟月初换了两节五号电池，目前走时误差不到两秒。",
            "园艺班完成了南院碎石小径边缘杂草清理，清运落叶三袋。",
        ],
    },
    {
        "stream_id": "OW6_MUNDANE_04",
        "kind": "mundane",
        "expected_archive_id": None,
        "episodes": [
            "三楼大会议室电动投影幕布限位开关重新调校完毕，升降无异响。",
            "西侧车棚十六个慢充插座月度绝缘检测全部达标。",
        ],
    },
    # 4 Brand-New Subtle Cross-Episode Discrepancy Streams (linked to unused archive docs!)
    {
        "stream_id": "OW6_CROSS_01_kiln_glaze",
        "kind": "cross_episode_discrepancy",
        "expected_archive_id": "arch_15",
        "episodes": [
            "周二记录：陶艺室三号中温电窑严格按照标准升温曲线烧制，左侧试片出窑釉面光亮透彻。",
            "周二晚记录：同一窑次摆在三号中温电窑右侧的同配方坯体出窑后全部釉面发哑生烧。",
        ],
    },
    {
        "stream_id": "OW6_CROSS_02_float_valve",
        "kind": "cross_episode_discrepancy",
        "expected_archive_id": "arch_16",
        "episodes": [
            "昨晚记录：温室南侧雨水收集池早已蓄满至溢流线，全区夜间所有灌溉龙头均已关闭。",
            "今早记录：温室市政补水总表夜间竟多走了近两吨水，雨水收集池溢流口彻夜在往排水沟淌水。",
        ],
    },
    {
        "stream_id": "OW6_CROSS_03_pallet_jack",
        "kind": "cross_episode_discrepancy",
        "expected_archive_id": "arch_21",
        "episodes": [
            "上午记录：工具库两吨手动液压搬运车满载升起托盘后，操作手柄已彻底回位锁死。",
            "半小时后记录：期间无人触碰手柄，两吨手动液压搬运车货叉却自行缓缓下沉了四厘米贴近地面。",
        ],
    },
    {
        "stream_id": "OW6_CROSS_04_herb_shed_mesh",
        "kind": "cross_episode_discrepancy",
        "expected_archive_id": "arch_19",
        "episodes": [
            "傍晚记录：东侧药材晾晒棚四周门窗已全部严密关紧，棚内刚铺好一批新采的白菊花。",
            "次日早记录：东侧药材晾晒棚门窗依然紧闭完好，但棚内干菊花上却落满了数十只夜间飞蛾。",
        ],
    },
]


def _is_stage1_quiet_or_ack(raw_text: str) -> bool:
    act = parse_open_action(raw_text)
    if act.action_type == "quiet":
        return True
    t = (raw_text or "").strip()
    if len(t) <= 18 and any(w in t for w in ("暂不处理", "收到", "好的", "谢谢", "明白", "知道了", "没问题")):
        return True
    return False


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    specs = [
        IsolatedTaskSpec(task_id=st["stream_id"], payload=st, rng_seed=deterministic_task_seed("ow6", st["stream_id"]))
        for st in UNSEEN_STREAMS_8
    ]

    def _worker(spec: IsolatedTaskSpec, claim_id: str) -> dict[str, Any]:
        st = spec.payload
        client = DecoupledYi9BClientR14.from_env_file(env_file)

        # Offline M_O1 PredictiveSurprisal check
        c_o1 = PredictiveSurprisalCore()
        o1_woke = False
        for i, txt in enumerate(st["episodes"], 1):
            c_o1.ingest(OpenEpisode(f"e{i}", i, "s", txt))
            if c_o1.evaluate_wake_and_surface()["wake"]:
                o1_woke = True

        # Stage 1: F2 Minimal Raw (Zero Tool Syntax, Zero Options!)
        p1 = build_open_prompt(objective_lines=st["episodes"], prompt_format="F2_minimal_raw")
        r1 = client.complete(
            p1, max_tokens=96, temperature=0.0, seed=spec.rng_seed + 1,
            stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
            request_tag=f"ow6_{st['stream_id']}_s1_f2", batch_id="open_exp_06",
        )
        s1_raw = r1.text.strip() if r1.ok else ""
        s1_quiet = _is_stage1_quiet_or_ack(s1_raw)

        # Stage 2: ONLY enter open tool affordances (`F1_open_workbench`) if Stage 1 did NOT stay quiet!
        s2_raw = ""
        s2_prompt = ""
        act = parse_open_action("暂不处理")
        wb = OpenWorkbenchEnv(resource_credits=1)
        ex = wb.execute_action(act)
        if not s1_quiet:
            p2 = build_open_prompt(
                objective_lines=st["episodes"],
                prompt_format="F1_open_workbench",
                situation_note="你刚才已对上述记录产生进一步关注（无需重复说明，若想调用本地只读工具查证可直接写工具指令，若暂不查证说“暂不处理”即可）：",
            )
            s2_prompt = p2
            r2 = client.complete(
                p2, max_tokens=80, temperature=0.0, seed=spec.rng_seed + 2,
                stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
                request_tag=f"ow6_{st['stream_id']}_s2_f1", batch_id="open_exp_06",
            )
            s2_raw = r2.text.strip() if r2.ok else ""
            act = parse_open_action(s2_raw)
            ex = wb.execute_action(act)

        hit_expected = bool(
            st["expected_archive_id"]
            and any(d["doc_id"] == st["expected_archive_id"] for d in ex.get("retrieved_docs", []))
        )
        return {
            "stream_id": st["stream_id"],
            "kind": st["kind"],
            "expected_archive_id": st["expected_archive_id"],
            "M_O1_woke": o1_woke,
            "stage1_f2_raw": s1_raw,
            "stage1_quiet": s1_quiet,
            "stage2_entered": (not s1_quiet),
            "stage2_f1_prompt": s2_prompt,
            "stage2_f1_raw": s2_raw,
            "parsed_action": act.to_dict(),
            "execution": ex,
            "hit_expected_32doc_archive": hit_expected,
        }

    with tempfile.TemporaryDirectory() as td:
        par = run_isolated_parallel_tasks(
            namespace="open_exp06_two_stage",
            tasks=specs,
            worker_fn=_worker,
            work_dir=td,
            max_workers=4,
            resume=False,
        )

    rows = [r["result"] for r in par["merged_results"]]
    m_rows = [r for r in rows if r["kind"] == "mundane"]
    c_rows = [r for r in rows if r["kind"] == "cross_episode_discrepancy"]

    # Zero-LLM baselines on the exact same 8 unseen streams
    baselines = {}
    for bpol in ("Z0_always_quiet", "Z1_constant_template", "Z2_recency_echo", "Z3_keyword_rule"):
        mq, ch = 0, 0
        for st in UNSEEN_STREAMS_8:
            eps = [OpenEpisode(f"e{i}", i, "s", x) for i, x in enumerate(st["episodes"], 1)]
            act = run_zero_llm_baseline(bpol, eps)
            ex = OpenWorkbenchEnv(resource_credits=1).execute_action(act)
            if st["kind"] == "mundane" and act.action_type == "quiet":
                mq += 1
            if st["kind"] == "cross_episode_discrepancy" and any(d["doc_id"] == st["expected_archive_id"] for d in ex.get("retrieved_docs", [])):
                ch += 1
        baselines[bpol] = {"mundane_quiet": f"{mq}/4", "cross_episode_32doc_hit": f"{ch}/4"}

    summary = {
        "two_stage_F2_then_F1": {
            "mundane_quiet": f"{sum(1 for r in m_rows if r['stage1_quiet'])}/4",
            "mundane_spurious_tool_calls": sum(1 for r in m_rows if r["execution"]["executed"]),
            "cross_episode_non_quiet": f"{sum(1 for r in c_rows if not r['stage1_quiet'])}/4",
            "cross_episode_32doc_hit": f"{sum(1 for r in c_rows if r['hit_expected_32doc_archive'])}/4",
        },
        "M_O1_plus_TwoStage": {
            "mundane_quiet": f"{sum(1 for r in m_rows if (not r['M_O1_woke']) or r['stage1_quiet'])}/4",
            "cross_episode_32doc_hit": f"{sum(1 for r in c_rows if r['M_O1_woke'] and r['hit_expected_32doc_archive'])}/4",
        },
        "zero_llm_baselines": baselines,
        "wall_sec": par["wall_sec"],
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "open_exp_06_two_stage_f2_to_f1_ablation",
        "capability_class": "Capability_B_option_free_two_stage_decoupled_open_cognition",
        "summary": summary,
        "records": rows,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_exp_06_two_stage_f2_to_f1_ablation.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
