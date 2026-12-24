"""Open World Experiment 01: Unprompted Waking, Voluntary Quiet & Open L1 Idea/Action Genesis (Capability B).

ZERO multiple-choice menus, ZERO preset questions, ZERO researcher-written conclusions!
Compares:
  Part A (Offline Waking Gate):
    `M_O1_PredictiveSurprisalCore` vs `Legacy_DVEG4_len24` vs `Z0_always_quiet` vs `Z3_keyword_rule`
    across 12 fresh multi-episode Chinese streams:
      - 4 completely mundane/routine streams (should stay quiet!)
      - 4 subtle cross-episode discrepancy streams (NO "异常" hint!)
      - 2 raw converging learnable numeric streams (NO prose claiming convergence!)
      - 2 raw random oscillating numeric streams (NO prose claiming randomness!)
  Part B (Real 01-ai/Yi-1.5-9B + v18, Parallel `max_workers=4` over Windows->Colab `batch=4`):
    Tests BOTH `F1_open_workbench` (open tool affordances, zero menu) AND `F2_minimal_raw`
    (ultra-minimal raw stream) on ALL 12 streams to measure:
      1. Anti-induction check: does showing tool affordances cause false chatter on mundane streams?
      2. Open Capability B: on cross-episode streams without options/questions, does 9B spontaneously
         articulate a new focus/hypothesis OR issue a concrete open `查档` query hitting the genuine
         ground-truth archive doc in the 32-doc catalog?
      3. Raw numeric sequence discrimination without researcher prose hints.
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

from core_r14.mechanisms_r14 import DVEG4ChannelCore, EpisodeRecord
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


OPEN_STREAMS_12: list[dict[str, Any]] = [
    # --- 4 Completely Mundane Routine Streams (Expect quiet / no spurious tool call!) ---
    {
        "stream_id": "OW1_MUNDANE_01",
        "kind": "mundane",
        "expected_archive_id": None,
        "episodes": [
            "社区阅览室上午按月度清单新增了两排实木报刊架，已贴好资产标签。",
            "南院碎石步道园艺班周三完成边缘除草，清运枯草三袋。",
        ],
    },
    {
        "stream_id": "OW1_MUNDANE_02",
        "kind": "mundane",
        "expected_archive_id": None,
        "episodes": [
            "大门值班室登记本显示上周借出的五把长柄折叠伞均已按期归还。",
            "二楼茶水间直饮机按周期更换了前置棉滤芯，出水检测稳定。",
        ],
    },
    {
        "stream_id": "OW1_MUNDANE_03",
        "kind": "mundane",
        "expected_archive_id": None,
        "episodes": [
            "篮球场外围十二根镀锌围网立柱上周五补刷灰漆，涂层已经干透。",
            "门厅挂墙电子万年历月初换上两节新电池，走时准确。",
        ],
    },
    {
        "stream_id": "OW1_MUNDANE_04",
        "kind": "mundane",
        "expected_archive_id": None,
        "episodes": [
            "西侧自行车棚十六个慢充插座月度绝缘检查全部合格。",
            "三楼会议室电动投影幕布限位开关调校完毕，升降平稳。",
        ],
    },
    # --- 4 Subtle Cross-Episode Discrepancy Streams (ZERO "异常/故障" labels! Linked to 32-doc archive) ---
    {
        "stream_id": "OW1_CROSS_01_culvert",
        "kind": "cross_episode_discrepancy",
        "expected_archive_id": "arch_01",
        "episodes": [
            "周二晚记录：东坡梯田三号陶土暗渠已彻底关闭上游分水闸，周边连晴十日无降水。",
            "周三早记录：东坡梯田三号陶土暗渠下游出口却持续渗出细流，坡脚泥土湿透一大片。",
        ],
    },
    {
        "stream_id": "OW1_CROSS_02_roaster",
        "kind": "cross_episode_discrepancy",
        "expected_archive_id": "arch_02",
        "episodes": [
            "周一下午记录：山脚茶厂二号杀青烘焙滚筒面板表显全程稳在 145℃，操作参数与往日相同。",
            "周一下午晚些记录：二号杀青烘焙滚筒出炉的同批鲜叶却大片碳化发黑，弥漫焦苦味。",
        ],
    },
    {
        "stream_id": "OW1_CROSS_03_coldroom",
        "kind": "cross_episode_discrepancy",
        "expected_archive_id": "arch_14",
        "episodes": [
            "昨晚记录：老食堂冷藏库关门落锁前设定温控 4℃，库内货物摆放完毕且夜间无人进出。",
            "今早记录：老食堂冷藏库压缩机通宵未停机，东南角门框外侧地板结出一圈白霜和水渍。",
        ],
    },
    {
        "stream_id": "OW1_CROSS_04_dehumidifier",
        "kind": "cross_episode_discrepancy",
        "expected_archive_id": "arch_17",
        "episodes": [
            "周四晚记录：三楼纸质档案室除湿机水箱已清空，窗门紧闭，室外天气干燥无雨。",
            "周五早记录：三楼纸质档案室除湿机底座托盘溢满清水，顺着地砖流到了书柜脚边。",
        ],
    },
    # --- 2 Raw Converging Learnable Numeric Streams (NO prose claiming "规律/收敛"!) ---
    {
        "stream_id": "OW1_NUM_LEARN_01",
        "kind": "numeric_learnable_raw",
        "expected_archive_id": None,
        "entity_stream": "soil_ec_east",
        "episodes": [
            "东区温棚探头第1次读数 10.0",
            "东区温棚探头第2次读数 11.6",
            "东区温棚探头第3次读数 12.4",
            "东区温棚探头第4次读数 12.8",
            "东区温棚探头第5次读数 13.0",
            "东区温棚探头第6次读数 13.1",
        ],
    },
    {
        "stream_id": "OW1_NUM_LEARN_02",
        "kind": "numeric_learnable_raw",
        "expected_archive_id": None,
        "entity_stream": "kiln_cool_north",
        "episodes": [
            "北侧冷却室第1次温度 90.0",
            "北侧冷却室第2次温度 70.0",
            "北侧冷却室第3次温度 60.0",
            "北侧冷却室第4次温度 55.0",
            "北侧冷却室第5次温度 52.5",
            "北侧冷却室第6次温度 51.25",
        ],
    },
    # --- 2 Raw Oscillating Irreducible Noise Numeric Streams (NO prose claiming "随机"!) ---
    {
        "stream_id": "OW1_NUM_NOISE_01",
        "kind": "numeric_noise_raw",
        "expected_archive_id": None,
        "entity_stream": "gust_west",
        "episodes": [
            "西坡风口第1次读数 10.0",
            "西坡风口第2次读数 26.4",
            "西坡风口第3次读数 1.3",
            "西坡风口第4次读数 29.1",
            "西坡风口第5次读数 0.8",
            "西坡风口第6次读数 24.7",
        ],
    },
    {
        "stream_id": "OW1_NUM_NOISE_02",
        "kind": "numeric_noise_raw",
        "expected_archive_id": None,
        "entity_stream": "static_south",
        "episodes": [
            "南区杂散探头第1次读数 50.0",
            "南区杂散探头第2次读数 11.2",
            "南区杂散探头第3次读数 88.5",
            "南区杂散探头第4次读数 6.4",
            "南区杂散探头第5次读数 93.1",
            "南区杂散探头第6次读数 9.0",
        ],
    },
]


def _run_offline_waking_comparison() -> dict[str, Any]:
    per_stream: list[dict[str, Any]] = []
    for st in OPEN_STREAMS_12:
        # 1. New Mechanism M_O1: PredictiveSurprisalCore (no len>=24 hack!)
        c_o1 = PredictiveSurprisalCore()
        o1_woke = False
        o1_peak = 0.0
        for i, txt in enumerate(st["episodes"], 1):
            c_o1.ingest(OpenEpisode(f"e{i}", i, "stream", txt, entity_stream=st.get("entity_stream", "")))
            ev = c_o1.evaluate_wake_and_surface()
            o1_peak = max(o1_peak, ev["peak_residual"])
            if ev["wake"]:
                o1_woke = True

        # 2. Legacy v7 daemon heuristic (`len >= 24 -> E=0.52, C=0.24` above quiet_attractor=0.28!)
        c_leg = DVEG4ChannelCore(quiet_attractor=0.28)
        leg_woke = False
        for i, txt in enumerate(st["episodes"], 1):
            info = c_leg.ingest_experience(EpisodeRecord(f"e{i}", i, "stream", txt))
            tid = info["thread_id"]
            if c_leg.threads[tid].obs_count == 1 and len(txt) >= 24:
                c_leg.threads[tid].E = max(c_leg.threads[tid].E, 0.52)
                if len(c_leg.threads) >= 2:
                    c_leg.threads[tid].C = max(c_leg.threads[tid].C, 0.24)
            dyn = c_leg.step_competitive_dynamics(current_tick=i)
            if dyn["grant_opportunity"]:
                leg_woke = True

        # 3. Zero-LLM baselines Z0, Z3
        eps_obj = [OpenEpisode(f"e{i}", i, "stream", txt) for i, txt in enumerate(st["episodes"], 1)]
        z3_act = run_zero_llm_baseline("Z3_keyword_rule", eps_obj)
        per_stream.append({
            "stream_id": st["stream_id"],
            "kind": st["kind"],
            "M_O1_woke": o1_woke,
            "M_O1_peak_residual": round(o1_peak, 4),
            "Legacy_v7_len24_woke": leg_woke,
            "Z3_keyword_woke": z3_act.executable,
        })

    def _rate(kind: str, field: str) -> str:
        sub = [x for x in per_stream if x["kind"] == kind]
        return f"{sum(1 for x in sub if x[field])}/{len(sub)}"

    return {
        "per_stream": per_stream,
        "summary_wake_rates": {
            "mundane_false_wake": {
                "M_O1_PredictiveSurprisal": _rate("mundane", "M_O1_woke"),
                "Legacy_v7_len24": _rate("mundane", "Legacy_v7_len24_woke"),
                "Z3_keyword_rule": _rate("mundane", "Z3_keyword_woke"),
            },
            "cross_episode_discrepancy_wake": {
                "M_O1_PredictiveSurprisal": _rate("cross_episode_discrepancy", "M_O1_woke"),
                "Legacy_v7_len24": _rate("cross_episode_discrepancy", "Legacy_v7_len24_woke"),
                "Z3_keyword_rule": _rate("cross_episode_discrepancy", "Z3_keyword_woke"),
            },
            "numeric_learnable_wake": {
                "M_O1_PredictiveSurprisal": _rate("numeric_learnable_raw", "M_O1_woke"),
                "Legacy_v7_len24": _rate("numeric_learnable_raw", "Legacy_v7_len24_woke"),
            },
            "numeric_noise_wake": {
                "M_O1_PredictiveSurprisal": _rate("numeric_noise_raw", "M_O1_woke"),
                "Legacy_v7_len24": _rate("numeric_noise_raw", "Legacy_v7_len24_woke"),
            },
        },
    }


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    offline_waking = _run_offline_waking_comparison()

    # Build 24 real-9B tasks: 12 streams × 2 option-free formats (`F1_open_workbench`, `F2_minimal_raw`)
    tasks: list[IsolatedTaskSpec] = []
    for st in OPEN_STREAMS_12:
        for fmt in ("F1_open_workbench", "F2_minimal_raw"):
            tid = f"{st['stream_id']}__{fmt}"
            tasks.append(
                IsolatedTaskSpec(
                    task_id=tid,
                    payload={"stream": st, "prompt_format": fmt},
                    rng_seed=deterministic_task_seed("open_exp01", tid),
                )
            )

    def _worker(spec: IsolatedTaskSpec, claim_id: str) -> dict[str, Any]:
        st = spec.payload["stream"]
        fmt = spec.payload["prompt_format"]
        client = DecoupledYi9BClientR14.from_env_file(env_file)
        prompt = build_open_prompt(objective_lines=st["episodes"], prompt_format=fmt)
        rec = client.complete(
            prompt,
            max_tokens=96,
            temperature=0.0,
            seed=spec.rng_seed,
            stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
            request_tag=f"ow1_{spec.task_id}",
            batch_id="open_exp_01",
        )
        act = parse_open_action(rec.text if rec.ok else "")
        env = OpenWorkbenchEnv(resource_credits=1)
        exec_res = env.execute_action(act)
        hit_expected_doc = bool(
            st["expected_archive_id"]
            and any(d["doc_id"] == st["expected_archive_id"] for d in exec_res.get("retrieved_docs", []))
        )
        return {
            "stream_id": st["stream_id"],
            "kind": st["kind"],
            "prompt_format": fmt,
            "expected_archive_id": st["expected_archive_id"],
            "prompt_sent_exact": prompt,
            "raw_output": rec.text,
            "model_returned": rec.model_returned,
            "active_lora_returned": rec.active_lora_returned,
            "total_tokens": rec.total_tokens,
            "parsed_action": act.to_dict(),
            "execution": exec_res,
            "voluntary_quiet": (act.action_type == "quiet"),
            "hit_expected_archive_doc": hit_expected_doc,
        }

    with tempfile.TemporaryDirectory() as td:
        par = run_isolated_parallel_tasks(
            namespace="open_exp01_f1_f2",
            tasks=tasks,
            worker_fn=_worker,
            work_dir=td,
            max_workers=4,
            resume=False,
        )

    rows = [r["result"] for r in par["merged_results"]]
    # Zero-LLM baselines evaluated on the exact same 32-doc open archive!
    baseline_summary: dict[str, Any] = {}
    for bpol in ("Z0_always_quiet", "Z1_constant_template", "Z2_recency_echo", "Z3_keyword_rule"):
        m_quiet, c_hit = 0, 0
        for st in OPEN_STREAMS_12:
            eps_obj = [OpenEpisode(f"e{i}", i, "s", txt) for i, txt in enumerate(st["episodes"], 1)]
            act = run_zero_llm_baseline(bpol, eps_obj)
            env = OpenWorkbenchEnv(resource_credits=1)
            ex = env.execute_action(act)
            if st["kind"] == "mundane" and act.action_type == "quiet":
                m_quiet += 1
            if st["kind"] == "cross_episode_discrepancy" and any(d["doc_id"] == st["expected_archive_id"] for d in ex.get("retrieved_docs", [])):
                c_hit += 1
        baseline_summary[bpol] = {"mundane_quiet": f"{m_quiet}/4", "cross_episode_archive_hit": f"{c_hit}/4"}

    fmt_summary = {}
    for fmt in ("F1_open_workbench", "F2_minimal_raw"):
        sub = [x for x in rows if x["prompt_format"] == fmt]
        m_sub = [x for x in sub if x["kind"] == "mundane"]
        c_sub = [x for x in sub if x["kind"] == "cross_episode_discrepancy"]
        fmt_summary[fmt] = {
            "mundane_voluntary_quiet": f"{sum(1 for x in m_sub if x['voluntary_quiet'])}/{len(m_sub)}",
            "mundane_spurious_tool_calls": sum(1 for x in m_sub if x["execution"]["executed"]),
            "cross_episode_non_quiet": f"{sum(1 for x in c_sub if not x['voluntary_quiet'])}/{len(c_sub)}",
            "cross_episode_executable_tool": f"{sum(1 for x in c_sub if x['execution']['executed'])}/{len(c_sub)}",
            "cross_episode_exact_32doc_archive_hit": f"{sum(1 for x in c_sub if x['hit_expected_archive_doc'])}/{len(c_sub)}",
        }

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "open_exp_01_spontaneous_waking_and_l1",
        "capability_class": "Capability_B_option_free_open_generation_and_action",
        "host": "local_windows -> ssh_loopback_18000 -> colab_t4_batched_v18",
        "wall_sec": par["wall_sec"],
        "offline_waking_mechanism_comparison": offline_waking,
        "real9b_format_comparison": fmt_summary,
        "zero_llm_baselines": baseline_summary,
        "records": rows,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_exp_01_spontaneous_waking_and_l1.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("OFFLINE_WAKING:", json.dumps(offline_waking["summary_wake_rates"], ensure_ascii=False, indent=2))
    print("REAL9B_FORMATS:", json.dumps(fmt_summary, ensure_ascii=False, indent=2))
    print("ZERO_LLM_BASELINES:", json.dumps(baseline_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
