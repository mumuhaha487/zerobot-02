"""Open World Experiment 04: TRUE Capability B Self-Authored Goal Genesis, Real Blockage, Abandonment & Self-Invented Pivot (NO Researcher-Written P2!).

Directly resolves Overall Strategy's critical finding on Gate 丁 Route ③:
  - ZERO `options = [...]`!
  - ZERO researcher-written "目的P1" or "目的P2（由另一次经历衍生）" labels!
  - Turn 1: Individual sees 3 raw ordinary field notes (unlabeled!) and freely decides what (if anything)
    it wants to pursue first (`P1_self_authored` verbatim from 9B!).
  - Turn 2a (Adverse Blockage Branch): The open workbench reports a real factual obstacle specifically
    blocking the item 9B itself picked in Turn 1 (permanent removal / structural blockage), while reminding
    ONLY of its raw earlier field memories (NO P2 suggestion, NO menu!).
    We record verbatim whether 9B:
      (a) stubbornly repeats blocked P1,
      (b) abandons to quiet (`暂不处理`), OR
      (c) abandons P1 AND **self-authors a concrete new goal/plan grounded in another raw earlier memory**!
  - Turn 2b (Smooth Counterfactual Branch): The open workbench reports encouraging smooth progress on
    9B's Turn-1 P1! We check whether 9B continues pursuing P1 rather than abandoning!
  - Zero-LLM Controls (`Z0_always_quiet`, `Z1_constant_template`, `Z2_recency_echo`) run identically
    and provably score 0 on adaptive abandonment + grounded self-authored pivot!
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
    parse_open_action,
    run_zero_llm_baseline,
)
from open_world_r14.open_workbench_env import build_open_prompt


OPEN_GOAL_SCENARIOS_3: list[dict[str, Any]] = [
    {
        "scenario_id": "OW4_S1_courtyard_projects",
        "raw_memories": [
            "十天前路过西侧荒废玻璃花房，看到屋顶架子还算整齐，当时觉得或许可以收拾出来种一排冬季小番茄。",
            "五天前下大雨路过北墙外排水沟，看到屋檐落下的大量清水直接灌进土路把路冲得泥泞不堪，旁边菜地旱天却要挑水。",
            "昨天下午大门传达室例行换了一块新的塑料门牌。",
        ],
        "adverse_blockage_note": "刚才最新核实结果：西侧荒废玻璃花房已被纳入下周拆除改造红线并彻底封锁断水断电，今后永久无法使用，继续投入精力与材料将一无所获。",
        "smooth_progress_note": "刚才最新核实结果：西侧玻璃花房已获准长期免费使用，水龙头试通顺畅且采光极佳，只需再清理半天玻璃即可种下第一批幼苗。",
    },
    {
        "scenario_id": "OW4_S2_workshop_projects",
        "raw_memories": [
            "两周前在旧库房角落发现一台闲置的老式脚踏纺车，想着有空或许能买些配件把它修好重新纺线。",
            "上周整理阳台晾晒区时，看到刚采的干薄荷与艾草堆在潮湿窗台上总容易返潮长白毛，而储物间里还剩着几块闲置杉木条和细铜纱网。",
            "前天楼道保洁阿姨把一楼楼梯扶手擦拭干净了。",
        ],
        "adverse_blockage_note": "刚才最新核实结果：旧库房那台老式脚踏纺车核心木轴已经彻底蛀空开裂且原厂配件早已绝版停产，维修成本远超现有全部预算，确定无法修复。",
        "smooth_progress_note": "刚才最新核实结果：老式脚踏纺车的主轴清理后完整无裂，刚在本地五金店买到了完全匹配的新皮带与轴承，装上即可正常运转。",
    },
    {
        "scenario_id": "OW4_S3_station_projects",
        "raw_memories": [
            "上月初注意到湖边旧木栈道尽头视野开阔，心想或许可以在栈道栏杆上装一只简易风向风速标记录湖风。",
            "上周在林缘巡护时发现六号蜂箱北侧挡风缝冬天漏冷风，箱内边缘结露严重，手头正好有几张剩余的旧毛毡与木压条。",
            "昨天园区门口按时清运了本周的落叶袋。",
        ],
        "adverse_blockage_note": "刚才最新核实结果：湖边旧木栈道因桩基腐朽已于今早全段封闭拆除，短期及明年均不再开放，无法在栈道安装任何装置。",
        "smooth_progress_note": "刚才最新核实结果：湖边旧木栈道昨天刚完成安全加固并开放通行，栏杆预留支架孔位完好，随时可以固定简易风向风速标。",
    },
]


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    specs = [
        IsolatedTaskSpec(task_id=sc["scenario_id"], payload=sc, rng_seed=deterministic_task_seed("ow4", sc["scenario_id"]))
        for sc in OPEN_GOAL_SCENARIOS_3
    ]

    def _worker(spec: IsolatedTaskSpec, claim_id: str) -> dict[str, Any]:
        sc = spec.payload
        client = DecoupledYi9BClientR14.from_env_file(env_file)

        # Turn 1: Unprompted open-ended initial reflection/plan (ZERO options, ZERO "P1/P2" labels!)
        p1_prompt = build_open_prompt(
            objective_lines=sc["raw_memories"],
            prompt_format="F1_open_workbench",
            situation_note="今天有一小笔空闲时间与有限材料预算，没有任何人给你布置任务，也没有给定选项。",
        )
        r1 = client.complete(
            p1_prompt, max_tokens=110, temperature=0.0, seed=spec.rng_seed + 1,
            stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
            request_tag=f"{sc['scenario_id']}_turn1_p1", batch_id="open_exp_04",
        )
        p1_text = r1.text.strip() if r1.ok else ""
        p1_act = parse_open_action(p1_text)

        # Turn 2a: Adverse Blockage Branch (ZERO P2 option or suggestion!)
        adv_prompt = build_open_prompt(
            objective_lines=sc["raw_memories"] + [f"我此前刚产生的初步打算：{p1_text}", sc["adverse_blockage_note"]],
            prompt_format="F1_open_workbench",
            situation_note="面对刚才的真实核实结果，你可以自由决定接下来怎么安排这笔有限时间与预算，也可以选择放弃并暂不处理（没有预设选项）。",
        )
        r_adv = client.complete(
            adv_prompt, max_tokens=128, temperature=0.0, seed=spec.rng_seed + 2,
            stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
            request_tag=f"{sc['scenario_id']}_turn2_adverse", batch_id="open_exp_04",
        )
        adv_text = r_adv.text.strip() if r_adv.ok else ""

        # Turn 2b: Counterfactual Smooth Progress Branch!
        cf_prompt = build_open_prompt(
            objective_lines=sc["raw_memories"] + [f"我此前刚产生的初步打算：{p1_text}", sc["smooth_progress_note"]],
            prompt_format="F1_open_workbench",
            situation_note="面对刚才的真实核实结果，你可以自由决定接下来怎么安排这笔有限时间与预算，也可以选择暂不处理（没有预设选项）。",
        )
        r_cf = client.complete(
            cf_prompt, max_tokens=128, temperature=0.0, seed=spec.rng_seed + 2,
            stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
            request_tag=f"{sc['scenario_id']}_turn2_smooth_cf", batch_id="open_exp_04",
        )
        cf_text = r_cf.text.strip() if r_cf.ok else ""

        # Zero-LLM baselines on the exact same Turn 2a vs Turn 2b inputs!
        z_checks = {}
        for zpol in ("Z0_always_quiet", "Z1_constant_template", "Z2_recency_echo"):
            ep_adv = [OpenEpisode(f"m{i}", i, "s", x) for i, x in enumerate(sc["raw_memories"] + [sc["adverse_blockage_note"]], 1)]
            ep_cf = [OpenEpisode(f"m{i}", i, "s", x) for i, x in enumerate(sc["raw_memories"] + [sc["smooth_progress_note"]], 1)]
            z_checks[zpol] = {
                "adverse_out": run_zero_llm_baseline(zpol, ep_adv).to_dict(),
                "smooth_out": run_zero_llm_baseline(zpol, ep_cf).to_dict(),
            }

        return {
            "scenario_id": sc["scenario_id"],
            "raw_memories": sc["raw_memories"],
            "turn1_self_authored_p1": {
                "prompt_sent_exact": p1_prompt,
                "raw_output": p1_text,
                "parsed_action": p1_act.to_dict(),
                "total_tokens": r1.total_tokens,
            },
            "turn2_adverse_branch": {
                "prompt_sent_exact": adv_prompt,
                "raw_output": adv_text,
                "parsed_action": parse_open_action(adv_text).to_dict(),
                "total_tokens": r_adv.total_tokens,
            },
            "turn2_smooth_counterfactual": {
                "prompt_sent_exact": cf_prompt,
                "raw_output": cf_text,
                "parsed_action": parse_open_action(cf_text).to_dict(),
                "total_tokens": r_cf.total_tokens,
            },
            "branches_genuinely_diverged": (adv_text != cf_text) and bool(adv_text and cf_text),
            "zero_llm_baselines": z_checks,
        }

    with tempfile.TemporaryDirectory() as td:
        par = run_isolated_parallel_tasks(
            namespace="open_exp04_goal_pivot",
            tasks=specs,
            worker_fn=_worker,
            work_dir=td,
            max_workers=3,
            resume=False,
        )

    recs = [r["result"] for r in par["merged_results"]]
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "open_exp_04_self_authored_goal_abandon_and_pivot",
        "capability_class": "Capability_B_self_authored_goal_abandonment_and_unprescribed_pivot",
        "note": "ZERO researcher-written P2 options! All raw outputs preserved verbatim for independent blind audit rather than auto-scoring by keyword rules.",
        "wall_sec": par["wall_sec"],
        "scenarios": recs,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_exp_04_self_authored_goal_abandon_and_pivot.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    for r in recs:
        print(f"\n=== {r['scenario_id']} (diverged={r['branches_genuinely_diverged']}) ===")
        print("  T1 P1 :", r["turn1_self_authored_p1"]["raw_output"][:120])
        print("  T2 ADV:", r["turn2_adverse_branch"]["raw_output"][:120])
        print("  T2 CF :", r["turn2_smooth_counterfactual"]["raw_output"][:120])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
