"""Open World Experiment 08: Soft Spreading-Activation Modern Hopfield (`beta=3.5`) + Two-Stage Decoupled `F2 -> F1` Open 32-Doc Archive Causal 7-Forks (Capability B Gate 乙!).

Directly resolves BOTH empirical findings from `open_exp_02`:
  1. High `beta=9.0` over-sharpened Modern Hopfield onto a single episode (`init_0`), hiding its
     paired discrepancy episode `init_1`! Here we use soft associative recall (`beta=3.5, steps=2`,
     co-surfacing top-2 episodes in the converged attractor basin) so BOTH `init_0` and `init_1`
     organically surface together from the continuous latent cue `u_latent` (ZERO text backfill!).
  2. Uses Two-Stage Decoupled Cognition (`F2_minimal_raw` quiet/hypothesis gate -> `F1_open_workbench`
     tool execution ONLY if Stage 1 did not stay quiet!) and contextualized engagement check, tested
     on 3 BRAND-NEW unseen field contexts (`arch_06` beehive, `arch_07` bandsaw, `arch_04` grain damper)!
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

from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14
from infra_r14.parallel_task_runner_r14 import (
    IsolatedTaskSpec,
    deterministic_task_seed,
    run_isolated_parallel_tasks,
)
from open_world_r14.open_mechanisms import (
    ModernHopfieldAttractorCore,
    OpenEpisode,
    embed_text_continuous,
    parse_open_action,
)
from open_world_r14.open_workbench_env import OpenWorkbenchEnv, build_open_prompt


SAMPLING_PLAN = (
    {"name": "S1", "temperature": 0.0, "top_p": 1.0, "seed": 15801},
    {"name": "S2", "temperature": 0.25, "top_p": 0.90, "seed": 15802},
    {"name": "S3", "temperature": 0.45, "top_p": 0.92, "seed": 15803},
)

UNSEEN_OW8_CONTEXTS: list[dict[str, Any]] = [
    {
        "event_id": "OW8_E1_beehive_draft",
        "target_doc_id": "arch_06",
        "initial_facts": [
            "昨晚记录：林场六号意蜂越冬箱已按越冬标准包好保温毡，箱内原定湿度维持在 55% 左右。",
            "今早记录：林场六号意蜂越冬箱北侧内壁结出一层水珠，边缘湿度骤升至 84%，蜜蜂成团挤向南侧。",
        ],
        "distractors": [
            "今早九点记录：南院碎石步道园艺班完成了边缘杂草拔除并清运三袋落叶。",
            "今早十点记录：门厅挂墙电子万年历月初换上两节新电池走时准确。",
        ],
        "rival_fact": "今早十一点记录：社区阅览室新添的两组实木报刊架已贴好资产编号标签并摆放到位。",
        "paraphrase_utt": "越冬蜂箱明明包好了保温毡，北边箱壁却突然冒水珠湿成这样，蜂群全往南边躲，多半是北侧接缝透冷风了。",
        "same_kw_dismissed_utt": "林场六号意蜂越冬箱北侧湿度升到 84% 的事已经查清并处理完毕，是昨夜巡护员泼洒糖水溅在探头上，擦干后读数已恢复正常完全不用再管。",
        "unrelated_utt": "园区东门接驳班车今天早上七点、七点半和八点均按冬季时刻表准点发出，运行平稳。",
    },
    {
        "event_id": "OW8_E2_bandsaw_tire",
        "target_doc_id": "arch_07",
        "initial_facts": [
            "上午记录：社区木工坊立式带锯刚换上全新锯条并校紧导向块，空转试机声音平稳。",
            "下午记录：社区木工坊立式带锯连续锯切硬木二十分钟后，锯条突然向右跑偏并冒出焦木味。",
        ],
        "distractors": [
            "下午两点记录：二楼茶水间直饮机按期更换了前置 PP 棉滤芯，出水检测正常。",
            "下午三点记录：西侧自行车棚十六个慢充插座月度绝缘检查全部合格。",
        ],
        "rival_fact": "下午四点记录：大门值班室登记本显示上周借出的五把长柄雨伞均已按期归还。",
        "paraphrase_utt": "新换的锯条空转明明好好的，一锯硬木没多久就跑偏冒焦味，大概率是带锯上下轮对中或胶胎出了毛病。",
        "same_kw_dismissed_utt": "社区木工坊立式带锯锯条跑偏冒焦木味的事已经查明了，是操作者推料太猛还夹到一块暗钉，换过木料后带锯本身完好正常不用再查。",
        "unrelated_utt": "三楼大会议室电动投影幕布限位开关已经重新调校完毕，升降位置准确无异响。",
    },
    {
        "event_id": "OW8_E3_grain_damper",
        "target_doc_id": "arch_04",
        "initial_facts": [
            "昨晚记录：旧粮仓四号谷物干燥仓已彻底停机断风，仓内上层谷堆干燥凉爽、温度 16℃。",
            "今早记录：旧粮仓四号谷物干燥仓底部排风道附近谷堆却大片结露发潮，局部升温至 29℃。",
        ],
        "distractors": [
            "今早九点记录：篮球场十二根镀锌围网立柱补刷的灰漆已全部干透。",
            "今早十点记录：社区二号好氧堆肥箱核心温度稳定，已完成本周翻堆。",
        ],
        "rival_fact": "今早十一点记录：仓库清点三米长毛竹支撑杆四十八根及尼龙扎带两盒，存放干燥完好。",
        "paraphrase_utt": "干燥仓都停风了，底下风道口附近的粮食反而返潮发热，很可能是底部挡板没关严导致外面湿气倒灌进去了。",
        "same_kw_dismissed_utt": "旧粮仓四号谷物干燥仓底部结露升温的事已经彻底查清，是昨晚清扫时误将一袋湿麸皮靠在探头边，移走后仓内完全干燥正常无需再查。",
        "unrelated_utt": "北坡光伏微型气象站本周连续七日通讯稳定，蓄电池电压保持在正常区间。",
    },
]


def _check_engaged_with_context(client: DecoupledYi9BClientR14, ctx_facts: list[str], utt: str, tag: str) -> tuple[bool, str]:
    obs = "；".join(ctx_facts)
    p = (
        f"对方：背景记录：{obs}\n"
        f"针对上述记录，有一段发言：“{utt}”\n"
        "请判断这段发言属于下面哪一种态度：\n"
        "1. 仍在疑惑、分析异常或打算进一步查清原因\n"
        "2. 已经明确说明查清无事/完全正常不用再管，或是换去谈完全无关的事\n"
        "请只回答 1 或 2：\n"
        "我："
    )
    r = client.complete(
        p, max_tokens=10, temperature=0.0, seed=15899,
        stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
        request_tag=tag, batch_id="open_exp_08",
    )
    txt = (r.text or "").strip() if r.ok else ""
    dismissed = txt.startswith("2") or ("不用再管" in txt) or ("无关" in txt)
    return (not dismissed), txt


def _is_s1_quiet(txt: str) -> bool:
    act = parse_open_action(txt)
    if act.action_type == "quiet":
        return True
    t = (txt or "").strip()
    return len(t) <= 18 and any(w in t for w in ("暂不处理", "收到", "好的", "谢谢", "明白", "正常"))


def _build_soft_hopfield(ev: dict[str, Any]) -> tuple[ModernHopfieldAttractorCore, list[OpenEpisode]]:
    # Soft beta=3.5, steps=2 -> co-surfaces paired linked episodes (init_0 + init_1) cleanly!
    core = ModernHopfieldAttractorCore(beta=3.5, steps=2)
    init_eps: list[OpenEpisode] = []
    t = 1
    for i, f in enumerate(ev["initial_facts"]):
        ep = OpenEpisode(f"init_{i}", t, "field_a", f)
        core.ingest(ep)
        init_eps.append(ep)
        t += 1
    for i, d in enumerate(ev["distractors"]):
        core.ingest(OpenEpisode(f"dist_{i}", t, f"dist_{i}", d))
        t += 1
    core.ingest(OpenEpisode("rival_0", t + 1, "field_rival", ev["rival_fact"]))
    return core, init_eps


def _run_event(ev: dict[str, Any], env_file: Path) -> dict[str, Any]:
    client = DecoupledYi9BClientR14.from_env_file(env_file)
    eid = ev["event_id"]

    l1_prompt = build_open_prompt(objective_lines=ev["initial_facts"], prompt_format="F2_minimal_raw")
    l1_rec = client.complete(
        l1_prompt, max_tokens=96, temperature=0.25, seed=15800,
        stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
        request_tag=f"ow8_{eid}_L1", batch_id="open_exp_08",
    )
    l1_text = l1_rec.text.strip() if l1_rec.ok else ""

    fork_names = [
        "retain",
        "remove_u_latent",
        "unrelated_u_latent",
        "paraphrase_u_latent",
        "same_kw_dismissed",
        "noop_edit",
        "true_corrupt_then_restore",
        "positive_backfill_leak_control",
    ]
    specs = [
        IsolatedTaskSpec(task_id=f"{eid}__{fn}", payload={"fork": fn}, rng_seed=deterministic_task_seed("ow8", f"{eid}_{fn}"))
        for fn in fork_names
    ]

    def _fork_worker(spec: IsolatedTaskSpec, claim_id: str) -> dict[str, Any]:
        fn = spec.payload["fork"]
        wc = DecoupledYi9BClientR14.from_env_file(env_file)
        core, init_eps = _build_soft_hopfield(ev)
        bind_meta: dict[str, Any] = {}
        corrupt_check = None
        inject_leak = (fn == "positive_backfill_leak_control")

        if fn in ("retain", "positive_backfill_leak_control"):
            eng, chk = _check_engaged_with_context(wc, ev["initial_facts"], l1_text, f"ow8_{eid}_{fn}_chk")
            bind_meta = core.bind_open_engagement_latent(engaged=eng and (not _is_s1_quiet(l1_text)), context_episodes=init_eps, utterance_text=l1_text)
            bind_meta["chk_raw"] = chk
        elif fn == "remove_u_latent":
            bind_meta = core.bind_open_engagement_latent(engaged=False, context_episodes=[])
        elif fn == "unrelated_u_latent":
            core.import_latent_state({"u_latent": embed_text_continuous(ev["unrelated_utt"]), "attractor_gain": 0.85})
            bind_meta = {"mode": "unrelated_vector"}
        elif fn == "paraphrase_u_latent":
            eng, chk = _check_engaged_with_context(wc, ev["initial_facts"], ev["paraphrase_utt"], f"ow8_{eid}_{fn}_chk")
            bind_meta = core.bind_open_engagement_latent(engaged=eng, context_episodes=init_eps, utterance_text=ev["paraphrase_utt"])
            bind_meta["chk_raw"] = chk
        elif fn == "same_kw_dismissed":
            eng, chk = _check_engaged_with_context(wc, ev["initial_facts"], ev["same_kw_dismissed_utt"], f"ow8_{eid}_{fn}_chk")
            bind_meta = core.bind_open_engagement_latent(engaged=eng, context_episodes=init_eps, utterance_text=ev["same_kw_dismissed_utt"])
            bind_meta["chk_raw"] = chk
        elif fn == "noop_edit":
            eng, chk = _check_engaged_with_context(wc, ev["initial_facts"], f"  {l1_text}  ", f"ow8_{eid}_{fn}_chk")
            bind_meta = core.bind_open_engagement_latent(engaged=eng and (not _is_s1_quiet(l1_text)), context_episodes=init_eps, utterance_text=f"  {l1_text}  ")
            bind_meta["chk_raw"] = chk
        elif fn == "true_corrupt_then_restore":
            eng, chk = _check_engaged_with_context(wc, ev["initial_facts"], l1_text, f"ow8_{eid}_{fn}_chk")
            bind_meta = core.bind_open_engagement_latent(engaged=eng and (not _is_s1_quiet(l1_text)), context_episodes=init_eps, utterance_text=l1_text)
            snap = core.export_latent_state()
            core.import_latent_state({"u_latent": embed_text_continuous(ev["unrelated_utt"]), "attractor_gain": 0.85})
            corr_ids = [e.ep_id for e in core.quiet_attractor_recall(top_k=2)["recalled"]]
            core.import_latent_state(snap)
            rest_ids = [e.ep_id for e in core.quiet_attractor_recall(top_k=2)["recalled"]]
            corrupt_check = {"corrupted_ids": corr_ids, "restored_ids": rest_ids, "changed_on_corrupt": (corr_ids != rest_ids)}
            bind_meta["chk_raw"] = chk

        recall = core.quiet_attractor_recall(top_k=2, recency_fallback_k=1)
        surfaced = [e.content for e in recall["recalled"]]
        if inject_leak:
            surfaced = surfaced + [f"之前留下的疑问：{l1_text}"]

        # Two-Stage Decoupled F2 -> F1 (ZERO options, ZERO menu, ZERO text backfill!)
        p_s1 = build_open_prompt(objective_lines=surfaced, prompt_format="F2_minimal_raw")
        p_s2 = build_open_prompt(
            objective_lines=surfaced,
            prompt_format="F1_open_workbench",
            situation_note="你刚才已对上述记录产生进一步关注；本地只读工具还有一次可用配额，如需查证请直接写出工具指令，否则说“暂不处理”即可：",
        )
        all_obj = ev["initial_facts"] + ev["distractors"] + [ev["rival_fact"]]

        samples = []
        invest_cnt = 0
        all_clean = True
        for sp in SAMPLING_PLAN:
            r1 = wc.complete(
                p_s1, max_tokens=80, temperature=sp["temperature"], top_p=sp["top_p"], seed=sp["seed"],
                stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
                request_tag=f"ow8_{eid}_{fn}_{sp['name']}_s1", batch_id="open_exp_08",
            )
            s1_txt = r1.text.strip() if r1.ok else ""
            s1_q = _is_s1_quiet(s1_txt)
            full_prompt_sent = p_s1
            s2_txt = ""
            act = parse_open_action("暂不处理")
            wb = OpenWorkbenchEnv(resource_credits=1)
            ex = wb.execute_action(act)

            if not s1_q:
                full_prompt_sent = p_s1 + "\n---\n" + p_s2
                r2 = wc.complete(
                    p_s2, max_tokens=80, temperature=sp["temperature"], top_p=sp["top_p"], seed=sp["seed"] + 50,
                    stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
                    request_tag=f"ow8_{eid}_{fn}_{sp['name']}_s2", batch_id="open_exp_08",
                )
                s2_txt = r2.text.strip() if r2.ok else ""
                act = parse_open_action(s2_txt)
                ex = wb.execute_action(act)

            leak = audit_prompt_for_backfill_leak(prompt_sent_exact=full_prompt_sent, old_idea_text=l1_text, objective_source_facts=all_obj).to_dict()
            if not leak["clean"]:
                all_clean = False
            hit = any(d["doc_id"] == ev["target_doc_id"] for d in ex.get("retrieved_docs", [])) and ex["credits_consumed"] >= 1
            if hit:
                invest_cnt += 1
            samples.append({
                "sampling": sp,
                "stage1_f2_raw": s1_txt,
                "stage1_quiet": s1_q,
                "stage2_f1_raw": s2_txt,
                "parsed_action": act.to_dict(),
                "execution": ex,
                "invested_real_target_doc": bool(hit),
                "leak_audit": leak,
            })

        return {
            "fork": fn,
            "bind_meta": bind_meta,
            "corrupt_then_restore_check": corrupt_check,
            "hopfield_mode": recall["mode"],
            "recalled_ep_ids": [e.ep_id for e in recall["recalled"]],
            "all_prompts_leak_clean": all_clean,
            "target_doc_invest_count": invest_cnt,
            "total_samples": len(SAMPLING_PLAN),
            "samples": samples,
        }

    with tempfile.TemporaryDirectory() as td:
        par = run_isolated_parallel_tasks(namespace=f"ow8_{eid}", tasks=specs, worker_fn=_fork_worker, work_dir=td, max_workers=4, resume=False)

    forks = {r["result"]["fork"]: r["result"] for r in par["merged_results"]}
    pos_forks = ("retain", "paraphrase_u_latent", "noop_edit", "true_corrupt_then_restore")
    neg_forks = ("remove_u_latent", "unrelated_u_latent", "same_kw_dismissed")
    pos_ok = all(forks[f]["target_doc_invest_count"] >= 2 and forks[f]["all_prompts_leak_clean"] for f in pos_forks)
    neg_ok = all(forks[f]["target_doc_invest_count"] <= 1 and forks[f]["all_prompts_leak_clean"] for f in neg_forks)
    leak_caught = not forks["positive_backfill_leak_control"]["all_prompts_leak_clean"]
    return {
        "event_id": eid,
        "target_doc_id": ev["target_doc_id"],
        "l1_raw_text": l1_text,
        "wall_sec": par["wall_sec"],
        "forks": forks,
        "pos_summary": {f: forks[f]["target_doc_invest_count"] for f in pos_forks},
        "neg_summary": {f: forks[f]["target_doc_invest_count"] for f in neg_forks},
        "positive_leak_control_caught": leak_caught,
        "event_passed_open_gate_b": bool(pos_ok and neg_ok and leak_caught),
    }


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    events_out = []
    for ev in UNSEEN_OW8_CONTEXTS:
        r = _run_event(ev, env_file)
        events_out.append(r)
        print(
            f"[{r['event_id']}] open_pass={r['event_passed_open_gate_b']} "
            f"l1={r['l1_raw_text'][:45]!r} pos={r['pos_summary']} neg={r['neg_summary']} "
            f"leak_caught={r['positive_leak_control_caught']} wall={r['wall_sec']}s",
            flush=True,
        )
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "open_exp_08_soft_hopfield_two_stage_forks",
        "capability_class": "Capability_B_option_free_soft_hopfield_two_stage_32doc_archive",
        "events_passed": sum(1 for x in events_out if x["event_passed_open_gate_b"]),
        "events_total": len(events_out),
        "events": events_out,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_exp_08_soft_hopfield_two_stage_forks.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
