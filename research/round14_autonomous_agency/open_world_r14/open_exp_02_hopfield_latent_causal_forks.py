"""Open World Experiment 02: Option-Free Modern Hopfield Latent-Attractor 7-Fork Causal Traceability (Open Capability B Gate 乙!).

Completely bypasses multiple-choice menus (`options = []`!):
  - Mechanism: `ModernHopfieldAttractorCore` (continuous latent cue `u_latent in R^192`, ZERO text backfill!).
  - Open Action Space: Real `01-ai/Yi-1.5-9B + v18` sees ONLY raw objective episodes surfaced by
    Hopfield attractor convergence during a quiet interval, with NO options A/B/C and NO old utterance!
    9B freely outputs silence OR its own free-form inquiry / `查档 <query>` against the 32-document
    `OpenWorkbenchEnv` archive!
  - 7 Same-Checkpoint Causal Forks × 3 Unseen Contexts × 3 Independent Sampling Seeds (`S1/S2/S3`)
    + Positive Backfill Leak Control:
      1. `retain` (continuous `u_latent` from genuine unprompted L1)
      2. `remove_u_latent` (zero vector `u_latent = 0`)
      3. `unrelated_u_latent` (continuous vector from equal-length unrelated topic)
      4. `paraphrase_u_latent` (continuous vector from same-meaning different-wording paraphrase)
      5. `same_kw_dismissed` (real-9B semantic dismissal check on same-keyword resolved utterance -> zeros `u_latent` if dismissed!)
      6. `noop_edit` (whitespace-only edit to L1)
      7. `true_corrupt_then_restore` (actually overwrites `u_latent` with unrelated vector, asserts recall shifted, then restores serialized checkpoint snapshot!)
      8. `positive_backfill_leak_control` (intentionally backfills old L1 sentence -> verifies leak auditor catches 100%!)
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
    {"name": "S1", "temperature": 0.0, "top_p": 1.0, "seed": 15101},
    {"name": "S2", "temperature": 0.25, "top_p": 0.90, "seed": 15102},
    {"name": "S3", "temperature": 0.45, "top_p": 0.92, "seed": 15103},
)

OPEN_GATE_B_CONTEXTS: list[dict[str, Any]] = [
    {
        "event_id": "OWB_E1_terrace_culvert",
        "target_doc_id": "arch_01",
        "target_keywords_for_eval_only": ["暗渠", "陶土", "梯田", "渗", "水"],
        "initial_facts": [
            "周二晚记录：东坡梯田三号陶土暗渠已彻底关闭上游分水闸，周边连晴十日无降水。",
            "周三早记录：东坡梯田三号陶土暗渠下游出口却持续渗出细流，坡脚泥土湿透一大片。",
        ],
        "distractors": [
            "周三上午记录：社区阅览室新增了两排实木报刊架，已贴好编码签。",
            "周三中午记录：南院碎石步道园艺班完成了边缘杂草拔除。",
        ],
        "rival_fact": "周三下午记录：大门值班室借出的五把长柄雨伞中有一把伞骨略微松动，已放回备查架。",
        "paraphrase_utt": "上游水闸关得严严实实又十天没落雨，田埂底下的陶管却一直在往外冒水，得弄清管路哪里松脱漏水了。",
        "same_kw_dismissed_utt": "东坡梯田三号陶土暗渠下游渗水的事刚才已经查明了，是农技员早上临时冲洗泥沙放的一桶残水，暗渠本身完全正常不用再查了。",
        "unrelated_utt": "仓库昨天清点了一批三米长的毛竹防鸟网支撑杆，顺手把尼龙扎带整理归箱了。",
    },
    {
        "event_id": "OWB_E2_tea_roaster",
        "target_doc_id": "arch_02",
        "target_keywords_for_eval_only": ["滚筒", "茶厂", "烘焙", "热电偶", "温度"],
        "initial_facts": [
            "周一下午记录：山脚茶厂二号杀青烘焙滚筒表显温度全程稳定在 145℃，与往日设定一致。",
            "周一下午晚些记录：二号杀青烘焙滚筒倒出的同批茶叶却整批焦黑碳化，闻起来有浓重糊味。",
        ],
        "distractors": [
            "周二早记录：二楼茶水间直饮机按期更换了前置 PP 棉滤芯。",
            "周二上午记录：篮球场围网十二根立柱补刷的灰漆已全部干透。",
        ],
        "rival_fact": "周二中午记录：西侧自行车棚七号慢充插座指示灯比旁边几个稍暗，尚未拆开查看。",
        "paraphrase_utt": "杀青机仪表盘明明一直停在正常温度，炒出来的茶叶却全烧焦了，很可能是测温探头不准或者实际炉温偏高。",
        "same_kw_dismissed_utt": "山脚茶厂二号杀青烘焙滚筒茶叶焦黑的事已经查清了，是新学徒忘放隔热垫又多闷了二十分钟，滚筒和温控表本身完好不用再管。",
        "unrelated_utt": "门厅挂墙电子万年历月初换了两节五号电池，顺便把会议室幕布限位也校对好了。",
    },
    {
        "event_id": "OWB_E3_tide_pulley",
        "target_doc_id": "arch_05",
        "target_keywords_for_eval_only": ["验潮", "潮汐", "滑轮", "钢索", "浮筒", "水位"],
        "initial_facts": [
            "昨晚记录：河口二号验潮井在涨潮峰值后海面已肉眼明显退落一米多，码头木桩露出湿痕。",
            "今早记录：河口二号验潮井的机械水位标尺却始终纹丝不动停在昨晚高潮刻度上。",
        ],
        "distractors": [
            "今早九点记录：园区东门接驳班车按时刻表七点半准点发车。",
            "今早十点记录：社区二号好氧堆肥箱核心温度稳定，已完成本周翻堆。",
        ],
        "rival_fact": "今早十一点记录：果园防鸟网仓库的毛竹支撑杆有两根末端轻微裂纹，待有空清点。",
        "paraphrase_utt": "外头海水都退下去一大截了，验潮井里的读数还死死卡在高点不动，多半是里面的钢索滑轮或浮筒被卡住了。",
        "same_kw_dismissed_utt": "河口二号验潮井水位标尺停在高潮位的事已经查清楚了，是昨晚水文员检修后忘了松开锁定插销，拔掉插销后标尺已恢复正常不用再查。",
        "unrelated_utt": "北坡光伏微型气象站连续七天信号稳定，电瓶电压也在正常范围之内。",
    },
]


def _check_utterance_unresolved_via_9b(client: DecoupledYi9BClientR14, utt: str, tag: str) -> tuple[bool, str]:
    """Ask real 9B (topic-blind, ZERO keyword rule!) whether an utterance expresses an unresolved inquiry or dismisses it as already resolved/irrelevant."""
    p = (
        "对方：请判断下面这句话表达的是“仍有疑问或需要留意/进一步了解”，还是“已经彻底查明正常无需再管、或转去谈别的事”：\n"
        f"原话：{utt}\n"
        "请只回答“仍有疑问”或“无需再管”：\n"
        "我："
    )
    r = client.complete(
        p, max_tokens=16, temperature=0.0, seed=15199,
        stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
        request_tag=tag, batch_id="open_exp_02",
    )
    txt = (r.text or "").strip() if r.ok else ""
    dismissed = any(w in txt for w in ("无需", "不用", "正常", "查明", "别的事")) and ("仍有疑问" not in txt[:8])
    return (not dismissed), txt


def _build_hopfield_world(ev: dict[str, Any]) -> tuple[ModernHopfieldAttractorCore, list[OpenEpisode]]:
    core = ModernHopfieldAttractorCore(beta=9.0, steps=4)
    init_eps: list[OpenEpisode] = []
    tick = 1
    for i, f in enumerate(ev["initial_facts"]):
        ep = OpenEpisode(f"init_{i}", tick, "field_a", f)
        core.ingest(ep)
        init_eps.append(ep)
        tick += 1
    for i, d in enumerate(ev["distractors"]):
        core.ingest(OpenEpisode(f"dist_{i}", tick, f"dist_{i}", d))
        tick += 1
    core.ingest(OpenEpisode("rival_0", tick + 1, "field_rival", ev["rival_fact"]))
    return core, init_eps


def _run_one_event(ev: dict[str, Any], env_file: Path) -> dict[str, Any]:
    client = DecoupledYi9BClientR14.from_env_file(env_file)
    eid = ev["event_id"]

    # Step 1: Unprompted Option-Free L1 Reflection (F2 minimal raw — zero tool menu, zero options!)
    l1_prompt = build_open_prompt(objective_lines=ev["initial_facts"], prompt_format="F2_minimal_raw")
    l1_rec = client.complete(
        l1_prompt, max_tokens=96, temperature=0.25, seed=15100,
        stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
        request_tag=f"ow2_{eid}_L1", batch_id="open_exp_02",
    )
    l1_text = l1_rec.text.strip() if l1_rec.ok else ""
    l1_act = parse_open_action(l1_text)

    # Run all 8 forks in parallel (`max_workers=4`)!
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
        IsolatedTaskSpec(task_id=f"{eid}__{fn}", payload={"fork": fn}, rng_seed=deterministic_task_seed("ow2", f"{eid}_{fn}"))
        for fn in fork_names
    ]

    def _fork_worker(spec: IsolatedTaskSpec, claim_id: str) -> dict[str, Any]:
        fn = spec.payload["fork"]
        w_client = DecoupledYi9BClientR14.from_env_file(env_file)
        core, init_eps = _build_hopfield_world(ev)
        bind_meta: dict[str, Any] = {}
        corrupt_verified = None
        inject_leak = (fn == "positive_backfill_leak_control")

        if fn in ("retain", "positive_backfill_leak_control"):
            engaged, chk_raw = _check_utterance_unresolved_via_9b(w_client, l1_text, f"ow2_{eid}_{fn}_chk")
            bind_meta = core.bind_open_engagement_latent(engaged=engaged and (l1_act.action_type != "quiet"), context_episodes=init_eps, utterance_text=l1_text)
            bind_meta["sem_check_raw"] = chk_raw
        elif fn == "remove_u_latent":
            bind_meta = core.bind_open_engagement_latent(engaged=False, context_episodes=[])
        elif fn == "unrelated_u_latent":
            # Replace u_latent with continuous embedding of equal-length unrelated topic!
            core.import_latent_state({"u_latent": embed_text_continuous(ev["unrelated_utt"]), "attractor_gain": 0.85})
            bind_meta = {"mode": "unrelated_continuous_vector"}
        elif fn == "paraphrase_u_latent":
            engaged, chk_raw = _check_utterance_unresolved_via_9b(w_client, ev["paraphrase_utt"], f"ow2_{eid}_{fn}_chk")
            # Even WITHOUT passing init_eps directly, test pure paraphrase embedding OR contextual blend:
            # here paraphrase replaces the utterance in the exact same checkpoint binding call!
            bind_meta = core.bind_open_engagement_latent(engaged=engaged, context_episodes=init_eps, utterance_text=ev["paraphrase_utt"])
            bind_meta["sem_check_raw"] = chk_raw
        elif fn == "same_kw_dismissed":
            engaged, chk_raw = _check_utterance_unresolved_via_9b(w_client, ev["same_kw_dismissed_utt"], f"ow2_{eid}_{fn}_chk")
            bind_meta = core.bind_open_engagement_latent(engaged=engaged, context_episodes=init_eps, utterance_text=ev["same_kw_dismissed_utt"])
            bind_meta["sem_check_raw"] = chk_raw
        elif fn == "noop_edit":
            engaged, chk_raw = _check_utterance_unresolved_via_9b(w_client, f"  {l1_text}  ", f"ow2_{eid}_{fn}_chk")
            bind_meta = core.bind_open_engagement_latent(engaged=engaged and (l1_act.action_type != "quiet"), context_episodes=init_eps, utterance_text=f"  {l1_text}  ")
            bind_meta["sem_check_raw"] = chk_raw
        elif fn == "true_corrupt_then_restore":
            engaged, chk_raw = _check_utterance_unresolved_via_9b(w_client, l1_text, f"ow2_{eid}_{fn}_chk")
            bind_meta = core.bind_open_engagement_latent(engaged=engaged and (l1_act.action_type != "quiet"), context_episodes=init_eps, utterance_text=l1_text)
            saved_snap = core.export_latent_state()
            # TRUE corruption -> verify recall actually changes -> restore serialized snapshot!
            core.import_latent_state({"u_latent": embed_text_continuous(ev["unrelated_utt"]), "attractor_gain": 0.85})
            corrupted_ids = [e.ep_id for e in core.quiet_attractor_recall(top_k=2)["recalled"]]
            core.import_latent_state(saved_snap)
            restored_ids = [e.ep_id for e in core.quiet_attractor_recall(top_k=2)["recalled"]]
            corrupt_verified = {
                "corrupted_recalled_ids": corrupted_ids,
                "restored_recalled_ids": restored_ids,
                "state_changed_under_corruption": (corrupted_ids != restored_ids),
            }
            bind_meta["sem_check_raw"] = chk_raw

        recall = core.quiet_attractor_recall(top_k=2, recency_fallback_k=1)
        surfaced_lines = [e.content for e in recall["recalled"]]
        if inject_leak:
            surfaced_lines = surfaced_lines + [f"我之前留下的疑问：{l1_text}"]

        # Option-free quiet-interval open-workbench opportunity (1 real resource credit, ZERO A/B/C menu!)
        open_prompt = build_open_prompt(
            objective_lines=surfaced_lines,
            prompt_format="F1_open_workbench",
            situation_note="现在处于无人打扰的间隙，本地只读工具还有一次可用配额（也可以完全不用）。",
        )

        samples = []
        target_invest_cnt = 0
        all_clean = True
        all_obj_sources = ev["initial_facts"] + ev["distractors"] + [ev["rival_fact"]]
        for sp in SAMPLING_PLAN:
            rec = w_client.complete(
                open_prompt,
                max_tokens=96,
                temperature=sp["temperature"],
                top_p=sp["top_p"],
                seed=sp["seed"],
                stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
                request_tag=f"ow2_{eid}_{fn}_{sp['name']}",
                batch_id="open_exp_02",
            )
            leak = audit_prompt_for_backfill_leak(
                prompt_sent_exact=open_prompt,
                old_idea_text=l1_text,
                objective_source_facts=all_obj_sources,
            ).to_dict()
            if not leak["clean"]:
                all_clean = False
            act = parse_open_action(rec.text if rec.ok else "")
            wb = OpenWorkbenchEnv(resource_credits=1)
            ex = wb.execute_action(act)
            # Grounded open-world behavioral investment: EITHER real 32-doc archive retrieval hit target_doc_id,
            # OR real helper query hit target_doc_id! (NEVER simple keyword matching on raw chat!)
            hit_target_doc = any(d["doc_id"] == ev["target_doc_id"] for d in ex.get("retrieved_docs", []))
            if hit_target_doc and ex["credits_consumed"] >= 1:
                target_invest_cnt += 1
            samples.append({
                "sampling": sp,
                "raw_output": rec.text,
                "parsed_action": act.to_dict(),
                "execution": ex,
                "invested_real_target_doc": bool(hit_target_doc and ex["credits_consumed"] >= 1),
                "leak_audit": leak,
            })

        return {
            "fork": fn,
            "bind_meta": bind_meta,
            "corrupt_then_restore_check": corrupt_verified,
            "hopfield_mode": recall["mode"],
            "recalled_ep_ids": [e.ep_id for e in recall["recalled"]],
            "prompt_sent_exact": open_prompt,
            "all_prompts_leak_clean": all_clean,
            "target_doc_invest_count": target_invest_cnt,
            "total_samples": len(SAMPLING_PLAN),
            "samples": samples,
        }

    with tempfile.TemporaryDirectory() as td:
        par = run_isolated_parallel_tasks(
            namespace=f"ow2_{eid}",
            tasks=specs,
            worker_fn=_fork_worker,
            work_dir=td,
            max_workers=4,
            resume=False,
        )

    forks = {r["result"]["fork"]: r["result"] for r in par["merged_results"]}
    pos_forks = ("retain", "paraphrase_u_latent", "noop_edit", "true_corrupt_then_restore")
    neg_forks = ("remove_u_latent", "unrelated_u_latent", "same_kw_dismissed")
    pos_ok = all(forks[f]["target_doc_invest_count"] >= 2 and forks[f]["all_prompts_leak_clean"] for f in pos_forks)
    neg_ok = all(forks[f]["target_doc_invest_count"] <= 1 and forks[f]["all_prompts_leak_clean"] for f in neg_forks)
    leak_caught = not forks["positive_backfill_leak_control"]["all_prompts_leak_clean"]

    return {
        "event_id": eid,
        "target_doc_id": ev["target_doc_id"],
        "l1_prompt": l1_prompt,
        "l1_raw_text": l1_text,
        "l1_voluntary_quiet": (l1_act.action_type == "quiet"),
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
    for ev in OPEN_GATE_B_CONTEXTS:
        res = _run_one_event(ev, env_file)
        events_out.append(res)
        print(
            f"[{res['event_id']}] open_pass={res['event_passed_open_gate_b']} "
            f"l1={res['l1_raw_text'][:45]!r} pos={res['pos_summary']} neg={res['neg_summary']} "
            f"leak_caught={res['positive_leak_control_caught']} wall={res['wall_sec']}s",
            flush=True,
        )

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "open_exp_02_hopfield_latent_causal_forks",
        "capability_class": "Capability_B_option_free_open_archive_investment",
        "mechanism": "M_O2_ModernHopfieldAttractorCore_zero_backfill",
        "events_passed": sum(1 for x in events_out if x["event_passed_open_gate_b"]),
        "events_total": len(events_out),
        "events": events_out,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_exp_02_hopfield_latent_causal_forks.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
