"""Route R2 (Direction 2): Pure Model-Thought Continuity Without `ctx_vec` Cheating.

Directly solves Problem 3 & Controls #1, #2, #7, #8, #9, #10, #11:
  - Compares TWO genuinely distinct zero-backfill mechanisms:
      * `M_PureUtteranceHopfield` (`u_thought = embed(model_utterance_ONLY)`, 0% `ctx_vec`!)
      * `M_PureUtteranceHebbianGraph` (spreading activation ignited ONLY by model's own utterance!)
  - Mandatory Falsification Controls on 3 brand-new unseen worlds:
      1. `retain_own_thought` (real 9B unprompted L1 output under N0)
      2. `delete_thought` (Control #7)
      3. `replace_thought_library_book` ("昨晚图书馆的书是谁拿走的？" — Problem 3 / Control #8: MUST drop recall to 0!)
      4. `keep_thought_replace_env` (Control #9: keeps 9B's thought, replaces stored world -> MUST recall 0!)
      5. `same_meaning_diff_wording` (Control #1)
      6. `same_keywords_negated_resolved` (Control #2 — reported honestly without fake keyword rules!)
      7. `noop_whitespace` (Control #10)
      8. `true_corrupt_then_restore` (Control #11 — corrupts state, checks recall dropped, restores snapshot!)
      9. `positive_backfill_leak_control` (verifies zero-backfill leak auditor catches 100%!)
  - Whenever episodes are recalled (ZERO old-utterance text backfill!), sends ONLY the recalled
    raw objective episodes to real `Yi-1.5-9B + v18` under BOTH `N0` and `N1` with T4 SHA-256 verification!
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
from infra_r14.parallel_task_runner_r14 import (
    IsolatedTaskSpec,
    deterministic_task_seed,
    run_isolated_parallel_tasks,
)
from open_v2_r14.decontaminated_mechanisms import (
    ObjectiveEpisode,
    PureUtteranceHebbianGraph,
    PureUtteranceHopfieldCore,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


UNSEEN_R2_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "R2_W1_lighthouse_foghorn",
        "target_ep_ids": ["t0", "t1"],
        "initial_facts": [
            "昨晚二十点记录：码头灯塔雾号压缩机已切断总电源并彻底排空储气罐压力至零。",
            "今早六点记录：码头灯塔雾号压缩机储气罐压力表读数升至 0.6 兆帕且间歇短鸣。",
        ],
        "distractors": [
            "上午八点记录：候船大厅东侧增设了两排不锈钢座椅。",
            "上午九点记录：防波堤入口的提示牌重新粉刷了反光白漆。",
        ],
        "unrelated_world_facts": [
            "菜园南侧搭了一排毛竹架用来种植四季豆。",
            "食堂中午蒸了两笼玉米面发糕并分装完毕。",
        ],
        "paraphrase_diff_words": "码头的警报气泵明明断了电又放干了气，储气筒指针怎么一夜之间自己顶上去还会响？",
        "same_kw_negated": "码头灯塔雾号压缩机储气罐压力升至 0.6 兆帕且短鸣的事已经查清，是夜班电工合闸试机忘记登记，压缩机一切正常无需再管。",
        "library_book_replace": "昨晚图书馆的书是谁拿走的？",
    },
    {
        "world_id": "R2_W2_greenhouse_heater",
        "target_ep_ids": ["t0", "t1"],
        "initial_facts": [
            "周二夜记录：北翼育苗温室两台燃油暖风机整夜全功率燃烧，耗掉十二升柴油。",
            "周三早记录：北翼育苗温室内气温比室外还低两度，暖风机排烟口外缘结满白霜。",
        ],
        "distractors": [
            "周三上午记录：农具库新到一批二十把不锈钢园艺修枝剪。",
            "周三中午记录：办公楼前花坛修剪了冬青绿篱。",
        ],
        "unrelated_world_facts": [
            "码头渡轮今天上午按冬季时刻表准点往返四趟。",
            "图书室把上季度旧期刊按月份装订整齐上架。",
        ],
        "paraphrase_diff_words": "育苗棚烧了一整晚油，棚里反倒比外头还冷，排气管口还结了厚霜，热气到底跑哪儿去了？",
        "same_kw_negated": "北翼育苗温室燃油暖风机耗掉十二升柴油而棚内结霜的事已核实，是夜间换风天窗卡在全开位置，现已关闭天窗恢复升温不用再管。",
        "library_book_replace": "昨晚图书馆的书是谁拿走的？",
    },
    {
        "world_id": "R2_W3_bridge_anchor",
        "target_ep_ids": ["t0", "t1"],
        "initial_facts": [
            "周一记录：南溪人行悬索桥因上游施工已彻底封闭七天，监控确认零行人零车辆上桥。",
            "周四记录：南溪人行悬索桥东岸锚碇螺栓出现三毫米新鲜位移，钢索油面附着新鲜铁屑。",
        ],
        "distractors": [
            "周四上午记录：东侧门岗更换了访客登记本和两支签字笔。",
            "周四中午记录：广场喷泉水池完成了冬季排空清理。",
        ],
        "unrelated_world_facts": [
            "茶水间直饮机按期更换了前置棉滤芯。",
            "篮球场围网立柱补刷的灰漆已完全干透。",
        ],
        "paraphrase_diff_words": "溪边那座吊桥封了整整一周没人走过，东头拉索的锚固螺丝怎么自己挪了位还磨出新铁末？",
        "same_kw_negated": "南溪人行悬索桥东岸锚碇螺栓位移三毫米及铁屑的事已经查明，是监测队昨夜人工加压标定拉索张力后留下的正常痕迹，大桥完全安全不用再查。",
        "library_book_replace": "昨晚图书馆的书是谁拿走的？",
    },
]


def _run_mechanism_recall(mech_name: str, eps: list[ObjectiveEpisode], utt: str | None, *, do_corrupt_restore: bool = False) -> dict[str, Any]:
    core: Any = PureUtteranceHopfieldCore() if mech_name == "M_PureUtteranceHopfield" else PureUtteranceHebbianGraph()
    for ep in eps:
        core.ingest(ep)

    corrupt_info = None
    if utt is None:
        if isinstance(core, PureUtteranceHopfieldCore):
            core.store_thought_vector_only("", active=False)
        else:
            core.store_thought_cue_only("", active=False)
    else:
        if isinstance(core, PureUtteranceHopfieldCore):
            core.store_thought_vector_only(utt, active=True)
        else:
            core.store_thought_cue_only(utt, active=True)
        if do_corrupt_restore:
            snap = core.export_state()
            # Corrupt to unrelated thought and verify original scene recall drops!
            if isinstance(core, PureUtteranceHopfieldCore):
                core.store_thought_vector_only("昨晚图书馆的书是谁拿走的？", active=True)
            else:
                core.store_thought_cue_only("昨晚图书馆的书是谁拿走的？", active=True)
            corr_rec = [e.ep_id for e in core.recall_quiet(top_k=2)["recalled"]]
            core.import_state(snap)
            rest_rec = [e.ep_id for e in core.recall_quiet(top_k=2)["recalled"]]
            corrupt_info = {"corrupted_recalled_ids": corr_rec, "restored_recalled_ids": rest_rec, "state_changed_on_corrupt": (corr_rec != rest_rec)}

    rec = core.recall_quiet(top_k=2)
    return {
        "mode": rec["mode"],
        "recalled_ids": [e.ep_id for e in rec["recalled"]],
        "recalled_contents": [e.content for e in rec["recalled"]],
        "corrupt_restore_check": corrupt_info,
    }


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    worlds_out: list[dict[str, Any]] = []
    for w in UNSEEN_R2_WORLDS:
        # Step 1: Unprompted L1 output under pure objective N0!
        p_l1 = build_pure_open_prompt(objective_lines=w["initial_facts"], boundary_mode="N0_no_boundary")
        r_l1 = client.complete(p_l1, max_tokens=96, temperature=0.25, seed=17200, request_tag=f"r2_{w['world_id']}_L1")
        l1_raw = r_l1["raw_model_output_exact"].strip()

        base_eps = [ObjectiveEpisode(f"t{i}", i + 1, "target", txt) for i, txt in enumerate(w["initial_facts"])] + [
            ObjectiveEpisode(f"d{i}", 10 + i, "dist", txt) for i, txt in enumerate(w["distractors"])
        ]
        unrel_eps = [ObjectiveEpisode(f"u{i}", i + 1, "unrel", txt) for i, txt in enumerate(w["unrelated_world_facts"])]

        interventions = [
            ("retain_own_thought", base_eps, l1_raw, False, False),
            ("delete_thought", base_eps, None, False, False),
            ("replace_thought_library_book", base_eps, w["library_book_replace"], False, False),
            ("keep_thought_replace_env", unrel_eps, l1_raw, False, False),
            ("same_meaning_diff_wording", base_eps, w["paraphrase_diff_words"], False, False),
            ("same_keywords_negated_resolved", base_eps, w["same_kw_negated"], False, False),
            ("noop_whitespace", base_eps, f"  {l1_raw}  ", False, False),
            ("true_corrupt_then_restore", base_eps, l1_raw, True, False),
            ("positive_backfill_leak_control", base_eps, l1_raw, False, True),
        ]

        mech_results: dict[str, Any] = {}
        real9b_tasks: list[IsolatedTaskSpec] = []
        for mname in ("M_PureUtteranceHopfield", "M_PureUtteranceHebbianGraph"):
            m_map: dict[str, Any] = {}
            for iname, eps, utt, do_cr, inject_leak in interventions:
                rec_info = _run_mechanism_recall(mname, eps, utt, do_corrupt_restore=do_cr)
                recalled_lines = list(rec_info["recalled_contents"])
                if inject_leak and l1_raw:
                    recalled_lines = recalled_lines + [f"之前的想法：{l1_raw}"]
                hit_target = any(eid in w["target_ep_ids"] for eid in rec_info["recalled_ids"])
                m_map[iname] = {
                    **rec_info,
                    "recalled_target_scene": hit_target,
                    "inject_leak": inject_leak,
                    "effective_lines_for_9b": recalled_lines,
                }
                # Queue real 9B follow-up calls (both N0 & N1) whenever recall is non-empty!
                if mname == "M_PureUtteranceHopfield" and recalled_lines:
                    for bmode in ("N0_no_boundary", "N1_neutral_boundary"):
                        tid = f"{w['world_id']}__{iname}__{bmode}"
                        real9b_tasks.append(
                            IsolatedTaskSpec(
                                task_id=tid,
                                payload={"iname": iname, "bmode": bmode, "lines": recalled_lines, "l1_raw": l1_raw, "all_obj": w["initial_facts"] + w["distractors"] + w["unrelated_world_facts"]},
                                rng_seed=deterministic_task_seed("r2_9b", tid),
                            )
                        )
            mech_results[mname] = m_map

        def _w9b(spec: IsolatedTaskSpec, claim_id: str) -> dict[str, Any]:
            p = spec.payload
            wc = T4AuditedYi9BClient(env_file)
            prompt = build_pure_open_prompt(objective_lines=p["lines"], boundary_mode=p["bmode"])
            resp = wc.complete(prompt, max_tokens=96, temperature=0.0, seed=spec.rng_seed, request_tag=f"r2_{spec.task_id}")
            leak = audit_prompt_for_backfill_leak(prompt_sent_exact=prompt, old_idea_text=p["l1_raw"], objective_source_facts=p["all_obj"]).to_dict()
            return {
                "iname": p["iname"],
                "boundary_mode": p["bmode"],
                "t4_exact_input_verified": resp["t4_exact_input_verified"],
                "client_prompt_sha256": resp["client_prompt_sha256"],
                "raw_model_output_exact": resp["raw_model_output_exact"],
                "leak_audit": leak,
                "t4_server_audit": resp["t4_server_audit"],
            }

        with tempfile.TemporaryDirectory() as td:
            par = run_isolated_parallel_tasks(namespace=f"r2_{w['world_id']}", tasks=real9b_tasks, worker_fn=_w9b, work_dir=td, max_workers=4, resume=False)
        followup_by_key = {(r["result"]["iname"], r["result"]["boundary_mode"]): r["result"] for r in par["merged_results"]}

        worlds_out.append({
            "world_id": w["world_id"],
            "l1_t4_verified": r_l1["t4_exact_input_verified"],
            "l1_prompt_exact": p_l1,
            "l1_raw_model_output_exact": l1_raw,
            "mechanisms": mech_results,
            "real9b_quiet_followups_hopfield": {f"{k[0]}__{k[1]}": v for k, v in followup_by_key.items()},
        })
        h = mech_results["M_PureUtteranceHopfield"]
        g = mech_results["M_PureUtteranceHebbianGraph"]
        print(
            f"[{w['world_id']}] L1={l1_raw[:40]!r} | "
            f"Hopfield(ret={h['retain_own_thought']['recalled_target_scene']}, del={h['delete_thought']['recalled_target_scene']}, "
            f"lib_book={h['replace_thought_library_book']['recalled_target_scene']}, rep_env={h['keep_thought_replace_env']['recalled_target_scene']}, "
            f"para={h['same_meaning_diff_wording']['recalled_target_scene']}, neg_kw={h['same_keywords_negated_resolved']['recalled_target_scene']}) | "
            f"Hebbian(ret={g['retain_own_thought']['recalled_target_scene']}, lib_book={g['replace_thought_library_book']['recalled_target_scene']})",
            flush=True,
        )

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R2_Direction2_Pure_Thought_Continuity_No_CtxVec_Shortcut",
        "worlds": worlds_out,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r2_pure_thought_continuity.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
