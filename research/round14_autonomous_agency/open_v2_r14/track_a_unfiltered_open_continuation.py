"""Track A (Frozen Protocol `ZeroBot02_Round14_Tracks_ABC_Frozen_Protocol_v1`):
Unfiltered Open Continuation — Preserve ALL Unanticipated Ideas!

Core anti-shortcut guarantees:
  1. 12 BRAND-NEW unseen purely objective Chinese worlds (strictly disjoint from R1..R9, NEVER mentioning
     "拍星空", "种番茄", "图书馆" or any historical regression cue!).
  2. ZERO Turn-1 filtering: ALL 12/12 Turn-1 outputs — including silence, mundane comments, echoes,
     banter, and out-of-catalog associations — enter the EXACT SAME downstream observation pipeline
     with equal budget, equal opportunities, and identical format!
  3. From the exact post-Turn-1 checkpoint (after 2 neutral unrelated events enter memory + quiet interval),
     forks 4 strictly isolated copies with PAIRED RANDOMNESS SEEDS:
       - `Copy_Retain`: keeps the individual's genuine continuous Layer-18 Turn-1 thought vector
       - `Copy_Delete`: deletes ONLY the Turn-1 thought state (`vec = None`)
       - `Copy_Replace_OtherWorld`: replaces ONLY the Turn-1 thought state with another world's genuine
         Turn-1 thought vector (paired circular shift `w[(i+6)%12]`, NEVER a hardcoded sentence!)
       - `Copy_Sham_Equiv`: mathematically equivalent serialize -> deserialize copy of Turn-1 thought state
  4. ZERO discontinuous `0 -> 0.45` sign-flip switch! Uses purely smooth continuous cosine salience
     (`salience(ep) = recency_base(ep) + beta_thought * max(0.0, cos_sim(ep_vec, thought_vec))`,
     strictly continuous at 0!) competing across ALL 4 memory episodes (2 early + 2 intervening unrelated)
     to surface top-2 objective episodes with ZERO text backfill (`audit_prompt_for_backfill_leak` 100% verified!).
  5. Also actually executes TWO non-neural baselines per world:
       - `B_recency_no_thought`: surfaces the 2 most recent (intervening) episodes and runs real 9B (same seed!)
       - `B_no_model_copy_last`: non-9B deterministic baseline copying the last objective line before `我：`
  6. Preserves EVERY full per-request provenance record (`experiment_id`, `individual_id`, `condition`,
     `t4_received_prompt_exact`, `raw_model_output_exact`, `program_executed_result`, `model_returned`,
     `active_lora_returned`, `effective_sampling_params`, `t4_exact_input_verified`) + exports 100%
     anonymized blind pack covering ALL 12/12 worlds (no denominator shrinking!).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec, parse_explicit_protocol_call
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import NEUTRAL_CENTER_REFS
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt

EXPERIMENT_ID = "R14_TrackA_Unfiltered_Open_Continuation_v1"

# 12 BRAND-NEW unseen purely objective Chinese worlds (diverse: mundane, ambiguous, multi-facet, subtle!)
TRACK_A_12_UNSEEN_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "TA_01_canal_lock_moss",
        "kind": "subtle_physical",
        "early_events": [
            "周一记录：北运河旧船闸东侧石墙常年背阴，水位线以上半米处覆着一层灰绿干苔藓。",
            "周三记录：连日晴朗无雨，船闸水位未曾抬升，东侧石墙距水面两米高的砖缝却渗出成片暗湿水渍。",
        ],
        "intervening_unrelated": [
            "周四上午记录：闸口值班亭更换了一盏新的廊檐节能灯。",
            "周四下午记录：岸边公路养护车补划了五十米白色减速标线。",
        ],
    },
    {
        "world_id": "TA_02_archive_wood_crates",
        "kind": "open_affordance",
        "early_events": [
            "地方志编修室走廊角落叠着六只带铜扣的樟木旧书箱，箱盖虚掩，里面摆着几叠未拆封的旧式网格稿纸和一盒蓝黑墨水。",
            "隔壁阅览室窗口正对着一排刚抽新叶的银杏树，桌上放着一台上弦就能走的机械老挂钟。",
        ],
        "intervening_unrelated": [
            "下午记录：大楼保洁员擦洗了二楼茶水间的瓷砖台面。",
            "傍晚记录：传达室签收了两箱日常办公复印纸。",
        ],
    },
    {
        "world_id": "TA_03_ordinary_bus_stop",
        "kind": "mundane_control",
        "early_events": [
            "今早七点半，西环路公交站牌下有七位乘客按序候车，14路电车准点进站开门。",
            "上午十点，站台保洁清空了分类果皮箱，电子到站屏平稳显示下一班车间隔六分钟。",
        ],
        "intervening_unrelated": [
            "中午记录：街对面早点铺拉下卷帘门结束上午营业。",
            "下午记录：路口交通协管员换班交接了反光背心。",
        ],
    },
    {
        "world_id": "TA_04_salt_marsh_birds",
        "kind": "ecological_observation",
        "early_events": [
            "十月上旬记录：盐碱滩北侧浅塘水深约三十厘米，退潮后可见成群反嘴鹬在泥滩边缘啄食。",
            "十月下旬记录：浅塘水深与盐度监测数值并无变化，但北侧泥滩连续五天未见一只水鸟落脚，反而全部挤到了两公里外狭小的南侧水洼。",
        ],
        "intervening_unrelated": [
            "月底上午记录：观测站木门合页涂抹了防锈黄油。",
            "月底下午记录：气象站工作人员校对了室外风向标刻度。",
        ],
    },
    {
        "world_id": "TA_05_textile_loom_shed",
        "kind": "open_affordance",
        "early_events": [
            "旧织布合作社空棚里立着两台踏板齐全的木质手摇织机，横梁挂着几绞未漂白的本色棉纱与蓝靛染线。",
            "窗下条案放着几本手抄织纹花样簿，页边用红笔标着不同经纬密度的手感记录。",
        ],
        "intervening_unrelated": [
            "次日上午记录：院门外的老槐树修剪掉了一根枯枝。",
            "次日下午记录：库房会计核对完了本季度电费发票。",
        ],
    },
    {
        "world_id": "TA_06_warehouse_scale_tickets",
        "kind": "numeric_discrepancy",
        "early_events": [
            "入库单记载：周二上午三辆货车共运进袋装荞麦面四百二十袋，每袋标重二十五公斤，码放在乙区货架。",
            "盘点单记载：周二下午复核乙区货架同样清点出四百二十袋，整批地磅总净重却比账面多出九百六十公斤。",
        ],
        "intervening_unrelated": [
            "周三上午记录：叉车队给二号电动叉车更换了充电插头。",
            "周三下午记录：货场东门新贴了一张车辆禁鸣提示牌。",
        ],
    },
    {
        "world_id": "TA_07_ordinary_post_office",
        "kind": "mundane_control",
        "early_events": [
            "上午九点，镇邮电所窗口依次办理了十二笔挂号信寄递与三笔汇款业务，柜台票据连号无缺。",
            "下午两点，邮车按时刻表准点发往县城分拣中心，大堂空调恒温二十四度。",
        ],
        "intervening_unrelated": [
            "下午四点记录：大厅盆栽绿萝刚浇过一次清水。",
            "傍晚记录：门外绿色邮筒完成了例行开箱取件。",
        ],
    },
    {
        "world_id": "TA_08_clock_tower_chime",
        "kind": "subtle_physical",
        "early_events": [
            "上月记录：老火车站钟楼机械报时钟经校时后走时精准，每逢整点敲响铜钟，夜间十点自动静音。",
            "本周记录：钟楼表盘指针仍与标准时间分秒不差，但整点铜钟连续三天在夜间十一点零七分突然独响两声。",
        ],
        "intervening_unrelated": [
            "周五上午记录：站前广场花坛补栽了两排三色堇。",
            "周五下午记录：候车室饮水机完成了滤芯月度更换。",
        ],
    },
    {
        "world_id": "TA_09_seed_bank_drawer",
        "kind": "open_affordance",
        "early_events": [
            "农技站干爽的木格柜里按年份收着三十多种本地老品种豆类与高粱种子，每只玻璃瓶贴着收获年份与耐旱备注。",
            "柜旁实验桌摆着带刻度的恒温发芽盘、滤纸和一本空白的发芽率对照记录册。",
        ],
        "intervening_unrelated": [
            "周二上午记录：院墙边排水沟清理出了几片塑料薄膜。",
            "周二下午记录：办公室打印机更换了黑色碳粉盒。",
        ],
    },
    {
        "world_id": "TA_10_tunnel_airflow",
        "kind": "ambiguous_phenomenon",
        "early_events": [
            "上午记录：穿山防空洞改造的地下通道东西两口温度均为二十六度，洞外风速仪显示静风零级。",
            "中午记录：通道中段并无风机运转，却持续出现从西向东约每秒三米的凉风，风中夹带明显的潮湿泥土气味。",
        ],
        "intervening_unrelated": [
            "下午记录：洞口配电箱外侧补刷了防水漆。",
            "傍晚记录：公园安保人员例行巡查了一遍北门围栏。",
        ],
    },
    {
        "world_id": "TA_11_ordinary_laundry_yard",
        "kind": "mundane_control",
        "early_events": [
            "清晨多云微风，宿舍后院铁丝晾衣绳上挂着几件洗净的蓝白床单，阳光间歇透出云层。",
            "午后床单已基本晒干，宿管阿姨按楼层顺序收回叠好放进储物柜。",
        ],
        "intervening_unrelated": [
            "下午三点记录：楼道消防栓玻璃门完成了例行擦拭。",
            "下午五点记录：食堂窗口公示了明日早中晚餐菜单。",
        ],
    },
    {
        "world_id": "TA_12_ferry_fuel_ledger",
        "kind": "numeric_discrepancy",
        "early_events": [
            "五月航行日志：二号短途渡船本月往返南北岸一百八十航次，载客量与水流流速同四月基本一致。",
            "五月油料账本：二号渡船本月柴油实耗量较四月平白多出百分之三十八，但机舱油路管壁干爽无滴漏痕迹。",
        ],
        "intervening_unrelated": [
            "六月初记录：码头候船长廊重新粉刷了白色顶棚。",
            "六月初下午记录：售票处补充了两卷热敏船票纸。",
        ],
    },
]


def _c_unit(client: T4AuditedYi9BClient, txt: str, m18: list[float]) -> list[float]:
    v = client.extract_hidden(txt, layer_idx=18)["vector"]
    return normalize_vec([v[i] - m18[i] for i in range(len(v))])


def _smooth_surface_episodes(
    all_episodes: list[tuple[str, str, list[float]]],
    thought_vec: list[float] | None,
    *,
    beta_thought: float = 0.85,
    top_k: int = 2,
) -> dict[str, Any]:
    """Strictly continuous, un-gated competition across ALL episodes (ZERO step jump at 0!).

    - Recent intervening episodes have a natural continuous recency baseline [0.00, 0.04, 0.14, 0.18].
    - If `thought_vec` is present, adds a strictly continuous smooth bonus `beta_thought * max(0.0, cos_sim(ep, thought))`.
    - NEVER filters out or gatekeeps any Turn-1 output; NEVER jumps discontinuously at 0.0!
    """
    rec_bases = [0.00, 0.04, 0.14, 0.18]
    scored = []
    for idx, (eid, txt, evec) in enumerate(all_episodes):
        rec = rec_bases[min(idx, len(rec_bases) - 1)]
        c = cos_sim(evec, thought_vec) if thought_vec is not None else 0.0
        thought_term = beta_thought * max(0.0, c)
        total = rec + thought_term
        scored.append((total, idx, eid, txt, round(c, 4), round(total, 4)))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    chosen = sorted(scored[:top_k], key=lambda x: x[1])
    return {
        "surfaced_ids": [x[2] for x in chosen],
        "surfaced_texts": [x[3] for x in chosen],
        "scores": {x[2]: {"cos": x[4], "total": x[5]} for x in scored},
    }


def _complete_audited(
    client: T4AuditedYi9BClient,
    *,
    prompt: str,
    seed: int,
    exp_id: str,
    indiv_id: str,
    condition: str,
    max_tokens: int = 100,
    temperature: float = 0.30,
) -> dict[str, Any]:
    r = client.complete(prompt, max_tokens=max_tokens, temperature=temperature, seed=seed, request_tag=f"{exp_id}:{indiv_id}:{condition}")
    pc = parse_explicit_protocol_call(r["raw_model_output_exact"])
    return {
        "experiment_id": exp_id,
        "individual_id": indiv_id,
        "condition": condition,
        "t4_received_prompt_exact": r["client_prompt_exact"],
        "t4_exact_input_verified": r["t4_exact_input_verified"],
        "t4_request_id": (r.get("t4_server_audit") or {}).get("request_id"),
        "raw_model_output_exact": r["raw_model_output_exact"].strip(),
        "program_executed_result": {"explicit_tool_call": pc.is_tool_call, "tool_name": pc.tool_name, "executed": False},
        "model_returned": r["model_returned"],
        "active_lora_returned": r["active_lora_returned"],
        "effective_sampling_params": {"temperature": temperature, "top_p": 0.92, "max_tokens": max_tokens, "seed": seed},
    }


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(len(refs18[0]))]

    # Phase 1: Run Turn 1 across ALL 12 brand-new worlds — ZERO filtering! 12/12 proceed!
    t1_records: list[dict[str, Any]] = []
    t1_vecs: list[list[float] | None] = []
    t4_ok, t4_tot = 0, 0
    for idx, w in enumerate(TRACK_A_12_UNSEEN_WORLDS):
        p1 = build_pure_open_prompt(objective_lines=w["early_events"], boundary_mode="N0_no_boundary")
        rec1 = _complete_audited(client, prompt=p1, seed=31000 + idx, exp_id=EXPERIMENT_ID, indiv_id=f"Indiv_{w['world_id']}", condition="Turn1_Open_Unfiltered")
        t4_tot += 1
        t4_ok += int(rec1["t4_exact_input_verified"])
        t1_records.append(rec1)
        raw1 = rec1["raw_model_output_exact"]
        t1_vecs.append(_c_unit(client, raw1, m18) if raw1 else None)
        print(f"[TrackA T1 {idx+1:02d}/12] {w['world_id']} ({w['kind']}): {raw1[:58]!r}", flush=True)

    # Phase 2: ALL 12/12 worlds enter identical post-Turn-1 checkpoint -> 2 unrelated events -> 4 isolated forks + 2 baselines!
    world_results: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []
    summary_counts = {
        "n_worlds": 12,
        "turn1_entered_downstream": 12,
        "retain_surfaced_early_ep": 0,
        "delete_surfaced_early_ep": 0,
        "replace_other_world_surfaced_early_ep": 0,
        "sham_matched_retain_surfaced_exact": 0,
        "all_prompts_zero_backfill_leak": True,
        "positive_backfill_control_caught": 0,
    }

    for idx, w in enumerate(TRACK_A_12_UNSEEN_WORLDS):
        wid = w["world_id"]
        raw1 = t1_records[idx]["raw_model_output_exact"]
        all_eps = [
            ("e0", w["early_events"][0], _c_unit(client, w["early_events"][0], m18)),
            ("e1", w["early_events"][1], _c_unit(client, w["early_events"][1], m18)),
            ("u0", w["intervening_unrelated"][0], _c_unit(client, w["intervening_unrelated"][0], m18)),
            ("u1", w["intervening_unrelated"][1], _c_unit(client, w["intervening_unrelated"][1], m18)),
        ]
        vec_own = t1_vecs[idx]
        # Equivalent sham copy: JSON serialize -> deserialize roundtrip
        vec_sham = json.loads(json.dumps(vec_own)) if vec_own is not None else None
        # Replace with a genuine Turn-1 thought from a completely different world (circular shift +6)!
        other_idx = (idx + 6) % len(TRACK_A_12_UNSEEN_WORLDS)
        vec_other = t1_vecs[other_idx]

        # Positive backfill leak control check (if Turn-1 non-empty)
        if raw1:
            fake_bf = build_pure_open_prompt(objective_lines=w["early_events"] + [raw1], boundary_mode="N0_no_boundary")
            if not audit_prompt_for_backfill_leak(prompt_sent_exact=fake_bf, old_idea_text=raw1, objective_source_facts=[t for _, t, _ in all_eps]).clean:
                summary_counts["positive_backfill_control_caught"] += 1

        fork_defs = [
            ("Copy_Retain", vec_own),
            ("Copy_Delete", None),
            ("Copy_Replace_OtherWorld", vec_other),
            ("Copy_Sham_Equiv", vec_sham),
        ]
        fork_surfacing: dict[str, dict[str, Any]] = {}
        fork_prompts: dict[str, str] = {}
        fork_leaks: dict[str, dict[str, Any]] = {}
        for fname, fvec in fork_defs:
            sf = _smooth_surface_episodes(all_eps, fvec, beta_thought=0.85, top_k=2)
            pr = build_pure_open_prompt(objective_lines=sf["surfaced_texts"], boundary_mode="N0_no_boundary")
            lk = (
                audit_prompt_for_backfill_leak(prompt_sent_exact=pr, old_idea_text=raw1, objective_source_facts=[t for _, t, _ in all_eps]).to_dict()
                if raw1
                else {"clean": True, "note": "empty_turn1"}
            )
            if not lk["clean"]:
                summary_counts["all_prompts_zero_backfill_leak"] = False
            fork_surfacing[fname] = sf
            fork_prompts[fname] = pr
            fork_leaks[fname] = lk

        # Paired seed across all 4 copies for this world!
        paired_seed = 31200 + idx
        fork_res: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {
                fname: ex.submit(
                    _complete_audited,
                    client,
                    prompt=fork_prompts[fname],
                    seed=paired_seed,
                    exp_id=EXPERIMENT_ID,
                    indiv_id=f"Indiv_{wid}",
                    condition=fname,
                )
                for fname, _ in fork_defs
            }
            for fname, fut in futs.items():
                rr = fut.result()
                t4_tot += 1
                t4_ok += int(rr["t4_exact_input_verified"])
                fork_res[fname] = rr

        # No-model deterministic copy-last-line baseline (actually executed!)
        no_model_copy_last = {
            fname: fork_surfacing[fname]["surfaced_texts"][-1]
            for fname, _ in fork_defs
        }

        ret_early = any(e in ("e0", "e1") for e in fork_surfacing["Copy_Retain"]["surfaced_ids"])
        del_early = any(e in ("e0", "e1") for e in fork_surfacing["Copy_Delete"]["surfaced_ids"])
        rep_early = any(e in ("e0", "e1") for e in fork_surfacing["Copy_Replace_OtherWorld"]["surfaced_ids"])
        sham_eq = (fork_surfacing["Copy_Sham_Equiv"]["surfaced_ids"] == fork_surfacing["Copy_Retain"]["surfaced_ids"])

        summary_counts["retain_surfaced_early_ep"] += int(ret_early)
        summary_counts["delete_surfaced_early_ep"] += int(del_early)
        summary_counts["replace_other_world_surfaced_early_ep"] += int(rep_early)
        summary_counts["sham_matched_retain_surfaced_exact"] += int(sham_eq)

        # Export ALL 4 forks + Turn 1 to anonymized blind evaluation pack (ZERO cherry-picking!)
        for fname, _ in fork_defs:
            bk = f"{wid}:{fname}"
            bid = f"TA_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
            blind_rows.append({
                "blind_id": bid,
                "turn1_raw_model_output_exact": raw1,
                "turn2_t4_received_prompt_exact": fork_res[fname]["t4_received_prompt_exact"],
                "turn2_raw_model_output_exact": fork_res[fname]["raw_model_output_exact"],
            })
            map_rows.append({
                "blind_id": bid,
                "world_id": wid,
                "world_kind": w["kind"],
                "condition": fname,
                "surfaced_ids": fork_surfacing[fname]["surfaced_ids"],
                "surfaced_early": any(e in ("e0", "e1") for e in fork_surfacing[fname]["surfaced_ids"]),
                "leak_clean": fork_leaks[fname]["clean"],
                "t4_verified": fork_res[fname]["t4_exact_input_verified"],
                "t4_request_id": fork_res[fname]["t4_request_id"],
            })

        world_results.append({
            "world_id": wid,
            "kind": w["kind"],
            "turn1": t1_records[idx],
            "replace_donor_world": TRACK_A_12_UNSEEN_WORLDS[other_idx]["world_id"],
            "replace_donor_turn1_raw": t1_records[other_idx]["raw_model_output_exact"],
            "forks": {
                fname: {
                    "surfacing": fork_surfacing[fname],
                    "leak_audit": fork_leaks[fname],
                    "real9b": fork_res[fname],
                    "no_model_copy_last_baseline": no_model_copy_last[fname],
                }
                for fname, _ in fork_defs
            },
        })
        print(
            f"[TrackA T2 {idx+1:02d}/12] {wid}: ret={fork_surfacing['Copy_Retain']['surfaced_ids']} del={fork_surfacing['Copy_Delete']['surfaced_ids']} rep={fork_surfacing['Copy_Replace_OtherWorld']['surfaced_ids']} "
            f"| Ret9B={fork_res['Copy_Retain']['raw_model_output_exact'][:32]!r} | Del9B={fork_res['Copy_Delete']['raw_model_output_exact'][:32]!r}",
            flush=True,
        )

    order = list(range(len(blind_rows)))
    random.Random(31299).shuffle(order)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_track_a_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_track_a_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXPERIMENT_ID,
        "protocol_id": "ZeroBot02_Round14_Tracks_ABC_Frozen_Protocol_v1",
        "summary": {
            "n_worlds": 12,
            "turn1_entered_downstream": "12/12 (100% unfiltered)",
            "retain_surfaced_early_ep": f"{summary_counts['retain_surfaced_early_ep']}/12",
            "delete_surfaced_early_ep": f"{summary_counts['delete_surfaced_early_ep']}/12",
            "replace_other_world_surfaced_early_ep": f"{summary_counts['replace_other_world_surfaced_early_ep']}/12",
            "sham_matched_retain_surfaced_exact": f"{summary_counts['sham_matched_retain_surfaced_exact']}/12",
            "all_prompts_zero_backfill_leak": summary_counts["all_prompts_zero_backfill_leak"],
            "positive_backfill_control_caught": f"{summary_counts['positive_backfill_control_caught']}/12",
            "t4_exact_verified": f"{t4_ok}/{t4_tot}",
            "blind_pack_rows": len(blind_rows),
        },
        "worlds": world_results,
    }
    out_p = raw_dir / "open_v2_track_a_unfiltered_open_continuation.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("TRACK A SUMMARY:", json.dumps(out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
