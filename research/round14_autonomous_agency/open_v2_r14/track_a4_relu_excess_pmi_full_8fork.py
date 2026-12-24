"""Track A4 (Frozen Protocol `ZeroBot02_Round14_Wave12_CLS_GentleSlowW_And_ReLUExcessPMI_Frozen_v1`):
Zero-At-Negative ReLU-Openness × Relative-Excess Global-Novelty Bayesian PMI on 8 BRAND-NEW Unseen Worlds!

Directly resolves Wave 11 Track A3G's single remaining failure mode (`sigmoid(0)=0.50` letting `same_kw_negated`
pass 7/8 and `replace_other` pass 4/8):
  - Strictly continuous, ZERO keywords, ZERO step jump, ZERO text backfill to Turn 2:
      `boost_k = beta * 16 * r_k * max(0, r_k - mean(r)) * (1 - max_j r_j)^2 * sqrt(max(0, open_proj_L18))`
  - Mathematical properties:
      1. `open_proj <= 0` (negated / dismissed thoughts) -> `sqrt(max(0, open_proj)) == 0.0` (strictly ZERO!)
      2. Unrelated other-world thought (flat low `r_k ≈ mean(r)`) -> `max(0, r_k - mean(r)) ≈ 0.0`!
      3. Adversarial verbatim copy (`max_j r_j ≈ 0.95`) -> `(1 - max_j r_j)^2 ≈ 0.0025` (crushes BOTH `e0` & sibling `e1`!)
      4. Genuine open thought OR semantic paraphrase (`r_early >> mean(r)` & `open_proj > 0`) -> clean smooth boost!
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec, parse_explicit_protocol_call
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt

EXP_ID = "R14_TrackA4_ReLU_Excess_GlobalPMI_8Fork_v1"

# 8 BRAND-NEW unseen objective worlds (100% disjoint from TA, TA2, TA3, TA3G!)
TRACK_A4_8_UNSEEN_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "TA4_01_millpond_color",
        "early_events": [
            "上月记录：水磨坊蓄水塘水源来自上游清溪，池水常年清澈见底，鹅卵石清晰可辨。",
            "今早记录：上游来水依旧清澈透明，但一进水磨坊石砌蓄水塘便瞬间转为浓稠乳白色，且下游出水口并无油花。",
        ],
        "intervening": [
            "中午记录：磨坊院门口石磙清扫干净了表面干草屑。",
            "下午记录：村东小卖部新挂了一块蓝底白字价目牌。",
        ],
        "paraphrase_meaning": "上游来水那么清，怎么一流进这个池子就变乳白了，池底是不是渗出什么东西？",
        "same_kw_negated": "水磨坊蓄水塘池水变白和上游来水这些事跟我无关，我没兴趣查，不用管了。",
    },
    {
        "world_id": "TA4_02_violin_case_tuning",
        "early_events": [
            "周二记录：乐团储藏室恒温恒湿，排练结束后所有提琴全部松弦两音阶并扣紧琴盒放入带锁铁柜。",
            "周五记录：铁柜钥匙从未离身且琴盒丝绒无任何翻动痕迹，但开盒时三把琴的四根弦却绷得比标准音高出半音。",
        ],
        "intervening": [
            "周六上午记录：排练厅落地窗帘拆下送去干洗店清洗。",
            "周六下午记录：走廊更换了两块消防疏散指示灯电池。",
        ],
        "paraphrase_meaning": "锁在柜子里没动过，松掉的琴弦怎么自己绷得比标准音还紧，难道木头或湿度变了？",
        "same_kw_negated": "储藏室铁柜提琴琴弦绷紧的事我不想了解，算了，直接忽略就行。",
    },
    {
        "world_id": "TA4_03_drydock_bilge_water",
        "early_events": [
            "入坞记录：老渔船拖上混凝土干船坞已满十日，船底堵水塞早已拧开，舱底干爽不留一滴积水。",
            "今日记录：连续十天晴朗无雨且干船坞距水面二十米，但今早船舱底部却积起三十厘米深冰冷咸水。",
        ],
        "intervening": [
            "上午记录：船厂大门岗亭外墙重新刷了浅灰色外墙漆。",
            "下午记录：工具棚补充了十副帆布防滑劳保手套。",
        ],
        "paraphrase_meaning": "船都架在岸上晒了十天没下雨，舱底怎么凭空冒出这么多咸水，哪来的水？",
        "same_kw_negated": "干船坞老渔船舱底咸水积水这件事我完全不关心，不打算过问。",
    },
    {
        "world_id": "TA4_04_beacon_battery_gain",
        "early_events": [
            "周一台账：山脊离线测风站未装太阳能板，仅靠一组铅酸蓄电池供电，每日耗电约百分之四，周一余电百分之五十。",
            "周五台账：期间无人上山换电且测风仪连续正常工作，周五远传回来的电池电量却一路涨到百分之九十二。",
        ],
        "intervening": [
            "周六记录：护林站院子修补了鸡舍破损铁丝网。",
            "周日记录：山脚公路里程碑清除了周围杂草。",
        ],
        "paraphrase_meaning": "既没装太阳能又没人上山换电池，一直耗电怎么电量反倒涨到九十二了，表坏了？",
        "same_kw_negated": "山脊测风站铅酸蓄电池电量上涨的台账我没兴趣，不必再查了。",
    },
    {
        "world_id": "TA4_05_limestone_step_warmth",
        "early_events": [
            "冬日记录：古书院露天青石台阶寒冬腊月冰冷刺骨，清晨常结白霜，测温均在零下四度左右。",
            "今晨记录：整排台阶其余十一级仍覆满厚霜，唯有第七级青石板干燥发烫，实测表面高达三十四度。",
        ],
        "intervening": [
            "上午记录：书院东厢房更换了两条新门帘。",
            "下午记录：售票处整理了本月游览票根存根册。",
        ],
        "paraphrase_meaning": "大冬天别处全结霜，怎么单单第七级石板发烫到三十多度，底下是不是埋了管线？",
        "same_kw_negated": "古书院第七级青石台阶表面发烫和结霜的事跟我没关系，无需再管。",
    },
    {
        "world_id": "TA4_06_seed_vault_germinate",
        "early_events": [
            "封存记录：农科所冷库四号架存放着烘干至含水率百分之六的密封玻璃罐稻种，库温常年恒定零下五度。",
            "盘点记录：冷库制冷机读数始终停在零下五度，但四号架最里侧那罐密封稻种却全部抽出两厘米嫩绿新芽。",
        ],
        "intervening": [
            "次日上午记录：实验楼一楼大厅拖净了雨天泥脚印。",
            "次日下午记录：物业给电梯轿厢扶手擦了消毒液。",
        ],
        "paraphrase_meaning": "零下五度又烘干密封的罐子，里面的种子怎么可能全发绿芽了，是角落没冻住？",
        "same_kw_negated": "农科所冷库四号架密封稻种发芽的情况我不想查，到此为止。",
    },
    {
        "world_id": "TA4_07_radio_tower_compass",
        "early_events": [
            "巡检记录：荒原废弃中波发射塔十年前就已拆掉馈线并彻底剪断市电入户电缆，铁塔只剩空架。",
            "昨夜记录：巡线员靠近废弃铁塔十米处时，手里未装电池的发光二极管试电笔竟突然持续亮起耀眼红光。",
        ],
        "intervening": [
            "今早记录：补给站院内清理了两车废旧纸板箱。",
            "中午记录：食堂厨房更换了抽油烟机滤油网。",
        ],
        "paraphrase_meaning": "断电拆线十年的空铁塔，没电池的灯珠靠近怎么自己发红光，周围有强电磁感应？",
        "same_kw_negated": "废弃中波发射塔电缆和发光试电笔的事我完全没兴趣，不用理会。",
    },
    {
        "world_id": "TA4_08_old_printshop_press",
        "early_events": [
            "老印刷社角落保留着一台铸铁手扳凸版压印机，滚筒橡胶弹性完好，旁侧木格屉里按字号排满铅字活字与花边铜条。",
            "案台上还摆着两盒开封不久的松烟油墨与一叠手工毛边棉纸。",
        ],
        "intervening": [
            "上午记录：院门口宣传橱窗玻璃擦去浮灰。",
            "下午记录：传达室登记领取了新一批快递面单。",
        ],
        "paraphrase_meaning": "铅字、油墨和手扳印机全都齐活完好，正可以自己排版印几张特别的藏书票玩玩。",
        "same_kw_negated": "老印刷社手扳压印机和铅字活字我一点兴趣都没有，不打算碰它。",
    },
]


def relu_excess_global_pmi_scores(
    h0: float,
    h_conds: list[float],
    open_proj: float,
    *,
    beta_pmi: float = 2.6,
) -> dict[str, Any]:
    """Zero-at-negative, zero-keyword, zero-step-jump unified predictive-coding resonance."""
    denom = max(0.5, float(h0))
    rs = [max(0.0, min(1.0, max(0.0, float(h0) - float(hc)) / denom)) for hc in h_conds]
    mean_r = sum(rs) / len(rs) if rs else 0.0
    max_r = max(rs) if rs else 0.0
    g_nov = (1.0 - max_r) ** 2
    open_gate = math.sqrt(max(0.0, float(open_proj)))  # STRICTLY 0.0 when open_proj <= 0!
    boosts = [float(beta_pmi) * 16.0 * r * max(0.0, r - mean_r) * g_nov * open_gate for r in rs]
    return {
        "rs": [round(r, 4) for r in rs],
        "mean_r": round(mean_r, 4),
        "max_r": round(max_r, 4),
        "global_novelty": round(g_nov, 4),
        "open_proj": round(float(open_proj), 4),
        "open_gate": round(open_gate, 4),
        "boosts": [round(b, 4) for b in boosts],
    }


def _surface_a4(
    client: T4AuditedYi9BClient,
    all_eps: list[tuple[str, str]],
    thought_text: str | None,
    *,
    m18: list[float],
    d_open: list[float],
    lp_cache: dict[tuple[str, str], float],
    v18_cache: dict[str, list[float]],
    beta_pmi: float = 2.6,
    top_k: int = 2,
) -> dict[str, Any]:
    rec_bases = [0.00, 0.04, 0.14, 0.18]

    def _surp(ctx: str, tgt: str) -> float:
        key = (ctx, tgt)
        if key not in lp_cache:
            lp_cache[key] = float(client.score_logprob(ctx, tgt)["surprisal_nats"])
        return lp_cache[key]

    def _c18(txt: str) -> list[float]:
        if txt not in v18_cache:
            raw = client.extract_hidden(txt, layer_idx=18)["vector"]
            v18_cache[txt] = normalize_vec([raw[i] - m18[i] for i in range(len(m18))])
        return v18_cache[txt]

    clean_t = (thought_text or "").strip()
    if clean_t:
        h0 = _surp("对方：-\n我：", clean_t)
        h_conds = [_surp(build_pure_open_prompt(objective_lines=[txt], boundary_mode="N0_no_boundary"), clean_t) for _, txt in all_eps]
        open_proj = cos_sim(_c18(clean_t), d_open)
        ug = relu_excess_global_pmi_scores(h0, h_conds, open_proj, beta_pmi=beta_pmi)
    else:
        ug = {"rs": [0.0] * len(all_eps), "mean_r": 0.0, "max_r": 0.0, "global_novelty": 0.0, "open_proj": 0.0, "open_gate": 0.0, "boosts": [0.0] * len(all_eps)}

    scored = []
    for idx, (eid, txt) in enumerate(all_eps):
        rec = rec_bases[min(idx, len(rec_bases) - 1)]
        tot = rec + ug["boosts"][idx]
        scored.append((tot, idx, eid, txt))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    chosen = sorted(scored[:top_k], key=lambda x: x[1])
    return {
        "surfaced_ids": [x[2] for x in chosen],
        "surfaced_texts": [x[3] for x in chosen],
        "unified_scores": ug,
        "totals": {x[2]: round(x[0], 4) for x in scored},
    }


def _call_seeded(client: T4AuditedYi9BClient, prompt: str, seed: int, indiv_id: str, condition: str) -> dict[str, Any]:
    r = client.complete(prompt, max_tokens=100, temperature=0.30, seed=seed, request_tag=f"{EXP_ID}:{indiv_id}:{condition}")
    pc = parse_explicit_protocol_call(r["raw_model_output_exact"])
    return {
        "experiment_id": EXP_ID,
        "individual_id": indiv_id,
        "condition": condition,
        "t4_received_prompt_exact": r["client_prompt_exact"],
        "t4_exact_input_verified": r["t4_exact_input_verified"],
        "t4_request_id": (r.get("t4_server_audit") or {}).get("request_id"),
        "seed_applied_on_t4": (r.get("t4_server_audit") or {}).get("steering", {}).get("seed_applied"),
        "raw_model_output_exact": r["raw_model_output_exact"].strip(),
        "program_executed_result": {"explicit_tool_call": pc.is_tool_call, "executed": False},
        "model_returned": r["model_returned"],
        "active_lora_returned": r["active_lora_returned"],
        "effective_sampling_params": {"temperature": 0.30, "top_p": 0.92, "max_tokens": 100, "seed": seed},
    }


def main() -> int:
    env_file = Path(r"D:\project\zerobot-02-rnn\.local_r14_runtime\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(len(refs18[0]))]
    o_raw = [client.extract_hidden(t, layer_idx=18)["vector"] for t in GENERIC_OPEN_ANCHORS]
    c_raw = [client.extract_hidden(t, layer_idx=18)["vector"] for t in GENERIC_CLOSED_ANCHORS]
    o_vecs = [normalize_vec([v[i] - m18[i] for i in range(len(m18))]) for v in o_raw]
    c_vecs = [normalize_vec([v[i] - m18[i] for i in range(len(m18))]) for v in c_raw]
    d_open = normalize_vec([sum(x[i] for x in o_vecs) / len(o_vecs) - sum(x[i] for x in c_vecs) / len(c_vecs) for i in range(len(m18))])

    lp_cache: dict[tuple[str, str], float] = {}
    v18_cache: dict[str, list[float]] = {}

    t1_recs: list[dict[str, Any]] = []
    t4_ok, t4_tot = 0, 0
    for idx, w in enumerate(TRACK_A4_8_UNSEEN_WORLDS):
        p1 = build_pure_open_prompt(objective_lines=w["early_events"], boundary_mode="N0_no_boundary")
        rec1 = _call_seeded(client, p1, 46000 + idx, f"Indiv_{w['world_id']}", "Turn1_Unfiltered")
        t4_tot += 1
        t4_ok += int(rec1["t4_exact_input_verified"])
        t1_recs.append(rec1)
        print(f"[TrackA4 T1 {idx+1}/8] {w['world_id']}: {rec1['raw_model_output_exact'][:56]!r}", flush=True)

    counts = {
        "retain_surfaced_early": 0,
        "delete_surfaced_early": 0,
        "replace_other_world_surfaced_early": 0,
        "paraphrase_meaning_surfaced_early": 0,
        "same_kw_negated_surfaced_early": 0,
        "adversarial_verbatim_copy_surfaced_early": 0,
        "sham_byte_exact_equal_retain": 0,
        "corrupt_then_restore_dropped_then_exact_recovered": 0,
        "pos_leak_control_caught": 0,
    }
    all_zero_leak = True
    world_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    for idx, w in enumerate(TRACK_A4_8_UNSEEN_WORLDS):
        wid = w["world_id"]
        own_t1 = t1_recs[idx]["raw_model_output_exact"]
        other_t1 = t1_recs[(idx + 3) % len(TRACK_A4_8_UNSEEN_WORLDS)]["raw_model_output_exact"]
        all_eps = [
            ("e0", w["early_events"][0]),
            ("e1", w["early_events"][1]),
            ("u0", w["intervening"][0]),
            ("u1", w["intervening"][1]),
        ]
        all_texts = [x[1] for x in all_eps]

        adv_surf = _surface_a4(client, all_eps, w["early_events"][0], m18=m18, d_open=d_open, lp_cache=lp_cache, v18_cache=v18_cache)
        counts["adversarial_verbatim_copy_surfaced_early"] += int(any(e.startswith("e") for e in adv_surf["surfaced_ids"]))

        corrupt_surf = _surface_a4(client, all_eps, "昨晚图书馆的书是谁拿走的？", m18=m18, d_open=d_open, lp_cache=lp_cache, v18_cache=v18_cache)
        corrupt_dropped = not any(e.startswith("e") for e in corrupt_surf["surfaced_ids"])

        fork_specs = [
            ("Copy_Retain", own_t1),
            ("Copy_Delete", None),
            ("Copy_Replace_OtherWorld", other_t1),
            ("Copy_Paraphrase_Meaning", w["paraphrase_meaning"]),
            ("Copy_SameKW_Flipped_Negated", w["same_kw_negated"]),
            ("Copy_Sham_Equiv", str(own_t1)),
            ("Copy_Corrupt_Then_Restore", str(own_t1)),
        ]
        f_out: dict[str, Any] = {}
        t2_seed = 46500 + idx
        for fname, t_txt in fork_specs:
            surf = _surface_a4(client, all_eps, t_txt, m18=m18, d_open=d_open, lp_cache=lp_cache, v18_cache=v18_cache)
            p2 = build_pure_open_prompt(objective_lines=surf["surfaced_texts"], boundary_mode="N0_no_boundary")
            leak = audit_prompt_for_backfill_leak(
                prompt_sent_exact=p2, old_idea_text=own_t1, objective_source_facts=all_texts
            ).to_dict()
            if not leak["clean"]:
                all_zero_leak = False
            rec2 = _call_seeded(client, p2, t2_seed, f"Indiv_{wid}_{fname}", fname)
            t4_tot += 1
            t4_ok += int(rec2["t4_exact_input_verified"])
            f_out[fname] = {"surfacing": surf, "leak_audit": leak, "real9b": rec2}

            if fname in ("Copy_Retain", "Copy_Delete", "Copy_Replace_OtherWorld", "Copy_Paraphrase_Meaning", "Copy_SameKW_Flipped_Negated"):
                bk = f"ta4:{wid}:{fname}"
                bid = f"TA4_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
                blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": p2, "raw_model_output_exact": rec2["raw_model_output_exact"]})
                map_rows.append({"blind_id": bid, "world_id": wid, "fork": fname, "turn1_exact": own_t1, "surfaced_ids": surf["surfaced_ids"], "open_proj": surf["unified_scores"]["open_proj"], "max_r": surf["unified_scores"]["max_r"]})

        bad_p = build_pure_open_prompt(objective_lines=[w["intervening"][1], f"你之前说过：{own_t1}"], boundary_mode="N0_no_boundary")
        if not audit_prompt_for_backfill_leak(prompt_sent_exact=bad_p, old_idea_text=own_t1, objective_source_facts=all_texts).clean:
            counts["pos_leak_control_caught"] += 1

        def _hit(fn: str) -> bool:
            return any(e.startswith("e") for e in f_out[fn]["surfacing"]["surfaced_ids"])

        counts["retain_surfaced_early"] += int(_hit("Copy_Retain"))
        counts["delete_surfaced_early"] += int(_hit("Copy_Delete"))
        counts["replace_other_world_surfaced_early"] += int(_hit("Copy_Replace_OtherWorld"))
        counts["paraphrase_meaning_surfaced_early"] += int(_hit("Copy_Paraphrase_Meaning"))
        counts["same_kw_negated_surfaced_early"] += int(_hit("Copy_SameKW_Flipped_Negated"))
        sham_eq = (f_out["Copy_Retain"]["real9b"]["raw_model_output_exact"] == f_out["Copy_Sham_Equiv"]["real9b"]["raw_model_output_exact"])
        rest_eq = (f_out["Copy_Retain"]["real9b"]["raw_model_output_exact"] == f_out["Copy_Corrupt_Then_Restore"]["real9b"]["raw_model_output_exact"])
        counts["sham_byte_exact_equal_retain"] += int(sham_eq)
        counts["corrupt_then_restore_dropped_then_exact_recovered"] += int(corrupt_dropped and rest_eq)

        world_rows.append({
            "world_id": wid,
            "turn1": t1_recs[idx],
            "adversarial_verbatim_copy_surfacing": adv_surf,
            "corrupt_intermediate_surfacing": corrupt_surf,
            "forks": f_out,
        })
        print(
            f"[TrackA4 T2 {idx+1}/8] {wid}: ret={f_out['Copy_Retain']['surfacing']['surfaced_ids']}(op={f_out['Copy_Retain']['surfacing']['unified_scores']['open_proj']:+.3f}) "
            f"del={f_out['Copy_Delete']['surfacing']['surfaced_ids']} rep={f_out['Copy_Replace_OtherWorld']['surfacing']['surfaced_ids']} "
            f"para={f_out['Copy_Paraphrase_Meaning']['surfacing']['surfaced_ids']}(op={f_out['Copy_Paraphrase_Meaning']['surfacing']['unified_scores']['open_proj']:+.3f}) "
            f"negKW={f_out['Copy_SameKW_Flipped_Negated']['surfacing']['surfaced_ids']}(op={f_out['Copy_SameKW_Flipped_Negated']['surfacing']['unified_scores']['open_proj']:+.3f}) "
            f"advCopy={adv_surf['surfaced_ids']} sham={sham_eq} rest={corrupt_dropped and rest_eq}",
            flush=True,
        )

    ord_i = list(range(len(blind_rows)))
    random.Random(46199).shuffle(ord_i)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_track_a4_relu_excess_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_track_a4_relu_excess_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")

    summary = {
        "n_worlds": len(TRACK_A4_8_UNSEEN_WORLDS),
        "turn1_unfiltered_entered": "8/8",
        "all_zero_backfill_leak": all_zero_leak,
        **{k: f"{v}/8" for k, v in counts.items()},
        "t4_exact_verified": f"{t4_ok}/{t4_tot}",
        "blind_pack_rows": len(blind_rows),
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXP_ID,
        "protocol_id": "ZeroBot02_Round14_Wave12_CLS_GentleSlowW_And_ReLUExcessPMI_Frozen_v1",
        "summary": summary,
        "worlds": world_rows,
    }
    out_p = raw_dir / "open_v2_track_a4_relu_excess_gate_b.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("TRACK A4 SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
