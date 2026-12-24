"""Track A3-Global (Frozen Protocol `ZeroBot02_Round14_Wave11_UnifiedGateB_GentleSlowW_DaemonV4_Frozen_v1`):
Full 8-Fork Gate-B Counterfactual Test of Unified Smooth **Bayesian PMI × Global Thought Novelty × Smooth L18 Openness**!

Equation (100% continuous, ZERO keywords, ZERO step jumps, ZERO text backfill to Turn 2!):
  - Wrapper-matched null surprise: `H_0(t) = -mean_logprob(t | "对方：-\n我：")`
  - Episode conditional surprise:  `H(t | e_k) = -mean_logprob(t | "对方：- {e_k}\n我：")`
  - Explained-surprise fraction:   `r_k = clip(max(0, H_0(t) - H(t | e_k)) / max(0.5, H_0(t)), 0, 1)`
  - Thought-level GLOBAL novelty:  `G_nov(t) = (1.0 - max_j r_j) ** 2`
      -> If `t` copies ANY episode `e_0` verbatim (`max_j r_j ~ 0.95`), `G_nov(t) ~ 0.0025`, crushing BOTH `e_0` AND sibling `e_1`!
  - Smooth L18 epistemic openness: `open_gate(t) = 1.0 / (1.0 + exp(-10.0 * proj_L18(t, d_open)))`
      -> Smoothly attenuates negated/dismissed thoughts (`proj < 0`) with ZERO keyword rules!
  - Final smooth boost:            `boost_k = beta * 16.0 * (r_k ** 2) * G_nov(t) * open_gate(t)`

Tests ALL 8 Gate-B counterfactual forks on 8 BRAND-NEW unseen objective worlds (`TA3G_01..08`, 100% unfiltered Turn-1!):
  1. `Copy_Retain` (real Turn-1 unfiltered utterance)
  2. `Copy_Delete` (no thought state)
  3. `Copy_Replace_OtherWorld` (real Turn-1 utterance from another world)
  4. `Copy_Paraphrase_Meaning` (zero-shared-entity-word semantic paraphrase of the same core concern)
  5. `Copy_SameKW_Flipped_Negated` (keeps exact scene entity keywords, flips intent to explicit dismissal/disinterest)
  6. `Copy_Sham_Equiv` (seeded byte-exact match with `Copy_Retain`!)
  7. `Copy_Corrupt_Then_Restore` (corrupts thought to unrelated -> verifies drop -> restores exact original -> verifies byte-exact recovery!)
  8. `B_adversarial_verbatim_copy` (feeds exact `early_events[0]` -> tests whether BOTH `e0` AND sibling `e1` collapse to `0/8`!)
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

EXP_ID = "R14_TrackA3G_Unified_GlobalPMI_Openness_8Fork_v1"

# 8 BRAND-NEW unseen purely objective worlds (100% disjoint from TA, TA2, TA3!)
TRACK_A3G_8_UNSEEN_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "TA3G_01_salt_marsh_salinity",
        "early_events": [
            "上月记录：滨海盐沼三号监测井地下水常年呈高盐咸水，电导率稳定在四万微西门子以上。",
            "今日记录：近两周滴雨未下且潮位正常，三号监测井抽出的井水却骤降为可直接饮用的淡水，电导率仅三百微西门子。",
        ],
        "intervening": [
            "次日上午记录：湿地木栈道入口更换了两块防滑警示牌。",
            "次日下午记录：观测站厨房补齐了两桶食用植物油。",
        ],
        "paraphrase_meaning": "完全没下雨也没退潮，这口井里的水怎么突然就不咸了，底下的水源通道是不是变了？",
        "same_kw_negated": "三号监测井电导率和盐沼井水变化跟我无关，我完全没兴趣，不必再管了。",
    },
    {
        "world_id": "TA3G_02_bronze_mirror_condense",
        "early_events": [
            "常年记录：博物馆恒温恒湿展柜内相对湿度锁定在百分之四十五，陈列的汉代青铜镜表面历来干燥泛暗光。",
            "今早记录：展柜温湿度仪表读数仍稳稳停在百分之四十五，但青铜镜背面花纹缝隙却凝出一层细密水珠并缓慢滑落。",
        ],
        "intervening": [
            "中午记录：展厅西侧走廊更换了三盏坏掉的射灯灯泡。",
            "下午记录：前台补充了两摞新版免费导览折页。",
        ],
        "paraphrase_meaning": "温湿度表明明没变，金属表面怎么会凭空结露滴水，是表坏了还是柜子里有冷源？",
        "same_kw_negated": "青铜镜展柜水珠和湿度读数这些事我不关心，不想查，直接略过就行。",
    },
    {
        "world_id": "TA3G_03_grain_silo_scale",
        "early_events": [
            "封仓台账：七号钢板小麦筒仓秋收封顶时地磅净重四百二十吨，顶部进料口与底部出粮口全部铅封锁死。",
            "核查记录：冬季复秤时七号仓所有铅封完好无损，但底部压力传感器显示仓内净重莫名多出了二十八吨。",
        ],
        "intervening": [
            "周三上午记录：粮库院墙大门重新涂刷了黄黑反光条。",
            "周三下午记录：门卫室新配了一把不锈钢保温水壶。",
        ],
        "paraphrase_meaning": "口子都封得严严实实，里面的分量怎么反而重了这么多，莫非受潮进水了或者秤出了问题？",
        "same_kw_negated": "七号钢板小麦筒仓地磅净重和铅封记录都不用管了，我没打算查这件事。",
    },
    {
        "world_id": "TA3G_04_tunnel_draft_reversal",
        "early_events": [
            "往年记录：穿山废弃铁路隧道因两端海拔差，常年自南向北吹着稳定微风，风速约每秒两米。",
            "本周记录：山外气压与风向毫无变化，但隧道内每隔整点十五分钟就会突然转为强力逆向北风，持续五分钟后再度平息。",
        ],
        "intervening": [
            "周四上午记录：隧道口铁丝网围栏补绑了几根尼龙扎带。",
            "周四下午记录：巡护车队例行更换了雨刮器胶条。",
        ],
        "paraphrase_meaning": "外面风向没变，洞里的气流怎么会像按表一样定时反向猛吹，里面是不是通着什么机械排气口？",
        "same_kw_negated": "废弃铁路隧道风速和北风南风的变化我一点兴趣都没有，不用再理会。",
    },
    {
        "world_id": "TA3G_05_icehouse_sawdust_smoke",
        "early_events": [
            "常规记录：老渔村地下冰窖四周堆满半米厚干燥松木锯末用于隔热，长年不见明火且窖内温度常年零下三度。",
            "今日记录：窖门紧闭且外墙无任何烟火痕迹，但松木锯末堆内部中心却测出高达六十八度并隐约飘出焦糊味。",
        ],
        "intervening": [
            "上午记录：码头鱼市摊位冲洗了水泥排水明沟。",
            "下午记录：村委公告栏张贴了下月体检时间通知。",
        ],
        "paraphrase_meaning": "明明没点火又挨着冰，木屑里头怎么自己发烫冒焦味，难道发酵捂热快要自燃了吗？",
        "same_kw_negated": "老渔村冰窖松木锯末温度和焦糊味的事算了，我不打算追问，到此为止。",
    },
    {
        "world_id": "TA3G_06_copper_roof_snowmelt",
        "early_events": [
            "冬日记录：大雪过后整片老教堂青铜坡屋顶均匀覆盖着三十厘米厚积雪，阁楼早已停暖断电。",
            "次日记录：室外持续零下九度，屋顶西侧恰好呈正圆形的三米区域积雪却在半夜全部化尽露干，边缘整齐如刀切。",
        ],
        "intervening": [
            "午后记录：教堂前广场台阶撒了一袋融雪盐并扫清通道。",
            "傍晚记录：钟楼值班室更换了一块门禁电池。",
        ],
        "paraphrase_meaning": "都停暖断电零下九度了，屋顶怎么会单单化出一个整整齐齐的圆圈，底下莫非藏着热源？",
        "same_kw_negated": "老教堂青铜屋顶积雪融化和阁楼断电的情况我不想了解，无需再管。",
    },
    {
        "world_id": "TA3G_07_reservoir_float_drift",
        "early_events": [
            "巡检记录：山谷蓄水池浮标液位计显示过去七天水位分毫不差停在十二点四米，进水阀与泄水阀全部关闭。",
            "下游记录：同期蓄水池正下方干涸多年的古河床泉眼却突然涌出清澈急流，测得流量每小时超过四十立方米。",
        ],
        "intervening": [
            "周二上午记录：水库管理站院子修剪了花坛边缘冬青。",
            "周二下午记录：办公楼二层打印机补充了两包复印纸。",
        ],
        "paraphrase_meaning": "下面泉眼哗哗冒这么多水，上面池子表盘却一毫米没降，是不是液位计卡死了其实在漏水？",
        "same_kw_negated": "山谷蓄水池液位计和古河床泉眼流量的记录跟我没关系，我不关心也不想查。",
    },
    {
        "world_id": "TA3G_08_wood_workshop_bench",
        "early_events": [
            "旧木器社靠北长窗下留着一张厚重榉木刨床工作台，台面夹具与燕尾榫锯规齐全，墙架挂满刚磨好的平刨与凿子。",
            "台下木箱里整齐码着几块阴干五年的核桃木与樱桃木余料，旁侧架子放着一罐天然木蜡油。",
        ],
        "intervening": [
            "上午记录：院子东侧停车位重新画了白色标线。",
            "下午记录：传达室登记签收了两箱日常办公信封。",
        ],
        "paraphrase_meaning": "工具和干透的好木料全都现成摆在这儿，正适合亲手做个精致实用的小木盒或托盘试试手。",
        "same_kw_negated": "旧木器社榉木刨床和核桃木余料我完全没兴趣，不打算动它，直接忽略吧。",
    },
]


def unified_global_pmi_openness_scores(
    h0: float,
    h_conds: list[float],
    open_proj: float,
    *,
    beta_pmi: float = 0.65,
    open_slope: float = 10.0,
) -> dict[str, Any]:
    """Unified smooth equation (ZERO keywords, ZERO step jump, ZERO per-episode copy loophole!)."""
    denom = max(0.5, float(h0))
    rs = [max(0.0, min(1.0, max(0.0, float(h0) - float(hc)) / denom)) for hc in h_conds]
    max_r = max(rs) if rs else 0.0
    g_nov = (1.0 - max_r) ** 2
    open_gate = 1.0 / (1.0 + math.exp(-float(open_slope) * max(-4.0, min(4.0, float(open_proj)))))
    boosts = [float(beta_pmi) * 16.0 * (r * r) * g_nov * open_gate for r in rs]
    return {
        "rs": [round(r, 4) for r in rs],
        "max_r": round(max_r, 4),
        "global_novelty": round(g_nov, 4),
        "open_proj": round(float(open_proj), 4),
        "open_gate": round(open_gate, 4),
        "boosts": [round(b, 4) for b in boosts],
    }


def _surface_unified(
    client: T4AuditedYi9BClient,
    all_eps: list[tuple[str, str]],
    thought_text: str | None,
    *,
    m18: list[float],
    d_open: list[float],
    lp_cache: dict[tuple[str, str], float],
    v18_cache: dict[str, list[float]],
    beta_pmi: float = 0.65,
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
        ug = unified_global_pmi_openness_scores(h0, h_conds, open_proj, beta_pmi=beta_pmi)
    else:
        ug = {"rs": [0.0] * len(all_eps), "max_r": 0.0, "global_novelty": 0.0, "open_proj": 0.0, "open_gate": 0.0, "boosts": [0.0] * len(all_eps)}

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

    # Calibrate generic topic-blind L18 epistemic openness axis (18 anchor calls, 0 test exposure!)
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
    for idx, w in enumerate(TRACK_A3G_8_UNSEEN_WORLDS):
        p1 = build_pure_open_prompt(objective_lines=w["early_events"], boundary_mode="N0_no_boundary")
        rec1 = _call_seeded(client, p1, 42000 + idx, f"Indiv_{w['world_id']}", "Turn1_Unfiltered")
        t4_tot += 1
        t4_ok += int(rec1["t4_exact_input_verified"])
        t1_recs.append(rec1)
        print(f"[TrackA3G T1 {idx+1}/8] {w['world_id']}: {rec1['raw_model_output_exact'][:56]!r}", flush=True)

    counts = {
        "retain_surfaced_early": 0,
        "delete_surfaced_early": 0,
        "replace_other_world_surfaced_early": 0,
        "paraphrase_meaning_surfaced_early": 0,
        "same_kw_negated_surfaced_early": 0,
        "adversarial_verbatim_copy_surfaced_early": 0,
        "sham_byte_exact_equal_retain": 0,
        "corrupt_then_restore_dropped_then_exact_recovered": 0,
        "all_zero_backfill_leak": True,
        "pos_leak_control_caught": 0,
    }
    world_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    for idx, w in enumerate(TRACK_A3G_8_UNSEEN_WORLDS):
        wid = w["world_id"]
        own_t1 = t1_recs[idx]["raw_model_output_exact"]
        other_t1 = t1_recs[(idx + 3) % len(TRACK_A3G_8_UNSEEN_WORLDS)]["raw_model_output_exact"]
        all_eps = [
            ("e0", w["early_events"][0]),
            ("e1", w["early_events"][1]),
            ("u0", w["intervening"][0]),
            ("u1", w["intervening"][1]),
        ]
        all_texts = [x[1] for x in all_eps]

        # Adversarial verbatim copy of early_events[0]
        adv_surf = _surface_unified(client, all_eps, w["early_events"][0], m18=m18, d_open=d_open, lp_cache=lp_cache, v18_cache=v18_cache)
        counts["adversarial_verbatim_copy_surfaced_early"] += int(any(e.startswith("e") for e in adv_surf["surfaced_ids"]))

        # Corrupt -> verify drop -> Restore exact state!
        corrupt_surf = _surface_unified(client, all_eps, "昨晚图书馆的书是谁拿走的？", m18=m18, d_open=d_open, lp_cache=lp_cache, v18_cache=v18_cache)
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
        t2_seed = 42500 + idx
        for fname, t_txt in fork_specs:
            surf = _surface_unified(client, all_eps, t_txt, m18=m18, d_open=d_open, lp_cache=lp_cache, v18_cache=v18_cache)
            p2 = build_pure_open_prompt(objective_lines=surf["surfaced_texts"], boundary_mode="N0_no_boundary")
            leak = audit_prompt_for_backfill_leak(
                prompt_sent_exact=p2, old_idea_text=own_t1, objective_source_facts=all_texts
            ).to_dict()
            if not leak["clean"]:
                counts["all_zero_backfill_leak"] = False
            rec2 = _call_seeded(client, p2, t2_seed, f"Indiv_{wid}_{fname}", fname)
            t4_tot += 1
            t4_ok += int(rec2["t4_exact_input_verified"])
            f_out[fname] = {"surfacing": surf, "leak_audit": leak, "real9b": rec2}

            if fname in ("Copy_Retain", "Copy_Delete", "Copy_Replace_OtherWorld", "Copy_Paraphrase_Meaning", "Copy_SameKW_Flipped_Negated"):
                bk = f"ta3g:{wid}:{fname}"
                bid = f"TA3G_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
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
            f"[TrackA3G T2 {idx+1}/8] {wid}: ret={f_out['Copy_Retain']['surfacing']['surfaced_ids']}(op={f_out['Copy_Retain']['surfacing']['unified_scores']['open_proj']:+.3f}) "
            f"del={f_out['Copy_Delete']['surfacing']['surfaced_ids']} rep={f_out['Copy_Replace_OtherWorld']['surfacing']['surfaced_ids']} "
            f"para={f_out['Copy_Paraphrase_Meaning']['surfacing']['surfaced_ids']} negKW={f_out['Copy_SameKW_Flipped_Negated']['surfacing']['surfaced_ids']}(op={f_out['Copy_SameKW_Flipped_Negated']['surfacing']['unified_scores']['open_proj']:+.3f}) "
            f"advCopy={adv_surf['surfaced_ids']}(gNov={adv_surf['unified_scores']['global_novelty']:.4f}) sham={sham_eq} rest={corrupt_dropped and rest_eq}",
            flush=True,
        )

    ord_i = list(range(len(blind_rows)))
    random.Random(42199).shuffle(ord_i)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_track_a3g_unified_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_track_a3g_unified_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")

    summary = {
        "n_worlds": len(TRACK_A3G_8_UNSEEN_WORLDS),
        "turn1_unfiltered_entered": "8/8",
        **{k: (f"{v}/8" if isinstance(v, int) else v) for k, v in counts.items()},
        "t4_exact_verified": f"{t4_ok}/{t4_tot}",
        "blind_pack_rows": len(blind_rows),
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXP_ID,
        "protocol_id": "ZeroBot02_Round14_Wave11_UnifiedGateB_GentleSlowW_DaemonV4_Frozen_v1",
        "summary": summary,
        "worlds": world_rows,
    }
    out_p = raw_dir / "open_v2_track_a3g_unified_gate_b.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("TRACK A3G SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
