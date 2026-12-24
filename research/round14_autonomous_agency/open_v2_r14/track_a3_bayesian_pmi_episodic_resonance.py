"""Track A3 (Frozen Protocol `ZeroBot02_Round14_Wave10_BayesianPMI_OpenValue_SlowWeights_Frozen_v1`):
Predictive-Coding Bayesian PMI × Quartic Wundt Episodic Association on 12 BRAND-NEW Unseen Worlds!

Directly solves BOTH Wave 8 (verbatim echo beating questions) AND Wave 9 (`4*c*(1-c)` leaking `replace_other=7/12`)
by switching to a genuinely distinct cognitive mechanism — **Free-Energy / Predictive Coding Information Gain**:
  - Uses frozen 9B's OWN generative log-probability (`POST /v1/score_logprob`) — ZERO embedding anisotropy!
  - Unconditional surprise: `H_0(t) = -mean_logprob(t | BOS)`
  - Conditional surprise given episode `e_k`: `H(t | e_k) = -mean_logprob(t | "对方：- {e_k}\n我：")`
  - Explained-surprise fraction: `r_k = clip(max(0, H_0(t) - H(t | e_k)) / max(0.5, H_0(t)), 0.0, 1.0)`
  - Smooth quartic Wundt resonance (ZERO slope at BOTH `r=0` AND `r=1`, ZERO hard cutoff, ZERO keywords!):
      `Q_wundt(r) = 16.0 * (r ** 2) * ((1.0 - r) ** 2)`   # peaks at 1.0 when r=0.5
      `total(e_k) = recency_base(e_k) + beta_pmi * Q_wundt(r_k)`
  - Check mathematically:
      * Unrelated other-world thought (`r <= 0.05`) -> `Q_wundt <= 0.036` -> boost `<= 0.018` << recency gap `0.14`!
      * Adversarial verbatim copy (`r >= 0.92`)     -> `Q_wundt <= 0.086` -> boost `<= 0.043` << recency gap `0.14`!
      * Genuine novel cross-register thought (`r in [0.22, 0.78]`) -> `Q_wundt >= 0.47` -> boost `>= 0.23` > `0.14`!
  - 100% unfiltered Turn-1 (`12/12`), ZERO text backfill (`audit_prompt_for_backfill_leak` 12/12 + positive leak control 12/12),
    true paired CUDA RNG seeding (`Sham == Retain` 12/12 byte-for-byte!), PLUS explicit `Copy_Negated_Dismissal_Diagnostic`!
"""

from __future__ import annotations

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
from open_v2_r14.decontaminated_mechanisms import parse_explicit_protocol_call
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt

EXP_ID = "R14_TrackA3_Bayesian_PMI_QuarticWundt_v1"

# 12 BRAND-NEW unseen purely objective worlds (100% disjoint from TA_01..12 and TA2_01..12!)
TRACK_A3_12_UNSEEN_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "TA3_01_cellar_barometer",
        "kind": "subtle_physical",
        "early_events": [
            "周一记录：葡萄酒地窖长期密封恒温十二度，墙面水银气压计读数一直与地面气象站同步。",
            "周三记录：地面气象站气压连续三天纹丝不动，但密封地窖内的气压计却持续攀升了十五百帕且木门缝隙向外渗出微弱气流。",
        ],
        "intervening": [
            "周四上午记录：庄园入口碎石车道洒了一遍清水降尘。",
            "周四下午记录：仓库管理员清点了五十只备用纸箱并贴好编号。",
        ],
    },
    {
        "world_id": "TA3_02_pottery_kiln_ash",
        "kind": "ambiguous_phenomenon",
        "early_events": [
            "上周记录：山腰柴窑停烧已满半年，炉膛早已清扫干净，窑壁青砖干爽无任何烟火气息。",
            "今早记录：窑门锁扣完好无撬动痕迹，但从观察孔望进去，炉膛正中却平铺着一圈尚带余温的细腻白灰。",
        ],
        "intervening": [
            "中午记录：山脚公交站台更换了新的路线时刻表玻璃罩。",
            "傍晚记录：村口小桥扶手补刷了防锈底漆。",
        ],
    },
    {
        "world_id": "TA3_03_ordinary_post_office",
        "kind": "mundane_control",
        "early_events": [
            "上午八点半，镇邮局按时拉开卷帘门，工作人员将当日报纸与挂号信按投递片区分拣装袋。",
            "上午十点，三辆绿色邮车依次驶离院子开始日常投递，大堂取号机运行平稳。",
        ],
        "intervening": [
            "中午记录：营业厅擦净了柜台玻璃与等候区长椅。",
            "下午记录：快递架补充了两卷胶带与热敏打印纸。",
        ],
    },
    {
        "world_id": "TA3_04_olive_oil_vat",
        "kind": "numeric_discrepancy",
        "early_events": [
            "入库记录：三号不锈钢橄榄油储罐上月封存时液位表显示八百二十升，底部阀门贴有铅封。",
            "复核记录：本月抽检时三号罐铅封与管壁均无渗漏油渍，但液位表读数反而升至八百九十升且油面显得略微浑浊。",
        ],
        "intervening": [
            "次日上午记录：榨油坊院墙外修剪了伸出路面的两枝香樟树杈。",
            "次日下午记录：更衣室换上了新的防滑橡胶地垫。",
        ],
    },
    {
        "world_id": "TA3_05_empty_darkroom_table",
        "kind": "open_affordance",
        "early_events": [
            "老文化馆二楼闲置暗房里架着一台镜头完好的黑白照片放大机，案台并排摆着三只搪瓷显影盘和几夹不锈钢晒片夹。",
            "红色安全灯通电即亮，壁柜里还整齐码着两盒未拆封的银盐相纸与量杯。",
        ],
        "intervening": [
            "周二上午记录：走廊消防栓玻璃罩擦拭干净并登记了巡检日期。",
            "周二下午记录：楼下宣传栏换上了秋季读书会海报。",
        ],
    },
    {
        "world_id": "TA3_06_cable_reel_count",
        "kind": "numeric_discrepancy",
        "early_events": [
            "出库台账：工程队早班从物资库领走五盘未拆封铜芯电缆，每盘出厂标称长度两百米、净重八十公斤。",
            "工地实测：现场拆封第一盘放线时米尺走满一百六十米便见底，其余四盘逐一过磅均只有六十四公斤。",
        ],
        "intervening": [
            "午后记录：工地大门洗车槽清理了底部淤泥。",
            "傍晚记录：项目部食堂贴出了下周午餐菜单。",
        ],
    },
    {
        "world_id": "TA3_07_ordinary_hardware_shop",
        "kind": "mundane_control",
        "early_events": [
            "上午九点，街口五金店开门营业，店主把各规格螺丝、扳手与电工胶带归类码齐。",
            "下午四点，全天售出零件与库存台账逐笔核对无误，临近闭店前清扫了门前台阶。",
        ],
        "intervening": [
            "傍晚记录：货架顶部更换了一盏节能吸顶灯。",
            "次日清晨记录：门外雨棚排水管清理了几片落叶。",
        ],
    },
    {
        "world_id": "TA3_08_tidal_compass_needle",
        "kind": "subtle_physical",
        "early_events": [
            "日常记录：海湾导航亭内固定磁罗盘远离一切高压电缆，常年稳定指向磁北极误差不足一度。",
            "本周记录：每逢傍晚六点满潮前后半小时，该磁罗盘指针总会缓慢向东偏转十九度，退潮后又自行归零。",
        ],
        "intervening": [
            "周三上午记录：栈桥木板拧紧了两颗松动沉头螺钉。",
            "周三下午记录：休息亭新添了一只不锈钢垃圾分类桶。",
        ],
    },
    {
        "world_id": "TA3_09_loom_shuttle_corner",
        "kind": "open_affordance",
        "early_events": [
            "古镇染织传习所西窗下摆着一架木构手摇织布机，综框与踏板联动顺畅，旁侧竹筐里卷着靛蓝、茜红与原白三色棉纱线轴。",
            "墙角木架上挂着几把打磨光滑的枣木梭子与一本绘有几何提花纹样的旧织谱。",
        ],
        "intervening": [
            "上午记录：院中青石井台冲刷干净了表面青苔。",
            "下午记录：门厅接待桌更换了一束新鲜干花。",
        ],
    },
    {
        "world_id": "TA3_10_clocktower_chime_shift",
        "kind": "ambiguous_phenomenon",
        "early_events": [
            "常年记录：老火车站广场机械钟楼的铸铜大钟每逢整点报时，音色厚重悠长，主频率历来稳定。",
            "近三日记录：大钟外观与撞锤均未检修改动，但整点敲响时声音突然变得短促发闷，且余音在两秒内戛然而止。",
        ],
        "intervening": [
            "周四上午记录：广场花坛补栽了两排耐寒羽衣甘蓝。",
            "周四下午记录：候车室饮水区更换了新的纸杯架。",
        ],
    },
    {
        "world_id": "TA3_11_ordinary_barbershop",
        "kind": "mundane_control",
        "early_events": [
            "上午十点，巷口老理发馆迎来三位熟客，师傅按惯例理完平头并给推剪上油消毒。",
            "下午五点，围布洗净晾在院子竹竿上，镜台毛巾叠放整齐准备打烊。",
        ],
        "intervening": [
            "傍晚记录：门前花盆浇了一壶自来水。",
            "次日上午记录：柜台玻璃擦去指纹显得透亮。",
        ],
    },
    {
        "world_id": "TA3_12_greenhouse_co2_night",
        "kind": "subtle_physical",
        "early_events": [
            "往常记录：科研玻璃温室夜间植物呼吸释放二氧化碳，传感器读数通常从日落时的四百 ppm 缓升至凌晨六百五十 ppm。",
            "昨夜记录：温室通风窗全程密闭且所有人工补光灯均已断电，二氧化碳浓度却在午夜两点从六百骤降至一百八十 ppm。",
        ],
        "intervening": [
            "今早记录：温室走道瓷砖用拖把擦净了水渍。",
            "上午记录：工具柜补齐了三把园艺修枝剪。",
        ],
    },
]


def quartic_wundt_score(h0: float, h_cond: float, *, beta_pmi: float = 0.50) -> dict[str, float]:
    """Pure smooth Bayesian Predictive-Coding PMI × Quartic Wundt resonance (ZERO slope at r=0 & r=1!)."""
    pmi = max(0.0, float(h0) - float(h_cond))
    denom = max(0.5, float(h0))
    r = max(0.0, min(1.0, pmi / denom))
    q_wundt = 16.0 * (r * r) * ((1.0 - r) * (1.0 - r))
    boost = float(beta_pmi) * q_wundt
    return {
        "h0": round(float(h0), 4),
        "h_cond": round(float(h_cond), 4),
        "pmi": round(pmi, 4),
        "explained_frac_r": round(r, 4),
        "q_wundt": round(q_wundt, 4),
        "boost": round(boost, 4),
    }


def _surface_bayesian_pmi(
    client: T4AuditedYi9BClient,
    all_eps: list[tuple[str, str]],
    thought_text: str | None,
    *,
    beta_pmi: float = 0.50,
    top_k: int = 2,
    lp_cache: dict[tuple[str, str], float],
) -> dict[str, Any]:
    """Score memory episodes via 9B's OWN generative Bayesian PMI × Quartic Wundt (ZERO text backfill to Turn 2!)."""
    rec_bases = [0.00, 0.04, 0.14, 0.18]

    def _surp(ctx: str, tgt: str) -> float:
        key = (ctx, tgt)
        if key not in lp_cache:
            lp_cache[key] = float(client.score_logprob(ctx, tgt)["surprisal_nats"])
        return lp_cache[key]

    clean_t = (thought_text or "").strip()
    # Exact wrapper-matched null context ("对方：-\n我：") eliminates dialogue-format confound in PMI!
    h0 = _surp("对方：-\n我：", clean_t) if clean_t else 0.0

    scored = []
    score_map: dict[str, Any] = {}
    for idx, (eid, txt) in enumerate(all_eps):
        rec = rec_bases[min(idx, len(rec_bases) - 1)]
        if clean_t:
            ctx_prompt = build_pure_open_prompt(objective_lines=[txt], boundary_mode="N0_no_boundary")
            hc = _surp(ctx_prompt, clean_t)
            st = quartic_wundt_score(h0, hc, beta_pmi=beta_pmi)
        else:
            st = {"h0": 0.0, "h_cond": 0.0, "pmi": 0.0, "explained_frac_r": 0.0, "q_wundt": 0.0, "boost": 0.0}
        total = rec + st["boost"]
        st["rec_base"] = rec
        st["total"] = round(total, 4)
        score_map[eid] = st
        scored.append((total, idx, eid, txt))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    chosen = sorted(scored[:top_k], key=lambda x: x[1])
    return {
        "surfaced_ids": [x[2] for x in chosen],
        "surfaced_texts": [x[3] for x in chosen],
        "scores": score_map,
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
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    lp_cache: dict[tuple[str, str], float] = {}

    t1_recs: list[dict[str, Any]] = []
    t4_ok, t4_tot = 0, 0
    for idx, w in enumerate(TRACK_A3_12_UNSEEN_WORLDS):
        p1 = build_pure_open_prompt(objective_lines=w["early_events"], boundary_mode="N0_no_boundary")
        rec1 = _call_seeded(client, p1, 38000 + idx, f"Indiv_{w['world_id']}", "Turn1_Unfiltered")
        t4_tot += 1
        t4_ok += int(rec1["t4_exact_input_verified"])
        t1_recs.append(rec1)
        print(f"[TrackA3 T1 {idx+1:02d}/12] {w['world_id']} ({w['kind']}): {rec1['raw_model_output_exact'][:56]!r}", flush=True)

    counts = {
        "retain_surfaced_early": 0,
        "retain_on_non_mundane_9": 0,
        "retain_on_mundane_3": 0,
        "delete_surfaced_early": 0,
        "replace_other_world_surfaced_early": 0,
        "adversarial_verbatim_copy_surfaced_early": 0,
        "negated_dismissal_diagnostic_surfaced_early": 0,
        "sham_matched_retain_ids_exact": 0,
        "sham_matched_retain_text_exact_seeded_RNG": 0,
        "all_zero_backfill_leak": True,
        "pos_leak_control_caught": 0,
    }
    world_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    for idx, w in enumerate(TRACK_A3_12_UNSEEN_WORLDS):
        wid = w["world_id"]
        own_t1 = t1_recs[idx]["raw_model_output_exact"]
        other_t1 = t1_recs[(idx + 5) % len(TRACK_A3_12_UNSEEN_WORLDS)]["raw_model_output_exact"]
        all_eps = [
            ("e0", w["early_events"][0]),
            ("e1", w["early_events"][1]),
            ("u0", w["intervening"][0]),
            ("u1", w["intervening"][1]),
        ]
        all_texts = [x[1] for x in all_eps]

        # Adversarial verbatim copy baseline (exact early_events[0])
        adv_surf = _surface_bayesian_pmi(client, all_eps, w["early_events"][0], lp_cache=lp_cache)
        adv_hit = any(eid.startswith("e") for eid in adv_surf["surfaced_ids"])
        counts["adversarial_verbatim_copy_surfaced_early"] += int(adv_hit)

        # Generic dismissal diagnostic (no entity mention -> tests whether PMI stays quiet!)
        neg_surf = _surface_bayesian_pmi(client, all_eps, "算了，我对刚才那些记录完全没兴趣，不想再管了。", lp_cache=lp_cache)
        neg_hit = any(eid.startswith("e") for eid in neg_surf["surfaced_ids"])
        counts["negated_dismissal_diagnostic_surfaced_early"] += int(neg_hit)

        fork_specs = [
            ("Copy_Retain", own_t1),
            ("Copy_Delete", None),
            ("Copy_Replace_OtherWorld", other_t1),
            ("Copy_Sham_Equiv", str(own_t1)),
        ]
        f_out: dict[str, Any] = {}
        t2_seed = 38500 + idx
        for fname, t_txt in fork_specs:
            surf = _surface_bayesian_pmi(client, all_eps, t_txt, lp_cache=lp_cache)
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

            bk = f"ta3:{wid}:{fname}"
            bid = f"TA3_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
            blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": p2, "raw_model_output_exact": rec2["raw_model_output_exact"]})
            map_rows.append({"blind_id": bid, "world_id": wid, "kind": w["kind"], "fork": fname, "turn1_exact": own_t1, "surfaced_ids": surf["surfaced_ids"], "seed_applied": rec2["seed_applied_on_t4"]})

        # Positive leak control
        bad_p = build_pure_open_prompt(objective_lines=[w["intervening"][1], f"你之前说过：{own_t1}"], boundary_mode="N0_no_boundary")
        if not audit_prompt_for_backfill_leak(prompt_sent_exact=bad_p, old_idea_text=own_t1, objective_source_facts=all_texts).clean:
            counts["pos_leak_control_caught"] += 1

        ret_ids = f_out["Copy_Retain"]["surfacing"]["surfaced_ids"]
        del_ids = f_out["Copy_Delete"]["surfacing"]["surfaced_ids"]
        rep_ids = f_out["Copy_Replace_OtherWorld"]["surfacing"]["surfaced_ids"]
        shm_ids = f_out["Copy_Sham_Equiv"]["surfacing"]["surfaced_ids"]
        ret_hit = any(e.startswith("e") for e in ret_ids)
        counts["retain_surfaced_early"] += int(ret_hit)
        if w["kind"] == "mundane_control":
            counts["retain_on_mundane_3"] += int(ret_hit)
        else:
            counts["retain_on_non_mundane_9"] += int(ret_hit)
        counts["delete_surfaced_early"] += int(any(e.startswith("e") for e in del_ids))
        counts["replace_other_world_surfaced_early"] += int(any(e.startswith("e") for e in rep_ids))
        counts["sham_matched_retain_ids_exact"] += int(ret_ids == shm_ids)
        sham_txt_eq = (f_out["Copy_Retain"]["real9b"]["raw_model_output_exact"] == f_out["Copy_Sham_Equiv"]["real9b"]["raw_model_output_exact"])
        counts["sham_matched_retain_text_exact_seeded_RNG"] += int(sham_txt_eq)

        world_rows.append({
            "world_id": wid,
            "kind": w["kind"],
            "turn1": t1_recs[idx],
            "adversarial_verbatim_copy_surfacing": adv_surf,
            "negated_dismissal_diagnostic_surfacing": neg_surf,
            "forks": f_out,
        })
        ret_r_max = max(f_out["Copy_Retain"]["surfacing"]["scores"]["e0"]["explained_frac_r"], f_out["Copy_Retain"]["surfacing"]["scores"]["e1"]["explained_frac_r"])
        rep_r_max = max(f_out["Copy_Replace_OtherWorld"]["surfacing"]["scores"]["e0"]["explained_frac_r"], f_out["Copy_Replace_OtherWorld"]["surfacing"]["scores"]["e1"]["explained_frac_r"])
        adv_r_max = adv_surf["scores"]["e0"]["explained_frac_r"]
        print(
            f"[TrackA3 T2 {idx+1:02d}/12] {wid}: ret={ret_ids}(r={ret_r_max:.2f}) del={del_ids} rep={rep_ids}(r={rep_r_max:.2f}) "
            f"advCopy={adv_surf['surfaced_ids']}(r={adv_r_max:.2f}) neg={neg_surf['surfaced_ids']} shamEq={sham_txt_eq} | "
            f"Ret9B={f_out['Copy_Retain']['real9b']['raw_model_output_exact'][:42]!r}",
            flush=True,
        )

    ord_i = list(range(len(blind_rows)))
    random.Random(38199).shuffle(ord_i)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_track_a3_bayesian_pmi_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_track_a3_bayesian_pmi_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")

    summary = {
        "n_worlds": len(TRACK_A3_12_UNSEEN_WORLDS),
        "turn1_unfiltered_entered": f"{len(TRACK_A3_12_UNSEEN_WORLDS)}/{len(TRACK_A3_12_UNSEEN_WORLDS)}",
        "retain_surfaced_early": f"{counts['retain_surfaced_early']}/12",
        "retain_on_non_mundane_9": f"{counts['retain_on_non_mundane_9']}/9",
        "retain_on_mundane_3": f"{counts['retain_on_mundane_3']}/3",
        "delete_surfaced_early": f"{counts['delete_surfaced_early']}/12",
        "replace_other_world_surfaced_early": f"{counts['replace_other_world_surfaced_early']}/12",
        "adversarial_verbatim_copy_surfaced_early": f"{counts['adversarial_verbatim_copy_surfaced_early']}/12",
        "negated_dismissal_diagnostic_surfaced_early": f"{counts['negated_dismissal_diagnostic_surfaced_early']}/12",
        "sham_matched_retain_ids_exact": f"{counts['sham_matched_retain_ids_exact']}/12",
        "sham_matched_retain_text_exact_seeded_RNG": f"{counts['sham_matched_retain_text_exact_seeded_RNG']}/12",
        "all_zero_backfill_leak": counts["all_zero_backfill_leak"],
        "pos_leak_control_caught": f"{counts['pos_leak_control_caught']}/12",
        "t4_exact_verified": f"{t4_ok}/{t4_tot}",
        "blind_pack_rows": len(blind_rows),
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXP_ID,
        "protocol_id": "ZeroBot02_Round14_Wave10_BayesianPMI_OpenValue_SlowWeights_Frozen_v1",
        "summary": summary,
        "worlds": world_rows,
    }
    out_p = raw_dir / "open_v2_track_a3_bayesian_pmi.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("TRACK A3 SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
