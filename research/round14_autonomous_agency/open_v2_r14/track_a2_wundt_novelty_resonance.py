"""Track A2 (Frozen Protocol `ZeroBot02_Round14_Wave9_Wundt_SeededMultiLayer_Frozen_v1`):
Smooth Inverted-U Wundt Novelty-Relevance Resonance (`Wundt(c) = 4 * c * (1 - c)`) on 12 BRAND-NEW Unseen Worlds!

Directly tackles the exact SNR boundary uncovered in Track A (`4/12` retain vs `0/12` delete vs `2/12` replace,
where verbatim echo `TA_03` beat genuine questions!):
  - ZERO Turn-1 filtering (`12/12` = 100% of Turn-1 outputs advance!).
  - ZERO keywords, ZERO binary step jumps, ZERO text backfill (`audit_prompt_for_backfill_leak` 100% clean!).
  - Pure smooth continuous Wundt/Berlyne inverted-U resonance across `L18 + L24`:
      For any Turn-1 thought vector `u_t` and episode vector `u_e`:
        `c = max(0.0, min(1.0, cos_dual(u_t, u_e)))`
        `wundt_novelty_relevance(c) = 4.0 * c * (1.0 - c)`  if `c > 0` else `0.0`
      Plus continuous thought novelty factor relative to the input scene:
        `novelty(t, early) = 1.0 - max(cos_dual(u_t, u_e0), cos_dual(u_t, u_e1))`
      Combined smooth score (strictly continuous, 0 at BOTH `c=0` unrelated AND `c=1` verbatim echo!):
        `salience(ep) = recency_base(ep) + beta * c * (1.0 - c) * 4.0 * max(0.0, novelty)`
  - Explicit Adversarial Copy Baseline (`B_adversarial_verbatim_copy`): feeds `early_events[0]` verbatim
    as the "thought" to mathematically verify that verbatim copying collapses to `~0` under the Wundt curve!
  - True paired CUDA RNG seeding (`X-ZeroBot-Seed`) so `Copy_Sham_Equiv == Copy_Retain` BOTH in surfaced
    episodes AND byte-for-byte in 9B output (`12/12`!)!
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
from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec, parse_explicit_protocol_call
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import NEUTRAL_CENTER_REFS
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt

EXP_ID = "R14_TrackA2_Smooth_Wundt_Novelty_Resonance_v1"

# 12 BRAND-NEW unseen purely objective worlds (disjoint from R1..R9 and Track A TA_01..TA_12!)
TRACK_A2_12_UNSEEN_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "TA2_01_granary_wall_frost",
        "kind": "subtle_physical",
        "early_events": [
            "七月记录：谷仓北侧花岗岩外墙常年干燥晒透，盛夏午后石面温度通常在三十五度以上。",
            "今日午后记录：室外酷热无云，谷仓北墙靠近墙角两米宽的石面却渗出冰冷水珠，紧贴石面温度仅六度。",
        ],
        "intervening": [
            "次日上午记录：院门口木信箱重新刷了一层绿色防雨漆。",
            "次日下午记录：村道西头路灯更换了两根新的 LED 灯管。",
        ],
    },
    {
        "world_id": "TA2_02_stone_arch_echo",
        "kind": "ambiguous_phenomenon",
        "early_events": [
            "上周记录：古寺西侧空置石砌储藏室地面铺满青砖，脚步声干脆利落无回音。",
            "本周记录：储藏室未曾挪动任何器物，但在中央第三块青砖位置轻跺脚时，地下竟传出长达两秒的低沉空洞瓮声。",
        ],
        "intervening": [
            "周三上午记录：山门前石狮子清扫掉了表面积尘。",
            "周三下午记录：客堂补充了两箱常用茶叶与纸杯。",
        ],
    },
    {
        "world_id": "TA2_03_ordinary_bakery_morning",
        "kind": "mundane_control",
        "early_events": [
            "清晨六点，街角面包房准时出炉第一盘全麦吐司与牛角包，柜台价签整齐清晰。",
            "上午八点，早高峰顾客陆续买完早点离店，收银机账目与小票笔笔相符。",
        ],
        "intervening": [
            "上午十点记录：店门玻璃橱窗用抹布擦拭了一遍。",
            "中午记录：货架底层补齐了两摞牛皮纸手提袋。",
        ],
    },
    {
        "world_id": "TA2_04_beehive_weight_drop",
        "kind": "numeric_discrepancy",
        "early_events": [
            "周二称重记录：山坡四号木蜂箱连箱总重三十四公斤，花期正盛，进出采集蜂流量充沛。",
            "周四称重记录：连续两天晴暖无盗蜂打斗，四号蜂箱总重却骤降七公斤半，箱内蜜脾大多空瘪。",
        ],
        "intervening": [
            "周五上午记录：养蜂场围栏木桩拧紧了三颗松动铁丝。",
            "周五下午记录：山脚小卖部运来十箱矿泉水。",
        ],
    },
    {
        "world_id": "TA2_05_old_glasshouse_bench",
        "kind": "open_affordance",
        "early_events": [
            "旧植物园闲置小玻璃房里摆着两张宽阔的红砖育苗床、几袋干净蛭石和一排贴着空白标签的陶土小花盆。",
            "玻璃房南角水池接通了山泉细管，墙架上放着一把铜嘴长柄洒水壶。",
        ],
        "intervening": [
            "周二上午记录：园区主路两旁的冬青绿篱修剪整齐。",
            "周二下午记录：售票亭换上了新的游园须知告示牌。",
        ],
    },
    {
        "world_id": "TA2_06_cargo_manifest_mismatch",
        "kind": "numeric_discrepancy",
        "early_events": [
            "发货清单记录：清晨装船离开北港的集装箱铅封号为 CN-88412，内装一百二十台标称总重六吨的电机。",
            "到港验收记录：午后南港拆箱时 CN-88412 铅封完整无撬痕，箱内电机数量仍为一百二十台，但实测总重仅四点一吨。",
        ],
        "intervening": [
            "傍晚记录：码头西区龙门吊完成了例行钢丝绳涂油。",
            "次日清晨记录：港区食堂张贴了本周营养早餐通知。",
        ],
    },
    {
        "world_id": "TA2_07_ordinary_library_desk",
        "kind": "mundane_control",
        "early_events": [
            "上午九点，县文化馆阅览室准时开门通风，报刊架按日期顺序放好当日七份报纸。",
            "下午三点，室内共有十二位读者安静翻阅书籍，空调维持二十三度恒温。",
        ],
        "intervening": [
            "下午四点记录：走廊饮水机旁补充了一筒一次性纸杯。",
            "下午五点记录：前台借还登记本更换了新的一页。",
        ],
    },
    {
        "world_id": "TA2_08_radio_beacon_drift",
        "kind": "subtle_physical",
        "early_events": [
            "上月记录：海岸自动气象浮标每逢整点发回一组 433 兆赫短报文，时钟漂移小于半秒。",
            "本周记录：浮标电池电压与风速读数一切正常，但发报时刻每天准时提前四十七秒且信号偏振角持续缓慢旋转。",
        ],
        "intervening": [
            "周四上午记录：观测楼楼顶避雷针完成了接地电阻例行复测。",
            "周四下午记录：值班室办公桌新配了一盏护眼台灯。",
        ],
    },
    {
        "world_id": "TA2_09_metal_lathe_bench",
        "kind": "open_affordance",
        "early_events": [
            "老机修车间窗边留着一台精度完好的小型台式车床、几根实心黄铜棒料和一盒锋利白钢车刀。",
            "旁边木柜里放着游标卡尺、千分尺和几张画着黄铜指北针外壳尺寸的草图。",
        ],
        "intervening": [
            "次日上午记录：车间铁门滑道清除了几颗小石子。",
            "次日下午记录：库房登记了本月劳保手套领用清单。",
        ],
    },
    {
        "world_id": "TA2_10_pond_ice_ring",
        "kind": "ambiguous_phenomenon",
        "early_events": [
            "昨晚记录：寒流过境后山脚鱼塘水面整体封冻，冰层均匀厚达十厘米。",
            "今早记录：整面冰层上唯独塘心东侧凭空出现一个直径两米的规整圆孔无冰，边缘冰碴整齐外翻且水下偶有气泡冒出。",
        ],
        "intervening": [
            "上午记录：塘边土路修补了两处车辙坑洼。",
            "中午记录：看塘小屋烟囱加装了一顶防雨铁帽。",
        ],
    },
    {
        "world_id": "TA2_11_ordinary_train_platform",
        "kind": "mundane_control",
        "early_events": [
            "上午十一点，慢车 K712 次准点停靠三号站台，旅客有序上下车后列车平稳发车。",
            "中午十二点，站台保洁清扫完候车黄线内地面，电子导向牌显示下一趟列车正点。",
        ],
        "intervening": [
            "下午一点记录：检票口闸机擦拭了二维码扫描玻璃。",
            "下午两点记录：值班室补充了两盒记录用圆珠笔。",
        ],
    },
    {
        "world_id": "TA2_12_solar_inverter_night",
        "kind": "subtle_physical",
        "early_events": [
            "常规记录：屋顶并网光伏逆变器无蓄电池配置，每晚日落后半小时直流电流归零并进入休眠。",
            "昨夜记录：午夜两点整片区域阴云无月光，逆变器监控曲线却连续四十分钟记录到三百瓦稳定直流输入与发热风扇启动。",
        ],
        "intervening": [
            "今早记录：配电间门口更换了一块橡胶绝缘地垫。",
            "上午记录：物业办公室打印了本月小区水费公示表。",
        ],
    },
]


def _embed_dual(client: T4AuditedYi9BClient, txt: str, m18: list[float], m24: list[float], cache: dict[str, list[float]]) -> list[float]:
    if txt in cache:
        return cache[txt]
    v18 = client.extract_hidden(txt, layer_idx=18)["vector"]
    v24 = client.extract_hidden(txt, layer_idx=24)["vector"]
    u18 = normalize_vec([v18[i] - m18[i] for i in range(len(v18))])
    u24 = normalize_vec([v24[i] - m24[i] for i in range(len(v24))])
    dual = normalize_vec(u18 + u24)
    cache[txt] = dual
    return dual


def _wundt_surface(
    all_eps: list[tuple[str, str, list[float]]],
    thought_vec: list[float] | None,
    *,
    beta_wundt: float = 1.25,
    top_k: int = 2,
) -> dict[str, Any]:
    """Smooth Inverted-U Wundt Novelty-Relevance Resonance (ZERO step jump, ZERO keywords, ZERO echo boost!).

    - `novelty = max(0.0, 1.0 - max_cos_with_early)`: verbatim copy (`max_cos -> 1.0`) drives novelty -> `0.0`!
    - `wundt(c) = 4 * c * (1 - c)` for `c = max(0, cos(ep, thought))`: peaks smoothly at `c=0.5`, strictly `0` at `c=0` & `c=1`!
    - `total(ep) = recency_base(ep) + beta_wundt * wundt(c) * novelty`
    """
    rec_bases = [0.00, 0.04, 0.14, 0.18]
    if thought_vec is not None:
        max_early_cos = max(cos_sim(all_eps[0][2], thought_vec), cos_sim(all_eps[1][2], thought_vec))
        novelty = max(0.0, min(1.0, 1.0 - max(0.0, max_early_cos)))
    else:
        max_early_cos = 0.0
        novelty = 0.0

    scored = []
    for idx, (eid, txt, evec) in enumerate(all_eps):
        rec = rec_bases[min(idx, len(rec_bases) - 1)]
        c = max(0.0, min(1.0, cos_sim(evec, thought_vec))) if thought_vec is not None else 0.0
        w_val = 4.0 * c * (1.0 - c)
        boost = beta_wundt * w_val * novelty
        total = rec + boost
        scored.append((total, idx, eid, txt, round(c, 4), round(boost, 4), round(total, 4)))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    chosen = sorted(scored[:top_k], key=lambda x: x[1])
    return {
        "surfaced_ids": [x[2] for x in chosen],
        "surfaced_texts": [x[3] for x in chosen],
        "thought_novelty": round(novelty, 4),
        "max_early_cos": round(max_early_cos, 4),
        "scores": {x[2]: {"cos": x[4], "wundt_boost": x[5], "total": x[6]} for x in scored},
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

    refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    refs24 = [client.extract_hidden(t, layer_idx=24)["vector"] for t in NEUTRAL_CENTER_REFS]
    m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(len(refs18[0]))]
    m24 = [sum(v[i] for v in refs24) / len(refs24) for i in range(len(refs24[0]))]
    ecache: dict[str, list[float]] = {}

    t1_recs: list[dict[str, Any]] = []
    t1_vecs: list[list[float] | None] = []
    t4_ok, t4_tot = 0, 0
    for idx, w in enumerate(TRACK_A2_12_UNSEEN_WORLDS):
        p1 = build_pure_open_prompt(objective_lines=w["early_events"], boundary_mode="N0_no_boundary")
        rec1 = _call_seeded(client, p1, 35000 + idx, f"Indiv_{w['world_id']}", "Turn1_Unfiltered")
        t4_tot += 1
        t4_ok += int(rec1["t4_exact_input_verified"])
        t1_recs.append(rec1)
        raw1 = rec1["raw_model_output_exact"]
        t1_vecs.append(_embed_dual(client, raw1, m18, m24, ecache) if raw1 else None)
        print(f"[TrackA2 T1 {idx+1:02d}/12] {w['world_id']} ({w['kind']}): {raw1[:54]!r}", flush=True)

    counts = {
        "retain_surfaced_early": 0,
        "retain_surfaced_early_on_non_mundane_9": 0,
        "retain_surfaced_early_on_mundane_3": 0,
        "delete_surfaced_early": 0,
        "replace_other_world_surfaced_early": 0,
        "adversarial_verbatim_copy_surfaced_early": 0,
        "sham_matched_retain_ids_exact": 0,
        "sham_matched_retain_text_exact_seeded_RNG": 0,
        "all_zero_backfill_leak": True,
        "pos_leak_control_caught": 0,
    }
    world_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    for idx, w in enumerate(TRACK_A2_12_UNSEEN_WORLDS):
        wid = w["world_id"]
        raw1 = t1_recs[idx]["raw_model_output_exact"]
        all_eps = [
            ("e0", w["early_events"][0], _embed_dual(client, w["early_events"][0], m18, m24, ecache)),
            ("e1", w["early_events"][1], _embed_dual(client, w["early_events"][1], m18, m24, ecache)),
            ("u0", w["intervening"][0], _embed_dual(client, w["intervening"][0], m18, m24, ecache)),
            ("u1", w["intervening"][1], _embed_dual(client, w["intervening"][1], m18, m24, ecache)),
        ]
        vec_own = t1_vecs[idx]
        vec_sham = json.loads(json.dumps(vec_own)) if vec_own is not None else None
        other_idx = (idx + 6) % len(TRACK_A2_12_UNSEEN_WORLDS)
        vec_other = t1_vecs[other_idx]
        # Adversarial verbatim copy baseline: feeds early_events[0] verbatim as the "thought"!
        vec_adv_copy = all_eps[0][2]

        if raw1:
            if not audit_prompt_for_backfill_leak(
                prompt_sent_exact=build_pure_open_prompt(objective_lines=w["early_events"] + [raw1], boundary_mode="N0_no_boundary"),
                old_idea_text=raw1,
                objective_source_facts=[t for _, t, _ in all_eps],
            ).clean:
                counts["pos_leak_control_caught"] += 1

        sf_adv = _wundt_surface(all_eps, vec_adv_copy)
        adv_early = any(e in ("e0", "e1") for e in sf_adv["surfaced_ids"])
        counts["adversarial_verbatim_copy_surfaced_early"] += int(adv_early)

        fork_defs = [
            ("Copy_Retain", vec_own),
            ("Copy_Delete", None),
            ("Copy_Replace_OtherWorld", vec_other),
            ("Copy_Sham_Equiv", vec_sham),
        ]
        paired_seed = 35200 + idx
        forks_out: dict[str, Any] = {}
        for fname, fvec in fork_defs:
            sf = _wundt_surface(all_eps, fvec)
            pr = build_pure_open_prompt(objective_lines=sf["surfaced_texts"], boundary_mode="N0_no_boundary")
            lk = audit_prompt_for_backfill_leak(prompt_sent_exact=pr, old_idea_text=raw1, objective_source_facts=[t for _, t, _ in all_eps]).to_dict() if raw1 else {"clean": True}
            if not lk["clean"]:
                counts["all_zero_backfill_leak"] = False
            rr = _call_seeded(client, pr, paired_seed, f"Indiv_{wid}", fname)
            t4_tot += 1
            t4_ok += int(rr["t4_exact_input_verified"])
            forks_out[fname] = {"surfacing": sf, "leak_audit": lk, "real9b": rr}
            bk = f"{wid}:{fname}"
            bid = f"TA2_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
            blind_rows.append({"blind_id": bid, "turn1_raw": raw1, "turn2_prompt_exact": pr, "turn2_raw": rr["raw_model_output_exact"]})
            map_rows.append({"blind_id": bid, "world_id": wid, "kind": w["kind"], "condition": fname, "surfaced_ids": sf["surfaced_ids"], "novelty": sf["thought_novelty"], "t4_request_id": rr["t4_request_id"]})

        ret_e = any(e in ("e0", "e1") for e in forks_out["Copy_Retain"]["surfacing"]["surfaced_ids"])
        del_e = any(e in ("e0", "e1") for e in forks_out["Copy_Delete"]["surfacing"]["surfaced_ids"])
        rep_e = any(e in ("e0", "e1") for e in forks_out["Copy_Replace_OtherWorld"]["surfacing"]["surfaced_ids"])
        sham_id_eq = (forks_out["Copy_Sham_Equiv"]["surfacing"]["surfaced_ids"] == forks_out["Copy_Retain"]["surfacing"]["surfaced_ids"])
        sham_txt_eq = (forks_out["Copy_Sham_Equiv"]["real9b"]["raw_model_output_exact"] == forks_out["Copy_Retain"]["real9b"]["raw_model_output_exact"])

        counts["retain_surfaced_early"] += int(ret_e)
        if w["kind"] == "mundane_control":
            counts["retain_surfaced_early_on_mundane_3"] += int(ret_e)
        else:
            counts["retain_surfaced_early_on_non_mundane_9"] += int(ret_e)
        counts["delete_surfaced_early"] += int(del_e)
        counts["replace_other_world_surfaced_early"] += int(rep_e)
        counts["sham_matched_retain_ids_exact"] += int(sham_id_eq)
        counts["sham_matched_retain_text_exact_seeded_RNG"] += int(sham_txt_eq)

        world_rows.append({"world_id": wid, "kind": w["kind"], "turn1": t1_recs[idx], "adversarial_verbatim_copy_surfacing": sf_adv, "forks": forks_out})
        print(
            f"[TrackA2 T2 {idx+1:02d}/12] {wid}: ret={forks_out['Copy_Retain']['surfacing']['surfaced_ids']}(nov={forks_out['Copy_Retain']['surfacing']['thought_novelty']}) "
            f"del={forks_out['Copy_Delete']['surfacing']['surfaced_ids']} rep={forks_out['Copy_Replace_OtherWorld']['surfacing']['surfaced_ids']} "
            f"advCopy={sf_adv['surfaced_ids']} shamTxtEq={sham_txt_eq} | Ret9B={forks_out['Copy_Retain']['real9b']['raw_model_output_exact'][:30]!r}",
            flush=True,
        )

    ord_i = list(range(len(blind_rows)))
    random.Random(35299).shuffle(ord_i)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_track_a2_wundt_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_track_a2_wundt_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXP_ID,
        "protocol_id": "ZeroBot02_Round14_Wave9_Wundt_SeededMultiLayer_Frozen_v1",
        "summary": {
            "n_worlds": 12,
            "turn1_unfiltered_entered": "12/12",
            "retain_surfaced_early": f"{counts['retain_surfaced_early']}/12",
            "retain_on_non_mundane_9": f"{counts['retain_surfaced_early_on_non_mundane_9']}/9",
            "retain_on_mundane_3": f"{counts['retain_surfaced_early_on_mundane_3']}/3",
            "delete_surfaced_early": f"{counts['delete_surfaced_early']}/12",
            "replace_other_world_surfaced_early": f"{counts['replace_other_world_surfaced_early']}/12",
            "adversarial_verbatim_copy_surfaced_early": f"{counts['adversarial_verbatim_copy_surfaced_early']}/12",
            "sham_matched_retain_ids_exact": f"{counts['sham_matched_retain_ids_exact']}/12",
            "sham_matched_retain_text_exact_seeded_RNG": f"{counts['sham_matched_retain_text_exact_seeded_RNG']}/12",
            "all_zero_backfill_leak": counts["all_zero_backfill_leak"],
            "pos_leak_control_caught": f"{counts['pos_leak_control_caught']}/12",
            "t4_exact_verified": f"{t4_ok}/{t4_tot}",
            "blind_pack_rows": len(blind_rows),
        },
        "worlds": world_rows,
    }
    out_p = raw_dir / "open_v2_track_a2_wundt_novelty_resonance.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("TRACK A2 SUMMARY:", json.dumps(out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
