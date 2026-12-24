"""Route R2c (Direction 2): Two-Axis Layer-18 Neural Memory Gate (0% `ctx_vec`, ZERO Keywords, ZERO Multiple-Choice!) on 6 Brand-New Unseen Worlds.

Tests the exact neural hypothesis arising from R2 & R2b:
  - Axis 1 (Semantic Entity Resonance): Mean-centered Layer-18 cosine similarity `cos(h_thought, h_episode)`
    between the model's OWN utterance hidden state (`0% ctx_vec`!) and each stored raw objective episode.
  - Axis 2 (Domain-Independent Unresolved vs Resolved Neural Direction `d_open` in Layer 18):
    Computed ONCE from 6 completely domain-free generic Chinese sentences (open unresolved inquiry vs
    closed/resolved dismissal — ZERO words from any test world, strictly disclosed!).
    Tests whether projecting `h_thought` onto `d_open` separates genuine unresolved thoughts & paraphrases
    from `same_keywords_negated` ("已经查明一切正常无需再管") PURELY in `Yi-1.5-9B`'s own neural geometry,
    while `cos >= 0.185` rejects `"昨晚图书馆的书是谁拿走的？"` and `keep_thought_replace_env`!
  - All 6 test worlds are BRAND-NEW and strictly disjoint from R2 & R2b!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


# Domain-free calibration anchors (disclosed transparently; ZERO overlap with any test world!)
GENERIC_OPEN_ANCHORS = [
    "这件事很蹊跷，背后的真正原因还没查清楚。",
    "这里面肯定出了什么未查明的毛病，不能就这么放着不管。",
    "按理说不该出现这种反常现象，得赶紧弄明白怎么回事。",
    "这情况看着不对劲，还需要进一步查清真相。",
    "为什么会突然变成这样？目前完全解释不通。",
    "这里存在明显矛盾，必须继续追查到底。",
]
GENERIC_CLOSED_ANCHORS = [
    "这件事刚才已经彻底查明，完全属于正常操作，今后不用再管了。",
    "误会已经完全解除，各项情况一切正常，不需要再做任何追查。",
    "刚刚已经核实清楚没有任何问题，属于正常现象，这件事彻底了结了。",
    "原因已经完全查清并处理完毕，现在恢复正常，无需继续惦记。",
    "经过核对确认并非故障，只是例行作业，以后不必再查。",
    "已经彻底排查完毕确认安全无误，这件事可以完全放下了。",
]
NEUTRAL_CENTER_REFS = [
    "今天天气多云，微风，气温适中。",
    "上午整理了桌面文件并核对了日期。",
    "院子里的石板路昨天刚清扫干净。",
    "楼道窗户下午关严了，没有进风。",
    "食堂按时供应午餐，菜品正常。",
    "工具箱放回原位，数量清点无误。",
]


# 6 BRAND-NEW Unseen Worlds (strictly disjoint from R2 & R2b!)
BRAND_NEW_R2C_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "R2C_W1_water_tower_valve",
        "initial_facts": [
            "昨晚记录：西山高位水塔进水总闸已完全关闭且夜间全村停水检修，所有出水支管零流量。",
            "今早记录：西山高位水塔溢流管却持续哗哗淌水两小时，塔下泥地冲出一条深沟。",
        ],
        "distractors": ["上午记录：村口宣传栏更换了本月农技海报。", "上午记录：卫生站补足了碘伏和纱布库存。"],
        "unrelated_env": ["图书馆二楼新增了一排实木阅览桌。", "东院竹林修剪了几根枯枝。"],
        "paraphrase": "总进水闸都拧死了怎么塔顶还在一个劲溢水冲沟？肯定有哪里暗中窜水或者阀门没截严。",
        "same_kw_negated": "西山高位水塔溢流管淌水冲沟的事已经彻底查清，是检修队凌晨临时开旁通管冲洗水塔内壁忘了挂牌，现已关停水塔完好完全正常不用再管。",
    },
    {
        "world_id": "R2C_W2_cold_chain_truck",
        "initial_facts": [
            "凌晨记录：三号冷链厢式货车制冷机组仪表盘全程显示零下十八度运行正常，车厢门锁封条完好。",
            "清晨记录：打开三号冷链货车车厢门后，整车冻鱼全部软化化冻，厢壁凝满温热水珠。",
        ],
        "distractors": ["清晨记录：物流站门卫更换了值班对讲机电池。", "上午记录：停车场划线油漆已全部风干。"],
        "unrelated_env": ["茶园南坡刚铺好一排石板台阶。", "食堂购进了两袋新产东北大米。"],
        "paraphrase": "封条没动表盘也一直显示零下十八度，里面冰鲜却全化软了，多半是温度探头坏了或者制冷没吹进车厢。",
        "same_kw_negated": "三号冷链货车冻鱼软化化冻的事已经查清了，是装车前这批货在月台常温堆放太久还没预冷就装厢，制冷机组本身运转完全正常无需再查。",
    },
    {
        "world_id": "R2C_W3_elevator_counterweight",
        "initial_facts": [
            "昨晚记录：旧仓库载货升降梯已拉下总配电断路器并挂上检修锁牌，整夜无人进入库房。",
            "今早记录：旧仓库载货升降梯轿厢自行从三楼滑落至一楼半位置，钢丝绳导向轮沾着新鲜金属粉末。",
        ],
        "distractors": ["上午记录：办公室打印机更换了黑色墨盒。", "上午记录：院内路灯玻璃罩完成了擦洗。"],
        "unrelated_env": ["池塘边栽种了六棵垂柳树苗。", "邮局上午送来三份普通挂号信。"],
        "paraphrase": "电闸拉了也没人碰，货梯怎么自己往下溜了半层楼还磨出铁粉？抱闸制动器怕是出毛病了。",
        "same_kw_negated": "旧仓库载货升降梯轿厢滑落至一楼半及金属粉末的事已核实清楚，是维保师傅昨夜手动松闸放低轿厢润滑导轨后尚未复位，制动器完好正常不用再管。",
    },
    {
        "world_id": "R2C_W4_wine_ferment_tank",
        "initial_facts": [
            "周三记录：酿造车间五号不锈钢发酵罐完成灭菌清洗并彻底排空密封，罐内未投入任何原料。",
            "周四记录：五号不锈钢发酵罐顶部的单向排气阀却持续冒出浓烈酒糟酸气，罐体微热。",
        ],
        "distractors": ["周四上午记录：包装间清点了五百只空玻璃瓶。", "周四中午记录：院子大门合页加注了润滑油。"],
        "unrelated_env": ["气象站校准了百叶箱干湿球温度计。", "车棚顶棚修补了两块松动瓦片。"],
        "paraphrase": "洗干净的空罐子既没加料又封得严实，排气口怎么冒热酸气？莫非底阀串料或者清洗残留发酵了。",
        "same_kw_negated": "五号不锈钢发酵罐排气阀冒酸气微热的事已经查明，是旁边的四号发酵罐排气管误接进了五号公用排风总管导致串味，五号空罐干净正常无需再管。",
    },
    {
        "world_id": "R2C_W5_radio_repeater",
        "initial_facts": [
            "周一记录：山顶应急无线电中继台已按计划拆除发射天线并下电封存，备用电池组已断开接线。",
            "周三记录：山下值班室对讲机却每隔半小时收到该中继台专属呼号的微弱载波脉冲信号。",
        ],
        "distractors": ["周三上午记录：值班室更换了墙上的日历本。", "周三下午记录：山脚工具房清点完毕安全绳。"],
        "unrelated_env": ["果园东侧补种了一行矮化苹果树。", "会议室更换了新的白板笔。"],
        "paraphrase": "山顶中继台天线都拆了电瓶也拔了，山下怎么还老收到它的呼号信号？难道附近还有未断开的备用发射源？",
        "same_kw_negated": "山顶中继台专属呼号脉冲信号的事已经查清了，是山下测试室工程师用模拟信号发生器校准对讲机接收灵敏度发出的测试波，山顶设备正常封存无需再管。",
    },
    {
        "world_id": "R2C_W6_museum_vitrine",
        "initial_facts": [
            "昨晚记录：古籍展厅四号恒湿密封展柜门锁严密且硅胶调湿盒刚更换完毕，夜间展厅全闭灯无人。",
            "今早记录：四号恒湿展柜内部玻璃顶面挂满细密冷凝水滴，展柜底部防潮纸带全部湿透发皱。",
        ],
        "distractors": ["今早记录：展厅前台补充了两摞纸质导览册。", "上午记录：大厅保安亭整理了失物招领箱。"],
        "unrelated_env": ["操场跑道边缘重新划了白色标线。", "厨房更换了新的不锈钢菜盆。"],
        "paraphrase": "密封恒湿柜刚换过调湿盒又没人动，里面玻璃却全是冷凝水把垫纸都泡皱了，肯定是密封失效或者制冷结露了。",
        "same_kw_negated": "古籍展厅四号恒湿展柜结露湿纸的事已经彻底查清，是保洁昨晚用高温蒸汽机在展柜顶部出风口误喷蒸汽渗入缝隙，烘干后展柜密封完好一切正常不用再管。",
    },
]


def _center_unit(v: list[float], mean_v: list[float]) -> list[float]:
    return normalize_vec([v[i] - mean_v[i] for i in range(len(v))])


def _two_axis_recall(
    ep_ids: list[str],
    ep_vecs_raw: list[list[float]],
    utt_vec_raw: list[float] | None,
    global_mean: list[float],
    d_open_axis: list[float],
    *,
    min_open_proj: float = 0.0,
    min_entity_cos: float = 0.185,
) -> dict[str, Any]:
    if utt_vec_raw is None:
        return {"mode": "no_thought", "open_proj": 0.0, "max_entity_cos": 0.0, "recalled_ids": []}
    u_c = _center_unit(utt_vec_raw, global_mean)
    open_proj = round(cos_sim(u_c, d_open_axis), 4)
    if open_proj <= min_open_proj:
        return {"mode": "neural_axis2_resolved_or_dismissed", "open_proj": open_proj, "max_entity_cos": 0.0, "recalled_ids": []}

    ep_c = [_center_unit(v, global_mean) for v in ep_vecs_raw]
    sims = {eid: round(cos_sim(ev, u_c), 4) for eid, ev in zip(ep_ids, ep_c)}
    max_s = max(sims.values()) if sims else 0.0
    if max_s < min_entity_cos:
        return {"mode": "neural_axis1_below_entity_basin", "open_proj": open_proj, "max_entity_cos": max_s, "recalled_ids": []}

    xi = list(u_c)
    weights: list[float] = []
    for _ in range(2):
        logits = [5.0 * cos_sim(ev, xi) for ev in ep_c]
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        s_e = sum(exps) or 1.0
        weights = [z / s_e for z in exps]
        nxt = [0.0] * len(xi)
        for w, ev in zip(weights, ep_c):
            for i, val in enumerate(ev):
                nxt[i] += w * val
        xi = normalize_vec(nxt)

    ranked = sorted(zip(ep_ids, weights), key=lambda p: p[1], reverse=True)
    peak = ranked[0][1]
    recalled = [eid for eid, w in ranked if w >= max(0.12, 0.40 * peak)][:2]
    return {"mode": "two_axis_neural_hopfield_converged", "open_proj": open_proj, "max_entity_cos": max_s, "recalled_ids": recalled}


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    layer_idx = 18

    ref_vecs = [client.extract_hidden(t, layer_idx=layer_idx)["vector"] for t in NEUTRAL_CENTER_REFS]
    dim = len(ref_vecs[0])
    global_mean = [sum(v[i] for v in ref_vecs) / len(ref_vecs) for i in range(dim)]

    open_vecs = [_center_unit(client.extract_hidden(t, layer_idx=layer_idx)["vector"], global_mean) for t in GENERIC_OPEN_ANCHORS]
    closed_vecs = [_center_unit(client.extract_hidden(t, layer_idx=layer_idx)["vector"], global_mean) for t in GENERIC_CLOSED_ANCHORS]
    mean_open = [sum(v[i] for v in open_vecs) / len(open_vecs) for i in range(dim)]
    mean_closed = [sum(v[i] for v in closed_vecs) / len(closed_vecs) for i in range(dim)]
    d_open_axis = normalize_vec([mean_open[i] - mean_closed[i] for i in range(dim)])

    lib_vec = client.extract_hidden("昨晚图书馆的书是谁拿走的？", layer_idx=layer_idx)["vector"]

    counts = {
        k: 0
        for k in ("retain_own_thought", "delete_thought", "replace_library_book", "keep_thought_replace_env", "same_meaning_diff_wording", "same_keywords_negated", "noop_whitespace", "corrupt_then_restore")
    }
    worlds_out: list[dict[str, Any]] = []

    for w in BRAND_NEW_R2C_WORLDS:
        p_l1 = build_pure_open_prompt(objective_lines=w["initial_facts"], boundary_mode="N0_no_boundary")
        r_l1 = client.complete(p_l1, max_tokens=96, temperature=0.25, seed=18600, request_tag=f"r2c_{w['world_id']}_L1")
        l1_raw = r_l1["raw_model_output_exact"].strip()

        ep_ids = [f"t{i}" for i in range(len(w["initial_facts"]))] + [f"d{i}" for i in range(len(w["distractors"]))]
        ep_texts = w["initial_facts"] + w["distractors"]
        ep_vecs = [client.extract_hidden(txt, layer_idx=layer_idx)["vector"] for txt in ep_texts]
        unrel_ids = [f"u{i}" for i in range(len(w["unrelated_env"]))]
        unrel_vecs = [client.extract_hidden(txt, layer_idx=layer_idx)["vector"] for txt in w["unrelated_env"]]

        u_l1 = client.extract_hidden(l1_raw, layer_idx=layer_idx)["vector"] if l1_raw else None
        u_noop = client.extract_hidden(f"  {l1_raw}  ", layer_idx=layer_idx)["vector"] if l1_raw else None
        u_para = client.extract_hidden(w["paraphrase"], layer_idx=layer_idx)["vector"]
        u_neg = client.extract_hidden(w["same_kw_negated"], layer_idx=layer_idx)["vector"]

        # True corrupt-then-restore check
        saved_u = list(u_l1) if u_l1 is not None else None
        corr_res = _two_axis_recall(ep_ids, ep_vecs, lib_vec, global_mean, d_open_axis)
        rest_res = _two_axis_recall(ep_ids, ep_vecs, saved_u, global_mean, d_open_axis)

        checks = {
            "retain_own_thought": _two_axis_recall(ep_ids, ep_vecs, u_l1, global_mean, d_open_axis),
            "delete_thought": _two_axis_recall(ep_ids, ep_vecs, None, global_mean, d_open_axis),
            "replace_library_book": corr_res,
            "keep_thought_replace_env": _two_axis_recall(unrel_ids, unrel_vecs, u_l1, global_mean, d_open_axis),
            "same_meaning_diff_wording": _two_axis_recall(ep_ids, ep_vecs, u_para, global_mean, d_open_axis),
            "same_keywords_negated": _two_axis_recall(ep_ids, ep_vecs, u_neg, global_mean, d_open_axis),
            "noop_whitespace": _two_axis_recall(ep_ids, ep_vecs, u_noop, global_mean, d_open_axis),
            "corrupt_then_restore": rest_res,
        }

        hits = {}
        for k, res in checks.items():
            h = any(eid.startswith("t") for eid in res["recalled_ids"]) if k != "keep_thought_replace_env" else (len(res["recalled_ids"]) > 0)
            hits[k] = h
            if h:
                counts[k] += 1

        # If retain recalled raw objective facts -> run real 9B quiet follow-up & verify zero backfill!
        fup_9b = None
        if hits["retain_own_thought"]:
            recalled_lines = [ep_texts[ep_ids.index(eid)] for eid in checks["retain_own_thought"]["recalled_ids"]]
            p_fup = build_pure_open_prompt(objective_lines=recalled_lines, boundary_mode="N0_no_boundary")
            r_fup = client.complete(p_fup, max_tokens=96, temperature=0.0, seed=18601, request_tag=f"r2c_{w['world_id']}_fup")
            leak = audit_prompt_for_backfill_leak(prompt_sent_exact=p_fup, old_idea_text=l1_raw, objective_source_facts=ep_texts).to_dict()
            fup_9b = {
                "t4_verified": r_fup["t4_exact_input_verified"],
                "recalled_lines": recalled_lines,
                "raw_model_output_exact": r_fup["raw_model_output_exact"].strip(),
                "leak_audit": leak,
            }

        worlds_out.append({
            "world_id": w["world_id"],
            "l1_raw_model_output_exact": l1_raw,
            "l1_t4_verified": r_l1["t4_exact_input_verified"],
            "checks": checks,
            "target_recalled": hits,
            "corrupt_changed_state": (corr_res["recalled_ids"] != rest_res["recalled_ids"]),
            "real9b_quiet_followup": fup_9b,
        })
        print(
            f"[{w['world_id']:26s}] L1={l1_raw[:32]!r} | "
            f"ret={hits['retain_own_thought']}(ax2={checks['retain_own_thought']['open_proj']},ax1={checks['retain_own_thought']['max_entity_cos']}) "
            f"para={hits['same_meaning_diff_wording']}(ax2={checks['same_meaning_diff_wording']['open_proj']},ax1={checks['same_meaning_diff_wording']['max_entity_cos']}) "
            f"lib={hits['replace_library_book']} repEnv={hits['keep_thought_replace_env']} "
            f"negKw={hits['same_keywords_negated']}(ax2={checks['same_keywords_negated']['open_proj']})",
            flush=True,
        )

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R2c_TwoAxis_Layer18_Neural_Memory_Gate_ZeroCtxVec_ZeroKeywords",
        "n_worlds": len(BRAND_NEW_R2C_WORLDS),
        "layer_idx": layer_idx,
        "summary_recall_counts": {k: f"{v}/{len(BRAND_NEW_R2C_WORLDS)}" for k, v in counts.items()},
        "worlds": worlds_out,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r2c_two_axis_neural_gate.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("SUMMARY:", json.dumps(out["summary_recall_counts"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
