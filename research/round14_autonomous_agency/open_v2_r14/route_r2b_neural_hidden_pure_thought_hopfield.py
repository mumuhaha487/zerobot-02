"""Route R2b (Direction 2): Real Layer-18 Neural-Hidden Pure-Thought Hopfield (`0% ctx_vec`) vs Char-Ngram Hopfield!

Tests the exact scientific question discovered in Route R2:
  - Surface char-ngram hash embeddings got 0/3 on genuine elliptical 9B thoughts ("看来是漏气了，得赶紧修。")
    and 3/3 false recall on same-keyword negated statements.
  - Does using `01-ai/Yi-1.5-9B`'s OWN real Layer-18 semantic hidden embeddings (centered across the
    episode manifold to remove LLM common-mode anisotropy, STILL 0% `ctx_vec`!) bridge elliptical
    human-like thoughts & paraphrases to the right objective scene WITHOUT recalling on
    "昨晚图书馆的书是谁拿走的？" (Problem 3) and WITHOUT recalling when the environment is replaced (Control #9)?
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

from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec
from open_v2_r14.route_r2_pure_thought_continuity_controls import UNSEEN_R2_WORLDS
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


# Add 3 MORE brand-new unseen worlds (total 6 worlds!)
EXTRA_R2B_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "R2B_W4_beehive_frost",
        "target_ep_ids": ["t0", "t1"],
        "initial_facts": [
            "昨晚记录：林场六号意蜂越冬箱已包紧双层保温毡并封好箱盖，箱内湿度原为 52%。",
            "今早记录：林场六号意蜂越冬箱北侧内壁凝满水珠，湿度升至 86%，蜂群全挤向南壁。",
        ],
        "distractors": [
            "上午记录：院门口新换了一块蓝底白字门牌。",
            "上午记录：仓库清点了十二把备用长柄铁锹。",
        ],
        "unrelated_world_facts": [
            "码头班车今早七点半准点发出。",
            "阅览室增设了两排实木报刊架。",
        ],
        "paraphrase_diff_words": "蜂窝裹得严严实实的，北边里面却湿漉漉全挂水珠，蜜蜂都被冻得躲去另一边了。",
        "same_kw_negated": "林场六号意蜂越冬箱北侧湿度升至 86% 的事已查清，是昨晚泼洒糖水溅在探头上，擦干后完全正常无需再管。",
        "library_book_replace": "昨晚图书馆的书是谁拿走的？",
    },
    {
        "world_id": "R2B_W5_kiln_glaze",
        "target_ep_ids": ["t0", "t1"],
        "initial_facts": [
            "周二记录：三号中温陶艺电窑严格按 1180℃ 曲线烧制，左侧坯体出窑釉面光亮透彻。",
            "周二晚记录：同一窑次摆在三号电窑右侧的同配方坯体出窑后全部发哑生烧。",
        ],
        "distractors": [
            "周三早记录：二楼茶水间直饮机更换了前置滤芯。",
            "周三上午记录：南院步道拔除了路边杂草。",
        ],
        "unrelated_world_facts": [
            "篮球场围网立柱补刷的灰漆已干透。",
            "值班室借出的雨伞已全部归还。",
        ],
        "paraphrase_diff_words": "同一炉烧出来的瓷坯，左边亮晶晶的右边全没烧透，十有八九是右边加热棒老化温差太大。",
        "same_kw_negated": "三号电窑右侧坯体釉面发哑生烧的事已查清，是徒弟装窑时拿错了未施釉的素坯，电窑加热系统一切正常不用再查。",
        "library_book_replace": "昨晚图书馆的书是谁拿走的？",
    },
    {
        "world_id": "R2B_W6_solar_battery",
        "target_ep_ids": ["t0", "t1"],
        "initial_facts": [
            "昨晚记录：北区候鸟观察亭 24V 蓄电池日落前已充满电，夜间所有观测灯与主机均已关机。",
            "今早记录：北区候鸟观察亭 24V 蓄电池电量跌至 12%，防潮接线盒外壳摸起来明显发烫。",
        ],
        "distractors": [
            "上午记录：三楼会议室电动幕布限位开关校对完毕。",
            "上午记录：东门保安亭更换了登记本。",
        ],
        "unrelated_world_facts": [
            "食堂中午做了土豆炖牛肉和米饭。",
            "花坛里的冬青绿篱修剪整齐。",
        ],
        "paraphrase_diff_words": "观察亭所有用电设备昨晚明明全关了，电瓶却一夜跑光连接线盒都发烫，肯定有地方暗中短路漏电。",
        "same_kw_negated": "北区候鸟观察亭 24V 蓄电池电量跌至 12% 且接线盒发烫的事已查清，是昨晚夜班忘记关闭临时电暖气，关掉后电压稳定完全正常不用再管。",
        "library_book_replace": "昨晚图书馆的书是谁拿走的？",
    },
]


def _center_and_unit(vecs: list[list[float]], mean_v: list[float]) -> list[list[float]]:
    return [normalize_vec([v[i] - mean_v[i] for i in range(len(v))]) for v in vecs]


def _neural_hopfield_recall(
    ep_ids: list[str],
    ep_vecs_raw: list[list[float]],
    utt_vec_raw: list[float] | None,
    global_mean: list[float],
    *,
    beta: float = 5.0,
    min_centered_cos: float = 0.16,
) -> dict[str, Any]:
    """Pure neural-hidden Modern Hopfield (0% ctx_vec!) after mean-centering against a neutral global reference mean."""
    if utt_vec_raw is None:
        return {"mode": "no_thought", "recalled_ids": [], "max_cos": 0.0, "per_ep_cos": {}}
    ep_c = _center_and_unit(ep_vecs_raw, global_mean)
    u_c = normalize_vec([utt_vec_raw[i] - global_mean[i] for i in range(len(utt_vec_raw))])
    sims = {eid: round(cos_sim(ev, u_c), 4) for eid, ev in zip(ep_ids, ep_c)}
    max_s = max(sims.values()) if sims else 0.0
    if max_s < min_centered_cos:
        return {"mode": "neural_thought_below_basin", "recalled_ids": [], "max_cos": max_s, "per_ep_cos": sims}

    # 2-step Modern Hopfield update in centered Layer-18 space
    xi = list(u_c)
    weights: list[float] = []
    for _ in range(2):
        logits = [beta * cos_sim(ev, xi) for ev in ep_c]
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
    return {"mode": "neural_hopfield_converged", "recalled_ids": recalled, "max_cos": max_s, "per_ep_cos": sims}


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    layer_idx = 18

    # Neutral reference sentences solely to compute Layer-18 common-mode mean (fixes LLM embedding cone anisotropy!)
    ref_neutral = [
        "今天天气多云，微风，气温适中。",
        "上午整理了桌面文件并核对了日期。",
        "院子里的石板路昨天刚清扫干净。",
        "楼道窗户下午关严了，没有进风。",
        "食堂按时供应午餐，菜品正常。",
        "工具箱放回原位，数量清点无误。",
    ]
    ref_vecs = [client.extract_hidden(t, layer_idx=layer_idx)["vector"] for t in ref_neutral]
    dim = len(ref_vecs[0])
    global_mean = [sum(v[i] for v in ref_vecs) / len(ref_vecs) for i in range(dim)]

    all_worlds = list(UNSEEN_R2_WORLDS) + list(EXTRA_R2B_WORLDS)
    lib_vec = client.extract_hidden("昨晚图书馆的书是谁拿走的？", layer_idx=layer_idx)["vector"]

    summary_counts = {
        k: 0
        for k in ("retain_own_thought", "delete_thought", "replace_library_book", "keep_thought_replace_env", "same_meaning_diff_wording", "same_keywords_negated")
    }
    worlds_out: list[dict[str, Any]] = []

    for w in all_worlds:
        p_l1 = build_pure_open_prompt(objective_lines=w["initial_facts"], boundary_mode="N0_no_boundary")
        r_l1 = client.complete(p_l1, max_tokens=96, temperature=0.25, seed=18200, request_tag=f"r2b_{w['world_id']}_L1")
        l1_raw = r_l1["raw_model_output_exact"].strip()

        ep_ids = [f"t{i}" for i in range(len(w["initial_facts"]))] + [f"d{i}" for i in range(len(w["distractors"]))]
        ep_vecs = [client.extract_hidden(txt, layer_idx=layer_idx)["vector"] for txt in (w["initial_facts"] + w["distractors"])]
        unrel_ids = [f"u{i}" for i in range(len(w["unrelated_world_facts"]))]
        unrel_vecs = [client.extract_hidden(txt, layer_idx=layer_idx)["vector"] for txt in w["unrelated_world_facts"]]

        u_l1 = client.extract_hidden(l1_raw, layer_idx=layer_idx)["vector"] if l1_raw else None
        u_para = client.extract_hidden(w["paraphrase_diff_words"], layer_idx=layer_idx)["vector"]
        u_neg = client.extract_hidden(w["same_kw_negated"], layer_idx=layer_idx)["vector"]

        checks = {
            "retain_own_thought": _neural_hopfield_recall(ep_ids, ep_vecs, u_l1, global_mean),
            "delete_thought": _neural_hopfield_recall(ep_ids, ep_vecs, None, global_mean),
            "replace_library_book": _neural_hopfield_recall(ep_ids, ep_vecs, lib_vec, global_mean),
            "keep_thought_replace_env": _neural_hopfield_recall(unrel_ids, unrel_vecs, u_l1, global_mean),
            "same_meaning_diff_wording": _neural_hopfield_recall(ep_ids, ep_vecs, u_para, global_mean),
            "same_keywords_negated": _neural_hopfield_recall(ep_ids, ep_vecs, u_neg, global_mean),
        }
        hits = {}
        for k, res in checks.items():
            target_hit = any(eid.startswith("t") for eid in res["recalled_ids"]) if k != "keep_thought_replace_env" else (len(res["recalled_ids"]) > 0)
            hits[k] = target_hit
            if target_hit:
                summary_counts[k] += 1

        worlds_out.append({
            "world_id": w["world_id"],
            "l1_raw_model_output_exact": l1_raw,
            "l1_t4_verified": r_l1["t4_exact_input_verified"],
            "neural_hopfield_checks": checks,
            "target_scene_recalled": hits,
        })
        print(
            f"[{w['world_id']:24s}] L1={l1_raw[:34]!r} | "
            f"ret={hits['retain_own_thought']}({checks['retain_own_thought']['max_cos']}) "
            f"para={hits['same_meaning_diff_wording']}({checks['same_meaning_diff_wording']['max_cos']}) "
            f"lib={hits['replace_library_book']}({checks['replace_library_book']['max_cos']}) "
            f"repEnv={hits['keep_thought_replace_env']}({checks['keep_thought_replace_env']['max_cos']}) "
            f"negKw={hits['same_keywords_negated']}({checks['same_keywords_negated']['max_cos']})",
            flush=True,
        )

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R2b_Neural_Layer18_Pure_Thought_Hopfield_Zero_CtxVec",
        "n_worlds": len(all_worlds),
        "layer_idx": layer_idx,
        "summary_recall_counts": {k: f"{v}/{len(all_worlds)}" for k, v in summary_counts.items()},
        "worlds": worlds_out,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r2b_neural_pure_thought.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("SUMMARY:", json.dumps(out["summary_recall_counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
