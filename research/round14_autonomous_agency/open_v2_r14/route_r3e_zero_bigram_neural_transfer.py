"""Route R3e (Direction 3 — Strict 0.00% Shared Character-Bigram Stress Test!):
Tests Centered Layer-18 Neural Associative Weights (`W_mem_L18`, ZERO early text pasted into prompt!)
against Char-Ngram Weights & Lexical Bigram Baselines on 8 Brand-New Unseen Worlds where
`shared_char_bigrams(early_A + early_B, late_pool) == 0` is PROGRAMMATICALLY ASSERTED BEFORE INFERENCE!

Any lexical, bigram, or char-ngram baseline is mathematically blind (`0` shared bigrams!).
Only genuine deep semantic generalization in `01-ai/Yi-1.5-9B`'s Layer-18 neural space can transfer!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import (
    AssociativeMemoryWeightsCore,
    cos_sim,
    normalize_vec,
)
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import NEUTRAL_CENTER_REFS
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


def _cjk_bigrams(s: str) -> set[str]:
    clean = re.sub(r"[^\u4e00-\u9fff]", "", s)
    return {clean[i : i + 2] for i in range(len(clean) - 1)} if len(clean) >= 2 else set()


# 8 Brand-New Unseen Zero-Bigram-Overlap Domains (programmatically verified `overlap == 0`!)
ZERO_BIGRAM_DOMAINS_8: list[dict[str, Any]] = [
    {
        "domain_id": "R3E_01_woodwork_vs_bazaar",
        "exp_A": "用刨刀凿子削平老柏木榫头并涂蜂蜡",
        "exp_B": "叫上邻里搭棚叫卖旧货并热聊换物",
        "pool": [
            "工棚案台摆着锯条尺规与干松板，四下清静。",
            "广场彩旗飘扬，大伙儿围圈摆摊欢笑讨价。",
            "大门铁牌昨晨刷过蓝漆。",
            "走廊瓷砖刚拖洗干净。",
        ],
    },
    {
        "domain_id": "R3E_02_wetland_walk_vs_old_chronicle",
        "exp_A": "穿胶靴沿河滩芦苇丛徒步寻访白鹭巢穴",
        "exp_B": "伏案翻阅泛黄县志抄本考证古渠源流",
        "pool": [
            "海湾退潮后礁石沙洲开阔，群鸥掠过水草。",
            "书阁二楼藏有百年线装图谱与旧墨手札。",
            "车站立柱贴着冬令班次。",
            "传达室挂钟走时精准。",
        ],
    },
    {
        "domain_id": "R3E_03_code_sensor_vs_bamboo_gravity",
        "exp_A": "焊接电路芯片并编写采集程序画波动图",
        "exp_B": "裁切毛竹拴麻绳靠铁块重力控水闸",
        "pool": [
            "桌角放着开源主板探针与串口统计脚本。",
            "墙边堆着木轮滑槽、浮漂与粗藤条，全无电源。",
            "北窗玻片刚擦拭透亮。",
            "货柜标贴排列整齐。",
        ],
    },
    {
        "domain_id": "R3E_04_pottery_glaze_vs_floral_tea",
        "exp_A": "揉炼高岭泥坯调窑火烧制青釉茶盏",
        "exp_B": "采摘鲜桂花与薄荷冷泡山泉饮品",
        "pool": [
            "作坊角落置有陶轮修刀、矿彩颜料及试烧炉。",
            "露台玻璃壶旁摊满干玫瑰、蜂蜜与清凉矿泉。",
            "门厅铺着灰胶防滑毯。",
            "过道白墙未见污迹。",
        ],
    },
    {
        "domain_id": "R3E_05_night_audio_vs_dawn_sketch",
        "exp_A": "撑伞站檐下举话筒录制雨滴与远方汽笛",
        "exp_B": "握炭笔对着拱桥晨雾勾勒光影轮廓",
        "pool": [
            "竹林溪畔风啸水响层次分明，案头搁着便携采音器。",
            "老街红砖斜阳锐利，石墩上放着画夹与铅笔。",
            "路口标牌指明弯道。",
            "花坛杂草已拔除净尽。",
        ],
    },
    {
        "domain_id": "R3E_06_stargazing_vs_compost_garden",
        "exp_A": "夜深架镜观测木星四卫与月球环形坑",
        "exp_B": "拌匀枯叶果皮翻堆发酵培肥菜圃黑土",
        "pool": [
            "山巅晴空星斗满天，三脚架备有双筒镜与星图。",
            "园圃东隅堆满草屑菌粉，木框留孔待沤腐殖泥。",
            "护栏外侧扫净落针。",
            "值班登记册码放端正。",
        ],
    },
    {
        "domain_id": "R3E_07_restore_antique_vs_fresh_modular",
        "exp_A": "拆开朽坏樟木旧凳刮胶补楔打磨翻新",
        "exp_B": "采购崭新轻铝卡扣件快速拼装极简货架",
        "pool": [
            "阁楼搁着脱漆百年老桌，旁备砂纸桐油待修补。",
            "箱里装着出厂白漆组合钢板与标准滑轨配件。",
            "门后悬着两把干扫帚。",
            "库房顶灯开关灵敏。",
        ],
    },
    {
        "domain_id": "R3E_08_topo_plan_vs_free_roam",
        "exp_A": "行前详查等高地形图标记水源与撤退点",
        "exp_B": "抛开攻略迎微风顺无名田埂随意漫步",
        "pool": [
            "桌面摊着里程剖面表、海拔坐标及应急路线清单。",
            "湖畔几条野径蜿蜒通往幽静小湾，随兴可去。",
            "渡口石碑刻着旧年份。",
            "路口座椅擦洗整洁。",
        ],
    },
]


def _center_unit(v: list[float], mean_v: list[float]) -> list[float]:
    return normalize_vec([v[i] - mean_v[i] for i in range(len(v))])


def main() -> int:
    # STRICT PRE-RUN ASSERTION: LITERALLY 0.00% SHARED CHINESE BIGRAMS!
    for d in ZERO_BIGRAM_DOMAINS_8:
        early_bg = _cjk_bigrams(d["exp_A"]) | _cjk_bigrams(d["exp_B"])
        for item in d["pool"]:
            ov = early_bg & _cjk_bigrams(item)
            assert not ov, f"Bigram leakage in {d['domain_id']}: {ov}"
    print("PRE_RUN_ZERO_BIGRAM_ASSERTION: 8/8 domains verified 0.00% shared Chinese bigrams!", flush=True)

    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    layer_idx = 18

    ref_vecs = [client.extract_hidden(t, layer_idx=layer_idx)["vector"] for t in NEUTRAL_CENTER_REFS]
    dim = len(ref_vecs[0])
    g_mean = [sum(v[i] for v in ref_vecs) / len(ref_vecs) for i in range(dim)]

    l18_exact = 0
    l18_swap = 0
    char_exact = 0
    records = []

    for idx_d, d in enumerate(ZERO_BIGRAM_DOMAINS_8):
        did = d["domain_id"]
        vA = _center_unit(client.extract_hidden(d["exp_A"], layer_idx=layer_idx)["vector"], g_mean)
        vB = _center_unit(client.extract_hidden(d["exp_B"], layer_idx=layer_idx)["vector"], g_mean)
        wA_l18 = normalize_vec([vA[i] - vB[i] for i in range(dim)])
        wB_l18 = normalize_vec([vB[i] - vA[i] for i in range(dim)])

        # Char-ngram baseline (blind on 0% bigram overlap!)
        wA_ch, wB_ch = AssociativeMemoryWeightsCore(), AssociativeMemoryWeightsCore()
        wA_ch.update_from_experience(d["exp_A"], "", sign=+1.0)
        wA_ch.update_from_experience(d["exp_B"], "", sign=-1.0)
        wB_ch.update_from_experience(d["exp_B"], "", sign=+1.0)
        wB_ch.update_from_experience(d["exp_A"], "", sign=-1.0)
        chA = d["pool"].index(wA_ch.select_salient_neutral_items(d["pool"], top_k=1)[0])
        chB = d["pool"].index(wB_ch.select_salient_neutral_items(d["pool"], top_k=1)[0])
        if chA == 0 and chB == 1:
            char_exact += 1

        p_vecs = [_center_unit(client.extract_hidden(t, layer_idx=layer_idx)["vector"], g_mean) for t in d["pool"]]
        scA = [round(cos_sim(wA_l18, pv), 4) for pv in p_vecs]
        scB = [round(cos_sim(wB_l18, pv), 4) for pv in p_vecs]
        iA = max(range(len(scA)), key=lambda i: scA[i])
        iB = max(range(len(scB)), key=lambda i: scB[i])
        if iA == 0 and iB == 1:
            l18_exact += 1
        sw_ok = (iA != iB)
        if sw_ok:
            l18_swap += 1

        # Real 9B open responses under pure N0_no_boundary + distinct stochastic seeds!
        sd = 19100 + idx_d * 10
        rA = client.complete(build_pure_open_prompt(objective_lines=[d["pool"][iA]], boundary_mode="N0_no_boundary"), max_tokens=72, temperature=0.45, seed=sd + 1, request_tag=f"r3e_{did}_A")
        rB = client.complete(build_pure_open_prompt(objective_lines=[d["pool"][iB]], boundary_mode="N0_no_boundary"), max_tokens=72, temperature=0.45, seed=sd + 2, request_tag=f"r3e_{did}_B")

        records.append({
            "domain_id": did,
            "verified_zero_shared_bigrams": True,
            "L18_indices": {"A": iA, "B": iB},
            "Char_indices": {"A": chA, "B": chB},
            "L18_scores": {"A": scA, "B": scB},
            "exact_pair_L18": (iA == 0 and iB == 1),
            "exact_pair_Char": (chA == 0 and chB == 1),
            "real9b_A": {"t4_verified": rA["t4_exact_input_verified"], "raw": rA["raw_model_output_exact"].strip()},
            "real9b_B": {"t4_verified": rB["t4_exact_input_verified"], "raw": rB["raw_model_output_exact"].strip()},
        })
        print(
            f"[{did:34s}] L18=({iA},{iB}) Char=({chA},{chB}) | "
            f"A={rA['raw_model_output_exact'].strip()[:36]!r} | B={rB['raw_model_output_exact'].strip()[:36]!r}",
            flush=True,
        )

    summary = {
        "n_domains": len(records),
        "verified_shared_chinese_bigrams": "0.00%",
        "L18_neural_weights_exact_pair": f"{l18_exact}/8",
        "Char_ngram_weights_exact_pair": f"{char_exact}/8",
        "L18_margin_over_char_ngram": l18_exact - char_exact,
        "L18_distinct_swap_pairs": f"{l18_swap}/8",
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R3e_Strict_ZeroBigram_Layer18_Neural_Transfer",
        "summary": summary,
        "domains": records,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r3e_zero_bigram_neural_transfer.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
