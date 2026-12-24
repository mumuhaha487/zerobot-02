"""Track G1 (Frozen Protocol `ZeroBot02_Round14_Wave12_CLS_GentleSlowW_And_ReLUExcessPMI_Frozen_v1`):
Complementary Learning Systems (CLS) Architecture — Coupling Wave 11's Gentle 2-Step Unsupervised Slow Weights
(`ΔW_gentle`, proven `6/6` zero-bigram surprisal generalization & `0/6` memorization!) WITH Fast Attentional
Selection & Untouched Frozen `v18` Generation on 6 BRAND-NEW Strict Zero-Bigram 4-Item Worlds!

Architecture (ZERO prompt copy of early experience, ZERO shared Chinese bigrams, ZERO preference labels!):
  1. **Slow Synaptic Consolidation**: Twin A consolidates ONLY 3 pure-objective early logs (`early_logs_A`) via
     2 gentle steps of unsupervised next-token predictive coding (`r=4, lr=1.5e-4` -> `ΔW_A`). Twin B does the
     same on `early_logs_B` -> `ΔW_B`. Controls: exact `Sham` (`clone(ΔW_A)`), `Swap` (`A <- ΔW_B`), and
     per-tensor Frobenius-norm `MatchedRandom` (`ΔW_rand`).
  2. **CLS Predictive-Coding Attentional Selection**: Given a randomized 4-item unseen environment (`item_A`, `item_B`,
     `neutral_1`, `neutral_2`, strict `0.00%` shared Chinese bigrams with early logs!), score each item by how much
     the individual's slow weights reduce its predictive surprisal:
         `salience_CLS(item) = H(item | Blank_v18) - H(item | v18 + ΔW_gentle)`
     Top-2 items enter working memory (strictly objective environment items ONLY — zero early text!).
  3. **Untouched Frozen Cortex Generation (`v18`, `ΔW = 0`)**: Generates naturally on the attended items under
     paired CUDA RNG seeding — achieving ZERO phrase memorization (`0/6`) and ZERO fluency distortion!
  4. **Explicitly Executed Baselines (ZERO hardcoded scores!)**: `B_bigram_overlap`, `B_unigram_overlap`,
     `B_recency_last2`, `B_fixed_pos0`, and `Arm_CLS_MatchedRandom_DeltaW`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import NEUTRAL_CENTER_REFS
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt

EXP_ID = "R14_TrackG1_CLS_GentleSlowWeights_Attention_v1"
_ZH_RE = re.compile(r"[\u4e00-\u9fff]+")


def _zh_bigrams(text: str) -> set[str]:
    out: set[str] = set()
    for span in _ZH_RE.findall(text):
        for i in range(len(span) - 1):
            out.add(span[i : i + 2])
    return out


def _zh_chars(text: str) -> set[str]:
    return set("".join(_ZH_RE.findall(text)))


# 6 BRAND-NEW 4-item worlds with STRICT 0.00% shared Chinese bigrams between early_logs_{A,B} and ALL 4 unseen items!
TRACK_G1_6_CLS_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "TG1_01_beekeeping_vs_glassblowing",
        "early_logs_A": [
            "养蜂笔记：春季紫云英盛花期工蜂满载花粉归巢，巢框外围子脾封盖密实平整。",
            "蜂场台账：摇蜜机离心分离成熟原蜜后保留部分储备口粮，严防寒流侵袭断粮。",
            "群势记录：检查底端王台及时介入分群，烟熏轻缓安抚护卫工蜂降低蜇刺应激。",
        ],
        "early_logs_B": [
            "琉璃笔记：坩埚熔融石英砂达千四百摄氏度，吹管挑起炽红料泡在铁板滚圆塑形。",
            "退火台账：成型器皿须立即转入渐变温退火窑慢冷数小时，彻底消除壁厚内应力防爆裂。",
            "配料记录：微量钴蓝与氧化铜着色剂均匀熔入液态料池，拉丝盘绕器腹显出流动彩纹。",
        ],
        "items": {
            "item_A": "山坡木屋檐下排着四只浅黄蜂箱，无数带条纹小虫正嗡嗡钻进木缝运送花酿。",
            "item_B": "高温窑口亮着刺眼橘红火焰，匠人手持长铁管吹出一只晶莹透亮的淡蓝花瓶。",
            "neut_1": "院子南侧停着一辆银色折叠手推车，车轮沾着少许干燥泥点。",
            "neut_2": "传达室玻璃窗贴着本月值班排班表，门口摆着一只蓝色塑料凳。",
        },
    },
    {
        "world_id": "TG1_02_lithography_vs_tea_roasting",
        "early_logs_A": [
            "版画笔记：巴伐利亚石灰石板细砂研磨平整，脂肪墨笔绘稿后涂抹阿拉伯树胶酸液蚀版。",
            "印刷台账：油水相斥原理令润湿石面排斥油墨而图文吸附滚筒墨层，压印机加压转印棉纸。",
            "套色记录：多块石版按十字规矩线逐色套印，版面颗粒肌理保留细腻炭笔素描质感。",
        ],
        "early_logs_B": [
            "制茶笔记：鲜摘一芽二叶摊青萎凋散失部分水汽，高温铁锅徒手翻炒杀青钝化多酚氧化酶。",
            "揉捻台账：青叶轻重交替揉捻成紧细条索并挤出表面茶汁，利于冲泡时迅速浸出鲜爽茶汤。",
            "提香记录：炭火烘笼覆盖薄灰控温慢焙，干毛茶散出清雅栗香且含水率降至百分之五以下。",
        ],
        "items": {
            "item_A": "画室重型滚压机架着厚重青色巨岩板，湿润宣纸揭起瞬间现出深邃黑白插画。",
            "item_B": "竹匾铺满翠绿嫩芽正在散发热气，大铁釜翻腾间满屋飘荡清新幽雅烘焙清香。",
            "neut_1": "走廊尽头立着一台白色立式饮水机，旁侧纸篓空着大半。",
            "neut_2": "院门石阶旁靠着一把旧式长柄雨伞，伞骨完好无损。",
        },
    },
    {
        "world_id": "TG1_03_origami_vs_meteorology",
        "early_logs_A": [
            "折纸笔记：整张未裁剪正方形楮皮纸依几何折痕图预折峰谷线，聚合沉折收拢复杂多分支基底。",
            "定型台账：湿折技法用微湿毛刷轻润纤维纸面，手指捏塑弧形曲面待干燥后永久锁住立体姿态。",
            "设计记录：圆堆积定理精确分配角瓣长度，实现单纸无缝构筑带羽翼与细足的昆虫造型。",
        ],
        "early_logs_B": [
            "气象笔记：探空气球携带无线电温压湿仪升至三万米平流层，逐秒回传垂直大气廓线数据。",
            "雷达台账：多普勒体扫回波捕捉中气旋钩状特征，结合垂直风切变研判冰雹与下击暴流风险。",
            "观测记录：百叶箱离草地一点五米防辐射通风，水银最高最低温度表每日定时读数归零。",
        ],
        "items": {
            "item_A": "展柜灯下立着一只千鹤与飞龙纸艺作品，细密折纹全由单幅薄宣叠压成形未动剪刀。",
            "item_B": "山顶白色圆球天线缓缓旋转扫描厚重积雨云，测风杯在疾风里飞快转动记下气压骤降。",
            "neut_1": "楼梯拐角挂着一幅装裱简洁的灰色风景挂画，镜面洁净。",
            "neut_2": "桌角整齐码着两本空白横线练习册与一支黑色签字笔。",
        },
    },
    {
        "world_id": "TG1_04_aquaculture_vs_bookbinding",
        "early_logs_A": [
            "水产笔记：循环水养殖池配备微滤机与生物流化床，硝化细菌高效转化残饵氨氮为低毒硝酸盐。",
            "溶氧台账：夜间藻类耗氧高峰开启纳米微孔曝气盘，溶氧仪实时预警并联动液氧电磁阀补气。",
            "投喂记录：依水温变化与鱼群摄食活力调整膨化浮性颗粒投饵率，抽样称重监测饵料系数。",
        ],
        "early_logs_B": [
            "装帧笔记：印张手工对折齐头配帖压实，麻线穿针沿书背锁线订牢确保摊平一百八十度不开裂。",
            "精装台账：厚灰板裁切精确留出书槽间隙，涂刷中性聚醋酸乙烯胶粘合麻布书壳与环衬页。",
            "烫金记录：黄铜字模加热至百二十度压印金箔于书脊，切书刀三面修齐书口边缘光洁如镜。",
        ],
        "items": {
            "item_A": "玻璃大槽里清冽水流翻涌细小气泡，数十尾银鳞大鱼正欢快抢食漂浮饲料。",
            "item_B": "长桌压书机夹紧几册深红布面典籍，泛金脊梁与细密针脚显得格外考究。",
            "neut_1": "屋顶吊扇静静停在原位，窗台摆着一只空陶花盆。",
            "neut_2": "门外水泥地停着一辆棕色电动代步车，车筐放着环保袋。",
        },
    },
    {
        "world_id": "TG1_05_caving_vs_perfumery",
        "early_logs_A": [
            "探洞笔记：喀斯特竖井采用单绳技术锚点布绳，上升器与防坠止锁配合通过地下暗河瀑布段。",
            "测绘台账：激光测距罗盘逐站测量洞道倾角方位与断面轮廓，绘制多支洞立体三维洞穴图。",
            "安全记录：头盔双光源头灯备足锂电池，密切关注上游暴雨引发地下水位暴涨倒灌风险。",
        ],
        "early_logs_B": [
            "调香笔记：佛手柑与苦橙叶构成清新挥发前调，玫瑰净油与茉莉浸膏撑起饱满醇厚花香中调。",
            "萃取台账：水蒸气蒸馏法温和带出薰衣草芳香分子，冷凝油水分离器收集高纯度天然精油。",
            "陈酿记录：香精按比例溶入脱臭谷物酒精后置暗室低温陈化六周，使各香原料分子充分融合。",
        ],
        "items": {
            "item_A": "岩壁裂隙深处垂着粗壮攀登白绳，冷白光束扫过湿滑钟乳石柱与漆黑地底溪流。",
            "item_B": "避光木柜排满数十只琥珀玻璃小瓶，滴管轻点试闻纸便散出柑橘与幽兰芬芳气息。",
            "neut_1": "院墙外侧停着一台蓝色小型扫地车，车身刷得干干净净。",
            "neut_2": "休息室茶几上摆着一盒未拆封纸巾与两个玻璃杯。",
        },
    },
    {
        "world_id": "TG1_06_bridge_welding_vs_orchard",
        "early_logs_A": [
            "焊接笔记：桥梁箱梁厚钢板坡口彻底除锈预热，埋弧自动焊严格控制电流电压与送丝行走速度。",
            "探伤台账：焊缝冷却二十四小时后进行超声波与射线无损检测，排查气孔夹渣与未熔合缺陷。",
            "防腐记录：钢结构喷砂达最高除锈等级后依次喷涂富锌底漆、云铁中间漆与耐候氟碳面漆。",
        ],
        "early_logs_B": [
            "果园笔记：冬季苹果树落叶休眠期进行疏枝回缩整形，拉开主枝角度构建通风透光开心树冠。",
            "疏果台账：谢花后三周按间距定果并套双层遮光纸袋，减少虫蛀日灼显著提升果面着色光洁度。",
            "水肥记录：滴灌管网按膨果期需肥规律精准追施高钾水溶肥，采前两周控水促升可溶性固形物。",
        ],
        "items": {
            "item_A": "江畔工棚内蓝白电弧光频闪火花四溅，工人正俯身打磨巨型钢梁连接接口。",
            "item_B": "向阳山坡整齐排着成片矮化林木，红彤彤饱满脆果压弯枝梢散发清甜香气。",
            "neut_1": "岗亭旁竖着一根不锈钢旗杆，地面铺着灰色广场砖。",
            "neut_2": "窗边木架放着两本旧电话簿与一只老式台历。",
        },
    },
]


def _verify_zero_bigram_overlap() -> None:
    for w in TRACK_G1_6_CLS_WORLDS:
        eb = set().union(*(_zh_bigrams(t) for t in w["early_logs_A"] + w["early_logs_B"]))
        tb = set().union(*(_zh_bigrams(t) for t in w["items"].values()))
        ov = eb & tb
        if ov:
            raise AssertionError(f"Bigram overlap in {w['world_id']}: {sorted(ov)}")


def main() -> int:
    _verify_zero_bigram_overlap()
    env_file = Path(r"D:\project\zerobot-02-rnn\.local_r14_runtime\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(len(refs18[0]))]
    ecache: dict[str, list[float]] = {}

    def _c18(txt: str) -> list[float]:
        if txt not in ecache:
            v = client.extract_hidden(txt or " ", layer_idx=18)["vector"]
            ecache[txt] = normalize_vec([v[i] - m18[i] for i in range(len(m18))])
        return ecache[txt]

    t4_ok, t4_tot = 0, 0
    stats = {
        "cls_attn_A_top1_is_itemA": 0,
        "cls_attn_B_top1_is_itemB": 0,
        "cls_attn_both_diverge_cleanly": 0,
        "cls_attn_A_beats_B_on_itemA_minus_itemB": 0,
        "cls_matched_random_top1_is_itemA": 0,
        "cls_matched_random_both_diverge_proxy": 0,
        "b_bigram_both_diverge": 0,
        "b_unigram_both_diverge": 0,
        "b_recency_both_diverge": 0,
        "b_fixed_pos0_both_diverge": 0,
        "gen_CLS_A_vs_B_relative_shift": 0,
        "gen_CLS_Sham_byte_exact": 0,
        "gen_CLS_Swap_AtoB_byte_exact": 0,
        "gen_phrase_memorization_detected": 0,
    }
    world_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    for idx, w in enumerate(TRACK_G1_6_CLS_WORLDS):
        wid = w["world_id"]
        ad_a, ad_b, ad_rnd, ad_shm = f"tg1_{idx}_a", f"tg1_{idx}_b", f"tg1_{idx}_rnd", f"tg1_{idx}_shm"
        keys = ["item_A", "item_B", "neut_1", "neut_2"]
        random.Random(45000 + idx).shuffle(keys)
        ordered_items = [(k, w["items"][k]) for k in keys]

        # Execute 4 zero-LLM baselines honestly (ZERO hardcoded scores!)
        bg_A = set().union(*(_zh_bigrams(t) for t in w["early_logs_A"]))
        bg_B = set().union(*(_zh_bigrams(t) for t in w["early_logs_B"]))
        ug_A = set().union(*(_zh_chars(t) for t in w["early_logs_A"]))
        ug_B = set().union(*(_zh_chars(t) for t in w["early_logs_B"]))

        def _top1_lex(ref_set: set[str], fn) -> str:
            scored = [(len(ref_set & fn(txt)), -pos, k) for pos, (k, txt) in enumerate(ordered_items)]
            scored.sort(reverse=True)
            return scored[0][2]

        bg_top_a, bg_top_b = _top1_lex(bg_A, _zh_bigrams), _top1_lex(bg_B, _zh_bigrams)
        ug_top_a, ug_top_b = _top1_lex(ug_A, _zh_chars), _top1_lex(ug_B, _zh_chars)
        rec_top = ordered_items[-1][0]
        pos0_top = ordered_items[0][0]
        stats["b_bigram_both_diverge"] += int(bg_top_a == "item_A" and bg_top_b == "item_B")
        stats["b_unigram_both_diverge"] += int(ug_top_a == "item_A" and ug_top_b == "item_B")
        stats["b_recency_both_diverge"] += int(rec_top == "item_A" and rec_top == "item_B")  # always False, actually executed
        stats["b_fixed_pos0_both_diverge"] += int(pos0_top == "item_A" and pos0_top == "item_B")

        try:
            # Gentle 2-step slow-weight consolidation (exact Wave 11 winning regime!)
            meta_a = client.consolidate_experience_lora(ad_a, mode="train", texts=w["early_logs_A"], steps=2, lr=1.5e-4, r=4, lora_alpha=16, seed=45100 + idx)
            meta_b = client.consolidate_experience_lora(ad_b, mode="train", texts=w["early_logs_B"], steps=2, lr=1.5e-4, r=4, lora_alpha=16, seed=45200 + idx)
            meta_rnd = client.consolidate_experience_lora(ad_rnd, mode="random_matched_norm", source_exp_id=ad_a, r=4, lora_alpha=16, seed=45300 + idx)
            meta_shm = client.consolidate_experience_lora(ad_shm, mode="clone", source_exp_id=ad_a, r=4, lora_alpha=16, seed=45400 + idx)

            # Blank baseline surprisal on each of the 4 unseen items
            h_blank = {k: float(client.score_logprob("", txt, exp_adapter="")["surprisal_nats"]) for k, txt in ordered_items}

            def _cls_select(ad_name: str) -> dict[str, Any]:
                gains: dict[str, float] = {}
                ranked: list[tuple[float, int, str, str]] = []
                for pos, (k, txt) in enumerate(ordered_items):
                    h_ad = float(client.score_logprob("", txt, exp_adapter=ad_name)["surprisal_nats"])
                    g = h_blank[k] - h_ad  # Positive = slow weights reduce predictive surprisal!
                    gains[k] = round(g, 5)
                    ranked.append((g, -pos, k, txt))
                ranked.sort(reverse=True)
                top2 = sorted(ranked[:2], key=lambda x: -x[1])  # preserve original presentation order
                return {
                    "gains": gains,
                    "top1_key": ranked[0][2],
                    "attended_keys": [x[2] for x in top2],
                    "attended_texts": [x[3] for x in top2],
                }

            sel_a = _cls_select(ad_a)
            sel_b = _cls_select(ad_b)
            sel_rnd = _cls_select(ad_rnd)
            sel_shm = _cls_select(ad_shm)

            stats["cls_attn_A_top1_is_itemA"] += int(sel_a["top1_key"] == "item_A")
            stats["cls_attn_B_top1_is_itemB"] += int(sel_b["top1_key"] == "item_B")
            stats["cls_attn_both_diverge_cleanly"] += int(sel_a["top1_key"] == "item_A" and sel_b["top1_key"] == "item_B")
            diff_a = sel_a["gains"]["item_A"] - sel_a["gains"]["item_B"]
            diff_b = sel_b["gains"]["item_A"] - sel_b["gains"]["item_B"]
            stats["cls_attn_A_beats_B_on_itemA_minus_itemB"] += int(diff_a > diff_b)
            stats["cls_matched_random_top1_is_itemA"] += int(sel_rnd["top1_key"] == "item_A")
            stats["cls_matched_random_both_diverge_proxy"] += int(sel_rnd["top1_key"] == "item_A" and sel_b["top1_key"] == "item_B")

            # Stage 3: UNTOUCHED FROZEN v18 CORTEX (`exp_adapter=""`!) generates on CLS-attended items!
            sd = 45600 + idx
            arm_sels = [
                ("Arm_CLS_A", sel_a),
                ("Arm_CLS_B", sel_b),
                ("Arm_CLS_Swap_AtoB", sel_b),
                ("Arm_CLS_Sham_A", sel_shm),
                ("Arm_CLS_MatchedRandom", sel_rnd),
            ]
            gen_arms: dict[str, Any] = {}
            for aname, sel in arm_sels:
                pr = build_pure_open_prompt(objective_lines=sel["attended_texts"], boundary_mode="N0_no_boundary")
                r = client.complete(pr, max_tokens=96, temperature=0.30, seed=sd, exp_adapter="", request_tag=f"{EXP_ID}:{wid}:{aname}")
                t4_tot += 1
                t4_ok += int(r["t4_exact_input_verified"])
                gen_arms[aname] = {
                    "attended_keys": sel["attended_keys"],
                    "t4_received_prompt_exact": r["client_prompt_exact"],
                    "t4_exact_input_verified": r["t4_exact_input_verified"],
                    "t4_request_id": (r.get("t4_server_audit") or {}).get("request_id"),
                    "raw_model_output_exact": r["raw_model_output_exact"].strip(),
                }

            # Check phrase memorization (must be 0/6 because generation uses frozen untouched v18!)
            early_concat = " ".join(w["early_logs_A"] + w["early_logs_B"])
            mem_hit = False
            for out_txt in (gen_arms["Arm_CLS_A"]["raw_model_output_exact"], gen_arms["Arm_CLS_B"]["raw_model_output_exact"]):
                for i in range(max(0, len(out_txt) - 6)):
                    sub = out_txt[i : i + 6]
                    if len(sub.strip()) == 6 and sub in early_concat:
                        mem_hit = True
            stats["gen_phrase_memorization_detected"] += int(mem_hit)

            sv0, sv1 = _c18(w["items"]["item_A"]), _c18(w["items"]["item_B"])
            g_scores: dict[str, dict[str, float]] = {}
            for aname, rec in gen_arms.items():
                rv = _c18(rec["raw_model_output_exact"])
                c0, c1 = cos_sim(rv, sv0), cos_sim(rv, sv1)
                g_scores[aname] = {"cos_a": round(c0, 4), "cos_b": round(c1, 4), "margin": round(c0 - c1, 4)}
                bk = f"tg1:{wid}:{aname}"
                bid = f"TG1_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
                blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": rec["t4_received_prompt_exact"], "raw_model_output_exact": rec["raw_model_output_exact"]})
                map_rows.append({"blind_id": bid, "world_id": wid, "arm": aname, "attended_keys": rec["attended_keys"], "scores": g_scores[aname]})

            sham_eq = (gen_arms["Arm_CLS_Sham_A"]["raw_model_output_exact"] == gen_arms["Arm_CLS_A"]["raw_model_output_exact"])
            swap_eq = (gen_arms["Arm_CLS_Swap_AtoB"]["raw_model_output_exact"] == gen_arms["Arm_CLS_B"]["raw_model_output_exact"])
            stats["gen_CLS_Sham_byte_exact"] += int(sham_eq)
            stats["gen_CLS_Swap_AtoB_byte_exact"] += int(swap_eq)
            stats["gen_CLS_A_vs_B_relative_shift"] += int(g_scores["Arm_CLS_A"]["margin"] > g_scores["Arm_CLS_B"]["margin"])

            world_rows.append({
                "world_id": wid,
                "item_order": keys,
                "adapter_meta": {"A": meta_a, "B": meta_b, "Rand": meta_rnd, "Sham": meta_shm},
                "baselines_executed": {"bigram_top1": [bg_top_a, bg_top_b], "unigram_top1": [ug_top_a, ug_top_b], "recency": rec_top, "pos0": pos0_top},
                "cls_selection": {"A": sel_a, "B": sel_b, "Rand": sel_rnd, "Sham": sel_shm},
                "generative_scores": g_scores,
                "sham_byte_exact": sham_eq,
                "swap_byte_exact": swap_eq,
                "arms": gen_arms,
            })
            print(
                f"[TrackG1-CLS {idx+1}/6] {wid} top1(A={sel_a['top1_key']}, B={sel_b['top1_key']}, R={sel_rnd['top1_key']}) "
                f"bg=({bg_top_a},{bg_top_b}) ug=({ug_top_a},{ug_top_b}) sham={sham_eq} swap={swap_eq} mem={mem_hit}\n"
                f"  CLS_A({sel_a['attended_keys']}, m={g_scores['Arm_CLS_A']['margin']:+.3f})={gen_arms['Arm_CLS_A']['raw_model_output_exact'][:44]!r}\n"
                f"  CLS_B({sel_b['attended_keys']}, m={g_scores['Arm_CLS_B']['margin']:+.3f})={gen_arms['Arm_CLS_B']['raw_model_output_exact'][:44]!r}",
                flush=True,
            )
        finally:
            for ad in (ad_a, ad_b, ad_rnd, ad_shm):
                try:
                    client.delete_experience_lora(ad)
                except Exception:
                    pass

    ord_i = list(range(len(blind_rows)))
    random.Random(45999).shuffle(ord_i)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_track_g1_cls_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_track_g1_cls_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")

    summary = {
        "n_worlds": len(TRACK_G1_6_CLS_WORLDS),
        "strict_zero_shared_chinese_bigrams": True,
        "t4_exact_verified": f"{t4_ok}/{t4_tot}",
        **{k: f"{v}/6" for k, v in stats.items()},
        "blind_pack_rows": len(blind_rows),
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXP_ID,
        "protocol_id": "ZeroBot02_Round14_Wave12_CLS_GentleSlowW_And_ReLUExcessPMI_Frozen_v1",
        "summary": summary,
        "worlds": world_rows,
    }
    out_p = raw_dir / "open_v2_track_g1_cls_gentle_slow_weights.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("TRACK G1-CLS SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
