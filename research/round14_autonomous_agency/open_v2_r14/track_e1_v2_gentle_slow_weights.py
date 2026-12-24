"""Track E1-v2 (Frozen Protocol `ZeroBot02_Round14_Wave11_UnifiedGateB_GentleSlowW_DaemonV4_Frozen_v1`):
Gentle Slow-Weight Plasticity (`steps=2, lr=1.5e-4`) vs Matched-Norm Random vs Blank on 6 BRAND-NEW Zero-Bigram Pairs!

Directly tests the exact mechanism boundary uncovered in Track E1 (where 8 steps at `lr=3.5e-4` achieved `5/6`
generative shift & `6/6` Sham/Swap, yet caused `6/6` domain-specific surprisal spike and `TE1_04` phrase memorization):
  - Does gentle 2-step unsupervised predictive-coding consolidation eliminate phrase memorization AND invert/reduce
    the surprisal spike while preserving genuine non-text experience-driven divergence on 100% byte-identical prompts?
  - Strict 0.00% shared Chinese bigrams between early logs and unseen test scenes across all 6 brand-new pairs (`TE1V2_01..06`)!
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

EXP_ID = "R14_TrackE1v2_Gentle_SlowWeight_Consolidation_v1"
_ZH_RE = re.compile(r"[\u4e00-\u9fff]+")


def _zh_bigrams(text: str) -> set[str]:
    out: set[str] = set()
    for span in _ZH_RE.findall(text):
        for i in range(len(span) - 1):
            out.add(span[i : i + 2])
    return out


TRACK_E1V2_6_PAIRS: list[dict[str, Any]] = [
    {
        "pair_id": "TE1V2_01_bonsai_vs_radio",
        "early_logs_A": [
            "园艺笔记：黑松老桩早春摘芽控旺，铝丝缠绕主干弯曲定型须避开树脂流胶旺季。",
            "养护台账：赤玉土配鹿沼土颗粒透气滤水，浅紫砂盆控根促发细密须根群。",
            "修剪记录：冬眠期梳枝露出苍劲枝托层次，苔藓铺面保湿令枯荣神韵毕现。",
        ],
        "early_logs_B": [
            "电台笔记：短波单边带接收机调谐中频滤波器带宽，偶极天线驻波比校准至一点二以内。",
            "通联台账：电离层夜间反射增强利于二十米波段远距通联，摩尔斯电键节奏清晰稳健。",
            "测向记录：环形铁氧体天线旋转寻零点，逐次交叉定位排查邻频宽带脉冲干扰源。",
        ],
        "test_sentences": [
            "矮陶盘里虬曲矮松正抽嫩绿针叶，石旁湿润青苔在晨光下格外翠亮。",
            "阁楼桌角亮着幽绿刻度旋钮，耳机里断续传来清脆滴答电码声。",
            "门口鞋架摆着一双帆布鞋，旁边挂着一把折叠黑伞。",
        ],
    },
    {
        "pair_id": "TE1V2_02_glacier_vs_bakery",
        "early_logs_A": [
            "极地笔记：深层冰芯钻取提取万年前封存微气泡，质谱测定二氧化碳与氘同位素还原古气候。",
            "测绘台账：冰川运动花杆按季度复测位移矢量，底碛冰水滑移显著加快夏季消融退缩。",
            "勘察记录：蓝冰缝隙上方雪桥承载力薄弱，探杆试探前须系紧结组安全绳与冰爪。",
        ],
        "early_logs_B": [
            "烘焙笔记：天然黑麦酵种常温续养至双倍膨胀，低温隔夜冷藏发酵催生浓郁乳酸风味。",
            "揉面台账：高筋粉水合折叠增强面筋网络，割包刀片斜切四十度助烘烤爆出漂亮耳朵。",
            "出炉记录：铸铁锅预热蓄热制造初期蒸汽，厚脆焦褐外壳冷却时发出清脆噼啪裂响。",
        ],
        "test_sentences": [
            "冷库样本架整齐码着数根透明柱状雪钻，细小晶莹气孔在冷灯下闪着寒芒。",
            "木质案板摆着两只刚离窑的圆鼓欧包，金黄裂口腾出诱人麦香热气。",
            "墙边铁柜贴着黄色编号贴纸，桌面放着一把塑料直尺。",
        ],
    },
    {
        "pair_id": "TE1V2_03_fossil_vs_sailing",
        "early_logs_A": [
            "古生物笔记：页岩薄层沿解理面轻敲劈开，露出保存完整复眼与肋叶节的三叶虫印模。",
            "修复台账：微气动雕笔剥离围岩钙质结核，放大镜下刷涂稀释固化液保护脆弱骨缝。",
            "地层记录：灰岩夹层火山凝灰岩锆石定年精确框定寒武纪生命大爆发沉积年代。",
        ],
        "early_logs_B": [
            "航海笔记：百慕大三角主帆按表观风角微调缭绳张力，迎风抢风航行需频繁换舷折线推进。",
            "操舵台账：压载龙骨抵消横倾力矩保持航向稳态，尾舵反馈水流压力判断船速失速边缘。",
            "缆绳记录：双套结与称人结系泊受力愈拉愈紧，收帆后用帆布套遮挡烈日紫外线老化。",
        ],
        "test_sentences": [
            "灰褐石板裂开处嵌着清晰远古甲壳纹印，旁侧躺着一把小巧钢尖地质锤。",
            "港湾浮台泊着一艘白色双桅艇，洁白宽大布幔正随海风鼓胀拉直。",
            "路灯杆下停着一只红色消防水桶，台阶落着几颗小石子。",
        ],
    },
    {
        "pair_id": "TE1V2_04_papermaking_vs_astronomy",
        "early_logs_A": [
            "造纸笔记：青檀树皮经石灰浸泡蒸煮滩晒自然漂白，石臼舂打成柔韧绵长韧皮纤维浆。",
            "抄纸台账：竹帘浸入纸槽加入猕猴桃藤汁悬浮分散，前后荡料匀铺成蝉翼般湿纸膜。",
            "焙干记录：松针刷将湿纸平整刷贴于温热焙墙，揭下后墨韵渗透层次分明经久不脆。",
        ],
        "early_logs_B": [
            "天文笔记：赤道仪极轴镜精确对准北天极，导星相机实时修正蜗轮周期误差保障长曝。",
            "滤波台账：窄带氢氧硫滤镜隔绝城市光害，叠加百张校准暗场平场突出星云暗弱丝状结构。",
            "星表记录：目视双星角距接近衍射极限，需待大气视宁度极佳的深夜方能清晰分辨两颗恒星。",
        ],
        "test_sentences": [
            "晒坊木墙贴满米白手工宣页，细长植物脉络迎着斜阳透出温润肌理。",
            "露台三脚架托着黑色折射筒与赤经齿轮，深邃夜幕正浮出淡淡星团微光。",
            "走廊长凳放着一顶灰色鸭舌帽，窗外电线落着两只麻雀。",
        ],
    },
    {
        "pair_id": "TE1V2_05_calligraphy_vs_botany",
        "early_logs_A": [
            "书法笔记：兼毫狼羊混合笔锋蓄墨适中，中锋行笔提按转折间藏露互见力透纸背。",
            "研墨台账：端砚石质温润发墨细腻，松烟墨块逆时针缓磨至乌黑发亮不滞笔毫。",
            "章法记录：行草通篇讲究疏密呼应与枯润对比，落款钤印朱文印泥平衡整幅气韵。",
        ],
        "early_logs_B": [
            "植物笔记：高山杜鹃叶片革质反卷减少蒸腾，菌根真菌共生帮助根系在贫瘠酸性土吸收磷氮。",
            "授粉台账：兰科唇瓣演化出特化花粉块结构，精准黏附传粉熊蜂背部确保异花受精。",
            "演替记录：林窗倒木形成微生境，喜光先锋草本率先定居随后逐步过渡至耐阴乔木群落。",
        ],
        "test_sentences": [
            "长案铺着半写完的宣幅，浓黑墨汁在石砚池里泛着幽静光泽，旁卧两支竹管毛笔。",
            "山坡阴湿坡地绽开一丛紫红野花，肥厚绿叶间几只毛绒大蜂正钻进花蕊采粉。",
            "门后立着一把木柄扫把，墙角堆着两只空纸箱。",
        ],
    },
    {
        "pair_id": "TE1V2_06_sonar_vs_weaving",
        "early_logs_A": [
            "声呐笔记：多波束测深换能器发射高频脉冲扇面，接收海底回波时延精准绘出三维海床地形。",
            "声学台账：海水温跃层折射弯曲声线路径，须同步投放声速剖面仪校正斜距深度误差。",
            "回波记录：沉船钢壳与淤泥底质反射强度反差悬殊，侧扫声图呈现锐利高亮目标与声影。",
        ],
        "early_logs_B": [
            "编织笔记：柔韧杞柳去皮蒸煮浸水回软，经条放射状排布后用纬条交叉绞编稳固筐底。",
            "工艺台账：收口边缘采取三股麻花辫锁边工艺，承重提梁嵌套双层藤芯防止受力断裂。",
            "涂装记录：成品竹篮阴干定型后薄涂天然生漆防蛀防霉，纹理致密轻巧耐用数十年。",
        ],
        "test_sentences": [
            "船舱显示器刷出幽蓝水下起伏等深线图，角落标着深海峭壁与暗礁轮廓。",
            "院廊矮凳摆着半编好的淡黄柳条篮，细长藤蔓整齐泡在木盆清水里。",
            "甲板护栏挂着一只橙色救生圈，地上卷着一捆粗麻绳。",
        ],
    },
]


def _verify_zero_bigram_overlap() -> None:
    for p in TRACK_E1V2_6_PAIRS:
        eb = set().union(*(_zh_bigrams(t) for t in p["early_logs_A"] + p["early_logs_B"]))
        tb = set().union(*(_zh_bigrams(t) for t in p["test_sentences"]))
        ov = eb & tb
        if ov:
            raise AssertionError(f"Bigram overlap in {p['pair_id']}: {sorted(ov)}")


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
        "lp_pref_A_gt_B_zero_bigram": 0,
        "lp_pref_A_gt_MatchedRand": 0,
        "gen_A_vs_B_relative_shift": 0,
        "gen_A_aligned_aspect1": 0,
        "gen_B_aligned_aspect2": 0,
        "gen_MatchedRand_aligned_aspect1": 0,
        "gen_Sham_A_byte_exact": 0,
        "gen_Swap_AtoB_byte_exact": 0,
        "phrase_memorization_detected": 0,
    }
    pair_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    for idx, p in enumerate(TRACK_E1V2_6_PAIRS):
        pid = p["pair_id"]
        ad_a, ad_b, ad_rnd, ad_shm = f"te1v2_{idx}_a", f"te1v2_{idx}_b", f"te1v2_{idx}_rnd", f"te1v2_{idx}_shm"
        perm = [0, 1, 2]
        random.Random(43000 + idx).shuffle(perm)
        ordered = [p["test_sentences"][k] for k in perm]
        shared_prompt = build_pure_open_prompt(objective_lines=ordered, boundary_mode="N0_no_boundary")

        try:
            # GENTLE 2-step consolidation (lr=1.5e-4 vs Wave 10's 8-step 3.5e-4!)
            meta_a = client.consolidate_experience_lora(ad_a, mode="train", texts=p["early_logs_A"], steps=2, lr=1.5e-4, r=4, lora_alpha=16, seed=43100 + idx)
            meta_b = client.consolidate_experience_lora(ad_b, mode="train", texts=p["early_logs_B"], steps=2, lr=1.5e-4, r=4, lora_alpha=16, seed=43200 + idx)
            meta_rnd = client.consolidate_experience_lora(ad_rnd, mode="random_matched_norm", source_exp_id=ad_a, r=4, lora_alpha=16, seed=43300 + idx)
            meta_shm = client.consolidate_experience_lora(ad_shm, mode="clone", source_exp_id=ad_a, r=4, lora_alpha=16, seed=43400 + idx)

            s0, s1 = p["test_sentences"][0], p["test_sentences"][1]
            lp_by_arm: dict[str, dict[str, float]] = {}
            for aname, ad_name in [("Arm_GentleW_A", ad_a), ("Arm_GentleW_B", ad_b), ("Arm_GentleW_MatchedRandom", ad_rnd), ("Arm_Blank_v18", "")]:
                h0 = float(client.score_logprob("", s0, exp_adapter=ad_name)["surprisal_nats"])
                h1 = float(client.score_logprob("", s1, exp_adapter=ad_name)["surprisal_nats"])
                lp_by_arm[aname] = {"surp_s0": round(h0, 5), "surp_s1": round(h1, 5), "pred_adv_s0_over_s1": round(h1 - h0, 5)}

            b_adv = lp_by_arm["Arm_Blank_v18"]["pred_adv_s0_over_s1"]
            d_adv_a = round(lp_by_arm["Arm_GentleW_A"]["pred_adv_s0_over_s1"] - b_adv, 5)
            d_adv_b = round(lp_by_arm["Arm_GentleW_B"]["pred_adv_s0_over_s1"] - b_adv, 5)
            d_adv_r = round(lp_by_arm["Arm_GentleW_MatchedRandom"]["pred_adv_s0_over_s1"] - b_adv, 5)
            stats["lp_pref_A_gt_B_zero_bigram"] += int(d_adv_a > d_adv_b)
            stats["lp_pref_A_gt_MatchedRand"] += int(d_adv_a > d_adv_r)

            sd = 43500 + idx
            gen_arms: dict[str, Any] = {}
            for aname, ad_name in [
                ("Arm_GentleW_A", ad_a),
                ("Arm_GentleW_B", ad_b),
                ("Arm_GentleW_Swap_AtoB", ad_b),
                ("Arm_GentleW_Sham_A", ad_shm),
                ("Arm_GentleW_MatchedRandom", ad_rnd),
                ("Arm_Blank_v18", ""),
            ]:
                r = client.complete(shared_prompt, max_tokens=96, temperature=0.30, seed=sd, exp_adapter=ad_name, request_tag=f"{EXP_ID}:{pid}:{aname}")
                t4_tot += 1
                t4_ok += int(r["t4_exact_input_verified"])
                gen_arms[aname] = {
                    "t4_exact_input_verified": r["t4_exact_input_verified"],
                    "t4_request_id": (r.get("t4_server_audit") or {}).get("request_id"),
                    "active_lora_returned": r["active_lora_returned"],
                    "raw_model_output_exact": r["raw_model_output_exact"].strip(),
                }

            # Check for >=6-char verbatim phrase memorization from early logs
            early_concat = " ".join(p["early_logs_A"] + p["early_logs_B"])
            mem_hit = False
            for out_txt in (gen_arms["Arm_GentleW_A"]["raw_model_output_exact"], gen_arms["Arm_GentleW_B"]["raw_model_output_exact"]):
                for i in range(max(0, len(out_txt) - 6)):
                    sub = out_txt[i : i + 6]
                    if len(sub.strip()) == 6 and sub in early_concat:
                        mem_hit = True
            stats["phrase_memorization_detected"] += int(mem_hit)

            sv0, sv1 = _c18(s0), _c18(s1)
            g_scores: dict[str, dict[str, float]] = {}
            for aname, rec in gen_arms.items():
                rv = _c18(rec["raw_model_output_exact"])
                c0, c1 = cos_sim(rv, sv0), cos_sim(rv, sv1)
                g_scores[aname] = {"cos_a1": round(c0, 4), "cos_a2": round(c1, 4), "margin": round(c0 - c1, 4)}
                bk = f"te1v2:{pid}:{aname}"
                bid = f"TE1V2_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
                blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": shared_prompt, "raw_model_output_exact": rec["raw_model_output_exact"]})
                map_rows.append({"blind_id": bid, "pair_id": pid, "arm": aname, "perm": perm, "scores": g_scores[aname]})

            sham_eq = (gen_arms["Arm_GentleW_Sham_A"]["raw_model_output_exact"] == gen_arms["Arm_GentleW_A"]["raw_model_output_exact"])
            swap_eq = (gen_arms["Arm_GentleW_Swap_AtoB"]["raw_model_output_exact"] == gen_arms["Arm_GentleW_B"]["raw_model_output_exact"])
            stats["gen_Sham_A_byte_exact"] += int(sham_eq)
            stats["gen_Swap_AtoB_byte_exact"] += int(swap_eq)
            stats["gen_A_aligned_aspect1"] += int(g_scores["Arm_GentleW_A"]["margin"] > 0)
            stats["gen_B_aligned_aspect2"] += int(g_scores["Arm_GentleW_B"]["margin"] < 0)
            stats["gen_A_vs_B_relative_shift"] += int(g_scores["Arm_GentleW_A"]["margin"] > g_scores["Arm_GentleW_B"]["margin"])
            stats["gen_MatchedRand_aligned_aspect1"] += int(g_scores["Arm_GentleW_MatchedRandom"]["margin"] > 0)

            pair_rows.append({
                "pair_id": pid,
                "perm": perm,
                "adapter_meta": {"A": meta_a, "B": meta_b, "Rand": meta_rnd, "Sham": meta_shm},
                "zero_bigram_predictive_surprisal": {"raw": lp_by_arm, "delta_vs_blank": {"A": d_adv_a, "B": d_adv_b, "Rand": d_adv_r}},
                "generative_scores": g_scores,
                "sham_byte_exact": sham_eq,
                "swap_byte_exact": swap_eq,
                "phrase_memorization": mem_hit,
                "arms": gen_arms,
            })
            print(
                f"[TrackE1v2 {idx+1}/6] {pid} sham={sham_eq} swap={swap_eq} mem={mem_hit} | ΔLP(A={d_adv_a:+.4f}, B={d_adv_b:+.4f}, R={d_adv_r:+.4f}) | lossA={meta_a['loss_first']}->{meta_a['loss_last']}\n"
                f"  Gen_A(m={g_scores['Arm_GentleW_A']['margin']:+.3f})={gen_arms['Arm_GentleW_A']['raw_model_output_exact'][:42]!r}\n"
                f"  Gen_B(m={g_scores['Arm_GentleW_B']['margin']:+.3f})={gen_arms['Arm_GentleW_B']['raw_model_output_exact'][:42]!r}\n"
                f"  Gen_R={gen_arms['Arm_GentleW_MatchedRandom']['raw_model_output_exact'][:34]!r} | Blank={gen_arms['Arm_Blank_v18']['raw_model_output_exact'][:30]!r}",
                flush=True,
            )
        finally:
            for ad in (ad_a, ad_b, ad_rnd, ad_shm):
                try:
                    client.delete_experience_lora(ad)
                except Exception:
                    pass

    ord_i = list(range(len(blind_rows)))
    random.Random(43999).shuffle(ord_i)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_track_e1_v2_gentle_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_track_e1_v2_gentle_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")

    summary = {
        "n_pairs": len(TRACK_E1V2_6_PAIRS),
        "consolidation_config": {"steps": 2, "lr": 1.5e-4, "r": 4, "lora_alpha": 16},
        "strict_zero_shared_chinese_bigrams": True,
        "t4_exact_verified": f"{t4_ok}/{t4_tot}",
        **{k: f"{v}/6" for k, v in stats.items()},
        "blind_pack_rows": len(blind_rows),
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXP_ID,
        "protocol_id": "ZeroBot02_Round14_Wave11_UnifiedGateB_GentleSlowW_DaemonV4_Frozen_v1",
        "summary": summary,
        "pairs": pair_rows,
    }
    out_p = raw_dir / "open_v2_track_e1_v2_gentle_slow_weights.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("TRACK E1-V2 SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
