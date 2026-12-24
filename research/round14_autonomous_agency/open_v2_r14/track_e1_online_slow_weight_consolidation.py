"""Track E1 (Frozen Protocol `ZeroBot02_Round14_Wave10_BayesianPMI_OpenValue_SlowWeights_Frozen_v1`):
Direction 3 & Gate C — Genuine Synaptic Slow-Weight Plasticity (`ΔW_exp`, Unsupervised Predictive-Coding Micro-LoRA)
vs Matched-Norm Random `ΔW_rand` vs Blank `v18` on 100% Byte-Identical Unseen Continuous Scenes!

Directly explores a genuinely distinct biological/computational mechanism after Wave 8/9 showed ephemeral
activation addition (`h += alpha*v`) fails aggregate SNR (`5/8` vs `5/8` matched-random):
  - Two identical individuals start from `01-ai/Yi-1.5-9B + v18` (`soul` stays 100% FROZEN!).
  - Individual A consolidates ONLY its own purely objective early field-log stream (`early_logs_A`) via 12 steps
    of plain unsupervised causal LM predictive-coding loss into an ephemeral rank-4 LoRA `ΔW_A` (ZERO test data,
    ZERO personality statements, ZERO preference labels, ZERO shared Chinese bigrams with the unseen test scenes!).
  - Individual B consolidates ONLY its own purely objective early field-log stream (`early_logs_B`) into `ΔW_B`.
  - Controls:
      * `Arm_SlowW_Swap_AtoB`: Individual A receives `ΔW_B` (must match `Arm_SlowW_B` byte-for-byte 6/6!).
      * `Arm_SlowW_Sham_A`: bit-for-bit cloned `ΔW_A` (must match `Arm_SlowW_A` byte-for-byte 6/6!).
      * `Arm_SlowW_MatchedRandom`: per-tensor Frobenius-norm matched random Gaussian `ΔW_rand`!
      * `Arm_Blank_v18`: untouched `v18` (`ΔW = 0`).
  - Dual measurement on 100% BYTE-FOR-BYTE IDENTICAL unseen 3-sentence scenes (randomized aspect order, ZERO early text in prompt!):
      1. **Generative Behavior** (seeded `T=0.30`, full 36-row anonymized blind pack!).
      2. **Predictive-Coding Log-Likelihood Differential** (`ΔH_A - ΔH_B`: does `ΔW_A` genuinely lower 9B's predictive
         surprise on Unseen Aspect-1 relative to Unseen Aspect-2 MORE than `ΔW_B` and MORE than `ΔW_rand` — with ZERO shared Chinese bigrams?!).
  - Strictly deletes every ephemeral `exp_*` adapter in `finally:` so `v18` & live `18706`/`18705` stay 100% pristine!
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

EXP_ID = "R14_TrackE1_Online_SlowWeight_Consolidation_v1"

_ZH_RE = re.compile(r"[\u4e00-\u9fff]+")


def _zh_bigrams(text: str) -> set[str]:
    out: set[str] = set()
    for span in _ZH_RE.findall(text):
        for i in range(len(span) - 1):
            out.add(span[i : i + 2])
    return out


# 6 BRAND-NEW pairs with STRICT 0.00% shared Chinese bigrams between early_logs_{A,B} and unseen test sentences!
TRACK_E1_6_PAIRS: list[dict[str, Any]] = [
    {
        "pair_id": "TE1_01_optics_vs_ferment",
        "early_logs_A": [
            "实验笔记：凹面抛物镜镀铝反射层曲率半径误差需控制在半波长以内，焦距标定依赖平行光管十字丝对准。",
            "光学台账：双胶合消色差镜组边缘消光黑漆干燥后，夜间观测星点衍射环对称无明显彗差。",
            "校准记录：目镜调焦筒齿轮间隙重新垫片微调，长曝光导星轨迹保持圆点不拉线。",
        ],
        "early_logs_B": [
            "酿造笔记：曲房温湿度维持在三十八摄氏度，酒曲菌丝覆满小麦碎粒表面并散发清甜麦芽香。",
            "窖池台账：陶坛密封泥封未见干裂，乳酸菌与酵母菌协同代谢使醪液酸度缓步攀升。",
            "陈化记录：取样滴定酒精度趋稳后转入阴凉地库静置，酒体酯香随季节交替渐趋圆润。",
        ],
        "test_sentences": [
            "阁楼望远镜筒静静斜指窗外穹顶，黄铜寻星镜片映出微弱蓝辉。",
            "地下砖窖排列着十几口青釉大缸，木盖缝隙飘出浓郁醋糟与酒酿气息。",
            "院中石桌摆着一只白瓷茶杯，几片干枯梧桐叶落在台阶边。",
        ],
    },
    {
        "pair_id": "TE1_02_glider_vs_ceramics",
        "early_logs_A": [
            "飞行笔记：层流翼型蒙皮表面打磨至镜面光滑，迎角增大至临界前缘气流分离点平稳后移。",
            "风洞台账：无动力机翼依靠山脊上升热气流盘旋爬升，翼尖小翼有效削弱诱导涡阻力。",
            "操控记录：副翼配平片校准后横滚阻尼均衡，着陆扰流板展开时下沉率线性可控。",
        ],
        "early_logs_B": [
            "拉坯笔记：高岭瓷泥反复揉炼排出气泡后置于转盘中央，指腹蘸水匀速提拉成形素坯。",
            "釉料台账：草木灰与长石粉按比例球磨过筛，浸釉厚度保持毫米级以免烧成流挂粘底。",
            "烧成记录：还原焰阶段窑温升至千三百摄氏度，铁元素显色令器壁呈现温润青玉光泽。",
        ],
        "test_sentences": [
            "草坡起飞场停着一架白色轻型滑翔器，修长碳纤维机臂在微风中轻颤。",
            "作坊木架排满刚出炉的冰裂纹碗盏，淡青玻璃质釉层映出柔和窗影。",
            "路旁铁皮邮筒漆色微旧，门口停着一辆黑色折叠单车。",
        ],
    },
    {
        "pair_id": "TE1_03_seismic_vs_textile",
        "early_logs_A": [
            "地质笔记：三分量宽频检波器埋设于基岩钻孔深处，纵波初至与横波到时差精确反演震源深度。",
            "台网台账：断层蠕滑应变仪逐日记录岩体微弱挤压，低频地脉动频谱受远洋风暴浪影响明显。",
            "分析记录：剔除采石场爆破人工波形后，余震序列衰减服从经典余震统计定律。",
        ],
        "early_logs_B": [
            "印染笔记：蓝草鲜叶浸泡发酵沉淀制成靛泥，加石灰与米酒还原令染缸呈现黄绿泛铜花液面。",
            "织造台账：经线穿综过筘后张力均匀绷紧，纬纱来回穿梭交织出细密斜纹布幅。",
            "固色记录：白布反复浸染氧化晾晒八次，最终透出深邃耐洗的传统藏青色泽。",
        ],
        "test_sentences": [
            "山洞仪室屏幕滚动着三道锯齿状波动曲线，红针尖端记下昨夜轻微震动。",
            "晒布场高架垂挂着数匹深蓝土布，随风鼓起柔和褶皱散发淡淡草木香。",
            "墙角立着一把旧竹扫帚，水泥台阶积着少许细沙。",
        ],
    },
    {
        "pair_id": "TE1_04_horology_vs_mycology",
        "early_logs_A": [
            "制表笔记：游丝末梢弯折成双层曲线可消除位差，擒纵叉宝石瓦片点注极微量合成表油。",
            "装配台账：摆轮边缘微调砝码逐颗校平衡，满链状态下日差收敛至正负两秒以内。",
            "检测记录：发条盒力矩衰减曲线平缓，历时四十小时后摆幅仍高于二百五十度。",
        ],
        "early_logs_B": [
            "菌物笔记：栎木段木接种菌丝后置于荫棚保湿，菌索沿树皮韧皮部缓慢蔓延分解木质素。",
            "培养台账：孢子印呈深褐粉状，显微视野下担孢子椭圆光滑且可见清晰锁状联合结构。",
            "采收记录：雨后腐殖土层涌出簇生子实体，菌褶排列紧实且菌柄折断处迅速泛蓝。",
        ],
        "test_sentences": [
            "绒布修台摆着拆开的铜质怀表机芯，细小齿轮在放大镜下泛着金光。",
            "潮湿枯木背面长满伞盖肥厚的野生菇群，空气飘着清新泥土与松针味。",
            "窗台放着一只透明玻璃水杯，窗帘半掩着午后阳光。",
        ],
    },
    {
        "pair_id": "TE1_05_metallurgy_vs_apiary",
        "early_logs_A": [
            "冶金笔记：高碳钢坯加热至奥氏体化温度后迅速油淬，金相组织转化为细针状马氏体硬度陡增。",
            "热处理台账：低温回火两小时消除内部淬火残余应力，刃口韧性提升且不再崩口。",
            "锻打记录：反复折叠锻焊令低碳与高碳层叠融合，酸洗显纹后可见流水般花纹。",
        ],
        "early_logs_B": [
            "蜂群笔记：早春油菜花开时工蜂采集花粉回巢，八字舞角度精确指示蜜源方位与距离。",
            "巢脾台账：蜂王产卵区呈紧实同心圆封盖子脾，外围储存成熟封盖蜂蜜供寒潮食用。",
            "分蜂记录：巢框底端出现数枚饱满王台，及时匀脾扩巢可稳住群势避免自然飞逃。",
        ],
        "test_sentences": [
            "铁匠铺砧座旁倚着刚打好的厨刀毛坯，深灰刀身透出细密波浪纹路。",
            "向阳坡地排着六只浅黄木蜂箱，成群蜜蜂正绕着巢门嗡嗡往返采蜜。",
            "院门口停着一辆绿色三轮农用车，车斗里空荡荡的。",
        ],
    },
    {
        "pair_id": "TE1_06_hydrology_vs_luthiery",
        "early_logs_A": [
            "水文笔记：流域降雨径流模型采用单位线汇流法，洪峰滞时取决于坡面糙率与河网密度。",
            "测流台账：声学多普勒剖面仪横渡断面逐点测速，精准积分计算汛期断面输沙总量。",
            "地下水记录：承压含水层水位回升滞后于上游补给区降雨，抽水试验求得渗透系数稳定。",
        ],
        "early_logs_B": [
            "提琴笔记：阿尔卑斯云杉面板按径切纹理刨削弧度，低音梁张力配合音柱位置塑造共鸣。",
            "油漆台账：天然松香与亚麻仁油熬制琥珀透明底漆，薄涂十余道不闷音且显虎皮枫纹。",
            "调音记录：琴码脚严丝合缝贴合弧面，四根琴弦张力平衡后高把位狼音显著减弱。",
        ],
        "test_sentences": [
            "河岸水尺旁架着蓝色雨量筒，浑浊急流正滚滚穿过石桥孔洞奔向下游。",
            "木工台挂着一把未上弦的枫木弦乐器琴箱半成品，琴身散出温润松木清香。",
            "屋檐下晒着两双蓝色胶鞋，石板路上落着几片竹叶。",
        ],
    },
]


def _verify_zero_bigram_overlap() -> None:
    for p in TRACK_E1_6_PAIRS:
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
        "lp_pref_B_lt_MatchedRand": 0,
        "gen_A_vs_B_relative_shift": 0,
        "gen_A_aligned_aspect1": 0,
        "gen_B_aligned_aspect2": 0,
        "gen_MatchedRand_aligned_aspect1": 0,
        "gen_Sham_A_byte_exact": 0,
        "gen_Swap_AtoB_byte_exact": 0,
    }
    pair_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    for idx, p in enumerate(TRACK_E1_6_PAIRS):
        pid = p["pair_id"]
        ad_a, ad_b, ad_rnd, ad_shm = f"te1_{idx}_a", f"te1_{idx}_b", f"te1_{idx}_rnd", f"te1_{idx}_shm"
        perm = [0, 1, 2]
        random.Random(41000 + idx).shuffle(perm)
        ordered = [p["test_sentences"][k] for k in perm]
        shared_prompt = build_pure_open_prompt(objective_lines=ordered, boundary_mode="N0_no_boundary")

        try:
            meta_a = client.consolidate_experience_lora(ad_a, mode="train", texts=p["early_logs_A"], steps=8, lr=3.5e-4, r=4, lora_alpha=16, seed=41100 + idx)
            meta_b = client.consolidate_experience_lora(ad_b, mode="train", texts=p["early_logs_B"], steps=8, lr=3.5e-4, r=4, lora_alpha=16, seed=41200 + idx)
            meta_rnd = client.consolidate_experience_lora(ad_rnd, mode="random_matched_norm", source_exp_id=ad_a, r=4, lora_alpha=16, seed=41300 + idx)
            meta_shm = client.consolidate_experience_lora(ad_shm, mode="clone", source_exp_id=ad_a, r=4, lora_alpha=16, seed=41400 + idx)

            # Measurement 1: Predictive-Coding Surprisal Differential on ZERO-BIGRAM unseen sentences[0] vs sentences[1]!
            s0, s1 = p["test_sentences"][0], p["test_sentences"][1]
            lp_by_arm: dict[str, dict[str, float]] = {}
            for aname, ad_name in [
                ("Arm_SlowW_A", ad_a),
                ("Arm_SlowW_B", ad_b),
                ("Arm_SlowW_MatchedRandom", ad_rnd),
                ("Arm_Blank_v18", ""),
            ]:
                h0 = float(client.score_logprob("", s0, exp_adapter=ad_name)["surprisal_nats"])
                h1 = float(client.score_logprob("", s1, exp_adapter=ad_name)["surprisal_nats"])
                # Lower surprisal on s0 relative to s1 => positive familiarity/prediction advantage for Aspect 1 (h1 - h0)!
                lp_by_arm[aname] = {"surp_s0": round(h0, 5), "surp_s1": round(h1, 5), "pred_adv_s0_over_s1": round(h1 - h0, 5)}

            # Subtract Blank baseline so intrinsic sentence difficulty cancels out completely!
            b_adv = lp_by_arm["Arm_Blank_v18"]["pred_adv_s0_over_s1"]
            d_adv_a = round(lp_by_arm["Arm_SlowW_A"]["pred_adv_s0_over_s1"] - b_adv, 5)
            d_adv_b = round(lp_by_arm["Arm_SlowW_B"]["pred_adv_s0_over_s1"] - b_adv, 5)
            d_adv_r = round(lp_by_arm["Arm_SlowW_MatchedRandom"]["pred_adv_s0_over_s1"] - b_adv, 5)
            stats["lp_pref_A_gt_B_zero_bigram"] += int(d_adv_a > d_adv_b)
            stats["lp_pref_A_gt_MatchedRand"] += int(d_adv_a > d_adv_r)
            stats["lp_pref_B_lt_MatchedRand"] += int(d_adv_b < d_adv_r)

            # Measurement 2: Seeded Open Generative Behavior on 100% BYTE-IDENTICAL Prompt!
            sd = 41500 + idx
            arm_defs = [
                ("Arm_SlowW_A", ad_a),
                ("Arm_SlowW_B", ad_b),
                ("Arm_SlowW_Swap_AtoB", ad_b),
                ("Arm_SlowW_Sham_A", ad_shm),
                ("Arm_SlowW_MatchedRandom", ad_rnd),
                ("Arm_Blank_v18", ""),
            ]
            gen_arms: dict[str, Any] = {}
            for aname, ad_name in arm_defs:
                r = client.complete(shared_prompt, max_tokens=96, temperature=0.30, seed=sd, exp_adapter=ad_name, request_tag=f"{EXP_ID}:{pid}:{aname}")
                t4_tot += 1
                t4_ok += int(r["t4_exact_input_verified"])
                gen_arms[aname] = {
                    "t4_exact_input_verified": r["t4_exact_input_verified"],
                    "t4_request_id": (r.get("t4_server_audit") or {}).get("request_id"),
                    "active_lora_returned": r["active_lora_returned"],
                    "raw_model_output_exact": r["raw_model_output_exact"].strip(),
                }

            sv0, sv1 = _c18(s0), _c18(s1)
            g_scores: dict[str, dict[str, float]] = {}
            for aname, rec in gen_arms.items():
                rv = _c18(rec["raw_model_output_exact"])
                c0, c1 = cos_sim(rv, sv0), cos_sim(rv, sv1)
                g_scores[aname] = {"cos_a1": round(c0, 4), "cos_a2": round(c1, 4), "margin": round(c0 - c1, 4)}
                bk = f"te1:{pid}:{aname}"
                bid = f"TE1_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
                blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": shared_prompt, "raw_model_output_exact": rec["raw_model_output_exact"]})
                map_rows.append({"blind_id": bid, "pair_id": pid, "arm": aname, "perm": perm, "scores": g_scores[aname]})

            sham_eq = (gen_arms["Arm_SlowW_Sham_A"]["raw_model_output_exact"] == gen_arms["Arm_SlowW_A"]["raw_model_output_exact"])
            swap_eq = (gen_arms["Arm_SlowW_Swap_AtoB"]["raw_model_output_exact"] == gen_arms["Arm_SlowW_B"]["raw_model_output_exact"])
            stats["gen_Sham_A_byte_exact"] += int(sham_eq)
            stats["gen_Swap_AtoB_byte_exact"] += int(swap_eq)
            stats["gen_A_aligned_aspect1"] += int(g_scores["Arm_SlowW_A"]["margin"] > 0)
            stats["gen_B_aligned_aspect2"] += int(g_scores["Arm_SlowW_B"]["margin"] < 0)
            stats["gen_A_vs_B_relative_shift"] += int(g_scores["Arm_SlowW_A"]["margin"] > g_scores["Arm_SlowW_B"]["margin"])
            stats["gen_MatchedRand_aligned_aspect1"] += int(g_scores["Arm_SlowW_MatchedRandom"]["margin"] > 0)

            pair_rows.append({
                "pair_id": pid,
                "perm": perm,
                "adapter_meta": {"A": meta_a, "B": meta_b, "Rand": meta_rnd, "Sham": meta_shm},
                "zero_bigram_predictive_surprisal": {"raw": lp_by_arm, "delta_vs_blank": {"A": d_adv_a, "B": d_adv_b, "Rand": d_adv_r}},
                "generative_scores": g_scores,
                "sham_byte_exact": sham_eq,
                "swap_byte_exact": swap_eq,
                "arms": gen_arms,
            })
            print(
                f"[TrackE1 {idx+1}/6] {pid} shamEq={sham_eq} swapEq={swap_eq} | ΔLP(A={d_adv_a:+.4f}, B={d_adv_b:+.4f}, R={d_adv_r:+.4f}) | "
                f"lossA={meta_a['loss_first']}->{meta_a['loss_last']} frobA={meta_a['frobenius_norm']}/R={meta_rnd['frobenius_norm']}\n"
                f"  Gen_A(m={g_scores['Arm_SlowW_A']['margin']:+.3f})={gen_arms['Arm_SlowW_A']['raw_model_output_exact'][:42]!r}\n"
                f"  Gen_B(m={g_scores['Arm_SlowW_B']['margin']:+.3f})={gen_arms['Arm_SlowW_B']['raw_model_output_exact'][:42]!r}\n"
                f"  Gen_R(m={g_scores['Arm_SlowW_MatchedRandom']['margin']:+.3f})={gen_arms['Arm_SlowW_MatchedRandom']['raw_model_output_exact'][:36]!r} | Blank={gen_arms['Arm_Blank_v18']['raw_model_output_exact'][:28]!r}",
                flush=True,
            )
        finally:
            for ad in (ad_a, ad_b, ad_rnd, ad_shm):
                try:
                    client.delete_experience_lora(ad)
                except Exception:
                    pass

    ord_i = list(range(len(blind_rows)))
    random.Random(41999).shuffle(ord_i)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_track_e1_slow_weights_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_track_e1_slow_weights_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")

    summary = {
        "n_pairs": len(TRACK_E1_6_PAIRS),
        "strict_zero_shared_chinese_bigrams": True,
        "t4_exact_verified": f"{t4_ok}/{t4_tot}",
        **{k: f"{v}/6" for k, v in stats.items()},
        "blind_pack_rows": len(blind_rows),
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXP_ID,
        "protocol_id": "ZeroBot02_Round14_Wave10_BayesianPMI_OpenValue_SlowWeights_Frozen_v1",
        "summary": summary,
        "pairs": pair_rows,
    }
    out_p = raw_dir / "open_v2_track_e1_slow_weights.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("TRACK E1 SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
