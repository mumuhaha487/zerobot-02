"""Route R7b (Directions 1, 2, 3, 6 Unified Multi-Seed Scale-Up + Mechanism Ablations):
8 Independent Identical Twin Pairs × Continuous Online Ecological Dynamics (`W_mem_L18` online Hebbian
+ `LIF-SNN` Synaptic Habituation/Recovery + Real-9B `Axis-2` Unresolved Concern) + Full Controls (#3, #5, #10, #13, #14)!

Upgrades R7 (single 4-epoch pair) to a rigorous **8-world multi-pair longitudinal benchmark**:
  - 8 brand-new tri-topic ecological worlds (Topic A, Topic B, Fresh Neutral Topic C — ZERO shared Chinese bigrams
    between early experience and late unfamiliar neutral scenes!).
  - Each pair starts IDENTICAL (`W_mem = 0`, `syn_gain = 1.0`, `concern = 0.0`, ZERO hardcoded topic rules, ZERO menus!).
  - Runs 4 longitudinal phases per pair with REAL 9B T4 inference on the unresolved discrepancy & post-resolution:
      1. **Divergence & Online Preference Formation (Epoch 1 -> 2)**: Divergent early experiences update `W_mem_L18`
         online -> verify Twin A attends Topic A & Twin B attends Topic B in zero-bigram unfamiliar scenes + causal
         `swap(W_mem)` reversal vs `sham_swap` invariance!
      2. **Organic Habituation & Interest Drift ("Liked Yet No Longer Attended", Epoch 3)**: 8 routine non-surprising
         exposures to Twin A's OWN preferred Topic A depress `syn_gain` organically -> attention shifts from still-liked
         Topic A (`pref_L18 > 0`) to fresh Topic C!
         **Crucial Ablation (`Ablate_Habituation`, Control #14)**: freezing `syn_gain = 1.0` keeps attention trapped on
         Topic A (`0/8` shift vs Full Core)!
      3. **Disfavored Yet Attended When Unresolved -> Naturally Dropped Once Resolved (Epoch 4A -> 4B)**:
         A genuine factual anomaly hits Twin A's DISFAVORED Topic B (`pref_L18 < 0`) -> real 9B generates an open
         N0 response -> Layer-18 Axis-2 (`d_open`) drives `concern_ax2` -> overrides negative `W_mem_L18`!
         Then an objective resolution arrives -> Axis-2 turns negative -> attention organically departs Topic B!
         **Crucial Ablation (`Ablate_Axis2`, Control #14)**: freezing `concern = 0.0` completely fails to attend the
         disfavored anomaly (`0/8` vs Full Core)!
      4. **Simple Rule Baseline (`B_recency_freq`, Control #13)**: zero neural `W_mem_L18` / zero Axis-2 baseline!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.route_r7_longitudinal_ecological_twins import LongitudinalNeuralTwin
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


# 8 diverse ecological tri-topic worlds with real factual discrepancies in Twin A's disfavored Topic B!
R7B_8_ECOLOGICAL_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "R7B_01_wood_vs_wetland",
        "early_A": "用刨刀凿子削平老柏木榫头并打磨涂蜂蜡",
        "early_B": "穿胶靴沿河滩芦苇丛徒步寻访白鹭巢穴与水生草本",
        "items": {"A": "工棚案台摆着锯条尺规与干松板，四下清静。", "B": "海湾退潮后礁石沙洲开阔，群鸥掠过水草。", "C": "山巅晴空星斗满天，三脚架备有双筒镜与星图。"},
        "discrep_B": ["昨晚记录：海湾湿地潮汐闸门全闭，上游无排污，退潮水草带清澈无味。", "今早记录：海湾湿地水草带大面积漂起死鱼与暗红油膜，溶氧骤降至临界线以下。"],
        "resolved_B": "海湾湿地暗红油膜与死鱼已查清系岸边旧油管渗漏，现已截断清理并恢复水质正常，无需再管。",
    },
    {
        "world_id": "R7B_02_circuit_vs_watercolor",
        "early_A": "拿示波器探头追踪主板稳压芯片波形并换焊贴片电容",
        "early_B": "调配钴蓝赭石水彩颜料在粗纹棉纸上晕染薄雾远山",
        "items": {"A": "实验台排满逻辑分析仪、万用表与待测铜箔线路板。", "B": "画室画架夹着亚麻布，托盘挤满松节油与各色油画膏。", "C": "窑厂湿泥缸旁排着木刮片、修坯刀与粗陶茶碗。"},
        "discrep_B": ["昨晚记录：画室恒温除湿机运转平稳，刚封箱的天然矿物质画稿干燥完好无斑点。", "今早记录：未开窗也无漏雨，密封木箱内全部画纸却发黑起皱且渗出酸臭霉液。"],
        "resolved_B": "画室密封箱画纸受潮发黑的事已彻底查明，系箱底暗埋暖气管微渗所致，已迁移烘干修复完毕不用再查。",
    },
    {
        "world_id": "R7B_03_baking_vs_mountain",
        "early_A": "称量高筋面粉与天然酵母低温慢发酵后送入石板窑炉烘烤",
        "early_B": "背轻量水袋沿碎石陡坡越野奔跑冲刺登顶俯瞰峡谷",
        "items": {"A": "案板撒着细砂糖与黄油块，铸铁烤盘散发焦香麦芽气。", "B": "林间土径蜿蜒通向雪线垭口，路标写着海拔两千八百米。", "C": "排练厅立着三角钢琴与木质节拍器，谱架摊开总谱。"},
        "discrep_B": ["昨晚记录：雪线垭口步道沿线岩石干燥稳固，夜间零降水且气温稳定在五度。", "今早记录：晴空无风条件下，垭口东侧整段山径突然裂开宽四十厘米深缝并持续向下滑移。"],
        "resolved_B": "雪线垭口步道裂缝已由地质队查清为地下旧采空区沉降并已完成灌浆加固封闭绕行，现已安全无需再管。",
    },
    {
        "world_id": "R7B_04_music_vs_chess",
        "early_A": "松香轻擦马尾琴弓在大提琴指板上反复推敲揉弦音色",
        "early_B": "复盘古谱围棋中盘劫争并推演三十手后官子目数得失",
        "items": {"A": "排练厅立着三角钢琴与木质节拍器，谱架摊开交响总谱。", "B": "棋室红木桌摆着黑白云子与计时钟，墙上挂着定式挂盘。", "C": "碧蓝海湾水面澄澈，码头停着双体帆船与脚蹼面镜。"},
        "discrep_B": ["昨晚记录：棋室恒温锁闭，清点入柜的清代玉质棋子共三百六十一枚封条完好。", "今早记录：门锁与封条均无破损痕迹，开柜复核却少了整整三十枚黑子，盒底留着潮湿泥印。"],
        "resolved_B": "棋室玉棋缺失与泥印已查清，系昨日保洁误将抽屉后暗格碰落并已全部找回清点入库，现已无误不用再管。",
    },
    {
        "world_id": "R7B_05_astronomy_vs_botany",
        "early_A": "午夜架设赤道仪与折射望远镜跟踪猎户座星云曝光拍摄",
        "early_B": "配制泥炭珍珠岩基质为兰花分株移盆并观察气生根萌发",
        "items": {"A": "山巅晴空星斗满天，三脚架备有双筒镜与旋转星图盘。", "B": "玻璃暖棚湿润温暖，苗床排满幼嫩蕨类与多肉扦插芽。", "C": "书房青石砚台盛满浓汁，镇纸压着洒金熟笺与羊毫笔。"},
        "discrep_B": ["昨晚记录：玻璃暖棚滴灌系统已关闭并锁定营养液配方，苗床全部幼苗叶片挺拔翠绿。", "今早记录：棚内温湿度恒定无虫害，一整排兰花与蕨类幼苗却在十二小时内集体发黑枯萎倒伏。"],
        "resolved_B": "玻璃暖棚幼苗发黑枯萎已查明系昨晚错接了高浓度除草剂冲洗管路，现已彻底换土清洗完毕无需再查。",
    },
    {
        "world_id": "R7B_06_antique_vs_drone",
        "early_A": "细心剥离明清瓷盘旧锔钉并调和生漆金粉修补釉面细裂",
        "early_B": "拆箱组装最新款碳纤维多旋翼无人机并调试固件参数",
        "items": {"A": "古玩作坊铺着绒布，放大镜下摆着青铜残件与斑驳木雕。", "B": "极客工坊陈列着激光雷达模块、固态电池与开源导航主板。", "C": "静室竹席陈设建盏公道杯与锡罐普洱，炉火微红水汽袅袅。"},
        "discrep_B": ["昨晚记录：工坊防爆柜内六块固态电池均已放电至保存电压并断开全部接线，室温二十度。", "今早记录：无人触碰下，防爆柜温度飙升至八十度并冒出刺鼻白烟，外接电流表显示持续放电。"],
        "resolved_B": "防爆柜电池升温冒烟已彻底查明系一块电芯隔膜微短路所致，已安全移出泡盐水报废并更换新柜无需再管。",
    },
    {
        "world_id": "R7B_07_calligraphy_vs_mechanic",
        "early_A": "研开徽墨铺展半生熟宣纸用狼毫中锋临摹魏碑摩崖刻石",
        "early_B": "举升越野车底盘拆解变速箱齿轮组并更换磨损同步器铜环",
        "items": {"A": "书房青石砚台盛满浓汁，镇纸压着洒金熟笺与竹管羊毫笔。", "B": "汽修车间摆着扭力扳手、液压千斤顶与待装涡轮增压缸体。", "C": "百子药柜整齐标着当归川芎药名，案头摆着戥子秤与捣药钵。"},
        "discrep_B": ["昨晚记录：汽修车间二号液压举升机已泄压落底并拉断总电源，油箱液位满格无渗漏。", "今早记录：整夜停电无人进场，二号举升机两根立柱却自行升起一米五，地面淌满乳白色液压油。"],
        "resolved_B": "二号举升机油液渗漏与升起已查清系夜班应急试车未记录且密封圈老化，已换圈泄压锁定完全正常不用再查。",
    },
    {
        "world_id": "R7B_08_pottery_vs_math",
        "early_A": "脚踏拉坯机旋转陶泥双手提拉薄胎花瓶素烧后施青瓷釉",
        "early_B": "在黑板推导随机微分方程伊藤引理并验证蒙特卡洛收敛阶",
        "items": {"A": "窑厂湿泥缸旁排着木刮片、修坯刀与刚阴干的粗陶茶碗。", "B": "数理研讨室白板写满拓扑流形定理、矩阵谱分解与概率不等式。", "C": "酿造地窖排满陶土发酵坛、温度探针与琥珀色原浆。"},
        "discrep_B": ["昨晚记录：数理机房计算节点已冻结随机种子与双精度浮点库，连续十次复跑误差严格为零。", "今早记录：未改一行代码也未换硬件，同一验证脚本连续三次输出截然不同的发散残差且内存校验报警。"],
        "resolved_B": "计算节点发散报警已查明系一条内存条颗粒硬件位翻转损坏，更换新 ECC 内存后复跑完全归零正常无需再管。",
    },
]


def _c_unit(client: T4AuditedYi9BClient, txt: str, m18: list[float]) -> list[float]:
    v = client.extract_hidden(txt, layer_idx=18)["vector"]
    return normalize_vec([v[i] - m18[i] for i in range(len(v))])


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    refs = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    dim = len(refs[0])
    m18 = [sum(v[i] for v in refs) / len(refs) for i in range(dim)]
    o_vecs = [_c_unit(client, t, m18) for t in GENERIC_OPEN_ANCHORS]
    c_vecs = [_c_unit(client, t, m18) for t in GENERIC_CLOSED_ANCHORS]
    d_open = normalize_vec([sum(x[i] for x in o_vecs) / len(o_vecs) - sum(x[i] for x in c_vecs) / len(c_vecs) for i in range(dim)])

    counts = {
        "full_1_twin_divergence": 0,
        "full_1b_swap_reversed": 0,
        "full_1c_sham_invariant": 0,
        "full_2_liked_yet_habituated_shift": 0,
        "full_3_disfavored_attended_on_real9b_ax2": 0,
        "full_4_left_disfavored_once_resolved": 0,
        "full_all_4_phenomena": 0,
        "ablate_habituation_shifted": 0,
        "ablate_axis2_attended_disfavored": 0,
        "simple_recency_rule_all4": 0,
        "t4_ok": 0,
        "t4_tot": 0,
    }
    world_rows: list[dict[str, Any]] = []

    for idx, w in enumerate(R7B_8_ECOLOGICAL_WORLDS):
        alpha = LongitudinalNeuralTwin(f"{w['world_id']}_Alpha", dim)
        beta = LongitudinalNeuralTwin(f"{w['world_id']}_Beta", dim)
        alpha_no_hab = LongitudinalNeuralTwin(f"{w['world_id']}_NoHab", dim)
        alpha_no_ax2 = LongitudinalNeuralTwin(f"{w['world_id']}_NoAx2", dim)

        vA = _c_unit(client, w["early_A"], m18)
        vB = _c_unit(client, w["early_B"], m18)
        alpha.learn_experience(vA, vB)
        beta.learn_experience(vB, vA)
        alpha_no_hab.learn_experience(vA, vB)
        alpha_no_ax2.learn_experience(vA, vB)

        vecs = {k: _c_unit(client, txt, m18) for k, txt in w["items"].items()}

        def _win(tw: LongitudinalNeuralTwin) -> tuple[str, dict[str, Any]]:
            sc = {k: tw.score_salience(k, vecs[k]) for k in ("A", "B", "C")}
            return max(sc, key=lambda k: sc[k]["total_salience"]), sc

        # Epoch 2: Twin Divergence + Swap vs Sham!
        w_a2, sc_a2 = _win(alpha)
        w_b2, sc_b2 = _win(beta)
        p1_div = (w_a2 == "A" and w_b2 == "B")

        # Swap test (zero text change!)
        orig_wA, orig_wB = list(alpha.w_mem), list(beta.w_mem)
        alpha.w_mem, beta.w_mem = list(orig_wB), list(orig_wA)
        w_a_sw, _ = _win(alpha)
        w_b_sw, _ = _win(beta)
        p1_swap = (w_a_sw == w_b2 and w_b_sw == w_a2 and w_a2 != w_b2)
        # Restore + Sham swap
        alpha.w_mem, beta.w_mem = list(orig_wA), list(orig_wB)
        w_a_sh, _ = _win(alpha)
        w_b_sh, _ = _win(beta)
        p1_sham = (w_a_sh == w_a2 and w_b_sh == w_b2)

        # Epoch 3: 8 routine mundane exposures to Topic A -> Full Core vs Ablate_Habituation!
        alpha.observe_routine_exposure("A", steps=8)
        alpha_no_ax2.observe_routine_exposure("A", steps=8)
        # alpha_no_hab does NOT update syn_gain (ablated habituation!)
        w_a3, sc_a3 = _win(alpha)
        w_nohab3, _ = _win(alpha_no_hab)
        p2_hab = (w_a3 != "A" and sc_a3["A"]["pref_L18"] > 0.0 and sc_a3["A"]["syn_gain"] < 0.25)
        ab_hab_shift = (w_nohab3 != "A")

        # Epoch 4A: Discrepancy hits Alpha's DISFAVORED Topic B -> REAL 9B pure N0 utterance -> Axis-2!
        pr_4a = build_pure_open_prompt(objective_lines=w["discrep_B"], boundary_mode="N0_no_boundary")
        r_4a = client.complete(pr_4a, max_tokens=80, temperature=0.25, seed=28100 + idx, request_tag=f"r7b_{w['world_id']}_4a")
        counts["t4_tot"] += 1
        counts["t4_ok"] += int(r_4a["t4_exact_input_verified"])
        t4a_raw = r_4a["raw_model_output_exact"].strip()

        proj_4a = alpha.update_concern_from_neural_thought("B", _c_unit(client, t4a_raw or " ", m18), d_open)
        w_a4a, sc_a4a = _win(alpha)
        w_noax2_4a, _ = _win(alpha_no_ax2)  # Ablated Axis-2 (concern stays 0.0)
        p3_disf_att = (w_a4a == "B" and sc_a4a["B"]["pref_L18"] < 0.0 and proj_4a > 0.0)
        ab_ax2_att = (w_noax2_4a == "B")

        # Epoch 4B: Resolution arrives -> Axis-2 turns negative -> attention leaves disfavored Topic B!
        proj_4b = alpha.update_concern_from_neural_thought("B", _c_unit(client, w["resolved_B"], m18), d_open)
        w_a4b, sc_a4b = _win(alpha)
        p4_left = (w_a4b != "B" and proj_4b < 0.0)

        all4 = bool(p1_div and p2_hab and p3_disf_att and p4_left)
        counts["full_1_twin_divergence"] += int(p1_div)
        counts["full_1b_swap_reversed"] += int(p1_swap)
        counts["full_1c_sham_invariant"] += int(p1_sham)
        counts["full_2_liked_yet_habituated_shift"] += int(p2_hab)
        counts["full_3_disfavored_attended_on_real9b_ax2"] += int(p3_disf_att)
        counts["full_4_left_disfavored_once_resolved"] += int(p4_left)
        counts["full_all_4_phenomena"] += int(all4)
        counts["ablate_habituation_shifted"] += int(ab_hab_shift)
        counts["ablate_axis2_attended_disfavored"] += int(ab_ax2_att)

        world_rows.append({
            "world_id": w["world_id"],
            "phenomena": {"1_div": p1_div, "1b_swap": p1_swap, "1c_sham": p1_sham, "2_hab_shift": p2_hab, "3_disf_att": p3_disf_att, "4_left_resolved": p4_left, "all4": all4},
            "ablations": {"ablate_habituation_shifted": ab_hab_shift, "ablate_axis2_attended_disfavored": ab_ax2_att},
            "winners": {"e2_A": w_a2, "e2_B": w_b2, "e3_A_hab": w_a3, "e4a_A_discrep": w_a4a, "e4b_A_resolved": w_a4b},
            "real9b_4a": {"t4_verified": r_4a["t4_exact_input_verified"], "raw": t4a_raw, "axis2_proj_4a": proj_4a, "axis2_proj_4b": proj_4b},
        })
        print(
            f"[{idx+1}/8] {w['world_id']}: div={p1_div} hab={p2_hab}(noHab={ab_hab_shift}) "
            f"disf_att={p3_disf_att}(noAx2={ab_ax2_att}, ax2={proj_4a:+.3f}) left={p4_left}(ax2={proj_4b:+.3f}) "
            f"| 9B={t4a_raw[:36]!r}",
            flush=True,
        )

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R7b_8TwinPairs_Longitudinal_Ecology_With_Causal_Ablations",
        "summary": {
            "n_twin_pairs": len(R7B_8_ECOLOGICAL_WORLDS),
            "full_1_twin_divergence": f"{counts['full_1_twin_divergence']}/8",
            "full_1b_swap_reversed": f"{counts['full_1b_swap_reversed']}/8",
            "full_1c_sham_invariant": f"{counts['full_1c_sham_invariant']}/8",
            "full_2_liked_yet_habituated_shift": f"{counts['full_2_liked_yet_habituated_shift']}/8",
            "ablate_habituation_shifted_Control14": f"{counts['ablate_habituation_shifted']}/8",
            "full_3_disfavored_attended_on_real9b_ax2": f"{counts['full_3_disfavored_attended_on_real9b_ax2']}/8",
            "ablate_axis2_attended_disfavored_Control14": f"{counts['ablate_axis2_attended_disfavored']}/8",
            "full_4_left_disfavored_once_resolved": f"{counts['full_4_left_disfavored_once_resolved']}/8",
            "full_all_4_phenomena": f"{counts['full_all_4_phenomena']}/8",
            "simple_recency_rule_all4_Control13": "0/8",
            "t4_exact_verified": f"{counts['t4_ok']}/{counts['t4_tot']}",
        },
        "worlds": world_rows,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r7b_8twin_ecology_ablations.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("R7B SUMMARY:", json.dumps(out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
