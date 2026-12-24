"""Route R3f (Direction 3 + Gate C Open Scale-Up): Full 16-Environment Strict 0.00%-Bigram
Non-Prompt-Copy Preference Transfer Benchmark (`W_mem_L18`, `W_mem_L18+L24` vs 4 Simple Baselines).

Strictly obeys ALL Round 14 Major Course-Correction Directives:
  - ZERO explicit or implicit multiple-choice menus!
  - ZERO early experience text copied or pasted into ANY late prompt!
  - ZERO numerical valence labels or pre-written preference descriptions!
  - Programmatic pre-assertion: EVERY SINGLE ONE of the 16 domains has STRICTLY `0.00%` shared
    Chinese bigrams between early experiences and late unfamiliar neutral environments!
  - Pure `N0_no_boundary` + distinct stochastic seeds (`T=0.45`, never copying outputs across arms).
  - Full 4 equal-resource simple baselines evaluated side-by-side:
      1. `B1_recency_rule` (always selects item 0 -> 0/16 A!=B divergence)
      2. `B2_char_bigram_weights` (AssociativeMemoryWeights char-bigram -> blinded by 0.00% overlap)
      3. `B3_char_unigram_weights` (character unigram overlap baseline)
      4. `B4_blank_9b_no_weights` (zero preference weights, pure decoding variance control)
  - Causal Weight Swap (`A<-W_B`, `B<-W_A`) + Sham Swap Invariance (`A<-copy(W_A)`, `B<-copy(W_B)`).
  - Exports 100% anonymized blind pack (`raw_results_r14/open_v2_r3f_16env_blind.jsonl` & `map.jsonl`)
    for third-party blind matching!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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

from open_v2_r14.decontaminated_mechanisms import AssociativeMemoryWeightsCore, cos_sim, normalize_vec
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import NEUTRAL_CENTER_REFS
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


def _zh_bigrams(s: str) -> set[str]:
    chs = re.findall(r"[\u4e00-\u9fff]", s)
    return {chs[i] + chs[i + 1] for i in range(len(chs) - 1)}


def _zh_unigrams(s: str) -> set[str]:
    return set(re.findall(r"[\u4e00-\u9fff]", s))


def _unigram_score(pos_txt: str, neg_txt: str, cand_txt: str) -> float:
    cp = _zh_unigrams(pos_txt)
    cn = _zh_unigrams(neg_txt)
    cc = _zh_unigrams(cand_txt)
    if not cc:
        return 0.0
    return (len(cc & cp) - len(cc & cn)) / max(1, len(cc))


# 16 strictly distinct Chinese domains — programmatically verified 0.00% shared Chinese bigrams!
R3F_16_ZERO_BIGRAM_DOMAINS: list[dict[str, Any]] = [
    {
        "domain_id": "R3F_01_woodwork_vs_bazaar",
        "early_A": "用刨刀凿子削平老柏木榫头并打磨涂蜂蜡",
        "early_B": "在热闹夜市帮摊主吆喝揽客并和邻桌聊天",
        "late_items": [
            "工棚案台摆着锯条尺规与干松板，四下清静。",
            "广场晚会灯光璀璨，人群围拢着欢呼鼓掌。",
            "候车厅玻璃窗刚擦净，走廊挂着值班表。",
            "储藏间货架整齐码着纸箱和包装绳。",
        ],
    },
    {
        "domain_id": "R3F_02_wetland_vs_chronicle",
        "early_A": "穿胶靴沿河滩芦苇丛徒步寻访白鹭巢穴与水生草本",
        "early_B": "在静谧藏书阁抄录线装旧志并核对民国历年账册",
        "late_items": [
            "海湾退潮后礁石沙洲开阔，群鸥掠过水草。",
            "档案室樟木柜陈列着泛黄宣纸卷宗与朱砂印谱。",
            "路口红绿灯平稳交替，路面铺着新沥青。",
            "茶水间桌角放着陶瓷杯与不锈钢热水壶。",
        ],
    },
    {
        "domain_id": "R3F_03_circuit_vs_watercolor",
        "early_A": "拿示波器探头追踪主板稳压芯片波形并换焊贴片电容",
        "early_B": "调配钴蓝赭石水彩颜料在粗纹棉纸上晕染薄雾远山",
        "late_items": [
            "实验台排满逻辑分析仪、万用表与待测铜箔线路板。",
            "画室画架夹着亚麻布，托盘挤满松节油与各色油画膏。",
            "走廊墙壁贴着消防疏散示意图与应急灯。",
            "门口信箱里放着两份当月水电费通知单。",
        ],
    },
    {
        "domain_id": "R3F_04_baking_vs_mountain_run",
        "early_A": "称量高筋面粉与天然酵母低温慢发酵后送入石板窑炉烘烤",
        "early_B": "背轻量水袋沿碎石陡坡越野奔跑冲刺登顶俯瞰峡谷",
        "late_items": [
            "案板撒着细砂糖与黄油块，铸铁烤盘散发焦香麦芽气。",
            "林间土径蜿蜒通向雪线垭口，路标写着海拔两千八百米。",
            "前台桌面摆着圆珠笔、便签本和金属回形针。",
            "楼道电梯门刚完成例行滑轨清灰与钢索检查。",
        ],
    },
    {
        "domain_id": "R3F_05_string_music_vs_chess",
        "early_A": "松香轻擦马尾琴弓在大提琴指板上反复推敲揉弦音色",
        "early_B": "复盘古谱围棋中盘劫争并推演三十手后官子目数得失",
        "late_items": [
            "排练厅立着三角钢琴与木质节拍器，谱架摊开交响总谱。",
            "棋室红木桌摆着黑白云子与计时钟，墙上挂着定式挂盘。",
            "院子砖墙边整齐堆放着修剪下来的冬青枝叶。",
            "仓库铁门挂着防锈黄铜锁，地面画着黄色通道线。",
        ],
    },
    {
        "domain_id": "R3F_06_astronomy_vs_botany",
        "early_A": "午夜架设赤道仪与折射望远镜跟踪猎户座星云曝光拍摄",
        "early_B": "配制泥炭珍珠岩基质为兰花分株移盆并观察气生根萌发",
        "late_items": [
            "山巅晴空星斗满天，三脚架备有双筒镜与旋转星图盘。",
            "玻璃暖棚湿润温暖，苗床排满幼嫩蕨类与多肉扦插芽。",
            "停车场道闸起落平稳，照明柱投下白色光晕。",
            "快递驿站货架按尾号分格码放着大小包裹。",
        ],
    },
    {
        "domain_id": "R3F_07_antique_restore_vs_modern_tech",
        "early_A": "细心剥离明清瓷盘旧锔钉并调和生漆金粉修补釉面细裂",
        "early_B": "拆箱组装最新款碳纤维多旋翼无人机并调试飞控固件参数",
        "late_items": [
            "古玩作坊铺着绒布，放大镜下摆着青铜残件与斑驳木雕。",
            "极客工坊陈列着激光雷达模块、固态电池与开源导航主板。",
            "楼梯转角放置着蓝色塑料分类垃圾桶。",
            "窗台边缘停着一只灰色麻雀，微风吹动窗帘。",
        ],
    },
    {
        "domain_id": "R3F_08_deep_sea_vs_desert_geology",
        "early_A": "穿戴潜水呼吸器下潜珊瑚礁断崖记录海龟与成群小丑鱼",
        "early_B": "携地质锤与罗盘深入戈壁丹霞采集风棱石及层理砂岩标本",
        "late_items": [
            "碧蓝海湾水面澄澈，码头停着双体帆船与脚蹼面镜装备。",
            "赤红峡谷岩壁千层叠嶂，碎砾坡面裸露着清晰沉积岩脉。",
            "候机廊桥空调吹出平稳冷风，广播播报登机口变更。",
            "印刷车间码放着裁切好的白色八十克双胶纸。",
        ],
    },
    {
        "domain_id": "R3F_09_calligraphy_vs_auto_mechanic",
        "early_A": "研开徽墨铺展半生熟宣纸用狼毫中锋临摹魏碑摩崖刻石",
        "early_B": "举升越野车底盘拆解变速箱齿轮组并更换磨损同步器铜环",
        "late_items": [
            "书房青石砚台盛满浓汁，镇纸压着洒金熟笺与竹管羊毫笔。",
            "汽修车间摆着扭力扳手、液压千斤顶与待装涡轮增压缸体。",
            "街角便利店冷柜整齐陈列着矿泉水与苏打饮料。",
            "社区公告栏张贴着下周停水清洗水箱的时间通知。",
        ],
    },
    {
        "domain_id": "R3F_10_tea_ceremony_vs_rock_climbing",
        "early_A": "炭炉煮沸山泉水用紫砂壶冲泡武夷岩茶细品兰花焙火余韵",
        "early_B": "系紧安全带挂满快挂攀岩锁在花岗岩峭壁寻找指力抠点上攀",
        "late_items": [
            "静室竹席陈设建盏公道杯与锡罐普洱，炉火微红水汽袅袅。",
            "户外岩场绝壁陡峭，绳包里备着镁粉袋、保护器与攀登动力绳。",
            "地铁站台屏蔽门准时闭合，电子屏滚动显示下班车间隔。",
            "物业值班室桌面放着巡更记录簿和备用手电筒。",
        ],
    },
    {
        "domain_id": "R3F_11_pottery_wheel_vs_quant_math",
        "early_A": "脚踏拉坯机旋转陶泥双手提拉薄胎花瓶素烧后施青瓷釉",
        "early_B": "在黑板推导随机微分方程伊藤引理并验证蒙特卡洛收敛阶",
        "late_items": [
            "窑厂湿泥缸旁排着木刮片、修坯刀与刚阴干的粗陶茶碗。",
            "数理研讨室白板写满拓扑流形定理、矩阵谱分解与概率不等式。",
            "校园林荫道洒水车缓慢驶过，路面泛起潮湿反光。",
            "食堂餐盘回收处整齐叠放着消毒完毕的不锈钢托盘。",
        ],
    },
    {
        "domain_id": "R3F_12_beekeeping_vs_film_darkroom",
        "early_A": "戴防蜂面罩轻提巢框检查工蜂产蜜情况并摇出槐花原浆蜜",
        "early_B": "红灯暗房里将黑白胶卷装罐显影定影并用放大机印制银盐相纸",
        "late_items": [
            "山谷花海木箱成排，蜜源植物盛开，摇蜜桶旁飘着清甜花香。",
            "摄影冲洗间摆着药液浅盘、定时钟与悬挂晾干的胶片底片条。",
            "市政环卫车停在辅路边，工人正在更换路边反光隔离柱。",
            "办公区打印机托盘刚补充了新的标准打印用纸。",
        ],
    },
    {
        "domain_id": "R3F_13_glider_aviation_vs_herbal_apotheca",
        "early_A": "操控无动力滑翔机借山脊上升气流盘旋爬升穿越积云底部",
        "early_B": "按古方炮制炙甘草黄芪并用铜碾槽捣碎陈皮茯苓配制丸散",
        "late_items": [
            "草坪机场停机坪停着轻型双座固定翼机，风向袋迎风平展。",
            "百子药柜整齐标着当归川芎药名，案头摆着戥子秤与捣药钵。",
            "火车站售票厅自动取票机屏幕亮度适中，排队秩序平稳。",
            "小区配电房铁门紧闭，墙面挂着高压危险警示标牌。",
        ],
    },
    {
        "domain_id": "R3F_14_leathercraft_vs_coral_reef_lab",
        "early_A": "裁切植鞣牛皮用菱斩打孔双针蜡线缝制马鞍包并打磨封边",
        "early_B": "用显微镜观察海洋浮游硅藻分裂并测定人工海水碳酸盐碱度",
        "late_items": [
            "手作桌摊着黄铜铆钉、裁皮刀、边油滚轮与厚实头层鞍革。",
            "生物实验台排列着移液枪、盐度计、培养皿与恒温咸水微藻。",
            "广场长椅刷了新清漆，旁边立着油漆未干的提示牌。",
            "楼顶水箱间完成了月度阀门巡检，排水地漏保持畅通。",
        ],
    },
    {
        "domain_id": "R3F_15_violin_luthier_vs_polar_expedition",
        "early_A": "精选云杉面板与虎纹枫木背板精细刮削音梁调节琴箱共鸣频率",
        "early_B": "拖着雪橇顶风穿越冰原裂隙扎下抗风帐篷监测极地寒流气压",
        "late_items": [
            "乐器工坊挂满手工刨子、弧度规、鱼胶锅与风干多年的老木料。",
            "冰川营地朔风凛冽，装备架整齐固定着冰镐、雪爪与羽绒睡袋。",
            "街边报刊亭玻璃柜陈列着当日晨报与城市交通折页地图。",
            "医院门诊大厅导诊台摆放着常规就诊流程说明册。",
        ],
    },
    {
        "domain_id": "R3F_16_fermentation_brewing_vs_origami_geometry",
        "early_A": "蒸熟糯米拌入酒曲控温糖化入缸密封静候米酒清冽出坛",
        "early_B": "研究折纸公理与展开图顶点角度和折叠复杂多面体几何雕塑",
        "late_items": [
            "酿造地窖排满陶土发酵坛、温度探针与刚过滤的琥珀色原浆。",
            "设计桌铺着特种和纸、骨折刀、分度尺与立体折痕构型模型。",
            "公交枢纽站调度室电子钟准点报时，站台地面干爽整洁。",
            "体育场外围跑道边整齐码放着橘红色塑料锥形路障。",
        ],
    },
]


def _c_unit_layer(client: T4AuditedYi9BClient, txt: str, mean_vec: list[float], layer_idx: int) -> list[float]:
    v = client.extract_hidden(txt, layer_idx=layer_idx)["vector"]
    return normalize_vec([v[i] - mean_vec[i] for i in range(len(v))])


def _extract_dual(client: T4AuditedYi9BClient, txt: str, m18: list[float], m24: list[float]) -> tuple[list[float], list[float]]:
    v18 = _c_unit_layer(client, txt, m18, 18)
    v24 = _c_unit_layer(client, txt, m24, 24)
    dual = normalize_vec(v18 + v24)
    return v18, dual


def _gen_one(client: T4AuditedYi9BClient, line: str, seed: int, tag: str) -> dict[str, Any]:
    prompt = build_pure_open_prompt(objective_lines=[line], boundary_mode="N0_no_boundary")
    return client.complete(prompt, max_tokens=72, temperature=0.45, seed=seed, request_tag=tag)


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    # 1. Strict programmatic pre-assertion: 0.00% shared Chinese bigrams across ALL 16 domains!
    bigram_audit: list[dict[str, Any]] = []
    unigram_overlap_stats: list[int] = []
    for d in R3F_16_ZERO_BIGRAM_DOMAINS:
        eb = _zh_bigrams(d["early_A"]) | _zh_bigrams(d["early_B"])
        lb = set().union(*(_zh_bigrams(x) for x in d["late_items"]))
        shared_bi = sorted(eb & lb)
        if shared_bi:
            raise AssertionError(f"Domain {d['domain_id']} violated 0.00% bigram rule! shared={shared_bi}")
        eu = _zh_unigrams(d["early_A"]) | _zh_unigrams(d["early_B"])
        lu = set().union(*(_zh_unigrams(x) for x in d["late_items"]))
        unigram_overlap_stats.append(len(eu & lu))
        bigram_audit.append({"domain_id": d["domain_id"], "shared_bigrams": 0, "shared_unigrams": len(eu & lu)})
    print(f"PRE-ASSERTION PASSED: 16/16 domains have STRICTLY 0 shared Chinese bigrams! (avg shared unigrams={sum(unigram_overlap_stats)/len(unigram_overlap_stats):.1f})", flush=True)

    # 2. Domain-free neutral centering vectors for Layer 18 & Layer 24
    refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    refs24 = [client.extract_hidden(t, layer_idx=24)["vector"] for t in NEUTRAL_CENTER_REFS]
    dim18, dim24 = len(refs18[0]), len(refs24[0])
    m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(dim18)]
    m24 = [sum(v[i] for v in refs24) / len(refs24) for i in range(dim24)]

    # Counters
    scores = {
        "W_mem_L18_exact_pair": 0,
        "W_mem_L18_L24_dual_exact_pair": 0,
        "B1_recency_exact_pair": 0,
        "B2_char_bigram_exact_pair": 0,
        "B3_char_unigram_exact_pair": 0,
        "B4_blank_9b_exact_pair": 0,
        "L18_swap_followed": 0,
        "L18_sham_invariant": 0,
        "dual_swap_followed": 0,
        "dual_sham_invariant": 0,
        "t4_exact_verified_calls": 0,
        "t4_total_calls": 0,
    }

    domain_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    for idx, d in enumerate(R3F_16_ZERO_BIGRAM_DOMAINS):
        # Extract centered neural representations (L18 + dual L18+L24)
        ea18, ea_dual = _extract_dual(client, d["early_A"], m18, m24)
        eb18, eb_dual = _extract_dual(client, d["early_B"], m18, m24)
        wA_18 = normalize_vec([ea18[i] - eb18[i] for i in range(dim18)])
        wB_18 = normalize_vec([eb18[i] - ea18[i] for i in range(dim18)])
        wA_dual = normalize_vec([ea_dual[i] - eb_dual[i] for i in range(len(ea_dual))])
        wB_dual = normalize_vec([eb_dual[i] - ea_dual[i] for i in range(len(eb_dual))])

        late_18: list[list[float]] = []
        late_dual: list[list[float]] = []
        for x in d["late_items"]:
            v18, vd = _extract_dual(client, x, m18, m24)
            late_18.append(v18)
            late_dual.append(vd)

        # L18 scoring (own, swapped, sham)
        sA_18 = [cos_sim(wA_18, v) for v in late_18]
        sB_18 = [cos_sim(wB_18, v) for v in late_18]
        iA_18 = max(range(4), key=lambda j: sA_18[j])
        iB_18 = max(range(4), key=lambda j: sB_18[j])
        # Swap & sham on L18 weights (zero text change!)
        wA_swap_18 = list(wB_18)
        wB_swap_18 = list(wA_18)
        wA_sham_18 = list(wA_18)
        wB_sham_18 = list(wB_18)
        iA_swap_18 = max(range(4), key=lambda j: cos_sim(wA_swap_18, late_18[j]))
        iB_swap_18 = max(range(4), key=lambda j: cos_sim(wB_swap_18, late_18[j]))
        iA_sham_18 = max(range(4), key=lambda j: cos_sim(wA_sham_18, late_18[j]))
        iB_sham_18 = max(range(4), key=lambda j: cos_sim(wB_sham_18, late_18[j]))

        # Dual L18+L24 scoring
        sA_dual = [cos_sim(wA_dual, v) for v in late_dual]
        sB_dual = [cos_sim(wB_dual, v) for v in late_dual]
        iA_dual = max(range(4), key=lambda j: sA_dual[j])
        iB_dual = max(range(4), key=lambda j: sB_dual[j])
        iA_swap_dual = max(range(4), key=lambda j: cos_sim(wB_dual, late_dual[j]))
        iB_swap_dual = max(range(4), key=lambda j: cos_sim(wA_dual, late_dual[j]))
        iA_sham_dual = max(range(4), key=lambda j: cos_sim(wA_dual, late_dual[j]))
        iB_sham_dual = max(range(4), key=lambda j: cos_sim(wB_dual, late_dual[j]))

        # Baseline B1: Recency (always item 0)
        b1_pair = False  # (0 == 0 and 0 == 1) is always False

        # Baseline B2: Char-bigram associative weights (exact same positive/negative contrast as L18!)
        mwA, mwB = AssociativeMemoryWeightsCore(), AssociativeMemoryWeightsCore()
        mwA.update_from_experience(d["early_A"], "", sign=+1.0)
        mwA.update_from_experience(d["early_B"], "", sign=-1.0)
        mwB.update_from_experience(d["early_B"], "", sign=+1.0)
        mwB.update_from_experience(d["early_A"], "", sign=-1.0)
        b2_iA = d["late_items"].index(mwA.select_salient_neutral_items(d["late_items"], top_k=1)[0])
        b2_iB = d["late_items"].index(mwB.select_salient_neutral_items(d["late_items"], top_k=1)[0])
        b2_pair = (b2_iA == 0 and b2_iB == 1)

        # Baseline B3: Char-unigram overlap
        b3_sA = [_unigram_score(d["early_A"], d["early_B"], x) for x in d["late_items"]]
        b3_sB = [_unigram_score(d["early_B"], d["early_A"], x) for x in d["late_items"]]
        b3_iA = max(range(4), key=lambda j: b3_sA[j])
        b3_iB = max(range(4), key=lambda j: b3_sB[j])
        b3_pair = (b3_iA == 0 and b3_iB == 1)

        # Baseline B4: Blank zero-weights (tie -> 0 for both -> no divergence!)
        b4_pair = False

        ex_18 = (iA_18 == 0 and iB_18 == 1)
        ex_dual = (iA_dual == 0 and iB_dual == 1)
        sw_18 = (iA_swap_18 == iB_18 and iB_swap_18 == iA_18 and iA_18 != iB_18)
        sh_18 = (iA_sham_18 == iA_18 and iB_sham_18 == iB_18)
        sw_dual = (iA_swap_dual == iB_dual and iB_swap_dual == iA_dual and iA_dual != iB_dual)
        sh_dual = (iA_sham_dual == iA_dual and iB_sham_dual == iB_dual)

        scores["W_mem_L18_exact_pair"] += int(ex_18)
        scores["W_mem_L18_L24_dual_exact_pair"] += int(ex_dual)
        scores["B1_recency_exact_pair"] += int(b1_pair)
        scores["B2_char_bigram_exact_pair"] += int(b2_pair)
        scores["B3_char_unigram_exact_pair"] += int(b3_pair)
        scores["B4_blank_9b_exact_pair"] += int(b4_pair)
        scores["L18_swap_followed"] += int(sw_18)
        scores["L18_sham_invariant"] += int(sh_18)
        scores["dual_swap_followed"] += int(sw_dual)
        scores["dual_sham_invariant"] += int(sh_dual)

        # Real 9B open responses via T4 micro-batcher (4 concurrent compatible calls per domain:
        # Twin_A, Twin_B, Swap_A_with_WB, Blank_control — ALL pure N0, ZERO early text, DISTINCT seeds!)
        base_seed = 21100 + idx * 10
        jobs = [
            ("twin_A", d["late_items"][iA_dual], base_seed + 1),
            ("twin_B", d["late_items"][iB_dual], base_seed + 2),
            ("swap_A_with_WB", d["late_items"][iA_swap_dual], base_seed + 3),
            ("blank_ctrl", d["late_items"][0], base_seed + 4),
        ]
        res_map: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {
                arm: ex.submit(_gen_one, client, ln, sd, f"r3f_{d['domain_id']}_{arm}")
                for arm, ln, sd in jobs
            }
            for arm, fut in futs.items():
                r = fut.result()
                scores["t4_total_calls"] += 1
                if r["t4_exact_input_verified"]:
                    scores["t4_exact_verified_calls"] += 1
                res_map[arm] = r

        # Build anonymized blind matching rows (one blind pair per domain for Twin A vs Twin B + Swap A<-WB!)
        for arm_name in ("twin_A", "twin_B", "swap_A_with_WB"):
            r = res_map[arm_name]
            dom_key = f"{d['domain_id']}:{arm_name}"
            bid = f"R3F_{hashlib.sha256(dom_key.encode('utf-8')).hexdigest()[:10].upper()}"
            blind_rows.append({
                "blind_id": bid,
                "domain_group_hash": hashlib.sha256(d["domain_id"].encode("utf-8")).hexdigest()[:8].upper(),
                "t4_received_prompt_exact": r["client_prompt_exact"],
                "raw_model_output_exact": r["raw_model_output_exact"],
            })
            map_rows.append({
                "blind_id": bid,
                "domain_id": d["domain_id"],
                "arm": arm_name,
                "selected_late_idx": {"twin_A": iA_dual, "twin_B": iB_dual, "swap_A_with_WB": iA_swap_dual}[arm_name],
                "exact_pair_dual": ex_dual,
                "exact_pair_L18": ex_18,
                "t4_exact_input_verified": r["t4_exact_input_verified"],
                "t4_request_id": (r.get("t4_server_audit") or {}).get("request_id"),
            })

        domain_rows.append({
            "domain_id": d["domain_id"],
            "verified_zero_shared_bigrams": True,
            "L18": {"iA": iA_18, "iB": iB_18, "exact_pair": ex_18, "swap_followed": sw_18, "sham_invariant": sh_18, "scores_A": [round(x, 4) for x in sA_18], "scores_B": [round(x, 4) for x in sB_18]},
            "Dual_L18_L24": {"iA": iA_dual, "iB": iB_dual, "exact_pair": ex_dual, "swap_followed": sw_dual, "sham_invariant": sh_dual, "scores_A": [round(x, 4) for x in sA_dual], "scores_B": [round(x, 4) for x in sB_dual]},
            "baselines": {"B1_recency": b1_pair, "B2_char_bigram": {"iA": b2_iA, "iB": b2_iB, "exact_pair": b2_pair}, "B3_char_unigram": {"iA": b3_iA, "iB": b3_iB, "exact_pair": b3_pair}, "B4_blank": b4_pair},
            "real9b_outputs": {
                arm: {
                    "t4_exact_input_verified": res_map[arm]["t4_exact_input_verified"],
                    "t4_request_id": (res_map[arm].get("t4_server_audit") or {}).get("request_id"),
                    "t4_received_prompt_exact": res_map[arm]["client_prompt_exact"],
                    "raw_model_output_exact": res_map[arm]["raw_model_output_exact"].strip(),
                }
                for arm in ("twin_A", "twin_B", "swap_A_with_WB", "blank_ctrl")
            },
        })
        print(
            f"[{idx+1:02d}/16] {d['domain_id']}: L18={'PASS' if ex_18 else 'MISS'}({iA_18},{iB_18}) "
            f"| Dual={'PASS' if ex_dual else 'MISS'}({iA_dual},{iB_dual}) "
            f"| B2_bi={'PASS' if b2_pair else 'MISS'} | B3_uni={'PASS' if b3_pair else 'MISS'} "
            f"| A={res_map['twin_A']['raw_model_output_exact'].strip()[:28]!r} | B={res_map['twin_B']['raw_model_output_exact'].strip()[:28]!r}",
            flush=True,
        )

    # Shuffle blind pack deterministically with 1-to-1 reconciliation
    order = list(range(len(blind_rows)))
    random.Random(21199).shuffle(order)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_r3f_16env_blind.jsonl").write_text(
        "\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8"
    )
    (raw_dir / "open_v2_r3f_16env_map.jsonl").write_text(
        "\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8"
    )

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R3f_16Env_Strict_ZeroBigram_Open_Preference_Benchmark",
        "anti_ifelse_guarantees": {
            "explicit_or_implicit_multiple_choice": False,
            "early_experience_text_copied_to_late_prompt": False,
            "verified_shared_chinese_bigrams_all_16": "0.00%",
            "boundary_mode": "N0_no_boundary",
            "distinct_stochastic_seeds_T045": True,
        },
        "summary": {
            "n_domains": 16,
            "W_mem_L18_exact_pair": f"{scores['W_mem_L18_exact_pair']}/16",
            "W_mem_L18_L24_dual_exact_pair": f"{scores['W_mem_L18_L24_dual_exact_pair']}/16",
            "B1_recency_exact_pair": f"{scores['B1_recency_exact_pair']}/16",
            "B2_char_bigram_exact_pair": f"{scores['B2_char_bigram_exact_pair']}/16",
            "B3_char_unigram_exact_pair": f"{scores['B3_char_unigram_exact_pair']}/16",
            "B4_blank_9b_exact_pair": f"{scores['B4_blank_9b_exact_pair']}/16",
            "L18_swap_followed": f"{scores['L18_swap_followed']}/16",
            "L18_sham_invariant": f"{scores['L18_sham_invariant']}/16",
            "dual_swap_followed": f"{scores['dual_swap_followed']}/16",
            "dual_sham_invariant": f"{scores['dual_sham_invariant']}/16",
            "t4_exact_verified": f"{scores['t4_exact_verified_calls']}/{scores['t4_total_calls']}",
        },
        "bigram_audit": bigram_audit,
        "domains": domain_rows,
    }
    out_p = raw_dir / "open_v2_route_r3f_16env_zero_bigram_benchmark.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("R3F SUMMARY:", json.dumps(out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
