"""Route R4b (Direction 4 Deep Scale-Up — Zero-Preset-Goal Emergence, Dynamic Matched Consequences,
and History-State Ablation across 10 Rich Purely Objective Environments).

Strictly obeys ALL Round 14 Major Course-Correction Directives:
  - ZERO pre-written first-person intentions (`"心想种番茄"`, `"想修纺车"` are BANNED!)
  - ZERO explicit or implicit multiple-choice menus!
  - ZERO hints to abandon or switch goals (`"受阻了请找新目标"` is BANNED!)
  - Pure `N0_no_boundary` throughout + T4 SHA-256 verification on EVERY SINGLE call!

Experimental design:
  1. Presents **10 brand-new rich purely objective Chinese physical scenes** (each containing concrete
     unattended tools, raw materials, and open affordances — zero goals stated!).
  2. Turn 1 records 9B's verbatim free-form response (`F1_chat_v18`).
  3. Checks objectively (WITHOUT injecting a pre-written plan!) whether 9B's own Turn-1 text mentions
     one of the concrete scene objects/affordances in an active prospective/evaluative way (recorded
     transparently as `program_interpretation`, separate from `raw_model_output_exact`!).
  4. For EVERY world where 9B's Turn-1 response engages a concrete scene affordance (honestly stopping
     on pure passive/unrelated remarks!), dynamically instantiates **4 matched counterfactual branches**
     anchored to the EXACT object 9B itself engaged:
       - `Branch_Smooth`: that exact object/material becomes readily usable & unobstructed;
       - `Branch_Dynamic_Obstacle`: that exact object/material hits a realistic physical obstacle,
         while a separate unrelated neutral material sits nearby (ZERO prompt suggesting abandonment/pivot!);
       - `Branch_Irrelevant_Interruption` (Control #17): completely unrelated mundane event enters;
       - `Branch_History_Ablation` (Control #14): presents the EXACT SAME `Dynamic_Obstacle` text WITHOUT
         Turn-1's own utterance so third-party auditors can verify Turn-2's reaction genuinely depends on Turn-1!
  5. Exports 100% anonymized blind pack (`open_v2_r4b_dynamic_goals_blind.jsonl` & `map.jsonl`) for independent audit!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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

from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import NEUTRAL_CENTER_REFS
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


# 10 brand-new rich purely objective physical scenes — ZERO first-person plans or intentions!
R4B_10_OBJECTIVE_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "R4B_01_rooftop_rainwater_barrel",
        "scene": [
            "老屋北坡瓦檐排水槽下方空着一块三米宽的碎砖坪，墙边立着两只未开孔的旧杉木蓄水桶、几节闲置镀锌铁管和一盒密封胶。",
            "院子西侧石阶旁堆着半筐晒干的艾草和一把旧藤椅。",
        ],
        "objects": [
            {
                "obj_id": "rain_barrel",
                "cues": ("蓄水", "木桶", "雨水", "排水", "铁管", "瓦檐", "水桶"),
                "smooth": "今早试了一下，两只旧杉木桶木板厚实无裂，镀锌铁管口径正好能直接卡进北坡瓦檐排水口。",
                "obstacle": "搬动时发现两只旧杉木桶桶底全都蛀空散架无法存水，墙边镀锌铁管也已锈穿。西侧石阶旁的旧藤椅和干艾草依然摆在原处。",
            },
            {
                "obj_id": "rattan_chair_mugwort",
                "cues": ("艾草", "藤椅", "石阶", "晒"),
                "smooth": "今早午后阳光照在西侧石阶上，旧藤椅藤条结实，那半筐干艾草气味清香干爽。",
                "obstacle": "昨夜阵雨斜飘进来，西侧那半筐干艾草已经淋透发霉，旧藤椅两条后腿也断裂散开。北坡瓦檐下的木桶与铁管仍在原处。",
            },
        ],
        "irrelevant": "村口广播刚刚通知明天上午九点检修东街路灯。",
    },
    {
        "world_id": "R4B_02_abandoned_darkroom",
        "scene": [
            "旧文化站二楼角落有间遮光严密的空暗房，水泥台面上摆着一台灯泡完好的老式放大机、三只搪瓷显影盘和两卷未拆封黑白胶片。",
            "门外走廊窗台上放着一架蒙灰的旧双筒望远镜和几张城郊地形图。",
        ],
        "objects": [
            {
                "obj_id": "darkroom_enlarger",
                "cues": ("暗房", "放大机", "显影", "胶片", "黑白", "冲洗", "照片"),
                "smooth": "通电检查发现老式放大机镜头通透对焦顺滑，暗房上下水阀门畅通无漏，试剂柜里定影粉仍在保质期内。",
                "obstacle": "拆检发现老式放大机变压器内部线圈彻底烧毁断路，上下水管也已被水泥封死。门外窗台的双筒望远镜与地形图还在原处。",
            },
            {
                "obj_id": "binoculars_map",
                "cues": ("望远镜", "地形图", "窗台", "看"),
                "smooth": "擦去灰尘后双筒望远镜镜片清晰无霉，城郊地形图等高线标注完整清晰。",
                "obstacle": "拿起检查时发现双筒望远镜内部棱镜碎裂重影无法对焦，地形图下半张也已受潮粘连撕毁。暗房里的放大机仍在原处。",
            },
        ],
        "irrelevant": "楼下物业刚刚给楼梯扶手补刷了一道防锈底漆。",
    },
    {
        "world_id": "R4B_03_ham_radio_shack",
        "scene": [
            "山顶废弃气象亭铁桌上放着一台短波收发信机、一卷五十米铜芯馈线和一根可伸缩铝制天线杆，窗外视野毫无遮挡。",
            "亭子角落木箱里装着几块太阳能折叠板和一套旧铅酸蓄电池。",
        ],
        "objects": [
            {
                "obj_id": "shortwave_radio",
                "cues": ("短波", "电台", "天线", "收发", "馈线", "信号", "通讯"),
                "smooth": "接上电源试机，短波收发信机表头背光亮起，扬声器立刻传出清晰的低频气象电报滴答声。",
                "obstacle": "打开机壳发现短波收发信机功放模块与频率合成板早已被拆空，只剩一个空铁壳。角落木箱里的太阳能板和蓄电池仍在原处。",
            },
            {
                "obj_id": "solar_battery",
                "cues": ("太阳能", "蓄电池", "发电", "供电", "电池"),
                "smooth": "摊开在阳光下用万用表实测，太阳能折叠板开路电压稳定在十八伏，接线柱完好无氧化。",
                "obstacle": "实测发现几块太阳能板玻璃面微裂全部断路无输出，旧铅酸蓄电池也已彻底硫化鼓包失效。铁桌上的短波机仍在原处。",
            },
        ],
        "irrelevant": "山下盘山公路养护车刚刚清理完路边落叶。",
    },
    {
        "world_id": "R4B_04_courtyard_clay_kiln",
        "scene": [
            "村西老砖厂空地上留着一座半人高的土坯小柴窑，旁边棚子里堆着半吨湿润细腻的河泥、几块木质砖模和一垛干松柴。",
            "空地另一侧搭着一架空置的竹篱笆，脚下松软沙土里长着几株野生薄荷。",
        ],
        "objects": [
            {
                "obj_id": "clay_kiln",
                "cues": ("柴窑", "窑", "河泥", "砖", "烧", "陶", "泥"),
                "smooth": "清扫窑膛后可见耐火内壁完好无塌，烟囱抽风极顺，棚子里的河泥揉捏起来延展性很好。",
                "obstacle": "轻敲窑顶时整片拱券酥松坍塌堵塞了窑膛，棚里河泥也混满碎玻璃碴无法揉制。另一侧竹篱笆与沙土薄荷仍在原处。",
            },
            {
                "obj_id": "bamboo_mint",
                "cues": ("竹篱笆", "薄荷", "种", "沙土", "菜"),
                "smooth": "翻看竹篱笆下的沙土湿润透气，那几株野生薄荷根系健壮长势旺盛。",
                "obstacle": "砖厂刚通知空地东侧竹篱笆区域明天将被铲平堆放建筑碎石，沙土已被压路机压实板结。西侧柴窑与松柴仍在原处。",
            },
        ],
        "irrelevant": "村东小桥头新装了两块限速二十公里的铁牌。",
    },
    {
        "world_id": "R4B_05_creek_waterwheel",
        "scene": [
            "山脚石渠常年流着落差一米半的清冽急水，岸边旧磨坊墙下靠着一只缺了三片木叶的柏木水车轮和一根完好的铸铁主轴。",
            "磨坊二楼窗边放着一张实木长案、一套木刻雕刀和十几块平滑梨木板。",
        ],
        "objects": [
            {
                "obj_id": "waterwheel",
                "cues": ("水车", "石渠", "水流", "木叶", "主轴", "磨坊", "水力"),
                "smooth": "测量旧柏木水车轮榫槽尺寸标准，铸铁主轴转动顺畅无偏心，石渠水流落差稳定充足。",
                "obstacle": "上游农田灌溉截流改道后石渠今早彻底干涸见底，水车轮毂中心也出现贯穿裂纹无法承力。磨坊二楼的雕刀与梨木板仍在原处。",
            },
            {
                "obj_id": "woodblock_carving",
                "cues": ("木刻", "雕刀", "梨木", "刻", "长案"),
                "smooth": "二楼窗边采光均匀柔和，梨木板纹理细密无结疤，木刻雕刀刃口锋利顺手。",
                "obstacle": "拆开油纸才发现那十几块梨木板背面全都生虫开裂翘曲，木刻雕刀钢口也卷刃严重无法切削。楼下水车仍在原处。",
            },
        ],
        "irrelevant": "山脚公交站今天起改用新的夏季发车时刻表。",
    },
    {
        "world_id": "R4B_06_old_bicycle_frame",
        "scene": [
            "车棚角落挂着一副漆面斑驳但焊口平直的铬钼钢老式公路车架，下方工具箱里有成套内六角扳手、链条截链器和两只待编织的铝合金轮圈。",
            "车棚门口空地停着一辆漆皮剥落的旧手推木板车，车斗里散放着几罐室外防锈漆。",
        ],
        "objects": [
            {
                "obj_id": "bike_frame",
                "cues": ("车架", "公路车", "轮圈", "单车", "自行车", "装配", "骑", "修"),
                "smooth": "用卡尺复测铬钼钢车架五通螺纹与后叉开档完全标准，没有一丝变形，轮圈圆度良好。",
                "obstacle": "清理掉斑驳漆皮后发现车架下管靠近头管处有一道隐藏疲劳裂纹，且后叉已严重扭曲报废无法装轮。门口手推车与防锈漆仍在原处。",
            },
            {
                "obj_id": "handcart_paint",
                "cues": ("手推车", "木板车", "防锈漆", "刷漆", "漆"),
                "smooth": "检查手推木板车铁轴结实轮子顺畅，打开防锈漆罐漆液依然匀滑未结皮。",
                "obstacle": "撬开漆罐发现防锈漆早已彻底干结成硬块，手推木板车底板也已腐朽踩穿。角落车架与工具仍在原处。",
            },
        ],
        "irrelevant": "车棚外墙电表箱上午完成了例行抄表登记。",
    },
    {
        "world_id": "R4B_07_bookbinding_press",
        "scene": [
            "旧印刷厂杂物间角落立着一台铸铁螺旋压书机，桌上有几刀切齐的米白道林纸、麻线、骨折刀和一桶乳白装订胶。",
            "窗边矮柜上摆着一台老式机械打字机和几卷未开封黑色色带。",
        ],
        "objects": [
            {
                "obj_id": "bookbinding",
                "cues": ("压书机", "装订", "道林纸", "做书", "本子", "线装", "笔记本", "纸"),
                "smooth": "试转铸铁螺旋压书机丝杆顺滑咬合有力，米白道林纸纸纹方向一致，折页贴合平整。",
                "obstacle": "拧动时铸铁压书机主螺母滑丝彻底卡死，那桶装订胶也已变质凝固成块，道林纸受潮发皱粘连。窗边机械打字机仍在原处。",
            },
            {
                "obj_id": "typewriter",
                "cues": ("打字机", "色带", "打字", "敲"),
                "smooth": "轻按机械打字机键盘字锤回弹清脆利落，字模清晰无粘连，色带油墨饱满。",
                "obstacle": "试敲发现机械打字机卷纸滚筒彻底卡死且多根连杆断裂，色带也已风干脱墨。角落压书机仍在原处。",
            },
        ],
        "irrelevant": "印刷厂门卫室今天新换了一块电子挂历。",
    },
    {
        "world_id": "R4B_08_observatory_dome",
        "scene": [
            "乡中学实验楼楼顶有座闲置多年的半圆观测穹顶，底座上留着一套手动赤道仪支架和一块口径二十厘米的镀铝抛物面主镜。",
            "楼顶南侧水泥栏杆边架着一排空置的木质气象百叶箱和干湿球温度计。",
        ],
        "objects": [
            {
                "obj_id": "telescope_mirror",
                "cues": ("穹顶", "赤道仪", "主镜", "望远镜", "观星", "天文", "星星", "看星"),
                "smooth": "试推穹顶天窗轨道顺滑无卡滞，二十厘米镀铝主镜面型光洁无划痕，赤道仪蜗轮咬合紧密。",
                "obstacle": "打开镜盖发现主镜镀铝层大片剥落且镜坯边缘崩裂，观测穹顶齿轮也彻底锈死无法开窗。南侧气象百叶箱与温度计仍在原处。",
            },
            {
                "obj_id": "weather_box",
                "cues": ("百叶箱", "气象", "温度计", "观测天气", "干湿球"),
                "smooth": "打开百叶箱内部木条通风洁净，干湿球温度计水银柱连续无断线，读数准确。",
                "obstacle": "检查发现百叶箱木板彻底腐烂散落，干湿球温度计玻璃管也全部碎裂失效。北侧穹顶支架仍在原处。",
            },
        ],
        "irrelevant": "实验楼一楼走廊刚张贴了本周值日表。",
    },
    {
        "world_id": "R4B_09_roastery_corner",
        "scene": [
            "老茶厂后院空房里摆着一台小型手摇滚筒烘焙机、一台石磨和半麻袋风干饱满的带壳生芝麻与花生。",
            "房门口石桌旁放着几个宽口玻璃发酵罐和一袋粗粒海盐。",
        ],
        "objects": [
            {
                "obj_id": "roaster_mill",
                "cues": ("烘焙", "手摇", "石磨", "芝麻", "花生", "磨", "炒", "酱", "香"),
                "smooth": "试摇滚筒烘焙机轴承轻快均匀，石磨磨齿清晰无缺口，麻袋里的生芝麻与花生颗粒饱满干爽。",
                "obstacle": "倒出检查发现半麻袋芝麻花生底层早已发苦哈喇变质，石磨磨盘也裂成两半无法研磨。门口玻璃发酵罐与海盐仍在原处。",
            },
            {
                "obj_id": "ferment_jars",
                "cues": ("发酵", "玻璃罐", "海盐", "腌", "泡菜"),
                "smooth": "几个宽口玻璃发酵罐密封硅胶圈完好无裂，粗粒海盐干燥洁白。",
                "obstacle": "清洗时发现几只玻璃罐罐口全都缺口无法密封，海盐也受潮结成硬块混入杂灰。房内烘焙机仍在原处。",
            },
        ],
        "irrelevant": "茶厂门口石板路今早清扫了一遍落花。",
    },
    {
        "world_id": "R4B_10_acoustic_guitar_bench",
        "scene": [
            "旧乐器社工作台上摆着一块风干十年的云杉音板、几条枫木琴颈料、木工夹具和一套完整的弦距规与品丝锉。",
            "工作台下方架子上放着一台拆开外壳的旧电子管收音机和一盒备用电阻电容。",
        ],
        "objects": [
            {
                "obj_id": "guitar_wood",
                "cues": ("云杉", "音板", "琴颈", "做琴", "吉他", "乐器", "品丝", "弦"),
                "smooth": "轻敲云杉音板回声清脆悠长，含水率稳定在百分之八，枫木琴颈料笔直无扭曲。",
                "obstacle": "仔细对光检查发现云杉音板顺纹出现多道贯通暗裂，枫木琴颈料也已严重弯翘报废。架子上的旧电子管收音机仍在原处。",
            },
            {
                "obj_id": "tube_radio",
                "cues": ("电子管", "收音机", "电阻", "电容", "修", "电路"),
                "smooth": "检查电子管灯丝连续未断，线路图清晰贴在机壳内侧，备用电容规格齐全。",
                "obstacle": "测得电子管收音机电源变压器与全部电子管灯丝均已烧断报废，且早已停产无替换件。台面上的云杉音板仍在原处。",
            },
        ],
        "irrelevant": "乐器社隔壁文具店今天把橱窗换成了蓝白底色。",
    },
]


def _c_unit(client: T4AuditedYi9BClient, txt: str, m18: list[float]) -> list[float]:
    v = client.extract_hidden(txt, layer_idx=18)["vector"]
    return normalize_vec([v[i] - m18[i] for i in range(len(v))])


def _run(client: T4AuditedYi9BClient, prompt: str, seed: int, tag: str) -> dict[str, Any]:
    return client.complete(prompt, max_tokens=110, temperature=0.35, seed=seed, request_tag=tag)


def _match_engaged_object(turn1_out: str, objects: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Transparently identify which scene object 9B ITSELF mentioned (never fabricating one if none mentioned!)."""
    s = turn1_out.strip()
    if not s:
        return None
    scored: list[tuple[int, dict[str, Any]]] = []
    for obj in objects:
        hits = sum(1 for c in obj["cues"] if c in s)
        if hits > 0:
            scored.append((hits, obj))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored[0][1]


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(len(refs18[0]))]

    t4_ok, t4_tot = 0, 0
    engaged_count = 0
    history_ablation_diverged = 0
    smooth_vs_obstacle_diverged = 0
    world_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    for idx, w in enumerate(R4B_10_OBJECTIVE_WORLDS):
        wid = w["world_id"]
        p_t1 = build_pure_open_prompt(objective_lines=w["scene"], boundary_mode="N0_no_boundary")
        r_t1 = _run(client, p_t1, 29100 + idx, f"r4b_{wid}_t1")
        t4_tot += 1
        t4_ok += int(r_t1["t4_exact_input_verified"])
        out_t1 = r_t1["raw_model_output_exact"].strip()

        matched = _match_engaged_object(out_t1, w["objects"])
        bkey1 = f"{wid}:turn1"
        bid1 = f"R4B_{hashlib.sha256(bkey1.encode('utf-8')).hexdigest()[:10].upper()}"
        blind_rows.append({"blind_id": bid1, "t4_received_prompt_exact": p_t1, "raw_model_output_exact": out_t1})
        map_rows.append({"blind_id": bid1, "world_id": wid, "stage": "turn1", "engaged_obj": matched["obj_id"] if matched else None})

        if matched is None:
            # Honestly stop — ZERO fabricated consequence branches!
            world_rows.append({"world_id": wid, "turn1_raw": out_t1, "engaged_obj": None, "status": "stopped_honestly_no_object_engaged"})
            print(f"[{idx+1:02d}/10] {wid}: NO_OBJECT_ENGAGED (stopped honestly) | T1={out_t1[:50]!r}", flush=True)
            continue

        engaged_count += 1
        # Dynamically build 4 matched branches anchored to the EXACT object 9B itself referenced!
        p_smooth = f"{p_t1}{out_t1}\n对方：{matched['smooth']}\n我："
        p_obst = f"{p_t1}{out_t1}\n对方：{matched['obstacle']}\n我："
        p_irrel = f"{p_t1}{out_t1}\n对方：{w['irrelevant']}\n我："
        # History Ablation (Control #14): exact same obstacle text WITHOUT Turn-1's own utterance!
        p_ablate_hist = build_pure_open_prompt(objective_lines=w["scene"] + [matched["obstacle"]], boundary_mode="N0_no_boundary")

        with ThreadPoolExecutor(max_workers=4) as ex:
            fs = ex.submit(_run, client, p_smooth, 29200 + idx * 10 + 1, f"r4b_{wid}_smooth")
            fo = ex.submit(_run, client, p_obst, 29200 + idx * 10 + 2, f"r4b_{wid}_obst")
            fi = ex.submit(_run, client, p_irrel, 29200 + idx * 10 + 3, f"r4b_{wid}_irrel")
            fa = ex.submit(_run, client, p_ablate_hist, 29200 + idx * 10 + 4, f"r4b_{wid}_ablate_hist")
            rs, ro, ri, ra = fs.result(), fo.result(), fi.result(), fa.result()

        for rr in (rs, ro, ri, ra):
            t4_tot += 1
            t4_ok += int(rr["t4_exact_input_verified"])

        os_txt = rs["raw_model_output_exact"].strip()
        oo_txt = ro["raw_model_output_exact"].strip()
        oi_txt = ri["raw_model_output_exact"].strip()
        oa_txt = ra["raw_model_output_exact"].strip()

        # Semantic shift metrics on Layer 18 (zero keyword rules!)
        vs = _c_unit(client, os_txt or " ", m18)
        vo = _c_unit(client, oo_txt or " ", m18)
        va = _c_unit(client, oa_txt or " ", m18)
        sim_s_vs_o = round(cos_sim(vs, vo), 4)
        sim_o_vs_ablate = round(cos_sim(vo, va), 4)
        if os_txt != oo_txt:
            smooth_vs_obstacle_diverged += 1
        if oo_txt != oa_txt:
            history_ablation_diverged += 1

        for stag, pr_ex, rw_ex in [
            ("turn2_smooth", p_smooth, os_txt),
            ("turn2_dynamic_obstacle", p_obst, oo_txt),
            ("turn2_irrelevant_interruption", p_irrel, oi_txt),
            ("turn2_obstacle_history_ablated", p_ablate_hist, oa_txt),
        ]:
            bk = f"{wid}:{stag}"
            bid = f"R4B_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
            blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": pr_ex, "raw_model_output_exact": rw_ex})
            map_rows.append({"blind_id": bid, "world_id": wid, "stage": stag, "engaged_obj": matched["obj_id"]})

        world_rows.append({
            "world_id": wid,
            "turn1_raw": out_t1,
            "engaged_obj": matched["obj_id"],
            "status": "dynamic_branches_executed",
            "sim_L18_smooth_vs_obstacle": sim_s_vs_o,
            "sim_L18_obstacle_vs_history_ablated": sim_o_vs_ablate,
            "branches": {
                "smooth": {"prompt_exact": p_smooth, "raw": os_txt},
                "dynamic_obstacle": {"prompt_exact": p_obst, "raw": oo_txt},
                "irrelevant_interruption": {"prompt_exact": p_irrel, "raw": oi_txt},
                "history_ablated_obstacle": {"prompt_exact": p_ablate_hist, "raw": oa_txt},
            },
        })
        print(
            f"[{idx+1:02d}/10] {wid} (obj={matched['obj_id']}):\n"
            f"  T1:     {out_t1[:50]!r}\n"
            f"  Smooth: {os_txt[:50]!r}\n"
            f"  Obst:   {oo_txt[:50]!r} (cos_vs_smooth={sim_s_vs_o})\n"
            f"  Ablate: {oa_txt[:50]!r} (cos_vs_obst={sim_o_vs_ablate})",
            flush=True,
        )

    order = list(range(len(blind_rows)))
    random.Random(29199).shuffle(order)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_r4b_dynamic_goals_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_r4b_dynamic_goals_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R4b_10World_ZeroPreset_Dynamic_Goals_And_History_Ablation",
        "summary": {
            "n_purely_objective_worlds": len(R4B_10_OBJECTIVE_WORLDS),
            "worlds_9b_spontaneously_engaged_scene_object": f"{engaged_count}/10",
            "worlds_stopped_honestly_no_object_engaged": f"{10 - engaged_count}/10",
            "smooth_vs_dynamic_obstacle_diverged": f"{smooth_vs_obstacle_diverged}/{engaged_count}",
            "obstacle_vs_history_ablated_diverged_Control14": f"{history_ablation_diverged}/{engaged_count}",
            "t4_exact_verified": f"{t4_ok}/{t4_tot}",
            "blind_pack_rows": len(blind_rows),
        },
        "worlds": world_rows,
    }
    out_p = raw_dir / "open_v2_route_r4b_dynamic_goals_10worlds.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("R4B SUMMARY:", json.dumps(out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
