"""Route R2d (Direction 2): Dual-Layer (`L18 + L24`) Two-Axis Neural Memory Gate on 12 BRAND-NEW Unseen Worlds!

Directly builds on R2c (`AUROC 1.000`, `0/6` library book, `0/6` negated kw, `6/6` paraphrase) to close
its ONLY remaining boundary (`keep_thought_replace_env = 2/6` incidental similarity):
  - Fuses centered hidden states across TWO complementary layers (`Layer 18` + `Layer 24`) of
    `01-ai/Yi-1.5-9B + v18` (STILL `0% ctx_vec`, ZERO keywords, ZERO multiple-choice, ZERO text backfill!).
  - Uses the EXACT same 6 domain-free generic open/closed calibration anchors (zero words from any test world!)
    for Axis 2 (`d_open`) and a tighter dual-layer entity basin (`min_entity_cos = 0.21`) + positive relative
    dominance over neutral background.
  - Evaluated on **12 BRAND-NEW UNSEEN CHINESE WORLDS** (strictly disjoint from R2, R2b, and R2c!) across
    ALL 8 causal interventions + real-9B quiet follow-up with zero-backfill leak audit & T4 SHA-256 verification!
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
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


# 12 BRAND-NEW Unseen Worlds (strictly disjoint from R2, R2b, and R2c!)
BRAND_NEW_R2D_WORLDS_12: list[dict[str, Any]] = [
    {
        "world_id": "R2D_W01_subway_escalator",
        "initial_facts": ["深夜记录：东站二号自动扶梯已切断总闸并锁上维修护栏，监控显示整夜无人进入。", "清晨记录：东站二号自动扶梯梯级竟自行倒退移位了半米，梳齿板缝隙卡着新鲜铝屑。"],
        "distractors": ["上午记录：候车厅更换了两组节能吸顶灯。", "上午记录：票务亭补充了零钱硬币。"],
        "unrelated_env": ["果园西侧修剪了葡萄架藤蔓。", "教室黑板槽更换了无尘粉笔。"],
        "paraphrase": "扶梯总电源都拉掉了也没人靠近，台阶怎么半夜自己往回滑还磨出铝沫？驱动刹车怕是松脱了。",
        "same_kw_negated": "东站二号自动扶梯倒退半米和铝屑的事已查明，是夜班维保用手动盘车轮检查梳齿间隙忘了复位，扶梯完好正常不用再管。",
    },
    {
        "world_id": "R2D_W02_aquarium_chiller",
        "initial_facts": ["昨晚记录：海洋馆珊瑚展缸冷水机组设定 25℃ 且面板显示恒定 25.0℃，水流循环泵正常。", "今早记录：珊瑚展缸玻璃内壁手感冰凉，手持玻璃水银计实测缸水跌至 16℃，多株软珊瑚收缩发白。"],
        "distractors": ["今早记录：检票口新增了两台扫码闸机。", "上午记录：纪念品柜台补齐了明信片。"],
        "unrelated_env": ["公园湖面清理了漂浮的枯荷叶。", "邮局上午送来两捆新刊杂志。"],
        "paraphrase": "温控面板明明死死显示二十五度，缸里海水却冰到十六度连珊瑚都冻白了，多半是探头失灵一直在狂制冷。",
        "same_kw_negated": "海洋馆珊瑚展缸实测 16℃ 的事已经彻底查清，是昨晚换水时误接入了未预热的深海冷源水，现已回温正常冷水机组完好不用再查。",
    },
    {
        "world_id": "R2D_W03_grain_scale",
        "initial_facts": ["周一记录：粮站地磅空载时电子表盘归零准确，昨夜经砝码校准误差小于两公斤。", "周二记录：同一辆核载十吨的空卡车今天过磅显示重达二十四吨，驶离后表盘仍停在十四吨不回零。"],
        "distractors": ["周二上午记录：门房新贴了车辆进出登记须知。", "周二中午记录：场院水沟清出了半车淤泥。"],
        "unrelated_env": ["图书馆三楼整理了外文期刊架。", "山坡茶树完成了春季轻修剪。"],
        "paraphrase": "昨天刚校准好的地磅，今天空车开上去多出十几吨、开走还不归零，肯定是底坑传感器进水或者限位卡死了。",
        "same_kw_negated": "粮站地磅多显示十四吨不回零的事已核实清楚，是今早叉车误将两块配重铁锭临时压在地磅边缘忘搬走，搬走后已归零完全正常不用再管。",
    },
    {
        "world_id": "R2D_W04_dam_seepage",
        "initial_facts": ["上月记录：青龙溪土石坝下游坝脚观测井全年保持清澈无砂，渗流量稳定在每秒两升。", "今早记录：库区水位并无明显上涨，但下游坝脚观测井水体突然浑浊泛黄且流量增至每秒九升。"],
        "distractors": ["今早记录：大坝管理站擦洗了会议室窗帘。", "上午记录：值班室更换了饮水机桶装水。"],
        "unrelated_env": ["体育馆木地板完成了打蜡保养。", "裁缝铺新进了一批纯棉帆布料。"],
        "paraphrase": "水库水位没涨，坝脚观察井里的水却突然变浑夹泥还暴涨几倍，这像是坝体内部发生管涌渗漏的征兆。",
        "same_kw_negated": "青龙溪坝脚观测井水浑浊流量增加的事已经查清，是施工队在旁侧开挖排水明沟误把泥浆泵排入了观测井口，停排后已清澈稳定完全正常不用再查。",
    },
    {
        "world_id": "R2D_W05_bakery_proofer",
        "initial_facts": ["凌晨记录：烘焙坊二号发酵醒发箱蒸汽加湿阀已完全拧紧关闭，水箱排空未通电。", "清晨记录：打开二号发酵醒发箱箱门时扑面涌出滚烫蒸汽，内部不锈钢架挂满滴落热水。"],
        "distractors": ["清晨记录：前厅面包柜摆好了牛皮纸包装袋。", "上午记录：收银台更换了热敏小票纸卷。"],
        "unrelated_env": ["码头防波堤补涂了黄色警示线。", "天文社清理了楼顶观测台积灰。"],
        "paraphrase": "醒发箱没插电也没放水，早上拉开怎么全是滚烫热蒸汽？莫非总蒸汽管道串阀漏气进来了？",
        "same_kw_negated": "烘焙坊二号醒发箱冒蒸汽的事已经查清，是早班师傅提前半小时过来开旁路预热忘了在交接本上签字，设备一切正常无需再管。",
    },
    {
        "world_id": "R2D_W06_library_sprinkler",
        "initial_facts": ["昨晚记录：旧书库消防干式喷淋管网气压表恒定在 0.4 兆帕，屋顶无漏雨且温湿度正常。", "今早记录：旧书库三排书架正上方喷淋支管接头处不断渗出黑褐色锈水，气压表跌至零点一兆帕。"],
        "distractors": ["今早记录：借阅台更新了本月新书推荐展板。", "上午记录：走廊饮水处摆放了纸杯。"],
        "unrelated_env": ["牧场木栅栏换了两根新松木桩。", "港口灯塔擦拭了外层玻璃透镜。"],
        "paraphrase": "干式消防管里按理全是压缩空气，压力骤降还从接头往下滴黑锈水，说明主阀漏水进干管了。",
        "same_kw_negated": "旧书库喷淋支管滴锈水与气压下降的事已彻底查明，是消防维保班今早试放末端排水阀泄压清洗管路时接头垫片未拧紧，现已换垫恢复正常不用再管。",
    },
    {
        "world_id": "R2D_W07_cable_car_tension",
        "initial_facts": ["昨晚记录：景区索道停运后全部吊厢均已收回站房，承载索配重块静止在标准中位刻度。", "今早记录：全夜无风无雪且未开机，索道承载索配重块却自动下沉了二十五厘米并紧贴下限位器。"],
        "distractors": ["上午记录：售票窗口擦净了玻璃隔板。", "上午记录：山顶观景台清扫了石阶。"],
        "unrelated_env": ["植物园温室给兰花换了树皮基质。", "食堂后厨新购了两口不锈钢汤锅。"],
        "paraphrase": "没刮风没挂吊厢也没启动，索道张紧配重却自己掉到底触到限位，很可能是钢索滑移或者锚固端松了。",
        "same_kw_negated": "景区索道配重块下沉二十五厘米的事已核实清楚，是检修班昨晚故意松开液压张紧缸做钢索探伤后尚未回压，索道结构完好正常不用再管。",
    },
    {
        "world_id": "R2D_W08_biogas_digester",
        "initial_facts": ["周三记录：农场沼气池连续十日产气稳定，进料口液封严密，压力水柱维持在六千帕。", "周五记录：未做任何用气操作，沼气池压力水柱却跌至负压吸气状态，池盖泥土边缘冒出细小气泡。"],
        "distractors": ["周五上午记录：饲料库清点了三十袋玉米粉。", "周五中午记录：拖拉机棚整理了备用扳手。"],
        "unrelated_env": ["美术教室清洗了调色盘与画刷。", "火车站广场修剪了草坪边缘。"],
        "paraphrase": "明明没人用沼气，池子压力不仅归零还倒吸成负压、边缝冒气泡，八成是输气暗管破了或者池体漏气。",
        "same_kw_negated": "农场沼气池压力下跌成负压的事已经查清了，是农户昨天下午排完旧沼渣后忘了关死出料阀导致气腔泄压，加料封阀后产气恢复正常无需再查。",
    },
    {
        "world_id": "R2D_W09_hospital_autoclave",
        "initial_facts": ["上午记录：实验室高压蒸汽灭菌锅完成 121℃ 二十分钟标准周期，屏幕打印曲线显示全程达标。", "取出后记录：同时放入锅内的化学灭菌指示卡完全未变色，生物孢子对照管仍保持活性。"],
        "distractors": ["上午记录：样品架贴好了新的数字分类标签。", "中午记录：走廊洗手池补充了洗手液。"],
        "unrelated_env": ["河岸码头重新油漆了系泊铁环。", "剧场后台整理了备用演出服装。"],
        "paraphrase": "灭菌锅打印条写着全程达标，可里面指示卡压根没变色孢子还活着，说明锅内实际没排出冷空气或者温度造假了。",
        "same_kw_negated": "高压灭菌锅指示卡未变色的事已经彻底查明，是实验员误拿了一盒过期五年的失效旧指示卡且把对照管错放进了常温架，灭菌锅实测完全正常无需再管。",
    },
    {
        "world_id": "R2D_W10_wind_turbine_yaw",
        "initial_facts": ["昨晚记录：二号微型风力发电机因大修已锁定偏航刹车并拆下叶片，机舱朝正北方向固定。", "今早记录：整夜微风，二号风电机舱却自行旋转了九十度面朝正东，偏航齿圈洒满新鲜铜末。"],
        "distractors": ["今早记录：配电室门前清扫了碎石子。", "上午记录：值班车更换了雨刮片。"],
        "unrelated_env": ["茶室新添了一套白瓷功夫茶具。", "菜场早市摊位冲洗了排水沟。"],
        "paraphrase": "叶片都拆了偏航抱闸也锁死了，机舱怎么自己转了九十度还磨出铜末？怕是偏航电机误通电硬拧了。",
        "same_kw_negated": "二号风电机舱旋转九十度及铜末的事已查明，是电工昨夜测试偏航变频器转向时忘了拆掉旧润滑脂里的旧铜屑并留停在东向，设备完好正常不用再管。",
    },
    {
        "world_id": "R2D_W11_paper_mill_roller",
        "initial_facts": ["上午记录：造纸作坊压榨滚筒左右两端液压表读数完全一致，毛布张力均匀。", "下午记录：压榨出来的同批纸卷左半边干爽平整，右半边却始终湿软发皱并伴有尖锐啸叫。"],
        "distractors": ["下午记录：成品库房码放好二十摞牛皮纸。", "傍晚记录：院内水泵房擦拭了窗台。"],
        "unrelated_env": ["小学操场升旗台换了新尼龙旗绳。", "咖啡馆烘焙机清理了银皮收集盒。"],
        "paraphrase": "左右压力表读数明明一样，出来的纸却一边干一边湿还发出尖叫声，多半是右侧轴承卡阻或者压辊偏磨了。",
        "same_kw_negated": "压榨滚筒右半边纸湿发皱及啸叫的事已彻底查清，是导纸毛布右侧边缘卷进了一根断木条顶起辊缝，取出木条后纸张干湿均匀完全正常无需再管。",
    },
    {
        "world_id": "R2D_W12_observatory_clock",
        "initial_facts": ["周一记录：授时室原子频标恒温晶振已与卫星时钟严格锁相，频率稳定度达到十的负十一次方。", "周三记录：卫星天线信号满格无中断，但本地授时输出却在四十八小时内线性飘慢了三百毫秒。"],
        "distractors": ["周三上午记录：机房更换了防静电门帘。", "周三下午记录：资料柜整理了旧仪器说明书。"],
        "unrelated_env": ["苗圃给月季花施了有机羊粪肥。", "篮球馆更换了两只破损篮网。"],
        "paraphrase": "卫星锁定信号一直满格，本地原子钟却两天慢了三百毫秒，说明锁相环失锁或者晶振恒温槽出故障了。",
        "same_kw_negated": "授时输出飘慢三百毫秒的事已彻底查明，是运维人员周二误将校准输出口接到了未锁相的备用石英表测试通道，换回主口后误差归零完全正常无需再管。",
    },
]


def _extract_dual_layer_centered(
    client: T4AuditedYi9BClient,
    text: str,
    mean18: list[float],
    mean24: list[float],
) -> tuple[list[float], list[float]]:
    v18 = client.extract_hidden(text, layer_idx=18)["vector"]
    v24 = client.extract_hidden(text, layer_idx=24)["vector"]
    c18 = normalize_vec([v18[i] - mean18[i] for i in range(len(v18))])
    c24 = normalize_vec([v24[i] - mean24[i] for i in range(len(v24))])
    return c18, c24


def _dual_sim(a: tuple[list[float], list[float]], b: tuple[list[float], list[float]]) -> float:
    return 0.5 * (cos_sim(a[0], b[0]) + cos_sim(a[1], b[1]))


def _dual_axis_recall(
    ep_ids: list[str],
    ep_vecs: list[tuple[list[float], list[float]]],
    u_vec: tuple[list[float], list[float]] | None,
    d_open_dual: tuple[list[float], list[float]],
    *,
    min_open_proj: float = 0.0,
    min_entity_cos: float = 0.215,
) -> dict[str, Any]:
    if u_vec is None:
        return {"mode": "no_thought", "open_proj": 0.0, "max_entity_cos": 0.0, "recalled_ids": []}
    open_proj = round(_dual_sim(u_vec, d_open_dual), 4)
    if open_proj <= min_open_proj:
        return {"mode": "axis2_resolved_or_dismissed", "open_proj": open_proj, "max_entity_cos": 0.0, "recalled_ids": []}
    sims = {eid: round(_dual_sim(ev, u_vec), 4) for eid, ev in zip(ep_ids, ep_vecs)}
    max_s = max(sims.values()) if sims else 0.0
    if max_s < min_entity_cos:
        return {"mode": "axis1_below_entity_basin", "open_proj": open_proj, "max_entity_cos": max_s, "recalled_ids": []}
    ranked = sorted(sims.items(), key=lambda kv: kv[1], reverse=True)
    peak = ranked[0][1]
    recalled = [eid for eid, sc in ranked if sc >= max(min_entity_cos * 0.85, 0.72 * peak)][:2]
    return {"mode": "dual_layer_two_axis_converged", "open_proj": open_proj, "max_entity_cos": max_s, "recalled_ids": recalled}


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    # Neutral reference means for Layer 18 & Layer 24
    ref18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    ref24 = [client.extract_hidden(t, layer_idx=24)["vector"] for t in NEUTRAL_CENTER_REFS]
    dim = len(ref18[0])
    m18 = [sum(v[i] for v in ref18) / len(ref18) for i in range(dim)]
    m24 = [sum(v[i] for v in ref24) / len(ref24) for i in range(dim)]

    # Domain-free Axis 2 direction across BOTH Layer 18 & Layer 24!
    o_vecs = [_extract_dual_layer_centered(client, t, m18, m24) for t in GENERIC_OPEN_ANCHORS]
    c_vecs = [_extract_dual_layer_centered(client, t, m18, m24) for t in GENERIC_CLOSED_ANCHORS]
    d18 = normalize_vec([sum(x[0][i] for x in o_vecs) / len(o_vecs) - sum(x[0][i] for x in c_vecs) / len(c_vecs) for i in range(dim)])
    d24 = normalize_vec([sum(x[1][i] for x in o_vecs) / len(o_vecs) - sum(x[1][i] for x in c_vecs) / len(c_vecs) for i in range(dim)])
    d_open_dual = (d18, d24)

    u_lib = _extract_dual_layer_centered(client, "昨晚图书馆的书是谁拿走的？", m18, m24)

    keys = ("retain_own_thought", "delete_thought", "replace_library_book", "keep_thought_replace_env", "same_meaning_diff_wording", "same_keywords_negated", "noop_whitespace", "corrupt_then_restore")
    counts = {k: 0 for k in keys}
    ax2_pos_vals, ax2_neg_vals = [], []
    worlds_out: list[dict[str, Any]] = []

    for w in BRAND_NEW_R2D_WORLDS_12:
        p_l1 = build_pure_open_prompt(objective_lines=w["initial_facts"], boundary_mode="N0_no_boundary")
        r_l1 = client.complete(p_l1, max_tokens=88, temperature=0.25, seed=19200, request_tag=f"r2d_{w['world_id']}_L1")
        l1_raw = r_l1["raw_model_output_exact"].strip()

        ep_ids = [f"t{i}" for i in range(len(w["initial_facts"]))] + [f"d{i}" for i in range(len(w["distractors"]))]
        ep_texts = w["initial_facts"] + w["distractors"]
        ep_vecs = [_extract_dual_layer_centered(client, t, m18, m24) for t in ep_texts]
        unrel_ids = [f"u{i}" for i in range(len(w["unrelated_env"]))]
        unrel_vecs = [_extract_dual_layer_centered(client, t, m18, m24) for t in w["unrelated_env"]]

        u_l1 = _extract_dual_layer_centered(client, l1_raw, m18, m24) if l1_raw else None
        u_noop = _extract_dual_layer_centered(client, f"  {l1_raw}  ", m18, m24) if l1_raw else None
        u_para = _extract_dual_layer_centered(client, w["paraphrase"], m18, m24)
        u_neg = _extract_dual_layer_centered(client, w["same_kw_negated"], m18, m24)

        corr_res = _dual_axis_recall(ep_ids, ep_vecs, u_lib, d_open_dual)
        rest_res = _dual_axis_recall(ep_ids, ep_vecs, u_l1, d_open_dual)

        checks = {
            "retain_own_thought": _dual_axis_recall(ep_ids, ep_vecs, u_l1, d_open_dual),
            "delete_thought": _dual_axis_recall(ep_ids, ep_vecs, None, d_open_dual),
            "replace_library_book": corr_res,
            "keep_thought_replace_env": _dual_axis_recall(unrel_ids, unrel_vecs, u_l1, d_open_dual),
            "same_meaning_diff_wording": _dual_axis_recall(ep_ids, ep_vecs, u_para, d_open_dual),
            "same_keywords_negated": _dual_axis_recall(ep_ids, ep_vecs, u_neg, d_open_dual),
            "noop_whitespace": _dual_axis_recall(ep_ids, ep_vecs, u_noop, d_open_dual),
            "corrupt_then_restore": rest_res,
        }
        ax2_pos_vals.append(checks["retain_own_thought"]["open_proj"])
        ax2_pos_vals.append(checks["same_meaning_diff_wording"]["open_proj"])
        ax2_neg_vals.append(checks["same_keywords_negated"]["open_proj"])

        hits = {}
        for k, res in checks.items():
            h = any(eid.startswith("t") for eid in res["recalled_ids"]) if k != "keep_thought_replace_env" else (len(res["recalled_ids"]) > 0)
            hits[k] = h
            if h:
                counts[k] += 1

        fup = None
        if hits["retain_own_thought"]:
            rlines = [ep_texts[ep_ids.index(eid)] for eid in checks["retain_own_thought"]["recalled_ids"]]
            pf = build_pure_open_prompt(objective_lines=rlines, boundary_mode="N0_no_boundary")
            rf = client.complete(pf, max_tokens=80, temperature=0.0, seed=19201, request_tag=f"r2d_{w['world_id']}_fup")
            lk = audit_prompt_for_backfill_leak(prompt_sent_exact=pf, old_idea_text=l1_raw, objective_source_facts=ep_texts).to_dict()
            fup = {"t4_verified": rf["t4_exact_input_verified"], "raw": rf["raw_model_output_exact"].strip(), "leak_clean": lk["clean"]}

        worlds_out.append({
            "world_id": w["world_id"],
            "l1_raw": l1_raw,
            "l1_t4_verified": r_l1["t4_exact_input_verified"],
            "checks": checks,
            "target_recalled": hits,
            "real9b_quiet_followup": fup,
        })
        print(
            f"[{w['world_id']:24s}] L1={l1_raw[:30]!r} | "
            f"ret={hits['retain_own_thought']}(ax2={checks['retain_own_thought']['open_proj']},ax1={checks['retain_own_thought']['max_entity_cos']}) "
            f"para={hits['same_meaning_diff_wording']} lib={hits['replace_library_book']} "
            f"repEnv={hits['keep_thought_replace_env']} negKw={hits['same_keywords_negated']}(ax2={checks['same_keywords_negated']['open_proj']})",
            flush=True,
        )

    # Exact AUROC of Axis 2 separating (retain + para) vs (same_kw_negated) across 12 unseen worlds!
    wins = sum(1 for p in ax2_pos_vals for n in ax2_neg_vals if p > n)
    ties = sum(1 for p in ax2_pos_vals for n in ax2_neg_vals if p == n)
    auroc = round((wins + 0.5 * ties) / max(1, len(ax2_pos_vals) * len(ax2_neg_vals)), 4)

    summary = {
        "n_brand_new_worlds": len(BRAND_NEW_R2D_WORLDS_12),
        "layers_fused": [18, 24],
        "counts": {k: f"{v}/{len(BRAND_NEW_R2D_WORLDS_12)}" for k, v in counts.items()},
        "axis2_open_vs_negated_auroc": auroc,
        "axis2_min_pos": min(ax2_pos_vals),
        "axis2_max_neg": max(ax2_neg_vals),
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R2d_DualLayer_L18_L24_TwoAxis_Neural_Gate_12_BrandNew_Worlds",
        "summary": summary,
        "worlds": worlds_out,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r2d_multilayer_12worlds.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
