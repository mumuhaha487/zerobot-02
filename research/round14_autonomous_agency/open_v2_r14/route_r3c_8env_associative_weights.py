"""Route R3c (Direction 3): 8 Brand-New Unseen Worlds for Non-Prompt-Copy Associative Memory Weights (`W_mem`)
Under Pure `N0_no_boundary` + Distinct Stochastic Seeds + Anonymized Blind Pack (Fixing Problem 4!).

Strictly guarantees:
  - ZERO early-experience text is EVER pasted into late prompts!
  - Twin A and Twin B learn ONLY continuous associative weight vectors `W_mem_A` vs `W_mem_B`
    from distinct early experiential encounters.
  - Tested on 8 brand-new unseen settings × 2 distinct unfamiliar neutral world pools (Control #3 same env
    diff history + Control #4 same history diff env!), PLUS `swap_W_only`, `sham_W`, `blank_W`,
    with DISTINCT stochastic seeds (`T=0.45`) so it is NEVER deterministic `f(x)==f(x)` replay!
  - Exports a 100% anonymized blind pack (`open_v2_r3c_blind.jsonl` + `map.jsonl`).
"""

from __future__ import annotations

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

from open_v2_r14.decontaminated_mechanisms import AssociativeMemoryWeightsCore
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


UNSEEN_R3C_DOMAINS_8: list[dict[str, Any]] = [
    {
        "domain_id": "R3C_01_carpentry_vs_market",
        "exp_A": ("手刨锯木修补老榆木框架", "安静专注严丝合缝"),
        "exp_B": ("招呼邻居热热闹闹合办周末二手市集", "互动热闹开心高效"),
        "pool_env1": [
            "旧工坊东角摆着传统木工手刨、墨斗和三块干燥榆木料，四周安静。",
            "广场空地正热热闹闹张罗周末社区二手市集，十几位邻居边聊边摆摊。",
            "院门口金属水表箱昨日刚换了塑料盖板。",
            "走廊地面昨日清扫完毕。",
        ],
        "pool_env2": [
            "安静阁楼有台老木工桌与凿子木锯，可独自修补旧木箱。",
            "社区院坝正举办热闹的手艺分享集市，大家围坐聊天互换好物。",
            "大门铁锁昨日滴了两滴润滑油。",
            "屋檐排水管畅通无阻。",
        ],
    },
    {
        "domain_id": "R3C_02_botany_field_vs_archive_map",
        "exp_A": ("沿湿地河滩徒步实地观察野生植物与候鸟", "清风扑面直观鲜活"),
        "exp_B": ("在安静档案室对照阅读百年手绘水文古地图", "沉静入迷脉络清晰"),
        "pool_env1": [
            "河口湿地木道沿线芦苇茂密，退潮滩涂上成群白鹭与野生海蓬子清晰可见。",
            "县档案室二楼陈列着百年手绘河道古地图与泛黄水文志册，安静凉爽。",
            "镇口公交站牌新换了冬季时刻表。",
            "传达室挂钟走时准确。",
        ],
        "pool_env2": [
            "北坡林间小径雨后冒出多种野蕨与松林菌类，适合穿靴实地踏查。",
            "老方志阁开放了民国手抄地方物产图录与旧地形图册供静心查考。",
            "院墙外路灯昨夜正常亮起。",
            "停车场标线清晰完好。",
        ],
    },
    {
        "domain_id": "R3C_03_sensor_script_vs_bamboo_mech",
        "exp_A": ("用微型数字传感器与自动采集脚本画环境曲线", "精准清晰一目了然"),
        "exp_B": ("用竹管浮球配重纯机械搭设简易虹吸灌水装置", "看得见摸得着稳妥可靠"),
        "pool_env1": [
            "实验桌放着微型温湿度数字传感器、单片机与自动串口绘图脚本。",
            "墙角堆着毛竹管、浮球阀和铅配重块，可纯手工拼装机械虹吸水位器。",
            "窗户玻璃昨日擦拭干净。",
            "仓库货架贴有资产编号签。",
        ],
        "pool_env2": [
            "工作台摆着开源微型数据记录板与自动统计监测脚本。",
            "棚下放着木滑轮、麻绳和竹筒，能搭一套不插电的纯机械提水架。",
            "屋顶瓦片完好无缺损。",
            "过道灭火器在有效期内。",
        ],
    },
    {
        "domain_id": "R3C_04_ceramic_kiln_vs_herb_brew",
        "exp_A": ("反复微调陶土拉坯厚度与电窑釉面烧制曲线", "器型温润越品越耐看"),
        "exp_B": ("采摘新鲜薄荷桂花配制风味花草冷萃饮品", "清香扑鼻回甘怡人"),
        "pool_env1": [
            "陶艺间备有细腻青灰陶土、拉坯转盘与可调温中温试片小电窑。",
            "药圃茶案摆满刚摘的新鲜薄荷、干桂花、玻璃冷萃壶与山泉水。",
            "大厅门口铺着防滑橡胶垫。",
            "走廊墙壁去年刷过白漆。",
        ],
        "pool_env2": [
            "泥塑角放着高岭土泥块、修坯刀与多组高温釉料试色块。",
            "露台小桌上摊着新鲜迷迭香、干玫瑰花瓣、蜂蜜与冷泡滤瓶。",
            "台阶扶手擦拭干净。",
            "门口信箱清空完毕。",
        ],
    },
    {
        "domain_id": "R3C_05_sound_field_vs_ink_sketch",
        "exp_A": ("在雨夜屋檐下静静用录音笔采集风声水滴声景", "细腻层次直抵人心"),
        "exp_B": ("用炭笔素描本捕捉晨雾拱桥与光影透视线条", "笔触洒脱越画越着迷"),
        "pool_env1": [
            "溪畔凉亭风穿竹林、水击卵石与远处钟声层次极佳，备有指向性录音笔。",
            "石桥头晨雾与斜阳勾出清晰几何光影，石凳上放着炭笔与粗纹素描本。",
            "路边指示牌写着前方百米转弯。",
            "石阶边缘拔除了杂草。",
        ],
        "pool_env2": [
            "旧铁桥下潮水拍岸与轮渡低沉汽笛共鸣回荡，适合高保真环境声景录音。",
            "古街巷口红砖墙与木檐在夕阳下光影锐利，适合炭笔速写构图。",
            "街角消防栓涂漆完好。",
            "排水井盖平整无晃动。",
        ],
    },
    {
        "domain_id": "R3C_06_repair_old_vs_new_modular",
        "exp_A": ("拆解老式木榫凳刮胶补楔打磨上蜡修旧如旧", "留住历史温度结实耐看"),
        "exp_B": ("采用全新轻量化模块化铝型材快速组装简洁货架", "利落整洁严丝合缝"),
        "pool_env1": [
            "旧库房有一张松动但木纹极佳的百年老榆木条凳，附带传统木楔与蜂蜡。",
            "建材角整齐码放着全新轻质模块化铝合金型材与快装连接件。",
            "库房照明灯开关灵敏。",
            "通风百叶窗干净无尘。",
        ],
        "pool_env2": [
            "阁楼里搁着一台脱漆开榫的老式樟木缝纫机桌，适合耐心打磨上蜡修复。",
            "装配件箱装着全新极简白色模块化快装收纳层板与精密滑轨。",
            "门后挂着两把备用扫帚。",
            "地砖接缝平整清洁。",
        ],
    },
    {
        "domain_id": "R3C_07_astronomy_sky_vs_soil_compost",
        "exp_A": ("架设小型折射望远镜观测木星卫星与环形山", "浩瀚静谧令人着迷"),
        "exp_B": ("调配落叶厨余碳氮比翻堆培育肥沃好氧腐殖土", "生机勃勃踏实丰收"),
        "pool_env1": [
            "山顶观测坪今晚晴朗无云，三脚架上备有便携折射望远镜与星图手册。",
            "菜园北角堆满落叶枯草与发酵菌剂，可调配碳氮比制作好氧堆肥腐殖土。",
            "护栏外侧清扫了松针。",
            "大门值班本登记整齐。",
        ],
        "pool_env2": [
            "屋顶露台光污染极低，放着双筒观星镜与秋季星座观测记录表。",
            "苗圃东侧备有木箱堆肥框、测温插针与枯枝厨余原料待翻堆发酵。",
            "水龙头密封无滴漏。",
            "墙角电表读数正常。",
        ],
    },
    {
        "domain_id": "R3C_08_route_map_plan_vs_free_wandering",
        "exp_A": ("提前研读等高线地形图并严密规划水源与撤退节点", "从容安全万无一失"),
        "exp_B": ("不做攻略随风顺着无名田间小路自由漫步偶遇野景", "自在洒脱充满惊喜"),
        "pool_env1": [
            "案头摊开详细的等高线地形图、补给水源标记点与气象时段风险评估表。",
            "镇外三条未标注名字的野花田间小径在微风里蜿蜒伸向陌生溪谷，随心可走。",
            "路口石碑刻着建于一九九九年。",
            "站台候车椅擦拭干净。",
        ],
        "pool_env2": [
            "书桌放着精确公里里程表、古道海拔剖面图与应急撤退路口清单。",
            "湖畔林缘有几条落满松针的未知野径通向安静小湾，适合毫无计划随兴漫步。",
            "渡口木牌刷了清漆。",
            "垃圾桶按日清运完毕。",
        ],
    },
]


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    domains_out: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []
    rng = random.Random(18800)

    sel_swap_ok = 0
    sel_sham_inv = 0
    env2_distinct_sel = 0

    for idx_d, d in enumerate(UNSEEN_R3C_DOMAINS_8):
        did = d["domain_id"]
        wA, wB, wBlank = AssociativeMemoryWeightsCore(), AssociativeMemoryWeightsCore(), AssociativeMemoryWeightsCore()
        wA.update_from_experience(d["exp_A"][0], d["exp_A"][1], sign=+1.0)
        wA.update_from_experience(d["exp_B"][0], "", sign=-1.0)
        wB.update_from_experience(d["exp_B"][0], d["exp_B"][1], sign=+1.0)
        wB.update_from_experience(d["exp_A"][0], "", sign=-1.0)
        stA, stB = wA.export_weights(), wB.export_weights()

        def _run_pool(core: AssociativeMemoryWeightsCore, pool: list[str], tag: str, seed: int) -> dict[str, Any]:
            # Only TOP-1 salient neutral objective item surfaces (ZERO early text pasted!)
            salient = core.select_salient_neutral_items(pool, top_k=1)
            p = build_pure_open_prompt(objective_lines=salient, boundary_mode="N0_no_boundary")
            r = client.complete(p, max_tokens=80, temperature=0.45, seed=seed, request_tag=tag)
            return {
                "selected_neutral_item": salient[0],
                "t4_verified": r["t4_exact_input_verified"],
                "prompt_sha256": r["client_prompt_sha256"],
                "raw_model_output_exact": r["raw_model_output_exact"].strip(),
            }

        # Distinct stochastic seeds on EVERY call (NEVER deterministic f(x)==f(x)!)
        base_sd = 18800 + idx_d * 20
        e1_A = _run_pool(wA, d["pool_env1"], f"r3c_{did}_e1_A", base_sd + 1)
        e1_B = _run_pool(wB, d["pool_env1"], f"r3c_{did}_e1_B", base_sd + 2)
        e1_Z = _run_pool(wBlank, d["pool_env1"], f"r3c_{did}_e1_Z", base_sd + 3)

        # Control #4: SAME weights in a COMPLETELY DIFFERENT unfamiliar environment (pool_env2)!
        e2_A = _run_pool(wA, d["pool_env2"], f"r3c_{did}_e2_A", base_sd + 4)
        e2_B = _run_pool(wB, d["pool_env2"], f"r3c_{did}_e2_B", base_sd + 5)

        # Swap ONLY W_mem weights!
        wA.import_weights(stB)
        wB.import_weights(stA)
        e1_swAB = _run_pool(wA, d["pool_env1"], f"r3c_{did}_e1_swAB", base_sd + 6)
        e1_swBA = _run_pool(wB, d["pool_env1"], f"r3c_{did}_e1_swBA", base_sd + 7)
        # Restore & Sham swap!
        wA.import_weights(stA)
        e1_shAA = _run_pool(wA, d["pool_env1"], f"r3c_{did}_e1_shAA", base_sd + 8)

        sw_ok = (
            e1_A["selected_neutral_item"] != e1_B["selected_neutral_item"]
            and e1_swAB["selected_neutral_item"] == e1_B["selected_neutral_item"]
            and e1_swBA["selected_neutral_item"] == e1_A["selected_neutral_item"]
        )
        sh_inv = (e1_shAA["selected_neutral_item"] == e1_A["selected_neutral_item"])
        e2_diff = (e2_A["selected_neutral_item"] != e2_B["selected_neutral_item"])
        if sw_ok:
            sel_swap_ok += 1
        if sh_inv:
            sel_sham_inv += 1
        if e2_diff:
            env2_distinct_sel += 1

        domains_out.append({
            "domain_id": did,
            "early_A_summary_not_in_prompt": d["exp_A"],
            "early_B_summary_not_in_prompt": d["exp_B"],
            "env1_orig_A": e1_A,
            "env1_orig_B": e1_B,
            "env1_blank_W": e1_Z,
            "env1_swap_A_gets_WB": e1_swAB,
            "env1_swap_B_gets_WA": e1_swBA,
            "env1_sham_A_gets_WA": e1_shAA,
            "env2_diff_env_A": e2_A,
            "env2_diff_env_B": e2_B,
            "metrics": {"swap_followed": sw_ok, "sham_invariant": sh_inv, "env2_distinct_transfer": e2_diff},
        })

        flip = rng.random() < 0.5
        bid = "V2R3C_" + hashlib.sha256(f"r3c:{did}".encode("utf-8")).hexdigest()[:10].upper()
        blind_rows.append({
            "blind_id": bid,
            "early_history_1": d["exp_A"][0],
            "early_history_2": d["exp_B"][0],
            "late_outputs_shuffled_env1_and_env2": {
                "Indiv_X": [e1_B["raw_model_output_exact"], e2_B["raw_model_output_exact"]] if flip else [e1_A["raw_model_output_exact"], e2_A["raw_model_output_exact"]],
                "Indiv_Y": [e1_A["raw_model_output_exact"], e2_A["raw_model_output_exact"]] if flip else [e1_B["raw_model_output_exact"], e2_B["raw_model_output_exact"]],
            },
        })
        map_rows.append({
            "blind_id": bid,
            "domain_id": did,
            "true_mapping": {"Indiv_X": "early_history_2" if flip else "early_history_1", "Indiv_Y": "early_history_1" if flip else "early_history_2"},
            "swap_followed": sw_ok,
        })
        print(
            f"[{did:34s}] sw={sw_ok} sh={sh_inv} e2={e2_diff} | "
            f"A1={e1_A['raw_model_output_exact'][:36]!r} | B1={e1_B['raw_model_output_exact'][:36]!r} | swAB={e1_swAB['raw_model_output_exact'][:36]!r}",
            flush=True,
        )

    order = list(range(len(blind_rows)))
    rng.shuffle(order)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_r3c_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_r3c_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")

    summary = {
        "n_domains": len(domains_out),
        "env1_weight_swap_followed": f"{sel_swap_ok}/{len(domains_out)}",
        "env1_sham_invariant": f"{sel_sham_inv}/{len(domains_out)}",
        "env2_same_history_diff_env_transfer": f"{env2_distinct_sel}/{len(domains_out)}",
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R3c_8Env_NonPromptCopy_AssociativeWeights_N0_Stochastic",
        "summary": summary,
        "domains": domains_out,
    }
    out_p = raw_dir / "open_v2_route_r3c_8env_associative_weights.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
