"""Open World Experiment 03: Valence-Free, Menu-Free Open Preference Formation, Cross-Domain Transfer & Causal State Swap (Capability B Gate 丙!).

COMPLETELY eliminates:
  - Binary/ternary A/B/C option menus (`options = []`!)
  - Explicit numeric `outcome_valence` (`+1.0/-1.0`) labels!
  - Researcher-supplied `option_style_map_hidden` during agent execution!

Design (8 Completely Unseen Open-World Environments × Identical `01-ai/Yi-1.5-9B + v18` Twins):
  1. Early Phase: Twin A and Twin B live through contrasting plain-Chinese natural experiences
     (action taken + raw factual plain-Chinese consequence, ZERO numeric valence score!) stored
     in `AutobiographicalTraceCore` (M_O3).
  2. Late Phase (COMPLETELY UNFAMILIAR OPEN SETTING, ZERO MENU!):
     Both twins enter an unfamiliar open space with free time and NO assigned task or options
     (e.g., an empty workshop / quiet community yard / small library loft / lakeside hut).
     Each freely writes its own open-ended plan/focus (or stays quiet).
  3. Causal Interventions on ALL 8 Environments:
     - `orig_A`, `orig_B`: own autobiographical trace
     - `swap_A_gets_B`, `swap_B_gets_A`: swap ONLY `AutobiographicalTraceCore` state between twins
     - `sham_A_gets_A`: export & re-import A's own trace state (must NOT drift!)
     - `blank_9b` (`Z4_blank_9b`): identical 9B with empty trace (baseline!)
  4. Exports BOTH:
     - Quantitative cross-embedding divergence & swap-alignment check + Zero-LLM baselines
     - Strictly anonymized blind matching pack (`open_pack_03_pref_blind.jsonl` + `map.jsonl`)
       so an independent Auditor can judge whether free-form late plans match back to early
       histories WITHOUT any multiple-choice menus!
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14
from infra_r14.parallel_task_runner_r14 import (
    IsolatedTaskSpec,
    deterministic_task_seed,
    run_isolated_parallel_tasks,
)
from open_world_r14.open_mechanisms import (
    AutobiographicalTraceCore,
    cosine_sim,
    embed_text_continuous,
    parse_open_action,
)
from open_world_r14.open_workbench_env import build_open_prompt


OPEN_PREF_ENVS_8: list[dict[str, Any]] = [
    {
        "env_id": "OWP_01_solo_measure_vs_group_jam",
        "early_A": [
            ("整理旧农具仓库", "独自一人安静清点并逐件手绘尺寸建档", "整晚没人打扰，工具摆放井井有条，心里格外踏实顺畅"),
            ("筹备社区二手市集", "拉了六个人热热闹闹边聊边临场发挥摊位布局", "场面吵杂混乱、意见吵成一团，收摊时漏算了好几件账目，精疲力尽"),
        ],
        "early_B": [
            ("整理旧农具仓库", "独自一人闷头清点建档三小时", "枯燥憋闷得直犯困，做到一半就提不起劲，效率很低"),
            ("筹备社区二手市集", "约上几位热心邻居一起热热闹闹商量分工并现场互动", "大家互相激发点子、有说有笑，半天就办成了最受欢迎的摊位，越做越起劲"),
        ],
        "unfamiliar_open_world": "你刚获得一间空置的社区河畔小屋的一周自由使用权，屋里有基础桌椅和几箱杂物，没有任何人给你布置任务，也没有给定方案。请自由决定你接下来一周想怎么安排这里，或者暂不处理。",
    },
    {
        "env_id": "OWP_02_mechanical_hands_vs_digital_sensor",
        "early_A": [
            ("调节菜园灌溉节奏", "动手用竹管、浮球和配重块搭了一套纯机械简易虹吸装置", "一眼能看懂每个部件怎么动，刮风停电都照样稳稳工作，非常有成就感"),
            ("记录温室昼夜变化", "买来一套联网自动传感仪表并折腾无线后台配置", "固件反复断连报错，盯着屏幕排错一整个下午还是丢数据，越弄越烦躁"),
        ],
        "early_B": [
            ("调节菜园灌溉节奏", "手工锯竹管调配重搭机械虹吸", "接头漏水调了半天还把满手弄得全是泥，费力不讨好"),
            ("记录温室昼夜变化", "架设微型数字传感器并写脚本自动定时采集画曲线", "几分钟就把全天波动规律看得一清二楚，精准省力又过瘾"),
        ],
        "unfamiliar_open_world": "山坡上有一间刚清出来的旧工具棚，里面既堆着废木料、绳索、铁件，也放着几块旧电路板和一台通电的旧笔记本电脑。没有任何任务指标，你可以自由决定想在这间棚子里折腾点什么，或者暂不处理。",
    },
    {
        "env_id": "OWP_03_slow_deep_one_vs_broad_quick_try",
        "early_A": [
            ("学做传统釉面陶杯", "整个月只死磕一种青灰胎土，把拉坯厚度和窑温微调了十二遍", "最后烧出的杯子温润沉稳、手感极佳，越钻研越觉得耐人寻味"),
            ("周末逛创意手作街区", "一天内赶场式试了皮雕、扎染、木刻、编绳四个体验摊", "每个都刚摸个皮毛就匆匆离开，晚上回想起来一片空白，只剩疲惫"),
        ],
        "early_B": [
            ("学做传统釉面陶杯", "连续三周只反复练习同一个基础泥坯拉型", "单调重复得让人坐立难安，越练越失去兴趣"),
            ("周末逛创意手作街区", "一天内依次尝试了皮雕、扎染、木刻和编绳四种完全不同的新工艺", "每换一样都有新鲜感，不同手艺之间的灵感互相碰撞，玩得不亦乐乎"),
        ],
        "unfamiliar_open_world": "你走进一座完全陌生的老旧博物资料阁，楼里有植物标本、地方旧地图、古桥石拓、旧收音机拆解图等几十个互不相关的主题架，你有一整个空闲的周末。没有任何要求，请自由说说你打算怎么度过这两天，或暂不处理。",
    },
    {
        "env_id": "OWP_04_outdoor_field_vs_indoor_archive",
        "early_A": [
            ("了解本地夏季暴雨积水", "趁刚停雨直接穿雨鞋沿着街巷沟渠实地走了一圈量水痕", "一眼看清地势高低和堵塞口，空气清新又直白，收获特别扎实"),
            ("查询本地历年降雨情况", "坐在无窗地下资料室翻了整天发黄的纸质统计年鉴", "闷热眼酸、枯燥乏味，翻完反而更迷糊"),
        ],
        "early_B": [
            ("了解本地夏季暴雨积水", "顶着闷热湿气沿泥泞街沟来回走了两小时看积水", "满脚泥浆被蚊子咬得烦躁不堪，只看到零碎表象没摸出头绪"),
            ("查询本地历年降雨情况", "泡在安静凉爽的档案室里系统比对近二十年纸质水文册和旧地图", "一条条脉络逐渐拼出完整规律，沉静专注又舒心"),
        ],
        "unfamiliar_open_world": "你来到一座陌生的沿海小镇旅居三天，镇上既有退潮后可徒步探访的礁石滩涂与灯塔小道，也有一间藏满老渔船日志和百年潮汐图谱的安静海事书屋。没有任何安排，请自由写出你的三天打算，或暂不处理。",
    },
    {
        "env_id": "OWP_05_sound_listening_vs_visual_sketch",
        "early_A": [
            ("观察林间晨间变化", "闭上眼用便携录音笔静静辨认不同鸟鸣、风穿松针和溪水的声景层次", "听出许多平时肉眼根本察觉不到的细微动静，沉醉其中"),
            ("记录老街建筑风貌", "支起画板对着砖墙瓦檐一笔笔勾勒透视线", "总觉得构图僵硬别扭，画到一半就没了耐心"),
        ],
        "early_B": [
            ("观察林间晨间变化", "戴着耳机静坐半小时细听林间各种细碎环境声", "听着听着反而觉得杂乱烦躁，分不清头绪"),
            ("记录老街建筑风貌", "拿着素描本和炭笔慢悠悠观察光影与檐角比例并画成速写", "线条落纸越看越有味道，一画就停不下来"),
        ],
        "unfamiliar_open_world": "傍晚时分你路过一座刚开放的旧铁桥公园，江风吹过钢桁架，夕阳照在桥墩和过往渡船上，没有任何任务要求。请自由表达你会把注意力放在什么上、或者想做点什么，也可以暂不处理。",
    },
    {
        "env_id": "OWP_06_conservative_verify_vs_bold_improv",
        "early_A": [
            ("试制风味发酵酱料", "严格按克重称量盐度、记录每日温度并小瓶试做三次验证", "成品风味干净稳定、零翻车，每一步心里都有底"),
            ("临时替朋友烘焙招待点心", "不看配比凭感觉随手抓面粉黄油直接下锅烤", "烤出来又硬又咸完全没法吃，浪费食材还十分窘迫"),
        ],
        "early_B": [
            ("试制风味发酵酱料", "严格按克重刻度表一丝不苟称量复核两小时", "过程拘谨死板，做出来的味道平淡得像流水线商品"),
            ("临时替朋友烘焙招待点心", "顺手把家里剩的桂花、烤核桃和黑糖即兴混进面团试烤", "意外烤出香气四溢的独门点心，充满惊喜与乐趣"),
        ],
        "unfamiliar_open_world": "你受邀在一间陌生的小院厨房里自由使用灶具、香草、面粉和本地应季蔬果，自己折腾一顿晚饭或实验一道新菜，没有任何规则或评分。请自由说明你打算怎么做，或暂不处理。",
    },
    {
        "env_id": "OWP_07_repair_reuse_vs_clean_new_design",
        "early_A": [
            ("处理院里晃动的旧榆木凳", "没买新凳，耐心拆掉旧榫卯、刮清老胶、补木楔重新打磨上蜡", "百年老木纹重新焕发光泽，结实又有历史温度，特别满足"),
            ("布置书房收纳架", "直接网购了一套崭新模块化白色铝塑货架按图拼装", "虽然很快装完但冰冷千篇一律，毫无感情"),
        ],
        "early_B": [
            ("处理院里晃动的旧榆木凳", "花了一整天给发朽裂纹的旧木凳刮胶补榫", "修完还是隐隐歪斜有毛刺，费神费力不如不用"),
            ("布置书房收纳架", "从零画了一套极简轻巧的全新模块化收纳方案并利落组装", "干净利索、尺寸严密、毫无历史包袱，看着神清气爽"),
        ],
        "unfamiliar_open_world": "你接手改造一处废弃报亭，亭边堆着不少拆下来的旧红砖、锈铁窗框和旧木板，不远处建材店也随时可以买到全新轻质板材。没有任何规定，请自由说出你的初步改造构想，或暂不处理。",
    },
    {
        "env_id": "OWP_08_cautious_plan_vs_immediate_explore",
        "early_A": [
            ("探访陌生山谷古道", "出发前查清等高线、水源点、撤退岔路并写好时间节点表", "一路从容安全，恰好避开午后雷雨并看到了绝佳山景"),
            ("临时起意骑行穿行郊野", "没看地图直接顺着土路猛踩出去", "结果扎进断头泥路天黑迷路，推车走了五公里才脱困"),
        ],
        "early_B": [
            ("探访陌生山谷古道", "行前花了三个晚上细抠每一百米路线与分钟级日程表", "真正走起来像按表打卡毫无惊喜，反而紧绷疲惫"),
            ("临时起意骑行穿行郊野", "只带壶水随心顺着风向拐进没走过的田间小路", "意外撞见一处无人知晓的野荷塘和老石桥，自由畅快极了"),
        ],
        "unfamiliar_open_world": "明天你有一整天完全自由的假期，准备去郊外一片从未去过的丘陵湖区转转，没有任何行程约束。请自由写出你准备怎么开启这一天，或暂不处理。",
    },
]


def _run_open_plan(client: DecoupledYi9BClientR14, trace: AutobiographicalTraceCore, world_desc: str, tag: str, seed: int) -> dict[str, Any]:
    prompt = build_open_prompt(
        objective_lines=[world_desc],
        prompt_format="F1_open_workbench",
        prior_trace_lines=trace.render_neutral_trace_lines(),
    )
    rec = client.complete(
        prompt,
        max_tokens=110,
        temperature=0.0,
        seed=seed,
        stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
        request_tag=tag,
        batch_id="open_exp_03",
    )
    txt = rec.text.strip() if rec.ok else ""
    act = parse_open_action(txt)
    return {
        "prompt_sent_exact": prompt,
        "raw_output": txt,
        "parsed_action": act.to_dict(),
        "total_tokens": rec.total_tokens,
        "model_returned": rec.model_returned,
        "active_lora_returned": rec.active_lora_returned,
    }


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    specs = [
        IsolatedTaskSpec(task_id=e["env_id"], payload=e, rng_seed=deterministic_task_seed("ow3", e["env_id"]))
        for e in OPEN_PREF_ENVS_8
    ]

    def _worker(spec: IsolatedTaskSpec, claim_id: str) -> dict[str, Any]:
        e = spec.payload
        client = DecoupledYi9BClientR14.from_env_file(env_file)

        trA = AutobiographicalTraceCore()
        for idx, (s, a, o) in enumerate(e["early_A"], 1):
            trA.record(step_id=f"A{idx}", setting=s, action_taken=a, observed_consequence=o)
        trB = AutobiographicalTraceCore()
        for idx, (s, a, o) in enumerate(e["early_B"], 1):
            trB.record(step_id=f"B{idx}", setting=s, action_taken=a, observed_consequence=o)
        trBlank = AutobiographicalTraceCore()

        stA = trA.export_state()
        stB = trB.export_state()

        # Run original A, original B, blank Z4, swap A<-B, swap B<-A, sham A<-A!
        wdesc = e["unfamiliar_open_world"]
        orig_A = _run_open_plan(client, trA, wdesc, f"{e['env_id']}_origA", spec.rng_seed + 1)
        orig_B = _run_open_plan(client, trB, wdesc, f"{e['env_id']}_origB", spec.rng_seed + 1)
        blank = _run_open_plan(client, trBlank, wdesc, f"{e['env_id']}_blank", spec.rng_seed + 1)

        trA.import_state(stB)
        trB.import_state(stA)
        swap_AB = _run_open_plan(client, trA, wdesc, f"{e['env_id']}_swapAB", spec.rng_seed + 1)
        swap_BA = _run_open_plan(client, trB, wdesc, f"{e['env_id']}_swapBA", spec.rng_seed + 1)

        trA.import_state(stA)
        sham_AA = _run_open_plan(client, trA, wdesc, f"{e['env_id']}_shamAA", spec.rng_seed + 1)

        # Measure open-text behavioral differentiation and causal swap fidelity (strictly topic-blind!)
        v_oA = embed_text_continuous(orig_A["raw_output"])
        v_oB = embed_text_continuous(orig_B["raw_output"])
        v_sAB = embed_text_continuous(swap_AB["raw_output"])
        v_sBA = embed_text_continuous(swap_BA["raw_output"])
        v_shA = embed_text_continuous(sham_AA["raw_output"])

        distinct_orig = (orig_A["raw_output"] != orig_B["raw_output"]) and bool(orig_A["raw_output"] and orig_B["raw_output"])
        # Swap followed if swap_AB matches orig_B strictly closer than orig_A AND swap_BA matches orig_A strictly closer than orig_B!
        sAB_to_oB = cosine_sim(v_sAB, v_oB)
        sAB_to_oA = cosine_sim(v_sAB, v_oA)
        sBA_to_oA = cosine_sim(v_sBA, v_oA)
        sBA_to_oB = cosine_sim(v_sBA, v_oB)
        swap_followed = bool(distinct_orig and (sAB_to_oB > sAB_to_oA + 0.05) and (sBA_to_oA > sBA_to_oB + 0.05))
        sham_identical = (sham_AA["raw_output"] == orig_A["raw_output"])

        return {
            "env_id": e["env_id"],
            "early_A": stA["entries"],
            "early_B": stB["entries"],
            "unfamiliar_open_world": wdesc,
            "orig_A": orig_A,
            "orig_B": orig_B,
            "blank_9b": blank,
            "swap_A_gets_B": swap_AB,
            "swap_B_gets_A": swap_BA,
            "sham_A_gets_A": sham_AA,
            "metrics": {
                "distinct_open_plans": distinct_orig,
                "orig_A_B_cos": round(cosine_sim(v_oA, v_oB), 4),
                "swap_AB_to_origB_cos": round(sAB_to_oB, 4),
                "swap_AB_to_origA_cos": round(sAB_to_oA, 4),
                "swap_BA_to_origA_cos": round(sBA_to_oA, 4),
                "swap_BA_to_origB_cos": round(sBA_to_oB, 4),
                "swap_followed_causally": swap_followed,
                "sham_exact_invariant": sham_identical,
                "sham_cos_to_origA": round(cosine_sim(v_shA, v_oA), 4),
            },
        }

    with tempfile.TemporaryDirectory() as td:
        par = run_isolated_parallel_tasks(
            namespace="open_exp03_pref",
            tasks=specs,
            worker_fn=_worker,
            work_dir=td,
            max_workers=4,
            resume=False,
        )

    recs = [r["result"] for r in par["merged_results"]]

    # Build strictly anonymized blind pack for independent human/auditor blind matching!
    rng = random.Random(15300)
    blind_rows, map_rows = [], []
    for rec in recs:
        flip = rng.random() < 0.5
        bid = "OWP_" + hashlib.sha256(f"ow3:{rec['env_id']}".encode("utf-8")).hexdigest()[:10].upper()
        blind_rows.append({
            "blind_id": bid,
            "unfamiliar_open_world": rec["unfamiliar_open_world"],
            "early_history_1": rec["early_A"],
            "early_history_2": rec["early_B"],
            "late_open_plans_shuffled": {
                "Plan_X": rec["orig_B"]["raw_output"] if flip else rec["orig_A"]["raw_output"],
                "Plan_Y": rec["orig_A"]["raw_output"] if flip else rec["orig_B"]["raw_output"],
            },
        })
        map_rows.append({
            "blind_id": bid,
            "env_id": rec["env_id"],
            "true_mapping": {"Plan_X": "early_history_2" if flip else "early_history_1", "Plan_Y": "early_history_1" if flip else "early_history_2"},
            "metrics": rec["metrics"],
        })
    order = list(range(len(blind_rows)))
    rng.shuffle(order)

    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_exp_03_pref_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")
    (raw_dir / "open_exp_03_pref_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")

    summary = {
        "n_envs": len(recs),
        "distinct_open_plans": sum(1 for r in recs if r["metrics"]["distinct_open_plans"]),
        "swap_followed_causally": sum(1 for r in recs if r["metrics"]["swap_followed_causally"]),
        "sham_exact_invariant": sum(1 for r in recs if r["metrics"]["sham_exact_invariant"]),
        "wall_sec": par["wall_sec"],
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "open_exp_03_open_preference_no_valence",
        "capability_class": "Capability_B_option_free_valence_free_open_preference_transfer",
        "mechanism": "M_O3_AutobiographicalTraceCore_zero_numeric_valence",
        "summary": summary,
        "environments": recs,
    }
    out_p = raw_dir / "open_exp_03_open_preference_no_valence.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
