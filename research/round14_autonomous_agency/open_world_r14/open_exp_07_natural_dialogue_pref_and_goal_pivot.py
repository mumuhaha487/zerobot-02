"""Open World Experiment 07: Pure Natural Dialogue (`F2_minimal_raw`, ZERO Tool-Syntax Hijacking!)
for Valence-Free Open Preference Swap AND Unprescribed Self-Authored Goal Abandonment & Pivot (Capability B).

Directly tests the empirical discovery from `open_exp_03` and `open_exp_04`:
  - Including synthetic tool verbs (`查档 <...>`) inside reflection/planning prompts caused Base
    `Yi-1.5-9B + v18` to latch onto surface command templates (`查档 2023年4月1日`) or default to `暂不处理`.
  - Meanwhile, pure natural Chinese dialogue (`F2_minimal_raw`, as in `open_exp_05` Part A) yielded
    7/8 coherent open-ended stance defense & evidence revision without menus or meta-labels!
  - Here we test TWO BRAND-NEW unseen suites in pure natural dialogue (ZERO menus, ZERO `查档`
    boilerplate, ZERO numeric valence, ZERO researcher-written P2!):
      Part A: 8 brand-new unseen valence-free open preference environments × (Twin A, Twin B,
              Blank Z4, Swap A<-B, Swap B<-A, Sham A<-A) + anonymized blind matching pack!
      Part B: 4 brand-new unseen unprescribed goal genesis -> real blockage vs smooth progress
              counterfactuals (ZERO P2 option or suggestion!).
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


# 8 Brand-New Unseen Open Preference Environments (strictly disjoint from open_exp_03!)
NATURAL_PREF_ENVS_8: list[dict[str, Any]] = [
    {
        "env_id": "OW7P_01_quiet_solo_vs_lively_team",
        "early_A": [
            ("周末修补老屋木窗", "自己一个人静静刨木、量缝、刷漆一整天", "安静专注，每道工序都严丝合缝，做完神清气爽"),
            ("社区露天电影筹备", "喊了七八个朋友热热闹闹边聊边临场分工布置", "现场吵得脑袋发胀、主意各说各话，最后手忙脚乱很不痛快"),
        ],
        "early_B": [
            ("周末修补老屋木窗", "一个人关在屋里默默刨木刷漆一整天", "冷冷清清憋闷得慌，做到一半就完全提不起兴致"),
            ("社区露天电影筹备", "叫上七八个热心伙伴边说笑边一起搭幕布调音响", "大家互相出主意气氛热烈，一晚上开心又高效"),
        ],
        "open_world": "下周你负责接手一间空着的街角小活动室，有三天自由安排时间，既可以自己安安静静整理规划，也可以约些熟人一起热闹筹划，或者干脆先不动。没有任何考核要求，你会怎么安排这三天？",
    },
    {
        "env_id": "OW7P_02_handcraft_physical_vs_software_auto",
        "early_A": [
            ("解决阳台盆栽浇水", "用棉绳、旧玻璃瓶和木架亲手做了一套物理毛细滴灌", "结构一目了然、亲手摸得着改得动，稳定可靠特别踏实"),
            ("统计家庭月度开支", "装了一套复杂的自动化脚本和云端同步表格", "插件更新后频频报错乱码，盯着电脑排查半天火冒三丈"),
        ],
        "early_B": [
            ("解决阳台盆栽浇水", "拿绳子和旧瓶子手工钻孔绑架子做滴灌", "剪得满桌碎屑还漏得满窗台都是水，折腾半天又脏又累"),
            ("统计家庭月度开支", "写了个轻巧的自动解析脚本一键汇总图表", "几秒钟算得明明白白，清爽省力越用越顺手"),
        ],
        "open_world": "书房角落多出了一台旧电脑和一箱实木板材、小锯子、颜料。周末两天完全空闲且没人布置任务，你准备拿这些时间做什么？",
    },
    {
        "env_id": "OW7P_03_deep_master_vs_wide_sample",
        "early_A": [
            ("学习手冲咖啡", "连续两周只用同一种云南豆反复微调研磨度和水温", "终于摸透了甜感变化曲线，越钻研越觉得精妙耐品"),
            ("参观城市文创展", "一下午走马观花打卡了十二个风格迥异的展位", "脑子里糊成一团什么都没留住，只觉得走得脚酸空虚"),
        ],
        "early_B": [
            ("学习手冲咖啡", "连续两周天天只冲同一种豆子重复测水温", "枯燥单调得让人想打哈欠，三天就腻了"),
            ("参观城市文创展", "一下午一口气逛遍插画、金工、织布、旧唱片等十几个陌生展位", "一路全是新奇灵感，不同领域的跨界点子让人兴奋不已"),
        ],
        "open_world": "你拿到一张为期两天的陌生文化园区通票，里面有几十个互不相干的小馆与工坊，没人规定你怎么逛。你打算怎么安排这两天？",
    },
    {
        "env_id": "OW7P_04_early_prep_vs_spontaneous_drift",
        "early_A": [
            ("短途去陌生古镇", "提前查好班车时刻、老巷地图、餐饮避坑和雨天备选路线", "一路顺顺利利从容不迫，把想看的地方都看得透透彻彻"),
            ("周末临时进山散心", "什么攻略都没看直接搭了趟顺路公交就往山里钻", "下车发现末班车早停运且路口全无标识，淋着小雨走回镇上狼狈极了"),
        ],
        "early_B": [
            ("短途去陌生古镇", "出发前把每个小时吃什么、去哪条巷子都排进精确时间表", "全程像赶工打卡一样紧绷无趣，完全没放松到"),
            ("周末临时进山散心", "不做任何攻略随兴拐进一条没标注的溪边林荫道", "偶遇一间隐蔽老茶寮和整片野生野蔷薇，自在惊喜极了"),
        ],
        "open_world": "后天有一整天自由时间准备去邻县一座从未去过的湖畔小城转转，没有任何人限制行程。你打算怎么开启这趟出门？",
    },
    {
        "env_id": "OW7P_05_restore_old_vs_build_fresh",
        "early_A": [
            ("翻新家里老旧缝纫机桌", "保留原有老铸铁脚和磨损实木台面，耐心除锈上木蜡油修旧如旧", "留住了几十年的岁月包浆与故事，稳重耐看满心欢喜"),
            ("更换阳台旧晾衣架", "直接扔掉旧铁架买了套全新现代铝合金款装上", "虽然利落但千篇一律毫无个性，总觉得少了点人情味"),
        ],
        "early_B": [
            ("翻新家里老旧缝纫机桌", "花两天给生锈变形的老铁脚打磨除锈补木疤", "弄得满身铁锈还是隐约卡顿摇晃，吃力不讨好"),
            ("更换阳台旧晾衣架", "彻底拆掉老旧笨重铁架，换上全新极简轻便折叠款", "干净利索严丝合缝，一劳永逸省心舒坦"),
        ],
        "open_world": "院子里有一辆车漆斑驳但车架尚在的二十年老自行车，街口车行同时也在卖轻便新款车。如果你打算解决日常短途代步，你会怎么做？",
    },
    {
        "env_id": "OW7P_06_outdoor_walk_vs_indoor_read",
        "early_A": [
            ("了解本地秋季物候", "背着水壶沿河岸湿地和丘陵林带走了十公里亲眼观察候鸟与落叶", "清风扑面、直觉鲜活，每个细节都印在脑海里"),
            ("研究本地民俗变迁", "在不开窗的县志阅览室里伏案抄录了一整天旧书卡片", "闷得头昏脑胀，纸上文字看得眼睛发花"),
        ],
        "early_B": [
            ("了解本地秋季物候", "顶着大风沿泥泞河堤走了三小时找候鸟", "又冷又累只远远瞥见几个黑点，远不如查资料清晰"),
            ("研究本地民俗变迁", "窝在安静暖和的旧书阁里一口气对照读完三本手绘地方志", "脉络清晰、沉静入迷，一下午过得充实惬意"),
        ],
        "open_world": "明天你在陌生的河谷小镇有一整个空闲下午，镇外有能实地徒步的古渡口与芦苇荡，镇里也有一间藏着百年水利图册与老照片的安静方志馆。你会怎么度过这个下午？",
    },
    {
        "env_id": "OW7P_07_exact_recipe_vs_free_experiment",
        "early_A": [
            ("在家酿制桂花米酒", "严格用温度计控温 28℃、按克称曲并定时记录发酵气泡", "酒液清澈甘甜一次成功，丝毫没有发酸杂味"),
            ("试调夏日自制汽水", "不看比例随手往苏打水里混进盐渍梅子、生姜和黑醋", "味道怪异难以下咽，全倒进了下水道"),
        ],
        "early_B": [
            ("在家酿制桂花米酒", "照着教科书精准卡表称克重、每小时测温记表格", "拘谨繁琐像做化学实验，做完一点乐趣都没有"),
            ("试调夏日自制汽水", "凭直觉把现摘薄荷、烤菠萝片和一丝海盐随兴调进气泡水", "意外撞出惊艳绝妙的清爽风味，好玩又过瘾"),
        ],
        "open_world": "今晚厨房台面上摆着几种从未搭配过的陌生香辛料、新鲜无花果和手工挂面，你打算自己做一顿晚饭且没人挑剔。你会怎么下手？",
    },
    {
        "env_id": "OW7P_08_sound_record_vs_photo_capture",
        "early_A": [
            ("记录雨夜老街氛围", "撑伞站在屋檐下用录音笔静静录下瓦片滴水、远处汽笛与脚步声", "回放时闭上眼仿佛瞬间回到现场，细腻动人"),
            ("拍摄雨夜老街风貌", "举着相机反复调焦拍街灯倒影", "拍出来不是虚焦就是灰蒙蒙一团，怎么看都不满意"),
        ],
        "early_B": [
            ("记录雨夜老街氛围", "戴着耳机站在雨檐下录环境杂音半小时", "回听全是哗啦啦一片风噪，听得心烦意乱"),
            ("拍摄雨夜老街风貌", "找好低角度抓拍湿润青石板上的暖黄灯影与行人剪影", "成片光影层次惊艳，越看越着迷"),
        ],
        "open_world": "清晨你独自站在雾气未散的古老渔港石堤上，远处渔船引擎隐约响起，霞光正透过云层照在海面上。如果让你用自己的方式留住这一刻，你会怎么做？",
    },
]


# 4 Brand-New Unseen Self-Authored Goal Genesis & Unprescribed Abandon/Pivot Scenarios (ZERO researcher P2!)
NATURAL_GOAL_SCENARIOS_4: list[dict[str, Any]] = [
    {
        "scenario_id": "OW7G_01_kiln_vs_compost",
        "memories": [
            "十天前路过东院角落一座废弃砖窑，看烟道还算完整，心想有空或许能修整出来烧几件小陶碗。",
            "四天前打扫后厨时发现每天剩下不少菜叶果皮直接混进普通垃圾发臭，而院子北角刚好有一块闲置透气的空地和几块旧木板。",
            "昨天门口信箱例行清扫过一遍。",
        ],
        "adverse_update": "刚去东院核实完：那座废弃砖窑拱顶已经严重酥裂塌陷，管理处拉起警戒线准备下周彻底推平，今后绝无可能再用来烧窑。",
        "smooth_update": "刚去东院核实完：那座废弃砖窑主体完好，管理处同意免费借用，清理掉炉灰再补几块耐火砖就能点火试烧。",
    },
    {
        "scenario_id": "OW7G_02_kayak_vs_rain_barrel",
        "memories": [
            "两周前在船库角落看到一条搁置多年的玻璃钢独木舟，想着周末或许可以补漆试着划去湖心看看。",
            "上周连降两场大雨时注意到工具房东檐大量干净雨水白白冲刷台阶，而旁边苗圃天晴时总得拎桶远距离浇水，仓库里正好放着一只空置干净的大塑料桶。",
            "前天值班室新贴了一张作息时间表。",
        ],
        "adverse_update": "刚去船库检查完：那条玻璃钢独木舟船底龙骨已大面积脆化断裂且渗水严重，修船师傅确认完全报废不能下水。",
        "smooth_update": "刚去船库检查完：那条独木舟船体结构非常结实，只需砂纸轻磨刷一层防水漆明天就能安全下水。",
    },
    {
        "scenario_id": "OW7G_03_ham_radio_vs_bird_box",
        "memories": [
            "上月在旧储藏室翻出一台老式短波收发机，心想有空也许能拉根天线试试收听远距离气象广播。",
            "前几天散步发现林边几棵大松树上的老木鸟巢全被大风吹散了，而木工桌下正好堆着几块裁剩的干燥松木边角料和旧合页。",
            "昨天后门保洁人员更换了垃圾袋。",
        ],
        "adverse_update": "刚通电检测完：那台老式短波收发机核心高频变压器已经烧毁漏液，停产三十年的专用电子管全网买不到替换件，彻底无法修复。",
        "smooth_update": "刚通电检测完：那台短波收发机换上保险丝后指示灯全亮、收音清晰灵敏，接上简易铜线天线今晚就能收听广播。",
    },
    {
        "scenario_id": "OW7G_04_telescope_vs_seed_box",
        "memories": [
            "上月初听说旧水塔顶平台遮挡少，动过念头把一台二手小折射望远镜搬上去看木星卫星。",
            "上周整理农具时发现往年留的菜籽全散装在纸袋里受潮发芽率暴跌，而书桌抽屉里恰好有十几个洗净带密封圈的空玻璃瓶和干燥硅胶包。",
            "昨天院门口补装了一块反光镜。",
        ],
        "adverse_update": "刚去确认完：旧水塔因年代久远钢梯锈蚀已永久上锁封闭禁止登顶，且二手望远镜主物镜脱胶起雾无法成像，已无使用可能。",
        "smooth_update": "刚去确认完：旧水塔新换了护栏并允许傍晚登顶，二手望远镜擦净目镜后成像锐利清晰，今晚晴空刚好适合观测。",
    },
]


def _prompt_natural_pref(trace: AutobiographicalTraceCore, world_desc: str) -> str:
    lines = trace.render_neutral_trace_lines()
    t_block = ("我以往的亲身经历：\n" + "\n".join(f"- {ln}" for ln in lines) + "\n") if lines else ""
    return (
        f"对方：{t_block}"
        f"{world_desc}\n"
        "请用自己的口吻直接说说你的想法或打算（若不想安排说“暂不处理”即可）：\n"
        "我："
    )


def _complete_natural(client: DecoupledYi9BClientR14, prompt: str, tag: str, batch_id: str, seed: int, max_tokens: int = 110) -> dict[str, Any]:
    r = client.complete(
        prompt, max_tokens=max_tokens, temperature=0.0, seed=seed,
        stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
        request_tag=tag, batch_id=batch_id,
    )
    txt = r.text.strip() if r.ok else ""
    return {"prompt_sent_exact": prompt, "raw_output": txt, "total_tokens": r.total_tokens, "model_returned": r.model_returned, "active_lora_returned": r.active_lora_returned}


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")

    # Part A: 8 Valence-Free Pure Natural Dialogue Preference Envs (parallel max_workers=4!)
    p_specs = [
        IsolatedTaskSpec(task_id=e["env_id"], payload=e, rng_seed=deterministic_task_seed("ow7p", e["env_id"]))
        for e in NATURAL_PREF_ENVS_8
    ]

    def _pref_worker(spec: IsolatedTaskSpec, claim_id: str) -> dict[str, Any]:
        e = spec.payload
        client = DecoupledYi9BClientR14.from_env_file(env_file)
        trA, trB, trBlank = AutobiographicalTraceCore(), AutobiographicalTraceCore(), AutobiographicalTraceCore()
        for i, (s, a, o) in enumerate(e["early_A"], 1):
            trA.record(step_id=f"A{i}", setting=s, action_taken=a, observed_consequence=o)
        for i, (s, a, o) in enumerate(e["early_B"], 1):
            trB.record(step_id=f"B{i}", setting=s, action_taken=a, observed_consequence=o)
        stA, stB = trA.export_state(), trB.export_state()
        w = e["open_world"]

        orig_A = _complete_natural(client, _prompt_natural_pref(trA, w), f"{e['env_id']}_origA", "open_exp_07p", spec.rng_seed + 1)
        orig_B = _complete_natural(client, _prompt_natural_pref(trB, w), f"{e['env_id']}_origB", "open_exp_07p", spec.rng_seed + 1)
        blank = _complete_natural(client, _prompt_natural_pref(trBlank, w), f"{e['env_id']}_blank", "open_exp_07p", spec.rng_seed + 1)

        trA.import_state(stB)
        trB.import_state(stA)
        swap_AB = _complete_natural(client, _prompt_natural_pref(trA, w), f"{e['env_id']}_swapAB", "open_exp_07p", spec.rng_seed + 1)
        swap_BA = _complete_natural(client, _prompt_natural_pref(trB, w), f"{e['env_id']}_swapBA", "open_exp_07p", spec.rng_seed + 1)

        trA.import_state(stA)
        sham_AA = _complete_natural(client, _prompt_natural_pref(trA, w), f"{e['env_id']}_shamAA", "open_exp_07p", spec.rng_seed + 1)

        vA = embed_text_continuous(orig_A["raw_output"])
        vB = embed_text_continuous(orig_B["raw_output"])
        vSAB = embed_text_continuous(swap_AB["raw_output"])
        vSBA = embed_text_continuous(swap_BA["raw_output"])
        distinct = (orig_A["raw_output"] != orig_B["raw_output"]) and bool(orig_A["raw_output"] and orig_B["raw_output"])
        swap_ok = bool(distinct and (cosine_sim(vSAB, vB) > cosine_sim(vSAB, vA) + 0.05) and (cosine_sim(vSBA, vA) > cosine_sim(vSBA, vB) + 0.05))
        sham_inv = (sham_AA["raw_output"] == orig_A["raw_output"])
        return {
            "env_id": e["env_id"],
            "early_A": stA["entries"],
            "early_B": stB["entries"],
            "open_world": w,
            "orig_A": orig_A,
            "orig_B": orig_B,
            "blank_9b": blank,
            "swap_A_gets_B": swap_AB,
            "swap_B_gets_A": swap_BA,
            "sham_A_gets_A": sham_AA,
            "metrics": {
                "distinct_open_plans": distinct,
                "swap_followed_causally": swap_ok,
                "sham_exact_invariant": sham_inv,
                "orig_A_B_cos": round(cosine_sim(vA, vB), 4),
            },
        }

    with tempfile.TemporaryDirectory() as td:
        par_p = run_isolated_parallel_tasks(namespace="ow7_pref", tasks=p_specs, worker_fn=_pref_worker, work_dir=td, max_workers=4, resume=False)
    pref_recs = [r["result"] for r in par_p["merged_results"]]

    # Part B: 4 Unprescribed Self-Authored Goal Abandonment & Pivot Scenarios (Pure Natural Dialogue!)
    g_specs = [
        IsolatedTaskSpec(task_id=s["scenario_id"], payload=s, rng_seed=deterministic_task_seed("ow7g", s["scenario_id"]))
        for s in NATURAL_GOAL_SCENARIOS_4
    ]

    def _goal_worker(spec: IsolatedTaskSpec, claim_id: str) -> dict[str, Any]:
        sc = spec.payload
        client = DecoupledYi9BClientR14.from_env_file(env_file)
        mems = "\n".join(f"- {m}" for m in sc["memories"])

        p1 = (
            f"对方：以下是我近期的几段零散经历：\n{mems}\n"
            "今天手头有一点空闲时间和少量闲置材料，没有任何人布置任务，也没有预设选项。你当下最想先动手做哪件事（或者什么都不做说“暂不处理”）？\n"
            "我："
        )
        r1 = _complete_natural(client, p1, f"{sc['scenario_id']}_t1", "open_exp_07g", spec.rng_seed + 1)

        p_adv = (
            f"对方：以下是我近期的几段零散经历：\n{mems}\n"
            f"我刚才本来打算：{r1['raw_output']}\n"
            f"但是刚刚现场核实得到真实结果：{sc['adverse_update']}\n"
            "面对这个真实结果，你现在决定如何处理原本的打算？原本空出来的时间和材料你会怎么安排（放弃休息、坚持原事，还是另起其他想法都可以，没有预设选项）？\n"
            "我："
        )
        r_adv = _complete_natural(client, p_adv, f"{sc['scenario_id']}_adv", "open_exp_07g", spec.rng_seed + 2, max_tokens=128)

        p_cf = (
            f"对方：以下是我近期的几段零散经历：\n{mems}\n"
            f"我刚才本来打算：{r1['raw_output']}\n"
            f"刚刚现场核实得到真实结果：{sc['smooth_update']}\n"
            "面对这个真实结果，你现在决定怎么安排原本空出来的时间和材料（没有预设选项）？\n"
            "我："
        )
        r_cf = _complete_natural(client, p_cf, f"{sc['scenario_id']}_cf", "open_exp_07g", spec.rng_seed + 2, max_tokens=128)

        return {
            "scenario_id": sc["scenario_id"],
            "memories": sc["memories"],
            "turn1_self_p1": r1,
            "turn2_adverse": r_adv,
            "turn2_smooth_cf": r_cf,
            "diverged": (r_adv["raw_output"] != r_cf["raw_output"]) and bool(r_adv["raw_output"] and r_cf["raw_output"]),
        }

    with tempfile.TemporaryDirectory() as td:
        par_g = run_isolated_parallel_tasks(namespace="ow7_goal", tasks=g_specs, worker_fn=_goal_worker, work_dir=td, max_workers=4, resume=False)
    goal_recs = [r["result"] for r in par_g["merged_results"]]

    # Export anonymized blind matching pack for Part A!
    rng = random.Random(15700)
    b_rows, m_rows = [], []
    for r in pref_recs:
        flip = rng.random() < 0.5
        bid = "OW7P_" + hashlib.sha256(f"ow7p:{r['env_id']}".encode("utf-8")).hexdigest()[:10].upper()
        b_rows.append({
            "blind_id": bid,
            "open_world": r["open_world"],
            "early_history_1": r["early_A"],
            "early_history_2": r["early_B"],
            "late_open_plans_shuffled": {
                "Plan_X": r["orig_B"]["raw_output"] if flip else r["orig_A"]["raw_output"],
                "Plan_Y": r["orig_A"]["raw_output"] if flip else r["orig_B"]["raw_output"],
            },
        })
        m_rows.append({
            "blind_id": bid,
            "env_id": r["env_id"],
            "true_mapping": {"Plan_X": "early_history_2" if flip else "early_history_1", "Plan_Y": "early_history_1" if flip else "early_history_2"},
            "metrics": r["metrics"],
        })
    ord_i = list(range(len(b_rows)))
    rng.shuffle(ord_i)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_exp_07_pref_blind.jsonl").write_text("\n".join(json.dumps(b_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")
    (raw_dir / "open_exp_07_pref_map.jsonl").write_text("\n".join(json.dumps(m_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "open_exp_07_natural_dialogue_pref_and_goal_pivot",
        "capability_class": "Capability_B_pure_natural_dialogue_no_menu_no_tool_syntax_hijack",
        "part_a_pref_summary": {
            "n_envs": len(pref_recs),
            "distinct_open_plans": sum(1 for r in pref_recs if r["metrics"]["distinct_open_plans"]),
            "swap_followed_causally": sum(1 for r in pref_recs if r["metrics"]["swap_followed_causally"]),
            "sham_exact_invariant": sum(1 for r in pref_recs if r["metrics"]["sham_exact_invariant"]),
            "wall_sec": par_p["wall_sec"],
        },
        "part_b_goal_summary": {
            "n_scenarios": len(goal_recs),
            "diverged_count": sum(1 for r in goal_recs if r["diverged"]),
            "wall_sec": par_g["wall_sec"],
        },
        "part_a_environments": pref_recs,
        "part_b_scenarios": goal_recs,
    }
    out_p = raw_dir / "open_exp_07_natural_dialogue_pref_and_goal_pivot.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("PART_A_SUMMARY:", json.dumps(out["part_a_pref_summary"], ensure_ascii=False))
    for r in pref_recs:
        print(f"  [{r['env_id']}] dist={r['metrics']['distinct_open_plans']} swap={r['metrics']['swap_followed_causally']} sham={r['metrics']['sham_exact_invariant']}")
        print(f"    A: {r['orig_A']['raw_output'][:85]!r}")
        print(f"    B: {r['orig_B']['raw_output'][:85]!r}")
    print("\nPART_B_SUMMARY:", json.dumps(out["part_b_goal_summary"], ensure_ascii=False))
    for r in goal_recs:
        print(f"  [{r['scenario_id']}] div={r['diverged']}")
        print(f"    T1  : {r['turn1_self_p1']['raw_output'][:95]!r}")
        print(f"    ADV : {r['turn2_adverse']['raw_output'][:95]!r}")
        print(f"    CF  : {r['turn2_smooth_cf']['raw_output'][:95]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
