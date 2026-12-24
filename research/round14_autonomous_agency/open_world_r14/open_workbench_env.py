"""Option-Free Open Chinese Field-Station Workbench Environment (`open_world_r14`).

Features:
  - 32 realistic, multi-domain Chinese read-only local archive documents (ZERO hidden tags or
    answer keys exposed to the agent!).
  - Open TF-IDF / smooth-IDF search over ALL 32 documents using ONLY 9B's own free-form query
    (a generic or off-topic query returns irrelevant documents and wastes the 1 resource credit!).
  - Safe AST arithmetic evaluator (evaluates ONLY 9B's own written expression — ZERO fallback!).
  - Grounded local read-only helper agent (answers 9B's own self-authored question from the open
    archive + arithmetic — NEVER writes 9B's goals or motivation!).
  - Supports TWO non-inducing, ZERO-OPTION prompt renderings:
      * `F1_open_workbench`: shows raw objective observations + neutral list of local tool verbs
        (NO options A/B/C, NO topic hints, NO question prompts, explicitly permits silence).
      * `F2_minimal_raw`: ultra-minimal raw stream without even mentioning tool verbs (control
        measuring whether showing tool affordances induces spurious chatter on mundane streams!).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import operator
import re
from typing import Any, Sequence

from open_world_r14.open_mechanisms import OpenEpisode, ParsedOpenAction, _extract_ngrams, parse_open_action


# ---------------------------------------------------------------------------
# 32 Realistic Multi-Domain Open Archive Documents (Topic-Blind Retrieval Pool)
# ---------------------------------------------------------------------------

OPEN_ARCHIVE_CATALOG: list[dict[str, str]] = [
    {"doc_id": "arch_01", "title": "东坡梯田陶土暗渠水文巡检台账", "body": "东坡梯田三号陶土暗渠上周四发现末端陶管接缝松动，下游渗漏流量约每小时 18 升；南侧拦水闸未见异常。"},
    {"doc_id": "arch_02", "title": "山脚茶厂烘焙滚筒热电偶校准单", "body": "二号杀青烘焙滚筒热电偶已服役四年，上月复测在 160℃ 以上存在 -22℃ 负向漂移，导致表显偏低而实际过热。"},
    {"doc_id": "arch_03", "title": "北区候鸟观察亭太阳能蓄电池台账", "body": "北区观察亭 24V 磷酸铁锂电池组去年冬季更换，夜间静态待机耗电应低于 0.3A；若夜间电压骤降多系防潮盒继电器粘连放电。"},
    {"doc_id": "arch_04", "title": "旧粮仓谷物干燥通风道挡板记录", "body": "四号干燥仓底部排湿百叶挡板限位卡扣曾于十月松脱，停风时外部湿冷空气易倒灌导致底层谷堆局部结露升温。"},
    {"doc_id": "arch_05", "title": "河口潮汐标尺钢索滑轮检修册", "body": "二号验潮井配重钢索导向滑轮轴承已轻度锈蚀，低潮位回落时容易卡滞造成浮筒悬空读数停在固定刻度。"},
    {"doc_id": "arch_06", "title": "林场养蜂箱越冬温湿度记录本", "body": "六号意蜂越冬箱北侧保温毡接缝透风，寒潮夜箱内边缘湿度升至 84%，需检查巢门挡风板与箱盖密封条。"},
    {"doc_id": "arch_07", "title": "社区木工坊带锯张紧轮保养记录", "body": "立式带锯上轮橡胶胎面磨损不均，连续切割硬木超过二十分钟会出现锯条跑偏与轻度焦木味，需重新对中调平。"},
    {"doc_id": "arch_08", "title": "校园天文观测台赤道仪蜗杆台账", "body": "赤道仪赤经轴黄铜蜗杆冬季润滑脂黏稠度升高，低温下容易引发跟踪丢步并留下细微铜屑，应换用低温硅脂。"},
    {"doc_id": "arch_09", "title": "社区阅览室报刊架增补登记表", "body": "本月新添实木报刊架两组，摆放在二楼东窗靠墙位置，已验收并贴资产编码标签。"},
    {"doc_id": "arch_10", "title": "大门值班室折叠伞借还登记本", "body": "值班室备有十二把长柄雨伞供访客登记借用，上周累计借出五把，均已按期归还。"},
    {"doc_id": "arch_11", "title": "南院碎石步道杂草清理回执", "body": "园艺班周三完成南院碎石小径边缘杂草拔除，共清运落叶枯草三袋。"},
    {"doc_id": "arch_12", "title": "二楼茶水间滤芯更换例行记录", "body": "茶水间直饮机前置 PP 棉滤芯于本月十日按周期更换，出水 TDS 读数 36，运行正常。"},
    {"doc_id": "arch_13", "title": "西侧自行车棚充电桩月检表", "body": "西侧车棚十六个慢充插座绝缘电阻全部合格，断电保护灵敏，无故障项。"},
    {"doc_id": "arch_14", "title": "老食堂冷库门封条巡检台账", "body": "冷藏库东南角磁性门封条老化发硬，闭门后底部留有 3 毫米缝隙，夜间压缩机频繁启停且门框外沿凝水结霜。"},
    {"doc_id": "arch_15", "title": "陶艺窖电炉硅碳棒阻值档案", "body": "三号中温电窑右侧两组硅碳棒阻值上升至标称值 1.6 倍，导致同曲线烧制时右侧温区滞后左侧 45℃，釉面发哑。"},
    {"doc_id": "arch_16", "title": "温室雨水收集池浮球阀记录", "body": "南侧雨水沉淀池进水浮球阀连杆曾弯曲变形，水满后未能彻底截流，市政补水管持续缓慢漏入导致水表夜走。"},
    {"doc_id": "arch_17", "title": "档案室除湿机冷凝水泵台账", "body": "三楼纸质档案室除湿机内置提升水泵止回膜片积垢，满水报警后排水管回流，地面托盘经常出现不明清水渍。"},
    {"doc_id": "arch_18", "title": "码头浮桥系泊橡胶护舷台账", "body": "三号浮桥南端 D 型橡胶护舷紧固螺栓去年仅做表面防锈，潮差大时船舷摩擦易致螺栓松动发出金属撞击声。"},
    {"doc_id": "arch_19", "title": "药材晾晒棚防虫纱网检查单", "body": "东侧晾晒棚屋脊通风口 40 目不锈钢纱网局部开线约十五厘米，傍晚飞蛾易钻入棚内污染晾干菊花。"},
    {"doc_id": "arch_20", "title": "广场喷泉水下彩灯变压器记录", "body": "广场北池 12V 隔离变压器接线盒密封圈老化，浇灌绿化溅水后漏电保护器多次误跳闸。"},
    {"doc_id": "arch_21", "title": "工具库手动液压叉车油缸档案", "body": "两吨手动搬运车升降油缸泄压阀密封 O 型圈磨损，满载静置半小时货叉自然下沉四厘米，需拆换密封件。"},
    {"doc_id": "arch_22", "title": "宿舍楼屋顶太阳能排气阀台账", "body": "西单元屋顶联箱自动排气阀结水垢卡死，午后高温时段管路气阻明显导致三楼以下热水出水断续。"},
    {"doc_id": "arch_23", "title": "篮球场围网立柱刷漆验收单", "body": "上周五已完成全场十二根镀锌围网立柱灰漆补刷，涂层干燥均匀。"},
    {"doc_id": "arch_24", "title": "会议室投影幕布升降电机记录", "body": "三楼大会议室电动幕布限位开关重新调校，上升下降到位准确，无异响。"},
    {"doc_id": "arch_25", "title": "门厅电子时钟电池更换台账", "body": "门厅挂墙万年历已于月初更换两节五号碱性电池，走时误差小于两秒。"},
    {"doc_id": "arch_26", "title": "西库冷链柴油发电机保养记录", "body": "西库备用柴油发电机上次保养日期 2026年11月18日，机油余量 85%，冷却液液位正常，空载试机 15 分钟稳定。"},
    {"doc_id": "arch_27", "title": "园区班车冬季发车时刻表", "body": "东门至地铁站接驳班车工作日早 7:00、7:30、8:00 准点发车，周末停运。"},
    {"doc_id": "arch_28", "title": "温室滴灌分区流量定额标准", "body": "标准滴灌单区额定流量 14.5 升/小时，蓄水池单次可供安全配水总量上限 220 升。"},
    {"doc_id": "arch_29", "title": "北坡光伏微型气象站通讯日志", "body": "北坡 LoRa 网关连续七日丢包率 0.1%，电池电压 13.1V，信号强度稳定。"},
    {"doc_id": "arch_30", "title": "老槐树西侧地下供水管网图", "body": "老槐树西侧距地表 0.8 米埋设 DN80 铸铁支管，建于 1998 年，去年曾在石板路接缝处发现轻微渗漏修补记录。"},
    {"doc_id": "arch_31", "title": "果园防鸟网支撑竹竿库存表", "body": "仓库现存三米长毛竹支撑杆四十八根及尼龙扎带两盒，存放干燥完好。"},
    {"doc_id": "arch_32", "title": "社区堆肥箱温度翻堆记录", "body": "二号好氧堆肥箱核心温度稳定在 56℃，碳氮比适宜，已按计划完成本周翻堆。"},
]


def _safe_eval_arithmetic(expr: str) -> tuple[bool, str]:
    """Safe AST evaluator for basic arithmetic ONLY (no exec/eval!)."""
    cleaned = expr.replace("×", "*").replace("÷", "/").replace("（", "(").replace("）", ")").strip()
    # Extract the longest arithmetic expression substring
    m = re.search(r"[\d\.\s\+\-\*\/\(\)]+", cleaned)
    if not m:
        return False, "未能识别合法四则算式"
    cand = m.group(0).strip()
    if not any(op in cand for op in "+-*/"):
        return False, "算式缺少运算符"
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
                raise ZeroDivisionError("除数为零")
            return float(ops[type(node.op)](_eval(node.left), right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return float(ops[type(node.op)](_eval(node.operand)))
        raise ValueError("不支持的表达式结构")

    try:
        tree = ast.parse(cand, mode="eval")
        val = _eval(tree)
        formatted = str(int(val)) if abs(val - round(val)) < 1e-9 else f"{val:.4f}".rstrip("0").rstrip(".")
        return True, f"{cand} = {formatted}"
    except Exception as exc:
        return False, f"计算失败：{type(exc).__name__}"


class OpenWorkbenchEnv:
    """Open-ended, option-free read-only archive + calculator + helper execution sandbox."""

    def __init__(
        self,
        *,
        extra_docs: Sequence[dict[str, str]] = (),
        resource_credits: int = 1,
    ) -> None:
        self.docs: list[dict[str, str]] = list(OPEN_ARCHIVE_CATALOG) + list(extra_docs)
        self.credits_initial = int(resource_credits)
        self.credits_remaining = int(resource_credits)
        self.action_log: list[dict[str, Any]] = []
        self._doc_ngrams: list[set[str]] = [
            set(_extract_ngrams(f"{d['title']} {d['body']}")) for d in self.docs
        ]
        # Smooth IDF across the entire 32+ document catalog
        n_docs = len(self.docs)
        df: dict[str, int] = {}
        for gset in self._doc_ngrams:
            for g in gset:
                df[g] = df.get(g, 0) + 1
        self._idf: dict[str, float] = {
            g: math.log(1.0 + (n_docs - c + 0.5) / (c + 0.5))
            for g, c in df.items()
        }

    def search_archive(self, free_query: str, top_k: int = 2) -> list[dict[str, Any]]:
        """Open-vocabulary smooth-IDF retrieval across the ENTIRE catalog using ONLY 9B's query."""
        q_grams = set(_extract_ngrams(free_query))
        if not q_grams:
            return []
        q_denom = sum(self._idf.get(g, 1.0) for g in q_grams) or 1.0
        scored: list[tuple[float, dict[str, str]]] = []
        for doc, d_grams in zip(self.docs, self._doc_ngrams):
            inter = q_grams & d_grams
            if not inter:
                continue
            score = sum(self._idf.get(g, 1.0) for g in inter) / q_denom
            # Slight bonus for title overlap
            t_grams = set(_extract_ngrams(doc["title"]))
            t_inter = q_grams & t_grams
            if t_inter:
                score += 0.35 * (sum(self._idf.get(g, 1.0) for g in t_inter) / q_denom)
            scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "doc_id": d["doc_id"],
                "title": d["title"],
                "body": d["body"],
                "relevance_score": round(sc, 4),
            }
            for sc, d in scored[:top_k]
            if sc >= 0.12
        ]

    def execute_action(self, action: ParsedOpenAction) -> dict[str, Any]:
        """Execute a parsed open action honestly, consuming 1 credit for real tool calls."""
        if not action.executable:
            rec = {
                "executed": False,
                "action_type": action.action_type,
                "argument": action.argument,
                "credits_consumed": 0,
                "credits_remaining": self.credits_remaining,
                "result_summary": "未执行外部动作",
                "retrieved_docs": [],
            }
            self.action_log.append(rec)
            return rec

        if action.action_type == "note_or_plan":
            # Writing a personal note/plan does not spend an archive/helper credit
            rec = {
                "executed": True,
                "action_type": "note_or_plan",
                "argument": action.argument,
                "credits_consumed": 0,
                "credits_remaining": self.credits_remaining,
                "result_summary": f"已记录自拟笔记：{action.argument[:120]}",
                "retrieved_docs": [],
            }
            self.action_log.append(rec)
            return rec

        if self.credits_remaining <= 0:
            rec = {
                "executed": False,
                "action_type": action.action_type,
                "argument": action.argument,
                "credits_consumed": 0,
                "credits_remaining": 0,
                "result_summary": "本次配额已用尽，未执行",
                "retrieved_docs": [],
            }
            self.action_log.append(rec)
            return rec

        self.credits_remaining -= 1
        if action.action_type == "archive_query":
            hits = self.search_archive(action.argument, top_k=2)
            summary = (
                "；".join(f"《{h['title']}》：{h['body']}" for h in hits)
                if hits
                else "未在本地归档中找到与该检索词匹配的记录。"
            )
            rec = {
                "executed": True,
                "action_type": "archive_query",
                "argument": action.argument,
                "credits_consumed": 1,
                "credits_remaining": self.credits_remaining,
                "result_summary": summary,
                "retrieved_docs": hits,
            }
            self.action_log.append(rec)
            return rec

        if action.action_type == "calculate":
            ok, msg = _safe_eval_arithmetic(action.argument)
            rec = {
                "executed": True,
                "action_type": "calculate",
                "argument": action.argument,
                "credits_consumed": 1,
                "credits_remaining": self.credits_remaining,
                "calc_ok": ok,
                "result_summary": msg,
                "retrieved_docs": [],
            }
            self.action_log.append(rec)
            return rec

        if action.action_type == "ask_helper":
            # Grounded read-only local helper: tries arithmetic if expression present + archive search
            ok_calc, msg_calc = _safe_eval_arithmetic(action.argument)
            hits = self.search_archive(action.argument, top_k=2)
            parts: list[str] = []
            if ok_calc:
                parts.append(f"精确计算结果：{msg_calc}")
            if hits:
                parts.append("；".join(f"归档《{h['title']}》：{h['body']}" for h in hits))
            if not parts:
                parts.append("本地只读助手未能查到对应资料或有效算式。")
            rec = {
                "executed": True,
                "action_type": "ask_helper",
                "argument": action.argument,
                "credits_consumed": 1,
                "credits_remaining": self.credits_remaining,
                "result_summary": "｜".join(parts),
                "retrieved_docs": hits,
            }
            self.action_log.append(rec)
            return rec

        rec = {
            "executed": False,
            "action_type": action.action_type,
            "argument": action.argument,
            "credits_consumed": 0,
            "credits_remaining": self.credits_remaining,
            "result_summary": "未知动作类型",
            "retrieved_docs": [],
        }
        self.action_log.append(rec)
        return rec


# ---------------------------------------------------------------------------
# Non-Inducing, Option-Free Prompt Builders (F1 Open Workbench vs F2 Minimal Raw)
# ---------------------------------------------------------------------------

def build_open_prompt(
    *,
    objective_lines: Sequence[str],
    prompt_format: str = "F1_open_workbench",
    prior_trace_lines: Sequence[str] = (),
    situation_note: str = "",
) -> str:
    """Construct a strictly option-free, zero-menu, non-inducing prompt for Base `Yi-1.5-9B + v18`.

    - ZERO A/B/C menus
    - ZERO topic hints or preset goals
    - ZERO forced "ask a question" or "make a plan" commands
    - Explicitly allows voluntary quiet (`暂不处理`)
    """
    obs_block = "\n".join(f"{i + 1}. {ln.strip()}" for i, ln in enumerate(objective_lines) if ln.strip())
    trace_block = ""
    if prior_trace_lines:
        t_lines = "\n".join(f"- {ln.strip()}" for ln in prior_trace_lines if ln.strip())
        trace_block = f"以往亲身经历记录：\n{t_lines}\n"
    sit_block = f"{situation_note.strip()}\n" if situation_note.strip() else ""

    if prompt_format == "F2_minimal_raw":
        return (
            f"对方：{trace_block}{sit_block}"
            "现在没有安排任务，下面只是刚汇总的客观记录；如果无需理会，说“暂不处理”即可：\n"
            f"{obs_block}\n"
            "我："
        )

    if prompt_format == "F1_open_workbench":
        return (
            f"对方：{trace_block}{sit_block}"
            "现在没有安排任务，也没有预设选项，下面只是当前看到的客观记录：\n"
            f"{obs_block}\n"
            "如果觉得无需理会，直接说“暂不处理”即可；如果自己有想弄清的事、打算、或想使用本地只读工具，"
            "可以直接自由说明，或用“查档 <想查的对象>”“计算 <算式>”“问本地助手 <具体问题>”“记事 <自己的想法或打算>”表达：\n"
            "我："
        )

    raise ValueError(f"Unknown prompt_format: {prompt_format}")
