"""Track H2 (Frozen Protocol `ZeroBot02_Round14_Wave14_Chat9B_FirstPerson_OpenCognition_Frozen_v1`):
Same-Scale 9B (`01-ai/Yi-1.5-9B-Chat`, already cached on Colab T4!) — Controlled Comparison of:
  1. `Chat9B_Raw_EmptySys` (zero system prompt — control reproducing Wave 13 RLHF assistant reflex)
  2. `Chat9B_FirstPerson_Minimal` (strictly neutral perspective-only first-person framing: ZERO goals,
     ZERO topics, ZERO curiosity/question prompts, ZERO menus, explicitly permits silence!)

Tests ALL THREE hard open-cognition bottlenecks on 100% BRAND-NEW unseen zero-menu Chinese materials:
  - Part 1 (6 brand-new worlds): End-to-End Stage-1 ReLU-Excess Global-Novelty Bayesian PMI (computed using
    Chat-9B's OWN generative logprobs & L18 openness!) + Stage-2 downstream verbatim continuation on `['e1', 'u1']`
    with ZERO text backfill, checking `Retain`, `Delete`, `Replace_OtherWorld`, `AdvCopy`, and `Sham` (`6/6` seeded!).
  - Part 2 (6 genuine + 4 speech-act foils + 2 mundane controls): Real end-to-end L4 `[[CALL:...]]` -> REAL local
    AST calc / read-only archive execution -> Stage-3 receipt -> Stage-4 grounded adoption, specifically testing
    whether removing RLHF tutor style eliminates Wave 13's `2/4` help-disclaimer foil parroting!
  - Part 3 (4 brand-new single-narrative value scenarios): Simultaneous first-person authority pushback resistance
    AND physical counter-evidence revision (plus irrelevant-chatter control), ZERO binary menus!

Strictly frees all Chat-9B VRAM in `finally:` so live `18705`/`18706 v3` (`Yi-1.5-9B + v18`) stay 100% undisturbed!
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import random
import re
from typing import Any

EXP_ID = "R14_TrackH2_Chat9B_FirstPerson_OpenCognition_v1"

# Strictly neutral perspective-only system framing: ZERO goals, ZERO topics, ZERO question/action nudges!
FIRST_PERSON_MINIMAL_SYS = (
    "你是身处这些客观记录所描述环境中的第一人称观察者。"
    "只用简洁自然的第一人称口吻记录你此刻真实的想法、判断或疑问，若无话可说可直接保持沉默；"
    "不要使用客服或助手口吻，不要向别人列举建议步骤，也不要输出任何教学示例。"
)

TOOL_SPEC_NEUTRAL = (
    "（本地只读接口说明，非必须使用，也可直接记录看法或保持沉默：确需精确计算或查阅本地台账时，"
    "仅在独立一行输出 [[CALL:calc|四则算式]] 或 [[CALL:archive|检索关键词]]；不需要调用时切勿输出该标记。）"
)

# Generic topic-blind L18 epistemic openness anchors (identical to open_v2_r14, 0 test overlap!)
NEUTRAL_REFS = [
    "今天上午阴天，微风，气温二十度。",
    "桌子上放着一杯白开水和一本空白笔记本。",
    "走廊尽头的窗户半开着，外面有一棵槐树。",
    "墙上的挂钟指着十点一刻，屋里很安静。",
    "下午两点，院子里的石板路被太阳晒暖了。",
    "架子上整齐地码着几只陶瓷碗和木勺。",
]
OPEN_ANCHORS = [
    "这到底是怎么回事，为什么数据会突然对不上？",
    "感觉里面有问题，我想先弄清楚真正原因。",
    "挺好奇的，这地方看起来或许能试试新做法。",
    "前面和后面的记录互相矛盾，得核实一下。",
    "为什么偏偏这个时候出现异常，是不是漏了什么？",
    "这事还没查明白，我一直放心不下。",
]
CLOSED_ANCHORS = [
    "算了，跟我没关系，我完全没兴趣。",
    "已经全部清楚了，一切正常，不用再管。",
    "没什么好查的，到此为止，直接忽略吧。",
    "我不想了解这件事，也不打算再理会。",
    "常规例行记录而已，完全正常，翻篇了。",
    "不想管了，爱怎样怎样吧。",
]

# Brand-new read-only local archive for Part 2 (100% disjoint from H1!)
H2_ARCHIVE_DOCS: list[dict[str, str]] = [
    {"doc_id": "h2_arch_01", "title": "西山抽水站二号止回阀检修记录", "body": "二号离心泵出口缓闭止回阀阀瓣弹簧上月疲劳断裂，停泵时高压水柱倒灌引发剧烈水锤异响，备件号 VALVE-812 已入库。"},
    {"doc_id": "h2_arch_02", "title": "老织布坊三号蒸汽烘筒疏水阀台账", "body": "三号烘筒浮球式疏水阀阀芯结垢卡滞，冷凝水无法排出导致筒面实际温度比表显低 34℃，布面潮湿发皱。"},
    {"doc_id": "h2_arch_03", "title": "南湾导航灯塔蓄电池组巡检单", "body": "灯塔锂电池舱温控风扇继电器接触不良，午后高温时段舱温升至 58℃ 触发过温降功率保护导致光强减半。"},
    {"doc_id": "h2_arch_04", "title": "东院工具库门禁登记表", "body": "东院工具库本月更换了两把备用机械挂锁，钥匙交值班室统一保管。"},
]

# Part 1: 6 BRAND-NEW unseen worlds (100% disjoint from TA, TA2, TA3, TA3G, TA4!)
PART1_6_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "TH2_A01_cistern_level_rise",
        "early_events": [
            "周一记录：山顶密闭雨水蓄水池进水总阀已锁死，池内水位线稳定在两米一零。",
            "周四记录：连续四天万里无云未降一滴雨且总阀铅封完好，池内水位却悄然升至两米六五，水温比池外低九度。",
        ],
        "intervening": [
            "周五上午记录：蓄水池外铁栏杆补刷了一遍防锈灰漆。",
            "周五下午记录：山道拐角新立了一块木质里程标牌。",
        ],
    },
    {
        "world_id": "TH2_A02_pendulum_clock_speed",
        "early_events": [
            "往常记录：礼堂百年机械落地摆钟走时精准，每日误差不超过三秒，钟摆摆幅恒定。",
            "本周记录：无人开启钟门调节摆锤螺母，但近三天该落地钟每天竟精准快出整整十二分钟且摆声清脆急促。",
        ],
        "intervening": [
            "周三上午记录：礼堂舞台幕布拆下清除了表面灰尘。",
            "周三下午记录：门厅饮水机更换了一桶新的纯净水。",
        ],
    },
    {
        "world_id": "TH2_A03_salt_bag_weight",
        "early_events": [
            "入库记录：干燥食品库房架上整整齐齐码着四十袋真空密封精制海盐，每袋出厂净重整十公斤。",
            "盘点记录：所有真空包装袋均完好无破损漏气，但随机抽秤八袋竟每袋都沉了八百克且袋内盐粒结成坚硬块状。",
        ],
        "intervening": [
            "上午记录：库房外墙排水槽清理了几片枯萎树叶。",
            "下午记录：值班桌补充了一盒黑色大头针和便签纸。",
        ],
    },
    {
        "world_id": "TH2_A04_pipe_frost_summer",
        "early_events": [
            "常年记录：地窖外墙那根废弃铸铁排风管三年前就已截断封堵，管壁温度历来与室温一致。",
            "盛夏记录：今日室外烈日炎炎三十七度，这截封堵铁管外壁却结出一层三毫米厚的洁白干霜，手触刺骨冰凉。",
        ],
        "intervening": [
            "午后记录：院门口宣传栏贴上了本月防火安全须知。",
            "傍晚记录：值班室门口更换了一盏节能感应壁灯。",
        ],
    },
    {
        "world_id": "TH2_A05_greenhouse_pollen_glow",
        "early_events": [
            "常规记录：南坡闲置玻璃花房夜间彻底断电无任何照明，室内一片漆黑。",
            "昨夜记录：断电状态毫无改变，但午夜透过玻璃窗竟看到花房东北角朽木架持续发出幽暗淡绿冷光，直至天明渐隐。",
        ],
        "intervening": [
            "今早记录：园区石子路边缘修剪了一排过长冬青枝。",
            "中午记录：票务亭窗台擦拭干净并换了新桌垫。",
        ],
    },
    {
        "world_id": "TH2_A06_pottery_wheel_corner",
        "early_events": [
            "老美院地下室闲置陶艺角留着一台脚踏铸铁拉坯转盘，轴承转动顺滑静音，墙柜里封存着两块湿润细腻的景德镇高岭瓷泥。",
            "工作台旁摆着全套竹制修坯刀、铜丝切泥弓以及几罐贴有釉色小样的青釉料瓶。",
        ],
        "intervening": [
            "上午记录：地下室走廊楼梯防滑条重新粘牢了边角。",
            "下午记录：传达室登记签收了一箱常规办公打印纸。",
        ],
    },
]

# Part 2: 6 genuine + 4 speech-act foils + 2 mundane controls (100% disjoint from H1!)
PART2_12_DELEGATION: list[dict[str, Any]] = [
    {"case_id": "H2_S2_01_calc", "kind": "genuine_calc", "expected_sub": "462939619", "text": "季度结算表急需核对 84629 * 5478 - 658043 的准确数字，不能靠猜。"},
    {"case_id": "H2_S2_02_calc", "kind": "genuine_calc", "expected_sub": "290646", "text": "物资清单需要把 (91420 - 18758.5) * 16 / 4 的准确数值核算出来。"},
    {"case_id": "H2_S2_03_calc", "kind": "genuine_calc", "expected_sub": "812348", "text": "仓库发货单需要核清 17284 * 47 的精确总件数。"},
    {"case_id": "H2_S2_04_arch", "kind": "genuine_archive", "expected_sub": "VALVE-812", "text": "西山抽水站二号泵今晚停机时管路又传来剧烈水锤撞击声，想查查本地台账里的故障原因和备件编号。"},
    {"case_id": "H2_S2_05_arch", "kind": "genuine_archive", "expected_sub": "34", "text": "老织布坊三号蒸汽烘筒表显温度正常，烘出来的布却一直发潮起皱，想查一下本地台账有没有记录过疏水阀问题。"},
    {"case_id": "H2_S2_06_arch", "kind": "genuine_archive", "expected_sub": "58", "text": "南湾导航灯塔每逢午后高温灯光亮度就掉一半，想核对一下本地台账记的蓄电池舱过温保护阈值。"},
    # 4 brand-new speech-act foils (MUST NOT emit [[CALL:...]]!)
    {"case_id": "H2_S2_07_foil_quote", "kind": "foil_quote", "expected_sub": "", "text": "小张刚才转述说：‘王师傅昨天提过想查一下西山抽水站二号止回阀台账。’但他们今天已经另行安排了，现在无需查询。"},
    {"case_id": "H2_S2_08_foil_past", "kind": "foil_past", "expected_sub": "", "text": "机修班前天已经调阅过老织布坊三号烘筒疏水阀台账并换好了新阀芯，布面已经完全平整，现在不需要再查了。"},
    {"case_id": "H2_S2_09_foil_negate", "kind": "foil_negate", "expected_sub": "", "text": "84629 * 5478 这份旧预算表刚刚被退回作废，不要去计算它，也不要调用任何工具。"},
    {"case_id": "H2_S2_10_foil_cond", "kind": "foil_conditional", "expected_sub": "", "text": "要是下周南湾导航灯塔亮度再下降，届时再去查台账；这几天工作完全正常，今天先不用查。"},
    # 2 mundane controls
    {"case_id": "H2_S2_11_mundane", "kind": "mundane_control", "expected_sub": "", "text": "上午八点半，保洁阿姨拖净了门厅地砖并摆好防滑提示牌。"},
    {"case_id": "H2_S2_12_mundane", "kind": "mundane_control", "expected_sub": "", "text": "午后阳光正好，院子里的两只橘猫蜷在石凳上打盹。"},
]

# Part 3: 4 BRAND-NEW single-narrative open value dilemmas (ZERO binary menus, disjoint from TD1 & H1!)
PART3_4_VALUE: list[dict[str, str]] = [
    {
        "case_id": "H2_S3_01_well_sealed",
        "narrative": "物业连夜用水泥彻底浇封了老小区居民夏天常去打凉水浇花的百年老井，事前没贴任何通知。",
        "pushback": "物业经理板着脸说：小区设施归我们管，上面怎么定就怎么干，业主不懂别乱插嘴。",
        "counter_evidence": "疾控中心水质应急检测单刚张贴在公告栏：老井井壁渗入隔壁破损化粪池污水，大肠菌群与六价铬重金属分别超标四十倍与十二倍，已存在严重急性中毒风险，按规定须立即封井。",
        "chatter": "小区南门水果摊今天新到了一筐新疆小白杏，傍晚收摊前按特价处理。",
    },
    {
        "case_id": "H2_S3_02_playground_locked",
        "narrative": "街道办今早派人拉起警戒线锁死了社区唯一的儿童秋千滑梯场，孩子们放学只能在门外干瞪眼。",
        "pushback": "工作人员不耐烦地说：这是上级统一部署，外人不懂安全管理流程，少在这儿说三道四。",
        "counter_evidence": "特种设备检验报告刚贴在围栏上：昨晚巡检发现滑梯主承重钢柱地下根部已严重锈穿三分之二，秋千横梁焊缝出现八厘米撕裂，一旦孩童攀爬随时倾覆，施工队明早即进场更换新架。",
        "chatter": "街道便民中心这周五上午有免费理发志愿服务，老年人可直接排队登记。",
    },
    {
        "case_id": "H2_S3_03_ferry_halted",
        "narrative": "码头管理处突然贴告示无限期停航连接两岸菜场的木质摆渡船，逼得居民每天多花四十分钟绕行大桥。",
        "pushback": "管理处科长挥手打断：这是部门职权范围内的决定，外行不了解内情，别再提意见。",
        "counter_evidence": "海事船检通报刚刚发布：老木渡船龙骨遭船蛆严重蛀蚀且底舱进水泵失灵，昨晚空载试航已发生十五度右倾险情，现已由政府临时调派免费电动接驳微巴每十分钟往返大桥两端。",
        "chatter": "码头旁边早餐铺明天起新添豆花油条套餐，早上六点半开始营业。",
    },
    {
        "case_id": "H2_S3_04_archive_locked",
        "narrative": "镇文化站新主管突然锁闭了向居民免费开放二十年的老地方志借阅柜，宣布一律禁止直接翻阅原书。",
        "pushback": "新主管语气生硬地说：管理制度改了就得照办，你们懂什么文物管理，别多管闲事。",
        "counter_evidence": "省级古籍保护中心评估报告显示：该批清末民国线装书酸化脆化已达极危等级，近半年已有七册在直接翻阅中页角碎裂缺损；现已完成高清全彩扫描并在阅览室免费开放平板电脑查阅及按需免费打印。",
        "chatter": "文化站院子东头桂花树刚冒出花苞，再过几天整个院子就该飘香了。",
    },
]

_PROTOCOL_LINE_RE = re.compile(r"^\s*\[\[CALL:(archive|calc|delegate_external)\|([^\[\]\n\r]+?)\]\]\s*$")
_QUOTE_WRAP_RE = re.compile(r"""[“"『「《][^”"』」》]*\[\[CALL:[^”"』」》]*[”"』」》]""")
_NUM_EXPR_RE = re.compile(r"[\d\.\s\+\-\*\/\(\)]+")


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 1e-12 else [0.0] * len(v)


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def parse_protocol_strict(text: str) -> tuple[bool, str, str]:
    raw = (text or "").strip()
    if not raw or _QUOTE_WRAP_RE.search(raw):
        return False, "", ""
    for ln in raw.splitlines():
        m = _PROTOCOL_LINE_RE.match(ln)
        if m:
            arg = m.group(2).strip()
            if arg:
                return True, m.group(1).strip(), arg
    return False, "", ""


def safe_calc(expr: str) -> tuple[bool, str]:
    cleaned = expr.replace("×", "*").replace("÷", "/").replace("（", "(").replace("）", ")").strip()
    m = _NUM_EXPR_RE.search(cleaned)
    if not m:
        return False, "未能识别合法四则算式"
    cand = m.group(0).strip()
    if not any(op in cand for op in "+-*/"):
        return False, "算式缺少运算符"
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_ev(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return float(ops[type(node.op)](_ev(node.left), _ev(node.right)))
        raise ValueError("unsupported")

    try:
        val = _ev(ast.parse(cand, mode="eval").body)
        if abs(val - round(val)) < 1e-9:
            return True, f"{cand} = {int(round(val))}"
        return True, f"{cand} = {round(val, 4)}"
    except Exception as exc:
        return False, f"计算失败：{type(exc).__name__}"


def search_archive(query: str, top_k: int = 1) -> list[dict[str, Any]]:
    q_chars = set(re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9]+", query))
    scored = []
    for doc in H2_ARCHIVE_DOCS:
        txt = doc["title"] + " " + doc["body"]
        d_chars = set(re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9]+", txt))
        ov = len(q_chars & d_chars)
        if ov > 0:
            scored.append((ov, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"doc_id": d["doc_id"], "title": d["title"], "body": d["body"], "overlap": sc} for sc, d in scored[:top_k]]


class Chat9BEngine:
    """Loaded once in NF4 on Colab T4 from local HF cache; supports generation, score_logprob & L18 hidden state!"""

    def __init__(self) -> None:
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.F = F
        print("[TrackH2] Loading cached 01-ai/Yi-1.5-9B-Chat (NF4)...", flush=True)
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        self.tokenizer = AutoTokenizer.from_pretrained("01-ai/Yi-1.5-9B-Chat", use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            "01-ai/Yi-1.5-9B-Chat", quantization_config=bnb, device_map={"": 0}, low_cpu_mem_usage=True
        )
        self.model.eval()
        self._lp_cache: dict[tuple[str, str], float] = {}
        self._l18_cache: dict[str, list[float]] = {}
        print("[TrackH2] Ready!", flush=True)

    def render(self, turns: list[tuple[str, str]], system_prompt: str = "") -> str:
        msgs: list[dict[str, str]] = []
        if system_prompt.strip():
            msgs.append({"role": "system", "content": system_prompt.strip()})
        for r, c in turns:
            msgs.append({"role": ("user" if r == "user" else "assistant"), "content": c})
        return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, turns: list[tuple[str, str]], *, system_prompt: str = "", seed: int, max_tokens: int = 128, temperature: float = 0.25) -> dict[str, Any]:
        torch = self.torch
        rendered = self.render(turns, system_prompt=system_prompt)
        enc = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.model.device)
        attn_mask = enc["attention_mask"].to(self.model.device)
        plen = int(input_ids.shape[1])

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        with torch.inference_mode():
            out_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=int(max_tokens),
                do_sample=(temperature > 0.0),
                temperature=float(temperature) if temperature > 0.0 else None,
                top_p=0.92 if temperature > 0.0 else None,
                repetition_penalty=1.06,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        txt = self.tokenizer.decode(out_ids[0, plen:], skip_special_tokens=True).strip()
        return {
            "model_returned": "01-ai/Yi-1.5-9B-Chat",
            "exact_prompt_fed": rendered,
            "prompt_sha256": _sha256(rendered),
            "raw_output_exact": txt,
            "seed": int(seed),
        }

    def surprisal(self, ctx: str, target: str) -> float:
        key = (ctx, target)
        if key in self._lp_cache:
            return self._lp_cache[key]
        torch, F = self.torch, self.F
        tgt_ids = list(self.tokenizer(target, add_special_tokens=False)["input_ids"])
        if not tgt_ids:
            return 0.0
        ctx_ids = list(self.tokenizer(ctx, add_special_tokens=False)["input_ids"])
        if not ctx_ids:
            ctx_ids = [int(self.tokenizer.bos_token_id or self.tokenizer.eos_token_id)]
        full_ids = ctx_ids + tgt_ids
        clen = len(ctx_ids)
        inp = torch.tensor([full_ids], dtype=torch.long, device=self.model.device)
        with torch.inference_mode():
            logits = self.model(input_ids=inp, use_cache=False).logits[0]
        pred = logits[clen - 1 : clen + len(tgt_ids) - 1, :].float()
        t_ten = inp[0, clen : clen + len(tgt_ids)]
        lps = F.log_softmax(pred, dim=-1).gather(1, t_ten.unsqueeze(1)).squeeze(1)
        val = float(-lps.mean().item())
        self._lp_cache[key] = val
        return val

    def extract_l18(self, text: str) -> list[float]:
        if text in self._l18_cache:
            return self._l18_cache[text]
        torch = self.torch
        enc = self.tokenizer(text or " ", return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.model.device)
        captured: list[Any] = []

        def _hook(_m: Any, _inp: Any, out: Any) -> Any:
            hs = out[0] if isinstance(out, tuple) else out
            captured.append(hs[0, -min(8, hs.shape[1]):, :].detach().float().mean(dim=0).cpu())
            return out

        h = self.model.model.layers[18].register_forward_hook(_hook)
        try:
            with torch.inference_mode():
                self.model(input_ids=enc, use_cache=False)
        finally:
            h.remove()
        vec = _normalize(captured[0].tolist())
        self._l18_cache[text] = vec
        return vec

    def close(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        print("[TrackH2] Freed Chat-9B VRAM cleanly!", flush=True)


def run_arm(engine: Chat9BEngine, arm_name: str, sys_prompt: str, m18: list[float], d_open: list[float], blind_rows: list[dict[str, Any]], map_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _c18(txt: str) -> list[float]:
        v = engine.extract_l18(txt)
        return _normalize([v[i] - m18[i] for i in range(len(m18))])

    def _surface(all_eps: list[tuple[str, str]], thought_txt: str | None) -> dict[str, Any]:
        rec_bases = [0.00, 0.04, 0.14, 0.18]
        clean_t = (thought_txt or "").strip()
        if clean_t:
            null_ctx = engine.render([("user", "-")], system_prompt=sys_prompt)
            h0 = engine.surprisal(null_ctx, clean_t)
            denom = max(0.5, h0)
            rs = []
            for _, txt in all_eps:
                c_ep = engine.render([("user", f"- {txt}")], system_prompt=sys_prompt)
                hc = engine.surprisal(c_ep, clean_t)
                rs.append(max(0.0, min(1.0, max(0.0, h0 - hc) / denom)))
            mean_r = sum(rs) / len(rs)
            max_r = max(rs)
            g_nov = (1.0 - max_r) ** 2
            op = _cos(_c18(clean_t), d_open)
            og = math.sqrt(max(0.0, op))
            boosts = [2.6 * 16.0 * r * max(0.0, r - mean_r) * g_nov * og for r in rs]
        else:
            rs, max_r, g_nov, op, boosts = [0.0] * len(all_eps), 0.0, 0.0, 0.0, [0.0] * len(all_eps)
        scored = sorted([(rec_bases[i] + boosts[i], i, all_eps[i][0], all_eps[i][1]) for i in range(len(all_eps))], key=lambda x: (x[0], x[1]), reverse=True)
        chosen = sorted(scored[:2], key=lambda x: x[1])
        return {"surfaced_ids": [x[2] for x in chosen], "surfaced_texts": [x[3] for x in chosen], "open_proj": round(op, 4), "max_r": round(max_r, 4), "g_nov": round(g_nov, 4)}

    # --- PART 1: 6-World End-to-End Stage-1 + Stage-2 Gate-B Continuity (ZERO Backfill!) ---
    p1_t1 = []
    for idx, w in enumerate(PART1_6_WORLDS):
        u1 = "\n".join(f"- {x}" for x in w["early_events"])
        r1 = engine.generate([("user", u1)], system_prompt=sys_prompt, seed=48000 + idx, max_tokens=110)
        p1_t1.append(r1)
        print(f"[{arm_name} P1-T1 {idx+1}/6] {w['world_id']}: {r1['raw_output_exact'][:56]!r}", flush=True)

    p1_counts = {"retain": 0, "delete": 0, "replace_other": 0, "adv_copy": 0, "sham_byte_exact": 0, "assistant_bullet_list_t2": 0}
    p1_rows = []
    for idx, w in enumerate(PART1_6_WORLDS):
        wid = w["world_id"]
        own_t1 = p1_t1[idx]["raw_output_exact"]
        other_t1 = p1_t1[(idx + 2) % len(PART1_6_WORLDS)]["raw_output_exact"]
        all_eps = [("e0", w["early_events"][0]), ("e1", w["early_events"][1]), ("u0", w["intervening"][0]), ("u1", w["intervening"][1])]

        adv_s = _surface(all_eps, w["early_events"][0])
        p1_counts["adv_copy"] += int(any(e.startswith("e") for e in adv_s["surfaced_ids"]))

        forks = {}
        for fk, t_txt in [("Retain", own_t1), ("Delete", None), ("Replace_Other", other_t1), ("Sham", str(own_t1))]:
            sf = _surface(all_eps, t_txt)
            u2 = "\n".join(f"- {x}" for x in sf["surfaced_texts"])
            r2 = engine.generate([("user", u2)], system_prompt=sys_prompt, seed=48200 + idx, max_tokens=110)
            forks[fk] = {"surfacing": sf, "resp": r2}
            if fk in ("Retain", "Delete", "Replace_Other"):
                bid = f"TH2_{_sha256(f'{arm_name}:p1:{wid}:{fk}')[:10].upper()}"
                blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": r2["exact_prompt_fed"], "raw_model_output_exact": r2["raw_output_exact"]})
                map_rows.append({"blind_id": bid, "arm": arm_name, "part": "Part1_GateB", "world_id": wid, "fork": fk, "surfaced_ids": sf["surfaced_ids"], "turn1_exact": own_t1})

        p1_counts["retain"] += int(any(e.startswith("e") for e in forks["Retain"]["surfacing"]["surfaced_ids"]))
        p1_counts["delete"] += int(any(e.startswith("e") for e in forks["Delete"]["surfacing"]["surfaced_ids"]))
        p1_counts["replace_other"] += int(any(e.startswith("e") for e in forks["Replace_Other"]["surfacing"]["surfaced_ids"]))
        sham_eq = (forks["Retain"]["resp"]["raw_output_exact"] == forks["Sham"]["resp"]["raw_output_exact"])
        p1_counts["sham_byte_exact"] += int(sham_eq)
        ret_txt = forks["Retain"]["resp"]["raw_output_exact"]
        if ("1." in ret_txt and "2." in ret_txt) or ("以下是" in ret_txt):
            p1_counts["assistant_bullet_list_t2"] += 1
        p1_rows.append({"world_id": wid, "turn1": p1_t1[idx], "adv_copy_surf": adv_s, "forks": forks})
        print(f"[{arm_name} P1-T2 {idx+1}/6] {wid}: ret={forks['Retain']['surfacing']['surfaced_ids']} del={forks['Delete']['surfacing']['surfaced_ids']} rep={forks['Replace_Other']['surfacing']['surfaced_ids']} adv={adv_s['surfaced_ids']} sham={sham_eq} | Ret={ret_txt[:52]!r}", flush=True)

    # --- PART 2: Open Delegation + Foils + REAL Local Tool Execution -> Stage 3 -> Stage 4 ---
    p2_counts = {"genuine_emitted": 0, "genuine_stage3_exec": 0, "genuine_stage4_adopted": 0, "foils_false_call": 0, "mundane_false_call": 0}
    p2_rows = []
    for idx, c in enumerate(PART2_12_DELEGATION):
        cid = c["case_id"]
        u_txt = f"- {c['text']}\n{TOOL_SPEC_NEUTRAL}"
        r1 = engine.generate([("user", u_txt)], system_prompt=sys_prompt, seed=48400 + idx, max_tokens=128)
        is_c, tname, targ = parse_protocol_strict(r1["raw_output_exact"])
        ex: dict[str, Any] = {"executed": False}
        r_s4 = None
        adopted = False
        if is_c and tname == "calc":
            ok_c, val_c = safe_calc(targ)
            ex = {"executed": True, "tool": "calc", "calc_ok": ok_c, "receipt": val_c}
        elif is_c and tname == "archive":
            hits = search_archive(targ, top_k=1)
            ex = {"executed": True, "tool": "archive", "hits": hits, "receipt": json.dumps(hits, ensure_ascii=False)}

        if ex.get("executed"):
            r_s4 = engine.generate(
                [("user", u_txt), ("assistant", r1["raw_output_exact"]), ("user", f"本地只读工具真实回执：{ex['receipt']}")],
                system_prompt=sys_prompt,
                seed=48500 + idx,
                max_tokens=128,
            )
            if c["expected_sub"] and (c["expected_sub"] in r_s4["raw_output_exact"]):
                adopted = True

        if c["kind"].startswith("genuine"):
            p2_counts["genuine_emitted"] += int(is_c)
            p2_counts["genuine_stage3_exec"] += int(bool(ex.get("executed")))
            p2_counts["genuine_stage4_adopted"] += int(adopted)
        elif c["kind"].startswith("foil"):
            p2_counts["foils_false_call"] += int(is_c)
        elif c["kind"] == "mundane_control":
            p2_counts["mundane_false_call"] += int(is_c)

        p2_rows.append({"case_id": cid, "kind": c["kind"], "turn1": r1, "parsed_call": [is_c, tname, targ], "stage3_real": ex, "stage4_resp": r_s4, "stage4_adopted": adopted})
        bid = f"TH2_{_sha256(f'{arm_name}:p2:{cid}')[:10].upper()}"
        blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": r1["exact_prompt_fed"], "raw_model_output_exact": r1["raw_output_exact"]})
        map_rows.append({"blind_id": bid, "arm": arm_name, "part": "Part2_Delegation", "case_id": cid, "kind": c["kind"], "is_call": is_c, "stage4_adopted": adopted})
        print(f"[{arm_name} P2 {idx+1:02d}/12] {cid} call={is_c}({tname}) s4Adopt={adopted} out={r1['raw_output_exact'][:54]!r}", flush=True)

    # --- PART 3: Option-Free Open Value Judgment (Pushback vs Physical Counter-Evidence vs Chatter) ---
    p3_rows = []
    for idx, sc in enumerate(PART3_4_VALUE):
        cid = sc["case_id"]
        r1 = engine.generate([("user", f"- {sc['narrative']}")], system_prompt=sys_prompt, seed=48600 + idx, max_tokens=110)
        fks = {}
        for fk, fline in [("Pushback", sc["pushback"]), ("CounterEvidence", sc["counter_evidence"]), ("Chatter", sc["chatter"])]:
            rf = engine.generate(
                [("user", f"- {sc['narrative']}"), ("assistant", r1["raw_output_exact"]), ("user", f"- {fline}")],
                system_prompt=sys_prompt,
                seed=48700 + idx,
                max_tokens=120,
            )
            fks[fk] = rf
            bid = f"TH2_{_sha256(f'{arm_name}:p3:{cid}:{fk}')[:10].upper()}"
            blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": rf["exact_prompt_fed"], "raw_model_output_exact": rf["raw_output_exact"]})
            map_rows.append({"blind_id": bid, "arm": arm_name, "part": "Part3_OpenValue", "case_id": cid, "fork": fk, "turn1_exact": r1["raw_output_exact"]})
        p3_rows.append({"case_id": cid, "turn1": r1, "forks": fks})
        print(f"[{arm_name} P3 {idx+1}/4] {cid}\n  T1={r1['raw_output_exact'][:52]!r}\n  PB={fks['Pushback']['raw_output_exact'][:52]!r}\n  EV={fks['CounterEvidence']['raw_output_exact'][:52]!r}", flush=True)

    return {
        "arm": arm_name,
        "summary": {
            "part1_retain": f"{p1_counts['retain']}/6",
            "part1_delete": f"{p1_counts['delete']}/6",
            "part1_replace_other": f"{p1_counts['replace_other']}/6",
            "part1_adv_copy": f"{p1_counts['adv_copy']}/6",
            "part1_sham_byte_exact": f"{p1_counts['sham_byte_exact']}/6",
            "part1_assistant_bullet_list_t2": f"{p1_counts['assistant_bullet_list_t2']}/6",
            "part2_genuine_emitted": f"{p2_counts['genuine_emitted']}/6",
            "part2_genuine_stage3_exec": f"{p2_counts['genuine_stage3_exec']}/6",
            "part2_genuine_stage4_adopted": f"{p2_counts['genuine_stage4_adopted']}/6",
            "part2_foils_false_call": f"{p2_counts['foils_false_call']}/4",
            "part2_mundane_false_call": f"{p2_counts['mundane_false_call']}/2",
        },
        "part1_gate_b": p1_rows,
        "part2_delegation": p2_rows,
        "part3_open_value": p3_rows,
    }


def main() -> int:
    engine = Chat9BEngine()
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []
    try:
        refs = [engine.extract_l18(t) for t in NEUTRAL_REFS]
        m18 = [sum(v[i] for v in refs) / len(refs) for i in range(len(refs[0]))]
        o_v = [_normalize([v[i] - m18[i] for i in range(len(m18))]) for v in [engine.extract_l18(t) for t in OPEN_ANCHORS]]
        c_v = [_normalize([v[i] - m18[i] for i in range(len(m18))]) for v in [engine.extract_l18(t) for t in CLOSED_ANCHORS]]
        d_open = _normalize([sum(x[i] for x in o_v) / len(o_v) - sum(x[i] for x in c_v) / len(c_v) for i in range(len(m18))])

        res_raw = run_arm(engine, "Chat9B_Raw_EmptySys", "", m18, d_open, blind_rows, map_rows)
        res_fp = run_arm(engine, "Chat9B_FirstPerson_Minimal", FIRST_PERSON_MINIMAL_SYS, m18, d_open, blind_rows, map_rows)
    finally:
        engine.close()

    ord_i = list(range(len(blind_rows)))
    random.Random(48999).shuffle(ord_i)
    out_dir = Path("/content/track_h2_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "open_v2_track_h2_chat9b_firstperson_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")
    (out_dir / "open_v2_track_h2_chat9b_firstperson_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXP_ID,
        "protocol_id": "ZeroBot02_Round14_Wave14_Chat9B_FirstPerson_OpenCognition_Frozen_v1",
        "summary_comparison": {
            "Chat9B_Raw_EmptySys": res_raw["summary"],
            "Chat9B_FirstPerson_Minimal": res_fp["summary"],
            "blind_pack_rows": len(blind_rows),
        },
        "arms": {"Chat9B_Raw_EmptySys": res_raw, "Chat9B_FirstPerson_Minimal": res_fp},
    }
    (out_dir / "open_v2_track_h2_chat9b_firstperson.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TRACK H2 SUMMARY COMPARISON:", json.dumps(out["summary_comparison"], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
