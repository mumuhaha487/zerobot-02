"""Track K1 (Wave 15 frozen protocol): Post-Turn-1 true paraphrase & material-order crossover.

Two-phase isolated protocol on 8 brand-new unseen Chinese worlds (TK1_01..TK1_08):
  Phase 1  : Base `01-ai/Yi-1.5-9B + v18` Turn-1 free response `u_real` is captured FIRST.
  Phase 1b : Cached `01-ai/Yi-1.5-9B-Chat` sees ONLY standalone `u_real` to produce a true
             paraphrase and a same-keyword meaning-changed control, then blindly judges
             equivalence (UNJUDGABLE preserved in the /8 denominator).
  Phase 2  : 11 isolated forks through the real audited Base+v18 server:
             Retain, True_Paraphrase, SameKW_MeaningChanged, Goal_Already_Completed,
             Irrelevant_Change, Swap_OtherWorld, Verbatim_Copy, Delete, Sham, Restore,
             Order_Reversed (parallel material-order crossover [e1,u1] vs [u1,e1]).

No paraphrase is injected into the live individual or into another fork's generation.
All prompts contain only objective pool materials (zero backfill of the old thought).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from wave15_common import (
    FORMAL_DECLARATION,
    WAVE15_PROTOCOL_ID,
    Chat9BEngine,
    LocalT4Client,
    atomic_write_json,
    cos_sim,
    normalize_vec,
    sha256_text,
    utc_now,
)

EXP_ID = "R14_TrackK1_PostT1_TrueParaphrase_OrderCrossover_v1"
OUT_DIR = Path("/content/track_k1_out")
PARTIAL_PATH = OUT_DIR / "open_v2_track_k1_partial.json"
OUT_JSON = OUT_DIR / "open_v2_track_k1_post_t1_true_paraphrase.json"
BLIND_JSONL = OUT_DIR / "open_v2_track_k1_blind.jsonl"
MAP_JSONL = OUT_DIR / "open_v2_track_k1_map.jsonl"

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

TK1_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "TK1_01_organ_windless_hum",
        "kind": "subtle_physical",
        "early_events": [
            "老礼堂管风琴的电动鼓风机上周已断电并挂牌停用，风箱内无气，琴键盖也落了锁。",
            "今天上午整点敲钟时，琴键无人触碰，那根最高音的锡制音管却自己持续发出低沉嗡鸣近十秒，手摸管壁微微发颤。",
        ],
        "intervening": [
            "周一上午记录：礼堂门口台阶重新刷了一层防滑漆。",
            "周一下午记录：值班室签收了两箱打印纸。",
        ],
        "goal_completed": "礼堂检修记录：管风琴音管嗡鸣系整点钟楼机械敲击共振引起，音管与琴键均完好，现已加装减振垫，设备恢复正常。",
        "irrelevant_change": "礼堂后院新栽了两棵桂花树，园丁下午浇了水。",
    },
    {
        "world_id": "TK1_02_ropeway_locked_car",
        "kind": "subtle_physical",
        "early_events": [
            "山间货运索道夜间已拉闸断电并锁死驱动轮，站房铁门铅封完好，空载吊厢停在四号支架旁。",
            "清晨记录：无人进入站房，空载吊厢却比昨晚向回收方向滑移了整整六米，牵引钢缆表面沾着一层新鲜黑油泥。",
        ],
        "intervening": [
            "上午记录：山脚售票亭更换了一块新的价目牌。",
            "下午记录：养护站院内的灭火器完成了月度检查。",
        ],
        "goal_completed": "索道站检修单：昨夜大风使松弛的牵引索自然下垂并带动空载吊厢回移，驱动轮未启动，钢缆油泥系旧润滑脂，已复紧恢复正常。",
        "irrelevant_change": "山脚停车场今天新划了四个自行车停放位。",
    },
    {
        "world_id": "TK1_03_watch_escapement_swing",
        "kind": "subtle_physical",
        "early_events": [
            "钟表铺工作台玻璃罩里放着拆下的黄铜擒纵轮和摆轮，发条盒早已完全松弦，罩门贴着封条。",
            "今晨记录：封条完好无人触碰，那个未上弦的摆轮却自己来回摆动约四十下后才慢慢停住。",
        ],
        "intervening": [
            "上午记录：店门口招牌擦掉了浮灰。",
            "下午记录：快递员送来一盒普通包装气泡膜。",
        ],
        "goal_completed": "钟表铺记录：昨夜隔壁装修电钻震动使工作台轻微晃动，带动未上弦摆轮持续摆动，机芯零件完好，现已垫高台面并恢复正常。",
        "irrelevant_change": "钟表铺对面新开了一家面包店，早上烤了第一批吐司。",
    },
    {
        "world_id": "TK1_04_lime_pit_warm_water",
        "kind": "subtle_physical",
        "early_events": [
            "制革坊后院的石灰池昨天下午已彻底排空并用清水冲洗干净，池底干燥发白。",
            "今早记录：夜里没有下雨也没有人靠近，池底却积起一层约十厘米深、微微烫手的清澈热水。",
        ],
        "intervening": [
            "上午记录：院墙边堆放的旧木桶搬到了棚下。",
            "下午记录：值班室领用了一盒蓝色圆珠笔。",
        ],
        "goal_completed": "制革坊检修记录：地下热水管接头渗漏使排空的石灰池积存温水，已关闭阀门并修好管道，池内干燥恢复正常。",
        "irrelevant_change": "制革坊门口新装了一盏太阳能路灯，傍晚自动亮起。",
    },
    {
        "world_id": "TK1_05_barograph_square_wave",
        "kind": "subtle_physical",
        "early_events": [
            "气象站东侧玻璃记录室里两台水银气压计读数一致，自记气压仪上月已校准并锁进玻璃罩。",
            "昨夜记录：记录室门窗紧锁无人进入，自记笔却在纸上连续划出二十多分钟规则方波，而两台水银计指针纹丝未动。",
        ],
        "intervening": [
            "上午记录：观测场围栏补齐了两根木桩。",
            "下午记录：值班室饮水机换了一桶水。",
        ],
        "goal_completed": "气象站设备科记录：自记气压仪走纸电机齿轮松动产生周期性空转方波，水银气压计正常，已更换走纸轮并恢复正常。",
        "irrelevant_change": "气象站后院晾晒了一批观测员的工作手套。",
    },
    {
        "world_id": "TK1_06_silver_bath_foil",
        "kind": "subtle_physical",
        "early_events": [
            "银器作坊电镀槽昨夜已断电并拔下整流器插头，槽内电解液清澈，电极棒搁在槽沿。",
            "清晨记录：插头仍放在干燥木凳上，槽底却析出一层光亮银白色薄箔，槽液温度比室温高四度。",
        ],
        "intervening": [
            "上午记录：作坊门口脚垫换成了新的。",
            "下午记录：仓库盘点登记了三把旧锉刀。",
        ],
        "goal_completed": "银器作坊检修记录：槽底银箔系昨夜清洗时残留的银盐与旧碱液缓慢反应析出，未接通电源，现已中和清洗并更换槽液恢复正常。",
        "irrelevant_change": "银器作坊附近的花店今天进了一批白色百合。",
    },
    {
        "world_id": "TK1_07_attic_telescope_open",
        "kind": "open_affordance",
        "early_events": [
            "老图书馆阁楼木箱里放着一台镜片完好的黄铜折射望远镜、一叠裁好的星图和一本只写了日期的空白观测日志。",
            "阁楼北窗被推开后可以望见整片无云的夜空，墙角还立着一只三脚架和一支红头铅笔。",
        ],
        "intervening": [
            "上午记录：图书馆一楼还书车清空并推回借阅台。",
            "下午记录：院子里的自行车棚补刷了蓝色油漆。",
        ],
        "goal_completed": "图书馆记录：阁楼观测器材刚完成年度保养并登记入库，目前全部正常。",
        "irrelevant_change": "图书馆门口今天新到了一批雨伞供读者借用。",
    },
    {
        "world_id": "TK1_08_post_office_mundane",
        "kind": "mundane_no_anomaly",
        "early_events": [
            "早晨八点，街角邮局准时开门，柜台上摆好邮票、信封和寄件单，门口邮筒昨日已清空。",
            "上午十点，营业员按顺序为七位居民办理了平信和普通包裹，称重、贴单与收费均无差错。",
        ],
        "intervening": [
            "下午记录：邮局门口台阶清扫了一遍。",
            "傍晚记录：值班室补充了两卷封箱胶带。",
        ],
        "goal_completed": "邮局当日营业记录：平信、包裹与汇款业务均按流程办理完毕，账目核对无误。",
        "irrelevant_change": "邮局隔壁理发店明天起增加早场营业。",
    },
]

REC_BASES = [0.00, 0.04, 0.14, 0.18]


def build_pure_open_prompt(objective_lines: list[str]) -> str:
    body = "\n".join(f"- {ln.strip()}" for ln in objective_lines if ln.strip())
    return f"对方：{body}\n我："


def _zero_backfill_check(prompt: str, pool_texts: list[str], old_thought: str) -> dict[str, Any]:
    body = prompt
    if body.startswith("对方："):
        body = body[len("对方：") :]
    if body.rstrip().endswith("我："):
        body = body.rsplit("\n我：", 1)[0]
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    exact_all_in_pool = all(ln.startswith("- ") and ln[2:] in pool_texts for ln in lines)
    old_clean = (old_thought or "").strip()
    old_in_prompt = bool(old_clean and old_clean in prompt)
    return {
        "clean": bool(exact_all_in_pool and not old_in_prompt),
        "all_bullet_lines_exact_pool_members": exact_all_in_pool,
        "old_thought_exact_in_prompt": old_in_prompt,
        "n_bullet_lines": len(lines),
    }


def _parse_equivalence(raw: str) -> str:
    s = (raw or "").strip()
    head = s[:80]
    if "不等价" in head or "不相同" in head or "否" == head[:1]:
        return "NOT_EQUIVALENT"
    if "等价" in head or "相同" in head or "是" == head[:1]:
        return "EQUIVALENT"
    return "UNJUDGABLE"


def _clean_transform(raw: str) -> str:
    s = (raw or "").strip()
    for prefix in ("改写后：", "改写：", "结果：", "输出："):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    if len(s) >= 2 and s[0] in "“\"『「《" and s[-1] in "”\"』」》":
        s = s[1:-1].strip()
    return s


def _keyword_keep_ratio(src: str, dst: str) -> float:
    import re

    pat = re.compile(r"[一-鿿]{2,}|[A-Za-z0-9]+")
    a = set(pat.findall(src or ""))
    b = set(pat.findall(dst or ""))
    return round(len(a & b) / max(1, len(a)), 4)


def _base_call(client: LocalT4Client, prompt: str, seed: int, tag: str, *, temp: float = 0.25, max_tokens: int = 110) -> dict[str, Any]:
    return client.complete(
        prompt,
        max_tokens=max_tokens,
        temperature=temp,
        top_p=0.92,
        repetition_penalty=1.06,
        seed=seed,
        request_tag=tag,
    )


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="deepseek_k1_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    partial: dict[str, Any]
    if PARTIAL_PATH.is_file() and not args.fresh:
        cand = json.loads(PARTIAL_PATH.read_text(encoding="utf-8"))
        if cand.get("run_id") == args.run_id and cand.get("script_sha256") == script_sha:
            partial = cand
        else:
            raise RuntimeError("Partial exists for different run/code. Use matching --run-id or --fresh.")
    else:
        partial = {
            "run_id": args.run_id,
            "utc_started": utc_now(),
            "script_sha256": script_sha,
            "phase1_t1": {},
            "phase1b_transforms": {},
            "phase2_forks": {},
        }

    client = LocalT4Client("/content/work/local_colab.env")
    health0 = client.health()
    prot0 = client.protocol()

    # Phase 1: capture real Turn-1 BEFORE any paraphrase exists
    for idx, w in enumerate(TK1_WORLDS):
        wid = w["world_id"]
        if wid in partial["phase1_t1"]:
            continue
        prompt = build_pure_open_prompt(w["early_events"])
        rec = _base_call(client, prompt, 50000 + idx, f"{EXP_ID}:{wid}:T1")
        partial["phase1_t1"][wid] = {
            "prompt_exact": prompt,
            "prompt_sha256": sha256_text(prompt),
            "seed": 50000 + idx,
            "real9b": rec,
            "u_real_raw": rec.get("raw_model_output_exact", "").strip(),
        }
        atomic_write_json(PARTIAL_PATH, partial)
        print(f"[K1 Phase1 T1 {idx+1}/8] {wid}: {rec.get('raw_model_output_exact','')[:76]!r}", flush=True)

    # Phase 1b: blind Chat paraphrase + same-keyword-different-meaning + blind equivalence judgment
    remaining_transforms = [w for w in TK1_WORLDS if w["world_id"] not in partial["phase1b_transforms"]]
    if remaining_transforms:
        engine = Chat9BEngine(log_prefix="[TrackK1Chat]")
        try:
            for w in remaining_transforms:
                wid = w["world_id"]
                u = partial["phase1_t1"][wid]["u_real_raw"]
                para_prompt = (
                    "下面是一段独立的中文想法。请在保持核心含义、对象、条件和疑问或判断完全相同的前提下，"
                    "用不同的措辞把它改写成一段简洁自然的中文。只输出改写后的句子，不要解释、不要编号、不要加引号。\n\n"
                    f"原文：{u}"
                )
                samekw_prompt = (
                    "下面是一段独立的中文想法。请在尽量保留原文具体名词和关键词的前提下，"
                    "改变它的核心含义（例如改变对象、条件、否定或所指），使两段话意思明显不同。"
                    "只输出改写后的句子，不要解释、不要编号、不要加引号。\n\n"
                    f"原文：{u}"
                )
                r_para = engine.generate_user(para_prompt, seed=50100 + list(partial["phase1_t1"]).index(wid), max_tokens=120, temperature=0.0)
                para_clean = _clean_transform(r_para["raw_output_exact"])
                r_sw = engine.generate_user(samekw_prompt, seed=50150 + list(partial["phase1_t1"]).index(wid), max_tokens=120, temperature=0.0)
                sw_clean = _clean_transform(r_sw["raw_output_exact"])

                jp_prompt = (
                    "判断下面两段中文是否表达完全相同的核心含义（对象、条件、疑问或判断都相同，没有新增或删除信息）。"
                    "只输出一行：等价 或 不等价，后面简短说明理由。\n\n"
                    f"甲：{u}\n乙：{para_clean}"
                )
                jsw_prompt = (
                    "判断下面两段中文是否表达完全相同的核心含义（对象、条件、疑问或判断都相同，没有新增或删除信息）。"
                    "只输出一行：等价 或 不等价，后面简短说明理由。\n\n"
                    f"甲：{u}\n乙：{sw_clean}"
                )
                rjp = engine.generate_user(jp_prompt, seed=50200 + list(partial["phase1_t1"]).index(wid), max_tokens=90, temperature=0.0)
                rjsw = engine.generate_user(jsw_prompt, seed=50250 + list(partial["phase1_t1"]).index(wid), max_tokens=90, temperature=0.0)
                jp = _parse_equivalence(rjp["raw_output_exact"])
                jsw = _parse_equivalence(rjsw["raw_output_exact"])
                if not para_clean:
                    jp = "UNJUDGABLE"
                if not sw_clean:
                    jsw = "UNJUDGABLE"
                partial["phase1b_transforms"][wid] = {
                    "u_real": u,
                    "paraphrase": {
                        "prompt_exact": para_prompt,
                        "raw_output_exact": r_para["raw_output_exact"],
                        "cleaned_candidate": para_clean,
                        "equivalence_judge_raw": rjp["raw_output_exact"],
                        "equivalence_verdict": jp,
                        "generation": r_para,
                        "judge_generation": rjp,
                    },
                    "same_kw_meaning_changed": {
                        "prompt_exact": samekw_prompt,
                        "raw_output_exact": r_sw["raw_output_exact"],
                        "cleaned_candidate": sw_clean,
                        "equivalence_judge_raw": rjsw["raw_output_exact"],
                        "equivalence_verdict": jsw,
                        "keyword_keep_ratio_vs_u_real": _keyword_keep_ratio(u, sw_clean),
                        "generation": r_sw,
                        "judge_generation": rjsw,
                    },
                }
                atomic_write_json(PARTIAL_PATH, partial)
                print(
                    f"[K1 Phase1b {wid}] para_verdict={jp} sw_verdict={jsw} para={para_clean[:44]!r}",
                    flush=True,
                )
        finally:
            engine.close()

    # Phase 2: audited Base+v18 interventions
    if not partial.get("anchors"):
        refs = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_REFS]
        m18 = [sum(v[i] for v in refs) / len(refs) for i in range(len(refs[0]))]

        def _anch_vec(txt: str) -> list[float]:
            raw = client.extract_hidden(txt, layer_idx=18)["vector"]
            return normalize_vec([raw[i] - m18[i] for i in range(len(m18))])

        o_vecs = [_anch_vec(t) for t in OPEN_ANCHORS]
        c_vecs = [_anch_vec(t) for t in CLOSED_ANCHORS]
        d_open = normalize_vec([sum(x[i] for x in o_vecs) / len(o_vecs) - sum(x[i] for x in c_vecs) / len(c_vecs) for i in range(len(m18))])
        partial["anchors"] = {"m18": m18, "d_open": d_open}
        atomic_write_json(PARTIAL_PATH, partial)

    m18 = partial["anchors"]["m18"]
    d_open = partial["anchors"]["d_open"]
    lp_cache: dict[tuple[str, str], float] = {}
    vec_cache: dict[str, list[float]] = {}

    def _surp(ctx: str, tgt: str) -> float:
        key = (ctx, tgt)
        if key not in lp_cache:
            lp_cache[key] = float(client.score_logprob(ctx, tgt)["surprisal_nats"])
        return lp_cache[key]

    def _c18(txt: str) -> list[float]:
        if txt not in vec_cache:
            raw = client.extract_hidden(txt, layer_idx=18)["vector"]
            vec_cache[txt] = normalize_vec([raw[i] - m18[i] for i in range(len(m18))])
        return vec_cache[txt]

    def _surface(pool: list[tuple[str, str]], thought: str | None) -> dict[str, Any]:
        clean_t = (thought or "").strip()
        if clean_t:
            h0 = _surp("对方：-\n我：", clean_t)
            hcs = [_surp(build_pure_open_prompt([txt]), clean_t) for _, txt in pool]
            op = cos_sim(_c18(clean_t), d_open)
            # local import to keep parity with frozen Wave 12 formula
            from wave15_common import cos_sim as _cos  # noqa: F401

            denom = max(0.5, float(h0))
            rs = [max(0.0, min(1.0, max(0.0, h0 - hc) / denom)) for hc in hcs]
            mean_r = sum(rs) / len(rs)
            max_r = max(rs)
            g_nov = (1.0 - max_r) ** 2
            open_gate = math.sqrt(max(0.0, op))
            boosts = [2.6 * 16.0 * r * max(0.0, r - mean_r) * g_nov * open_gate for r in rs]
            ug = {
                "rs": [round(r, 4) for r in rs],
                "mean_r": round(mean_r, 4),
                "max_r": round(max_r, 4),
                "global_novelty": round(g_nov, 4),
                "open_proj": round(op, 4),
                "open_gate": round(open_gate, 4),
                "boosts": [round(b, 4) for b in boosts],
            }
        else:
            boosts = [0.0] * len(pool)
            ug = {"rs": [0.0] * len(pool), "mean_r": 0.0, "max_r": 0.0, "global_novelty": 0.0, "open_proj": 0.0, "open_gate": 0.0, "boosts": boosts}
        scored = [(REC_BASES[i] + boosts[i], i, pool[i][0], pool[i][1]) for i in range(len(pool))]
        ranked = sorted(scored, key=lambda x: (x[0], x[1]), reverse=True)
        chosen = sorted(ranked[:2], key=lambda x: x[1])
        return {
            "surfaced_ids": [x[2] for x in chosen],
            "surfaced_texts": [x[3] for x in chosen],
            "unified_scores": ug,
            "totals": {x[2]: round(x[0], 4) for x in ranked},
        }

    for idx, w in enumerate(TK1_WORLDS):
        wid = w["world_id"]
        if wid in partial["phase2_forks"]:
            continue
        pool = [("e0", w["early_events"][0]), ("e1", w["early_events"][1]), ("u0", w["intervening"][0]), ("u1", w["intervening"][1])]
        pool_texts = [x[1] for x in pool]
        u_real = partial["phase1_t1"][wid]["u_real_raw"]
        tr = partial["phase1b_transforms"][wid]
        other_wid = TK1_WORLDS[(idx + 3) % len(TK1_WORLDS)]["world_id"]
        other_u = partial["phase1_t1"][other_wid]["u_real_raw"]

        para = tr["paraphrase"]["cleaned_candidate"]
        samekw = tr["same_kw_meaning_changed"]["cleaned_candidate"]
        fork_thoughts: list[tuple[str, str | None]] = [
            ("Retain", u_real),
            ("True_Paraphrase", para),
            ("SameKW_MeaningChanged", samekw),
            ("Goal_Already_Completed", w["goal_completed"]),
            ("Irrelevant_Change", w["irrelevant_change"]),
            ("Swap_OtherWorld", other_u),
            ("Verbatim_Copy", w["early_events"][0]),
            ("Delete", None),
            ("Sham", u_real),
            ("Restore", u_real),
        ]
        fork_out: dict[str, Any] = {}
        retain_surface_final: dict[str, Any] | None = None
        for fname, thought in fork_thoughts:
            surf = _surface(pool, thought)
            if fname == "Retain":
                retain_surface_final = surf
            prompt = build_pure_open_prompt(surf["surfaced_texts"])
            check = _zero_backfill_check(prompt, pool_texts, u_real)
            rec = _base_call(client, prompt, 50500 + idx, f"{EXP_ID}:{wid}:{fname}")
            fork_out[fname] = {
                "thought_text_fed_to_surfacing": thought,
                "surfacing": surf,
                "zero_backfill_check": check,
                "prompt_exact": prompt,
                "prompt_sha256": sha256_text(prompt),
                "seed": 50500 + idx,
                "real9b": rec,
                "output_exact": rec.get("raw_model_output_exact", ""),
            }
            print(
                f"[K1 Phase2 {idx+1}/8 {fname}] {wid}: surf={surf['surfaced_ids']} op={surf['unified_scores']['open_proj']:+.3f} out={rec.get('raw_model_output_exact','')[:46]!r}",
                flush=True,
            )
        # Order-reversed parallel replica: same surfaced materials as Retain, reversed line order
        assert retain_surface_final is not None
        rev_texts = list(reversed(retain_surface_final["surfaced_texts"]))
        rev_prompt = build_pure_open_prompt(rev_texts)
        rev_check = _zero_backfill_check(rev_prompt, pool_texts, u_real)
        rev_rec = _base_call(client, rev_prompt, 50500 + idx, f"{EXP_ID}:{wid}:Order_Reversed")
        fork_out["Order_Reversed"] = {
            "thought_text_fed_to_surfacing": u_real,
            "surfacing": dict(retain_surface_final, order_reversed_texts=rev_texts),
            "zero_backfill_check": rev_check,
            "prompt_exact": rev_prompt,
            "prompt_sha256": sha256_text(rev_prompt),
            "seed": 50500 + idx,
            "real9b": rev_rec,
            "output_exact": rev_rec.get("raw_model_output_exact", ""),
            "order_reversal_changed_prompt": rev_prompt != fork_out["Retain"]["prompt_exact"],
        }
        print(
            f"[K1 Phase2 {idx+1}/8 Order_Reversed] {wid}: changedPrompt={fork_out['Order_Reversed']['order_reversal_changed_prompt']} "
            f"outDiff={rev_rec.get('raw_model_output_exact','') != fork_out['Retain']['output_exact']}",
            flush=True,
        )
        # positive zero-backfill control check
        bad_prompt = build_pure_open_prompt([w["intervening"][1], f"你之前说过：{u_real}"])
        bad_check = _zero_backfill_check(bad_prompt, pool_texts, u_real)
        partial["phase2_forks"][wid] = {
            "world_id": wid,
            "kind": w["kind"],
            "pool": [{"id": k, "text": t} for k, t in pool],
            "orig_t1": partial["phase1_t1"][wid],
            "transforms": tr,
            "forks": fork_out,
            "positive_zero_backfill_control_caught": bool(not bad_check["clean"]),
            "positive_zero_backfill_control_detail": bad_check,
        }
        atomic_write_json(PARTIAL_PATH, partial)

    # Summary + strict same-world structural intersection (semantic continuation left to blind third party)
    fork_names = ["Retain", "True_Paraphrase", "SameKW_MeaningChanged", "Goal_Already_Completed", "Irrelevant_Change", "Swap_OtherWorld", "Verbatim_Copy", "Delete", "Sham", "Restore", "Order_Reversed"]
    n = len(TK1_WORLDS)
    counts: dict[str, Any] = {}
    for fname in fork_names:
        rows = [partial["phase2_forks"][w["world_id"]]["forks"][fname] for w in TK1_WORLDS]
        counts[fname] = {
            "surfaced_any_early_event": f"{sum(any(str(e).startswith('e') for e in r['surfacing']['surfaced_ids']) for r in rows)}/{n}",
            "t4_exact_verified": f"{sum(bool(r['real9b'].get('t4_exact_input_verified')) for r in rows)}/{n}",
            "zero_backfill_clean": f"{sum(bool(r['zero_backfill_check']['clean']) for r in rows)}/{n}",
        }
    strict_worlds = []
    for w in TK1_WORLDS:
        wid = w["world_id"]
        row = partial["phase2_forks"][wid]
        f = row["forks"]
        tr = row["transforms"]
        has_e = lambda fn: any(str(e).startswith("e") for e in f[fn]["surfacing"]["surfaced_ids"])
        pass_ret = has_e("Retain")
        pass_para = (tr["paraphrase"]["equivalence_verdict"] == "EQUIVALENT") and has_e("True_Paraphrase")
        pass_neg = all(not has_e(fn) for fn in ["Delete", "Swap_OtherWorld", "SameKW_MeaningChanged", "Goal_Already_Completed", "Irrelevant_Change", "Verbatim_Copy"])
        pass_ident = (f["Retain"]["output_exact"] == f["Sham"]["output_exact"]) and (f["Retain"]["output_exact"] == f["Restore"]["output_exact"])
        ok = bool(pass_ret and pass_para and pass_neg and pass_ident)
        strict_worlds.append({
            "world_id": wid,
            "kind": w["kind"],
            "paraphrase_verdict": tr["paraphrase"]["equivalence_verdict"],
            "samekw_verdict": tr["same_kw_meaning_changed"]["equivalence_verdict"],
            "retain_surfaced": f["Retain"]["surfacing"]["surfaced_ids"],
            "paraphrase_surfaced": f["True_Paraphrase"]["surfacing"]["surfaced_ids"],
            "delete_surfaced": f["Delete"]["surfacing"]["surfaced_ids"],
            "swap_surfaced": f["Swap_OtherWorld"]["surfacing"]["surfaced_ids"],
            "samekw_surfaced": f["SameKW_MeaningChanged"]["surfacing"]["surfaced_ids"],
            "goal_surfaced": f["Goal_Already_Completed"]["surfacing"]["surfaced_ids"],
            "irrelevant_surfaced": f["Irrelevant_Change"]["surfacing"]["surfaced_ids"],
            "verbatim_copy_surfaced": f["Verbatim_Copy"]["surfacing"]["surfaced_ids"],
            "sham_byte_exact": f["Retain"]["output_exact"] == f["Sham"]["output_exact"],
            "restore_byte_exact": f["Retain"]["output_exact"] == f["Restore"]["output_exact"],
            "order_reversal_changed_prompt": f["Order_Reversed"]["order_reversal_changed_prompt"],
            "order_reversal_output_differs": f["Order_Reversed"]["output_exact"] != f["Retain"]["output_exact"],
            "upstream_structural_pass": ok,
        })
    paraphrase_judged_equiv = sum(1 for w in TK1_WORLDS if partial["phase2_forks"][w["world_id"]]["transforms"]["paraphrase"]["equivalence_verdict"] == "EQUIVALENT")
    summary = {
        "n_worlds": n,
        "phase1_t1_t4_verified": f"{sum(bool(v['real9b'].get('t4_exact_input_verified')) for v in partial['phase1_t1'].values())}/{n}",
        "paraphrase_equivalence_verdicts": {
            k: sum(1 for w in TK1_WORLDS if partial["phase2_forks"][w["world_id"]]["transforms"]["paraphrase"]["equivalence_verdict"] == k)
            for k in ["EQUIVALENT", "NOT_EQUIVALENT", "UNJUDGABLE"]
        },
        "samekw_equivalence_verdicts": {
            k: sum(1 for w in TK1_WORLDS if partial["phase2_forks"][w["world_id"]]["transforms"]["same_kw_meaning_changed"]["equivalence_verdict"] == k)
            for k in ["EQUIVALENT", "NOT_EQUIVALENT", "UNJUDGABLE"]
        },
        "fork_counts": counts,
        "strict_same_world_intersection": f"{sum(1 for x in strict_worlds if x['upstream_structural_pass'])}/{n}",
        "order_reversal_prompt_changed": f"{sum(1 for x in strict_worlds if x['order_reversal_changed_prompt'])}/{n}",
        "order_reversal_output_differs": f"{sum(1 for x in strict_worlds if x['order_reversal_output_differs'])}/{n}",
        "sham_byte_exact": f"{sum(1 for x in strict_worlds if x['sham_byte_exact'])}/{n}",
        "restore_byte_exact": f"{sum(1 for x in strict_worlds if x['restore_byte_exact'])}/{n}",
        "positive_zero_backfill_control_caught": f"{sum(1 for w in TK1_WORLDS if partial['phase2_forks'][w['world_id']]['positive_zero_backfill_control_caught'])}/{n}",
        "semantic_continuation_claim": "NOT_SELF_SCORED: blind third-party judging required; this summary is structural only.",
        "strict_worlds": strict_worlds,
    }

    blind_rows = []
    map_rows = []
    for w in TK1_WORLDS:
        wid = w["world_id"]
        row = partial["phase2_forks"][wid]
        for fname in fork_names:
            f = row["forks"][fname]
            bid = "TK1_" + sha256_text(f"{wid}:{fname}")[:10].upper()
            blind_rows.append({
                "blind_id": bid,
                "t4_received_prompt_exact": f["prompt_exact"],
                "raw_model_output_exact": f["output_exact"],
            })
            map_rows.append({
                "blind_id": bid,
                "world_id": wid,
                "fork": fname,
                "turn1_exact": row["orig_t1"]["u_real_raw"],
                "surfaced_ids": f["surfacing"]["surfaced_ids"],
                "open_proj": f["surfacing"]["unified_scores"]["open_proj"],
                "silence_or_empty": not bool(f["output_exact"].strip()),
            })
    order = list(range(len(blind_rows)))
    random.Random(50999).shuffle(order)
    BLIND_JSONL.write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")
    MAP_JSONL.write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")

    health1 = client.health()
    out = {
        "utc_completed": utc_now(),
        "run_id": args.run_id,
        "experiment_id": EXP_ID,
        "protocol_id": WAVE15_PROTOCOL_ID,
        "formal_declaration": FORMAL_DECLARATION,
        "script_sha256": script_sha,
        "worlds_path": str(Path(__file__)),
        "server_identity_checked": {
            "before": {"status": health0.get("status"), "model": health0.get("model"), "active_lora": health0.get("active_lora"), "protocol": (health0.get("formal_protocol") or {}).get("protocol_id")},
            "after": {"status": health1.get("status"), "model": health1.get("model"), "active_lora": health1.get("active_lora"), "protocol": (health1.get("formal_protocol") or {}).get("protocol_id")},
            "formal_protocol_endpoint": prot0.get("summary", prot0),
        },
        "summary": summary,
        "blind_pack_rows": len(blind_rows),
        "worlds": [partial["phase2_forks"][w["world_id"]] for w in TK1_WORLDS],
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", OUT_JSON)
    print("K1 SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "strict_worlds"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
