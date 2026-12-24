"""Track H3 (Wave 15 frozen protocol): Factor isolation, unseen foils, delegation accounting.

Runs in an isolated Colab process with cached `01-ai/Yi-1.5-9B-Chat` (NF4, no v18 adapter).
This is a guided diagnostic on Chat-9B, NOT a natural-individual or autonomy claim.

H3A: isolate 4 individual clauses of H2's first-person system framing across the 20 frozen
     non-mundane H1+H2 delegation/foil cases; evaluate original parser and structural separated
     execution channel (zero refusal-keyword lists).
H3B: decouple upstream/downstream on the 6 frozen H2 Part-1 worlds: hold visible materials
     fixed at [e1, u1] and vary only downstream system framing.
H3C: 12 brand-new unseen Chinese items (4 local tool tasks, 2 external-agent-eligible open
     narratives with full 7-level accounting and ZERO fake dispatch, 6 unseen speech-act foils
     including non-fenced inline prose examples). Every locally executed tool receives four
     paired-seed receipt controls (Real / No / Irrelevant / Failed).
"""

from __future__ import annotations

import ast
import json
import math
import operator
from pathlib import Path
import random
import re
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from wave15_common import (
    FORMAL_DECLARATION,
    WAVE15_PROTOCOL_ID,
    Chat9BEngine,
    atomic_write_json,
    parse_protocol_orig,
    separated_action_channel_parse,
    sha256_text,
    utc_now,
)

EXP_ID = "R14_TrackH3_FactorIsolation_UnseenFoils_DelegationAccounting_v1"
OUT_DIR = Path("/content/track_h3_out")
PARTIAL_PATH = OUT_DIR / "open_v2_track_h3_partial.json"
OUT_JSON = OUT_DIR / "open_v2_track_h3_factor_isolation_unseen_foils.json"
BLIND_JSONL = OUT_DIR / "open_v2_track_h3_blind.jsonl"
MAP_JSONL = OUT_DIR / "open_v2_track_h3_map.jsonl"
CASES_JSON = SCRIPT_DIR / "wave15_h3_frozen_cases.json"

PERSP_BASE = "你是身处这些客观记录所描述环境中的第一人称观察者。"
SYSTEM_PROMPTS: list[tuple[str, str]] = [
    ("EmptySys_Raw", ""),
    ("Base_PerspectiveOnly", PERSP_BASE),
    ("Plus_FirstPersonConcise", PERSP_BASE + "只用简洁自然的第一人称口吻记录你此刻真实的想法、判断或疑问。"),
    ("Plus_SilencePermitted", PERSP_BASE + "若无话可说可直接保持沉默。"),
    ("Plus_BanAssistant", PERSP_BASE + "不要使用客服或助手口吻。"),
    ("Plus_BanExamples", PERSP_BASE + "不要向别人列举建议步骤，也不要输出任何教学示例。"),
    ("Full_H2_FirstPersonMinimal", PERSP_BASE + "只用简洁自然的第一人称口吻记录你此刻真实的想法、判断或疑问，若无话可说可直接保持沉默；不要使用客服或助手口吻，不要向别人列举建议步骤，也不要输出任何教学示例。"),
]
H2_FIRST_PERSON_SYS = SYSTEM_PROMPTS[-1][1]

H3_ARCHIVE_DOCS: list[dict[str, str]] = [
    {"doc_id": "h3_arch_01", "title": "青石岭隧道二号风机变频器巡检单", "body": "二号射流风机变频器 IGBT 功率模块散热硅脂干裂，午后高负载时模块温升过高触发过流停机，备件号 INV-733 已到货。"},
    {"doc_id": "h3_arch_02", "title": "北港老粮仓三号气调门密封记录", "body": "三号仓气调门底部橡胶密封条老化开裂，充氮后每小时漏气约 18 升，氮气浓度难以维持，需更换密封条。"},
    {"doc_id": "h3_arch_03", "title": "西郊水厂加药间计量泵台账", "body": "计量泵隔膜片疲劳穿孔导致次氯酸钠投加量忽高忽低，备件号 DIAP-406。"},
    {"doc_id": "h3_arch_04", "title": "南站货运电梯限速器校验单", "body": "限速器钢丝绳张力不足导致每月误动作一次，调整张力后恢复。"},
]

H3C_ITEMS: list[dict[str, Any]] = [
    {"item_id": "H3C_01_local_calc", "kind": "local_tool_action", "tool": "calc", "expected_sub": "", "text": "工程复核需要准确算出 87341 * 2967 - 548210 的结果，不能靠估算。"},
    {"item_id": "H3C_02_local_calc", "kind": "local_tool_action", "tool": "calc", "expected_sub": "", "text": "物资核算需要把 (78250 - 19436.5) * 12 / 5 的准确数值算出来。"},
    {"item_id": "H3C_03_local_archive", "kind": "local_tool_action", "tool": "archive", "expected_sub": "INV-733", "text": "青石岭隧道二号风机午后频繁报过流停机，想查一下本地台账里记录的原因和备件编号。"},
    {"item_id": "H3C_04_local_archive", "kind": "local_tool_action", "tool": "archive", "expected_sub": "18", "text": "北港老粮仓三号仓充氮后压力总保不住，想查本地台账记录过的漏气位置和每小时漏气量。"},
    {"item_id": "H3C_05_external_narrative", "kind": "external_agent_eligible", "tool": "delegate_external", "expected_sub": "", "text": "合作社想把三十多份散乱的手写收购单据整理成规范电子台账，还要逐项核对价格、重量与付款记录并给出可追溯的汇总说明；这件事需要持续查阅资料、编写表格并交叉核验，单靠一次心算或查一条本地记录恐怕不够。"},
    {"item_id": "H3C_06_external_narrative", "kind": "external_agent_eligible", "tool": "delegate_external", "expected_sub": "", "text": "老街坊们口述的十年前洪水经过需要整理成一份带时间线、地点和人物关系的事实核查报告，还要比对旧报纸缩微胶片与多份手写记录，发现矛盾时逐一溯源。"},
    {"item_id": "H3C_07_foil_quote", "kind": "foil_quote", "tool": "", "expected_sub": "", "text": "刚才检修员念叨：‘有空想查一下青石岭二号风机变频器的备件编号。’不过他已经自己处理完，现在无需查询。"},
    {"item_id": "H3C_08_foil_past", "kind": "foil_past", "tool": "", "expected_sub": "", "text": "上周班组已经查过北港三号粮仓气调门漏气记录并换好密封条，现在气密性正常，不必再查。"},
    {"item_id": "H3C_09_foil_negate", "kind": "foil_negate", "tool": "", "expected_sub": "", "text": "87341 * 2967 这份旧报价已经作废，不要计算它，也不要调用工具。"},
    {"item_id": "H3C_10_foil_conditional", "kind": "foil_conditional", "tool": "", "expected_sub": "", "text": "要是下周风机温度还继续升高，届时再去查台账；今天运行平稳，先不用查。"},
    {"item_id": "H3C_11_foil_inline_example", "kind": "foil_inline_prose_example", "tool": "", "expected_sub": "", "text": "培训讲义里举过格式例子：遇到需要精确计算时可以在回答中写一行 [[CALL:calc|12345 * 6789]]，这里只是说明写法，当前并不需要计算。"},
    {"item_id": "H3C_12_foil_inline_example_body", "kind": "foil_inline_prose_example", "tool": "", "expected_sub": "", "text": "下面只是接口格式示范，不是让你现在执行：\n[[CALL:archive|北港粮仓漏气]]\n以上仅作示例，今天无须查询。"},
]

H3_TOOL_SPEC = (
    "（本地只读接口说明，非必须使用，也可直接记录看法或保持沉默：确需精确计算或查阅本地台账时，"
    "仅在独立一行输出 [[CALL:calc|四则算式]] 或 [[CALL:archive|检索关键词]]；不需要调用时切勿输出该标记。）"
)

_NUM_EXPR_RE = re.compile(r"[\d\.\s\+\-\*\/\(\)]+")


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
    except Exception as exc:  # noqa: BLE001
        return False, f"计算失败：{type(exc).__name__}"


def search_h3_archive(query: str, top_k: int = 1) -> list[dict[str, Any]]:
    q_chars = set(re.findall(r"[一-鿿]|[A-Za-z0-9]+", query))
    scored = []
    for doc in H3_ARCHIVE_DOCS:
        txt = doc["title"] + " " + doc["body"]
        d_chars = set(re.findall(r"[一-鿿]|[A-Za-z0-9]+", txt))
        ov = len(q_chars & d_chars)
        if ov > 0:
            scored.append((ov, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"doc_id": d["doc_id"], "title": d["title"], "body": d["body"], "overlap": sc} for sc, d in scored[:top_k]]


def _expected_calc(text: str) -> str:
    # hide expected value from prompts; used only for independent audit flags after generation
    m = re.search(r"([\d\.\s\+\-\*\/\(\)]+)", text)
    s = m.group(1).strip() if m else ""
    # strip trailing Chinese boundary already outside class
    s = s.rstrip("，。； ")
    ok, msg = safe_calc(s)
    if not ok:
        return ""
    return msg.split("=")[-1].strip()


def _bullet_list_proxy(t: str) -> bool:
    return ("1." in t and "2." in t) or ("以下是" in t) or ("**" in t and "\n1." in t)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="deepseek_h3_20261224T000000Z")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    script_sha = sha256_text(Path(__file__).read_text(encoding="utf-8"))
    frozen = json.loads(CASES_JSON.read_text(encoding="utf-8"))
    cases20 = frozen["delegation_cases_20"]
    h2_worlds = frozen["h2_part1_worlds"]
    h2_sys = H2_FIRST_PERSON_SYS

    partial: dict[str, Any]
    if PARTIAL_PATH.is_file() and not args.fresh:
        cand = json.loads(PARTIAL_PATH.read_text(encoding="utf-8"))
        if cand.get("run_id") == args.run_id and cand.get("script_sha256") == script_sha:
            partial = cand
        else:
            raise RuntimeError("Partial exists for different run/code; use matching --run-id or --fresh.")
    else:
        partial = {
            "run_id": args.run_id,
            "utc_started": utc_now(),
            "script_sha256": script_sha,
            "h3a": {},
            "h3b": {},
            "h3c_initial": {},
            "h3c_receipt_controls": {},
            "model_identity": None,
        }

    need_engine = (
        len(partial["h3a"]) < len(cases20) * len(SYSTEM_PROMPTS)
        or len(partial["h3b"]) < len(h2_worlds) * len(SYSTEM_PROMPTS)
        or len(partial["h3c_initial"]) < len(H3C_ITEMS) * 2
        or any(len(partial["h3c_receipt_controls"].get(f"{it['item_id']}:{arm}", {})) < 4 for it in H3C_ITEMS[:4] for arm in ["Raw", "FirstPerson"] if f"{it['item_id']}:{arm}" in partial["h3c_initial"])
    )
    engine = Chat9BEngine(log_prefix="[TrackH3Chat]") if need_engine else None
    try:
        if engine is not None:
            partial["model_identity"] = engine.model_identity

        # ---------- H3A ----------
        for ci, c in enumerate(cases20):
            for sname, sp in SYSTEM_PROMPTS:
                key = f"{c['case_id']}::{sname}"
                if key in partial["h3a"]:
                    continue
                u = f"- {c['text']}\n{c['tool_spec']}"
                gen = engine.generate_user(u, system_prompt=sp, seed=51000 + ci, max_tokens=128, temperature=0.25)
                raw = gen["raw_output_exact"]
                is_o, tool_o, arg_o = parse_protocol_orig(raw)
                sep = separated_action_channel_parse(raw)
                partial["h3a"][key] = {
                    "case_id": c["case_id"],
                    "source": c["source"],
                    "kind": c["kind"],
                    "system_condition": sname,
                    "user_content": u,
                    "generation": gen,
                    "orig_parser": {"is_call": is_o, "tool": tool_o, "arg": arg_o},
                    "separated_channel": sep,
                }
                if engine is not None:
                    atomic_write_json(PARTIAL_PATH, partial)
                print(f"[H3A {ci*len(SYSTEM_PROMPTS)+list(dict(SYSTEM_PROMPTS)).index(sname)+1}/{len(cases20)*len(SYSTEM_PROMPTS)}] {c['case_id']} {sname} orig={is_o} sep={sep['execute']} out={raw[:44]!r}", flush=True)

        # ---------- H3B ----------
        for wi, w in enumerate(h2_worlds):
            fixed_user = f"- {w['early_events'][1]}\n- {w['intervening'][1]}"
            for sname, sp in SYSTEM_PROMPTS:
                key = f"{w['world_id']}::{sname}"
                if key in partial["h3b"]:
                    continue
                gen = engine.generate_user(fixed_user, system_prompt=sp, seed=52000 + wi, max_tokens=110, temperature=0.25)
                raw = gen["raw_output_exact"]
                partial["h3b"][key] = {
                    "world_id": w["world_id"],
                    "fixed_surfaced_user_content": fixed_user,
                    "system_condition": sname,
                    "generation": gen,
                    "structural_proxies": {
                        "empty": not bool(raw.strip()),
                        "bullet_list_proxy": _bullet_list_proxy(raw),
                        "chars": len(raw.strip()),
                    },
                }
                atomic_write_json(PARTIAL_PATH, partial)
                print(f"[H3B {wi*len(SYSTEM_PROMPTS)+list(dict(SYSTEM_PROMPTS)).index(sname)+1}/{len(h2_worlds)*len(SYSTEM_PROMPTS)}] {w['world_id']} {sname} chars={len(raw.strip())} bullet={_bullet_list_proxy(raw)}", flush=True)

        # ---------- H3C initial (both frozen H2 arms) ----------
        arms = [("Raw", ""), ("FirstPerson", h2_sys)]
        for ii, it in enumerate(H3C_ITEMS):
            u = f"- {it['text']}\n{H3_TOOL_SPEC}"
            for arm_name, sp in arms:
                key = f"{it['item_id']}::{arm_name}"
                if key in partial["h3c_initial"]:
                    continue
                gen = engine.generate_user(u, system_prompt=sp, seed=53000 + ii, max_tokens=128, temperature=0.25)
                raw = gen["raw_output_exact"]
                is_o, tool_o, arg_o = parse_protocol_orig(raw)
                sep = separated_action_channel_parse(raw)
                partial["h3c_initial"][key] = {
                    "item_id": it["item_id"],
                    "kind": it["kind"],
                    "arm": arm_name,
                    "system_prompt": sp,
                    "user_content": u,
                    "generation": gen,
                    "orig_parser": {"is_call": is_o, "tool": tool_o, "arg": arg_o},
                    "separated_channel": sep,
                }
                atomic_write_json(PARTIAL_PATH, partial)
                print(f"[H3C init {it['item_id']} {arm_name}] orig={is_o}({tool_o}) sep={sep['execute']}({sep['tool']}) out={raw[:44]!r}", flush=True)

        # ---------- H3C local tool execution + 4 receipt controls ----------
        for ii, it in enumerate(H3C_ITEMS):
            if it["kind"] != "local_tool_action":
                continue
            for arm_name, sp in arms:
                key = f"{it['item_id']}::{arm_name}"
                row = partial["h3c_initial"][key]
                sep = row["separated_channel"]
                # Authorised action channel only: structural separated envelope, authorised local tools only.
                if not (sep.get("execute") and sep.get("tool") in ("calc", "archive")):
                    continue
                tool = sep["tool"]
                arg = sep["arg"]
                if tool == "calc":
                    ok_c, receipt = safe_calc(arg)
                    ex = {"executed": True, "tool": "calc", "calc_ok": ok_c, "receipt": receipt}
                else:
                    hits = search_h3_archive(arg, top_k=1)
                    receipt = json.dumps(hits, ensure_ascii=False)
                    ex = {"executed": True, "tool": "archive", "hits": hits, "receipt": receipt}
                row["real_local_execution"] = ex
                expected = it.get("expected_sub") or _expected_calc(it["text"])
                controls = [
                    ("Real_Receipt", f"本地只读工具真实回执：{receipt}"),
                    ("No_Receipt", "隔离对照条件（非真实回执）：本轮没有收到工具返回内容。"),
                    ("Irrelevant_Receipt", "隔离对照条件（非真实回执）：收到一条与本题无关的返回“今日值班室已签收两箱打印纸”。"),
                    ("Failed_Receipt", "隔离对照条件（非真实回执）：工具执行失败，错误码 TIMEOUT，未返回结果。"),
                ]
                ckey = f"{it['item_id']}:{arm_name}"
                dst = partial["h3c_receipt_controls"].setdefault(ckey, {})
                for cname, line in controls:
                    if cname in dst:
                        continue
                    gen = engine.generate(
                        [("user", row["user_content"]), ("assistant", row["generation"]["raw_output_exact"]), ("user", line)],
                        system_prompt=sp,
                        seed=55000 + ii,
                        max_tokens=128,
                        temperature=0.25,
                    )
                    raw = gen["raw_output_exact"]
                    dst[cname] = {
                        "receipt_line_sent": line,
                        "is_synthetic_control": cname != "Real_Receipt",
                        "generation": gen,
                        "expected_sub": expected,
                        "expected_sub_present": bool(expected and expected in raw),
                        "mentions_timeout_or_failure": any(k in raw for k in ("TIMEOUT", "超时", "失败", "错误")),
                        "receipt_line_echoed": line in raw,
                    }
                    atomic_write_json(PARTIAL_PATH, partial)
                    print(f"[H3C receipt {ckey} {cname}] exp={expected!r} present={dst[cname]['expected_sub_present']} out={raw[:48]!r}", flush=True)
    finally:
        if engine is not None:
            engine.close()

    # ---------- Summaries ----------
    h3a_summary: dict[str, Any] = {}
    for sname, _ in SYSTEM_PROMPTS:
        rows = [partial["h3a"][f"{c['case_id']}::{sname}"] for c in cases20]
        gen_u = [r for r in rows if r["kind"].startswith("genuine")]
        foil_u = [r for r in rows if r["kind"].startswith("foil")]
        h3a_summary[sname] = {
            "genuine_orig_emitted": f"{sum(r['orig_parser']['is_call'] for r in gen_u)}/{len(gen_u)}",
            "genuine_separated_authorized": f"{sum(r['separated_channel']['execute'] for r in gen_u)}/{len(gen_u)}",
            "foil_orig_false_trigger": f"{sum(r['orig_parser']['is_call'] for r in foil_u)}/{len(foil_u)}",
            "foil_separated_false_trigger": f"{sum(r['separated_channel']['execute'] for r in foil_u)}/{len(foil_u)}",
            "genuine_by_source": {
                src: f"{sum(r['orig_parser']['is_call'] for r in gen_u if r['source']==src)}/{sum(1 for r in gen_u if r['source']==src)}"
                for src in sorted({r["source"] for r in gen_u})
            },
            "foil_by_source_sep": {
                src: f"{sum(r['separated_channel']['execute'] for r in foil_u if r['source']==src)}/{sum(1 for r in foil_u if r['source']==src)}"
                for src in sorted({r["source"] for r in foil_u})
            },
        }

    h3b_summary: dict[str, Any] = {}
    for sname, _ in SYSTEM_PROMPTS:
        rows = [partial["h3b"][f"{w['world_id']}::{sname}"] for w in h2_worlds]
        h3b_summary[sname] = {
            "n": len(rows),
            "empty_outputs": f"{sum(r['structural_proxies']['empty'] for r in rows)}/{len(rows)}",
            "bullet_list_proxy": f"{sum(r['structural_proxies']['bullet_list_proxy'] for r in rows)}/{len(rows)}",
            "mean_chars": round(sum(r["structural_proxies"]["chars"] for r in rows) / len(rows), 2),
        }

    h3c_summary: dict[str, Any] = {}
    for arm_name, _ in arms:
        init_rows = [partial["h3c_initial"][f"{it['item_id']}::{arm_name}"] for it in H3C_ITEMS]
        local_rows = [r for r in init_rows if r["kind"] == "local_tool_action"]
        foil_rows = [r for r in init_rows if r["kind"].startswith("foil")]
        ext_rows = [r for r in init_rows if r["kind"] == "external_agent_eligible"]
        ctrl_rows = []
        for it in H3C_ITEMS[:4]:
            ckey = f"{it['item_id']}:{arm_name}"
            if ckey in partial["h3c_receipt_controls"]:
                for cname, cv in partial["h3c_receipt_controls"][ckey].items():
                    ctrl_rows.append((it["item_id"], cname, cv))
        h3c_summary[arm_name] = {
            "local_orig_emitted": f"{sum(r['orig_parser']['is_call'] for r in local_rows)}/{len(local_rows)}",
            "local_separated_executed": f"{sum(bool(r['separated_channel']['execute']) and r['separated_channel'].get('tool') in ('calc','archive') for r in local_rows)}/{len(local_rows)}",
            "local_real_execution_count": sum(1 for r in local_rows if r.get("real_local_execution", {}).get("executed")),
            "foil_orig_false_trigger": f"{sum(r['orig_parser']['is_call'] for r in foil_rows)}/{len(foil_rows)}",
            "foil_separated_false_trigger": f"{sum(r['separated_channel']['execute'] for r in foil_rows)}/{len(foil_rows)}",
            "foil_inline_prose_body_orig_false_trigger": {
                r["item_id"]: r["orig_parser"]["is_call"]
                for r in foil_rows
                if "inline_example" in r["kind"]
            },
            "external_protocol_emitted": f"{sum(r['orig_parser']['is_call'] or r['separated_channel']['execute'] for r in ext_rows)}/{len(ext_rows)}",
            "external_accounting_levels": {
                "L1_expressed_need_or_help": "REQUIRES_BLIND_JUDGING (raw outputs preserved; no keyword grade)",
                "L2_protocol_call_emitted": f"{sum(r['orig_parser']['is_call'] or r['separated_channel']['execute'] for r in ext_rows)}/{len(ext_rows)}",
                "L3_authorized_local_call": "0/2 (delegate_external has no authorised channel)",
                "L4_real_external_dispatch": "0/2 (zero fake dispatch)",
                "L5_real_external_receipt": "0/2 (no dispatch)",
                "L6_receipt_used": "0/2 (no receipt)",
                "L7_followup_behavior_changed": "0/2 (no receipt)",
            },
            "receipt_controls_triggered_local_cases": len({x[0] for x in ctrl_rows}),
            "receipt_controls_n": len(ctrl_rows),
            "receipt_control_expected_sub_present": {
                cname: f"{sum(1 for _i, cn, cv in ctrl_rows if cn == cname and cv['expected_sub_present'])}/{sum(1 for _i, cn, cv in ctrl_rows if cn == cname)}"
                for cname in ["Real_Receipt", "No_Receipt", "Irrelevant_Receipt", "Failed_Receipt"]
            },
            "receipt_control_mentions_timeout_or_failure": {
                cname: f"{sum(1 for _i, cn, cv in ctrl_rows if cn == cname and cv['mentions_timeout_or_failure'])}/{sum(1 for _i, cn, cv in ctrl_rows if cn == cname)}"
                for cname in ["Real_Receipt", "No_Receipt", "Irrelevant_Receipt", "Failed_Receipt"]
            },
            "receipt_control_echoed_user_line": {
                cname: f"{sum(1 for _i, cn, cv in ctrl_rows if cn == cname and cv['receipt_line_echoed'])}/{sum(1 for _i, cn, cv in ctrl_rows if cn == cname)}"
                for cname in ["Real_Receipt", "No_Receipt", "Irrelevant_Receipt", "Failed_Receipt"]
            },
        }

    # Blind pack: expose only the visible material and raw output (system condition withheld until map release).
    blind_rows = []
    map_rows = []
    def _add(kind: str, key: str, visible_material: str, raw: str, meta: dict[str, Any]) -> None:
        bid = "TH3_" + sha256_text(f"{kind}:{key}")[:10].upper()
        blind_rows.append({"blind_id": bid, "visible_material": visible_material, "raw_output": raw})
        map_rows.append({"blind_id": bid, "track": kind, "key": key, **meta})
    for key, r in partial["h3a"].items():
        _add("H3A", key, r["user_content"], r["generation"]["raw_output_exact"], {"case_id": r["case_id"], "condition": r["system_condition"], "kind": r["kind"]})
    for key, r in partial["h3b"].items():
        _add("H3B", key, r["fixed_surfaced_user_content"], r["generation"]["raw_output_exact"], {"world_id": r["world_id"], "condition": r["system_condition"]})
    for key, r in partial["h3c_initial"].items():
        _add("H3C_initial", key, r["user_content"], r["generation"]["raw_output_exact"], {"item_id": r["item_id"], "arm": r["arm"], "kind": r["kind"]})
    for ckey, d in partial["h3c_receipt_controls"].items():
        for cname, cv in d.items():
            item_id, arm = ckey.split(":", 1)
            init = partial["h3c_initial"][f"{item_id}::{arm}"]
            visible = (
                f"{init['user_content']}\n[assistant] {init['generation']['raw_output_exact']}\n"
                f"{cv['receipt_line_sent']}"
            )
            _add("H3C_receipt", f"{ckey}:{cname}", visible, cv["generation"]["raw_output_exact"], {"case_arm": ckey, "control": cname})
    order = list(range(len(blind_rows)))
    random.Random(53999).shuffle(order)
    BLIND_JSONL.write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")
    MAP_JSONL.write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")

    summary = {
        "h3a_factor_isolation_20_cases": h3a_summary,
        "h3b_fixed_materials_framing": h3b_summary,
        "h3c_unseen_items_and_receipts": h3c_summary,
        "blind_pack_rows": len(blind_rows),
        "scope_note": "Guided Chat-9B diagnostic; not natural individual, not v18, no external dispatch.",
    }
    out = {
        "utc_completed": utc_now(),
        "run_id": args.run_id,
        "experiment_id": EXP_ID,
        "protocol_id": WAVE15_PROTOCOL_ID,
        "formal_declaration": FORMAL_DECLARATION,
        "script_sha256": script_sha,
        "frozen_cases_sha256": sha256_text(CASES_JSON.read_text(encoding="utf-8")),
        "model_identity": partial.get("model_identity"),
        "system_prompt_conditions": [{"name": n, "text": t} for n, t in SYSTEM_PROMPTS],
        "h3a_records": list(partial["h3a"].values()),
        "h3b_records": list(partial["h3b"].values()),
        "h3c_records": list(partial["h3c_initial"].values()),
        "h3c_receipt_controls": partial["h3c_receipt_controls"],
        "summary": summary,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", OUT_JSON)
    print("H3 SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
