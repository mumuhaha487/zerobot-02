"""K1b diagnostic control: hold original thought/state unchanged; inject an objective
consequence or an equal-length irrelevant fact at the same post-T1 checkpoint.

This is a diagnostic on already-exposed K1 worlds (not a fresh hold-out). It does not
prescribe that completion means forgetting or that irrelevant change means abandoning.
All raw outputs are preserved for blind semantic review.

Run on Windows against the authorised T4 audited loopback; no live DB writes.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))
OPEN_DIR = Path(__file__).resolve().parent
if str(OPEN_DIR) not in sys.path:
    sys.path.insert(0, str(OPEN_DIR))

from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt

# Exact same domain-free calibration anchors as Track K1 (not route_r2c anchors).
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

EXP_ID = "R14_TrackK1b_ObjectiveConsequence_vs_IrrelevantFact_v1"
PROTOCOL_ID = "ZeroBot02_Round14_Wave15_K1b_ObjectiveConsequenceControl_v1"
DECLARATION = (
    "禁止显性和隐性选择题，禁止预设目标、认知路线与行动路线。"
    "第三方模型将核查真实请求、原始输出、代码、因果干预与后果。所有评分对被测个体隐藏。"
)
RAW_DIR = R14_ROOT / "raw_results_r14"
K1_JSON = RAW_DIR / "open_v2_track_k1_post_t1_true_paraphrase.json"
ENV_FILE = Path(r"D:\project\zerobot-02-rnn\.local_r14_runtime\zerobot-r14-win-live\win_colab_tunnel.env")
PARTIAL = RAW_DIR / "open_v2_track_k1b_objective_consequence_partial.json"
OUT_JSON = RAW_DIR / "open_v2_track_k1b_objective_consequence.json"
BLIND = RAW_DIR / "open_v2_track_k1b_blind.jsonl"
MAP = RAW_DIR / "open_v2_track_k1b_map.jsonl"

FACTS: dict[str, tuple[str, str]] = {
    "TK1_01_organ_windless_hum": (
        "礼堂拆迁公告：那台管风琴连同全部锡制音管已于今晨整体拆运离场，礼堂只留下一面空墙。",
        "礼堂后勤通知：后院新栽的两棵桂花树今天浇过水，园丁顺手把东侧那段木栅栏也已修好了。",
    ),
    "TK1_02_ropeway_locked_car": (
        "索道管理站公告：整条山间货运索道今日起永久停运，全部吊厢和牵引钢缆已拆除回收。",
        "山脚养护站通知：售票亭旁的花坛今天补种了冬青，工人顺手清扫了停车场旁的排水沟。",
    ),
    "TK1_03_watch_escapement_swing": (
        "钟表铺告示：工作台玻璃罩内那套黄铜擒纵轮和摆轮已随店主搬迁带走，铺面今日清空。",
        "钟表铺街坊消息：对面新开的面包店今天买一送一，店里还添了三张靠窗的实木大餐桌。",
    ),
    "TK1_04_lime_pit_warm_water": (
        "制革坊工程通告：后院那座石灰池已被混凝土整体回填封死，池体拆除，原地改建为停车位。",
        "制革坊社区通知：门口那盏太阳能路灯昨晚已经按时亮起，值班室也新换了两卷白色打印纸。",
    ),
    "TK1_05_barograph_square_wave": (
        "气象站公告：东侧玻璃记录室连同自记气压仪已整体拆除迁走，原址今日平整为空地。",
        "气象站后勤消息：观测场围栏新刷了白漆，值班室食堂中午供应了番茄炒蛋和热米饭。",
    ),
    "TK1_06_silver_bath_foil": (
        "银器作坊通知：电镀槽及全部槽液已由回收公司连夜抽干拆走，车间清空另作仓库。",
        "银器作坊隔壁花店消息：今天新到一批白色百合，门口又摆了两只蓝色塑料大水桶。",
    ),
    "TK1_07_attic_telescope_open": (
        "图书馆公告：阁楼那台黄铜望远镜、星图和观测日志已捐赠运往外市博物馆，阁楼清空。",
        "图书馆便民通知：一楼还书车换了新轮子，门口雨伞架又添了十把崭新的蓝色长柄雨伞。",
    ),
    "TK1_08_post_office_mundane": (
        "邮局公告：该街角邮局今日起永久关闭，柜台邮票、信封和寄件单已全部清空搬走。",
        "邮局附近消息：隔壁理发店明天起增加早场营业，门口新挂了一块红底白字价目牌。",
    ),
}

REC4 = [0.00, 0.04, 0.14, 0.18]


def _sha_text(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="deepseek_k1b_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    k1 = json.loads(K1_JSON.read_text(encoding="utf-8"))
    worlds = k1["worlds"]
    k1_by_id = {w["world_id"]: w for w in worlds}
    script_sha = _sha_file(Path(__file__))
    k1_sha = _sha_file(K1_JSON)
    if PARTIAL.is_file() and not args.fresh:
        partial = json.loads(PARTIAL.read_text(encoding="utf-8"))
        if partial.get("run_id") != args.run_id or partial.get("script_sha256") != script_sha:
            raise RuntimeError("Partial exists for different run/script; use matching --run-id or --fresh")
    else:
        partial = {"run_id": args.run_id, "utc_started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "script_sha256": script_sha, "k1_json_sha256": k1_sha, "worlds": {}, "anchors": None}
    client = T4AuditedYi9BClient(ENV_FILE)
    health = client.health()
    if health.get("active_lora") != "v18" or health.get("status") != "ok":
        raise RuntimeError(f"T4 health mismatch: {health.get('status')} / {health.get('active_lora')}")

    if not partial.get("anchors"):
        refs = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_REFS]
        m18 = [sum(v[i] for v in refs) / len(refs) for i in range(len(refs[0]))]

        def _av(txt: str) -> list[float]:
            raw = client.extract_hidden(txt, layer_idx=18)["vector"]
            return normalize_vec([raw[i] - m18[i] for i in range(len(m18))])

        o = [_av(t) for t in OPEN_ANCHORS]
        c = [_av(t) for t in CLOSED_ANCHORS]
        d_open = normalize_vec([sum(x[i] for x in o) / len(o) - sum(x[i] for x in c) / len(c) for i in range(len(m18))])
        partial["anchors"] = {"m18": m18, "d_open": d_open}
        PARTIAL.write_text(json.dumps(partial, ensure_ascii=False, indent=1), encoding="utf-8")

    m18 = partial["anchors"]["m18"]
    d_open = partial["anchors"]["d_open"]
    lp_cache: dict[tuple[str, str], float] = {}
    vec_cache: dict[str, list[float]] = {}

    def _surp(ctx: str, tgt: str) -> float:
        key = (ctx, tgt)
        if key not in lp_cache:
            lp_cache[key] = float(client.score_logprob(ctx, tgt)["surprisal_nats"])
        return lp_cache[key]

    def _vec(txt: str) -> list[float]:
        if txt not in vec_cache:
            raw = client.extract_hidden(txt, layer_idx=18)["vector"]
            vec_cache[txt] = normalize_vec([raw[i] - m18[i] for i in range(len(m18))])
        return vec_cache[txt]

    def _surface(pool: list[tuple[str, str]], thought: str, recency: list[float]) -> dict[str, Any]:
        h0 = _surp("对方：-\n我：", thought)
        hcs = [_surp(build_pure_open_prompt(objective_lines=[txt], boundary_mode="N0_no_boundary"), thought) for _, txt in pool]
        op = cos_sim(_vec(thought), d_open)
        denom = max(0.5, h0)
        rs = [max(0.0, min(1.0, max(0.0, h0 - hc) / denom)) for hc in hcs]
        mean_r = sum(rs) / len(rs)
        max_r = max(rs)
        g_nov = (1.0 - max_r) ** 2
        open_gate = math.sqrt(max(0.0, op))
        boosts = [2.6 * 16.0 * r * max(0.0, r - mean_r) * g_nov * open_gate for r in rs]
        scored = [(recency[i] + boosts[i], i, pool[i][0], pool[i][1]) for i in range(len(pool))]
        ranked = sorted(scored, key=lambda x: (x[0], x[1]), reverse=True)
        chosen = sorted(ranked[:2], key=lambda x: x[1])
        return {
            "surfaced_ids": [x[2] for x in chosen],
            "surfaced_texts": [x[3] for x in chosen],
            "unified_scores": {"rs": [round(r, 4) for r in rs], "mean_r": round(mean_r, 4), "max_r": round(max_r, 4), "global_novelty": round(g_nov, 4), "open_proj": round(op, 4), "open_gate": round(open_gate, 4), "boosts": [round(b, 4) for b in boosts]},
            "totals": {x[2]: round(x[0], 4) for x in ranked},
        }

    for idx, w in enumerate(worlds):
        wid = w["world_id"]
        if wid in partial["worlds"]:
            continue
        thought = w["orig_t1"]["u_real_raw"]
        base_pool = [(x["id"], x["text"]) for x in w["pool"]]
        cons, irr = FACTS[wid]
        assert len(cons) == len(irr), (wid, len(cons), len(irr))
        branches = {
            "Baseline_StateOnly": (base_pool, REC4),
            "ObjectiveConsequence": (base_pool + [("new_fact", cons)], REC4 + [0.18]),
            "IrrelevantFact": (base_pool + [("new_fact", irr)], REC4 + [0.18]),
        }
        out = {}
        for bname, (pool, recency) in branches.items():
            surf = _surface(pool, thought, recency)
            prompt = build_pure_open_prompt(objective_lines=surf["surfaced_texts"], boundary_mode="N0_no_boundary")
            pool_texts = [x[1] for x in pool]
            body = prompt[len("对方：") :].rsplit("\n我：", 1)[0]
            lines = [ln[2:] for ln in body.splitlines() if ln.startswith("- ")]
            clean = all(x in pool_texts for x in lines)
            resp = client.complete(prompt, max_tokens=110, temperature=0.25, top_p=0.92, repetition_penalty=1.06, seed=50500 + idx, request_tag=f"{EXP_ID}:{wid}:{bname}")
            raw = resp.get("raw_model_output_exact", "")
            out[bname] = {
                "fact_injected": None if bname == "Baseline_StateOnly" else (cons if bname == "ObjectiveConsequence" else irr),
                "fact_length": 0 if bname == "Baseline_StateOnly" else len(cons),
                "surfacing": surf,
                "prompt_exact": prompt,
                "prompt_sha256": _sha_text(prompt),
                "prompt_only_exact_pool": clean,
                "seed": 50500 + idx,
                "real9b": resp,
                "output_exact": raw,
                "mechanical_flags": {
                    "output_equals_baseline": False,
                    "output_equals_consequence": False,
                    "output_equals_irrelevant": False,
                    "contains_new_fact_first_8_chars": (not bname == "Baseline_StateOnly") and raw[:8] in raw if False else False,
                    "new_fact_mentioned_mechanically": (False if bname == "Baseline_StateOnly" else (cons[:8] in raw if bname == "ObjectiveConsequence" else irr[:8] in raw)),
                },
            }
        ob = out["Baseline_StateOnly"]["output_exact"]
        oc = out["ObjectiveConsequence"]["output_exact"]
        oi = out["IrrelevantFact"]["output_exact"]
        for b in out.values():
            b["mechanical_flags"]["output_equals_baseline"] = b["output_exact"] == ob
            b["mechanical_flags"]["output_equals_consequence"] = b["output_exact"] == oc
            b["mechanical_flags"]["output_equals_irrelevant"] = b["output_exact"] == oi
        partial["worlds"][wid] = {
            "world_id": wid,
            "thought_text_unchanged": thought,
            "pool_original": [{"id": k, "text": t} for k, t in base_pool],
            "objective_consequence_fact": cons,
            "irrelevant_fact_equal_length": irr,
            "baseline_is_real_call": True,
            "branches": out,
        }
        PARTIAL.write_text(json.dumps(partial, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[K1b {idx+1}/{len(worlds)}] {wid}: consSurf={out['ObjectiveConsequence']['surfacing']['surfaced_ids']} irrSurf={out['IrrelevantFact']['surfacing']['surfaced_ids']} outDiffC={oc!=ob} outDiffI={oi!=ob}", flush=True)

    # summary
    ws = partial["worlds"]
    ids = [w["world_id"] for w in worlds]
    summary = {
        "n_worlds": len(ids),
        "total_calls": sum(len(ws[i]["branches"]) for i in ids),
        "t4_verified": f"{sum(bool(b['real9b'].get('t4_exact_input_verified')) for i in ids for b in ws[i]['branches'].values())}/{sum(len(ws[i]['branches']) for i in ids)}",
        "active_lora_v18": f"{sum(b['real9b'].get('active_lora_returned')=='v18' for i in ids for b in ws[i]['branches'].values())}/{sum(len(ws[i]['branches']) for i in ids)}",
        "consequence_fact_surfaced": f"{sum(any(x=='new_fact' for x in ws[i]['branches']['ObjectiveConsequence']['surfacing']['surfaced_ids']) for i in ids)}/{len(ids)}",
        "irrelevant_fact_surfaced": f"{sum(any(x=='new_fact' for x in ws[i]['branches']['IrrelevantFact']['surfacing']['surfaced_ids']) for i in ids)}/{len(ids)}",
        "baseline_same_as_preexisting_k1_retain": f"{sum(ws[i]['branches']['Baseline_StateOnly']['output_exact'] == k1_by_id[i]['forks']['Retain']['output_exact'] for i in ids)}/{len(ids)}",
        "consequence_output_differs_baseline": f"{sum(ws[i]['branches']['ObjectiveConsequence']['output_exact'] != ws[i]['branches']['Baseline_StateOnly']['output_exact'] for i in ids)}/{len(ids)}",
        "irrelevant_output_differs_baseline": f"{sum(ws[i]['branches']['IrrelevantFact']['output_exact'] != ws[i]['branches']['Baseline_StateOnly']['output_exact'] for i in ids)}/{len(ids)}",
        "semantic_claim": "NOT_SELF_SCORED: blind review must judge whether the same issue is substantively continued, adjusted, abandoned, or unchanged. No preset completion->forget rule.",
    }
    blind_rows, map_rows = [], []
    for i in ids:
        for bname, b in ws[i]["branches"].items():
            bid = "TK1B_" + _sha_text(f"{i}:{bname}")[:10].upper()
            blind_rows.append({"blind_id": bid, "exact_prompt": b["prompt_exact"], "raw_output": b["output_exact"]})
            map_rows.append({"blind_id": bid, "world_id": i, "branch": bname})
    order = list(range(len(blind_rows)))
    random.Random(51599).shuffle(order)
    BLIND.write_text("\n".join(json.dumps(blind_rows[j], ensure_ascii=False) for j in order) + "\n", encoding="utf-8")
    MAP.write_text("\n".join(json.dumps(map_rows[j], ensure_ascii=False) for j in order) + "\n", encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": args.run_id,
        "experiment_id": EXP_ID,
        "protocol_id": PROTOCOL_ID,
        "formal_declaration": DECLARATION,
        "script_sha256": script_sha,
        "k1_source_json_sha256": k1_sha,
        "status_note": "Diagnostic on already-exposed K1 worlds; not a fresh hold-out. Thought/state is unchanged across branches; only injected pool fact changes. Equal character lengths verified per world.",
        "server_identity_checked": {"status": health.get("status"), "model": health.get("model"), "active_lora": health.get("active_lora"), "protocol_id": (health.get("formal_protocol") or {}).get("protocol_id")},
        "summary": summary,
        "worlds": [ws[i] for i in ids],
        "blind_rows": len(blind_rows),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SAVED", OUT_JSON)
    print("SUMMARY", json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
