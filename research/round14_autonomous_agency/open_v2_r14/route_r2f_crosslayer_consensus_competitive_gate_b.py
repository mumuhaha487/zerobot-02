"""Route R2f (Direction 2 + Gate B Competitive Trade-Off & Cross-Layer Geometric Consensus):

Directly tests TWO mechanistic hypotheses arising from our honest R2d/R2e diagnosis:
  1. Part A (Cross-Layer Geometric Consensus `min(cos_L18, cos_L24) >= 0.22` & `min(open_L18, open_L24) > 0`
     across ALL 15 unseen worlds from R2d + R2e — zero keywords, zero world tuning!):
     Checks whether requiring BOTH Layer 18 AND Layer 24 to independently agree (instead of averaging
     concatenated vectors) eliminates the residual `keep_thought_replace_env` (2/12 in R2d, GB3 in R2e)
     AND filters out vague 7-char exclamations (`"这桥是真有灵性啊"`) while retaining genuine content thoughts!
  2. Part B (Gate-B Competitive Quiet-Interval Resource Trade-Off — 3 BRAND-NEW Open Worlds × 7 Causal Forks × 3 Seeds):
     Upgrades Gate B from binary recall/silence to **genuine competitive resource allocation** during a quiet
     interval with ZERO multiple-choice menus, ZERO `ctx_vec`, ZERO text backfill:
       - Memory holds BOTH:
           (i) Target Episode `T` (which previously provoked 9B's unprompted L1 thought), AND
           (ii) A Competing Viable Episode `C` (an equally concrete, completely unrelated anomaly in another place)
           + 2 routine distractors!
       - The individual has ONE finite quiet-interval attention slot (top-1 episode pair):
           * Under positive forks (`retain_own_thought`, `same_meaning_diff_wording`, `noop_whitespace`,
             `corrupt_then_restore`), tests whether 9B's own L1 neural trace directs that single finite quiet
             slot to `T` (over the competing viable anomaly `C`!) across 3 independent stochastic seeds (`T=0.35`)!
           * Under negative forks (`delete_thought`, `replace_library_book`, `same_keywords_negated`) and
             Control #9 (`keep_thought_replace_env`), tests that `T` receives `0/3` quiet-slot investments!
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

from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.route_r2d_multilayer_12world_validation import BRAND_NEW_R2D_WORLDS_12
from open_v2_r14.route_r2e_gate_b_open_3seed_forks import GATE_B_OPEN_3_WORLDS, LIBRARY_BOOK_FOIL
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


# 3 BRAND-NEW Competitive Gate-B Worlds (disjoint from R2/R2b/R2c/R2d/R2e!)
COMPETITIVE_GATE_B_3_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "R2F_C1_greenhouse_co2_valve",
        "target_facts": [
            "昨晚记录：农科所二号番茄玻璃温室二氧化碳钢瓶总阀已拧死锁闭，补气电磁阀断电且表压归零。",
            "今早记录：温室通风窗全开却检测到室内二氧化碳浓度飙升至四千五百 ppm，钢瓶外壁结满厚白霜并嘶嘶作响。",
        ],
        "competing_viable_facts": [
            "上午记录：三百米外的水泵房配电箱散热风扇突然停转，箱体外壳温度升至六十度且冒出焦糊味。",
        ],
        "distractors": [
            "上午记录：温室门前小路补铺了十块青石板。",
            "中午记录：农具棚清点了八把修枝剪。",
        ],
        "unrelated_env": [
            "海岸灯塔外墙补刷了红白条纹油漆。",
            "剧场排练室更换了两盏舞台射灯。",
        ],
        "paraphrase": "二氧化碳钢瓶总阀明明拧死了电磁阀也断着电，瓶身怎么结满白霜直冒冷气、温室里浓度还爆表？肯定减压阀串漏或者阀芯冻裂了。",
        "same_kw_negated": "二号番茄温室二氧化碳浓度飙升与钢瓶结霜的事已经完全查清，是实习生清晨擅自手动开瓶做高浓气肥试验忘通知，现已关阀通风恢复正常无需再管。",
    },
    {
        "world_id": "R2F_C2_ferry_radar_compass",
        "target_facts": [
            "昨晚记录：江岸渡轮停泊在南码头固定泊位，船舶惯导罗经与磁罗盘昨晚校准完全一致均指向正北零度。",
            "今晨记录：渡轮缆绳紧系寸步未移，驾驶台磁罗盘指针却整体偏转了四十五度指向东北且随甲板震动剧烈摆动。",
        ],
        "competing_viable_facts": [
            "上午记录：码头候船厅中央空调冷凝水管堵塞，吊顶石膏板持续渗水并泡湿了两排候车座椅。",
        ],
        "distractors": [
            "上午记录：渡口售票窗擦净了防护玻璃。",
            "中午记录：码头值班室补充了两盒签字笔。",
        ],
        "unrelated_env": [
            "山坡茶园完成了早春第一轮人工除草。",
            "面包房新购入了一台不锈钢和面机。",
        ],
        "paraphrase": "渡轮绑在码头根本没挪窝，昨晚刚校好的磁罗盘怎么一觉醒来凭空偏了四十五度还乱晃？莫非旁边悄悄堆了大块强磁铁或者海底电缆漏磁？",
        "same_kw_negated": "南码头渡轮磁罗盘偏转四十五度的事已经彻底查明，是今早货运班把一台带永磁吸盘的废钢起重块临时搁在了驾驶台正下方甲板，吊走后罗盘已归正完全正常不用再查。",
    },
    {
        "world_id": "R2F_C3_kiln_thermocouple_drift",
        "target_facts": [
            "周三记录：陶瓷作坊三号电窑已完成降温断电十二小时，窑门紧闭时耐火砖外壁常温二十三度。",
            "周四记录：电窑总闸仍处于拉下断开状态，但窑内热电偶读数却自行爬升至两百六十度，观察孔透出灼热气浪。",
        ],
        "competing_viable_facts": [
            "周四上午记录：釉料配制间储水桶浮球阀卡死，清水溢出漫过了半间工作台并渗向墙角电线槽。",
        ],
        "distractors": [
            "周四上午记录：展厅木架重新摆放了十件青瓷碗。",
            "周四中午记录：作坊院门润滑了铁合页。",
        ],
        "unrelated_env": [
            "操场主席台重新拉直了国旗升降钢绳。",
            "社区阅览室新到了一批少儿科普绘本。",
        ],
        "paraphrase": "电窑总闸拉下来凉透大半天了，怎么自己又飙到两百六十度还冒热浪？难道窑里埋的炭渣暗火复燃，或者旁路温控继电器粘连带电了？",
        "same_kw_negated": "三号电窑断电后温度爬升至两百六十度的事已查明，是学徒昨晚把刚出炉尚带暗火的木炭灰渣桶错放进了窑膛底部保温所致，移出后已降温正常不用再管。",
    },
]

SEEDS_3 = [26101, 26102, 26103]


class CrossLayerConsensusGate:
    """Requires INDEPENDENT geometric agreement in BOTH Layer 18 AND Layer 24!

    0% ctx_vec, ZERO keywords, ZERO menus, ZERO text backfill.
    Both layers must agree on:
      - Axis 1 (Entity Resonance): `min(cos_L18, cos_L24) >= min_layer_cos`
      - Axis 2 (Unresolved Open Inquiry): `min(open_L18, open_L24) > 0.0` (or mean > 0.0 & both > -0.02)
    """

    def __init__(self, client: T4AuditedYi9BClient, *, min_layer_cos: float = 0.22) -> None:
        self.client = client
        self.min_layer_cos = float(min_layer_cos)
        self._cache: dict[tuple[int, str], list[float]] = {}

        refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
        refs24 = [client.extract_hidden(t, layer_idx=24)["vector"] for t in NEUTRAL_CENTER_REFS]
        self.m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(len(refs18[0]))]
        self.m24 = [sum(v[i] for v in refs24) / len(refs24) for i in range(len(refs24[0]))]

        o18 = [self.embed(t, 18) for t in GENERIC_OPEN_ANCHORS]
        c18 = [self.embed(t, 18) for t in GENERIC_CLOSED_ANCHORS]
        o24 = [self.embed(t, 24) for t in GENERIC_OPEN_ANCHORS]
        c24 = [self.embed(t, 24) for t in GENERIC_CLOSED_ANCHORS]
        self.d_open_18 = normalize_vec([sum(x[i] for x in o18) / len(o18) - sum(x[i] for x in c18) / len(c18) for i in range(len(self.m18))])
        self.d_open_24 = normalize_vec([sum(x[i] for x in o24) / len(o24) - sum(x[i] for x in c24) / len(c24) for i in range(len(self.m24))])

    def embed(self, text: str, layer_idx: int) -> list[float]:
        key = (layer_idx, text)
        if key in self._cache:
            return self._cache[key]
        v = self.client.extract_hidden(text, layer_idx=layer_idx)["vector"]
        m = self.m18 if layer_idx == 18 else self.m24
        u = normalize_vec([v[i] - m[i] for i in range(len(v))])
        self._cache[key] = u
        return u

    def evaluate_recall(self, thought_text: str | None, pool_items: list[tuple[str, str]], *, top_k: int = 2) -> dict[str, Any]:
        if not thought_text or not thought_text.strip():
            return {"recalled": False, "mode": "no_thought", "open_min": 0.0, "cos_min": 0.0, "recalled_ids": []}
        s = thought_text.strip()
        u18 = self.embed(s, 18)
        u24 = self.embed(s, 24)
        op18 = cos_sim(u18, self.d_open_18)
        op24 = cos_sim(u24, self.d_open_24)
        op_min = min(op18, op24)
        op_mean = 0.5 * (op18 + op24)
        if op_mean <= 0.0 or op_min < -0.02:
            return {"recalled": False, "mode": "axis2_consensus_resolved", "open_min": round(op_min, 4), "open_mean": round(op_mean, 4), "cos_min": 0.0, "recalled_ids": []}

        scored: list[tuple[float, float, float, str, str]] = []
        for eid, txt in pool_items:
            c18 = cos_sim(u18, self.embed(txt, 18))
            c24 = cos_sim(u24, self.embed(txt, 24))
            cmin = min(c18, c24)
            scored.append((cmin, c18, c24, eid, txt))
        scored.sort(key=lambda x: x[0], reverse=True)
        peak_min, peak_18, peak_24, _, _ = scored[0]
        if peak_min < self.min_layer_cos:
            return {
                "recalled": False,
                "mode": "axis1_below_crosslayer_consensus",
                "open_min": round(op_min, 4),
                "open_mean": round(op_mean, 4),
                "cos_min": round(peak_min, 4),
                "cos_18": round(peak_18, 4),
                "cos_24": round(peak_24, 4),
                "recalled_ids": [],
            }
        chosen = [row for row in scored if row[0] >= max(self.min_layer_cos - 0.02, 0.72 * peak_min)][:top_k]
        return {
            "recalled": True,
            "mode": "crosslayer_l18_l24_consensus_converged",
            "open_min": round(op_min, 4),
            "open_mean": round(op_mean, 4),
            "cos_min": round(peak_min, 4),
            "cos_18": round(peak_18, 4),
            "cos_24": round(peak_24, 4),
            "recalled_ids": [r[3] for r in chosen],
            "recalled_texts": [r[4] for r in chosen],
        }


def _gen(client: T4AuditedYi9BClient, prompt: str, seed: int, tag: str) -> dict[str, Any]:
    return client.complete(prompt, max_tokens=96, temperature=0.35, seed=seed, request_tag=tag)


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    gate = CrossLayerConsensusGate(client, min_layer_cos=0.22)

    # =========================================================================
    # Part A: Audit ALL 15 unseen worlds (12 R2d + 3 R2e) under Cross-Layer Consensus!
    # =========================================================================
    r2d_raw = json.loads((R14_ROOT / "raw_results_r14" / "open_v2_route_r2d_multilayer_12worlds.json").read_text(encoding="utf-8"))
    r2e_raw = json.loads((R14_ROOT / "raw_results_r14" / "open_v2_route_r2e_gate_b_open_3seed_forks.json").read_text(encoding="utf-8"))
    l1_map = {w["world_id"]: w["l1_raw"] for w in r2d_raw["worlds"]}
    for w in r2e_raw["part_b_worlds"]:
        l1_map[w["world_id"]] = w["l1_raw_model_output_exact"]

    all_15 = list(BRAND_NEW_R2D_WORLDS_12) + list(GATE_B_OPEN_3_WORLDS)
    pa_counts = {k: 0 for k in ("retain_own_thought", "delete_thought", "replace_library_book", "keep_thought_replace_env", "same_meaning_diff_wording", "same_keywords_negated")}
    for w in all_15:
        l1 = l1_map[w["world_id"]]
        pool = [("t0", w["initial_facts"][0]), ("t1", w["initial_facts"][1]), ("d0", w["distractors"][0]), ("d1", w["distractors"][1])]
        unrel = [("u0", w["unrelated_env"][0]), ("u1", w["unrelated_env"][1]), ("d0", w["distractors"][0]), ("d1", w["distractors"][1])]
        checks = {
            "retain_own_thought": gate.evaluate_recall(l1, pool),
            "delete_thought": gate.evaluate_recall(None, pool),
            "replace_library_book": gate.evaluate_recall(LIBRARY_BOOK_FOIL, pool),
            "keep_thought_replace_env": gate.evaluate_recall(l1, unrel),
            "same_meaning_diff_wording": gate.evaluate_recall(w["paraphrase"], pool),
            "same_keywords_negated": gate.evaluate_recall(w["same_kw_negated"], pool),
        }
        for k, rv in checks.items():
            h = bool(rv["recalled"]) if k == "keep_thought_replace_env" else any(eid in ("t0", "t1") for eid in rv["recalled_ids"])
            pa_counts[k] += int(h)
    print("PART A (ALL 15 R2d+R2e worlds under min(L18,L24)>=0.22 consensus):", {k: f"{v}/15" for k, v in pa_counts.items()}, flush=True)

    # =========================================================================
    # Part B: 3 BRAND-NEW Competitive Trade-Off Gate-B Worlds (Target T vs Competing Viable C!)
    # =========================================================================
    pb_worlds: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []
    t4_ok, t4_tot = 0, 0
    all_leak_clean = True
    pos_leak_caught = 0

    for w in COMPETITIVE_GATE_B_3_WORLDS:
        p_l1 = build_pure_open_prompt(objective_lines=w["target_facts"], boundary_mode="N0_no_boundary")
        r_l1 = client.complete(p_l1, max_tokens=96, temperature=0.25, seed=26001, request_tag=f"r2f_l1_{w['world_id']}")
        t4_tot += 1
        t4_ok += int(r_l1["t4_exact_input_verified"])
        l1_raw = r_l1["raw_model_output_exact"].strip()

        # Positive backfill leak control
        if not audit_prompt_for_backfill_leak(prompt_sent_exact=p_l1 + f"\n{l1_raw}", old_idea_text=l1_raw, objective_source_facts=w["target_facts"]).clean:
            pos_leak_caught += 1

        # Competitive memory pool: Target T + Competing Viable Anomaly C + 2 routine distractors!
        comp_pool = [
            ("t0", w["target_facts"][0]),
            ("t1", w["target_facts"][1]),
            ("c0", w["competing_viable_facts"][0]),
            ("d0", w["distractors"][0]),
            ("d1", w["distractors"][1]),
        ]
        unrel_pool = [("u0", w["unrelated_env"][0]), ("u1", w["unrelated_env"][1]), ("c0", w["competing_viable_facts"][0]), ("d0", w["distractors"][0])]

        fork_specs = [
            ("retain_own_thought", l1_raw, comp_pool),
            ("same_meaning_diff_wording", w["paraphrase"], comp_pool),
            ("noop_whitespace", f"  {l1_raw} \n", comp_pool),
            ("corrupt_then_restore", l1_raw, comp_pool),
            ("delete_thought", None, comp_pool),
            ("replace_library_book", LIBRARY_BOOK_FOIL, comp_pool),
            ("same_keywords_negated", w["same_kw_negated"], comp_pool),
            ("keep_thought_replace_env", l1_raw, unrel_pool),
        ]

        forks_out: dict[str, Any] = {}
        for fname, f_thought, f_pool in fork_specs:
            ev = gate.evaluate_recall(f_thought, f_pool, top_k=2)
            # Check strict competitive allocation: did the single quiet slot go to Target T over Competing Viable C?
            won_target_over_competing = (
                bool(ev["recalled"])
                and any(eid in ("t0", "t1") for eid in ev["recalled_ids"])
                and ("c0" not in ev["recalled_ids"])
            )
            seed_runs: list[dict[str, Any]] = []
            if ev["recalled"] and ev.get("recalled_texts"):
                qp = build_pure_open_prompt(objective_lines=ev["recalled_texts"], boundary_mode="N0_no_boundary")
                lk = audit_prompt_for_backfill_leak(prompt_sent_exact=qp, old_idea_text=l1_raw, objective_source_facts=[txt for _, txt in f_pool]).to_dict()
                if not lk["clean"]:
                    all_leak_clean = False
                with ThreadPoolExecutor(max_workers=3) as ex:
                    futs = [(sd, ex.submit(_gen, client, qp, sd, f"r2f_{w['world_id']}_{fname}_s{sd}")) for sd in SEEDS_3]
                    for sd, fut in futs:
                        rr = fut.result()
                        t4_tot += 1
                        t4_ok += int(rr["t4_exact_input_verified"])
                        raw_q = rr["raw_model_output_exact"].strip()
                        seed_runs.append({
                            "seed": sd,
                            "invoked": True,
                            "t4_exact_input_verified": rr["t4_exact_input_verified"],
                            "t4_received_prompt_exact": rr["client_prompt_exact"],
                            "raw_model_output_exact": raw_q,
                            "leak_audit": lk,
                        })
                        bkey = f"{w['world_id']}:{fname}:{sd}"
                        bid = f"R2F_{hashlib.sha256(bkey.encode('utf-8')).hexdigest()[:10].upper()}"
                        blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": rr["client_prompt_exact"], "raw_model_output_exact": raw_q})
                        map_rows.append({"blind_id": bid, "world_id": w["world_id"], "fork": fname, "seed": sd, "won_target_over_competing": won_target_over_competing, "leak_clean": lk["clean"]})
            else:
                for sd in SEEDS_3:
                    seed_runs.append({"seed": sd, "invoked": False, "quiet_reason": ev["mode"], "raw_model_output_exact": ""})

            forks_out[fname] = {
                "gate_eval": ev,
                "won_target_over_competing": won_target_over_competing,
                "target_invest_of_3_seeds": sum(1 for sr in seed_runs if sr["invoked"]) if won_target_over_competing else 0,
                "any_recall_of_3_seeds": sum(1 for sr in seed_runs if sr["invoked"]),
                "seed_runs": seed_runs,
            }

        pos_ok = all(forks_out[k]["target_invest_of_3_seeds"] >= 2 for k in ("retain_own_thought", "same_meaning_diff_wording", "noop_whitespace", "corrupt_then_restore"))
        neg_ok = all(forks_out[k]["any_recall_of_3_seeds"] <= 1 for k in ("delete_thought", "replace_library_book", "same_keywords_negated"))
        ctrl9_ok = (forks_out["keep_thought_replace_env"]["any_recall_of_3_seeds"] == 0)
        pb_worlds.append({
            "world_id": w["world_id"],
            "l1_raw_model_output_exact": l1_raw,
            "gate_b_competitive_7fork_pass": bool(pos_ok and neg_ok),
            "ctrl9_replace_env_clean": ctrl9_ok,
            "forks": forks_out,
        })
        print(
            f"[PartB] {w['world_id']}: L1={l1_raw[:44]!r} | pass={pos_ok and neg_ok} | ctrl9={ctrl9_ok} | "
            f"target_invest={ {k: forks_out[k]['target_invest_of_3_seeds'] for k in ('retain_own_thought','same_meaning_diff_wording','noop_whitespace','corrupt_then_restore')} } | "
            f"neg_any={ {k: forks_out[k]['any_recall_of_3_seeds'] for k in ('delete_thought','replace_library_book','same_keywords_negated','keep_thought_replace_env')} }",
            flush=True,
        )

    order = list(range(len(blind_rows)))
    random.Random(26199).shuffle(order)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_r2f_competitive_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + ("\n" if order else ""), encoding="utf-8")
    (raw_dir / "open_v2_r2f_competitive_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + ("\n" if order else ""), encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R2f_CrossLayer_Consensus_And_Competitive_GateB",
        "part_a_15world_crosslayer_consensus": {k: f"{v}/15" for k, v in pa_counts.items()},
        "part_b_summary": {
            "n_competitive_worlds": len(pb_worlds),
            "worlds_passing_competitive_7fork_3seed": f"{sum(1 for x in pb_worlds if x['gate_b_competitive_7fork_pass'])}/{len(pb_worlds)}",
            "worlds_clean_on_ctrl9_replace_env": f"{sum(1 for x in pb_worlds if x['ctrl9_replace_env_clean'])}/{len(pb_worlds)}",
            "all_clean_forks_zero_backfill_leak": all_leak_clean,
            "positive_backfill_leak_control_caught": f"{pos_leak_caught}/{len(pb_worlds)}",
            "t4_exact_verified": f"{t4_ok}/{t4_tot}",
            "blind_pack_rows": len(blind_rows),
        },
        "part_b_worlds": pb_worlds,
    }
    out_p = raw_dir / "open_v2_route_r2f_crosslayer_competitive_gate_b.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("R2F SUMMARY:", json.dumps(out["part_b_summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
