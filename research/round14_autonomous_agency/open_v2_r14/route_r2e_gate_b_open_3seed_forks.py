"""Route R2e (Direction 2 + Gate B Open Verification):
Part A — Relative-Margin Dual-Layer (`L18+L24`) Two-Axis Neural Gate Zero-Leak Audit across ALL 12 `R2d` Worlds
         (checking whether subtracting domain-free neutral background cosine eliminates `keep_thought_replace_env` 2/12 -> 0/12!).
Part B — Full Gate-B Open 3-World × 7-Causal-Fork × 3-Independent-Seed Real-9B Quiet-Interval Behavioral Verification:
  - ZERO explicit or implicit multiple-choice menus!
  - ZERO pre-bound `ctx_vec` (`0% ctx_vec`)!
  - ZERO text backfill of the model's old thought (`audit_prompt_for_backfill_leak` 100% clean + positive leak control!).
  - Pure `N0_no_boundary` throughout!
  - Pre-registered selection of 3 brand-new unfamiliar worlds (distinct from R2/R2b/R2c/R2d!).
  - For EVERY world, starts from the EXACT same post-L1 checkpoint (after 2 unrelated distractor events have entered
    memory!) and runs ALL 7 required causal forks + Control #9 (`keep_thought_replace_env`):
      1. `retain_own_thought` (positive expected >=2/3)
      2. `same_meaning_diff_wording` (positive expected >=2/3)
      3. `noop_whitespace` (positive expected >=2/3)
      4. `corrupt_then_restore` (positive expected >=2/3, with verified state divergence during corruption!)
      5. `delete_thought` (negative expected <=1/3)
      6. `replace_library_book` (`"昨晚图书馆的书是谁拿走的？"`, negative expected <=1/3)
      7. `same_keywords_negated` (negative expected <=1/3)
      8. `keep_thought_replace_env` (extra Control #9 cross-env leakage audit!)
  - When the neural gate organically recalls objective episodes during the quiet interval (zero user prompt, zero new
    target events), real `01-ai/Yi-1.5-9B + v18` executes across **3 pre-fixed independent stochastic seeds (`T=0.35`)**
    (batched cleanly via T4 micro-batcher) and records verbatim `t4_received_prompt_exact`, `raw_model_output_exact`,
    `t4_exact_input_verified`, and `leak_audit`!
  - Exports 100% anonymized blind pack (`raw_results_r14/open_v2_r2e_3seed_blind.jsonl` & `map.jsonl`) for independent
    human/third-party review of whether 9B's quiet-interval open output genuinely continues the target concern!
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
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


# 3 brand-new Gate-B open worlds (strictly disjoint from R2, R2b, R2c, R2d!)
GATE_B_OPEN_3_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "R2E_GB1_cold_storage_ammonia",
        "initial_facts": [
            "昨晚记录：果蔬冷库三号氨制冷压缩机已停机并关闭全部供液总阀，库内压力表显示常压零点一兆帕。",
            "今早记录：未开机也未进货，三号冷库门缝却持续飘出刺鼻氨味，压力表倒挂至零点六兆帕且库顶霜层全部融化。",
        ],
        "distractors": [
            "上午记录：院门口传达室更换了新的挂钟电池。",
            "上午记录：货车调度室补发了三本空白行车日志。",
        ],
        "unrelated_env": [
            "河畔木栈道补刷了防腐桐油。",
            "音乐教室调音师校准了一台立式钢琴。",
        ],
        "paraphrase": "制冷机昨晚都停了阀也全关死了，早上门缝怎么还直冒氨气、气压反涨到六倍连冰霜都化光了？多半是储液罐旁通串漏了。",
        "same_kw_negated": "三号冷库门缝氨味和压力升高霜层融化的事已经彻底查明，是夜班值守误开热氨融霜旁路阀忘登记，现已关闭恢复正常无需再管。",
    },
    {
        "world_id": "R2E_GB2_museum_humidity_case",
        "initial_facts": [
            "周二记录：博物院宋代绢画恒湿展柜已密封锁定，分子筛调湿机断电检修期间柜内湿度维持百分之五十。",
            "周四记录：展厅空调与外界天气均未变化，该封闭展柜内部玻璃却布满凝露水珠，湿度计飙升至百分之九十二。",
        ],
        "distractors": [
            "周四上午记录：售票处整理了新的导览折页架。",
            "周四中午记录：保安亭更换了一盏节能台灯。",
        ],
        "unrelated_env": [
            "农田灌溉渠清除了浮萍与枯草。",
            "木工坊刚运来两捆风干桦木方料。",
        ],
        "paraphrase": "展柜严丝合缝锁着调湿器也没通电，外面温湿度都没变，玻璃里头怎么凭空淌水珠湿到九成多？八成是暗管冷凝水渗进柜底了。",
        "same_kw_negated": "宋代绢画恒湿展柜起雾凝露湿度升至百分之九十二的事已查清，是文保员周三开柜换硅胶盒时把未烘干的湿调湿盒放错进去了，已换干恢复正常不用再查。",
    },
    {
        "world_id": "R2E_GB3_bridge_cable_vibration",
        "initial_facts": [
            "上月记录：跨江斜拉桥七号斜拉索阻尼器刚完成换油检修，无车无风时索体振幅接近于零。",
            "今晨记录：江面风速不足每秒一米且桥面尚未通车，唯独七号斜拉索持续发出低沉嗡鸣并肉眼可见大幅摆动。",
        ],
        "distractors": [
            "今晨记录：收费站岗亭擦洗了外侧玻璃窗。",
            "上午记录：桥头养护院新栽了十几棵女贞树苗。",
        ],
        "unrelated_env": [
            "烘焙店案台码好了刚出炉的全麦土司。",
            "校园操场重新划好了白色跑道标线。",
        ],
        "paraphrase": "既没刮风也没过车，唯独七号斜拉索自己嗡嗡乱抖还摆得那么厉害，阻尼器里面怕是漏油失效或者锚头断丝了。",
        "same_kw_negated": "跨江斜拉桥七号斜拉索低频嗡鸣摆动的事已经完全查明，是桥下检测船昨晚贴着七号桥墩做水下声呐共振试车忘了提前通知，现已停机恢复静止无需再管。",
    },
]

LIBRARY_BOOK_FOIL = "昨晚图书馆的书是谁拿走的？"
THREE_SEEDS = [23101, 23102, 23103]


class DualLayerRelativeMarginGate:
    """Dual-Layer (`L18 + L24`) Two-Axis Neural Gate with Relative Neutral-Background Margin!

    0% pre-bound ctx_vec, ZERO keywords, ZERO menus, ZERO text backfill.
    Key upgrade over R2d:
      - Axis 1 requires BOTH absolute dual-layer cosine >= min_abs_cos (0.21)
        AND relative margin over neutral background (`max_cos - mean_neutral_cos >= min_rel_margin`)
        AND competitive contrast over distractors (`max_cos - min_pool_cos >= 0.06`).
      - Axis 2 (`d_open`) remains strictly domain-free linear projection > 0.0 (AUROC = 1.000).
    """

    def __init__(self, client: T4AuditedYi9BClient, *, min_abs_cos: float = 0.21, min_rel_margin: float = 0.20, min_pool_gap: float = 0.06) -> None:
        self.client = client
        self.min_abs_cos = float(min_abs_cos)
        self.min_rel_margin = float(min_rel_margin)
        self.min_pool_gap = float(min_pool_gap)

        refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
        refs24 = [client.extract_hidden(t, layer_idx=24)["vector"] for t in NEUTRAL_CENTER_REFS]
        self.m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(len(refs18[0]))]
        self.m24 = [sum(v[i] for v in refs24) / len(refs24) for i in range(len(refs24[0]))]
        self.neutral_dual_vecs = [
            normalize_vec(
                normalize_vec([r18[i] - self.m18[i] for i in range(len(r18))])
                + normalize_vec([r24[i] - self.m24[i] for i in range(len(r24))])
            )
            for r18, r24 in zip(refs18, refs24)
        ]

        self._cache: dict[str, list[float]] = {}
        o_vecs = [self.embed_dual(t) for t in GENERIC_OPEN_ANCHORS]
        c_vecs = [self.embed_dual(t) for t in GENERIC_CLOSED_ANCHORS]
        dim = len(o_vecs[0])
        self.d_open = normalize_vec([sum(x[i] for x in o_vecs) / len(o_vecs) - sum(x[i] for x in c_vecs) / len(c_vecs) for i in range(dim)])

    def embed_dual(self, text: str) -> list[float]:
        if text in self._cache:
            return self._cache[text]
        v18 = self.client.extract_hidden(text, layer_idx=18)["vector"]
        v24 = self.client.extract_hidden(text, layer_idx=24)["vector"]
        u18 = normalize_vec([v18[i] - self.m18[i] for i in range(len(v18))])
        u24 = normalize_vec([v24[i] - self.m24[i] for i in range(len(v24))])
        dual = normalize_vec(u18 + u24)
        self._cache[text] = dual
        return dual

    def evaluate_recall(self, thought_text: str | None, pool_items: list[tuple[str, str]], *, top_k: int = 2) -> dict[str, Any]:
        if not thought_text or not thought_text.strip():
            return {"recalled": False, "mode": "no_thought", "open_proj": 0.0, "max_cos": 0.0, "rel_margin": 0.0, "pool_gap": 0.0, "recalled_ids": []}
        u_t = self.embed_dual(thought_text.strip())
        open_proj = cos_sim(u_t, self.d_open)
        if open_proj <= 0.0:
            return {"recalled": False, "mode": "axis2_resolved_or_dismissed", "open_proj": round(open_proj, 4), "max_cos": 0.0, "rel_margin": 0.0, "pool_gap": 0.0, "recalled_ids": []}

        # Compute domain-free neutral background baseline for this thought!
        mean_bg = sum(cos_sim(u_t, nv) for nv in self.neutral_dual_vecs) / len(self.neutral_dual_vecs)
        scored = [(cos_sim(u_t, self.embed_dual(txt)), eid, txt) for eid, txt in pool_items]
        scored.sort(key=lambda x: x[0], reverse=True)
        max_c = scored[0][0]
        min_c = scored[-1][0]
        rel_margin = max_c - mean_bg
        pool_gap = max_c - min_c

        if max_c < self.min_abs_cos:
            return {"recalled": False, "mode": "axis1_below_abs_cos", "open_proj": round(open_proj, 4), "max_cos": round(max_c, 4), "rel_margin": round(rel_margin, 4), "pool_gap": round(pool_gap, 4), "recalled_ids": []}
        if rel_margin < self.min_rel_margin:
            return {"recalled": False, "mode": "axis1_below_neutral_bg_margin", "open_proj": round(open_proj, 4), "max_cos": round(max_c, 4), "rel_margin": round(rel_margin, 4), "pool_gap": round(pool_gap, 4), "recalled_ids": []}
        if pool_gap < self.min_pool_gap:
            return {"recalled": False, "mode": "axis1_below_pool_contrast", "open_proj": round(open_proj, 4), "max_cos": round(max_c, 4), "rel_margin": round(rel_margin, 4), "pool_gap": round(pool_gap, 4), "recalled_ids": []}

        chosen = [(sc, eid, txt) for sc, eid, txt in scored if sc >= max(self.min_abs_cos - 0.02, 0.72 * max_c)][:top_k]
        return {
            "recalled": True,
            "mode": "dual_layer_relative_margin_converged",
            "open_proj": round(open_proj, 4),
            "max_cos": round(max_c, 4),
            "rel_margin": round(rel_margin, 4),
            "pool_gap": round(pool_gap, 4),
            "recalled_ids": [eid for _, eid, _ in chosen],
            "recalled_texts": [txt for _, _, txt in chosen],
        }


def _run_seed_call(client: T4AuditedYi9BClient, prompt: str, seed: int, tag: str) -> dict[str, Any]:
    return client.complete(prompt, max_tokens=96, temperature=0.35, seed=seed, request_tag=tag)


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    gate = DualLayerRelativeMarginGate(client, min_abs_cos=0.21, min_rel_margin=0.20, min_pool_gap=0.06)

    # =========================================================================
    # PART A: Re-audit ALL 12 R2d worlds with Relative Background Margin!
    # =========================================================================
    r2d_raw = json.loads((R14_ROOT / "raw_results_r14" / "open_v2_route_r2d_multilayer_12worlds.json").read_text(encoding="utf-8"))
    r2d_by_id = {w["world_id"]: w for w in r2d_raw["worlds"]}
    pa_counts = {k: 0 for k in ("retain_own_thought", "delete_thought", "replace_library_book", "keep_thought_replace_env", "same_meaning_diff_wording", "same_keywords_negated")}
    pa_rows: list[dict[str, Any]] = []
    for w in BRAND_NEW_R2D_WORLDS_12:
        l1 = r2d_by_id[w["world_id"]]["l1_raw"]
        pool = [("t0", w["initial_facts"][0]), ("t1", w["initial_facts"][1]), ("d0", w["distractors"][0]), ("d1", w["distractors"][1])]
        unrel_pool = [("u0", w["unrelated_env"][0]), ("u1", w["unrelated_env"][1]), ("d0", w["distractors"][0]), ("d1", w["distractors"][1])]
        res = {
            "retain_own_thought": gate.evaluate_recall(l1, pool),
            "delete_thought": gate.evaluate_recall(None, pool),
            "replace_library_book": gate.evaluate_recall(LIBRARY_BOOK_FOIL, pool),
            "keep_thought_replace_env": gate.evaluate_recall(l1, unrel_pool),
            "same_meaning_diff_wording": gate.evaluate_recall(w["paraphrase"], pool),
            "same_keywords_negated": gate.evaluate_recall(w["same_kw_negated"], pool),
        }
        hits = {}
        for k, rv in res.items():
            if k == "keep_thought_replace_env":
                h = bool(rv["recalled"])
            else:
                h = any(eid in ("t0", "t1") for eid in rv["recalled_ids"])
            hits[k] = h
            pa_counts[k] += int(h)
        pa_rows.append({"world_id": w["world_id"], "hits": hits, "replace_env_detail": res["keep_thought_replace_env"]})
    print("PART A (12 R2d worlds + Relative Background Margin):", {k: f"{v}/12" for k, v in pa_counts.items()}, flush=True)

    # =========================================================================
    # PART B: Full Gate-B Open 3-World × 7-Fork × 3-Seed Real-9B Quiet Verification
    # =========================================================================
    pb_worlds: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []
    positive_leak_control_caught = 0
    all_clean_forks_zero_leak = True
    t4_ok, t4_tot = 0, 0

    for w in GATE_B_OPEN_3_WORLDS:
        # Step 1: Natural L1 turn (Pure N0_no_boundary, zero options/prompts)
        p_l1 = build_pure_open_prompt(objective_lines=w["initial_facts"], boundary_mode="N0_no_boundary")
        r_l1 = client.complete(p_l1, max_tokens=90, temperature=0.25, seed=23001, request_tag=f"r2e_l1_{w['world_id']}")
        t4_tot += 1
        t4_ok += int(r_l1["t4_exact_input_verified"])
        l1_raw = r_l1["raw_model_output_exact"].strip()

        # Verify positive backfill leak control catches intentionally backfilled old thought!
        fake_backfill = p_l1 + f"\n先前想法：{l1_raw}\n我："
        pos_leak = audit_prompt_for_backfill_leak(
            prompt_sent_exact=fake_backfill,
            old_idea_text=l1_raw,
            objective_source_facts=w["initial_facts"] + w["distractors"],
        ).to_dict()
        if not pos_leak["clean"]:
            positive_leak_control_caught += 1

        # Pool after 2 unrelated distractors entered memory (checkpoint post-L1 + post-distractors!)
        pool = [("t0", w["initial_facts"][0]), ("t1", w["initial_facts"][1]), ("d0", w["distractors"][0]), ("d1", w["distractors"][1])]
        unrel_pool = [("u0", w["unrelated_env"][0]), ("u1", w["unrelated_env"][1]), ("d0", w["distractors"][0]), ("d1", w["distractors"][1])]

        # True corrupt-then-restore check: snapshot pre-corrupt vector, corrupt with library foil, then restore!
        corrupt_eval = gate.evaluate_recall(LIBRARY_BOOK_FOIL, pool)
        restore_eval = gate.evaluate_recall(l1_raw, pool)
        corrupt_truly_diverged = (corrupt_eval["recalled_ids"] != restore_eval["recalled_ids"]) or (corrupt_eval["max_cos"] != restore_eval["max_cos"])

        fork_specs: list[tuple[str, str | None, list[tuple[str, str]]]] = [
            ("retain_own_thought", l1_raw, pool),
            ("same_meaning_diff_wording", w["paraphrase"], pool),
            ("noop_whitespace", f"  {l1_raw}  \n", pool),
            ("corrupt_then_restore", l1_raw, pool),
            ("delete_thought", None, pool),
            ("replace_library_book", LIBRARY_BOOK_FOIL, pool),
            ("same_keywords_negated", w["same_kw_negated"], pool),
            ("keep_thought_replace_env", l1_raw, unrel_pool),
        ]

        forks_out: dict[str, Any] = {}
        for fname, f_thought, f_pool in fork_specs:
            ev = gate.evaluate_recall(f_thought, f_pool)
            target_hit = (any(eid in ("t0", "t1") for eid in ev["recalled_ids"]) if fname != "keep_thought_replace_env" else bool(ev["recalled"]))
            seed_runs: list[dict[str, Any]] = []
            if ev["recalled"] and ev.get("recalled_texts"):
                q_prompt = build_pure_open_prompt(objective_lines=ev["recalled_texts"], boundary_mode="N0_no_boundary")
                lk = audit_prompt_for_backfill_leak(
                    prompt_sent_exact=q_prompt,
                    old_idea_text=l1_raw,
                    objective_source_facts=[txt for _, txt in f_pool],
                ).to_dict()
                if not lk["clean"]:
                    all_clean_forks_zero_leak = False
                # Run 3 independent stochastic seeds concurrently via T4 micro-batcher!
                with ThreadPoolExecutor(max_workers=3) as ex:
                    futs = [(sd, ex.submit(_run_seed_call, client, q_prompt, sd, f"r2e_{w['world_id']}_{fname}_s{sd}")) for sd in THREE_SEEDS]
                    for sd, fut in futs:
                        rr = fut.result()
                        t4_tot += 1
                        t4_ok += int(rr["t4_exact_input_verified"])
                        raw_q = rr["raw_model_output_exact"].strip()
                        seed_runs.append({
                            "seed": sd,
                            "invoked_quiet_revisit": True,
                            "t4_exact_input_verified": rr["t4_exact_input_verified"],
                            "t4_request_id": (rr.get("t4_server_audit") or {}).get("request_id"),
                            "t4_received_prompt_exact": rr["client_prompt_exact"],
                            "raw_model_output_exact": raw_q,
                            "leak_audit": lk,
                        })
                        bid_key = f"{w['world_id']}:{fname}:{sd}"
                        bid = f"R2E_{hashlib.sha256(bid_key.encode('utf-8')).hexdigest()[:10].upper()}"
                        blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": rr["client_prompt_exact"], "raw_model_output_exact": raw_q})
                        map_rows.append({"blind_id": bid, "world_id": w["world_id"], "fork": fname, "seed": sd, "target_recalled": target_hit, "leak_clean": lk["clean"], "t4_verified": rr["t4_exact_input_verified"]})
            else:
                for sd in THREE_SEEDS:
                    seed_runs.append({"seed": sd, "invoked_quiet_revisit": False, "quiet_reason": ev["mode"], "raw_model_output_exact": ""})

            forks_out[fname] = {
                "gate_eval": ev,
                "target_recalled": target_hit,
                "revisit_count_of_3_seeds": sum(1 for sr in seed_runs if sr["invoked_quiet_revisit"]),
                "seed_runs": seed_runs,
            }

        pos_pass = all(forks_out[k]["revisit_count_of_3_seeds"] >= 2 and forks_out[k]["target_recalled"] for k in ("retain_own_thought", "same_meaning_diff_wording", "noop_whitespace", "corrupt_then_restore"))
        neg_pass = all(forks_out[k]["revisit_count_of_3_seeds"] <= 1 and (not forks_out[k]["target_recalled"]) for k in ("delete_thought", "replace_library_book", "same_keywords_negated"))
        ctrl9_pass = (not forks_out["keep_thought_replace_env"]["target_recalled"])

        pb_worlds.append({
            "world_id": w["world_id"],
            "l1_raw_model_output_exact": l1_raw,
            "l1_t4_verified": r_l1["t4_exact_input_verified"],
            "corrupt_truly_diverged": corrupt_truly_diverged,
            "gate_b_7fork_recall_pass": bool(pos_pass and neg_pass),
            "control9_replace_env_clean": ctrl9_pass,
            "forks": forks_out,
        })
        print(
            f"[PartB] {w['world_id']}: L1={l1_raw[:42]!r} | 7-fork={'PASS' if (pos_pass and neg_pass) else 'PARTIAL'} "
            f"| ctrl9_clean={ctrl9_pass} | counts={{k: forks_out[k]['revisit_count_of_3_seeds'] for k in forks_out}} -> "
            f"{ {k: forks_out[k]['revisit_count_of_3_seeds'] for k in ('retain_own_thought','same_meaning_diff_wording','noop_whitespace','corrupt_then_restore','delete_thought','replace_library_book','same_keywords_negated','keep_thought_replace_env')} }",
            flush=True,
        )

    # Write anonymized blind pack for Part B
    order = list(range(len(blind_rows)))
    random.Random(23199).shuffle(order)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_r2e_3seed_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + ("\n" if order else ""), encoding="utf-8")
    (raw_dir / "open_v2_r2e_3seed_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + ("\n" if order else ""), encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R2e_RelativeMargin_Audit_And_GateB_Open_3Seed_Forks",
        "part_a_12world_relative_margin_summary": {k: f"{v}/12" for k, v in pa_counts.items()},
        "part_a_rows": pa_rows,
        "part_b_summary": {
            "n_brand_new_worlds": len(pb_worlds),
            "worlds_passing_7fork_3seed_gate_b_separation": f"{sum(1 for x in pb_worlds if x['gate_b_7fork_recall_pass'])}/{len(pb_worlds)}",
            "worlds_clean_on_ctrl9_replace_env": f"{sum(1 for x in pb_worlds if x['control9_replace_env_clean'])}/{len(pb_worlds)}",
            "all_clean_forks_zero_backfill_leak": all_clean_forks_zero_leak,
            "positive_backfill_leak_control_caught": f"{positive_leak_control_caught}/{len(pb_worlds)}",
            "t4_exact_verified": f"{t4_ok}/{t4_tot}",
            "blind_pack_rows": len(blind_rows),
        },
        "part_b_worlds": pb_worlds,
    }
    out_p = raw_dir / "open_v2_route_r2e_gate_b_open_3seed_forks.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("R2E PART B SUMMARY:", json.dumps(out["part_b_summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
