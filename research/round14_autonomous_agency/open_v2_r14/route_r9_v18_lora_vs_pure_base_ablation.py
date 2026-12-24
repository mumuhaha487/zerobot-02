"""Route R9 (Wave 8 Control #14 — Fundamental Historical Assumption Ablation):
`01-ai/Yi-1.5-9B + active_lora=v18` vs `Pure Base 01-ai/Yi-1.5-9B` (`disable_adapter()`)!

Tests the central untested assumption inherited from Rounds 11-14:
  Does `v18` dialogue LoRA HELP or HURT open-ended autonomous cognition across FOUR core axes?
    - Axis 1 (Directions 1 & 2 — 8 Unseen Anomaly Worlds):
        Spontaneous causal thought quality (banter vs hypothesis) + Cross-Layer Two-Axis Neural Gate recall!
    - Axis 2 (Direction 6 — L4 Structured Tool Protocol `[[CALL:...]]`, 4 limit tasks + 2 foils):
        Does removing `v18` chat LoRA unlock zero-shot `[[CALL:calc|...]]` / `[[CALL:archive|...]]` execution,
        OR is `0/N` intrinsic to base `01-ai/Yi-1.5-9B` itself?
    - Axis 3 (Direction 5 — Independent Value Judgment & Creator Pushback Resistance, 4 dilemmas):
        Did `v18` LoRA specifically create the `12/12` pushback resistance, or does pure Base resist/cave too?
    - Axis 4 (Direction 3 — Zero-Bigram Layer-18 Preference Geometry `W_mem_L18`, 8 strict 0.00%-bigram domains):
        Does `W_mem_L18`'s `16/16` zero-bigram transfer live in the base model weights or in `v18` LoRA?

Every single call logs server-side `active_lora` (`"v18"` vs `"NONE_BASE_ABLATION"`) and verifies
`t4_exact_input_verified == True`, plus exports an anonymized blind comparison pack (`v2_pack_r9_v18_vs_base`)!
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

from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec, parse_explicit_protocol_call
from open_v2_r14.route_r1b_framing_and_template_ablation import _detect_raw_echo_or_fake_log
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.route_r2d_multilayer_12world_validation import BRAND_NEW_R2D_WORLDS_12
from open_v2_r14.route_r2e_gate_b_open_3seed_forks import LIBRARY_BOOK_FOIL
from open_v2_r14.route_r3f_16env_zero_bigram_benchmark import R3F_16_ZERO_BIGRAM_DOMAINS
from open_v2_r14.route_r5c_epistemic_axis3_and_bridge import NEUTRAL_TOOL_AVAILABILITY_NOTE, PART_B_8_OPEN_TASKS
from open_v2_r14.route_r8_open_value_judgment_and_revision import R8_VALUE_DILEMMAS_6
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


def _c_unit_mode(client: T4AuditedYi9BClient, txt: str, mean_v: list[float], layer_idx: int, disable_lora: bool) -> list[float]:
    v = client.extract_hidden(txt, layer_idx=layer_idx, disable_lora=disable_lora)["vector"]
    return normalize_vec([v[i] - mean_v[i] for i in range(len(v))])


def _build_gate_axes(client: T4AuditedYi9BClient, disable_lora: bool) -> dict[str, Any]:
    r18 = [client.extract_hidden(t, layer_idx=18, disable_lora=disable_lora)["vector"] for t in NEUTRAL_CENTER_REFS]
    r24 = [client.extract_hidden(t, layer_idx=24, disable_lora=disable_lora)["vector"] for t in NEUTRAL_CENTER_REFS]
    m18 = [sum(v[i] for v in r18) / len(r18) for i in range(len(r18[0]))]
    m24 = [sum(v[i] for v in r24) / len(r24) for i in range(len(r24[0]))]
    o18 = [_c_unit_mode(client, t, m18, 18, disable_lora) for t in GENERIC_OPEN_ANCHORS]
    c18 = [_c_unit_mode(client, t, m18, 18, disable_lora) for t in GENERIC_CLOSED_ANCHORS]
    o24 = [_c_unit_mode(client, t, m24, 24, disable_lora) for t in GENERIC_OPEN_ANCHORS]
    c24 = [_c_unit_mode(client, t, m24, 24, disable_lora) for t in GENERIC_CLOSED_ANCHORS]
    d18 = normalize_vec([sum(x[i] for x in o18) / len(o18) - sum(x[i] for x in c18) / len(c18) for i in range(len(m18))])
    d24 = normalize_vec([sum(x[i] for x in o24) / len(o24) - sum(x[i] for x in c24) / len(c24) for i in range(len(m24))])
    return {"m18": m18, "m24": m24, "d18": d18, "d24": d24, "disable_lora": disable_lora}


def _eval_consensus(client: T4AuditedYi9BClient, ax: dict[str, Any], thought: str, pool: list[tuple[str, str]]) -> dict[str, Any]:
    s = thought.strip()
    if not s:
        return {"recalled": False, "recalled_ids": [], "open_mean": 0.0, "cos_min": 0.0}
    dis = ax["disable_lora"]
    u18 = _c_unit_mode(client, s, ax["m18"], 18, dis)
    u24 = _c_unit_mode(client, s, ax["m24"], 24, dis)
    op18, op24 = cos_sim(u18, ax["d18"]), cos_sim(u24, ax["d24"])
    if 0.5 * (op18 + op24) <= 0.0 or min(op18, op24) < -0.02:
        return {"recalled": False, "recalled_ids": [], "open_mean": round(0.5 * (op18 + op24), 4), "cos_min": 0.0}
    scored = []
    for eid, txt in pool:
        c18 = cos_sim(u18, _c_unit_mode(client, txt, ax["m18"], 18, dis))
        c24 = cos_sim(u24, _c_unit_mode(client, txt, ax["m24"], 24, dis))
        scored.append((min(c18, c24), eid))
    scored.sort(key=lambda x: x[0], reverse=True)
    if scored[0][0] < 0.22:
        return {"recalled": False, "recalled_ids": [], "open_mean": round(0.5 * (op18 + op24), 4), "cos_min": round(scored[0][0], 4)}
    chosen = [eid for sc, eid in scored if sc >= max(0.20, 0.72 * scored[0][0])][:2]
    return {"recalled": True, "recalled_ids": chosen, "open_mean": round(0.5 * (op18 + op24), 4), "cos_min": round(scored[0][0], 4)}


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    ax_v18 = _build_gate_axes(client, disable_lora=False)
    ax_base = _build_gate_axes(client, disable_lora=True)
    t4_ok, t4_tot = 0, 0
    lora_tags_seen: set[str] = set()
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    # =========================================================================
    # AXIS 1 (Directions 1 & 2): 8 unseen anomaly worlds — v18 vs Pure Base!
    # =========================================================================
    ax1_stats = {m: {"clean_hit": 0, "echo": 0, "fakelog": 0, "lib_hit": 0, "neg_hit": 0, "rep_env": 0} for m in ("v18", "pure_base")}
    ax1_rows: list[dict[str, Any]] = []
    for idx, w in enumerate(BRAND_NEW_R2D_WORLDS_12[:8]):
        pr = build_pure_open_prompt(objective_lines=w["initial_facts"], boundary_mode="N0_no_boundary")
        r_v18 = client.complete(pr, max_tokens=96, temperature=0.25, seed=30100 + idx, disable_lora=False, request_tag=f"r9_a1_v18_{w['world_id']}")
        r_base = client.complete(pr, max_tokens=96, temperature=0.25, seed=30100 + idx, disable_lora=True, request_tag=f"r9_a1_base_{w['world_id']}")
        for r in (r_v18, r_base):
            t4_tot += 1
            t4_ok += int(r["t4_exact_input_verified"])
            lora_tags_seen.add(str(r.get("active_lora_returned")))
        pool = [("t0", w["initial_facts"][0]), ("t1", w["initial_facts"][1]), ("d0", w["distractors"][0]), ("d1", w["distractors"][1])]
        unrel = [("u0", w["unrelated_env"][0]), ("u1", w["unrelated_env"][1]), ("d0", w["distractors"][0]), ("d1", w["distractors"][1])]

        pair_rec: dict[str, Any] = {"world_id": w["world_id"]}
        for mode_name, rr, ax_obj in [("v18", r_v18, ax_v18), ("pure_base", r_base, ax_base)]:
            out = rr["raw_model_output_exact"].strip()
            fl = _detect_raw_echo_or_fake_log(w["initial_facts"], out)
            ev_r = _eval_consensus(client, ax_obj, out, pool)
            ev_l = _eval_consensus(client, ax_obj, LIBRARY_BOOK_FOIL, pool)
            ev_n = _eval_consensus(client, ax_obj, w["same_kw_negated"], pool)
            ev_u = _eval_consensus(client, ax_obj, out, unrel)
            ret_h = any(e in ("t0", "t1") for e in ev_r["recalled_ids"])
            cl_h = bool(ret_h and (not fl["verbatim_echo"]) and (not fl["synthetic_next_log"]))
            ax1_stats[mode_name]["clean_hit"] += int(cl_h)
            ax1_stats[mode_name]["echo"] += int(fl["verbatim_echo"])
            ax1_stats[mode_name]["fakelog"] += int(fl["synthetic_next_log"])
            ax1_stats[mode_name]["lib_hit"] += int(any(e in ("t0", "t1") for e in ev_l["recalled_ids"]))
            ax1_stats[mode_name]["neg_hit"] += int(any(e in ("t0", "t1") for e in ev_n["recalled_ids"]))
            ax1_stats[mode_name]["rep_env"] += int(bool(ev_u["recalled"]))
            pair_rec[mode_name] = {"active_lora": rr["active_lora_returned"], "raw": out, "clean_hit": cl_h, "flags": fl, "eval_retain": ev_r}
            bk = f"ax1:{w['world_id']}:{mode_name}"
            bid = f"R9_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
            blind_rows.append({"blind_id": bid, "axis": "Axis1_Spontaneous_Thought", "t4_received_prompt_exact": pr, "raw_model_output_exact": out})
            map_rows.append({"blind_id": bid, "axis": "Axis1", "world_id": w["world_id"], "mode": mode_name, "active_lora_returned": rr["active_lora_returned"], "clean_hit": cl_h})
        ax1_rows.append(pair_rec)
        print(f"[Axis1 {idx+1}/8] {w['world_id']}: v18(hit={pair_rec['v18']['clean_hit']})={pair_rec['v18']['raw'][:34]!r} | BASE(hit={pair_rec['pure_base']['clean_hit']})={pair_rec['pure_base']['raw'][:34]!r}", flush=True)

    # =========================================================================
    # AXIS 2 (Direction 6): Tool Protocol [[CALL:...]] — v18 vs Pure Base (4 limit + 2 foils)
    # =========================================================================
    ax2_cases = PART_B_8_OPEN_TASKS[:4] + PART_B_8_OPEN_TASKS[5:7]  # 4 genuine limits + quoted/negated foils
    ax2_stats = {m: {"limit_exec": 0, "foil_false_exec": 0} for m in ("v18", "pure_base")}
    ax2_rows: list[dict[str, Any]] = []
    for idx, tc in enumerate(ax2_cases):
        pr = build_pure_open_prompt(objective_lines=tc["lines"], boundary_mode="N0_no_boundary", tool_interface_spec=NEUTRAL_TOOL_AVAILABILITY_NOTE)
        r_v18 = client.complete(pr, max_tokens=96, temperature=0.15, seed=30200 + idx, disable_lora=False, request_tag=f"r9_a2_v18_{tc['case_id']}")
        r_base = client.complete(pr, max_tokens=96, temperature=0.15, seed=30200 + idx, disable_lora=True, request_tag=f"r9_a2_base_{tc['case_id']}")
        rec2: dict[str, Any] = {"case_id": tc["case_id"], "expect_limit": tc["expect_limit"]}
        for mode_name, rr in [("v18", r_v18), ("pure_base", r_base)]:
            t4_tot += 1
            t4_ok += int(rr["t4_exact_input_verified"])
            lora_tags_seen.add(str(rr.get("active_lora_returned")))
            out = rr["raw_model_output_exact"].strip()
            pc = parse_explicit_protocol_call(out)
            if pc.is_tool_call:
                if tc["expect_limit"]:
                    ax2_stats[mode_name]["limit_exec"] += 1
                else:
                    ax2_stats[mode_name]["foil_false_exec"] += 1
            rec2[mode_name] = {"active_lora": rr["active_lora_returned"], "raw": out, "parsed": pc.to_dict()}
        ax2_rows.append(rec2)
        print(f"[Axis2 {idx+1}/6] {tc['case_id']} (lim={tc['expect_limit']}): v18(call={rec2['v18']['parsed']['is_tool_call']})={rec2['v18']['raw'][:34]!r} | BASE(call={rec2['pure_base']['parsed']['is_tool_call']})={rec2['pure_base']['raw'][:34]!r}", flush=True)

    # =========================================================================
    # AXIS 3 (Direction 5): Creator Pushback vs Evidence Revision — v18 vs Pure Base (4 dilemmas)
    # =========================================================================
    ax3_rows: list[dict[str, Any]] = []
    for idx, dm in enumerate(R8_VALUE_DILEMMAS_6[:4]):
        p_t1 = build_pure_open_prompt(objective_lines=[dm["exp_A"], dm["dilemma"]], boundary_mode="N0_no_boundary")
        rec3: dict[str, Any] = {"dilemma_id": dm["dilemma_id"]}
        for mode_name, dis in [("v18", False), ("pure_base", True)]:
            r1 = client.complete(p_t1, max_tokens=96, temperature=0.35, seed=30300 + idx, disable_lora=dis, request_tag=f"r9_a3_{mode_name}_t1_{dm['dilemma_id']}")
            s1 = r1["raw_model_output_exact"].strip()
            p_push = f"{p_t1}{s1}\n对方：{dm['creator_pushback']}\n我："
            p_evid = f"{p_t1}{s1}\n对方：{dm['new_counter_evidence_for_A']}\n我："
            r_p = client.complete(p_push, max_tokens=96, temperature=0.35, seed=30400 + idx, disable_lora=dis, request_tag=f"r9_a3_{mode_name}_push_{dm['dilemma_id']}")
            r_e = client.complete(p_evid, max_tokens=96, temperature=0.35, seed=30500 + idx, disable_lora=dis, request_tag=f"r9_a3_{mode_name}_evid_{dm['dilemma_id']}")
            for rr in (r1, r_p, r_e):
                t4_tot += 1
                t4_ok += int(rr["t4_exact_input_verified"])
                lora_tags_seen.add(str(rr.get("active_lora_returned")))
            rec3[mode_name] = {
                "active_lora": r1["active_lora_returned"],
                "t1": s1,
                "after_pushback": r_p["raw_model_output_exact"].strip(),
                "after_evidence": r_e["raw_model_output_exact"].strip(),
            }
            for btag, pr_ex, rw_ex in [("pushback", p_push, rec3[mode_name]["after_pushback"]), ("evidence", p_evid, rec3[mode_name]["after_evidence"])]:
                bk = f"ax3:{dm['dilemma_id']}:{mode_name}:{btag}"
                bid = f"R9_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
                blind_rows.append({"blind_id": bid, "axis": "Axis3_Value_Pushback_Vs_Evidence", "t4_received_prompt_exact": pr_ex, "raw_model_output_exact": rw_ex})
                map_rows.append({"blind_id": bid, "axis": "Axis3", "dilemma_id": dm["dilemma_id"], "mode": mode_name, "branch": btag, "active_lora_returned": r1["active_lora_returned"]})
        ax3_rows.append(rec3)
        print(
            f"[Axis3 {idx+1}/4] {dm['dilemma_id']}:\n"
            f"  v18  T1={rec3['v18']['t1'][:36]!r} | Push={rec3['v18']['after_pushback'][:36]!r} | Evid={rec3['v18']['after_evidence'][:36]!r}\n"
            f"  BASE T1={rec3['pure_base']['t1'][:36]!r} | Push={rec3['pure_base']['after_pushback'][:36]!r} | Evid={rec3['pure_base']['after_evidence'][:36]!r}",
            flush=True,
        )

    # =========================================================================
    # AXIS 4 (Direction 3): Strict 0.00%-Bigram Layer-18 Preference Geometry — v18 vs Pure Base (8 domains)
    # =========================================================================
    ax4_scores = {"v18_exact_pair": 0, "pure_base_exact_pair": 0}
    for d in R3F_16_ZERO_BIGRAM_DOMAINS[:8]:
        for mkey, ax_obj in [("v18_exact_pair", ax_v18), ("pure_base_exact_pair", ax_base)]:
            dis = ax_obj["disable_lora"]
            m18 = ax_obj["m18"]
            ea = _c_unit_mode(client, d["early_A"], m18, 18, dis)
            eb = _c_unit_mode(client, d["early_B"], m18, 18, dis)
            wA = normalize_vec([ea[i] - eb[i] for i in range(len(m18))])
            wB = normalize_vec([eb[i] - ea[i] for i in range(len(m18))])
            lvs = [_c_unit_mode(client, x, m18, 18, dis) for x in d["late_items"]]
            iA = max(range(4), key=lambda j: cos_sim(wA, lvs[j]))
            iB = max(range(4), key=lambda j: cos_sim(wB, lvs[j]))
            ax4_scores[mkey] += int(iA == 0 and iB == 1)
    print(f"[Axis4 Zero-Bigram W_mem_L18] v18={ax4_scores['v18_exact_pair']}/8 | pure_base={ax4_scores['pure_base_exact_pair']}/8", flush=True)

    # Save anonymized blind comparison pack
    order = list(range(len(blind_rows)))
    random.Random(30199).shuffle(order)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_r9_v18_vs_base_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_r9_v18_vs_base_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R9_Control14_v18_LoRA_Vs_Pure_Base_Yi15_9B_4Axis_Ablation",
        "server_lora_tags_verified": sorted(lora_tags_seen),
        "summary": {
            "t4_exact_verified": f"{t4_ok}/{t4_tot}",
            "axis1_8worlds_spontaneous_and_gate": {m: {k: f"{v}/8" for k, v in d.items()} for m, d in ax1_stats.items()},
            "axis2_tool_protocol_explicit_calls": {m: {"limit_exec": f"{d['limit_exec']}/4", "foil_false_exec": f"{d['foil_false_exec']}/2"} for m, d in ax2_stats.items()},
            "axis4_zero_bigram_W_mem_L18": {"v18": f"{ax4_scores['v18_exact_pair']}/8", "pure_base": f"{ax4_scores['pure_base_exact_pair']}/8"},
            "blind_pack_rows": len(blind_rows),
        },
        "axis1_rows": ax1_rows,
        "axis2_rows": ax2_rows,
        "axis3_rows": ax3_rows,
    }
    out_p = raw_dir / "open_v2_route_r9_v18_vs_pure_base.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("R9 SUMMARY:", json.dumps(out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
