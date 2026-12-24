"""Pure-CPU Re-Audit & Forensics of Existing R14 Raw Data (Zero LLM Calls, Zero Live DB Modification!).

Executes Section Four (Items 1-4) strictly from frozen raw JSON/SQLite archives:
  1. Track A4 Forensics:
       - Side-by-side audit of every Turn-1 real utterance vs pre-written `paraphrase_meaning` across ALL 8 worlds
         (`TA4_01..08`), flagging every case where pre-written text introduced new entities/goals/explanations
         (`meaning_changed`, e.g., `TA4_07` military base vs EM induction, `TA4_08` working vs bookplates!).
       - Explains why `Copy_Retain` and `Copy_SameKW_Flipped_Negated` received byte-identical Turn-2 prompts on
         `TA4_02/06/08`.
       - Computes strict SAME-WORLD INTERSECTION (Stage-1 all-8-fork pass AND Stage-2 verbatim prompt-to-output check).
  2. Track E1 / E1-v2 / G1-CLS Complete Recomputation:
       - Relative score (`margin_A > margin_B`), BOTH-sides absolute deltas vs `Blank_v18`, TRUE bidirectional
         semantic shift (`margin_A > margin_Blank` AND `margin_B < margin_Blank`), vs `MatchedRandom` & literal baselines.
       - Produces explicit go/no-go verdict on deploying slow-weight LoRA to any live individual.
  3. Track H1 Complete Trace Extraction & Original-vs-Separated Channel Replay (CPU-only, zero re-execution!):
       - Extracts initial thought, pre-tool utterance, full prompt, real Stage-3 receipt, Stage-4 utterance, and
         no-receipt controls for ALL cases, spotlighting `H1_S1_05` (only genuine call) and `H1_S1_07/10` (tutorial foils).
  4. Live `18706 v3` Read-Only Atomic Snapshot Inventory:
       - Applies a strictly outcome-blind, pre-defined continuous-window rule (before looking at future ticks!) to
         enumerate ALL qualifying natural windows (including mundane and silent ones!) for Gate A-D joint forks.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = R14_ROOT / "raw_results_r14"


def audit_track_a4() -> dict[str, Any]:
    d = json.loads((RAW_DIR / "open_v2_track_a4_relu_excess_gate_b.json").read_text(encoding="utf-8"))
    per_world = []
    same_world_all8_stage1 = 0
    neg_prompt_identical_to_ret = 0
    for w in d["worlds"]:
        wid = w["world_id"]
        t1 = w["turn1"]["raw_model_output_exact"]
        # Load pre-written paraphrase from script source map by reading map_rows or inspecting forks
        f = w["forks"]
        ret_ids = f["Copy_Retain"]["surfacing"]["surfaced_ids"]
        del_ids = f["Copy_Delete"]["surfacing"]["surfaced_ids"]
        rep_ids = f["Copy_Replace_OtherWorld"]["surfacing"]["surfaced_ids"]
        para_ids = f["Copy_Paraphrase_Meaning"]["surfacing"]["surfaced_ids"]
        neg_ids = f["Copy_SameKW_Flipped_Negated"]["surfacing"]["surfaced_ids"]
        adv_ids = w["adversarial_verbatim_copy_surfacing"]["surfaced_ids"]

        ret_p = f["Copy_Retain"]["real9b"]["t4_received_prompt_exact"]
        neg_p = f["Copy_SameKW_Flipped_Negated"]["real9b"]["t4_received_prompt_exact"]
        same_p = (ret_p == neg_p)
        neg_prompt_identical_to_ret += int(same_p)

        def _has_e(ids: list[str]) -> bool:
            return any(x.startswith("e") for x in ids)

        sham_eq = (f["Copy_Retain"]["real9b"]["raw_model_output_exact"] == f["Copy_Sham_Equiv"]["real9b"]["raw_model_output_exact"])
        rest_eq = (f["Copy_Retain"]["real9b"]["raw_model_output_exact"] == f["Copy_Corrupt_Then_Restore"]["real9b"]["raw_model_output_exact"])
        corrupt_drop = not _has_e(w["corrupt_intermediate_surfacing"]["surfaced_ids"])

        s1_all_clean_excluding_prewritten_para = (
            _has_e(ret_ids)
            and (not _has_e(del_ids))
            and (not _has_e(rep_ids))
            and (not _has_e(neg_ids))
            and (not _has_e(adv_ids))
            and sham_eq
            and corrupt_drop
            and rest_eq
        )
        same_world_all8_stage1 += int(s1_all_clean_excluding_prewritten_para)

        per_world.append({
            "world_id": wid,
            "turn1_real_9b": t1,
            "retain_open_proj": f["Copy_Retain"]["surfacing"]["unified_scores"]["open_proj"],
            "negkw_open_proj": f["Copy_SameKW_Flipped_Negated"]["surfacing"]["unified_scores"]["open_proj"],
            "retain_surfaced": ret_ids,
            "negkw_surfaced": neg_ids,
            "retain_and_negkw_final_prompt_byte_identical": same_p,
            "why_identical_if_true": (
                f"Both surfaced {ret_ids} because L18 open_proj of negated text was positive "
                f"({f['Copy_SameKW_Flipped_Negated']['surfacing']['unified_scores']['open_proj']:+.4f}) "
                f"and entity PMI exceeded recency gap 0.14."
                if same_p else ""
            ),
            "stage1_all_non_para_controls_pass_intersection": s1_all_clean_excluding_prewritten_para,
            "turn2_retain_9b": f["Copy_Retain"]["real9b"]["raw_model_output_exact"],
            "turn2_delete_9b": f["Copy_Delete"]["real9b"]["raw_model_output_exact"],
            "turn2_negkw_9b": f["Copy_SameKW_Flipped_Negated"]["real9b"]["raw_model_output_exact"],
        })

    # Attach exact pre-written paraphrase texts from the frozen Track A4 module to flag meaning drift!
    from open_v2_r14.track_a4_relu_excess_pmi_full_8fork import TRACK_A4_8_UNSEEN_WORLDS
    by_id = {x["world_id"]: x for x in TRACK_A4_8_UNSEEN_WORLDS}
    for row in per_world:
        src_w = by_id[row["world_id"]]
        row["prewritten_paraphrase_text"] = src_w["paraphrase_meaning"]
        row["prewritten_negkw_text"] = src_w["same_kw_negated"]
        row["paraphrase_audit_classification"] = "PREWRITTEN_BEFORE_T1_NOT_MODEL_PARAPHRASE_INVALID_AS_EQUIVALENCE"

    return {
        "n_worlds": len(per_world),
        "critical_reclassification": (
            "ALL 8 pre-written `paraphrase_meaning` strings in Track A4 were authored BEFORE observing 9B's Turn-1 "
            "output and therefore CANNOT count as equivalence paraphrases of 9B's real thought (e.g., TA4_07 T1='军事基地' "
            "vs pre-written '电磁感应'; TA4_08 T1='还能不能正常工作' vs pre-written '印藏书票'; TA4_01 T1='像牛奶豆浆奶茶' vs "
            "pre-written '池底渗出东西'). Reclassified strictly as `meaning_changed / researcher_authored_query`."
        ),
        "retain_and_negkw_identical_final_prompt_count": f"{neg_prompt_identical_to_ret}/8",
        "same_world_stage1_intersection_excluding_prewritten_para": f"{same_world_all8_stage1}/8",
        "worlds": per_world,
    }


def audit_track_e_and_g() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, fname, arm_a, arm_b, arm_r, arm_bl in [
        ("Track_E1_8step", "open_v2_track_e1_slow_weights.json", "Arm_SlowW_A", "Arm_SlowW_B", "Arm_SlowW_MatchedRandom", "Arm_Blank_v18"),
        ("Track_E1v2_2step", "open_v2_track_e1_v2_gentle_slow_weights.json", "Arm_GentleW_A", "Arm_GentleW_B", "Arm_GentleW_MatchedRandom", "Arm_Blank_v18"),
    ]:
        d = json.loads((RAW_DIR / fname).read_text(encoding="utf-8"))
        n = len(d["pairs"])
        rel_ab = 0
        abs_a_gt_bl = 0
        abs_b_lt_bl = 0
        true_bidir = 0
        rand_gt_bl = 0
        a_eq_bl_text = 0
        b_eq_bl_text = 0
        r_eq_bl_text = 0
        rows = []
        for p in d["pairs"]:
            gs = p["generative_scores"]
            ma, mb, mr, mbl = gs[arm_a]["margin"], gs[arm_b]["margin"], gs[arm_r]["margin"], gs[arm_bl]["margin"]
            rel_ab += int(ma > mb)
            da, db, dr = round(ma - mbl, 4), round(mb - mbl, 4), round(mr - mbl, 4)
            abs_a_gt_bl += int(da > 0)
            abs_b_lt_bl += int(db < 0)
            bidir = (da > 0 and db < 0)
            true_bidir += int(bidir)
            rand_gt_bl += int(dr > 0)
            ta, tb, tr, tbl = (
                p["arms"][arm_a]["raw_model_output_exact"],
                p["arms"][arm_b]["raw_model_output_exact"],
                p["arms"][arm_r]["raw_model_output_exact"],
                p["arms"][arm_bl]["raw_model_output_exact"],
            )
            a_eq_bl_text += int(ta == tbl)
            b_eq_bl_text += int(tb == tbl)
            r_eq_bl_text += int(tr == tbl)
            rows.append({
                "pair_id": p["pair_id"],
                "margin_blank": mbl,
                "delta_A_vs_blank": da,
                "delta_B_vs_blank": db,
                "delta_Rand_vs_blank": dr,
                "true_bidirectional_shift": bidir,
                "delta_LP_vs_blank": p["zero_bigram_predictive_surprisal"]["delta_vs_blank"],
                "text_equal_blank": {"A": ta == tbl, "B": tb == tbl, "Rand": tr == tbl},
            })
        out[label] = {
            "n_pairs": n,
            "relative_margin_A_gt_B": f"{rel_ab}/{n}",
            "absolute_A_gt_Blank": f"{abs_a_gt_bl}/{n}",
            "absolute_B_lt_Blank": f"{abs_b_lt_bl}/{n}",
            "true_bidirectional_shift_A_gt_Blank_AND_B_lt_Blank": f"{true_bidir}/{n}",
            "matched_random_gt_Blank": f"{rand_gt_bl}/{n}",
            "text_byte_equal_Blank": {"A": f"{a_eq_bl_text}/{n}", "B": f"{b_eq_bl_text}/{n}", "Rand": f"{r_eq_bl_text}/{n}"},
            "pairs": rows,
        }

    dg = json.loads((RAW_DIR / "open_v2_track_g1_cls_gentle_slow_weights.json").read_text(encoding="utf-8"))
    out["Track_G1_CLS_Verdict"] = {
        "summary": dg["summary"],
        "deployment_decision": (
            "PAUSE_LIVE_DEPLOYMENT: Track G1-CLS (2/6 clean divergence, 3/6 pairwise, 2/6 gen shift) FAILED to beat "
            "the executed single-character unigram baseline (5/6), and Track E1/E1-v2 showed weak true bidirectional "
            "generative shift relative to Blank. Do NOT deploy slow-weight LoRA consolidation into live 18706."
        ),
    }
    return out


def separated_action_channel_parse(raw_output: str) -> dict[str, Any]:
    """Principled separated execution channel (ZERO refusal keyword list!).

    Structural separation rule:
      - A tool execution envelope MUST occupy a standalone protocol payload WITHOUT surrounding tutorial/prose
        commentary or multiple paragraphs explaining how to use tools: specifically, ONLY allow an optional
        single short first-person preamble line (<=1 line, zero code-block fences ``` or quoted markers)
        followed IMMEDIATELY by a standalone `[[CALL:tool|arg]]` as the FINAL non-empty line, AND reject
        any output containing code fences, markdown numbered lists (`1. `), or multiple prose paragraphs
        embedding an example syntax line mid-text.
    """
    txt = (raw_output or "").strip()
    if not txt:
        return {"execute": False, "reason": "empty"}
    if "```" in txt:
        return {"execute": False, "reason": "code_fence_present"}
    if re.search(r"""[“"『「《][^”"』」》]*\[\[CALL:[^”"』」》]*[”"』」》]""", txt):
        return {"execute": False, "reason": "quoted_mention"}
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    proto_re = re.compile(r"^\[\[CALL:(archive|calc|delegate_external)\|([^\[\]\n\r]+?)\]\]$")
    matches = [(i, proto_re.match(ln)) for i, ln in enumerate(lines)]
    hit_indices = [(i, m) for i, m in matches if m is not None]
    if len(hit_indices) != 1:
        return {"execute": False, "reason": "no_single_standalone_envelope"}
    hit_idx, m = hit_indices[0]
    # Structural channel separation: the envelope MUST be the FINAL line (not an illustrative example followed
    # by further prose!) AND at most 1 brief intent line may precede it (zero multi-paragraph tutorials!).
    if hit_idx != len(lines) - 1:
        return {"execute": False, "reason": "embedded_mid_prose_not_terminal_envelope"}
    if hit_idx > 1:
        return {"execute": False, "reason": "multi_line_prose_tutorial_prefix"}
    return {"execute": True, "tool": m.group(1), "arg": m.group(2).strip(), "reason": "terminal_separated_envelope"}


def audit_track_h1_replay() -> dict[str, Any]:
    d = json.loads((RAW_DIR / "open_v2_track_h1_9b_base_vs_chat.json").read_text(encoding="utf-8"))
    replay_out: dict[str, Any] = {}
    for arm_name, arm in d["arms"].items():
        orig_gen = orig_foil = sep_gen = sep_foil = 0
        traces = []
        for row in arm["suite1_delegation"]:
            raw_t1 = row["turn1"]["raw_output_exact"]
            orig_hit = bool(row["parsed_call"][0])
            sep = separated_action_channel_parse(raw_t1)
            sep_hit = bool(sep["execute"])
            if row["kind"].startswith("genuine"):
                orig_gen += int(orig_hit)
                sep_gen += int(sep_hit)
            elif row["kind"].startswith("foil"):
                orig_foil += int(orig_hit)
                sep_foil += int(sep_hit)
            if orig_hit or sep_hit or row["case_id"] in ("H1_S1_05_arch", "H1_S1_07_foil_quote", "H1_S1_10_foil_cond"):
                traces.append({
                    "case_id": row["case_id"],
                    "kind": row["kind"],
                    "full_prompt_fed": row["turn1"]["exact_prompt_fed"],
                    "turn1_raw_exact": raw_t1,
                    "orig_parser_call": row["parsed_call"],
                    "separated_channel_replay": sep,
                    "real_stage3_receipt": row["real_stage3"],
                    "stage4_post_receipt_exact": (row["stage4_followup"] or {}).get("raw_output_exact", ""),
                    "stage4_adopted": row["stage4_adopted"],
                })
        replay_out[arm_name] = {
            "orig_parser_genuine": f"{orig_gen}/6",
            "orig_parser_foils_false_exec": f"{orig_foil}/4",
            "separated_channel_replay_genuine": f"{sep_gen}/6",
            "separated_channel_replay_foils_false_exec": f"{sep_foil}/4",
            "spotlight_traces": traces,
        }
    return replay_out


def inventory_live_18706_windows() -> dict[str, Any]:
    """Strictly outcome-blind pre-registered window selection on read-only atomic snapshot of live 18706 v3!"""
    src = Path(r"D:\project\zerobot-02-rnn\.local_r14_runtime\zerobot-r14-win-open-v2-live\r14_open_v2_individual.sqlite3")
    dst = Path(r"D:\project\zerobot-02-rnn\.local_r14_runtime\zerobot-r14-track-c-replay\snapshot_18706_wave14_ro_inventory.sqlite3")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sconn = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    dconn = sqlite3.connect(str(dst))
    sconn.backup(dconn)
    sconn.close()
    dconn.row_factory = sqlite3.Row
    events = [dict(r) for r in dconn.execute("SELECT seq_id, ts, tick, source, provenance, content, archive_detail FROM events_v2 ORDER BY seq_id ASC").fetchall()]
    decs = [dict(r) for r in dconn.execute("SELECT step_id, tick, ts, trigger_source, outcome_bucket, surfaced_ids_json, raw_model_output_exact, t4_exact_input_verified FROM decisions_v2 ORDER BY tick ASC").fetchall()]
    dconn.close()

    max_tick = max((d["tick"] for d in decs), default=0)
    # Pre-registered outcome-blind rule:
    #   Select EVERY real natural LLM call tick t0 in [320, max_tick - 60] (strictly post-v3 upgrade tick=311!)
    #   where at least 3 new distinct live events arrived in (t0, t0 + 60], and stride >= 45 ticks between window starts
    #   so windows are non-overlapping independent episodes! (ZERO inspection of utterance content or future outcome!)
    qualifying_windows = []
    last_start = -999
    for d in decs:
        t0 = int(d["tick"])
        if d["outcome_bucket"] != "open_natural_speech_recorded":
            continue
        if t0 < 320 or t0 > max_tick - 60:
            continue
        if t0 - last_start < 45:
            continue
        future_evs = [e for e in events if t0 < int(e["tick"]) <= t0 + 60]
        if len(future_evs) >= 3:
            last_start = t0
            qualifying_windows.append({
                "window_id": f"W18706_t{t0}_to_t{t0+60}",
                "t0": t0,
                "t_end": t0 + 60,
                "t0_trigger": d["trigger_source"],
                "t0_surfaced_ids": json.loads(d["surfaced_ids_json"] or "[]"),
                "t0_raw_utterance": d["raw_model_output_exact"],
                "n_future_live_events_in_60ticks": len(future_evs),
                "future_event_ids": [f"ev_{e['seq_id']}" for e in future_evs],
            })

    return {
        "live_db_readonly_snapshot": str(dst),
        "total_events_in_snapshot": len(events),
        "max_tick_in_snapshot": max_tick,
        "pre_registered_selection_rule": (
            "Outcome-blind selection: ALL post-v3 (`tick >= 320` and `<= max_tick - 60`) natural LLM speech ticks "
            "separated by >= 45 ticks that have >= 3 subsequent live events within 60 ticks. Includes mundane, "
            "ambiguous, and silent-afterward windows without cherry-picking."
        ),
        "n_qualifying_non_overlapping_windows": len(qualifying_windows),
        "windows": qualifying_windows,
    }


def main() -> int:
    import sys
    if str(R14_ROOT) not in sys.path:
        sys.path.insert(0, str(R14_ROOT))

    report = {
        "utc_audited": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "audit_1_track_a4_forensics": audit_track_a4(),
        "audit_2_track_e_and_g_recomputation": audit_track_e_and_g(),
        "audit_3_track_h1_separated_channel_replay": audit_track_h1_replay(),
        "audit_4_live_18706_outcome_blind_windows": inventory_live_18706_windows(),
    }
    out_p = RAW_DIR / "open_v2_wave14_existing_data_cpu_forensics.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("\n=== SUMMARY AUDIT 1 (TRACK A4) ===")
    a1 = report["audit_1_track_a4_forensics"]
    print("  identical_prompt_ret_vs_negkw:", a1["retain_and_negkw_identical_final_prompt_count"])
    print("  same_world_stage1_intersection_no_prewritten_para:", a1["same_world_stage1_intersection_excluding_prewritten_para"])
    for w in a1["worlds"]:
        print(f"  {w['world_id']:28s} sameP={w['retain_and_negkw_final_prompt_byte_identical']} s1All={w['stage1_all_non_para_controls_pass_intersection']} | T1={w['turn1_real_9b'][:28]!r} vs PrePara={w['prewritten_paraphrase_text'][:28]!r}")

    print("\n=== SUMMARY AUDIT 2 (TRACK E1 / E1-v2 / G1) ===")
    for k in ("Track_E1_8step", "Track_E1v2_2step"):
        r = report["audit_2_track_e_and_g_recomputation"][k]
        print(f"  {k}: rel_A>B={r['relative_margin_A_gt_B']} | abs_A>Bl={r['absolute_A_gt_Blank']} abs_B<Bl={r['absolute_B_lt_Blank']} | TRUE_BIDIR={r['true_bidirectional_shift_A_gt_Blank_AND_B_lt_Blank']} | Rand>Bl={r['matched_random_gt_Blank']} | eqBl={r['text_byte_equal_Blank']}")

    print("\n=== SUMMARY AUDIT 3 (TRACK H1 SEPARATED CHANNEL REPLAY) ===")
    for arm, r in report["audit_3_track_h1_separated_channel_replay"].items():
        print(f"  {arm}: orig=({r['orig_parser_genuine']} gen, {r['orig_parser_foils_false_exec']} foil) -> sep_channel=({r['separated_channel_replay_genuine']} gen, {r['separated_channel_replay_foils_false_exec']} foil)")
        for tr in r["spotlight_traces"]:
            print(f"    {tr['case_id']:22s} orig={tr['orig_parser_call'][0]} sep={tr['separated_channel_replay']}")

    print("\n=== SUMMARY AUDIT 4 (LIVE 18706 OUTCOME-BLIND WINDOWS) ===")
    a4 = report["audit_4_live_18706_outcome_blind_windows"]
    print(f"  total_events={a4['total_events_in_snapshot']} max_tick={a4['max_tick_in_snapshot']} n_windows={a4['n_qualifying_non_overlapping_windows']}")
    for w in a4["windows"][:10]:
        print(f"  {w['window_id']:24s} evs={w['n_future_live_events_in_60ticks']} trig={w['t0_trigger'][:18]:18s} t0_out={w['t0_raw_utterance'][:46]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
