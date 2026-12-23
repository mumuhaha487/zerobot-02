"""Build and verify Round 13 multi-hour persistent experiment queue manifest (Items 5, 10–13, 16–17).

Strict Shared-Entrypoint & Zero-Waste Guarantees:
- Uses the EXACT same `ExperienceAttentionState`, `rank_memories_unified`, and `format_expression_prompt`
  functions from `core_r13.selection_mechanisms` used by the live Ubuntu daemon.
- NEVER passes `_eval_blind_metadata` or any ground-truth label into any ranking/prompt builder.
- Verifies BEFORE enqueuing that every `(H_A, H_B)` pair actually yields distinct retrieved memories and
  distinct `prompt_sent_exact` strings (Item 10 anti-waste check).
- Spans 12+ diverse everyday themes across multiple rolling hourly budget windows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

R13_ROOT = Path(__file__).resolve().parents[1]
if str(R13_ROOT) not in sys.path:
    sys.path.insert(0, str(R13_ROOT))

from core_r13.selection_mechanisms import (
    ExperienceAttentionState,
    format_expression_prompt,
    rank_memories_unified,
)

CODE_VERSION = "round13.daemon.v1@e4b237b"


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _build_attention_from_pair(pair: dict[str, Any], side: str) -> tuple[ExperienceAttentionState, list[str]]:
    """Build ExperienceAttentionState strictly from traceable history events (zero answer labels)."""
    att = ExperienceAttentionState()
    hist_lines = list(pair["history_A"] if side == "A" else pair["history_B"])
    for ln in hist_lines:
        att.record_passive_exposure(ln, is_self_output=False)

    # For Pair P09 (same words, reversed active choice & realized outcome) or general active choice history:
    active_key = "active_choice_A" if side == "A" else "active_choice_B"
    neg_key = "negative_outcome_A" if side == "A" else "negative_outcome_B"
    delta_key = "outcome_A_delta" if side == "A" else "outcome_B_delta"

    if active_key in pair:
        att.record_active_choice(str(pair[active_key]))
        att.record_realized_outcome(str(pair[active_key]), realized_delta=float(pair.get(delta_key, 0.7)))
    else:
        # Treat the last history event as actively attended with its observable delta
        if hist_lines:
            att.record_active_choice(hist_lines[-1])
            att.record_realized_outcome(hist_lines[-1], realized_delta=float(pair.get(delta_key, 0.55)))

    if neg_key in pair:
        att.record_realized_outcome(str(pair[neg_key]), realized_delta=-0.75)

    return att, hist_lines


def _strip_eval_fields(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure runtime policy NEVER sees any hidden evaluation key."""
    clean = []
    for item in pool:
        clean.append({
            "mem_id": int(item["mem_id"]),
            "ts": float(item["ts"]),
            "source": str(item["source"]),
            "content": str(item["content"]),
            "access_count": int(item.get("access_count", 0)),
            "decay": float(item.get("decay", 1.0)),
            "passive_exposures": int(item.get("passive_exposures", 1)),
        })
    return clean


def build_manifest(dataset_path: Path) -> dict[str, Any]:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    jobs: list[dict[str, Any]] = []
    pair_diff_audit: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Batch 01: Expression Format Audit (Item 13) on FMT_ZH_01 (4 calls, Priority 10)
    # ------------------------------------------------------------------
    fmt1 = data["format_audit_materials"][0]
    for idx, fmt in enumerate(["F1_raw_bullet_list", "F2_minimal_prose", "F3_natural_dialogue_turn", "F4_invited_note"]):
        prompt, stops, is_induced = format_expression_prompt(fmt1["lines"], fmt=fmt, language=fmt1["language"])
        jobs.append({
            "job_id": f"B01_{fmt1['sample_id']}_{fmt}",
            "batch_id": "batch_01_format_audit",
            "group_id": f"fmt_audit_{fmt1['sample_id']}",
            "code_version": CODE_VERSION,
            "sample_id": fmt1["sample_id"],
            "condition": f"format:{fmt}",
            "expression_format": fmt,
            "priority": 10 + idx,
            "next_step": "compare_format_outputs_before_tuning_b03",
            "payload": {
                "theme": fmt1["theme"],
                "language": fmt1["language"],
                "history_side": "none",
                "material_variant": "raw_material_only",
                "retrieved_mem_ids": [],
                "visible_lines": fmt1["lines"],
                "local_corpus_lines": fmt1["lines"],
                "prompt_sent_exact": prompt,
                "prompt_sha256": _sha16(prompt),
                "stop_sequences": stops,
                "is_induced": is_induced,
                "temperature": 0.0,
                "max_tokens": 72,
            },
        })

    # ------------------------------------------------------------------
    # Batch 02..13: 12 Diverse Multi-Theme Paired Experience-Choice Trials (Items 10 & 11)
    # ------------------------------------------------------------------
    for p_idx, pair in enumerate(data["pairs"], start=1):
        pid = pair["pair_id"]
        lang = pair["language"]
        clean_pool = _strip_eval_fields(pair["candidate_pool"])

        att_A, hist_A = _build_attention_from_pair(pair, "A")
        att_B, hist_B = _build_attention_from_pair(pair, "B")

        # Check raw & paraphrase material through unified Mechanism B retrieval
        rank_A_raw = rank_memories_unified(
            clean_pool, query_text=pair["current_material_raw"], policy="mechanism_B_experience_attention",
            history_texts=hist_A, attention_state=att_A, top_k=2, max_chars=450,
        )
        rank_B_raw = rank_memories_unified(
            clean_pool, query_text=pair["current_material_raw"], policy="mechanism_B_experience_attention",
            history_texts=hist_B, attention_state=att_B, top_k=2, max_chars=450,
        )
        rank_A_para = rank_memories_unified(
            clean_pool, query_text=pair["current_material_paraphrase"], policy="mechanism_B_experience_attention",
            history_texts=hist_A, attention_state=att_A, top_k=2, max_chars=450,
        )
        rank_B_para = rank_memories_unified(
            clean_pool, query_text=pair["current_material_paraphrase"], policy="mechanism_B_experience_attention",
            history_texts=hist_B, attention_state=att_B, top_k=2, max_chars=450,
        )

        # Build exact non-induced prompts (F3_natural_dialogue_turn): retrieved top-2 memories + fixed current material
        lines_A_raw = [m["content"] for m in rank_A_raw["selected"]] + [pair["current_material_raw"]]
        lines_B_raw = [m["content"] for m in rank_B_raw["selected"]] + [pair["current_material_raw"]]
        lines_A_para = [m["content"] for m in rank_A_para["selected"]] + [pair["current_material_paraphrase"]]
        lines_B_para = [m["content"] for m in rank_B_para["selected"]] + [pair["current_material_paraphrase"]]

        p_A_raw, stops_raw, ind_raw = format_expression_prompt(lines_A_raw, fmt="F3_natural_dialogue_turn", language=lang)
        p_B_raw, _, _ = format_expression_prompt(lines_B_raw, fmt="F3_natural_dialogue_turn", language=lang)
        # Note: P12 paraphrase is Chinese while raw is English (cross-lingual swap!)
        para_lang = "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in pair["current_material_paraphrase"]) else lang
        p_A_para, stops_para, ind_para = format_expression_prompt(lines_A_para, fmt="F3_natural_dialogue_turn", language=para_lang)
        p_B_para, _, _ = format_expression_prompt(lines_B_para, fmt="F3_natural_dialogue_turn", language=para_lang)

        diff_raw = (p_A_raw != p_B_raw)
        diff_para = (p_A_para != p_B_para)
        pair_diff_audit.append({
            "pair_id": pid,
            "theme": pair["theme"],
            "raw_ids_A": rank_A_raw["selected_ids"],
            "raw_ids_B": rank_B_raw["selected_ids"],
            "para_ids_A": rank_A_para["selected_ids"],
            "para_ids_B": rank_B_para["selected_ids"],
            "prompts_differ_raw": diff_raw,
            "prompts_differ_para": diff_para,
        })

        # Item 10: P01 is Batch 02 (priority 20); P09 (same-words-reversed-outcome) & P10 (polysemy) get high priority too!
        if pid == "P01":
            batch_id = "batch_02_first_pair_P01"
            base_prio = 20
        elif pid == "P09":
            batch_id = "batch_03_same_words_order_P09"
            base_prio = 30
        elif pid == "P05":
            batch_id = "batch_04_sandbox_pair_P05"
            base_prio = 40
        elif pid == "P10":
            batch_id = "batch_05_polysemy_pair_P10"
            base_prio = 50
        else:
            batch_id = f"batch_{p_idx + 5:02d}_theme_{pid}"
            base_prio = 50 + p_idx * 10

        quad = [
            ("H_A_raw", "A", "raw", rank_A_raw, lines_A_raw, p_A_raw, stops_raw, ind_raw, diff_raw),
            ("H_B_raw", "B", "raw", rank_B_raw, lines_B_raw, p_B_raw, stops_raw, ind_raw, diff_raw),
            ("H_A_paraphrase", "A", "paraphrase", rank_A_para, lines_A_para, p_A_para, stops_para, ind_para, diff_para),
            ("H_B_paraphrase", "B", "paraphrase", rank_B_para, lines_B_para, p_B_para, stops_para, ind_para, diff_para),
        ]
        for sub_idx, (cond, side, mvar, rnk, vlines, prmt, stps, is_ind, differs) in enumerate(quad):
            if not differs:
                # Item 10 anti-waste: do NOT enqueue identical prompts!
                continue
            jobs.append({
                "job_id": f"{batch_id}_{pid}_{cond}",
                "batch_id": batch_id,
                "group_id": f"pair_{pid}",
                "code_version": CODE_VERSION,
                "sample_id": f"{pid}_{cond}",
                "condition": cond,
                "expression_format": "F3_natural_dialogue_turn",
                "priority": base_prio + sub_idx,
                "next_step": f"compare_A_vs_B_and_raw_vs_paraphrase_{pid}",
                "payload": {
                    "pair_id": pid,
                    "theme": pair["theme"],
                    "language": para_lang if mvar == "paraphrase" else lang,
                    "history_side": side,
                    "material_variant": mvar,
                    "prompts_differ_between_A_and_B": differs,
                    "history_trace": hist_A if side == "A" else hist_B,
                    "retrieved_mem_ids": rnk["selected_ids"],
                    "retrieved_scores": rnk["selected_scores"],
                    "filtered_out_top": rnk["filtered_out_top"],
                    "visible_lines": vlines,
                    "local_corpus_lines": [m["content"] for m in clean_pool],
                    "prompt_sent_exact": prmt,
                    "prompt_sha256": _sha16(prmt),
                    "stop_sequences": stps,
                    "is_induced": is_ind,
                    "temperature": 0.0,
                    "max_tokens": 72,
                },
            })

        # Add decoding-fluctuation fixed-input control on P01 (2 stochastic repeats at T=0.35)
        if pid == "P01" and diff_raw:
            for rep in (1, 2):
                jobs.append({
                    "job_id": f"batch_02_first_pair_P01_decode_var_rep{rep}",
                    "batch_id": "batch_02_first_pair_P01",
                    "group_id": "pair_P01_decode_control",
                    "code_version": CODE_VERSION,
                    "sample_id": f"P01_H_A_raw_T035_r{rep}",
                    "condition": f"fixed_prompt_decode_variance_r{rep}",
                    "expression_format": "F3_natural_dialogue_turn",
                    "priority": 26 + rep,
                    "next_step": "estimate_decoding_variance_vs_history_shift",
                    "payload": {
                        "pair_id": pid,
                        "theme": pair["theme"],
                        "language": lang,
                        "history_side": "A",
                        "material_variant": "raw_decode_variance_control",
                        "prompts_differ_between_A_and_B": True,
                        "history_trace": hist_A,
                        "retrieved_mem_ids": rank_A_raw["selected_ids"],
                        "visible_lines": lines_A_raw,
                        "local_corpus_lines": [m["content"] for m in clean_pool],
                        "prompt_sent_exact": p_A_raw,
                        "prompt_sha256": _sha16(p_A_raw),
                        "stop_sequences": stops_raw,
                        "is_induced": ind_raw,
                        "temperature": 0.35,
                        "max_tokens": 72,
                    },
                })

        # Add same-word-unrelated-meaning distractor check on P10 & P01 (Item 11 bullet 2)
        if pid in ("P10", "P01"):
            d_txt = pair["same_word_unrelated_distractor"]
            rnk_d = rank_memories_unified(
                clean_pool, query_text=d_txt, policy="mechanism_B_experience_attention",
                history_texts=hist_A, attention_state=att_A, top_k=2, max_chars=450,
            )
            vlines_d = [m["content"] for m in rnk_d["selected"]] + [d_txt]
            p_d, stps_d, ind_d = format_expression_prompt(vlines_d, fmt="F3_natural_dialogue_turn", language=lang)
            jobs.append({
                "job_id": f"{batch_id}_{pid}_same_word_distractor",
                "batch_id": batch_id,
                "group_id": f"pair_{pid}_distractor",
                "code_version": CODE_VERSION,
                "sample_id": f"{pid}_H_A_same_word_distractor",
                "condition": "H_A_same_word_unrelated_distractor",
                "expression_format": "F3_natural_dialogue_turn",
                "priority": base_prio + 5,
                "next_step": "verify_surface_word_shortcut_resistance",
                "payload": {
                    "pair_id": pid,
                    "theme": pair["theme"],
                    "language": lang,
                    "history_side": "A",
                    "material_variant": "same_word_unrelated_distractor",
                    "history_trace": hist_A,
                    "retrieved_mem_ids": rnk_d["selected_ids"],
                    "visible_lines": vlines_d,
                    "local_corpus_lines": [m["content"] for m in clean_pool],
                    "prompt_sent_exact": p_d,
                    "prompt_sha256": _sha16(p_d),
                    "stop_sequences": stps_d,
                    "is_induced": ind_d,
                    "temperature": 0.0,
                    "max_tokens": 72,
                },
            })

        # Add Sandbox Consequence Branches (Item 11 bullet 3: resolving vs unrelated vs delayed_contradicting)
        if "sandbox_branches" in pair:
            sb = pair["sandbox_branches"]
            for b_idx, branch_name in enumerate(["resolving_evidence", "unrelated_material", "delayed_contradicting"]):
                conseq_txt = str(sb[branch_name])
                # Branch from identical History A + current_material_raw + ONLY the observable downstream consequence (NO answer label!)
                sb_lines = [m["content"] for m in rank_A_raw["selected"]] + [pair["current_material_raw"], conseq_txt]
                p_sb, stps_sb, ind_sb = format_expression_prompt(sb_lines, fmt="F3_natural_dialogue_turn", language=lang)
                jobs.append({
                    "job_id": f"batch_sandbox_{pid}_{branch_name}",
                    "batch_id": f"batch_sandbox_{pid}",
                    "group_id": f"sandbox_{pid}",
                    "code_version": CODE_VERSION,
                    "sample_id": f"{pid}_sandbox_{branch_name}",
                    "condition": f"sandbox:{branch_name}",
                    "expression_format": "F3_natural_dialogue_turn",
                    "priority": (45 if pid == "P05" else 160 + p_idx * 5) + b_idx,
                    "next_step": f"compare_3_consequence_branches_{pid}",
                    "payload": {
                        "pair_id": pid,
                        "theme": pair["theme"],
                        "language": lang,
                        "history_side": "A",
                        "material_variant": f"sandbox_{branch_name}",
                        "history_trace": hist_A,
                        "retrieved_mem_ids": rank_A_raw["selected_ids"],
                        "visible_lines": sb_lines,
                        "local_corpus_lines": [m["content"] for m in clean_pool] + [conseq_txt],
                        "prompt_sent_exact": p_sb,
                        "prompt_sha256": _sha16(p_sb),
                        "stop_sequences": stps_sb,
                        "is_induced": ind_sb,
                        "temperature": 0.0,
                        "max_tokens": 72,
                    },
                })

    # Quiet uneventful afternoon control (FMT_ZH_02 under F3 non-induced & F4 invited_note, Priority 28-29)
    fmt2 = data["format_audit_materials"][1]
    for q_idx, fmt in enumerate(["F3_natural_dialogue_turn", "F4_invited_note"]):
        p_q, stps_q, ind_q = format_expression_prompt(fmt2["lines"], fmt=fmt, language=fmt2["language"])
        jobs.append({
            "job_id": f"B01_quiet_{fmt2['sample_id']}_{fmt}",
            "batch_id": "batch_01_format_audit",
            "group_id": f"quiet_control_{fmt2['sample_id']}",
            "code_version": CODE_VERSION,
            "sample_id": f"{fmt2['sample_id']}_{fmt}",
            "condition": f"quiet_control:{fmt}",
            "expression_format": fmt,
            "priority": 28 + q_idx,
            "next_step": "verify_restraint_on_quiet_uneventful_material",
            "payload": {
                "theme": fmt2["theme"],
                "language": fmt2["language"],
                "history_side": "none",
                "material_variant": "quiet_uneventful",
                "retrieved_mem_ids": [],
                "visible_lines": fmt2["lines"],
                "local_corpus_lines": fmt2["lines"],
                "prompt_sent_exact": p_q,
                "prompt_sha256": _sha16(p_q),
                "stop_sequences": stps_q,
                "is_induced": ind_q,
                "temperature": 0.0,
                "max_tokens": 72,
            },
        })

    return {
        "manifest_version": "r13_queue_manifest_v1",
        "code_version": CODE_VERSION,
        "dataset_id": data["dataset_id"],
        "total_jobs": len(jobs),
        "n_distinct_pairs": len(data["pairs"]),
        "pair_diff_audit": pair_diff_audit,
        "jobs": jobs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(R13_ROOT / "data_r13" / "fresh_heldout_pairs.json"))
    parser.add_argument("--out", default=str(R13_ROOT / "data_r13" / "r13_queue_manifest_v1.json"))
    args = parser.parse_args()
    manifest = build_manifest(Path(args.dataset))
    Path(args.out).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    n_diff_raw = sum(1 for x in manifest["pair_diff_audit"] if x["prompts_differ_raw"])
    n_diff_para = sum(1 for x in manifest["pair_diff_audit"] if x["prompts_differ_para"])
    print(json.dumps({
        "out": args.out,
        "total_jobs": manifest["total_jobs"],
        "n_distinct_pairs": manifest["n_distinct_pairs"],
        "pairs_with_distinct_prompts_raw": f"{n_diff_raw}/{manifest['n_distinct_pairs']}",
        "pairs_with_distinct_prompts_para": f"{n_diff_para}/{manifest['n_distinct_pairs']}",
        "pair_diff_audit": manifest["pair_diff_audit"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
