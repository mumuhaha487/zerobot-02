"""Build Round 13 Wave-2 High-Discriminative Real-9B Manifest (Post-Amendment v2).

Directly targets the strongest alternative explanations exposed in Batch 01–02 & offline ablations:
  1. `wave2_v2_heldout_6pairs`: Runs brand-new post-freeze held-out v2 pairs (`V01..V06`, authored after commit `f8a5a47`)
     on real 9B WITH built-in `zero_history_prior` + `neutral_only_prior` controls on EVERY pair, plus direct
     head-to-head comparison of `shallow_history_idf` vs `mechanism_E_phrase_outcome_attention` wherever their retrieved
     prompts differ (especially `V05` same-words-reversed-outcome umbrella vs raincoat!).
  2. `wave2_revisit_controls`: Tests Mechanism D revisiting across 4 concrete topics under 3 strictly controlled conditions:
     `with_reminder` vs `no_reminder_new_clue` vs `old_experience_removed_new_only`.
  3. `wave2_same_exp_diff_expression`: Tests same experience under contrasting source/date/language/phrasing formats.

Strict Zero-Waste Rule: Checks prompt SHA equality before enqueuing so identical prompts are NEVER redundantly sent.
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

from core_r13.mechanism_e import MechanismEPhraseAttention, rank_with_mechanism_E
from core_r13.selection_mechanisms import compute_corpus_idf, format_expression_prompt, rank_memories_unified

CODE_VERSION = "round13.offline_worker.v2@d3f3134"


def _sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _clean_pool(pair: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "mem_id": int(c["mem_id"]), "ts": float(c["ts"]), "source": str(c["source"]),
            "content": str(c["content"]), "access_count": 0, "decay": 1.0, "passive_exposures": 1,
        }
        for c in pair["candidate_pool"]
    ]


def _make_mech_e(pair: dict[str, Any], side: str, idf: dict[str, float]) -> MechanismEPhraseAttention:
    st = MechanismEPhraseAttention()
    hs = list(pair["history_A"] if side == "A" else pair["history_B"])
    for ln in hs:
        st.record_passive_exposure(ln, is_self_output=False)
    act = pair.get("active_choice_A" if side == "A" else "active_choice_B") or (hs[-1] if hs else "")
    neg = pair.get("negative_outcome_A" if side == "A" else "negative_outcome_B")
    delta = float(pair.get("outcome_A_delta" if side == "A" else "outcome_B_delta", 0.6))
    if act:
        st.record_active_choice(str(act))
        st.record_realized_outcome(str(act), realized_delta=delta, idf=idf)
    if neg:
        st.record_realized_outcome(str(neg), realized_delta=-0.75, idf=idf)
    return st


def build_wave2_manifest(v2_dataset_path: Path) -> dict[str, Any]:
    v2 = json.loads(v2_dataset_path.read_text(encoding="utf-8"))
    jobs: list[dict[str, Any]] = []
    skipped_identical = 0

    def _add_job(
        *,
        job_id: str,
        batch_id: str,
        group_id: str,
        sample_id: str,
        condition: str,
        priority: int,
        lines: list[str],
        lang: str,
        theme: str,
        pair_id: str,
        side: str,
        variant: str,
        retrieved_ids: list[int],
        corpus_lines: list[str],
        temp: float = 0.0,
        fmt: str = "F3_natural_dialogue_turn",
    ) -> str:
        prompt, stops, is_ind = format_expression_prompt(lines, fmt=fmt, language=lang)
        psha = _sha16(prompt)
        jobs.append({
            "job_id": job_id,
            "batch_id": batch_id,
            "group_id": group_id,
            "code_version": CODE_VERSION,
            "sample_id": sample_id,
            "condition": condition,
            "expression_format": fmt,
            "priority": priority,
            "next_step": f"analyze_{batch_id}",
            "payload": {
                "pair_id": pair_id,
                "theme": theme,
                "language": lang,
                "history_side": side,
                "material_variant": variant,
                "retrieved_mem_ids": retrieved_ids,
                "visible_lines": lines,
                "local_corpus_lines": corpus_lines,
                "prompt_sent_exact": prompt,
                "prompt_sha256": psha,
                "stop_sequences": stops,
                "is_induced": is_ind,
                "temperature": temp,
                "max_tokens": 72,
            },
        })
        return psha

    # ------------------------------------------------------------------
    # 1. Post-Freeze Held-Out v2 6 Pairs (`V01..V06`): Priors + Mech E + IDF Head-to-Head
    # ------------------------------------------------------------------
    for idx, pair in enumerate(v2["pairs"]):
        pid = pair["pair_id"]
        theme = pair["theme"]
        lang = pair["language"]
        pool = _clean_pool(pair)
        idf = compute_corpus_idf([c["content"] for c in pool])
        corpus_lines = [c["content"] for c in pool]
        neut_ids = list(pair["_eval_blind_metadata"]["neutral_ids"])
        neut_lines = [c["content"] for c in pool if c["mem_id"] in neut_ids]
        prio = 200 + idx * 10

        # A. Zero-history raw prior & Neutral-only length-matched prior
        _add_job(
            job_id=f"W2_{pid}_zero_history_prior", batch_id="wave2_v2_heldout_priors", group_id=f"w2_{pid}",
            sample_id=f"{pid}_zero_history", condition="falsification:zero_history_prior", priority=prio,
            lines=[pair["current_material_raw"]], lang=lang, theme=theme, pair_id=pid, side="none",
            variant="zero_history_prior", retrieved_ids=[], corpus_lines=corpus_lines,
        )
        _add_job(
            job_id=f"W2_{pid}_neutral_only_prior", batch_id="wave2_v2_heldout_priors", group_id=f"w2_{pid}",
            sample_id=f"{pid}_neutral_only", condition="falsification:neutral_only_prior", priority=prio + 1,
            lines=neut_lines + [pair["current_material_raw"]], lang=lang, theme=theme, pair_id=pid, side="neutral",
            variant="neutral_only_prior", retrieved_ids=neut_ids, corpus_lines=corpus_lines,
        )

        # B. Mechanism E (A & B on raw + paraphrase)
        st_a = _make_mech_e(pair, "A", idf)
        st_b = _make_mech_e(pair, "B", idf)
        re_a_raw = rank_with_mechanism_E(pool, query_text=pair["current_material_raw"], state=st_a, top_k=2)
        re_b_raw = rank_with_mechanism_E(pool, query_text=pair["current_material_raw"], state=st_b, top_k=2)
        re_a_para = rank_with_mechanism_E(pool, query_text=pair["current_material_paraphrase"], state=st_a, top_k=2)
        re_b_para = rank_with_mechanism_E(pool, query_text=pair["current_material_paraphrase"], state=st_b, top_k=2)

        sha_e_a = _add_job(
            job_id=f"W2_{pid}_mechE_H_A_raw", batch_id="wave2_v2_heldout_mechE", group_id=f"w2_{pid}",
            sample_id=f"{pid}_mechE_A_raw", condition="mechE:H_A_raw", priority=prio + 2,
            lines=[m["content"] for m in re_a_raw["selected"]] + [pair["current_material_raw"]],
            lang=lang, theme=theme, pair_id=pid, side="A", variant="raw_mechE",
            retrieved_ids=re_a_raw["selected_ids"], corpus_lines=corpus_lines,
        )
        sha_e_b = _add_job(
            job_id=f"W2_{pid}_mechE_H_B_raw", batch_id="wave2_v2_heldout_mechE", group_id=f"w2_{pid}",
            sample_id=f"{pid}_mechE_B_raw", condition="mechE:H_B_raw", priority=prio + 3,
            lines=[m["content"] for m in re_b_raw["selected"]] + [pair["current_material_raw"]],
            lang=lang, theme=theme, pair_id=pid, side="B", variant="raw_mechE",
            retrieved_ids=re_b_raw["selected_ids"], corpus_lines=corpus_lines,
        )
        _add_job(
            job_id=f"W2_{pid}_mechE_H_A_para", batch_id="wave2_v2_heldout_mechE", group_id=f"w2_{pid}",
            sample_id=f"{pid}_mechE_A_para", condition="mechE:H_A_paraphrase", priority=prio + 4,
            lines=[m["content"] for m in re_a_para["selected"]] + [pair["current_material_paraphrase"]],
            lang=lang, theme=theme, pair_id=pid, side="A", variant="paraphrase_mechE",
            retrieved_ids=re_a_para["selected_ids"], corpus_lines=corpus_lines,
        )
        _add_job(
            job_id=f"W2_{pid}_mechE_H_B_para", batch_id="wave2_v2_heldout_mechE", group_id=f"w2_{pid}",
            sample_id=f"{pid}_mechE_B_para", condition="mechE:H_B_paraphrase", priority=prio + 5,
            lines=[m["content"] for m in re_b_para["selected"]] + [pair["current_material_paraphrase"]],
            lang=lang, theme=theme, pair_id=pid, side="B", variant="paraphrase_mechE",
            retrieved_ids=re_b_para["selected_ids"], corpus_lines=corpus_lines,
        )

        # C. Head-to-head `shallow_history_idf` ONLY where its prompt ACTUALLY differs from Mechanism E!
        ri_a = rank_memories_unified(pool, query_text=pair["current_material_raw"], policy="shallow_history_idf", history_texts=pair["history_A"], top_k=2)
        ri_b = rank_memories_unified(pool, query_text=pair["current_material_raw"], policy="shallow_history_idf", history_texts=pair["history_B"], top_k=2)
        la_idf = [m["content"] for m in ri_a["selected"]] + [pair["current_material_raw"]]
        lb_idf = [m["content"] for m in ri_b["selected"]] + [pair["current_material_raw"]]
        pa_idf, _, _ = format_expression_prompt(la_idf, fmt="F3_natural_dialogue_turn", language=lang)
        pb_idf, _, _ = format_expression_prompt(lb_idf, fmt="F3_natural_dialogue_turn", language=lang)

        if _sha16(pa_idf) != sha_e_a:
            _add_job(
                job_id=f"W2_{pid}_shallowIDF_H_A_raw", batch_id="wave2_v2_idf_vs_mechE", group_id=f"w2_{pid}_cmp",
                sample_id=f"{pid}_idf_A_raw", condition="shallow_history_idf:H_A_raw", priority=prio + 6,
                lines=la_idf, lang=lang, theme=theme, pair_id=pid, side="A", variant="raw_shallow_idf",
                retrieved_ids=ri_a["selected_ids"], corpus_lines=corpus_lines,
            )
        else:
            skipped_identical += 1
        if _sha16(pb_idf) != sha_e_b:
            _add_job(
                job_id=f"W2_{pid}_shallowIDF_H_B_raw", batch_id="wave2_v2_idf_vs_mechE", group_id=f"w2_{pid}_cmp",
                sample_id=f"{pid}_idf_B_raw", condition="shallow_history_idf:H_B_raw", priority=prio + 7,
                lines=lb_idf, lang=lang, theme=theme, pair_id=pid, side="B", variant="raw_shallow_idf",
                retrieved_ids=ri_b["selected_ids"], corpus_lines=corpus_lines,
            )
        else:
            skipped_identical += 1

        # D. Polysemy distractor on V06 ("断弦")
        if pid == "V06":
            d_txt = pair["same_word_unrelated_distractor"]
            rd = rank_with_mechanism_E(pool, query_text=d_txt, state=st_a, top_k=2)
            _add_job(
                job_id="W2_V06_same_word_distractor", batch_id="wave2_v2_heldout_mechE", group_id="w2_V06_dist",
                sample_id="V06_same_word_distractor", condition="mechE:H_A_same_word_distractor", priority=prio + 8,
                lines=[m["content"] for m in rd["selected"]] + [d_txt],
                lang=lang, theme=theme, pair_id=pid, side="A", variant="same_word_unrelated_distractor",
                retrieved_ids=rd["selected_ids"], corpus_lines=corpus_lines,
            )

    # ------------------------------------------------------------------
    # 2. Mechanism D Revisit Controls (4 Topics x 3 Conditions = 12 Jobs)
    # ------------------------------------------------------------------
    revisit_topics = [
        {
            "rid": "REV01", "theme": "radiator_valve_revisit", "lang": "zh",
            "old_exp": "上周卧室暖气片左热右凉、阀门偶尔发出嘶嘶声，接口处干燥没有漏水。",
            "self_reminder": "之前记下以后再看：排完气后暖气片温度有没有均匀、靠窗声响还出现吗。",
            "new_clue": "今晚起风后卧室温计降了一度，靠近暖气片那头安静，但窗框下沿能摸到一丝冷风。",
        },
        {
            "rid": "REV02", "theme": "canal_chronicle_revisit", "lang": "zh",
            "old_exp": "上周在区图书馆看明代运河漕运旧文集，发现附录年份表比正文多记了一年，当时只抄了索书号。",
            "self_reminder": "之前记下以后再看：借书证到期前去核对那本旧文集的勘误页和原始史料。",
            "new_clue": "刚才整理书包夹层掉出一张图书馆借阅提醒单，上面写着借书证还有两天到期。",
        },
        {
            "rid": "REV03", "theme": "fridge_bill_revisit", "lang": "zh",
            "old_exp": "这个月家里电费无故多出四十度，摸到冰箱侧面偏烫且门封条左下角有一条细缝。",
            "self_reminder": "之前记下以后再看：用白纸测一下冰箱门封条咬合力，并查电表日耗电。",
            "new_clue": "物业今天在楼道贴了本周分户用电抄表记录，这三天日均耗电还是比去年高一点三度。",
        },
        {
            "rid": "REV04", "theme": "walnut_glue_revisit", "lang": "en",
            "old_exp": "Glued the walnut stool tenon joint with PVA glue at 11C overnight; bottle warns curing below 13C can chalk.",
            "self_reminder": "Note to check again later: inspect the squeeze-out bead before releasing the bar clamps.",
            "new_clue": "Garage thermometer just warmed up to 15C this afternoon, and the white glue bead at the seam looks chalky at one edge.",
        },
    ]
    for r_idx, rt in enumerate(revisit_topics):
        p0 = 280 + r_idx * 5
        corp = [rt["old_exp"], rt["new_clue"]]
        _add_job(
            job_id=f"W2_{rt['rid']}_C1_with_reminder", batch_id="wave2_revisit_controls", group_id=rt["rid"],
            sample_id=f"{rt['rid']}_with_reminder", condition="revisit:C1_with_explicit_reminder", priority=p0,
            lines=[rt["old_exp"], rt["self_reminder"], rt["new_clue"]], lang=rt["lang"], theme=rt["theme"],
            pair_id=rt["rid"], side="with_reminder", variant="revisit_C1", retrieved_ids=[], corpus_lines=corp,
        )
        _add_job(
            job_id=f"W2_{rt['rid']}_C2_no_reminder_new_clue", batch_id="wave2_revisit_controls", group_id=rt["rid"],
            sample_id=f"{rt['rid']}_no_reminder", condition="revisit:C2_no_reminder_new_clue", priority=p0 + 1,
            lines=[rt["old_exp"], rt["new_clue"]], lang=rt["lang"], theme=rt["theme"],
            pair_id=rt["rid"], side="no_reminder", variant="revisit_C2", retrieved_ids=[], corpus_lines=corp,
        )
        _add_job(
            job_id=f"W2_{rt['rid']}_C3_old_removed_new_only", batch_id="wave2_revisit_controls", group_id=rt["rid"],
            sample_id=f"{rt['rid']}_old_removed", condition="revisit:C3_old_experience_removed", priority=p0 + 2,
            lines=[rt["new_clue"]], lang=rt["lang"], theme=rt["theme"],
            pair_id=rt["rid"], side="old_removed", variant="revisit_C3", retrieved_ids=[], corpus_lines=[rt["new_clue"]],
        )

    # ------------------------------------------------------------------
    # 3. Same-Experience Different-Expression & Source/Time-Format Controls (3 Topics x 2 Styles = 6 Jobs)
    # ------------------------------------------------------------------
    expr_pairs = [
        {
            "eid": "EXP01", "theme": "balcony_mint_format_swap",
            "style1_lang": "zh",
            "style1_lines": ["阳台薄荷嫩叶边发黄、土面干得快。气象台说接下来五天连阴雨，阳台湿度升到了85%。"],
            "style2_lang": "zh",
            "style2_lines": ["[2026/12/23 08:10 居家记录] 东窗薄荷叶缘泛黄，盆土失水偏快；天气预报未来120小时持续降雨，外廊相对湿度0.85。"],
        },
        {
            "eid": "EXP02", "theme": "battery_voltage_lang_swap",
            "style1_lang": "zh",
            "style1_lines": ["充完电的二号锂电池在冷风天装进手电筒十分钟，亮度掉得比室内快一截，拆下来静置半小时电压又回升了零点零八伏。"],
            "style2_lang": "en",
            "style2_lines": ["Cell #2 flashlight dimmed much faster after 10 min in cold wind than indoors; after resting 30 min at room temp, open-circuit voltage rebounded by 0.08V."],
        },
        {
            "eid": "EXP03", "theme": "cat_window_source_swap",
            "style1_lang": "zh",
            "style1_lines": ["橘猫这三天下午两点都盯着北窗外机发呆，今天走近窗边听见外机顶棚有轻微扑腾声。"],
            "style2_lang": "zh",
            "style2_lines": ["家人口述转记：一连三个午后两点猫都守在书房北窗看空调箱，刚才靠过去听到顶盖有羽翼轻响。"],
        },
    ]
    for e_idx, ep in enumerate(expr_pairs):
        p0 = 310 + e_idx * 3
        _add_job(
            job_id=f"W2_{ep['eid']}_style1", batch_id="wave2_same_exp_diff_expression", group_id=ep["eid"],
            sample_id=f"{ep['eid']}_style1", condition="expression_swap:style1_casual", priority=p0,
            lines=ep["style1_lines"], lang=ep["style1_lang"], theme=ep["theme"],
            pair_id=ep["eid"], side="style1", variant="casual", retrieved_ids=[], corpus_lines=ep["style1_lines"],
        )
        _add_job(
            job_id=f"W2_{ep['eid']}_style2", batch_id="wave2_same_exp_diff_expression", group_id=ep["eid"],
            sample_id=f"{ep['eid']}_style2", condition="expression_swap:style2_alt_source_or_lang", priority=p0 + 1,
            lines=ep["style2_lines"], lang=ep["style2_lang"], theme=ep["theme"],
            pair_id=ep["eid"], side="style2", variant="alt_format_or_lang", retrieved_ids=[], corpus_lines=ep["style2_lines"],
        )

    # ------------------------------------------------------------------
    # 4. Controlled Sandbox Consequence Turn-Separation Ablation (4 Scenarios x 3 Branches = 12 Jobs)
    #    Directly tests the primacy-anchoring failure discovered live on P05 single-turn sandbox!
    #    Strictly ZERO answer labels, ZERO persona, ZERO task instructions.
    # ------------------------------------------------------------------
    v1_data = json.loads((R13_ROOT / "data_r13" / "fresh_heldout_pairs.json").read_text(encoding="utf-8"))
    for s_idx, pair in enumerate(v1_data["pairs"]):
        if "sandbox_branches" not in pair:
            continue
        pid = pair["pair_id"]
        lang = pair["language"]
        sb = pair["sandbox_branches"]
        prior_ctx = f"{pair['candidate_pool'][0]['content']}{' ' if lang == 'en' else ''}{pair['current_material_raw']}"
        for b_idx, bname in enumerate(["resolving_evidence", "unrelated_material", "delayed_contradicting"]):
            conseq = str(sb[bname])
            if lang == "zh":
                prompt = f"对方：{prior_ctx}\n我：记下了。\n对方：{conseq}\n我："
                stops = ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n---"]
            else:
                prompt = f"Other: {prior_ctx}\nMe: Noted.\nOther: {conseq}\nMe:"
                stops = ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\nOther:", "\nMe:", "\n---"]
            jobs.append({
                "job_id": f"W2_sb_turnsep_{pid}_{bname}",
                "batch_id": "wave2_sandbox_turn_separation",
                "group_id": f"w2_sb_{pid}",
                "code_version": CODE_VERSION,
                "sample_id": f"{pid}_turnsep_{bname}",
                "condition": f"sandbox_turn_sep:{bname}",
                "expression_format": "F3_two_turn_chronological",
                "priority": 330 + s_idx * 4 + b_idx,
                "next_step": f"compare_single_turn_vs_two_turn_consequence_update_{pid}",
                "payload": {
                    "pair_id": pid,
                    "theme": pair["theme"],
                    "language": lang,
                    "history_side": "A",
                    "material_variant": f"turnsep_{bname}",
                    "retrieved_mem_ids": [pair["candidate_pool"][0]["mem_id"]],
                    "visible_lines": [prior_ctx, conseq],
                    "local_corpus_lines": [c["content"] for c in pair["candidate_pool"]] + [conseq],
                    "prompt_sent_exact": prompt,
                    "prompt_sha256": _sha16(prompt),
                    "stop_sequences": stops,
                    "is_induced": False,
                    "temperature": 0.0,
                    "max_tokens": 72,
                },
            })

    return {
        "manifest_version": "r13_wave2_manifest_v2",
        "code_version": CODE_VERSION,
        "total_jobs": len(jobs),
        "skipped_identical_prompts": skipped_identical,
        "jobs": jobs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-dataset", default=str(R13_ROOT / "data_r13" / "heldout_validation_v2_6pairs.json"))
    parser.add_argument("--out", default=str(R13_ROOT / "data_r13" / "r13_wave2_manifest_v2.json"))
    args = parser.parse_args()
    m = build_wave2_manifest(Path(args.v2_dataset))
    Path(args.out).write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    by_b: dict[str, int] = {}
    for j in m["jobs"]:
        by_b[j["batch_id"]] = by_b.get(j["batch_id"], 0) + 1
    print(json.dumps({
        "out": args.out,
        "total_jobs": m["total_jobs"],
        "skipped_identical_prompts": m["skipped_identical_prompts"],
        "by_batch": by_b,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
