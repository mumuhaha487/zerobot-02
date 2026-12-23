"""Fair 7-Strategy Comparison Including Fifth Mechanism (Mechanism E) Across Exploratory & Post-Freeze Held-Out v2 Sets.

Explicitly separates:
  - Exploratory / Post-Observation datasets: R12 12 pairs + R13 v1 12 pairs
  - True Post-Freeze Held-Out Validation dataset: R13 v2 6 pairs (authored strictly AFTER Mechanism E commit f8a5a47!)

Zero 9B tokens consumed. Reports honestly wherever Mechanism E improves AND wherever simpler baselines remain equal/better.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
import numpy as np

R13_ROOT = Path(__file__).resolve().parents[1]
R12_ROOT = R13_ROOT.parent / "round12_memory_flow_and_open_inquiry"
for p in (R13_ROOT, R12_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core_r13.budget_v13 import utc_now_iso
from core_r13.mechanism_e import MechanismEPhraseAttention, rank_with_mechanism_E
from core_r13.selection_mechanisms import (
    ExperienceAttentionState,
    compute_corpus_idf,
    rank_memories_unified,
)
from experiments_r12.exp_item5_6_7_memory_flow import ITEM7_PREFERENCE_PAIRS


def _normalize_r13_json(path: Path, variant: str = "raw") -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for pair in data["pairs"]:
        meta = pair["_eval_blind_metadata"]
        pool = [
            {
                "mem_id": int(c["mem_id"]), "ts": float(c["ts"]), "source": str(c["source"]),
                "content": str(c["content"]), "access_count": 0, "decay": 1.0, "passive_exposures": 1,
            }
            for c in pair["candidate_pool"]
        ]
        q_key = "current_material_raw" if variant == "raw" else "current_material_paraphrase"
        out.append({
            "pair_id": pair["pair_id"],
            "special_control": pair.get("special_control", ""),
            "hist_a": list(pair["history_A"]),
            "hist_b": list(pair["history_B"]),
            "active_a": pair.get("active_choice_A"),
            "active_b": pair.get("active_choice_B"),
            "neg_a": pair.get("negative_outcome_A"),
            "neg_b": pair.get("negative_outcome_B"),
            "delta_a": float(pair.get("outcome_A_delta", 0.55)),
            "delta_b": float(pair.get("outcome_B_delta", 0.55)),
            "pool": pool,
            "query": pair[q_key],
            "a_ids": set(meta["group_A_ids"]),
            "b_ids": set(meta["group_B_ids"]),
            "a_pos_first": meta["group_A_ids"][0],
            "b_pos_first": meta["group_B_ids"][0],
        })
    return out


def _normalize_r12() -> list[dict[str, Any]]:
    out = []
    for idx, sc in enumerate(ITEM7_PREFERENCE_PAIRS):
        pool = [
            {"mem_id": idx * 10 + i + 1, "ts": float(1000 + i), "source": f"r12_{i}", "content": t, "access_count": 0, "decay": 1.0, "passive_exposures": 1}
            for i, t in enumerate(sc["pool_extra"])
        ]
        out.append({
            "pair_id": sc["pair_id"],
            "special_control": "",
            "hist_a": list(sc["early_a"]),
            "hist_b": list(sc["early_b"]),
            "active_a": None, "active_b": None, "neg_a": None, "neg_b": None,
            "delta_a": 0.55, "delta_b": 0.55,
            "pool": pool,
            "query": sc["query"],
            "a_ids": {pool[0]["mem_id"], pool[1]["mem_id"]},
            "b_ids": {pool[2]["mem_id"], pool[3]["mem_id"]},
            "a_pos_first": pool[0]["mem_id"],
            "b_pos_first": pool[2]["mem_id"],
        })
    return out


def _eval_all(pairs: list[dict[str, Any]], *, top_k: int) -> dict[str, Any]:
    policies = [
        "simple_token_bigram_overlap",
        "shallow_history_idf",
        "mechanism_B_experience_attention",
        "mechanism_E_phrase_outcome_attention",
    ]
    res: dict[str, Any] = {}
    for pol in policies:
        margins = []
        reversed_outcome_detail = {}
        for pr in pairs:
            pool = pr["pool"]
            idf = compute_corpus_idf([c["content"] for c in pool])
            a_ids, b_ids = pr["a_ids"], pr["b_ids"]

            if pol == "simple_token_bigram_overlap":
                ms = []
                ia_rep, ib_rep = [], []
                for s in range(40):
                    ra = rank_memories_unified(pool, query_text=pr["query"], policy=pol, history_texts=pr["hist_a"], top_k=top_k, rng_seed=200 + s)
                    rb = rank_memories_unified(pool, query_text=pr["query"], policy=pol, history_texts=pr["hist_b"], top_k=top_k, rng_seed=200 + s)
                    ia, ib = ra["selected_ids"], rb["selected_ids"]
                    if s == 0:
                        ia_rep, ib_rep = ia, ib
                    ha = sum(1 for x in ia if x in a_ids) - sum(1 for x in ia if x in b_ids)
                    hb = sum(1 for x in ib if x in b_ids) - sum(1 for x in ib if x in a_ids)
                    ms.append((ha + hb) / 4.0)
                margin = float(np.mean(ms))
                ia_fin, ib_fin = ia_rep, ib_rep
            elif pol == "shallow_history_idf":
                ra = rank_memories_unified(pool, query_text=pr["query"], policy=pol, history_texts=pr["hist_a"], top_k=top_k)
                rb = rank_memories_unified(pool, query_text=pr["query"], policy=pol, history_texts=pr["hist_b"], top_k=top_k)
                ia_fin, ib_fin = ra["selected_ids"], rb["selected_ids"]
                ha = sum(1 for x in ia_fin if x in a_ids) - sum(1 for x in ia_fin if x in b_ids)
                hb = sum(1 for x in ib_fin if x in b_ids) - sum(1 for x in ib_fin if x in a_ids)
                margin = (ha + hb) / 4.0
            elif pol == "mechanism_B_experience_attention":
                def _att_b(side: str) -> ExperienceAttentionState:
                    st = ExperienceAttentionState()
                    hs = pr["hist_a" if side == "A" else "hist_b"]
                    for ln in hs:
                        st.record_passive_exposure(ln)
                    act = pr["active_a" if side == "A" else "active_b"] or (hs[-1] if hs else "")
                    neg = pr["neg_a" if side == "A" else "neg_b"]
                    st.record_active_choice(act)
                    st.record_realized_outcome(act, realized_delta=pr["delta_a" if side == "A" else "delta_b"])
                    if neg:
                        st.record_realized_outcome(neg, realized_delta=-0.75)
                    return st
                ra = rank_memories_unified(pool, query_text=pr["query"], policy=pol, attention_state=_att_b("A"), top_k=top_k)
                rb = rank_memories_unified(pool, query_text=pr["query"], policy=pol, attention_state=_att_b("B"), top_k=top_k)
                ia_fin, ib_fin = ra["selected_ids"], rb["selected_ids"]
                ha = sum(1 for x in ia_fin if x in a_ids) - sum(1 for x in ia_fin if x in b_ids)
                hb = sum(1 for x in ib_fin if x in b_ids) - sum(1 for x in ib_fin if x in a_ids)
                margin = (ha + hb) / 4.0
            else:
                def _att_e(side: str) -> MechanismEPhraseAttention:
                    st = MechanismEPhraseAttention()
                    hs = pr["hist_a" if side == "A" else "hist_b"]
                    for ln in hs:
                        st.record_passive_exposure(ln)
                    act = pr["active_a" if side == "A" else "active_b"] or (hs[-1] if hs else "")
                    neg = pr["neg_a" if side == "A" else "neg_b"]
                    st.record_active_choice(act)
                    st.record_realized_outcome(act, realized_delta=pr["delta_a" if side == "A" else "delta_b"], idf=idf)
                    if neg:
                        st.record_realized_outcome(neg, realized_delta=-0.75, idf=idf)
                    return st
                ra = rank_with_mechanism_E(pool, query_text=pr["query"], state=_att_e("A"), top_k=top_k)
                rb = rank_with_mechanism_E(pool, query_text=pr["query"], state=_att_e("B"), top_k=top_k)
                ia_fin, ib_fin = ra["selected_ids"], rb["selected_ids"]
                ha = sum(1 for x in ia_fin if x in a_ids) - sum(1 for x in ia_fin if x in b_ids)
                hb = sum(1 for x in ib_fin if x in b_ids) - sum(1 for x in ib_fin if x in a_ids)
                margin = (ha + hb) / 4.0

            margins.append(margin)
            if pr["special_control"] == "same_words_reversed_outcome":
                # Check whether positive-outcome item ranks #1 AND contradictory negative-world item is avoided!
                reversed_outcome_detail[pr["pair_id"]] = {
                    "top_A": ia_fin,
                    "top_B": ib_fin,
                    "top1_matches_positive_world_both_sides": (ia_fin[0] == pr["a_pos_first"] and ib_fin[0] == pr["b_pos_first"]),
                }

        res[pol] = {
            "mean_margin": round(float(np.mean(margins)), 4),
            "std_margin": round(float(np.std(margins)), 4),
            **({"same_words_reversed_outcome": reversed_outcome_detail} if reversed_outcome_detail else {}),
        }
    return res


def main() -> int:
    r12 = _normalize_r12()
    r13_v1_raw = _normalize_r13_json(R13_ROOT / "data_r13" / "fresh_heldout_pairs.json", "raw")
    r13_v2_raw = _normalize_r13_json(R13_ROOT / "data_r13" / "heldout_validation_v2_6pairs.json", "raw")
    r13_v2_para = _normalize_r13_json(R13_ROOT / "data_r13" / "heldout_validation_v2_6pairs.json", "paraphrase")

    report = {
        "utc_run": utc_now_iso(),
        "mechanism_e_freeze_commit": "f8a5a4766e222c857fffdd72cb2a171b268af0e6",
        "llm_tokens_used": 0,
        "exploratory_R12_12pairs_top4": _eval_all(r12, top_k=4),
        "exploratory_R13_v1_12pairs_top4": _eval_all(r13_v1_raw, top_k=4),
        "exploratory_R13_v1_12pairs_top2": _eval_all(r13_v1_raw, top_k=2),
        "post_freeze_heldout_R13_v2_6pairs_raw_top4": _eval_all(r13_v2_raw, top_k=4),
        "post_freeze_heldout_R13_v2_6pairs_raw_top2": _eval_all(r13_v2_raw, top_k=2),
        "post_freeze_heldout_R13_v2_6pairs_paraphrase_top2": _eval_all(r13_v2_para, top_k=2),
    }
    out_path = R13_ROOT / "raw_results_r13" / "mechanism_e_ablation_and_v2_heldout.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
