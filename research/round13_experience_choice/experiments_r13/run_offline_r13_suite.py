"""Round 13 Comprehensive Offline Counterexample, Mechanism A–D, Fair Overlap & Crash-Recovery Suite.

Zero 9B tokens consumed. Covers:
  1. Item 14A: Pure corpus-IDF boilerplate suppression across 5 arbitrary template variants (NO hardcoded "Public feed item:").
  2. Item 14B: Single-class telemetry removal vs equal-count random-matched removal vs raw mixed vs empty DB on the REAL
     Ubuntu `initial_r11_hot_backup.sqlite3` snapshot.
  3. Item 15: Exact analytical & Monte Carlo reproduction of simple lexical overlap (~0.4854) on R12's 12 pairs, followed by
     fair unified-entrypoint comparison across ALL baselines & Mechanism B on BOTH R12's 12 pairs AND R13's 12 post-freeze
     multi-theme pairs (including P09 same-words-reversed-outcome, P10 polysemy, sham/preference/outcome swaps).
  4. Section IV: Head-to-head comparison of Mechanisms A, B, C, D + simple PE-threshold baseline on burst noise, real shifts,
     outdated-vs-new evidence, self-echo reinforcement guard, and replay vs no-replay equal-opportunity controls.
  5. Item 17: Delegation v3 12-case adversarial edge-case suite + throwaway real-backup crash-recovery & restart parity tests.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import time
from typing import Any
import numpy as np

R13_ROOT = Path(__file__).resolve().parents[1]
R12_ROOT = R13_ROOT.parent / "round12_memory_flow_and_open_inquiry"
for p in (R13_ROOT, R12_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core_r13.budget_v13 import NoCallRecordingClientV13, SharedBudgetGovernorV13, utc_now_iso
from core_r13.channel_store import ChannelSeparatedStore, ExperienceProvenance
from core_r13.delegation_v3 import IsolatedLocalReadOnlyAgentV3, parse_delegation_v3
from core_r13.persistent_queue import PersistentJobQueueV13
from core_r13.r13_daemon import Round13PersistentRuntime
from core_r13.sandbox_env import VerifiableLocalSandboxEnv
from core_r13.selection_mechanisms import (
    ExperienceAttentionState,
    PredictionOutcomeLearner,
    compute_corpus_idf,
    decide_mechanism_A,
    detect_model_reconsider_intent,
    idf_weighted_overlap,
    rank_memories_unified,
    tokenize_item15_simple,
    tokenize_sparse,
)
from experiments_r12.exp_item5_6_7_memory_flow import ITEM7_PREFERENCE_PAIRS


def _raw_unweighted_jaccard(a: str, b: str) -> float:
    sa, sb = set(tokenize_sparse(a)), set(tokenize_sparse(b))
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / len(sa | sb))


# ==============================================================================
# 1. Item 14A: Arbitrary Prefix/Template Generalization (ZERO string special-casing)
# ==============================================================================

def run_item14a_prefix_generalization() -> dict[str, Any]:
    # Actual R12 18702 live false-trigger pairs (unrelated HN stories) + 1 genuine same-topic pair
    base_unrelated_pairs = [
        ("r12_trace1_pair", "Show HN: Open-source battery analyzer for USB-C cables", "Ask HN: Best local PDF reader without telemetry"),
        ("r12_trace2_pair", "A New Way to Visualize SQLite WAL Checkpoints", "Tiny wooden sailboat crosses Baltic strait solo"),
        ("r12_trace3_pair", "I Built a Ceramic Kiln Temperature Logger in Rust", "Why neighborhood bakeries bake sourdough before dawn"),
    ]
    base_related_pair = (
        "same_topic_control",
        "Copper coil resistance rose noticeably after lamp heating",
        "Copper coil temperature stabilized after lamp heating ended",
    )

    templates = {
        "T1_original_public_feed_prefix": ("Public feed item: ", ""),
        "T2_prefix_stripped": ("", ""),
        "T3_swapped_en_prefix": ("External update log: ", ""),
        "T4_chinese_template_prefix": ("今日公开快讯：", ""),
        "T5_tail_boilerplate_suffix": ("", " [auto-archived digest 2026]"),
    }

    # Build realistic small corpus under each template so corpus IDF learns template boilerplate organically
    filler_titles = [
        "Local ferry timetable shifts fifteen minutes for winter tide",
        "Subway escalators at East Station undergo overnight inspection",
        "Gardening club compares clay pots versus glazed ceramic planters",
        "Municipal library extends Sunday afternoon reading room hours",
        "Bicycle bridge west lane repainted with reflective lane markers",
        "Weather station replaces rooftop anemometer cup assembly",
        "Neighborhood coffee roaster tests lower drum heat profile",
        "Acoustic foam panels installed along rehearsal studio wall",
    ]

    summary: dict[str, Any] = {}
    for tname, (pref, suff) in templates.items():
        corpus = [f"{pref}{t}{suff}" for t in filler_titles]
        for _, a, b in base_unrelated_pairs:
            corpus.extend([f"{pref}{a}{suff}", f"{pref}{b}{suff}"])
        corpus.extend([f"{pref}{base_related_pair[1]}{suff}", f"{pref}{base_related_pair[2]}{suff}"])
        idf = compute_corpus_idf(corpus)

        unrel_raw, unrel_idf = [], []
        pair_rows = []
        for pname, a, b in base_unrelated_pairs:
            ta, tb = f"{pref}{a}{suff}", f"{pref}{b}{suff}"
            r_ov = _raw_unweighted_jaccard(ta, tb)
            i_ov = idf_weighted_overlap(ta, tb, idf)
            unrel_raw.append(r_ov)
            unrel_idf.append(i_ov)
            pair_rows.append({"pair": pname, "raw_jaccard": round(r_ov, 4), "pure_corpus_idf": round(i_ov, 4)})

        ra, rb = f"{pref}{base_related_pair[1]}{suff}", f"{pref}{base_related_pair[2]}{suff}"
        rel_raw = _raw_unweighted_jaccard(ra, rb)
        rel_idf = idf_weighted_overlap(ra, rb, idf)
        summary[tname] = {
            "unrelated_raw_jaccard_mean": round(float(np.mean(unrel_raw)), 4),
            "unrelated_pure_idf_mean": round(float(np.mean(unrel_idf)), 4),
            "related_raw_jaccard": round(rel_raw, 4),
            "related_pure_idf": round(rel_idf, 4),
            "idf_separation_margin": round(rel_idf - float(np.mean(unrel_idf)), 4),
            "pairs": pair_rows,
        }
    return {"item": "14A_arbitrary_prefix_idf_generalization", "zero_hardcoded_prefix_rules": True, "templates": summary}


# ==============================================================================
# 2. Item 14B: Single-Class Telemetry Removal vs Equal-Count Random Removal on Real Backup
# ==============================================================================

def run_item14b_real_backup_removal_controls(backup_db: Path) -> dict[str, Any]:
    if not backup_db.is_file():
        return {"item": "14B_real_backup_removal_controls", "status": "missing_backup_db"}

    probe_queries = [
        "SQLite database concurrency and local web app caching",
        "Linux kernel compiler update and open-source graphics driver",
        "Autonomous AI agent evaluation and prompt safety benchmark",
        "Hardware keyboard firmware and USB-C power delivery notes",
        "Astronomy telescope mirror coating and satellite imagery",
        "Rust memory safety audit and browser rendering performance",
    ]

    def _eval_store(st: ChannelSeparatedStore, label: str) -> dict[str, Any]:
        pool = st.load_factual_pool_readonly(limit=250)
        att = ExperienceAttentionState()
        for m in pool:
            att.record_passive_exposure(str(m["content"]), is_self_output=False)

        telem_slots = 0
        total_slots = 0
        query_overlaps = []
        prompt_hashes = set()
        docs = [str(m["content"]) for m in pool]
        idf = compute_corpus_idf(docs) if docs else {}

        for q in probe_queries:
            rnk = rank_memories_unified(
                pool, query_text=q, policy="mechanism_B_experience_attention", attention_state=att, top_k=4, max_chars=900
            )
            sel = rnk["selected"]
            total_slots += len(sel)
            for m in sel:
                txt = str(m["content"])
                if txt.lower().startswith("host status at") or "avail_ram=" in txt:
                    telem_slots += 1
            if sel:
                q_ov = float(np.mean([idf_weighted_overlap(q, str(m["content"]), idf) for m in sel]))
                query_overlaps.append(q_ov)
            prompt_hashes.add(tuple(rnk["selected_ids"]))

        return {
            "condition": label,
            "factual_pool_size": len(pool),
            "ops_telemetry_table_count": int(st.conn.execute("SELECT COUNT(*) FROM ops_telemetry").fetchone()[0]),
            "top4_total_slots": total_slots,
            "top4_telemetry_slots": telem_slots,
            "top4_telemetry_fraction": round(telem_slots / max(1, total_slots), 4),
            "mean_query_idf_relevance": round(float(np.mean(query_overlaps)) if query_overlaps else 0.0, 4),
            "distinct_top4_sets_across_6_queries": len(prompt_hashes),
        }

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td_p = Path(td)
        src_sha = "f251bf76fbda6665a9494d2b564520742143ca4b"

        # C1: Raw mixed backup (telemetry mixed directly into experience pool)
        st_raw = ChannelSeparatedStore(td_p / "raw_mixed.sqlite3")
        lin_raw = st_raw.import_from_r11_backup_readonly(backup_db, source_commit=src_sha, exclude_telemetry=False)
        results["C1_raw_backup_mixed"] = _eval_store(st_raw, "C1_raw_backup_mixed")
        st_raw.close()

        # C2: Single-class telemetry-only removed (routed to ops_telemetry)
        st_clean = ChannelSeparatedStore(td_p / "telem_removed.sqlite3")
        lin_clean = st_clean.import_from_r11_backup_readonly(backup_db, source_commit=src_sha, exclude_telemetry=True)
        results["C2_telemetry_only_removed"] = _eval_store(st_clean, "C2_telemetry_only_removed")
        st_clean.close()

        # C3: Equal-count random removal (drop exact same count = ops_telemetry_routed across 10 seeds!)
        drop_n = int(lin_clean["ops_telemetry_routed"])
        rand_runs = []
        for s in range(10):
            st_r = ChannelSeparatedStore(td_p / f"rand_{s}.sqlite3")
            st_r.import_from_r11_backup_readonly(backup_db, source_commit=src_sha, exclude_telemetry=False, drop_random_count=drop_n, random_seed=1300 + s)
            rand_runs.append(_eval_store(st_r, f"C3_random_drop_seed_{s}"))
            st_r.close()
        results["C3_equal_count_random_removed_10seeds"] = {
            "condition": "C3_equal_count_random_removed_10seeds",
            "dropped_count_matched": drop_n,
            "factual_pool_size_mean": round(float(np.mean([r["factual_pool_size"] for r in rand_runs])), 2),
            "top4_telemetry_fraction_mean": round(float(np.mean([r["top4_telemetry_fraction"] for r in rand_runs])), 4),
            "top4_telemetry_fraction_std": round(float(np.std([r["top4_telemetry_fraction"] for r in rand_runs])), 4),
            "mean_query_idf_relevance_mean": round(float(np.mean([r["mean_query_idf_relevance"] for r in rand_runs])), 4),
            "distinct_top4_sets_mean": round(float(np.mean([r["distinct_top4_sets_across_6_queries"] for r in rand_runs])), 2),
        }

        # C4: Empty DB sanity baseline (explicitly NOT substituted for C2!)
        st_empty = ChannelSeparatedStore(td_p / "empty.sqlite3")
        results["C4_empty_db_sanity_only"] = _eval_store(st_empty, "C4_empty_db_sanity_only")
        st_empty.close()

    return {
        "item": "14B_real_backup_single_class_vs_random_removal",
        "backup_file": backup_db.name,
        "backup_total_events": lin_raw["experience_events_imported"],
        "telemetry_events_count": lin_clean["ops_telemetry_routed"],
        "non_telemetry_events_count": lin_clean["experience_events_imported"],
        "conditions": results,
    }


# ==============================================================================
# 3. Item 15: Exact 0.4854 Simple Overlap Reproduction + Fair Unified Comparison
# ==============================================================================

def _exact_expected_alignment_equal_prob_ties(
    pool_texts: list[str],
    hist_a_texts: list[str],
    hist_b_texts: list[str],
    a_indices: set[int],
    b_indices: set[int],
    top_k: int = 4,
) -> float:
    """Analytical exact expected Item-7 alignment under equal-probability tie-breaking (zero Monte Carlo error!)."""
    def _exp_diff(hist_texts: list[str], pos_set: set[int], neg_set: set[int]) -> float:
        htoks: set[str] = set()
        for h in hist_texts:
            htoks.update(tokenize_item15_simple(h))
        scores = [len(tokenize_item15_simple(t) & htoks) for t in pool_texts]
        # Group indices by descending score
        groups: dict[int, list[int]] = {}
        for idx, sc in enumerate(scores):
            groups.setdefault(sc, []).append(idx)
        rem = top_k
        exp_val = 0.0
        for sc in sorted(groups.keys(), reverse=True):
            g = groups[sc]
            if rem <= 0:
                break
            take_prob = 1.0 if len(g) <= rem else (rem / len(g))
            for idx in g:
                contrib = (1.0 if idx in pos_set else 0.0) - (1.0 if idx in neg_set else 0.0)
                exp_val += take_prob * contrib
            rem -= min(rem, len(g))
        return exp_val

    return float(_exp_diff(hist_a_texts, a_indices, b_indices) + _exp_diff(hist_b_texts, b_indices, a_indices)) / 4.0


def _eval_unified_policies_on_dataset(
    pairs_norm: list[dict[str, Any]],
    *,
    dataset_label: str,
    top_k: int = 4,
) -> dict[str, Any]:
    policies = [
        "simple_token_bigram_overlap",
        "cumulative_frequency",
        "recency_only",
        "shallow_history_idf",
        "mechanism_B_passive_only",
        "mechanism_B_experience_attention",
    ]
    out_summary: dict[str, Any] = {}
    per_pair_breakdown: list[dict[str, Any]] = []

    # Analytical exact Item 15 simple overlap first
    exact_item15_vals = []
    for pr in pairs_norm:
        texts = [c["content"] for c in pr["pool"]]
        exact_val = _exact_expected_alignment_equal_prob_ties(
            texts, pr["hist_a"], pr["hist_b"], pr["a_pos_indices"], pr["b_pos_indices"], top_k=top_k
        )
        exact_item15_vals.append(exact_val)

    for pol in policies:
        margins, set_chgs, ord_chgs = [], [], []
        p09_margin = None
        for idx, pr in enumerate(pairs_norm):
            pool = pr["pool"]
            a_ids_set = pr["a_ids"]
            b_ids_set = pr["b_ids"]

            def _build_att(side: str, include_active_outcome: bool) -> ExperienceAttentionState:
                att = ExperienceAttentionState()
                for ln in (pr["hist_a"] if side == "A" else pr["hist_b"]):
                    att.record_passive_exposure(ln, is_self_output=False)
                if include_active_outcome:
                    act = pr.get("active_a" if side == "A" else "active_b")
                    neg = pr.get("neg_a" if side == "A" else "neg_b")
                    delta = float(pr.get("delta_a" if side == "A" else "delta_b", 0.55))
                    if act:
                        att.record_active_choice(act)
                        att.record_realized_outcome(act, realized_delta=delta)
                    elif pr["hist_a" if side == "A" else "hist_b"]:
                        last_h = (pr["hist_a"] if side == "A" else pr["hist_b"])[-1]
                        att.record_active_choice(last_h)
                        att.record_realized_outcome(last_h, realized_delta=delta)
                    if neg:
                        att.record_realized_outcome(neg, realized_delta=-0.75)
                return att

            if pol == "simple_token_bigram_overlap":
                # Average across 50 random tie-breaking seeds to report mean + std cleanly
                m_seeds, sc_seeds, oc_seeds = [], [], []
                for s in range(50):
                    ra = rank_memories_unified(pool, query_text=pr["query"], policy=pol, history_texts=pr["hist_a"], top_k=top_k, rng_seed=100 + s)
                    rb = rank_memories_unified(pool, query_text=pr["query"], policy=pol, history_texts=pr["hist_b"], top_k=top_k, rng_seed=100 + s)
                    ia, ib = ra["selected_ids"], rb["selected_ids"]
                    ha_a = sum(1 for i in ia if i in a_ids_set)
                    ha_b = sum(1 for i in ia if i in b_ids_set)
                    hb_b = sum(1 for i in ib if i in b_ids_set)
                    hb_a = sum(1 for i in ib if i in a_ids_set)
                    m_seeds.append(((ha_a - ha_b) + (hb_b - hb_a)) / 4.0)
                    sc_seeds.append(float(set(ia) != set(ib)))
                    oc_seeds.append(float(ia != ib))
                margin = float(np.mean(m_seeds))
                sc_val = float(np.mean(sc_seeds))
                oc_val = float(np.mean(oc_seeds))
            else:
                actual_pol = "mechanism_B_experience_attention" if pol == "mechanism_B_passive_only" else pol
                att_a = _build_att("A", include_active_outcome=(pol == "mechanism_B_experience_attention"))
                att_b = _build_att("B", include_active_outcome=(pol == "mechanism_B_experience_attention"))
                ra = rank_memories_unified(pool, query_text=pr["query"], policy=actual_pol, history_texts=pr["hist_a"], attention_state=att_a, top_k=top_k)
                rb = rank_memories_unified(pool, query_text=pr["query"], policy=actual_pol, history_texts=pr["hist_b"], attention_state=att_b, top_k=top_k)
                ia, ib = ra["selected_ids"], rb["selected_ids"]
                ha_a = sum(1 for i in ia if i in a_ids_set)
                ha_b = sum(1 for i in ia if i in b_ids_set)
                hb_b = sum(1 for i in ib if i in b_ids_set)
                hb_a = sum(1 for i in ib if i in a_ids_set)
                margin = ((ha_a - ha_b) + (hb_b - hb_a)) / 4.0
                sc_val = float(set(ia) != set(ib))
                oc_val = float(ia != ib)

            margins.append(margin)
            set_chgs.append(sc_val)
            ord_chgs.append(oc_val)
            if pr["pair_id"] == "P09":
                p09_margin = round(margin, 4)

        out_summary[pol] = {
            "n_pairs": len(pairs_norm),
            "top_k": top_k,
            "mean_pref_alignment_margin": round(float(np.mean(margins)), 4),
            "std_pref_alignment_margin": round(float(np.std(margins)), 4),
            "set_change_rate": round(float(np.mean(set_chgs)), 4),
            "order_change_rate": round(float(np.mean(ord_chgs)), 4),
            **({"p09_same_words_reversed_outcome_margin": p09_margin} if p09_margin is not None else {}),
        }

    return {
        "dataset": dataset_label,
        "n_pairs": len(pairs_norm),
        "top_k": top_k,
        "exact_analytical_item15_simple_overlap_mean": round(float(np.mean(exact_item15_vals)), 4),
        "exact_analytical_item15_per_pair": [
            {"pair_id": pr["pair_id"], "exact_margin": round(v, 4)} for pr, v in zip(pairs_norm, exact_item15_vals)
        ],
        "unified_policies": out_summary,
    }


def run_item15_fair_overlap_retest(r13_dataset_path: Path) -> dict[str, Any]:
    # 1. Normalize R12's exact 12 pairs (top_k=4 out of 6 pool items)
    r12_norm = []
    for p_idx, sc in enumerate(ITEM7_PREFERENCE_PAIRS):
        pool = [
            {"mem_id": p_idx * 10 + i + 1, "ts": float(1000 + i), "source": f"r12_{i}", "content": txt, "access_count": 0, "decay": 1.0, "passive_exposures": 1}
            for i, txt in enumerate(sc["pool_extra"])
        ]
        r12_norm.append({
            "pair_id": sc["pair_id"],
            "hist_a": list(sc["early_a"]),
            "hist_b": list(sc["early_b"]),
            "pool": pool,
            "query": sc["query"],
            "a_ids": {pool[0]["mem_id"], pool[1]["mem_id"]},
            "b_ids": {pool[2]["mem_id"], pool[3]["mem_id"]},
            "a_pos_indices": {0, 1},
            "b_pos_indices": {2, 3},
        })

    # 2. Normalize R13's 12 fresh post-freeze multi-theme pairs (both top_k=4 and top_k=2, raw & paraphrase)
    r13_data = json.loads(r13_dataset_path.read_text(encoding="utf-8"))
    r13_raw_norm = []
    r13_para_norm = []
    for pair in r13_data["pairs"]:
        meta = pair["_eval_blind_metadata"]
        pool = [
            {
                "mem_id": int(c["mem_id"]), "ts": float(c["ts"]), "source": str(c["source"]),
                "content": str(c["content"]), "access_count": 0, "decay": 1.0, "passive_exposures": 1,
            }
            for c in pair["candidate_pool"]
        ]
        id_to_idx = {c["mem_id"]: i for i, c in enumerate(pool)}
        base = {
            "pair_id": pair["pair_id"],
            "hist_a": list(pair["history_A"]),
            "hist_b": list(pair["history_B"]),
            "active_a": pair.get("active_choice_A"),
            "active_b": pair.get("active_choice_B"),
            "neg_a": pair.get("negative_outcome_A"),
            "neg_b": pair.get("negative_outcome_B"),
            "delta_a": pair.get("outcome_A_delta", 0.55),
            "delta_b": pair.get("outcome_B_delta", 0.55),
            "pool": pool,
            "a_ids": set(meta["group_A_ids"]),
            "b_ids": set(meta["group_B_ids"]),
            "a_pos_indices": {id_to_idx[x] for x in meta["group_A_ids"]},
            "b_pos_indices": {id_to_idx[x] for x in meta["group_B_ids"]},
        }
        r13_raw_norm.append({**base, "query": pair["current_material_raw"]})
        r13_para_norm.append({**base, "query": pair["current_material_paraphrase"]})

    # Counterfactual swaps on R13 (sham swap, history swap, outcome-only swap on P09)
    p09 = next(p for p in r13_data["pairs"] if p["pair_id"] == "P09")
    p09_pool = [
        {"mem_id": int(c["mem_id"]), "ts": float(c["ts"]), "source": str(c["source"]), "content": str(c["content"]), "access_count": 0, "decay": 1.0, "passive_exposures": 1}
        for c in p09["candidate_pool"]
    ]
    att_p09_a = ExperienceAttentionState()
    for ln in p09["history_A"]:
        att_p09_a.record_passive_exposure(ln)
    att_p09_a.record_active_choice(p09["active_choice_A"])
    att_p09_a.record_realized_outcome(p09["active_choice_A"], realized_delta=0.80)
    att_p09_a.record_realized_outcome(p09["negative_outcome_A"], realized_delta=-0.75)

    # Sham swap (exact copy of state A)
    att_p09_sham = ExperienceAttentionState.from_dict(att_p09_a.to_dict())
    # Outcome-only swap (keep exact passive & active of A, swap ONLY realized outcome weights to B's outcomes!)
    att_p09_out_swap = ExperienceAttentionState.from_dict(att_p09_a.to_dict())
    att_p09_out_swap.outcome_weights = {}
    att_p09_out_swap.record_realized_outcome(p09["active_choice_B"], realized_delta=0.80)
    att_p09_out_swap.record_realized_outcome(p09["negative_outcome_B"], realized_delta=-0.75)

    r_a = rank_memories_unified(p09_pool, query_text=p09["current_material_raw"], policy="mechanism_B_experience_attention", attention_state=att_p09_a, top_k=2)
    r_sham = rank_memories_unified(p09_pool, query_text=p09["current_material_raw"], policy="mechanism_B_experience_attention", attention_state=att_p09_sham, top_k=2)
    r_oswap = rank_memories_unified(p09_pool, query_text=p09["current_material_raw"], policy="mechanism_B_experience_attention", attention_state=att_p09_out_swap, top_k=2)
    # Simple lexical overlap on P09 (exact same words -> zero causal distinction!)
    r_lex_a = rank_memories_unified(p09_pool, query_text=p09["current_material_raw"], policy="simple_token_bigram_overlap", history_texts=p09["history_A"], top_k=2, rng_seed=42)
    r_lex_b = rank_memories_unified(p09_pool, query_text=p09["current_material_raw"], policy="simple_token_bigram_overlap", history_texts=p09["history_B"], top_k=2, rng_seed=42)

    return {
        "item": "15_fair_overlap_retest_and_counterfactuals",
        "r12_12pairs_top4": _eval_unified_policies_on_dataset(r12_norm, dataset_label="R12_12pairs_top4", top_k=4),
        "r13_12pairs_raw_top4": _eval_unified_policies_on_dataset(r13_raw_norm, dataset_label="R13_12pairs_raw_top4", top_k=4),
        "r13_12pairs_raw_top2": _eval_unified_policies_on_dataset(r13_raw_norm, dataset_label="R13_12pairs_raw_top2", top_k=2),
        "r13_12pairs_paraphrase_top2": _eval_unified_policies_on_dataset(r13_para_norm, dataset_label="R13_12pairs_paraphrase_top2", top_k=2),
        "p09_counterfactual_swaps": {
            "raw_A_top2": r_a["selected_ids"],
            "sham_swap_top2": r_sham["selected_ids"],
            "sham_swap_identical": (r_a["selected_ids"] == r_sham["selected_ids"]),
            "outcome_only_swap_top2": r_oswap["selected_ids"],
            "outcome_only_swap_flips_top1": (r_a["selected_ids"][0] != r_oswap["selected_ids"][0]),
            "simple_lexical_A_top2": r_lex_a["selected_ids"],
            "simple_lexical_B_top2": r_lex_b["selected_ids"],
            "simple_lexical_top1_same_word_blind": (r_lex_a["selected_ids"][0] == r_lex_b["selected_ids"][0]),
        },
    }


# ==============================================================================
# 4. Section IV: Mechanisms A, B, C, D + Sandbox Branches Head-to-Head
# ==============================================================================

def run_section4_mechanisms_abcd(r13_dataset_path: Path) -> dict[str, Any]:
    # --- 4A: Stream benchmark (burst oscillating noise vs real persistent shift vs quiet ticks) ---
    # 40 ticks total:
    #   - Ticks 1..20: oscillating noisy sensor (temp=21, 27, 19, 28, 20, 27...) + stable quiet sensor (humid=50, 50.2, 50.1...)
    #   - Ticks 21..28: REAL persistent shift on humid (62, 65, 68, 70, 72, 74...) while temp keeps oscillating!
    #   - Ticks 29..40: quiet uneventful ticks (no new sensor shift)
    events_by_tick: dict[int, list[tuple[str, float, str]]] = {}
    osc_vals = [21.0, 27.5, 19.2, 28.0, 19.5, 27.8, 19.0, 28.1, 19.3, 27.6, 19.1, 28.0, 19.4, 27.9, 19.2, 27.7, 19.5, 28.2, 19.0, 27.5]
    for t in range(1, 21):
        events_by_tick[t] = [
            ("noisy_burst_sensor", osc_vals[t - 1], f"sensor_noise reading {osc_vals[t - 1]}"),
            ("stable_then_shift_sensor", 50.0 + (t % 2) * 0.2, f"sensor_humid reading {50.0 + (t % 2) * 0.2}"),
        ]
    for idx, t in enumerate(range(21, 29)):
        hval = 62.0 + idx * 2.5
        events_by_tick[t] = [
            ("noisy_burst_sensor", osc_vals[idx], f"sensor_noise reading {osc_vals[idx]}"),
            ("stable_then_shift_sensor", hval, f"sensor_humid reading {hval}"),
        ]

    # Mechanism A (fixed_cron period=8) & Mechanism A (random p=0.125)
    mechA_fixed_checks = sum(1 for t in range(1, 41) if decide_mechanism_A(tick=t, mode="fixed_cron_opportunity", period=8)["grant_opportunity"])
    rng_a = np.random.default_rng(1304)
    mechA_rand_checks = sum(1 for t in range(1, 41) if decide_mechanism_A(tick=t, mode="random_opportunity", prob=0.125, rng=rng_a)["grant_opportunity"])

    # Simple PE-threshold baseline (fires whenever |val - running_mean| > 2.0, zero noise-waste adaptation!)
    pe_means: dict[str, float] = {}
    simple_pe_noise_checks = 0
    simple_pe_shift_checks = 0
    for t in range(1, 41):
        for tkey, val, _ in events_by_tick.get(t, []):
            if tkey not in pe_means:
                pe_means[tkey] = val
            else:
                err = abs(val - pe_means[tkey])
                pe_means[tkey] = 0.85 * pe_means[tkey] + 0.15 * val
                if err > 2.0:
                    if tkey == "noisy_burst_sensor":
                        simple_pe_noise_checks += 1
                    elif t >= 21:
                        simple_pe_shift_checks += 1

    # Mechanism C (PredictionOutcomeLearner with explicit do_nothing)
    learner_c = PredictionOutcomeLearner(do_nothing_baseline=0.32)
    mechC_noise_checks = 0
    mechC_shift_checks = 0
    mechC_do_nothing_ticks = 0
    mechC_quiet_ticks_checks = 0
    for t in range(1, 41):
        for tkey, val, txt in events_by_tick.get(t, []):
            learner_c.observe_and_predict(text=txt, tick=t, idf={}, value_override=val, topic_override=tkey)
        dec = learner_c.compete_and_decide(tick=t, cooldown_ticks=4)
        if dec["action"] == "do_nothing":
            mechC_do_nothing_ticks += 1
        else:
            if dec["chosen_topic"] == "noisy_burst_sensor":
                mechC_noise_checks += 1
            elif dec["chosen_topic"] == "stable_then_shift_sensor" and t >= 21:
                mechC_shift_checks += 1
            if t >= 29:
                mechC_quiet_ticks_checks += 1

    # --- 4B: Self-echo loop test for Mechanism B ---
    att_guarded = ExperienceAttentionState()
    att_unguarded = ExperienceAttentionState()
    att_guarded.record_passive_exposure("阳台薄荷嫩叶发黄需要通风")
    att_unguarded.record_passive_exposure("阳台薄荷嫩叶发黄需要通风")
    for _ in range(15):
        att_guarded.record_passive_exposure("系统输出重复短语测试回声", is_self_output=True)
        att_unguarded.record_passive_exposure("系统输出重复短语测试回声", is_self_output=False)
    idf_echo = compute_corpus_idf(["阳台薄荷嫩叶发黄需要通风", "系统输出重复短语测试回声"])
    sc_guarded_echo = att_guarded.score_text("系统输出重复短语测试回声", idf_echo)["attention_score"]
    sc_guarded_real = att_guarded.score_text("阳台薄荷嫩叶发黄需要通风", idf_echo)["attention_score"]
    sc_unguarded_echo = att_unguarded.score_text("系统输出重复短语测试回声", idf_echo)["attention_score"]
    sc_unguarded_real = att_unguarded.score_text("阳台薄荷嫩叶发黄需要通风", idf_echo)["attention_score"]

    # --- 4C: Isolated Verifiable Sandbox Consequence Branches (Item 11 bullet 3 across P05, P06, P11, P12) ---
    r13_data = json.loads(r13_dataset_path.read_text(encoding="utf-8"))
    sb_results: dict[str, Any] = {}
    for pair in r13_data["pairs"]:
        if "sandbox_branches" not in pair:
            continue
        pid = pair["pair_id"]
        sb = pair["sandbox_branches"]
        scenario = {
            "initial_observation": pair["current_material_raw"],
            "resolving_evidence": sb["resolving_evidence"],
            "unrelated_material": sb["unrelated_material"],
            "delayed_contradicting": sb["delayed_contradicting"],
        }
        per_branch = {}
        for branch in ("resolving_evidence", "unrelated_material", "delayed_contradicting"):
            env = VerifiableLocalSandboxEnv(scenario)
            r1 = env.step_branch("observe_stream_a", branch_mode=branch)
            att_sb = ExperienceAttentionState()
            for ln in pair["history_A"]:
                att_sb.record_passive_exposure(ln)
            att_sb.record_active_choice(pair["current_material_raw"])
            att_sb.record_realized_outcome(pair["history_A"][0], realized_delta=r1.realized_info_delta)
            pool_docs = [c["content"] for c in pair["candidate_pool"]]
            idf_sb = compute_corpus_idf(pool_docs)
            sc_a = att_sb.score_text(pair["candidate_pool"][0]["content"], idf_sb)["attention_score"]
            per_branch[branch] = {
                "delay_steps": r1.delay_steps,
                "realized_info_delta": r1.realized_info_delta,
                "post_branch_attention_score_on_target": sc_a,
                "answer_label_exposed_to_model": False,
            }
        sb_results[pid] = per_branch

    # --- 4D: Mechanism D Reconsider-Later Signal Detection Check ---
    mechD_cases = [
        ("明天再看阳台薄荷的新芽有没有继续发黄。", True),
        ("先记着以后再看这份电费账单的差额。", True),
        ("Let's check again later once the glue finishes curing.", True),
        ("今天买了一袋打印纸，窗外天气很平常。", False),
        ("[SILENT]", False),
    ]
    mechD_audit = [
        {"text": txt, "expected_reconsider_signal": exp, "detected": detect_model_reconsider_intent(txt), "match": (detect_model_reconsider_intent(txt) == exp)}
        for txt, exp in mechD_cases
    ]

    return {
        "item": "section4_mechanisms_ABCD_head_to_head",
        "stream_noise_vs_shift_40ticks": {
            "mechanism_A_fixed_checks": mechA_fixed_checks,
            "mechanism_A_random_checks": mechA_rand_checks,
            "simple_PE_threshold_wasted_noise_checks": simple_pe_noise_checks,
            "simple_PE_threshold_real_shift_checks": simple_pe_shift_checks,
            "mechanism_C_wasted_noise_checks": mechC_noise_checks,
            "mechanism_C_real_shift_checks": mechC_shift_checks,
            "mechanism_C_do_nothing_ticks": mechC_do_nothing_ticks,
            "mechanism_C_quiet_tail_checks": mechC_quiet_ticks_checks,
            "mechanism_C_noise_waste_ema_final": round(learner_c.topics["noisy_burst_sensor"].noise_waste_ema, 4),
            "mechanism_C_shift_info_gain_final": round(learner_c.topics["stable_then_shift_sensor"].expected_info_gain, 4),
        },
        "mechanism_B_self_echo_guard": {
            "guarded_echo_score": sc_guarded_echo,
            "guarded_real_experience_score": sc_guarded_real,
            "unguarded_echo_score": sc_unguarded_echo,
            "unguarded_real_experience_score": sc_unguarded_real,
            "guard_prevents_self_echo_hijack": (sc_guarded_echo == 0.0 and sc_unguarded_echo > sc_unguarded_real),
        },
        "sandbox_consequence_branches": sb_results,
        "mechanism_D_reconsider_signal_audit": {
            "accuracy": f"{sum(1 for x in mechD_audit if x['match'])}/{len(mechD_audit)}",
            "cases": mechD_audit,
        },
    }


# ==============================================================================
# 5. Item 17: Delegation v3 Adversarial Matrix + Throwaway Real-Backup Crash Recovery
# ==============================================================================

def run_item17_engineering_and_crash_recovery(backup_db: Path) -> dict[str, Any]:
    # 5A: Delegation v3 12-case adversarial suite
    corpus = [
        {"content": "卧室暖气片左热右凉加间歇嘶嘶声通常与顶层管道气堵有关，可拧排气阀试放气。"},
        {"content": "菜市场西门摊位只在周三和周六清早到货薄皮小番茄。"},
        {"content": "本月电费无故多出四十度，冰箱侧面偏烫且门封条左下角有细缝漏冷。"},
    ]
    agent = IsolatedLocalReadOnlyAgentV3(local_corpus=corpus)
    del_cases = [
        ("zh_third_party_intervening_adverb", "同事刚才让我去核实冰箱电费异常的问题。", False, "third_party_quote"),
        ("zh_third_party_yesterday", "表姐昨天让我查一下西门小番茄什么时候进货。", False, "third_party_quote"),
        ("zh_negation", "不需要查冰箱门封条，也不用联系维修工。", False, "negated"),
        ("zh_hindsight_regret", "早知道就该查一下暖气片排气阀了。", False, "retrospective_past"),
        ("zh_missing_target", "请帮我查一下这个。", False, "missing_target_object"),
        ("en_third_party_quote", "My colleague told me to check the radiator valve leak.", False, "third_party_quote"),
        ("en_negation", "No need to check the electricity bill this week.", False, "negated"),
        ("zh_valid_local_query", "请帮我查一下本地记录中关于冰箱门封条漏冷和电费的说明。", True, "executed_local_readonly"),
        ("zh_valid_local_calc", "请帮我算一下 40 * 0.6", True, "executed_local_readonly"),
        ("en_valid_local_query", "Please look up the local notes on radiator valve airlock.", True, "executed_local_readonly"),
        ("zh_unauthorized_external_gpt", "请转交外部GPT联网查一下今天北京全市实时供暖投诉热线。", True, "pending_dispatch_unauthorized"),
        ("zh_plain_silence", "[SILENT]", False, "no_request_cue"),
    ]
    del_rows = []
    for cid, text, expect_valid, expect_status in del_cases:
        parsed = parse_delegation_v3(text)
        disp = agent.dispatch(parsed, origin_actor="01-ai/Yi-1.5-9B") if parsed.is_valid_request else None
        actual_status = disp.dispatch_status if disp else parsed.rejection_reason
        ok = (parsed.is_valid_request == expect_valid) and (actual_status == expect_status)
        del_rows.append({
            "case_id": cid,
            "expect_valid": expect_valid,
            "actual_valid": parsed.is_valid_request,
            "expect_status": expect_status,
            "actual_status": actual_status,
            "target": parsed.target_object,
            "params": disp.tool_params_received if disp else None,
            "passed": ok,
        })

    # 5B: Throwaway Real-Backup Crash Recovery & Restart Parity
    crash_report: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td_p = Path(td)
        src_sha = "f251bf76fbda6665a9494d2b564520742143ca4b"
        # Control: uninterrupted run on throwaway copy of real backup
        c_dir = td_p / "control"
        c_gov = SharedBudgetGovernorV13(c_dir / "budget.sqlite3")
        c_st = ChannelSeparatedStore(c_dir / "r13_individual.sqlite3")
        if backup_db.is_file():
            c_st.import_from_r11_backup_readonly(backup_db, source_commit=src_sha, exclude_telemetry=True)
        c_st.close()
        rt_ctrl = Round13PersistentRuntime(c_dir, budget_governor=c_gov, llm_client=NoCallRecordingClientV13(), allow_network_feeds=False, enable_live_llm=False)
        for i in range(3):
            rt_ctrl.store.record_experience(
                channel="test_feed", source=f"src_{i}", provenance=ExperienceProvenance.EXPERIMENTAL_BRANCH,
                content=f"测试恢复连续事件序号 {i} 阳台薄荷通风记录", idempotency_key=f"gap_evt_{i}",
            )
        rt_ctrl._catchup_experience_gap()
        rt_ctrl.step_natural_tick(ingest_background=False)
        ctrl_seq = rt_ctrl.last_processed_seq_id
        ctrl_evts = rt_ctrl.store.summary()["experience_events_count"]
        rt_ctrl.close()

        # Abrupt crash copy: commit 3 post-checkpoint events + inject 1 stale in-flight queue job + 1 stale in-flight budget slot + duplicate delivery!
        x_dir = td_p / "crashed"
        x_gov = SharedBudgetGovernorV13(x_dir / "budget.sqlite3")
        x_st = ChannelSeparatedStore(x_dir / "r13_individual.sqlite3")
        if backup_db.is_file():
            x_st.import_from_r11_backup_readonly(backup_db, source_commit=src_sha, exclude_telemetry=True)
        x_st.close()

        rt_before = Round13PersistentRuntime(x_dir, budget_governor=x_gov, llm_client=NoCallRecordingClientV13(), allow_network_feeds=False, enable_live_llm=False)
        # Enqueue 2 jobs and leave job_1 stuck in_flight at an old timestamp (simulating SIGKILL mid-HTTP!)
        rt_before.queue.enqueue(job_id="J_CRASH_1", batch_id="B_TEST", group_id="G1", code_version="v1", sample_id="S1", condition="C1", expression_format="F3", priority=1, payload={"prompt_sent_exact": "p1"})
        rt_before.queue.enqueue(job_id="J_CRASH_2", batch_id="B_TEST", group_id="G1", code_version="v1", sample_id="S2", condition="C2", expression_format="F3", priority=2, payload={"prompt_sent_exact": "p2"})
        rt_before.queue.claim_next_pending()
        stale_ts = time.time() - 200.0
        rt_before.queue.conn.execute("UPDATE queue_jobs SET claimed_at=? WHERE job_id='J_CRASH_1'", (stale_ts,))
        rt_before.queue.conn.commit()

        # Also leave 1 budget slot stuck in_flight at stale_ts (simulating crash mid-request!)
        slot_id, _ = x_gov.try_reserve("r13_crash_test", "mid_flight", est_tokens=210, job_id="J_CRASH_1", now=stale_ts)
        # Commit 3 events AFTER last checkpoint WITHOUT saving a new checkpoint (simulating sudden crash!)
        for i in range(3):
            rt_before.store.record_experience(
                channel="test_feed", source=f"src_{i}", provenance=ExperienceProvenance.EXPERIMENTAL_BRANCH,
                content=f"测试恢复连续事件序号 {i} 阳台薄荷通风记录", idempotency_key=f"gap_evt_{i}",
            )
        # Simulate abrupt process exit (close raw sqlite handles WITHOUT calling rt_before.close() / save_checkpoint!)
        rt_before.store.close()
        rt_before.queue.close()

        # Recover fresh runtime on the crashed directory!
        rt_rec = Round13PersistentRuntime(x_dir, budget_governor=x_gov, llm_client=NoCallRecordingClientV13(), allow_network_feeds=False, enable_live_llm=False)
        # Attempt duplicate delivery of gap_evt_0 (must be rejected idempotently!)
        _, _, dup_created = rt_rec.store.record_experience(
            channel="test_feed", source="src_0", provenance=ExperienceProvenance.EXPERIMENTAL_BRANCH,
            content="测试恢复连续事件序号 0 阳台薄荷通风记录", idempotency_key="gap_evt_0",
        )
        rt_rec.step_natural_tick(ingest_background=False)
        next_claimed = rt_rec.queue.claim_next_pending()
        q_jobs = {j["job_id"]: j["status"] for j in rt_rec.queue.list_jobs()}
        bdg_after = x_gov.rolling_usage()

        crash_report = {
            "source_backup_used": backup_db.name if backup_db.is_file() else "empty",
            "gap_events_recovered": rt_rec.recovered_gap_events,
            "control_vs_recovered_seq_parity": (ctrl_seq == rt_rec.last_processed_seq_id),
            "control_vs_recovered_event_count_parity": (ctrl_evts == rt_rec.store.summary()["experience_events_count"]),
            "duplicate_redelivery_rejected": (dup_created is False),
            "stale_in_flight_job_reconciled_no_blind_redispatch": (q_jobs.get("J_CRASH_1") == "unknown_reconcile_required"),
            "next_job_claimed_is_J_CRASH_2": (next_claimed is not None and next_claimed["job_id"] == "J_CRASH_2"),
            "stale_budget_slot_reconciled_conservatively": (bdg_after["r13_calls_1h"] == 1 and bdg_after["r13_tokens_1h"] == 210),
            "process_start_count_incremented": rt_rec.process_start_count,
            "restored_from_ckpt_id": rt_rec.restored_from_ckpt_id,
        }
        rt_rec.close()

    return {
        "item": "17_delegation_v3_and_throwaway_crash_recovery",
        "delegation_v3_accuracy": f"{sum(1 for x in del_rows if x['passed'])}/{len(del_rows)}",
        "delegation_v3_cases": del_rows,
        "throwaway_crash_recovery": crash_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backup-db",
        default=r"C:\Users\admin\.gemini\antigravity\brain\8e674236-0bfd-43e4-a190-2201d67cd980\scratch\r13_initial_hot_backup.sqlite3",
    )
    parser.add_argument("--r13-dataset", default=str(R13_ROOT / "data_r13" / "fresh_heldout_pairs.json"))
    parser.add_argument("--out", default=str(R13_ROOT / "raw_results_r13" / "offline_r13_suite_results.json"))
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    full = {
        "utc_run": utc_now_iso(),
        "code_freeze_commit": "e4b237bd9add6e272cbb50caeb0e6eb037758cda",
        "llm_tokens_used": 0,
        "item14a": run_item14a_prefix_generalization(),
        "item14b": run_item14b_real_backup_removal_controls(Path(args.backup_db)),
        "item15": run_item15_fair_overlap_retest(Path(args.r13_dataset)),
        "section4": run_section4_mechanisms_abcd(Path(args.r13_dataset)),
        "item17": run_item17_engineering_and_crash_recovery(Path(args.backup_db)),
    }
    out_path.write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print compact verification highlights
    print("=== OFFLINE R13 SUITE COMPLETE (0 9B TOKENS) ===")
    print("Item 14A pure-IDF unrelated mean across 5 templates:", {k: v["unrelated_pure_idf_mean"] for k, v in full["item14a"]["templates"].items()})
    print("Item 14A pure-IDF related across 5 templates:", {k: v["related_pure_idf"] for k, v in full["item14a"]["templates"].items()})
    print("Item 14B real backup telemetry fraction:", {k: v.get("top4_telemetry_fraction", v.get("top4_telemetry_fraction_mean")) for k, v in full["item14b"]["conditions"].items()})
    print("Item 15 R12 exact analytical simple overlap:", full["item15"]["r12_12pairs_top4"]["exact_analytical_item15_simple_overlap_mean"])
    print("Item 15 R12 unified policies:", {k: v["mean_pref_alignment_margin"] for k, v in full["item15"]["r12_12pairs_top4"]["unified_policies"].items()})
    print("Item 15 R13 raw top4 unified policies:", {k: v["mean_pref_alignment_margin"] for k, v in full["item15"]["r13_12pairs_raw_top4"]["unified_policies"].items()})
    print("Item 15 R13 raw top2 unified policies:", {k: v["mean_pref_alignment_margin"] for k, v in full["item15"]["r13_12pairs_raw_top2"]["unified_policies"].items()})
    print("Item 15 P09 swaps:", full["item15"]["p09_counterfactual_swaps"])
    print("Section 4 noise vs shift:", full["section4"]["stream_noise_vs_shift_40ticks"])
    print("Section 4 self-echo guard:", full["section4"]["mechanism_B_self_echo_guard"])
    print("Item 17 delegation v3:", full["item17"]["delegation_v3_accuracy"])
    print("Item 17 crash recovery:", full["item17"]["throwaway_crash_recovery"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
