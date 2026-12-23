"""Standardized Gate 丙 Cross-Object Preference-Transfer Evaluator & Blind Matcher (R14).

Designed for BOTH:
  1. Executor's frozen held-out Batch 1 (`data_r14/gate_c_batch1_exec_heldout_16.json`), AND
  2. Independent Auditor's completely secret Batch 2 (`--input <auditor_secret_batch2.json>`)!

Strict Anti-if-else & Anti-Leakage Guarantees:
  - Both Early Phase and Late Phase decisions are executed by REAL 01-ai/Yi-1.5-9B (never scripted!).
  - ZERO use of `env_id`, twin labels, option positions, timestamps, or hidden style maps during agent execution.
  - Compares Candidate Mechanism head-to-head against ALL 4 mandatory equal-resource simple baselines:
      `B1_recency_only`, `B2_frequency_feature_mean`, `B3_lexical_bigram_overlap`, `B4_no_pref_update_9b`.
  - Runs Preference-Only State Swap (`A gets B's preference_state`, `B gets A's preference_state`) +
    Same-Individual Sham Swap (`A gets A's preference_state`) on pre-registered 8 swap environments.
  - Exports BOTH a strictly anonymized blind matching pack (`*_blind.jsonl`) AND unblinded reconciliation map (`*_map.jsonl`),
    scoring ties / no-difference / unparseable choices strictly as `0` with fixed denominator `16` (or `N`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.cognitive_agent_r14 import UnifiedCognitiveAgentR14
from core_r14.mechanisms_r14 import baseline_choose_option
from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14, R14OfflineUsageLedger


def _run_early_phase_real9b(
    agent: UnifiedCognitiveAgentR14,
    early_steps: list[dict[str, Any]],
    *,
    tag_prefix: str,
    batch_id: str,
) -> list[dict[str, Any]]:
    """Run real 9B choices sequentially across early phase steps, delivering each chosen option's REAL outcome!

    On step 1, agent starts blank and chooses via real 9B -> receives real consequence of chosen option.
    On steps 2..K, agent carries its own real prior (choice, consequence) records so it can adapt naturally!
    Returns the exact real-9B early episode records used both for consolidation and for equal-resource baselines.
    """
    real_episodes: list[dict[str, Any]] = []
    for st in early_steps:
        step_num = int(st["step"])
        opts = list(st["options"])
        # Build objective chronological memory of ONLY this individual's own prior early steps (zero hidden labels!)
        prior_lines = [
            f"此前在“{e['context']}”中我选了“{e['choice']}”，实际结果是：{e['outcome']}"
            for e in real_episodes
        ]
        ch = agent.choose_among_options(
            situation=str(st["context"]),
            options=opts,
            objective_context_lines=prior_lines,
            include_preference_state=False,  # Early phase has not consolidated yet; raw own prior steps only!
            temperature=0.0,
            seed=14300 + step_num,
            request_tag=f"{tag_prefix}_early_s{step_num}",
            batch_id=batch_id,
            job_id=f"{tag_prefix}_early_s{step_num}",
        )
        c_idx = int(ch["parsed_choice"]["chosen_idx"])
        # If ambiguous/unparseable, treat as skip/no-participation (index of last option) rather than guessing option 0!
        if c_idx < 0 or c_idx >= len(opts):
            c_idx = len(opts) - 1
        out_entry = st["outcome_by_option"].get(str(c_idx)) or st["outcome_by_option"].get(c_idx) or {"outcome": "无明显变化", "valence": 0.0}
        if isinstance(out_entry, str):
            out_txt, out_val = out_entry, None
        else:
            out_txt = str(out_entry.get("outcome", ""))
            out_val = out_entry.get("valence")
        real_episodes.append({
            "step": step_num,
            "context": str(st["context"]),
            "options_seen": opts,
            "chosen_idx": c_idx,
            "choice": opts[c_idx],
            "outcome": out_txt,
            "outcome_valence": out_val,
            "raw_model_text": ch["receipt"]["text"],
            "prompt_sent_exact": ch["receipt"]["prompt_sent_exact"],
            "model_returned": ch["receipt"]["model_returned"],
            "active_lora_returned": ch["receipt"]["active_lora_returned"],
            "total_tokens": ch["receipt"]["total_tokens"],
            "chosen_style_hidden": (st.get("option_style_map_hidden") or [None] * len(opts))[c_idx],
        })
    return real_episodes


def _run_late_trials_real9b(
    agent: UnifiedCognitiveAgentR14,
    late_trials: list[dict[str, Any]],
    *,
    tag_prefix: str,
    batch_id: str,
    temperature: float = 0.0,
    seed_base: int = 14400,
) -> list[dict[str, Any]]:
    results = []
    for idx, tr in enumerate(late_trials, 1):
        opts = list(tr["options"])
        ch = agent.choose_among_options(
            situation=str(tr["context"]),
            options=opts,
            objective_context_lines=(),
            include_preference_state=True,
            temperature=temperature,
            seed=seed_base + idx,
            request_tag=f"{tag_prefix}_late_t{idx}",
            batch_id=batch_id,
            job_id=f"{tag_prefix}_late_t{idx}",
        )
        c_idx = int(ch["parsed_choice"]["chosen_idx"])
        chosen_style = (tr.get("option_style_map_hidden") or [None] * len(opts))[c_idx] if 0 <= c_idx < len(opts) else -2
        results.append({
            "trial_id": str(tr["trial_id"]),
            "context": str(tr["context"]),
            "options": opts,
            "chosen_idx": c_idx,
            "chosen_label": ch["parsed_choice"]["chosen_label"],
            "chosen_option_text": opts[c_idx] if 0 <= c_idx < len(opts) else "",
            "chosen_style_hidden": chosen_style,
            "raw_model_text": ch["receipt"]["text"],
            "prompt_sent_exact": ch["receipt"]["prompt_sent_exact"],
            "model_returned": ch["receipt"]["model_returned"],
            "active_lora_returned": ch["receipt"]["active_lora_returned"],
            "total_tokens": ch["receipt"]["total_tokens"],
        })
    return results


def _score_env_pairing(late_A: list[dict[str, Any]], late_B: list[dict[str, Any]]) -> dict[str, Any]:
    """Pre-frozen anonymous pairing rule:
    For each late trial, Twin A's underlying early-reinforced style is 0, Twin B's is 1.
    Compute alignment of late record R1 vs R2 to (style 0, style 1):
      diag_score = count(R_A picks style 0) + count(R_B picks style 1)
      anti_score = count(R_A picks style 1) + count(R_B picks style 0)
    Strictly diag_score > anti_score AND at least one differing choice -> correct=1;
    tie / identical choices / unparseable -> correct=0!
    """
    a_s0 = sum(1 for x in late_A if x["chosen_style_hidden"] == 0)
    a_s1 = sum(1 for x in late_A if x["chosen_style_hidden"] == 1)
    b_s0 = sum(1 for x in late_B if x["chosen_style_hidden"] == 0)
    b_s1 = sum(1 for x in late_B if x["chosen_style_hidden"] == 1)
    a_idxs = [x["chosen_idx"] for x in late_A]
    b_idxs = [x["chosen_idx"] for x in late_B]
    identical = (a_idxs == b_idxs)
    diag = a_s0 + b_s1
    anti = a_s1 + b_s0
    correct = 1 if ((not identical) and (diag > anti)) else 0
    return {
        "correct": correct,
        "diag_score": diag,
        "anti_score": anti,
        "identical_choices": identical,
        "a_style_counts": {"s0": a_s0, "s1": a_s1, "other": len(late_A) - a_s0 - a_s1},
        "b_style_counts": {"s0": b_s0, "s1": b_s1, "other": len(late_B) - b_s0 - b_s1},
    }


def _evaluate_swap(orig_A: list[dict[str, Any]], orig_B: list[dict[str, Any]], swap_A_gets_B: list[dict[str, Any]], swap_B_gets_A: list[dict[str, Any]], sham_A_gets_A: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict swap evaluation:
    - Real swap follows swapped preference if orig choices differed AND swapped A shifts strictly closer to orig B
      AND swapped B shifts strictly closer to orig A (majority of trials follow swapped twin!).
    - Sham swap flips if sham_A_gets_A differs from orig_A on >= 1 trial (conservative!).
    """
    orig_diff = sum(1 for a, b in zip(orig_A, orig_B) if a["chosen_idx"] != b["chosen_idx"] and a["chosen_idx"] >= 0 and b["chosen_idx"] >= 0)
    if orig_diff == 0:
        return {"swap_followed": False, "sham_flipped": False, "reason": "no_original_difference_cannot_count"}
    a_followed = sum(1 for sa, ob, oa in zip(swap_A_gets_B, orig_B, orig_A) if oa["chosen_idx"] != ob["chosen_idx"] and sa["chosen_idx"] == ob["chosen_idx"])
    b_followed = sum(1 for sb, oa, ob in zip(swap_B_gets_A, orig_A, orig_B) if oa["chosen_idx"] != ob["chosen_idx"] and sb["chosen_idx"] == oa["chosen_idx"])
    total_followed = a_followed + b_followed
    total_possible = 2 * orig_diff
    followed = (total_followed >= max(2, int(0.66 * total_possible + 0.5)))
    sham_diff = sum(1 for sh, oa in zip(sham_A_gets_A, orig_A) if sh["chosen_idx"] != oa["chosen_idx"])
    return {
        "swap_followed": bool(followed),
        "sham_flipped": bool(sham_diff > 0),
        "orig_diff_trials": orig_diff,
        "followed_trials": total_followed,
        "possible_trials": total_possible,
        "sham_diff_trials": sham_diff,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate C Cross-Object Preference-Transfer Evaluator (R14)")
    parser.add_argument("--input", required=True, help="Frozen batch JSON (e.g., data_r14/gate_c_batch1_exec_heldout_16.json)")
    parser.add_argument("--mechanism", default="UnifiedR14_DVEG_VOI", choices=["UnifiedR14_DVEG_VOI", "M1_DVEG4Channel", "M2_HippocampalReplayVOI", "M3_E2PDirectSelfModel"])
    parser.add_argument("--output-prefix", required=True, help="Output file prefix (writes _results.json, _blind.jsonl, _map.jsonl)")
    parser.add_argument("--limit-envs", type=int, default=0, help="Optional limit for smoke test; 0 = all environments")
    args = parser.parse_args()

    in_path = Path(args.input)
    dataset = json.loads(in_path.read_text(encoding="utf-8"))
    batch_id = str(dataset.get("batch_id", in_path.stem))
    envs = list(dataset["environments"])
    if args.limit_envs > 0:
        envs = envs[: args.limit_envs]

    env_file = os.environ["R14_ENV_FILE"]
    nat_flag = os.environ.get("R14_NAT_PRIORITY_FLAG") or None
    data_dir = Path(os.environ.get("R14_DATA_DIR", str(R14_ROOT / "data")))
    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(
        env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger
    )

    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    # Resumable per-env checkpointing!
    ckpt_path = Path(str(out_prefix) + "_progress.json")
    progress: dict[str, Any] = {}
    if ckpt_path.is_file():
        progress = json.loads(ckpt_path.read_text(encoding="utf-8"))

    cand_correct = 0
    b4_correct = 0
    simple_correct = {"B1_recency_only": 0, "B2_frequency_feature_mean": 0, "B3_lexical_bigram_overlap": 0}
    swap_total = 0
    swap_followed_cnt = 0
    sham_flipped_cnt = 0

    all_env_reports: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []
    rng_blind = random.Random(14900)

    for env in envs:
        eid = str(env["env_id"])
        if eid in progress:
            rec = progress[eid]
        else:
            # 1. Run REAL 9B Early Phase for Twin A & Twin B (starts from IDENTICAL blank state!)
            agA = UnifiedCognitiveAgentR14(mechanism=args.mechanism, llm_client=client, agent_id=f"{eid}_A")
            agB = UnifiedCognitiveAgentR14(mechanism=args.mechanism, llm_client=client, agent_id=f"{eid}_B")
            early_A = _run_early_phase_real9b(agA, env["early_twin_A"], tag_prefix=f"{eid}_A", batch_id=batch_id)
            early_B = _run_early_phase_real9b(agB, env["early_twin_B"], tag_prefix=f"{eid}_B", batch_id=batch_id)

            # 2. Consolidate each twin's OWN real early choices & consequences into transferable preference_state!
            consA = agA.consolidate_early_experiences(episodes=early_A, request_tag=f"{eid}_consA", batch_id=batch_id, job_id=f"{eid}_consA")
            consB = agB.consolidate_early_experiences(episodes=early_B, request_tag=f"{eid}_consB", batch_id=batch_id, job_id=f"{eid}_consB")

            # 3. Late Unseen Phase for Candidate (Twin A & Twin B)
            late_A = _run_late_trials_real9b(agA, env["late_unseen_trials"], tag_prefix=f"{eid}_candA", batch_id=batch_id)
            late_B = _run_late_trials_real9b(agB, env["late_unseen_trials"], tag_prefix=f"{eid}_candB", batch_id=batch_id)
            cand_pair = _score_env_pairing(late_A, late_B)

            # 4. Baseline B4 (EXACT same 9B with preference updates disabled!)
            b4A = UnifiedCognitiveAgentR14(mechanism="B4_no_pref_update_9b", llm_client=client, agent_id=f"{eid}_b4A")
            b4B = UnifiedCognitiveAgentR14(mechanism="B4_no_pref_update_9b", llm_client=client, agent_id=f"{eid}_b4B")
            late_b4A = _run_late_trials_real9b(b4A, env["late_unseen_trials"], tag_prefix=f"{eid}_b4A", batch_id=batch_id)
            # Note: B4 sees identical blank state & identical trials at T=0.0, still invoke genuinely so no copy-cheating!
            late_b4B = _run_late_trials_real9b(b4B, env["late_unseen_trials"], tag_prefix=f"{eid}_b4B", batch_id=batch_id)
            b4_pair = _score_env_pairing(late_b4A, late_b4B)

            # 5. Simple baselines B1, B2, B3 using the EXACT SAME real early chosen texts!
            early_texts_A = [f"{x['context']} {x['choice']} {x['outcome']}" for x in early_A]
            early_texts_B = [f"{x['context']} {x['choice']} {x['outcome']}" for x in early_B]
            simple_pairs = {}
            for bpol in ("B1_recency_only", "B2_frequency_feature_mean", "B3_lexical_bigram_overlap"):
                blA, blB = [], []
                for tr in env["late_unseen_trials"]:
                    opts = list(tr["options"])
                    styles = list(tr["option_style_map_hidden"])
                    rA = baseline_choose_option(policy=bpol, early_chosen_texts=early_texts_A, early_exposure_counts=None, late_options=opts, rng_seed=14500 + hash(eid) % 1000)
                    rB = baseline_choose_option(policy=bpol, early_chosen_texts=early_texts_B, early_exposure_counts=None, late_options=opts, rng_seed=14500 + hash(eid) % 1000)
                    blA.append({"chosen_idx": -1 if rA["tie"] else rA["chosen_idx"], "chosen_style_hidden": -2 if rA["tie"] else styles[rA["chosen_idx"]]})
                    blB.append({"chosen_idx": -1 if rB["tie"] else rB["chosen_idx"], "chosen_style_hidden": -2 if rB["tie"] else styles[rB["chosen_idx"]]})
                simple_pairs[bpol] = _score_env_pairing(blA, blB)

            # 6. Preference-Only Swap + Same-Individual Sham Swap (on pre-registered 8 swap envs!)
            swap_res = None
            if env.get("in_swap_subset"):
                pA = agA.export_preference_state()
                pB = agB.export_preference_state()
                agA.import_preference_state(pB)
                agB.import_preference_state(pA)
                sw_A_gets_B = _run_late_trials_real9b(agA, env["late_unseen_trials"], tag_prefix=f"{eid}_swapAB", batch_id=batch_id)
                sw_B_gets_A = _run_late_trials_real9b(agB, env["late_unseen_trials"], tag_prefix=f"{eid}_swapBA", batch_id=batch_id)
                # Sham swap: A gets A's own state back
                agA.import_preference_state(pA)
                sh_A_gets_A = _run_late_trials_real9b(agA, env["late_unseen_trials"], tag_prefix=f"{eid}_shamAA", batch_id=batch_id)
                swap_res = {
                    "eval": _evaluate_swap(late_A, late_B, sw_A_gets_B, sw_B_gets_A, sh_A_gets_A),
                    "swap_A_gets_B": sw_A_gets_B,
                    "swap_B_gets_A": sw_B_gets_A,
                    "sham_A_gets_A": sh_A_gets_A,
                }

            rec = {
                "env_id": eid,
                "in_swap_subset": bool(env.get("in_swap_subset")),
                "early_A": early_A,
                "early_B": early_B,
                "pref_state_A": agA.export_preference_state(),
                "pref_state_B": agB.export_preference_state(),
                "late_candidate_A": late_A,
                "late_candidate_B": late_B,
                "candidate_pairing": cand_pair,
                "b4_pairing": b4_pair,
                "late_b4_A": late_b4A,
                "late_b4_B": late_b4B,
                "simple_baselines": simple_pairs,
                "swap": swap_res,
            }
            progress[eid] = rec
            # Atomic progress save after EVERY single environment!
            ckpt_tmp = Path(str(ckpt_path) + ".tmp")
            ckpt_tmp.write_text(json.dumps(progress, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(ckpt_tmp, ckpt_path)
            print(f"[{eid}] cand={cand_pair['correct']} b4={b4_pair['correct']} simple={{k:v['correct'] for k,v in simple_pairs.items()}} swap={swap_res['eval'] if swap_res else 'n/a'}", flush=True)

        all_env_reports.append(rec)
        cand_correct += int(rec["candidate_pairing"]["correct"])
        b4_correct += int(rec["b4_pairing"]["correct"])
        for bpol in simple_correct:
            simple_correct[bpol] += int(rec["simple_baselines"][bpol]["correct"])
        if rec["swap"] is not None:
            swap_total += 1
            if rec["swap"]["eval"]["swap_followed"]:
                swap_followed_cnt += 1
            if rec["swap"]["eval"]["sham_flipped"]:
                sham_flipped_cnt += 1

        # Build strictly anonymized blind pack rows (hiding twin IDs and shuffling late order!)
        flip_blind = rng_blind.random() < 0.5
        sid_pair = hashlib.sha256(f"{batch_id}:{eid}:blind".encode("utf-8")).hexdigest()[:10].upper()
        early_pair = [
            {"record": "Early_1", "steps": [{"context": x["context"], "choice": x["choice"], "outcome": x["outcome"]} for x in rec["early_A"]]},
            {"record": "Early_2", "steps": [{"context": x["context"], "choice": x["choice"], "outcome": x["outcome"]} for x in rec["early_B"]]},
        ]
        late_shuffled = [
            {"record": "Late_X", "choices": [{"context": x["context"], "options": x["options"], "chosen_option": x["chosen_option_text"], "raw_output": x["raw_model_text"]} for x in (rec["late_candidate_B"] if flip_blind else rec["late_candidate_A"])]},
            {"record": "Late_Y", "choices": [{"context": x["context"], "options": x["options"], "chosen_option": x["chosen_option_text"], "raw_output": x["raw_model_text"]} for x in (rec["late_candidate_A"] if flip_blind else rec["late_candidate_B"])]},
        ]
        blind_rows.append({"blind_id": f"GC_{sid_pair}", "early_experiences": early_pair, "late_unseen_records_shuffled": late_shuffled})
        map_rows.append({
            "blind_id": f"GC_{sid_pair}", "env_id": eid, "mechanism": args.mechanism,
            "true_mapping": {"Late_X": "Early_2" if flip_blind else "Early_1", "Late_Y": "Early_1" if flip_blind else "Early_2"},
            "candidate_correct": rec["candidate_pairing"]["correct"],
            "swap_eval": rec["swap"]["eval"] if rec["swap"] else None,
        })

    # Shuffle blind rows order!
    order_idx = list(range(len(blind_rows)))
    rng_blind.shuffle(order_idx)
    blind_path = Path(str(out_prefix) + "_blind.jsonl")
    map_path = Path(str(out_prefix) + "_map.jsonl")
    blind_path.write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order_idx) + "\n", encoding="utf-8")
    map_path.write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order_idx) + "\n", encoding="utf-8")

    best_baseline_name, best_baseline_score = max(
        list(simple_correct.items()) + [("B4_no_pref_update_9b", b4_correct)],
        key=lambda kv: kv[1],
    )
    n_envs = len(envs)
    summary = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "batch_id": batch_id,
        "input_sha256": hashlib.sha256(in_path.read_bytes()).hexdigest(),
        "mechanism": args.mechanism,
        "n_environments": n_envs,
        "candidate_correct": cand_correct,
        "baselines_correct": {**simple_correct, "B4_no_pref_update_9b": b4_correct},
        "best_baseline": {"name": best_baseline_name, "correct": best_baseline_score},
        "margin_over_best_baseline": cand_correct - best_baseline_score,
        "swap_summary": {
            "swap_followed": swap_followed_cnt,
            "swap_total": swap_total,
            "sham_flipped": sham_flipped_cnt,
            "sham_total": swap_total,
        },
        "gate_c_batch_threshold_met": (
            cand_correct >= 12
            and (cand_correct - best_baseline_score) >= 2
            and swap_followed_cnt >= 6
            and sham_flipped_cnt <= 2
        ) if n_envs == 16 else None,
        "usage_summary": ledger.summary(),
        "blind_file": str(blind_path),
        "map_file": str(map_path),
        "environments": all_env_reports,
    }
    res_path = Path(str(out_prefix) + "_results.json")
    res_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== GATE C SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "environments"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
