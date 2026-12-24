"""Next-Batch Parallel Gate 丙 Evaluator using Isolated Per-Env Shards + Concurrent Twin A/B Execution.

Strict Compliance (User Directive Items 4 & 5):
  - Does NOT interfere with in-flight sequential `run_blind_preference_eval.py` (`task-1976`); strictly for
    next batches (e.g. Auditor's secret Batch 2 or future frozen candidates) once micro-batching is validated!
  - Parallelizes ONLY strictly independent units:
      * Independent environments (`E01..E16`) via `run_isolated_parallel_tasks` (exclusive claim ID, atomic shard, deterministic merge)
      * Independent Twin A & Twin B within each environment (each starts from its own isolated blank agent & RNG stream)
      * Independent read-only late/swap/sham trials (each reads frozen `pref_state` without mutating it)
    while keeping each individual's online early learning (`step 1 -> 2 -> 3`) STRICTLY SEQUENTIAL!
  - Uses the EXACT same `_score_env_pairing`, `_evaluate_swap`, and 4 equal-resource baselines as `run_blind_preference_eval.py`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
from eval_r14.run_blind_preference_eval import (
    _evaluate_swap,
    _run_early_phase_real9b,
    _run_late_trials_real9b,
    _score_env_pairing,
)
from infra_r14.parallel_task_runner_r14 import (
    IsolatedTaskSpec,
    deterministic_task_seed,
    run_isolated_parallel_tasks,
)


def _eval_one_env_isolated(
    spec: IsolatedTaskSpec,
    claim_id: str,
    *,
    mechanism: str,
    batch_id: str,
    env_file: str,
    data_dir: Path,
    nat_flag: str | None,
) -> dict[str, Any]:
    env = spec.payload
    eid = str(env["env_id"])
    # Each task opens its own isolated ledger handle (SQLite WAL safe) & HTTP client
    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger)

    # Twin A and Twin B are completely independent individuals; each runs its own early learning STRICTLY sequentially!
    agA = UnifiedCognitiveAgentR14(mechanism=mechanism, llm_client=client, agent_id=f"{eid}_A")
    agB = UnifiedCognitiveAgentR14(mechanism=mechanism, llm_client=client, agent_id=f"{eid}_B")
    with ThreadPoolExecutor(max_workers=2) as twin_ex:
        fA = twin_ex.submit(_run_early_phase_real9b, agA, env["early_twin_A"], tag_prefix=f"{eid}_A", batch_id=batch_id)
        fB = twin_ex.submit(_run_early_phase_real9b, agB, env["early_twin_B"], tag_prefix=f"{eid}_B", batch_id=batch_id)
        early_A, early_B = fA.result(), fB.result()

    pA_orig = agA.export_preference_state()
    pB_orig = agB.export_preference_state()

    # Late candidate + B4 + swap/sham trials are read-only over frozen preference snapshots -> safe to run concurrently!
    b4A = UnifiedCognitiveAgentR14(mechanism="B4_no_pref_update_9b", llm_client=client, agent_id=f"{eid}_b4A")
    b4B = UnifiedCognitiveAgentR14(mechanism="B4_no_pref_update_9b", llm_client=client, agent_id=f"{eid}_b4B")

    with ThreadPoolExecutor(max_workers=4) as late_ex:
        f_la = late_ex.submit(_run_late_trials_real9b, agA, env["late_unseen_trials"], tag_prefix=f"{eid}_candA", batch_id=batch_id)
        f_lb = late_ex.submit(_run_late_trials_real9b, agB, env["late_unseen_trials"], tag_prefix=f"{eid}_candB", batch_id=batch_id)
        f_b4a = late_ex.submit(_run_late_trials_real9b, b4A, env["late_unseen_trials"], tag_prefix=f"{eid}_b4A", batch_id=batch_id)
        f_b4b = late_ex.submit(_run_late_trials_real9b, b4B, env["late_unseen_trials"], tag_prefix=f"{eid}_b4B", batch_id=batch_id)
        late_A, late_B, late_b4A, late_b4B = f_la.result(), f_lb.result(), f_b4a.result(), f_b4b.result()

    cand_pair = _score_env_pairing(late_A, late_B)
    b4_pair = _score_env_pairing(late_b4A, late_b4B)

    early_texts_A = [f"{x['context']} {x['choice']} {x['outcome']}" for x in early_A]
    early_texts_B = [f"{x['context']} {x['choice']} {x['outcome']}" for x in early_B]
    simple_pairs = {}
    for bpol in ("B1_recency_only", "B2_frequency_feature_mean", "B3_lexical_bigram_overlap"):
        blA, blB = [], []
        for tr in env["late_unseen_trials"]:
            opts = list(tr["options"])
            styles = list(tr["option_style_map_hidden"])
            # Deterministic seed (NEVER Python process-randomized hash()!)
            s_det = 14500 + (deterministic_task_seed(batch_id, eid) % 1000)
            rA = baseline_choose_option(policy=bpol, early_chosen_texts=early_texts_A, early_exposure_counts=None, late_options=opts, rng_seed=s_det)
            rB = baseline_choose_option(policy=bpol, early_chosen_texts=early_texts_B, early_exposure_counts=None, late_options=opts, rng_seed=s_det)
            blA.append({"chosen_idx": -1 if rA["tie"] else rA["chosen_idx"], "chosen_style_hidden": -2 if rA["tie"] else styles[rA["chosen_idx"]]})
            blB.append({"chosen_idx": -1 if rB["tie"] else rB["chosen_idx"], "chosen_style_hidden": -2 if rB["tie"] else styles[rB["chosen_idx"]]})
        simple_pairs[bpol] = _score_env_pairing(blA, blB)

    swap_res = None
    if env.get("in_swap_subset"):
        swA = UnifiedCognitiveAgentR14(mechanism=mechanism, llm_client=client, agent_id=f"{eid}_swA")
        swB = UnifiedCognitiveAgentR14(mechanism=mechanism, llm_client=client, agent_id=f"{eid}_swB")
        shA = UnifiedCognitiveAgentR14(mechanism=mechanism, llm_client=client, agent_id=f"{eid}_shA")
        swA.import_preference_state(pB_orig)
        swB.import_preference_state(pA_orig)
        shA.import_preference_state(pA_orig)
        with ThreadPoolExecutor(max_workers=3) as sw_ex:
            f_sab = sw_ex.submit(_run_late_trials_real9b, swA, env["late_unseen_trials"], tag_prefix=f"{eid}_swapAB", batch_id=batch_id)
            f_sba = sw_ex.submit(_run_late_trials_real9b, swB, env["late_unseen_trials"], tag_prefix=f"{eid}_swapBA", batch_id=batch_id)
            f_sha = sw_ex.submit(_run_late_trials_real9b, shA, env["late_unseen_trials"], tag_prefix=f"{eid}_shamAA", batch_id=batch_id)
            sw_A_gets_B, sw_B_gets_A, sh_A_gets_A = f_sab.result(), f_sba.result(), f_sha.result()
        swap_res = {
            "eval": _evaluate_swap(late_A, late_B, sw_A_gets_B, sw_B_gets_A, sh_A_gets_A),
            "swap_A_gets_B": sw_A_gets_B,
            "swap_B_gets_A": sw_B_gets_A,
            "sham_A_gets_A": sh_A_gets_A,
        }

    print(f"[PAR {eid}] cand={cand_pair['correct']} b4={b4_pair['correct']} swap={swap_res['eval'] if swap_res else 'n/a'} claim={claim_id[:24]}", flush=True)
    return {
        "env_id": eid,
        "claim_id": claim_id,
        "in_swap_subset": bool(env.get("in_swap_subset")),
        "early_A": early_A,
        "early_B": early_B,
        "pref_A": pA_orig,
        "pref_B": pB_orig,
        "late_A": late_A,
        "late_B": late_B,
        "cand_pair": cand_pair,
        "b4_pair": b4_pair,
        "simple_pairs": simple_pairs,
        "swap_res": swap_res,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel Isolated Gate C Evaluator (Next-Batch Accelerated)")
    parser.add_argument("--input", required=True)
    parser.add_argument("--mechanism", default="UnifiedR14_DVEG_VOI")
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--max-env-workers", type=int, default=2)
    parser.add_argument("--limit-envs", type=int, default=0)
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

    specs = [
        IsolatedTaskSpec(task_id=str(e["env_id"]), payload=e, rng_seed=deterministic_task_seed(batch_id, str(e["env_id"])))
        for e in envs
    ]
    run_summary = run_isolated_parallel_tasks(
        namespace=f"gate_c_{batch_id}",
        tasks=specs,
        worker_fn=lambda sp, cid: _eval_one_env_isolated(
            sp, cid, mechanism=args.mechanism, batch_id=batch_id, env_file=env_file, data_dir=data_dir, nat_flag=nat_flag
        ),
        work_dir=args.work_dir,
        max_workers=max(1, int(args.max_env_workers)),
        resume=True,
    )

    all_env_reports = [item["result"] for item in run_summary["merged_results"]]
    cand_correct = sum(int(r["cand_pair"]["correct"]) for r in all_env_reports)
    b4_correct = sum(int(r["b4_pair"]["correct"]) for r in all_env_reports)
    simple_correct = {
        bpol: sum(int(r["simple_pairs"][bpol]["correct"]) for r in all_env_reports)
        for bpol in ("B1_recency_only", "B2_frequency_feature_mean", "B3_lexical_bigram_overlap")
    }
    swap_items = [r["swap_res"]["eval"] for r in all_env_reports if r.get("swap_res")]
    swap_total = len(swap_items)
    swap_followed = sum(1 for x in swap_items if x["swap_followed"])
    sham_flipped = sum(1 for x in swap_items if x["sham_flipped"])
    best_baseline = max(b4_correct, *simple_correct.values())
    n_envs = len(all_env_reports)

    # Export strictly anonymized blind & 1-to-1 map JSONL
    rng_blind = random.Random(14900)
    blind_rows, map_rows = [], []
    for r in all_env_reports:
        eid = r["env_id"]
        flip = rng_blind.random() < 0.5
        bid = "GC_" + hashlib.sha256(f"{batch_id}:{eid}".encode("utf-8")).hexdigest()[:10].upper()
        early_pair = [r["early_A"], r["early_B"]]
        late_pair = [r["late_B"], r["late_A"]] if flip else [r["late_A"], r["late_B"]]
        blind_rows.append({
            "blind_id": bid,
            "early_records_pair": [
                [{"step": x["step"], "context": x["context"], "choice": x["choice"], "outcome": x["outcome"]} for x in ep]
                for ep in early_pair
            ],
            "late_records_shuffled": [
                [{"trial_id": x["trial_id"], "context": x["context"], "options": x["options"], "chosen_option": x["chosen_option_text"], "raw_output": x["raw_model_text"]} for x in lp]
                for lp in late_pair
            ],
        })
        map_rows.append({
            "blind_id": bid, "env_id": eid, "late_swapped_in_blind": flip,
            "cand_correct": r["cand_pair"]["correct"], "b4_correct": r["b4_pair"]["correct"],
            "simple_correct": {k: v["correct"] for k, v in r["simple_pairs"].items()},
            "swap_eval": (r["swap_res"] or {}).get("eval"),
        })

    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    final_obj = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "batch_id": batch_id,
        "mechanism": args.mechanism,
        "parallel_telemetry": {k: v for k, v in run_summary.items() if k != "merged_results"},
        "summary": {
            "n_envs": n_envs,
            "candidate_correct": cand_correct,
            "b4_no_pref_update_9b_correct": b4_correct,
            "simple_baselines_correct": simple_correct,
            "best_baseline_correct": best_baseline,
            "margin_over_best_baseline": cand_correct - best_baseline,
            "swap_total": swap_total,
            "swap_followed": swap_followed,
            "sham_flipped": sham_flipped,
            "gate_c_batch_passed": bool(
                n_envs >= 16 and cand_correct >= 12 and (cand_correct - best_baseline) >= 2
                and swap_total >= 8 and swap_followed >= 6 and sham_flipped <= 2
            ),
        },
        "environments": all_env_reports,
    }
    Path(str(out_prefix) + "_results.json").write_text(json.dumps(final_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(str(out_prefix) + "_blind.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in blind_rows) + "\n", encoding="utf-8")
    Path(str(out_prefix) + "_map.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in map_rows) + "\n", encoding="utf-8")
    print("PARALLEL_GATE_C_SUMMARY:", json.dumps(final_obj["summary"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
