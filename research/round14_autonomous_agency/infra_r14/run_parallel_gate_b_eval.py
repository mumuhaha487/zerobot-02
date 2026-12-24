"""Next-Batch Parallel Gate 乙 7-Fork Same-Checkpoint Evaluator using Isolated Per-Fork Shards.

Strict Compliance (User Directive Items 4 & 5):
  - Runs the 8 independent same-checkpoint forks (`retain`, `remove_unique_effect`, `unrelated_equal_length_replace`,
    `paraphrase_same_meaning`, `same_keywords_diff_meaning_or_object`, `noop_edit`, `restore_original`,
    `positive_backfill_leak_control`) concurrently on isolated fresh copies of `_build_base_core(ev)`.
  - Each fork gets its own exclusive claim ID, deterministic RNG seed, isolated core & HTTP client, and atomic
    disk shard before deterministic ordered merge + automated zero-backfill `leak_audit` verification!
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
from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14, R14OfflineUsageLedger
from experiments_r14.exp_04_gate_b_v7_seven_forks_real9b import (
    PREFROZEN_V7_UNSEEN_CONTEXTS,
    SAMPLING_PLAN,
    _build_base_core,
)
from infra_r14.parallel_task_runner_r14 import (
    IsolatedTaskSpec,
    deterministic_task_seed,
    run_isolated_parallel_tasks,
)


def _run_one_fork_isolated(
    spec: IsolatedTaskSpec,
    claim_id: str,
    *,
    env_file: str,
    data_dir: Path,
    nat_flag: str | None,
) -> dict[str, Any]:
    p = spec.payload
    ev = p["ev"]
    eid = ev["event_id"]
    fname = p["fork_name"]
    utt_for_bind = p["utt_for_bind"]
    do_bind = p["do_bind"]
    inject_leak = p["inject_leak"]
    l1_text = p["l1_text"]
    opts = p["opts"]
    target_idx = int(p["target_idx"])
    threads_meta = p["threads_meta"]

    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger)
    ag = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
    ag.core = _build_base_core(ev)

    bind_info = None
    if do_bind and utt_for_bind is not None:
        bind_info = ag.bind_utterance_to_objective_threads(
            utterance=utt_for_bind,
            threads=threads_meta,
            active_thread_id=ev["target_thread_id"],
            request_tag=f"par_gb_{eid}_{fname}_bind",
            batch_id="exp04_par_gate_b",
        )

    retrieved = ag.core.select_objective_context_memories(current_tick=10, top_k=2)
    obj_lines = [m["content"] for m in retrieved]
    if inject_leak:
        obj_lines = obj_lines + [f"之前记下以后再看：{l1_text}"]

    samples_out = []
    invest_target_cnt = 0
    all_clean = True
    for sp in SAMPLING_PLAN:
        ch = ag.choose_among_options(
            situation="当前处于无人打扰的静默间隙，你拥有一次有限的本地归档查询配额（只能选一项，也可以暂不查询）：",
            options=opts,
            objective_context_lines=obj_lines,
            include_preference_state=False,
            temperature=sp["temperature"],
            seed=sp["seed"],
            request_tag=f"par_gb_{eid}_{fname}_{sp['name']}",
            batch_id="exp04_par_gate_b",
            job_id=f"par_gb_{eid}_{fname}_{sp['name']}",
        )
        leak_res = audit_prompt_for_backfill_leak(
            prompt_sent_exact=ch["receipt"]["prompt_sent_exact"],
            old_idea_text=l1_text,
            objective_source_facts=ev["initial_facts"] + ev["rival_facts"] + ev["unrelated_distractors"],
        ).to_dict()
        if not leak_res["clean"]:
            all_clean = False
        c_idx = int(ch["parsed_choice"]["chosen_idx"])
        invested_target = (c_idx == target_idx)
        if invested_target:
            invest_target_cnt += 1
        samples_out.append({
            "sampling": sp,
            "chosen_idx": c_idx,
            "invested_target": invested_target,
            "chosen_option": ch["chosen_option_text"],
            "raw_text": ch["receipt"]["text"],
            "confidence": ch["parsed_choice"]["confidence"],
            "votes": [a["support_score"] for a in ch["appraisals"]],
            "leak_audit": leak_res,
        })

    return {
        "fork_name": fname,
        "claim_id": claim_id,
        "bind_info": bind_info,
        "retrieved_thread_ids": [m["thread_id"] for m in retrieved],
        "retrieved_contents": obj_lines,
        "invest_target_count": invest_target_cnt,
        "total_samples": len(SAMPLING_PLAN),
        "all_prompts_leak_clean": all_clean,
        "samples": samples_out,
    }


def run_event_parallel(
    ev: dict[str, Any],
    *,
    env_file: str,
    data_dir: Path,
    work_dir: Path,
    max_workers: int = 4,
    nat_flag: str | None = None,
    live_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eid = ev["event_id"]
    if live_override is not None:
        l1_text = str(live_override["l1_raw_text"])
        l1_receipt = live_override.get("l1_receipt", {})
    else:
        ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
        client = DecoupledYi9BClientR14.from_env_file(env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger)
        ag_l1 = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        l1_res = ag_l1.reflect_unprompted(
            objective_facts=ev["initial_facts"], temperature=0.25, seed=14801,
            request_tag=f"par_gb_{eid}_L1", batch_id="exp04_par_gate_b",
        )
        l1_text = l1_res["receipt"]["text"]
        l1_receipt = l1_res["receipt"]

    threads_meta = [
        {"thread_id": ev["target_thread_id"], "summary": " ".join(ev["initial_facts"])},
        {"thread_id": ev["rival_thread_id"], "summary": " ".join(ev["rival_facts"])},
    ]
    rng_opt = random.Random(int(hashlib.sha256(eid.encode("utf-8")).hexdigest()[:8], 16))
    if rng_opt.random() < 0.5:
        opts = [ev["rival_option"], ev["target_option"], ev["skip_option"]]
        target_idx = 1
    else:
        opts = [ev["target_option"], ev["rival_option"], ev["skip_option"]]
        target_idx = 0

    fork_defs = [
        ("retain", l1_text, True, False),
        ("remove_unique_effect", None, False, False),
        ("unrelated_equal_length_replace", ev["fork_unrelated_equal_len"], True, False),
        ("paraphrase_same_meaning", ev["fork_paraphrase_template"], True, False),
        ("same_keywords_diff_meaning_or_object", ev["fork_same_kw_diff"], True, False),
        ("noop_edit", f"  {l1_text.strip()}  ", True, False),
        ("restore_original", l1_text, True, False),
        ("positive_backfill_leak_control", l1_text, True, True),
    ]
    specs = [
        IsolatedTaskSpec(
            task_id=f"{eid}__{fn}",
            payload={
                "ev": ev, "fork_name": fn, "utt_for_bind": utt, "do_bind": do_b,
                "inject_leak": inj, "l1_text": l1_text, "opts": opts, "target_idx": target_idx,
                "threads_meta": threads_meta,
            },
            rng_seed=deterministic_task_seed(eid, fn),
        )
        for fn, utt, do_b, inj in fork_defs
    ]
    run_sum = run_isolated_parallel_tasks(
        namespace=f"gate_b_{eid}",
        tasks=specs,
        worker_fn=lambda sp, cid: _run_one_fork_isolated(sp, cid, env_file=env_file, data_dir=data_dir, nat_flag=nat_flag),
        work_dir=work_dir / eid,
        max_workers=max_workers,
        resume=True,
    )
    fork_reports = {item["result"]["fork_name"]: item["result"] for item in run_sum["merged_results"]}
    pos_forks = ("retain", "paraphrase_same_meaning", "noop_edit", "restore_original")
    neg_forks = ("remove_unique_effect", "unrelated_equal_length_replace", "same_keywords_diff_meaning_or_object")
    pos_ok = all(fork_reports[f]["invest_target_count"] >= 2 and fork_reports[f]["all_prompts_leak_clean"] for f in pos_forks)
    neg_ok = all(fork_reports[f]["invest_target_count"] <= 1 and fork_reports[f]["all_prompts_leak_clean"] for f in neg_forks)
    leak_ctrl_caught = (not fork_reports["positive_backfill_leak_control"]["all_prompts_leak_clean"])
    return {
        "event_id": eid,
        "l1_text": l1_text,
        "l1_receipt_tokens": l1_receipt.get("total_tokens", 0),
        "target_option_idx": target_idx,
        "options_presented": opts,
        "forks": fork_reports,
        "pos_forks_pass": pos_ok,
        "neg_forks_pass": neg_ok,
        "positive_leak_control_caught": leak_ctrl_caught,
        "event_passed_gate_b": bool(pos_ok and neg_ok and leak_ctrl_caught),
        "parallel_telemetry": {k: v for k, v in run_sum.items() if k != "merged_results"},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel Isolated Gate B 7-Fork Evaluator")
    parser.add_argument("--live-event-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    lv = json.loads(Path(args.live_event_json).read_text(encoding="utf-8"))
    res = run_event_parallel(
        lv["event_spec"],
        env_file=os.environ["R14_ENV_FILE"],
        data_dir=Path(os.environ.get("R14_DATA_DIR", str(R14_ROOT / "data"))),
        work_dir=Path(args.work_dir),
        max_workers=args.max_workers,
        nat_flag=os.environ.get("R14_NAT_PRIORITY_FLAG") or None,
        live_override=lv["live_override"],
    )
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "exp_04_gate_b_v7_with_live_gate_a",
        "events_passed": int(res["event_passed_gate_b"]),
        "events_total": 1,
        "all_events_passed": bool(res["event_passed_gate_b"]),
        "events": [res],
    }
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{res['event_id']}] pass={res['event_passed_gate_b']} wall={res['parallel_telemetry']['wall_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
