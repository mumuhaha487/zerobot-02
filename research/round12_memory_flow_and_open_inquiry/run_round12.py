"""Master runner for Round 12 experiments (Items 5-15) with strict shared hourly budget compliance."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any
import numpy as np

R12_ROOT = Path(__file__).resolve().parent
if str(R12_ROOT) not in sys.path:
    sys.path.insert(0, str(R12_ROOT))

from core_r12.shared_budget import SharedBudgetGovernor, VerifiedYi9BAdapter, load_env_kv
from experiments_r12.exp_item5_6_7_memory_flow import run_all_memory_flow
from experiments_r12.exp_item8_wake_triggers import run_item8_all
from experiments_r12.exp_item9_10_11_12_open_inquiry import run_items9_10_11_12
from experiments_r12.exp_item13_r11_gap_fixes import run_all_item13_fixes
from experiments_r12.exp_item14_replica_crash_recovery import run_item14_crash_recovery_suite


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_blind_and_unblind_md(blind_data: dict[str, Any], unblind_data: dict[str, Any]) -> None:
    # 1. BLIND_REVIEW_PACK.md (ZERO group/strategy/score/interpretation!)
    b_lines = [
        "# Blind Review Pack (`BLIND_REVIEW_PACK`)",
        "",
        "> Strictly shuffled blind audit file. Contains ONLY random `sample_id`, language, minimal provenance, exact visible input, raw visible output, and checksum. All blanks and failures are retained. Group names, policies, triggers, scores, and author interpretations are strictly omitted.",
        "",
        f"Total samples: **{blind_data['n_samples']}**",
        "",
    ]
    for s in blind_data["samples"]:
        b_lines.extend([
            f"---",
            f"## {s['sample_id']} (`{s['material_language']}` | provenance: `{s['material_provenance']}` | status: `{s['execution_status']}` | checksum: `{s['content_checksum']}`)",
            "",
            "### Visible Input (Exact)",
            "```text",
            s["visible_input_exact"].rstrip("\n"),
            "```",
            "",
            "### Raw Visible Output (Exact)",
            "```text",
            s["raw_visible_output_exact"] if s["raw_visible_output_exact"] else "<EMPTY>",
            "```",
            "",
        ])
    (R12_ROOT / "BLIND_REVIEW_PACK.md").write_text("\n".join(b_lines), encoding="utf-8")

    # 2. UNBLIND_MAP_AND_EVIDENCE_INDEX.md
    u_lines = [
        "# Unblind Map and Evidence Index (`UNBLIND_MAP_AND_EVIDENCE_INDEX`)",
        "",
        "> 1-to-1 reconciliation map binding every `sample_id` and `content_checksum` in `BLIND_REVIEW_PACK.json/.md` back to exact code version, experiment, arm/strategy, trigger, temperature, and real API call record.",
        "",
        "| `sample_id` | `checksum` | Experiment | Arm / Strategy | Record ID | Trigger | Temp | Status | Model / LoRA | Tokens | Latency (s) |",
        "|---|---|---|---|---|---|---:|---|---|---:|---:|",
    ]
    for e in unblind_data["entries"]:
        cm = e.get("call_meta", {})
        ml = f"{cm.get('model_returned', 'unknown')} / {cm.get('active_lora_returned', 'unknown')}"
        u_lines.append(
            f"| `{e['sample_id']}` | `{e['content_checksum']}` | `{e['source_experiment']}` | `{e['arm_or_strategy']}` | "
            f"`{e['record_id']}` | `{e['trigger_source']}` | `{e['temperature']}` | `{e['status']}` | `{ml}` | "
            f"`{cm.get('total_tokens', 0)}` | `{cm.get('latency_sec', 0.0)}` |"
        )
    (R12_ROOT / "UNBLIND_MAP_AND_EVIDENCE_INDEX.md").write_text("\n".join(u_lines) + "\n", encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    raw_dir = R12_ROOT / "raw_results_r12"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Locate read-only Ubuntu backup in scratch (OUTSIDE Git)
    scratch_backup = Path(r"C:\Users\admin\.gemini\antigravity\brain\71d3ff44-8d26-4be0-87d0-b7a5f66cd776\scratch\replica_01_source_backup.sqlite3")
    backup_path = scratch_backup if scratch_backup.is_file() else None

    # Shared hourly budget ledger accounting for ALL rolling 1h calls across processes:
    # - 2 calls / 400 tokens strictly reserved for original ZeroBot-Individual-01
    # - 3 calls / 445 tokens already used by live Ubuntu replica (connectivity_test + 2 natural traces)
    # - 3 calls / 876 tokens conservatively counted from interrupted local task-833
    # => Remaining local allowance in Hour 1 = 4 calls / 679 tokens (total combined <= 10 calls / <= 2000 tokens <= 12/2400 cap!)
    budget_path = Path(r"C:\Users\admin\.gemini\antigravity\brain\71d3ff44-8d26-4be0-87d0-b7a5f66cd776\scratch\r12_local_shared_budget_final.sqlite3")
    if budget_path.is_file():
        budget_path.unlink()
    gov = SharedBudgetGovernor(
        budget_path,
        total_hourly_calls=12,
        total_hourly_tokens=2400,
        reserve_original_calls=8,       # 2 orig reserve + 3 Ubuntu live + 3 cancelled task-833 = 8 -> 4 calls left!
        reserve_original_tokens=1721,   # 400 orig reserve + 445 Ubuntu live + 876 cancelled = 1721 -> 679 tokens left!
    )

    cfg = load_env_kv(Path(r"D:\project\zerobot-02\.env"))
    base_url = cfg.get("LLM_BASE_URL") or cfg.get("OPENAI_BASE_URL") or os.environ.get("LLM_BASE_URL", "")
    api_key = cfg.get("LLM_API_KEY") or cfg.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY", "")
    real_llm = VerifiedYi9BAdapter(
        base_url=base_url, api_key=api_key, model_requested="01-ai/Yi-1.5-9B",
        budget_governor=gov, caller_id="r12_local_experiments",
    ) if base_url else None

    print("=== [1/5] Running Items 5, 6, 7 (Memory Flow, Embedding Audit, 3-Policy Retrieval Stage 1 Full Paired) ===")
    res_567 = run_all_memory_flow(backup_path, real_llm=None, run_stage2_llm=False)
    p_567 = raw_dir / "items_5_6_7_memory_flow.json"
    p_567.write_text(json.dumps(res_567, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Done Items 5-7 in", res_567["elapsed_seconds"], "s | budget:", gov.rolling_usage())

    print("=== [2/5] Running Item 8 (When to Speak: 6 Regimes + Equal-Budget Trigger Benchmark) ===")
    res_8 = run_item8_all()
    p_8 = raw_dir / "item8_wake_triggers.json"
    p_8.write_text(json.dumps(res_8, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Done Item 8 in", res_8["elapsed_seconds"], "s")

    # Fetch live Ubuntu replica natural 9B traces so they are included in the Blind Review Pack & Unblind Map!
    ubuntu_live_traces_for_blind: list[dict[str, Any]] = []
    try:
        import paramiko
        sys.path.insert(0, str(R12_ROOT.parent / "round11_open_ended_individual"))
        from deployment.deploy_ubuntu import _load_ssh_creds, _exec
        host, user, pw = _load_ssh_creds(Path(r"D:\project\zerobot-02\env.txt"))
        cl = paramiko.SSHClient(); cl.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        cl.connect(host, username=user, password=pw, timeout=15)
        try:
            rc_t, out_t, _ = _exec(cl, "curl -sS http://127.0.0.1:18702/api/traces", timeout=15)
            if rc_t == 0 and out_t.strip().startswith("{"):
                for tr in json.loads(out_t).get("traces", []):
                    lm = json.loads(tr.get("llm_meta_json") or "{}")
                    ubuntu_live_traces_for_blind.append({
                        "policy": tr.get("retrieval_policy", "policy_C_h_entity"),
                        "label": f"ubuntu_replica_trace_{tr['trace_id']}_tick_{tr['tick']}_{tr.get('consequence','')}",
                        "pair_id": f"ubuntu_live_tick_{tr['tick']}",
                        "temperature": 0.35,
                        "prompt_sent_exact": tr.get("full_visible_prompt", ""),
                        "raw_visible_output": tr.get("raw_visible_output", ""),
                        "ok": True,
                        "model_returned": lm.get("model_returned", "01-ai/Yi-1.5-9B"),
                        "active_lora_returned": lm.get("active_lora", "v18"),
                        "total_tokens": int(lm.get("tokens", 0)),
                        "latency_sec": float(lm.get("latency", 0.0)),
                        "error": "",
                    })
        finally:
            cl.close()
    except Exception as exc:
        print("Warning fetching Ubuntu traces for blind pack:", exc)

    print("=== [3/5] Running Items 9, 10, 11, 12 (Fresh 24-Record Corpus, 3 Prompt Conditions, Revisit, Delegation + 4 budgeted 9B calls) ===")
    corpus_path = R12_ROOT / "data_r12" / "fresh_unseen_corpus.json"
    res_912 = run_items9_10_11_12(
        corpus_path,
        real_llm=real_llm,
        item7_stage2_records=ubuntu_live_traces_for_blind,
        code_version="round12.bcad6f2",
    )
    p_912 = raw_dir / "items_9_10_11_12_open_inquiry.json"
    p_912.write_text(json.dumps(res_912, indent=2, ensure_ascii=False), encoding="utf-8")

    # Emit standalone Blind Review Pack & Unblind Map (Item 15!)
    p_blind = R12_ROOT / "BLIND_REVIEW_PACK.json"
    p_unblind = R12_ROOT / "UNBLIND_MAP_AND_EVIDENCE_INDEX.json"
    p_blind.write_text(json.dumps(res_912["blind_review_pack"], indent=2, ensure_ascii=False), encoding="utf-8")
    p_unblind.write_text(json.dumps(res_912["unblind_map_and_evidence_index"], indent=2, ensure_ascii=False), encoding="utf-8")
    _write_blind_and_unblind_md(res_912["blind_review_pack"], res_912["unblind_map_and_evidence_index"])
    print("Done Items 9-12 in", res_912["elapsed_seconds"], "s | budget:", gov.rolling_usage())

    print("=== [4/5] Running Item 13 (All 5 Round 11 Gap Fixes, incl. Qwen2.5-0.5B Shortcut Audit) ===")
    res_13 = run_all_item13_fixes()
    p_13 = raw_dir / "item13_r11_gap_fixes.json"
    p_13.write_text(json.dumps(res_13, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Done Item 13 in", res_13["elapsed_seconds"], "s")

    print("=== [5/5] Running Item 14 (Replica Crash, Post-Checkpoint Gap, Timeout & Budget Persistence Suite) ===")
    res_14 = run_item14_crash_recovery_suite(backup_path)
    p_14 = raw_dir / "item14_replica_crash_recovery.json"
    p_14.write_text(json.dumps(res_14, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Done Item 14 in", res_14["elapsed_seconds"], "s")

    # Assemble master RESULTS_R12.json
    artifact_files = {
        "items_5_6_7_memory_flow": p_567,
        "item8_wake_triggers": p_8,
        "items_9_10_11_12_open_inquiry": p_912,
        "item13_r11_gap_fixes": p_13,
        "item14_replica_crash_recovery": p_14,
        "blind_review_pack": p_blind,
        "unblind_map_and_evidence_index": p_unblind,
    }
    usage = gov.rolling_usage()
    master = {
        "round": "round12_memory_flow_and_open_inquiry",
        "baseline_commit": "f251bf76fbda6665a9494d2b564520742143ca4b",
        "executed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_metadata": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
            "ubuntu_live_calls_counted_in_shared_window": 3,
            "ubuntu_live_tokens_counted_in_shared_window": 445,
            "interrupted_task833_calls_counted_in_shared_window": 3,
            "interrupted_task833_tokens_counted_conservatively": 876,
            "local_experiment_budget_usage": usage,
            "combined_1h_calls_total": 6 + usage["calls_used_1h"],
            "combined_1h_tokens_total": 1321 + usage["tokens_used_1h"],
            "combined_cap_respected": bool((6 + usage["calls_used_1h"]) <= 10 and (1321 + usage["tokens_used_1h"]) <= 2000),
        },
        "artifacts": {
            k: {"file": v.relative_to(R12_ROOT).as_posix(), "sha256": _sha256_file(v)}
            for k, v in artifact_files.items()
        },
        "key_summaries": {
            "item5_modes": {
                m: {k: v for k, v in d.items() if k != "prompts"}
                for m, d in res_567["item5"]["modes"].items()
            },
            "item6_summary_by_probe": res_567["item6"]["summary_by_probe"],
            "item7_stage1_summary": res_567["item7"]["stage1_input_retrieval_summary"],
            "item8_equal_budget_benchmark": res_8["equal_budget_trigger_benchmark"]["summary"],
            "item13_fix_B7": res_13["fix_B7"]["summary"],
            "item13_fix_C": {k: v for k, v in res_13["fix_C"].items() if k != "samples"},
            "item13_fix_D": {
                "r11_12_transcripts_counts": res_13["fix_D"]["r11_12_transcripts_counts"],
                "edge_case_accuracy": res_13["fix_D"]["edge_case_accuracy"],
            },
            "item13_fix_E": res_13["fix_E"],
            "item13_fix_F": {k: v for k, v in res_13["fix_F"].items() if k != "exact_prompt_samples"},
            "item14_scenarios": res_14["scenarios"],
        },
    }
    (R12_ROOT / "RESULTS_R12.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print("ALL ROUND 12 EXPERIMENTS COMPLETE. Combined 1h calls:", master["execution_metadata"]["combined_1h_calls_total"], "tokens:", master["execution_metadata"]["combined_1h_tokens_total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
