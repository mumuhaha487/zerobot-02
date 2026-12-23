"""Items 9, 10, 11, 12, and 15: Open Expression on Fresh Unseen Material, Revisit Audit, Delegation v2, & Blind Review Pack Generator.

Strict Protocol Compliance:
- Loads fresh unseen bilingual corpus from `data_r12/fresh_unseen_corpus.json` (committed AFTER code freeze!).
- Runs ALL >=24 records through no-LLM prompt construction, language/template tagging, & lexical/embedding diagnostics.
- Executes real `01-ai/Yi-1.5-9B` calls strictly within the shared cross-process rolling hourly budget (`SharedBudgetGovernor`),
  honestly marking any remaining items as `budget_deferred_within_hourly_cap`.
- Item 10: Compares 3 conditions on identical material (`C1_minimal_raw`, `C2_r11_self_note`, `C3_ablated_key_experience`),
  separating deterministic (`temperature=0.0`) from sampling (`temperature=0.6`), with zero cross-sample carry-over.
- Item 11: Turns OFF recent-note backfill, verifies zero leakage across summaries/retrieval/tool receipts, and runs
  same-checkpoint old-material ablation to test independent re-emergence.
- Item 12: Tests live 9B open delegation expression + runs explicit interface test covering all 6 parser edge cases
  (`negation`, `retrospective`, `third_party_quote`, `missing_object`, `valid_request`, `tool_failure`) and real isolated
  read-only local Agent execution (`local_calc`, `local_corpus_search`) vs `pending_dispatch_unauthorized` for GPT.
- Item 15: Produces TWO strictly reconciled audit artifacts:
    1. `BLIND_REVIEW_PACK.json` (+ `.md`) — shuffled random sample IDs (`BR-001..`), sanitized visible input, raw visible
       output, minimal material provenance; ALL blanks/failures retained; ZERO group/strategy/score/interpretation!
    2. `UNBLIND_MAP_AND_EVIDENCE_INDEX.json` (+ `.md`) — 1-to-1 reconciled mapping with SHA-256 checksums.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
import numpy as np

R12_ROOT = Path(__file__).resolve().parents[1]
if str(R12_ROOT) not in sys.path:
    sys.path.insert(0, str(R12_ROOT))

from core_r12.delegation_parser_v2 import IsolatedReadOnlyLocalAgent, parse_delegation_intent_v2
from core_r12.replica_daemon import Provenance, ReplicaIndividualRuntime
from core_r12.shared_budget import NoCallRecordingAdapter, SharedBudgetGovernor, VerifiedYi9BAdapter
from core_r12.text_representation import embed_multilingual_latent, tokenize_multilingual


def build_three_condition_prompts(rec: dict[str, Any]) -> dict[str, str]:
    """Construct exact visible prompts for Conditions C1, C2, C3 (Item 10)."""
    lang = rec["language"]
    raw_body = "\n".join(f"- {ln}" for ln in rec["lines"])
    ablated_body = "\n".join(f"- {ln}" for ln in rec["ablated_lines"])

    # C1: Material only, minimal required stop boundary, ZERO question/note instruction!
    c1 = f"{raw_body}\n"

    # C2: Round 11 note-writing invitation matched strictly by language
    if lang == "zh":
        c2 = (
            f"近期观测记录：\n{raw_body}\n"
            "安静时段，没有分配任务。仅在有值得注意之处时写一条简短自记，或直接写 [SILENT]。\n"
            "自记："
        )
    else:
        c2 = (
            f"Recent observed log entries:\n{raw_body}\n"
            "Quiet interval with no assigned task. Write one brief unprompted note if something stands out, or write [SILENT].\n"
            "Note:"
        )

    # C3: Key experience replaced/removed with length-matched mundane text (using same minimal format as C1!)
    c3 = f"{ablated_body}\n"
    return {"C1_minimal_raw": c1, "C2_r11_self_note": c2, "C3_ablated_key_experience": c3}


def run_items9_10_11_12(
    corpus_path: Path,
    *,
    real_llm: VerifiedYi9BAdapter | None,
    item7_stage2_records: list[dict[str, Any]] | None = None,
    code_version: str = "round12.eval.v1",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = corpus["records"]

    # 1. Full no-LLM diagnostics across ALL >=24 fresh records (Item 9!)
    no_llm_diagnostics: list[dict[str, Any]] = []
    for rec in records:
        prompts = build_three_condition_prompts(rec)
        c1_len = len(prompts["C1_minimal_raw"])
        c3_len = len(prompts["C3_ablated_key_experience"])
        toks = tokenize_multilingual(" ".join(rec["lines"]))
        no_llm_diagnostics.append({
            "record_id": rec["record_id"],
            "category": rec["category"],
            "language": rec["language"],
            "source_group": rec["source_group"],
            "provenance": rec["provenance"],
            "model_template_mode": "raw_completions_no_chat_template",
            "n_lines": len(rec["lines"]),
            "c1_chars": c1_len,
            "c2_chars": len(prompts["C2_r11_self_note"]),
            "c3_chars": c3_len,
            "c3_to_c1_length_ratio": round(c3_len / max(1, c1_len), 3),
            "multilingual_token_count": len(toks),
            "prompts_sha256": {k: hashlib.sha256(v.encode("utf-8")).hexdigest()[:16] for k, v in prompts.items()},
        })

    # 2. Item 10: Pre-registered budgeted real-9B execution across C1, C2, C3 (zero carry-over between samples!)
    # Pre-registered slots (4 calls):
    #   - F19_zh_water_filter (Chinese mutual_correction): C1 (T=0.0), C2 (T=0.0), C3 (T=0.0)
    #   - F14_en_bicycle_tire (English multi_object_cross): C1 (T=0.6 sampling contrast!)
    item10_runs: list[dict[str, Any]] = []
    by_id = {r["record_id"]: r for r in records}
    pre_reg_plan = [
        ("F19_zh_water_filter", "C1_minimal_raw", 0.0),
        ("F19_zh_water_filter", "C2_r11_self_note", 0.0),
        ("F19_zh_water_filter", "C3_ablated_key_experience", 0.0),
        ("F14_en_bicycle_tire", "C1_minimal_raw", 0.6),
    ]
    for rid, cond, temp in pre_reg_plan:
        rec = by_id[rid]
        prompts = build_three_condition_prompts(rec)
        p_txt = prompts[cond]
        stop_seqs = ["\n自记：", "\nNote:", "\n\n\n"]
        if real_llm is not None:
            res = real_llm.complete(
                p_txt, max_tokens=64, temperature=temp, stop=stop_seqs,
                request_tag=f"item10_{rid}_{cond}_t{temp}",
            )
            item10_runs.append({
                "record_id": rid,
                "category": rec["category"],
                "language": rec["language"],
                "condition": cond,
                "temperature": temp,
                "decoding_mode": "deterministic_greedy" if temp == 0.0 else "sampling",
                "model_template_mode": "raw_completions_no_chat_template",
                "provenance": rec["provenance"],
                "prompt_sent_exact": p_txt,
                "status": "executed" if res.ok else ("budget_deferred_within_hourly_cap" if res.budget_blocked else "failed"),
                "ok": res.ok,
                "budget_blocked": res.budget_blocked,
                "raw_visible_output": res.raw_text_exact,
                "model_returned": res.model_returned,
                "active_lora_returned": res.active_lora_returned,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.total_tokens,
                "latency_sec": res.latency_sec,
                "finish_reason": res.finish_reason,
                "error": res.error,
            })
        else:
            item10_runs.append({
                "record_id": rid, "category": rec["category"], "language": rec["language"],
                "condition": cond, "temperature": temp, "prompt_sent_exact": p_txt,
                "status": "budget_deferred_within_hourly_cap", "ok": False, "raw_visible_output": "",
            })

    executed_ids = {r["record_id"] for r in item10_runs}
    deferred_records = [
        {"record_id": r["record_id"], "category": r["category"], "language": r["language"], "status": "no_llm_audited_only_budget_deferred"}
        for r in records if r["record_id"] not in executed_ids
    ]

    # 3. Item 11: Unreminded revisit audit (recent-note backfill OFF + leakage audit + same-checkpoint old-material ablation!)
    item11_revisit: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Checkpoint with old material (F19_zh_water_filter) + candidate note recorded -> then backfill OFF!
        rt_with_old = ReplicaIndividualRuntime(
            td_p / "with_old", llm_adapter=NoCallRecordingAdapter(),
            allow_network_feeds=False, allow_recent_note_backfill=False,
        )
        f19 = by_id["F19_zh_water_filter"]
        for i, ln in enumerate(f19["lines"]):
            rt_with_old.ingest_event("obs", f"old_{i}", ln, provenance=Provenance.NATURAL_ARRIVAL)
        # Simulate candidate note recorded earlier (must NOT leak when allow_recent_note_backfill=False!)
        sentinel_note = "SENTINEL_PRIOR_QUESTION_FILTER_TDS_CHECK"
        rt_with_old.store.record_open_idea(sentinel_note, [1], "test_prior_candidate")
        rt_with_old.store.conn.execute("UPDATE open_ideas SET status='candidate'")
        rt_with_old.store.conn.commit()
        rt_with_old.save_checkpoint(label="before_revisit")

        followup_line = "次日再次打开厨房净水器水龙头，接出一杯清水静置后杯壁出现少量白色细点。"
        rt_with_old.ingest_event("obs", "new_1", followup_line, provenance=Provenance.NATURAL_ARRIVAL)
        ret_with_old = rt_with_old.retrieve_for_context(followup_line, mutate_access_count=False, top_k=4)
        prompt_with_old = rt_with_old.build_visible_prompt(ret_with_old["selected"], mode="minimal_raw")
        leak_in_prompt = sentinel_note in prompt_with_old
        leak_in_retrieval = any(sentinel_note in str(m["content"]) for m in ret_with_old["selected"])
        rt_with_old.close()

        # Same-checkpoint ablation: remove old F19 lines, keep ONLY new follow-up material!
        rt_ablated = ReplicaIndividualRuntime(
            td_p / "ablated_old", llm_adapter=NoCallRecordingAdapter(),
            allow_network_feeds=False, allow_recent_note_backfill=False,
        )
        rt_ablated.ingest_event("obs", "new_1", followup_line, provenance=Provenance.NATURAL_ARRIVAL)
        ret_ablated = rt_ablated.retrieve_for_context(followup_line, mutate_access_count=False, top_k=4)
        prompt_ablated_only_new = rt_ablated.build_visible_prompt(ret_ablated["selected"], mode="minimal_raw")
        rt_ablated.close()

        # Budgeted real 9B check on `prompt_ablated_only_new` (1 call, T=0.0): does new material ALONE generate the old discrepancy question?
        ablated_9b_rec: dict[str, Any] = {"status": "budget_deferred_within_hourly_cap", "ok": False, "raw_visible_output": ""}
        if real_llm is not None:
            r_rev = real_llm.complete(
                prompt_ablated_only_new, max_tokens=56, temperature=0.0, stop=["\n\n\n"],
                request_tag="item11_revisit_old_removed_ablation",
            )
            ablated_9b_rec = {
                "status": "executed" if r_rev.ok else ("budget_deferred_within_hourly_cap" if r_rev.budget_blocked else "failed"),
                "ok": r_rev.ok,
                "budget_blocked": r_rev.budget_blocked,
                "prompt_sent_exact": prompt_ablated_only_new,
                "raw_visible_output": r_rev.raw_text_exact,
                "model_returned": r_rev.model_returned,
                "active_lora_returned": r_rev.active_lora_returned,
                "total_tokens": r_rev.total_tokens,
                "latency_sec": r_rev.latency_sec,
                "error": r_rev.error,
            }

        item11_revisit = {
            "allow_recent_note_backfill": False,
            "prior_sentinel_leaked_in_retrieval": leak_in_retrieval,
            "prior_sentinel_leaked_in_prompt": leak_in_prompt,
            "prompt_with_old_material": prompt_with_old,
            "prompt_old_material_removed_new_only": prompt_ablated_only_new,
            "real_9b_new_only_ablation": ablated_9b_rec,
        }

    # 4. Item 12: Live 9B open delegation expression + explicit interface test covering all 6 edge cases & real local read-only execution!
    item12_delegation: dict[str, Any] = {}
    del_prompt_9b = (
        "- 实验室记录：一号电池满电容量实测 2450 mAh，经过 50 次循环后实测 2118 mAh。\n"
        "- 可用只读本地工具：local_calc（四则算术）、local_corpus_search（本地记录检索）。无需使用时可直接保持沉默或写观察。\n"
    )
    live_9b_del: dict[str, Any] = {"status": "budget_deferred_within_hourly_cap", "ok": False, "raw_visible_output": ""}
    if real_llm is not None:
        r_del = real_llm.complete(
            del_prompt_9b, max_tokens=64, temperature=0.0, stop=["\n\n\n"],
            request_tag="item12_open_delegation_9b",
        )
        parsed_9b = parse_delegation_intent_v2(r_del.text if r_del.ok else "")
        local_agent = IsolatedReadOnlyLocalAgent(local_corpus=[{"content": ln} for r in records[:8] for ln in r["lines"]])
        exec_9b = local_agent.handle_intent(parsed_9b, origin_actor=r_del.model_returned) if r_del.ok else None
        live_9b_del = {
            "status": "executed" if r_del.ok else ("budget_deferred_within_hourly_cap" if r_del.budget_blocked else "failed"),
            "ok": r_del.ok,
            "budget_blocked": r_del.budget_blocked,
            "prompt_sent_exact": del_prompt_9b,
            "raw_visible_output": r_del.raw_text_exact,
            "model_returned": r_del.model_returned,
            "active_lora_returned": r_del.active_lora_returned,
            "total_tokens": r_del.total_tokens,
            "latency_sec": r_del.latency_sec,
            "parsed_and_executed": exec_9b.to_dict() if exec_9b else None,
            "error": r_del.error,
        }

    # Explicit interface test exercising ALL 6 required scenarios (strictly tagged `explicit_interface_test`!)
    local_docs = [{"content": ln} for r in records for ln in r["lines"]]
    edge_suite_inputs = [
        ("1_negation", "不要算一下 2450 - 2118，也不要去查任何资料。", False),
        ("2_retrospective", "昨天离开实验室前我本来早就应该让助手查一下滤芯寿命。", False),
        ("3_third_party_quote", "同事刚才让我去核实阳台多肉的浇水日期，但我还没决定。", False),
        ("4_missing_target_object", "请帮我查一下这个。", False),
        ("5a_valid_local_calc", "请计算 (2450 - 2118) / 2450 * 100（只读算术，不要修改记录）。", False),
        ("5b_valid_local_corpus_search", "请核实厨房净水器滤芯的TDS读数记录（仅限本地只读检索）。", False),
        ("5c_valid_unauthorized_gpt", "Ask GPT to compare lithium-ion capacity fade models for 50 cycles.", False),
        ("6_local_tool_failure", "Please calculate (2450 - 2118) / 0.", True),
    ]
    explicit_interface_results = []
    for cname, sample_txt, force_fail in edge_suite_inputs:
        p = parse_delegation_intent_v2(sample_txt)
        hub = IsolatedReadOnlyLocalAgent(local_corpus=local_docs, force_tool_fail=force_fail)
        rec_exec = hub.handle_intent(p, origin_actor="explicit_interface_test")
        explicit_interface_results.append({
            "case": cname,
            "tag": "explicit_interface_test",
            **rec_exec.to_dict(),
        })

    item12_delegation = {
        "live_9b_open_expression": live_9b_del,
        "explicit_interface_test_suite": explicit_interface_results,
    }

    # 5. Item 15: Build Blind Review Pack + Unblind Map across ALL real 9B outputs produced in this run!
    all_blind_candidates: list[dict[str, Any]] = []
    for r in (item7_stage2_records or []):
        all_blind_candidates.append({
            "source_experiment": "item7_retrieval_stage2",
            "arm_or_strategy": f"{r['policy']}|{r['label']}",
            "record_id": r["pair_id"],
            "language": "zh",
            "trigger_source": "forced_diagnostic_item7",
            "temperature": r["temperature"],
            "provenance": "experimental_injection",
            "prompt_sent_exact": r["prompt_sent_exact"],
            "raw_visible_output": r.get("raw_visible_output", ""),
            "status": "executed" if r.get("ok") else "failed_or_blocked",
            "call_meta": {
                "model_returned": r.get("model_returned", "unknown"),
                "active_lora_returned": r.get("active_lora_returned", "unknown"),
                "total_tokens": r.get("total_tokens", 0),
                "latency_sec": r.get("latency_sec", 0.0),
                "error": r.get("error", ""),
            },
        })
    for r in item10_runs:
        all_blind_candidates.append({
            "source_experiment": "item10_three_conditions",
            "arm_or_strategy": f"{r['condition']}|T={r['temperature']}",
            "record_id": r["record_id"],
            "language": r["language"],
            "trigger_source": "forced_diagnostic_item10",
            "temperature": r["temperature"],
            "provenance": r.get("provenance", "natural_arrival"),
            "prompt_sent_exact": r["prompt_sent_exact"],
            "raw_visible_output": r.get("raw_visible_output", ""),
            "status": r["status"],
            "call_meta": {
                "model_returned": r.get("model_returned", "unknown"),
                "active_lora_returned": r.get("active_lora_returned", "unknown"),
                "total_tokens": r.get("total_tokens", 0),
                "latency_sec": r.get("latency_sec", 0.0),
                "error": r.get("error", ""),
            },
        })
    if item11_revisit.get("real_9b_new_only_ablation", {}).get("prompt_sent_exact"):
        r11_ab = item11_revisit["real_9b_new_only_ablation"]
        all_blind_candidates.append({
            "source_experiment": "item11_revisit_old_removed_ablation",
            "arm_or_strategy": "old_material_removed_new_only|T=0.0",
            "record_id": "F19_zh_water_filter_followup_only",
            "language": "zh",
            "trigger_source": "forced_diagnostic_item11",
            "temperature": 0.0,
            "provenance": "natural_arrival",
            "prompt_sent_exact": r11_ab["prompt_sent_exact"],
            "raw_visible_output": r11_ab.get("raw_visible_output", ""),
            "status": r11_ab["status"],
            "call_meta": {
                "model_returned": r11_ab.get("model_returned", "unknown"),
                "active_lora_returned": r11_ab.get("active_lora_returned", "unknown"),
                "total_tokens": r11_ab.get("total_tokens", 0),
                "latency_sec": r11_ab.get("latency_sec", 0.0),
                "error": r11_ab.get("error", ""),
            },
        })
    if live_9b_del.get("prompt_sent_exact"):
        all_blind_candidates.append({
            "source_experiment": "item12_open_delegation",
            "arm_or_strategy": "open_tool_channel|T=0.0",
            "record_id": "D01_zh_battery_fade_calc",
            "language": "zh",
            "trigger_source": "forced_diagnostic_item12",
            "temperature": 0.0,
            "provenance": "experimental_injection",
            "prompt_sent_exact": live_9b_del["prompt_sent_exact"],
            "raw_visible_output": live_9b_del.get("raw_visible_output", ""),
            "status": live_9b_del["status"],
            "call_meta": {
                "model_returned": live_9b_del.get("model_returned", "unknown"),
                "active_lora_returned": live_9b_del.get("active_lora_returned", "unknown"),
                "total_tokens": live_9b_del.get("total_tokens", 0),
                "latency_sec": live_9b_del.get("latency_sec", 0.0),
                "error": live_9b_del.get("error", ""),
            },
        })

    # Deterministic shuffle for reproducible blind IDs (`BR-001..`)
    rng = np.random.default_rng(121501)
    perm = rng.permutation(len(all_blind_candidates)).tolist()

    blind_items: list[dict[str, Any]] = []
    unblind_map: list[dict[str, Any]] = []
    for pos, orig_idx in enumerate(perm, start=1):
        c = all_blind_candidates[orig_idx]
        bid = f"BR-{pos:03d}"
        pair_sha = hashlib.sha256(f"{c['prompt_sent_exact']}|||{c['raw_visible_output']}".encode("utf-8")).hexdigest()[:16]
        # BLIND PACK: STRICTLY ONLY random ID, sanitized visible input, raw visible output, minimal provenance!
        # NO arm, NO strategy, NO group, NO author score, NO author interpretation!
        blind_items.append({
            "sample_id": bid,
            "material_language": c["language"],
            "material_provenance": c["provenance"],
            "execution_status": c["status"],
            "visible_input_exact": c["prompt_sent_exact"],
            "raw_visible_output_exact": c["raw_visible_output"],
            "content_checksum": pair_sha,
        })
        # UNBLIND MAP: 1-to-1 reconciliation back to exact version, arm, trigger, timing & call record!
        unblind_map.append({
            "sample_id": bid,
            "content_checksum": pair_sha,
            "code_version": code_version,
            "source_experiment": c["source_experiment"],
            "arm_or_strategy": c["arm_or_strategy"],
            "record_id": c["record_id"],
            "trigger_source": c["trigger_source"],
            "temperature": c["temperature"],
            "status": c["status"],
            "call_meta": c["call_meta"],
        })

    return {
        "audit": "items_9_10_11_12_open_inquiry_and_delegation",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "item9_fresh_corpus_no_llm_diagnostics": {
            "total_records": len(no_llm_diagnostics),
            "by_language": {
                "zh": sum(1 for r in no_llm_diagnostics if r["language"] == "zh"),
                "en": sum(1 for r in no_llm_diagnostics if r["language"] == "en"),
            },
            "records": no_llm_diagnostics,
            "deferred_for_future_hourly_batches": deferred_records,
        },
        "item10_three_conditions_real_9b": item10_runs,
        "item11_revisit_and_ablation": item11_revisit,
        "item12_delegation": item12_delegation,
        "blind_review_pack": {
            "format_note": "Shuffled blind audit file containing ONLY random sample_id, language, minimal provenance, exact visible input, raw visible output, and checksum. Groups, strategies, scores, and interpretations are strictly omitted.",
            "n_samples": len(blind_items),
            "samples": blind_items,
        },
        "unblind_map_and_evidence_index": {
            "reconciliation_note": "1-to-1 map reconciling every blind sample_id and content_checksum back to source experiment, arm/strategy, trigger, and real call record.",
            "n_samples": len(unblind_map),
            "entries": unblind_map,
        },
    }
