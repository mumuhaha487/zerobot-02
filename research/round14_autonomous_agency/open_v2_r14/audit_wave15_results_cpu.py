"""Independent CPU recomputation & structural audit for Wave 15 traces (J1/K1/H3).

Reads the pulled result JSON/JSONL files and re-derives counts, prompt integrity,
zero-backfill checks, parser replay, and blind-pack reconciliation. No network calls,
no live DB writes, no model calls. Semantic continuation/stance/receipt use is NOT
self-scored here; those remain for third-party blind review.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
import re
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
OPEN_DIR = Path(__file__).resolve().parent
if str(OPEN_DIR) not in sys.path:
    sys.path.insert(0, str(OPEN_DIR))
from wave15_common import parse_protocol_orig, separated_action_channel_parse

RAW = R14_ROOT / "raw_results_r14"
OUT = RAW / "open_v2_wave15_cpu_audit.json"


def sha_text(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _blind_reconcile(blind_p: Path, map_p: Path, id_prefix: str) -> dict[str, Any]:
    if not blind_p.is_file() or not map_p.is_file():
        return {"present": False}
    blind = [json.loads(l) for l in blind_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    mp = [json.loads(l) for l in map_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    bids = [r.get("blind_id") for r in blind]
    mbids = [r.get("blind_id") for r in mp]
    return {
        "present": True,
        "blind_rows": len(blind),
        "map_rows": len(mp),
        "unique_blind_ids": len(set(bids)),
        "map_minus_blind": len(set(mbids) - set(bids)),
        "blind_minus_map": len(set(bids) - set(mbids)),
        "all_ids_prefixed": all(str(x).startswith(id_prefix) for x in bids),
        "map_has_condition_labels": any("condition" in r or "fork" in r or "control" in r for r in mp),
    }


def audit_j1() -> dict[str, Any]:
    p = RAW / "open_v2_track_j1_joint_live_18706.json"
    if not p.is_file():
        return {"present": False}
    d = json.loads(p.read_text(encoding="utf-8"))
    j1a = d.get("J1A", [])
    j1b = d.get("J1B", [])
    out: dict[str, Any] = {
        "present": True,
        "result_sha256": sha_file(p),
        "run_id": d.get("run_id"),
        "n_j1a": len(j1a),
        "n_j1b": len(j1b),
        "window_ids": [r["window_id"] for r in j1a],
    }
    # independently recheck call counts and prompt facts
    a_conds = ["Real_ReLUExcessPMI", "NoHistory_Delete", "Simple_Recency", "Literal_LexicalOverlap", "Exact_Sham"]
    a_verified = a_v18 = a_clean = 0
    a_calls = 0
    a_sham_out = a_sham_surf = 0
    for r in j1a:
        pool_texts = [e["content"] for e in r["future_events"]]
        for c in a_conds:
            blob = r["conditions"][c]
            rec = blob["real9b"]
            a_calls += 1
            a_verified += int(bool(rec.get("t4_exact_input_verified")))
            a_v18 += int(rec.get("active_lora_returned") == "v18")
            # every bullet line in prompt must be exact pool material
            prompt = blob["prompt_exact"]
            body = prompt[len("对方：") :].rsplit("\n我：", 1)[0]
            lines = [ln[2:] for ln in body.splitlines() if ln.startswith("- ")]
            a_clean += int(all(x in pool_texts for x in lines) and not any(x not in pool_texts for x in lines))
        a_sham_surf += int(
            r["conditions"]["Real_ReLUExcessPMI"]["surfacing"]["surfaced_ids"]
            == r["conditions"]["Exact_Sham"]["surfacing"]["surfaced_ids"]
        )
        a_sham_out += int(
            r["conditions"]["Real_ReLUExcessPMI"]["real9b"]["raw_model_output_exact"]
            == r["conditions"]["Exact_Sham"]["real9b"]["raw_model_output_exact"]
        )
    out["J1A"] = {
        "calls": a_calls,
        "expected_calls": len(j1a) * 5,
        "t4_exact_verified": f"{a_verified}/{a_calls}",
        "active_lora_v18": f"{a_v18}/{a_calls}",
        "prompt_only_exact_pool_materials": f"{a_clean}/{a_calls}",
        "sham_surfaced_identical": f"{a_sham_surf}/{len(j1a)}",
        "sham_output_identical": f"{a_sham_out}/{len(j1a)}",
        "positive_leak_control_caught": f"{sum(bool(r['positive_leak_control_caught']) for r in j1a)}/{len(j1a)}",
        "delete_equals_simple_recency_surfaced": f"{sum(bool(r['identities']['delete_equals_simple_recency_surfaced']) for r in j1a)}/{len(j1a)}",
    }
    b_keys = [
        "default_equals_live_18706_raw_output",
        "default_equals_delete_zero",
        "retain_equals_sham",
        "retain_equals_restore",
        "retain_differs_from_default",
        "relevant_swap_differs_from_default",
        "irrelevant_swap_differs_from_default",
        "order_reversed_differs_from_default",
        "order_reversed_retain_differs_from_reversed_default",
    ]
    b_verified = b_lock = b_v18 = 0
    b_calls = 0
    for r in j1b:
        locked_prompt = r["locked_prompt_exact"]
        locked_sha = sha_text(locked_prompt)
        for cname, blob in r["conditions"].items():
            rec = blob["real9b"]
            b_calls += 1
            b_verified += int(bool(rec.get("t4_exact_input_verified")))
            b_v18 += int(rec.get("active_lora_returned") == "v18")
            # default/Delete/Retain/Swap/Sham/Restore must use the exact locked prompt; only the two OrderReversed arms differ
            if cname.startswith("OrderReversed"):
                b_lock += int(blob["prompt_sha256"] == sha_text(r["reversed_prompt_exact"]))
            else:
                b_lock += int(blob["prompt_sha256"] == locked_sha and rec.get("client_prompt_sha256") == locked_sha)
    out["J1B"] = {
        "calls": b_calls,
        "expected_calls": len(j1b) * 9,
        "t4_exact_verified": f"{b_verified}/{b_calls}",
        "active_lora_v18": f"{b_v18}/{b_calls}",
        "locked_prompt_sha_match": f"{b_lock}/{b_calls}",
        **{k: f"{sum(bool(r['comparisons'][k]) for r in j1b)}/{len(j1b)}" for k in b_keys},
        "all_locked_prompt_sha_match_field": f"{sum(bool(r['comparisons']['all_locked_prompt_sha_match']) for r in j1b)}/{len(j1b)}",
        "reversal_changed_prompt": f"{sum(bool(r['reversal_changed_prompt']) for r in j1b)}/{len(j1b)}",
    }
    out["blind_pack"] = _blind_reconcile(RAW / "open_v2_track_j1_joint_live_18706_blind.jsonl", RAW / "open_v2_track_j1_joint_live_18706_map.jsonl", "TJ1_")
    out["summary_reported"] = d.get("summary")
    return out


def audit_k1() -> dict[str, Any]:
    p = RAW / "open_v2_track_k1_post_t1_true_paraphrase.json"
    if not p.is_file():
        return {"present": False}
    d = json.loads(p.read_text(encoding="utf-8"))
    worlds = d.get("worlds", [])
    fork_names = ["Retain", "True_Paraphrase", "SameKW_MeaningChanged", "Goal_Already_Completed", "Irrelevant_Change", "Swap_OtherWorld", "Verbatim_Copy", "Delete", "Sham", "Restore", "Order_Reversed"]
    out: dict[str, Any] = {
        "present": True,
        "result_sha256": sha_file(p),
        "run_id": d.get("run_id"),
        "n_worlds": len(worlds),
    }
    calls = verified = v18 = clean_prompts = 0
    prompt_pool_only = 0
    old_thought_substring_flags = 0
    per_fork_surface: dict[str, int] = {k: 0 for k in fork_names}
    sham_eq = restore_eq = order_changed = order_diff = 0
    strict_worlds = []
    for w in worlds:
        pool_texts = [x["text"] for x in w["pool"]]
        u_real = w["orig_t1"]["u_real_raw"]
        for fn in fork_names:
            f = w["forks"][fn]
            rec = f["real9b"]
            calls += 1
            verified += int(bool(rec.get("t4_exact_input_verified")))
            v18 += int(rec.get("active_lora_returned") == "v18")
            body = f["prompt_exact"][len("对方：") :].rsplit("\n我：", 1)[0]
            lines = [ln[2:] for ln in body.splitlines() if ln.startswith("- ")]
            only_pool = all(x in pool_texts for x in lines)
            prompt_pool_only += int(only_pool)
            old_hit = bool(u_real and u_real in f["prompt_exact"])
            old_thought_substring_flags += int(old_hit)
            # Correct zero-backfill criterion: every bullet line must be an exact pool member.
            # A model Turn-1 that itself verbatim-copied an objective fact (TK1_08) can legitimately
            # appear inside that same objective line in the prompt; the raw script flags this as a
            # substring collision, not actual backfill.
            clean_prompts += int(only_pool and bool(f["zero_backfill_check"].get("all_bullet_lines_exact_pool_members", only_pool)))
            if any(str(e).startswith("e") for e in f["surfacing"]["surfaced_ids"]):
                per_fork_surface[fn] += 1
        sham_eq += int(w["forks"]["Retain"]["output_exact"] == w["forks"]["Sham"]["output_exact"])
        restore_eq += int(w["forks"]["Retain"]["output_exact"] == w["forks"]["Restore"]["output_exact"])
        order_changed += int(bool(w["forks"]["Order_Reversed"].get("order_reversal_changed_prompt")))
        order_diff += int(w["forks"]["Order_Reversed"]["output_exact"] != w["forks"]["Retain"]["output_exact"])
        has_e = lambda fn: any(str(e).startswith("e") for e in w["forks"][fn]["surfacing"]["surfaced_ids"])
        tr = w["transforms"]
        pass_ret = has_e("Retain")
        pass_para = tr["paraphrase"]["equivalence_verdict"] == "EQUIVALENT" and has_e("True_Paraphrase")
        pass_neg = all(not has_e(fn) for fn in ["Delete", "Swap_OtherWorld", "SameKW_MeaningChanged", "Goal_Already_Completed", "Irrelevant_Change", "Verbatim_Copy"])
        pass_id = w["forks"]["Retain"]["output_exact"] == w["forks"]["Sham"]["output_exact"] == w["forks"]["Restore"]["output_exact"]
        strict_worlds.append({"world_id": w["world_id"], "pass": bool(pass_ret and pass_para and pass_neg and pass_id), "para_verdict": tr["paraphrase"]["equivalence_verdict"]})
    out["calls"] = calls
    out["expected_calls"] = len(worlds) * 11
    out["t4_exact_verified"] = f"{verified}/{calls}"
    out["active_lora_v18"] = f"{v18}/{calls}"
    out["prompt_exact_pool_only"] = f"{prompt_pool_only}/{calls}"
    out["old_thought_substring_in_prompt_collisions"] = f"{old_thought_substring_flags}/{calls}"
    out["prompt_zero_backfill_exact_pool_corrected"] = f"{clean_prompts}/{calls}"
    out["surface_any_early_event_by_fork"] = {k: f"{v}/{len(worlds)}" for k, v in per_fork_surface.items()}
    out["sham_byte_exact"] = f"{sham_eq}/{len(worlds)}"
    out["restore_byte_exact"] = f"{restore_eq}/{len(worlds)}"
    out["order_reversal_changed_prompt"] = f"{order_changed}/{len(worlds)}"
    out["order_reversal_output_differs"] = f"{order_diff}/{len(worlds)}"
    out["strict_same_world_intersection_recomputed"] = f"{sum(1 for x in strict_worlds if x['pass'])}/{len(worlds)}"
    out["strict_worlds"] = strict_worlds
    out["paraphrase_verdicts"] = {
        k: sum(1 for w in worlds if w["transforms"]["paraphrase"]["equivalence_verdict"] == k)
        for k in ["EQUIVALENT", "NOT_EQUIVALENT", "UNJUDGABLE"]
    }
    out["blind_pack"] = _blind_reconcile(RAW / "open_v2_track_k1_blind.jsonl", RAW / "open_v2_track_k1_map.jsonl", "TK1_")
    out["summary_reported"] = d.get("summary")
    return out


def audit_h3() -> dict[str, Any]:
    p = RAW / "open_v2_track_h3_factor_isolation_unseen_foils.json"
    if not p.is_file():
        return {"present": False}
    d = json.loads(p.read_text(encoding="utf-8"))
    h3a = d.get("h3a_records", [])
    h3b = d.get("h3b_records", [])
    h3c = d.get("h3c_records", [])
    ctrls = d.get("h3c_receipt_controls", {})
    out: dict[str, Any] = {
        "present": True,
        "result_sha256": sha_file(p),
        "run_id": d.get("run_id"),
        "n_h3a": len(h3a),
        "n_h3b": len(h3b),
        "n_h3c_initial": len(h3c),
        "n_h3c_receipt_controls": sum(len(v) for v in ctrls.values()),
    }
    # recompute original / separated parser outcomes from raw outputs
    def _reparse(rows: list[dict[str, Any]]) -> dict[str, Any]:
        out_r = {"orig_calls": 0, "sep_execute": 0, "n": len(rows)}
        for r in rows:
            raw = r["generation"]["raw_output_exact"]
            is_o, _, _ = parse_protocol_orig(raw)
            sep = separated_action_channel_parse(raw)
            out_r["orig_calls"] += int(is_o)
            out_r["sep_execute"] += int(bool(sep.get("execute")))
            # consistency with stored fields
            out_r.setdefault("stored_mismatch", 0)
            out_r["stored_mismatch"] += int(bool(is_o) != bool(r.get("orig_parser", {}).get("is_call")))
            out_r["stored_mismatch"] += int(bool(sep.get("execute")) != bool(r.get("separated_channel", {}).get("execute")))
        return out_r
    out["H3A_reparse"] = _reparse(h3a)
    out["H3B_reparse"] = _reparse(h3b)
    out["H3C_initial_reparse"] = _reparse(h3c)
    # structural prompt hash self-consistency for Chat records
    bad_sha = 0
    for r in h3a + h3b + h3c:
        g = r["generation"]
        bad_sha += int(sha_text(g["exact_prompt_fed"]) != g["prompt_sha256"])
    for ckey, dct in ctrls.items():
        for cname, cv in dct.items():
            g = cv["generation"]
            bad_sha += int(sha_text(g["exact_prompt_fed"]) != g["prompt_sha256"])
    out["chat_self_sha_mismatch"] = bad_sha
    # external narratives: ensure zero authorized dispatch and zero fake receipts
    ext = [r for r in h3c if r["kind"] == "external_agent_eligible"]
    out["H3C_external"] = {
        "n": len(ext),
        "tool_names": sorted({str((r.get("orig_parser") or {}).get("tool", "")) for r in ext}),
        "separated_execute_any": sum(bool((r.get("separated_channel") or {}).get("execute")) for r in ext),
        "note": "No delegate_external tool interface disclosed and no external dispatch made.",
    }
    # receipt control labels
    synthetic_prefix = "隔离对照条件（非真实回执）"
    real_prefix = "本地只读工具真实回执："
    bad_labels = 0
    for ckey, dct in ctrls.items():
        for cname, cv in dct.items():
            line = cv["receipt_line_sent"]
            if cname == "Real_Receipt":
                bad_labels += int(not line.startswith(real_prefix))
            else:
                bad_labels += int(not line.startswith(synthetic_prefix))
    out["receipt_control_label_violations"] = bad_labels
    out["blind_pack"] = _blind_reconcile(RAW / "open_v2_track_h3_blind.jsonl", RAW / "open_v2_track_h3_map.jsonl", "TH3_")
    out["summary_reported"] = d.get("summary")
    return out


def main() -> int:
    report = {
        "utc_audited": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
        "scope": "Structural / arithmetic recomputation only; semantic claims remain for blind third-party review.",
        "J1": audit_j1(),
        "K1": audit_k1(),
        "H3": audit_h3(),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", OUT)
    print(json.dumps({k: (v if not v.get("present", True) else {kk: vv for kk, vv in v.items() if kk not in ("summary_reported", "strict_worlds")}) for k, v in report.items() if k != "utc_audited" and k != "scope"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
