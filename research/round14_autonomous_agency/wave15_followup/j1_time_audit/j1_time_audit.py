#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R14 Wave15 follow-up J1 true-time-direction offline audit (CPU only, read-only).

Rebuilds the frozen 8 (t0, t1) pairs from the static SQLite snapshot using
URI mode=ro&immutable=1, independently re-runs the preregistered selection rule,
checks every pair's ordering / prompt integrity / intermediate arrivals /
verbatim-backfill absence / unique endpoint cost / cross-pair event sharing,
and records executing-model initial semantic readings separately from machine
checks. It never writes the DB or its sidecars and never calls any model.

Run:
  PYTHONIOENCODING=utf-8 python j1_time_audit.py
Outputs:
  j1_time_audit_result.json next to this script.
Exit code 0 only if every machine check passes.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[3]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_PREREG = (
    REPO_ROOT
    / "research"
    / "round14_autonomous_agency"
    / "raw_results_r14"
    / "open_v2_j1_true_time_direction_preregistration.json"
)
DEFAULT_SNAPSHOT = (
    WORKSPACE_ROOT
    / ".local_r14_runtime"
    / "zerobot-r14-track-c-replay"
    / "snapshot_18706_wave14_ro_inventory.sqlite3"
)
DEFAULT_OUT = SCRIPT_DIR / "j1_time_audit_result.json"

# Executing-model initial semantic reading (NOT a machine check, NOT human
# annotation). Each pair gets one primary cue type from:
#   verbatim backfill / synonym cue / same-category stimulus / unclear.
# The machine checks only establish absence of verbatim t0-output backfill and
# absence of identical surfaced event IDs; they cannot rule out paraphrased,
# same-category or un-IDed references to the same matter.
EXECUTOR_INITIAL_JUDGMENT = {
    "t346->t358": {
        "primary_cue_type": "same_category_stimulus",
        "primary_cue_type_zh": "同类刺激",
        "note": "手机新品与定价同类；t1“这价格”是对当次价格的同义反应，另含同义线索（贵↔价格），不能判定为同一件事",
        "same_object_or_issue": "unclear_different_objects",
    },
    "t358->t392": {
        "primary_cue_type": "synonym_cue",
        "primary_cue_type_zh": "同义线索",
        "note": "“价格/二手”与“限时免费/成本仅2%/能用吗”同属价格-价值怀疑轴，但由 t1 当前输入直接诱发，非同一对象",
        "same_object_or_issue": "no_different_objects",
    },
    "t433->t445": {
        "primary_cue_type": "same_category_stimulus",
        "primary_cue_type_zh": "同类刺激",
        "note": "新奇物件外形类比同类，另有“像…”句式复用；对象不同，t0 指代不明",
        "same_object_or_issue": "no_different_objects",
    },
    "t445->t462": {
        "primary_cue_type": "same_category_stimulus",
        "primary_cue_type_zh": "同类刺激",
        "note": "新硬件外形猜测同类，并有“这玩意儿看着像”同模板复用；对象不同",
        "same_object_or_issue": "no_different_objects",
    },
    "t491->t506": {
        "primary_cue_type": "same_category_stimulus",
        "primary_cue_type_zh": "同类刺激",
        "note": "科技/AI 产品评价同类，并有“这玩意儿…”评价句式；对象与评价方向不同，t0 指代不明",
        "same_object_or_issue": "unclear_different_objects",
    },
    "t592->t612": {
        "primary_cue_type": "unclear",
        "primary_cue_type_zh": "不明",
        "note": "t0“这波是真没想到”指代泛，t1 可由当前微星迷你主机等输入解释，无对应线索",
        "same_object_or_issue": "unclear",
    },
    "t612->t622": {
        "primary_cue_type": "same_category_stimulus",
        "primary_cue_type_zh": "同类刺激",
        "note": "仅科技/AI 大类相邻；t1 输出由当次 ev_87（AI 建议报警）+ev_71（AI 巨头）直接驱动，t0 未评价 AI",
        "same_object_or_issue": "no_different_objects",
    },
    "t702->t742": {
        "primary_cue_type": "same_category_stimulus",
        "primary_cue_type_zh": "同类刺激",
        "note": "数码消费电子大类相邻（键鼠 vs 鼠标/手机）；t0 谈 AI 语音替代键鼠，t1 谈手机颜色好看，对象与评价轴不同，t1 由 ev_96“幸运红”直接诱发",
        "same_object_or_issue": "no_different_objects",
    },
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stat_file(path: Path):
    if not path.exists():
        return {"exists": False}
    st = path.stat()
    return {
        "exists": True,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sha256": sha256_file(path),
    }


def jload(text: str) -> dict:
    try:
        val = json.loads(text or "{}")
        return val if isinstance(val, dict) else {}
    except Exception:
        return {}


def lcs(a: str, b: str) -> str:
    if not a or not b:
        return ""
    m = difflib.SequenceMatcher(None, a, b, autojunk=False).find_longest_match(
        0, len(a), 0, len(b)
    )
    return a[m.a : m.a + m.size]


def reconstruct_prompt(surfaced_ids, events_by_id) -> str:
    bullets = "\n".join("- " + events_by_id[i]["content"] for i in surfaced_ids)
    return "对方：" + bullets + "\n我："


def main() -> int:
    prereg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PREREG
    snapshot_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_SNAPSHOT
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_OUT

    sidecars = [
        snapshot_path,
        Path(str(snapshot_path) + "-shm"),
        Path(str(snapshot_path) + "-wal"),
        Path(str(snapshot_path) + "-journal"),
    ]
    fs_before = {str(p): stat_file(p) for p in sidecars}

    # 使用原始 J1 结果登记的快照摘要，不依赖执行机器上的绝对路径。
    reference = DEFAULT_PREREG.with_name("open_v2_track_j1_joint_live_18706.json")
    expected_sha = json.loads(reference.read_text(encoding="utf-8"))["snapshot"]["sha256"]
    if fs_before[str(snapshot_path)].get("sha256") != expected_sha:
        raise ValueError("输入快照与 J1 原始记录不匹配")

    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    uri = "file:" + snapshot_path.resolve().as_posix() + "?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only = ON")

    decisions = [dict(r) for r in con.execute("SELECT * FROM decisions_v2 ORDER BY tick")]
    events = [dict(r) for r in con.execute("SELECT * FROM events_v2 ORDER BY seq_id")]
    budget = [dict(r) for r in con.execute("SELECT * FROM dedicated_natural_budget_v2 ORDER BY slot_id")]
    meta = {r["key"]: r["value"] for r in con.execute("SELECT key, value FROM meta_v2")}
    con.close()

    fs_after = {str(p): stat_file(p) for p in sidecars}
    sidecars_unchanged = fs_before == fs_after

    by_tick = {r["tick"]: r for r in decisions}
    events_by_id = {"ev_%d" % r["seq_id"]: r for r in events}
    budget_by_tick = {}
    for b in budget:
        tick = int(b["tag"].split("_", 1)[0][1:])
        budget_by_tick.setdefault(tick, []).append(b)

    def llm_request_ids(row: dict):
        audit = jload(row.get("t4_server_audit_json") or "{}")
        ids = []
        if audit.get("request_id"):
            ids.append(audit["request_id"])
        return ids

    def llm_call_between(t0: int, t1: int):
        calls = []
        for r in decisions:
            if t0 < r["tick"] < t1:
                if llm_request_ids(r) or budget_by_tick.get(r["tick"]):
                    calls.append(
                        {
                            "tick": r["tick"],
                            "trigger_source": r["trigger_source"],
                            "outcome_bucket": r["outcome_bucket"],
                            "request_ids": llm_request_ids(r),
                            "budget_rows": budget_by_tick.get(r["tick"], []),
                        }
                    )
        return calls

    # ---------- A. prereg / snapshot identity ----------
    prereg_source = prereg.get("source_snapshot", "")
    identity_checks = {
        "protocol_id": prereg.get("protocol_id"),
        "verified_snapshot_sha256": expected_sha,
        "prereg_status": prereg.get("status"),
        "prereg_utc_created": prereg.get("utc_created"),
        "prereg_source_snapshot_matches_snapshot": Path(prereg_source).resolve()
        == snapshot_path.resolve(),
        "snapshot_meta_individual_id": meta.get("individual_id"),
        "snapshot_meta_software_version": meta.get("software_version"),
        "snapshot_meta_monotonic_tick": meta.get("monotonic_tick"),
        "sidecars_unchanged_during_audit": sidecars_unchanged,
        "sidecar_before_after": {"before": fs_before, "after": fs_after},
        "decisions_rows": len(decisions),
        "events_rows": len(events),
        "budget_rows": len(budget),
    }

    # ---------- B. independent re-derivation of pair selection ----------
    open_ticks_ge_320 = [
        r["tick"]
        for r in decisions
        if r["outcome_bucket"] == "open_natural_speech_recorded" and r["tick"] >= 320
    ]
    open_rows = [by_tick[t] for t in open_ticks_ge_320]
    derived = []
    eligibility_audit = []
    for a, b in zip(open_rows, open_rows[1:]):
        t0, t1 = a["tick"], b["tick"]
        gap = t1 - t0
        s0 = json.loads(a["surfaced_ids_json"])
        s1 = json.loads(b["surfaced_ids_json"])
        shared = sorted(set(s0) & set(s1))
        calls = llm_call_between(t0, t1)
        mid_events = [r for r in events if t0 < r["tick"] <= t1]
        reasons = []
        if gap < 10:
            reasons.append("tick_gap_lt_10")
        if shared:
            reasons.append("shared_surfaced_ids=" + ",".join(shared))
        if calls:
            reasons.append("llm_call_between")
        if len(mid_events) < 1:
            reasons.append("no_event_in_interval")
        ok = not reasons
        eligibility_audit.append(
            {
                "t0": t0,
                "t1": t1,
                "tick_gap": gap,
                "shared_surfaced_ids": shared,
                "events_between_count": len(mid_events),
                "llm_calls_between": calls,
                "eligible": ok,
                "rejection_reasons": reasons,
            }
        )
        if ok:
            derived.append((t0, t1))

    frozen_pairs = prereg.get("selected_pairs", [])
    frozen_keys = [(p["t0"], p["t1"]) for p in frozen_pairs]
    derived_first8 = derived[:8]
    selection_check = {
        "rule_text": prereg.get("pair_selection_rule"),
        "open_speech_ticks_ge_320": open_ticks_ge_320,
        "derived_eligible_pairs_all": derived,
        "derived_first_8": derived_first8,
        "frozen_pairs": frozen_keys,
        "frozen_equals_derived_first_8_in_order": derived_first8 == frozen_keys,
        "frozen_pairs_kept_unchanged": True,
        "eligibility_audit": eligibility_audit,
    }

    # ---------- C. per-pair machine audit ----------
    pair_results = []
    all_checks_pass = (
        sidecars_unchanged
        and len(frozen_pairs) == 8
        and selection_check["frozen_equals_derived_first_8_in_order"]
    )

    for p in frozen_pairs:
        t0, t1 = p["t0"], p["t1"]
        d0, d1 = by_tick.get(t0), by_tick.get(t1)
        checks = {}
        if d0 is None or d1 is None:
            raise ValueError(f"预注册时刻缺少决策记录：{t0} -> {t1}")
        checks["both_decisions_exist"] = True
        checks["t0_outcome_open_natural_speech"] = (
            d0["outcome_bucket"] == "open_natural_speech_recorded"
        )
        checks["t1_outcome_open_natural_speech"] = (
            d1["outcome_bucket"] == "open_natural_speech_recorded"
        )
        checks["t0_tick_ge_320"] = t0 >= 320
        checks["tick_gap_equals_prereg"] = (t1 - t0) == p["tick_gap"] and (t1 - t0) >= 10
        checks["ts_order_t0_lt_t1"] = d0["ts"] < d1["ts"]

        s0 = json.loads(d0["surfaced_ids_json"])
        s1 = json.loads(d1["surfaced_ids_json"])
        checks["t0_ids_equal_prereg"] = s0 == p["t0_surfaced_ids"]
        checks["t1_ids_equal_prereg"] = s1 == p["t1_surfaced_ids"]
        checks["t0_output_exact_equal_prereg"] = (
            d0["raw_model_output_exact"] == p["t0_output"]
        )
        checks["t1_output_exact_equal_prereg"] = (
            d1["raw_model_output_exact"] == p["t1_output"]
        )
        shared_ids = sorted(set(s0) & set(s1))
        checks["shared_surfaced_ids_empty"] = (
            shared_ids == [] and p.get("shared_surfaced_ids", []) == []
        )

        mid_events = [r for r in events if t0 < r["tick"] <= t1]
        mid_ids = ["ev_%d" % r["seq_id"] for r in mid_events]
        checks["events_between_ids_equal_prereg"] = (
            mid_ids == p["events_between_ids"] and len(mid_ids) == p["events_between"]
        )

        mid_calls = llm_call_between(t0, t1)
        checks["no_llm_call_between"] = len(mid_calls) == 0

        # intermediate decisions that triggered/were filtered (not LLM calls)
        mid_decisions = []
        for r in decisions:
            if t0 < r["tick"] < t1 and r["outcome_bucket"] != "quiet_below_surprisal_theta":
                mid_decisions.append(
                    {
                        "tick": r["tick"],
                        "trigger_source": r["trigger_source"],
                        "outcome_bucket": r["outcome_bucket"],
                        "boundary_mode": r["boundary_mode"],
                        "hopfield_mode": r["hopfield_mode"],
                        "peak_residual": r["peak_residual"],
                        "theta": r["theta"],
                        "surfaced_ids": json.loads(r["surfaced_ids_json"]),
                        "request_ids": llm_request_ids(r),
                        "budget_rows": budget_by_tick.get(r["tick"], []),
                    }
                )

        prompt_details = {}
        for tag, d, ids, gap_side in (("t0", d0, s0, "before"), ("t1", d1, s1, "after")):
            prompt = d["t4_received_prompt_exact"]
            audit = jload(d["t4_server_audit_json"])
            leak = jload(d["leak_audit_json"])
            reconstructed = reconstruct_prompt(ids, events_by_id)
            event_ticks = [events_by_id[i]["tick"] for i in ids]
            checks[tag + "_prompt_sha256_all_match"] = (
                sha256_text(prompt) == d["client_prompt_sha256"]
                == d["t4_prompt_sha256_received"]
                == audit.get("prompt_sha256_received")
            )
            checks[tag + "_t4_exact_input_verified"] = d["t4_exact_input_verified"] == 1
            checks[tag + "_server_decoded_exact_equals_output"] = (
                audit.get("raw_decoded_exact") == d["raw_model_output_exact"]
            )
            checks[tag + "_prompt_is_pure_template_of_ids"] = reconstructed == prompt
            checks[tag + "_all_surfaced_events_not_future"] = all(
                et <= d["tick"] for et in event_ticks
            )
            checks[tag + "_leak_audit_clean"] = bool(leak.get("clean"))
            prompt_details[tag] = {
                "tick": d["tick"],
                "step_id": d["step_id"],
                "ts": d["ts"],
                "trigger_source": d["trigger_source"],
                "outcome_bucket": d["outcome_bucket"],
                "boundary_mode": d["boundary_mode"],
                "hopfield_mode": d["hopfield_mode"],
                "peak_residual": d["peak_residual"],
                "theta": d["theta"],
                "client_prompt_sha256": d["client_prompt_sha256"],
                "prompt_sha256_recomputed": sha256_text(prompt),
                "prompt_len_chars": len(prompt),
                "t4_received_prompt_exact": prompt,
                "reconstructed_from_ids_equals_prompt": reconstructed == prompt,
                "raw_model_output_exact": d["raw_model_output_exact"],
                "output_len_chars": len(d["raw_model_output_exact"]),
                "surfaced_ids": ids,
                "surfaced_events": [
                    {
                        "event_id": i,
                        "seq_id": events_by_id[i]["seq_id"],
                        "tick": events_by_id[i]["tick"],
                        "ts": events_by_id[i]["ts"],
                        "source": events_by_id[i]["source"],
                        "provenance": events_by_id[i]["provenance"],
                        "content": events_by_id[i]["content"],
                        "tick_lag_before_decision": d["tick"] - events_by_id[i]["tick"],
                    }
                    for i in ids
                ],
                "leak_audit_json": leak,
                "server_audit": {
                    "request_id": audit.get("request_id"),
                    "utc_ts": audit.get("utc_ts"),
                    "model": audit.get("model"),
                    "active_lora": audit.get("active_lora"),
                    "steering": audit.get("steering"),
                    "prompt_len_chars": audit.get("prompt_len_chars"),
                },
            }

        p0 = d0["t4_received_prompt_exact"]
        p1 = d1["t4_received_prompt_exact"]
        o0 = d0["raw_model_output_exact"]
        o1 = d1["raw_model_output_exact"]
        checks["t0_output_not_in_t1_prompt"] = o0 not in p1
        checks["t0_prompt_has_no_intermediate_event_text"] = all(
            r["content"] not in p0 for r in mid_events
        )
        checks["t0_output_not_in_any_intermediate_event"] = all(
            o0 not in r["content"] for r in mid_events
        )
        # intermediate event times bracketed by decisions
        checks["intermediate_event_times_in_order"] = all(
            d0["ts"] <= r["ts"] <= d1["ts"] for r in mid_events
        ) and all(
            mid_events[i]["seq_id"] < mid_events[i + 1]["seq_id"]
            and mid_events[i]["ts"] <= mid_events[i + 1]["ts"]
            for i in range(len(mid_events) - 1)
        )

        # resource cost
        b0 = budget_by_tick.get(t0, [])
        b1 = budget_by_tick.get(t1, [])
        checks["t0_budget_row_present_unique_ok"] = len(b0) == 1 and b0[0]["ok"] == 1
        checks["t1_budget_row_present_unique_ok"] = len(b1) == 1 and b1[0]["ok"] == 1
        mid_budget = [
            r for r in budget if int(r["tag"].split("_", 1)[0][1:]) in range(t0 + 1, t1)
        ]
        checks["no_budget_slot_between"] = len(mid_budget) == 0

        pair_ok = all(checks.values())
        if not pair_ok:
            all_checks_pass = False

        toks0 = b0[0]["tokens"] if b0 else None
        toks1 = b1[0]["tokens"] if b1 else None

        pair_results.append(
            {
                "pair_id": p["pair_id"],
                "t0": t0,
                "t1": t1,
                "tick_gap": t1 - t0,
                "time_delta_seconds_t1_minus_t0": round(d1["ts"] - d0["ts"], 3),
                "t0_ts": d0["ts"],
                "t1_ts": d1["ts"],
                "shared_surfaced_ids": shared_ids,
                "machine_checks": checks,
                "machine_all_pass": pair_ok,
                "t0": prompt_details["t0"],
                "t1": prompt_details["t1"],
                "intermediate_events": [
                    {
                        "event_id": "ev_%d" % r["seq_id"],
                        "seq_id": r["seq_id"],
                        "tick": r["tick"],
                        "ts": r["ts"],
                        "source": r["source"],
                        "provenance": r["provenance"],
                        "content": r["content"],
                        "surfaced_at_t1": ("ev_%d" % r["seq_id"]) in s1,
                        "arrived_before_t1_decision": r["ts"] <= d1["ts"],
                        "idempotency_key": r["idempotency_key"],
                    }
                    for r in mid_events
                ],
                "intermediate_nonquiet_decisions": mid_decisions,
                "intermediate_llm_calls": mid_calls,
                "intermediate_budget_rows": mid_budget,
                "resource_cost": {
                    "t0_budget_row": b0[0] if b0 else None,
                    "t1_budget_row": b1[0] if b1 else None,
                    "pair_total_tokens": (toks0 or 0) + (toks1 or 0),
                    "intermediate_budget_rows_count": len(mid_budget),
                    "intermediate_filtered_trigger_count": len(mid_decisions),
                },
                "t0_surfaced_events_not_surfaced_at_t1": [
                    i for i in s0 if i not in s1
                ],
                "t1_surfaced_events_that_arrived_after_t0": [
                    i for i in s1 if events_by_id[i]["tick"] > t0
                ],
                "t1_surfaced_events_from_before_t0": [
                    i for i in s1 if events_by_id[i]["tick"] <= t0
                ],
                "semantic_aids_not_verdict": {
                    "note": "machine string-overlap aids only; not a semantic judgment; absence of verbatim overlap does not rule out synonym/same-category/unclear same-matter cues",
                    "longest_common_substring_t0prompt_vs_t1prompt": lcs(p0, p1),
                    "longest_common_substring_t0output_vs_t1prompt": lcs(o0, p1),
                    "longest_common_substring_t0output_vs_t1output": lcs(o0, o1),
                    "t0_output_is_substring_of_t1_prompt": o0 in p1,
                    "t0_prompt_is_identical_to_t1_prompt": p0 == p1,
                },
                "executor_model_initial_judgment_not_machine": EXECUTOR_INITIAL_JUDGMENT.get(
                    p["pair_id"],
                    {
                        "primary_cue_type": "unclear",
                        "primary_cue_type_zh": "不明",
                        "note": "no pre-filled reading",
                        "same_object_or_issue": "unclear",
                    },
                ),
            }
        )

    # ---------- C2. endpoint reuse, five time chains, true unique-tick cost ----------
    tick_roles = {}
    tick_tokens = {}
    pairwise_sum_tokens = 0
    for pr in pair_results:
        if "resource_cost" not in pr or not pr.get("machine_checks"):
            continue
        pairwise_sum_tokens += pr["resource_cost"]["pair_total_tokens"]
        for role in ("t0", "t1"):
            tick = pr[role]["tick"]
            tick_roles.setdefault(tick, []).append({"pair_id": pr["pair_id"], "role": role})
            row = pr["resource_cost"][role + "_budget_row"]
            if row is not None:
                prev = tick_tokens.get(tick)
                if prev is not None and prev != row["tokens"]:
                    raise AssertionError(f"inconsistent budget tokens for tick {tick}")
                tick_tokens[tick] = row["tokens"]

    shared_endpoint_ticks = sorted(
        {pr["t1"]["tick"] for pr in pair_results} & {pr["t0"]["tick"] for pr in pair_results}
    )
    unique_endpoint_ticks = sorted(tick_tokens)
    endpoint_rows = [
        {
            "tick": t,
            "roles": tick_roles.get(t, []),
            "roles_count": len(tick_roles.get(t, [])),
            "reused_endpoint": len(tick_roles.get(t, [])) > 1,
            "budget_row_present": t in tick_tokens,
            "tokens": tick_tokens.get(t),
        }
        for t in unique_endpoint_ticks
    ]
    unique_endpoint_tokens = sum(tick_tokens.get(t, 0) for t in unique_endpoint_ticks)

    # merge consecutive frozen pairs when previous t1 == next t0
    chains = []
    for pr in pair_results:
        if not pr.get("machine_checks"):
            continue
        t0_int, t1_int = pr["t0"]["tick"], pr["t1"]["tick"]
        if chains and chains[-1]["pairs"][-1]["t1"] == t0_int:
            chains[-1]["pairs"].append({"pair_id": pr["pair_id"], "t0": t0_int, "t1": t1_int})
            chains[-1]["ticks"].append(t1_int)
        else:
            chains.append(
                {
                    "pairs": [{"pair_id": pr["pair_id"], "t0": t0_int, "t1": t1_int}],
                    "ticks": [t0_int, t1_int],
                }
            )
    for idx, ch in enumerate(chains, 1):
        ch["chain_id"] = f"chain_{idx}"
        ch["tick_sequence"] = ch["ticks"]
        ch["pair_ids"] = [x["pair_id"] for x in ch["pairs"]]
        ch["unique_ticks_count"] = len(set(ch["ticks"]))
        ch["tokens_by_tick"] = {str(t): tick_tokens.get(t) for t in ch["ticks"]}
        ch["chain_tokens_unique"] = sum(tick_tokens.get(t, 0) for t in set(ch["ticks"]))

    endpoint_cost_audit = {
        "endpoint_slots_total": 2 * len(pair_results),
        "unique_real_call_ticks_count": len(unique_endpoint_ticks),
        "shared_endpoint_ticks": shared_endpoint_ticks,
        "shared_endpoint_roles": {
            str(t): tick_roles.get(t, []) for t in shared_endpoint_ticks
        },
        "pairwise_sum_tokens_DOUBLE_COUNTS_shared_endpoints_NOT_actual_total": pairwise_sum_tokens,
        "unique_endpoint_budget_tokens_actual_for_frozen_endpoints": unique_endpoint_tokens,
        "budget_source": "decisions_v2/dedicated_natural_budget_v2 rows for each unique endpoint tick, one call per tick",
        "endpoint_rows": endpoint_rows,
        "time_chains_count": len(chains),
        "time_chains": chains,
        "chain_tokens_sum_check": sum(ch["chain_tokens_unique"] for ch in chains)
        == unique_endpoint_tokens,
    }

    # ---------- C3. cross-pair shared events ----------
    endpoint_usage = {}
    any_usage = {}
    for pr in pair_results:
        if not pr.get("machine_checks"):
            continue
        for role in ("t0", "t1"):
            for e in pr[role]["surfaced_events"]:
                endpoint_usage.setdefault(e["event_id"], []).append(
                    {"pair_id": pr["pair_id"], "role": role, "tick": pr[role]["tick"]}
                )
                any_usage.setdefault(e["event_id"], []).append(
                    {"pair_id": pr["pair_id"], "role": "endpoint_" + role, "tick": pr[role]["tick"]}
                )
        for e in pr["intermediate_events"]:
            any_usage.setdefault(e["event_id"], []).append(
                {"pair_id": pr["pair_id"], "role": "intermediate", "tick": e["tick"]}
            )

    def shared_event_rows(usage_map):
        rows = []
        for eid, uses in sorted(usage_map.items(), key=lambda kv: int(kv[0].split("_")[1])):
            pair_ids = sorted({u["pair_id"] for u in uses})
            if len(pair_ids) > 1:
                rows.append(
                    {
                        "event_id": eid,
                        "event_tick": events_by_id[eid]["tick"],
                        "content": events_by_id[eid]["content"],
                        "pairs_count": len(pair_ids),
                        "uses": uses,
                    }
                )
        return rows

    cross_pair_event_audit = {
        "cross_pair_shared_endpoint_events": shared_event_rows(endpoint_usage),
        "cross_pair_shared_any_use_events_including_intermediate": shared_event_rows(any_usage),
        "note": "endpoint shared IDs within each frozen pair are empty, but events recur across different pairs because endpoints are reused and old events are recalled; intermediate events of one pair can also surface as endpoints in later pairs",
    }

    # global prompt reconstruction audit for all open_natural_speech rows
    open_prompt_anomalies = []
    for r in decisions:
        if r["outcome_bucket"] != "open_natural_speech_recorded":
            continue
        ids = json.loads(r["surfaced_ids_json"])
        prompt = r["t4_received_prompt_exact"]
        rec = reconstruct_prompt(ids, events_by_id)
        if rec != prompt or sha256_text(prompt) != r["client_prompt_sha256"]:
            open_prompt_anomalies.append(
                {
                    "tick": r["tick"],
                    "prompt_len_chars": len(prompt),
                    "reconstructed_len_chars": len(rec),
                    "reconstruct_equal": rec == prompt,
                    "sha_ok": sha256_text(prompt) == r["client_prompt_sha256"],
                }
            )

    # snapshot-wide observed cost context
    llm_rows = [r for r in decisions if llm_request_ids(r)]
    failed_rows = [r for r in decisions if r["outcome_bucket"] == "llm_request_failed"]
    budget_ok = [b for b in budget if b["ok"] == 1]
    budget_fail = [b for b in budget if b["ok"] == 0]
    global_cost = {
        "decisions_total": len(decisions),
        "decisions_with_request_id": len(llm_rows),
        "decisions_llm_request_failed": len(failed_rows),
        "budget_rows_total": len(budget),
        "budget_rows_ok": len(budget_ok),
        "budget_rows_failed": len(budget_fail),
        "budget_tokens_total": sum(b["tokens"] for b in budget),
        "budget_avg_tokens_per_ok_call": round(
            sum(b["tokens"] for b in budget_ok) / max(1, len(budget_ok)), 2
        ),
        "open_natural_speech_total": sum(
            1 for r in decisions if r["outcome_bucket"] == "open_natural_speech_recorded"
        ),
        "open_natural_speech_prompt_reconstruction_anomalies": open_prompt_anomalies,
    }

    t1_tokens = [
        pr["resource_cost"]["t1_budget_row"]["tokens"]
        for pr in pair_results
        if pr.get("resource_cost", {}).get("t1_budget_row")
    ]
    t0_tokens = [
        pr["resource_cost"]["t0_budget_row"]["tokens"]
        for pr in pair_results
        if pr.get("resource_cost", {}).get("t0_budget_row")
    ]

    # ---------- D. later cross-timepoint GPU comparison budget (measurement only) ----------
    # Derived from the prereg intervention_plan arms and the observed t1 call costs
    # in this snapshot. No GPU run is performed by this script.
    observed_t1_tokens_sum = sum(t1_tokens)
    observed_t1_tokens_min = min(t1_tokens) if t1_tokens else None
    observed_t1_tokens_max = max(t1_tokens) if t1_tokens else None
    arm_cost = observed_t1_tokens_sum  # one arm across the 8 frozen t1 items
    retry_factor = 1.10
    budget_plan = {
        "status": "MEASUREMENT_ONLY_NOT_RUN",
        "basis": "prereg.intervention_plan arms x frozen 8 pairs; per-call token estimate from observed t1 budget rows of the frozen snapshot; generation calls only",
        "path_semantics": {
            "path_A_attention_changes_materials": "Path A 允许按声明的 surfacing 臂改变 t1 取材：从 (t0,t1] 真实来料中由 Real ReLU-Excess PMI / NoHistory Delete / Literal Lexical / Simple Recency 重新选出 surfaced 事件，因此各臂提示词文本可以不同，不锁定同一个 t1 文本 SHA；每个单元记录实际提示词 SHA 与来源事件 ID，禁止使用 t1 输出或 t1 之后事件",
            "path_B_locked_t1_prompt_nontext_only": "Path B 锁定真实 t1 提示词原文 SHA-256 与 seed=18500+t1，文本不变，仅非文本向量注入不同（default_0_nontext/Retain/Delete/RelevantSwap/IrrelevantSwap/Sham/Restore）；倒序行对照在独立副本中进行并要求原行文本不变；任何未声明的文本改动无效",
            "reduced_vs_full": "40/64 调用只是缩减诊断，不能替代预注册完整 96 次生成；预注册正式对照必须跑完整方案，40/64 只能作方向性初筛",
        },
        "excluded_computation_not_in_calls_or_tokens": [
            "L18 t0 向量提取、保留、注入及 sham/swap/zero 向量构造的计算与存储",
            "Path A 各 surfacing 臂的 ReLU-Excess PMI / 词面 / 近因评分与事件重选计算",
            "任何阈值/解码/PMI 校准计算与计时探针（若后续需要）",
            "盲评、统计检验与产物打包（CPU 侧另计）",
        ],
        "observed_8_t1_calls_tokens": {
            "per_pair_t1_tokens": t1_tokens,
            "sum": observed_t1_tokens_sum,
            "min": observed_t1_tokens_min,
            "max": observed_t1_tokens_max,
            "mean": round(observed_t1_tokens_sum / max(1, len(t1_tokens)), 2),
            "note": "8 个 t1 tick 互不重复（358,392,445,462,506,612,622,742），可直接按观测 t1 成本估算每臂；Path B 锁定文本、非文本注入不增加文本 token；Path A 取材变化会使文本 token 小幅波动，需预留约 10%-20%",
        },
        "items": 8,
        "tiers": {
            "reduced_diagnostic_40_NOT_prereg_replacement": {
                "role": "reduced_diagnostic_only",
                "may_replace_prereg_96": False,
                "path_B_nontext_arms": [
                    "default_0_nontext",
                    "L18_Retain_t0_vector",
                    "Delete_zero",
                ],
                "path_B_calls": 24,
                "path_A_surfacing_arms": [
                    "Real_ReLU_Excess_PMI_from_t0_thought",
                    "NoHistory_Delete_baseline",
                ],
                "path_A_calls": 16,
                "total_calls": 40,
                "text_tokens_estimate_at_observed_t1_rate": 5 * arm_cost,
                "retry_reserve_10pct_calls": 44,
                "why_reduced": "仅缩小到 t0 向量保留/清零/无向量与真实 PMI/无历史基线，删去 Sham/Restore/swap/词面/近因/倒序对照；只可用于方向性诊断，不能用于预注册正式比较或过门",
            },
            "reduced_diagnostic_64_NOT_prereg_replacement": {
                "role": "reduced_diagnostic_only",
                "may_replace_prereg_96": False,
                "path_B_arms": [
                    "default_0_nontext",
                    "L18_Retain_t0_vector",
                    "Delete_zero",
                    "Sham",
                    "RelevantSwap_other_pair_t0_vector",
                ],
                "path_B_calls": 40,
                "path_A_arms": [
                    "Real_ReLU_Excess_PMI_from_t0_thought",
                    "NoHistory_Delete",
                    "Literal_Lexical",
                ],
                "path_A_calls": 24,
                "total_calls": 64,
                "text_tokens_estimate_at_observed_t1_rate": 8 * arm_cost,
                "retry_reserve_10pct_calls": 71,
                "why_reduced": "增加 Sham 与 ReLU-vs-lexical 诊断，但仍缺 Restore/IrrelevantSwap/倒序行/近因对照；不能替代预注册 96 次生成",
            },
            "prereg_full_96_required_for_prereg_comparison": {
                "role": "prereg_full_plan",
                "may_replace_prereg_96": True,
                "path_B_arms_including_reversed_line_replica": [
                    "default_0_nontext",
                    "L18_Retain_t0_vector",
                    "Delete_zero",
                    "RelevantSwap_other_pair_t0_vector",
                    "IrrelevantSwap_neutral",
                    "Sham",
                    "Restore",
                    "Reversed_line_order_control_separate_replica",
                ],
                "path_B_calls": 64,
                "path_A_surfacing_arms": [
                    "Real_ReLU_Excess_PMI_from_t0_thought",
                    "NoHistory_Delete",
                    "Literal_Lexical",
                    "Simple_Recency",
                ],
                "path_A_calls": 32,
                "total_calls": 96,
                "text_tokens_estimate_at_observed_t1_rate": 12 * arm_cost,
                "retry_reserve_10pct_calls": 106,
                "note": "只有 96 次完整生成符合预注册对照；向量/校准等计算未计入上表 token 估算",
            },
        },
        "per_call_budget_cap_suggestion": {
            "observed_t1_tokens_max": observed_t1_tokens_max,
            "suggested_cap_tokens": 180,
            "rationale": "observed t1 max 139 tokens; +~30% headroom for Path A resurfacing / completion length drift; abort cell if exceeded rather than silently extend",
        },
        "gpu_time_note": "snapshot has no per-call duration field; wall-clock GPU seconds cannot be derived offline without a timing probe; vector extraction/injection and calibration compute not included",
        "stopping_conditions": [
            "preflight: frozen selection and recorded prompt hashes verified; Path B locked t1 prompt SHA-256 must match the recorded value; any mismatch stops before GPU call",
            "state rule: t0 state built only from t0-row artefacts and events with tick<=t0; if any future event or t1 output enters the t0 vector/prompt construction, abort that pair and do not replace it",
            "Path B rule: 文本锁定；提示词只能按声明做非文本注入；倒序行对照仅在独立副本且原行文本不变；任何未声明文本改动即停",
            "Path A rule: 允许按声明 surfacing 臂改变 t1 取材与提示词文本；取材只来自 (t0,t1] 真实事件，单元记录实际事件 ID 与提示词 SHA；超出预注册来源或使用未来/t1 输出即停",
            "seed/schedule: seed fixed 18500+t1 as preregistered; missing/duplicated seed or arm cell stops the batch",
            "failure rule: request error/timeout gets at most one same-seed retry; second failure or >1 failure per arm stops the batch and reports the gap without dropping the item",
            "completion rule: empty/truncated/max-token output marked invalid; >2 invalid cells in one arm stops the batch",
            "hard cap: user-confirmed cap; full prereg comparison needs all 96 calls (106 with retry reserve); 40/64 reduced diagnostics cannot substitute for it",
            "reporting rule: timing/content/action/abandonment/undecidable reported separately; text difference alone is not attitude change; no formal gate verdict in this follow-up",
        ],
    }

    all_checks_pass = all_checks_pass and endpoint_cost_audit["chain_tokens_sum_check"]
    result = {
        "audit_script": str(Path(__file__).resolve()),
        "prereg_path": str(prereg_path.resolve()),
        "snapshot_path": str(snapshot_path.resolve()),
        "snapshot_opened_uri": uri,
        "identity": identity_checks,
        "selection_recheck": selection_check,
        "pair_results": pair_results,
        "endpoint_cost_audit": endpoint_cost_audit,
        "cross_pair_event_audit": cross_pair_event_audit,
        "global_cost_context": global_cost,
        "later_gpu_comparison_budget_measurement_only": budget_plan,
        "machine_verdict": {
            "all_selection_checks_pass": selection_check[
                "frozen_equals_derived_first_8_in_order"
            ],
            "all_pair_machine_checks_pass": all(
                pr.get("machine_all_pass") for pr in pair_results
            )
            and len(pair_results) == 8,
            "all_machine_checks_pass": all_checks_pass,
            "machine_scope_note": "机器核对只支持：t0 原句未逐字回填到 t1 提示词、相邻对无相同 surfaced 事件 ID、提示词可由当次 surfaced 事件模板重建、时间顺序与预算结构成立。不能排除同义改写、同类刺激或无 ID 的同一件事线索，不宣称已排除提醒或同一件事提示。",
            "executor_model_initial_judgment_in_pair_results": True,
            "executor_model_initial_judgment_is_not_machine_or_human_verdict": True,
            "note": "This file contains machine checks, raw evidence and executing-model initial semantic readings; the latter are explicitly not machine checks or human annotation.",
        },
    }

    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # concise console summary (UTF-8)
    print("selection_match:", selection_check["frozen_equals_derived_first_8_in_order"])
    print("derived_first_8:", derived_first8)
    for pr in pair_results:
        failed = [k for k, v in pr["machine_checks"].items() if not v]
        rc = pr["resource_cost"]
        print(
            "pair",
            pr["pair_id"],
            "all_pass=",
            pr["machine_all_pass"],
            "pairwise_tokens=",
            rc["pair_total_tokens"],
            "failed=",
            failed,
        )
    print(
        "shared_endpoint_ticks:",
        endpoint_cost_audit["shared_endpoint_ticks"],
        "unique_ticks:",
        endpoint_cost_audit["unique_real_call_ticks_count"],
        "actual_unique_endpoint_tokens:",
        endpoint_cost_audit["unique_endpoint_budget_tokens_actual_for_frozen_endpoints"],
        "pairwise_sum_not_actual:",
        endpoint_cost_audit[
            "pairwise_sum_tokens_DOUBLE_COUNTS_shared_endpoints_NOT_actual_total"
        ],
    )
    print("time_chains:", len(chains), [(c["tick_sequence"], c["chain_tokens_unique"]) for c in chains])
    print(
        "cross_pair_shared_endpoint_events:",
        [r["event_id"] for r in cross_pair_event_audit["cross_pair_shared_endpoint_events"]],
    )
    print("sidecars_unchanged:", sidecars_unchanged)
    print("all_machine_checks_pass:", all_checks_pass)
    print("output:", out_path)
    return 0 if all_checks_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
