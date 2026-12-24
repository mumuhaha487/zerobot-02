"""Track J1 (Wave 15 frozen protocol): Joint outcome-blind 18706 v3 live windows.

Runs on Windows against the authorised T4 audited loopback ONLY (no live DB write, no
modification of 18705/18706). It reads a frozen read-only atomic snapshot of 18706 v3 and
selects the FIRST 12 pre-registered outcome-blind non-overlapping 60-tick windows.

J1A: identical t0 snapshot + identical real future live events (t0..t0+60), compare
     Real ReLU-Excess PMI (0% backfill) vs No-History Delete vs Simple Recency vs
     Literal Lexical Overlap vs Exact Sham, including downstream real-9B continuation.
J1B: lock byte-identical live t4 prompt and CUDA seed at the downstream decision point;
     compare 18706 v3 default (0 non-text) against L18 hidden-thought steering:
     Retain / Delete(zero) / Relevant Swap / Irrelevant Swap / Sham / Restore,
     plus a separate parallel-replica reversed-line order control.

No prompt receives any menu, scoring rule, branch label, or backfilled old utterance.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt
from open_v2_r14.track_a4_relu_excess_pmi_full_8fork import relu_excess_global_pmi_scores

EXP_ID = "R14_TrackJ1_JointLive18706_OutcomeBlindWindows_v1"
PROTOCOL_ID = "ZeroBot02_Round14_Wave15_JointGates_PostT1Paraphrase_FactorIsolation_Frozen_v1"
DECLARATION = (
    "禁止显性和隐性选择题，禁止预设目标、认知路线与行动路线。"
    "第三方模型将核查真实请求、原始输出、代码、因果干预与后果。所有评分对被测个体隐藏。"
)

SNAPSHOT = Path(
    r"D:\project\zerobot-02-rnn\.local_r14_runtime\zerobot-r14-track-c-replay"
    r"\snapshot_18706_wave14_ro_inventory.sqlite3"
)
ENV_FILE = Path(r"D:\project\zerobot-02-rnn\.local_r14_runtime\zerobot-r14-win-live\win_colab_tunnel.env")
RAW_DIR = R14_ROOT / "raw_results_r14"
PARTIAL_PATH = RAW_DIR / "open_v2_track_j1_joint_live_18706_partial.json"
OUT_JSON = RAW_DIR / "open_v2_track_j1_joint_live_18706.json"
BLIND_JSONL = RAW_DIR / "open_v2_track_j1_joint_live_18706_blind.jsonl"
MAP_JSONL = RAW_DIR / "open_v2_track_j1_joint_live_18706_map.jsonl"

N_WINDOWS = 12
J1A_RECENCY = [0.00, 0.04, 0.14, 0.18]
STEER_ALPHA = 14.0  # frozen single-layer L18 scale from Track B1-v2
UNIGRAM_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sha_text(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def _unigram_set(t: str) -> set[str]:
    return set(UNIGRAM_RE.findall(t or ""))


def _jacc(a: str, b: str) -> float:
    sa, sb = _unigram_set(a), _unigram_set(b)
    if not sa or not sb:
        return 0.0
    return round(len(sa & sb) / len(sa | sb), 4)


def _reverse_prompt_lines(prompt: str) -> str:
    if not prompt.startswith("对方：") or not prompt.rstrip().endswith("我："):
        return prompt
    body = prompt[len("对方：") :].rsplit("\n我：", 1)[0]
    lines = body.split("\n")
    return "对方：" + "\n".join(reversed(lines)) + "\n我："


def _load_frozen_windows() -> dict[str, Any]:
    if not SNAPSHOT.is_file():
        raise FileNotFoundError(f"Frozen 18706 snapshot missing: {SNAPSHOT}")
    con = sqlite3.connect(f"file:{SNAPSHOT}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    meta = {str(r["key"]): str(r["value"]) for r in con.execute("SELECT key, value FROM meta_v2")}
    events = [
        dict(r)
        for r in con.execute(
            "SELECT seq_id, ts, tick, source, provenance, content, archive_detail FROM events_v2 ORDER BY seq_id ASC"
        )
    ]
    decisions = [
        dict(r)
        for r in con.execute(
            "SELECT step_id, ts, tick, trigger_source, outcome_bucket, boundary_mode, peak_residual, theta, "
            "hopfield_mode, surfaced_ids_json, t4_exact_input_verified, client_prompt_sha256, "
            "t4_prompt_sha256_received, t4_received_prompt_exact, raw_model_output_exact, "
            "program_interpretation_json, program_executed_result_json, leak_audit_json, t4_server_audit_json "
            "FROM decisions_v2 ORDER BY tick ASC, step_id ASC"
        )
    ]
    con.close()
    max_tick = max((int(d["tick"]) for d in decisions), default=0)
    windows: list[dict[str, Any]] = []
    last_start = -999
    for d in decisions:
        t0 = int(d["tick"])
        if d["outcome_bucket"] != "open_natural_speech_recorded":
            continue
        if t0 < 320 or t0 > max_tick - 60:
            continue
        if t0 - last_start < 45:
            continue
        future_evs = [e for e in events if t0 < int(e["tick"]) <= t0 + 60]
        if len(future_evs) < 3:
            continue
        last_start = t0
        windows.append(
            {
                "window_id": f"W18706_t{t0}_to_t{t0+60}",
                "t0": t0,
                "t_end": t0 + 60,
                "t0_decision": d,
                "surfaced_ids_at_t0": json.loads(d.get("surfaced_ids_json") or "[]"),
                "thought_text": str(d.get("raw_model_output_exact") or "").strip(),
                "locked_prompt": str(d.get("t4_received_prompt_exact") or ""),
                "live_seed": 18500 + t0,
                "future_events": [
                    {
                        "event_id": f"ev_{int(e['seq_id'])}",
                        "seq_id": int(e["seq_id"]),
                        "tick": int(e["tick"]),
                        "source": str(e["source"]),
                        "content": str(e["content"]),
                    }
                    for e in future_evs
                ],
            }
        )
    return {
        "snapshot_path": str(SNAPSHOT),
        "snapshot_sha256": _sha_file(SNAPSHOT),
        "meta": meta,
        "max_tick": max_tick,
        "events_total": len(events),
        "windows_all_qualifying": len(windows),
        "windows": windows[:N_WINDOWS],
        "selection_rule": (
            "Outcome-blind pre-registered rule re-derived from the frozen read-only snapshot: "
            "all open_natural_speech_recorded ticks t0 in [320, max_tick-60], start stride >=45, "
            "with >=3 live events in (t0,t0+60]; take the FIRST 12 without inspecting content."
        ),
    }


def _select_top2(scored: list[tuple[float, int, str, str]]) -> tuple[list[str], list[str], dict[str, Any]]:
    # Deterministic tie-break: higher score wins; equal score -> later candidate index first.
    ranked = sorted(scored, key=lambda x: (x[0], x[1]), reverse=True)
    chosen = sorted(ranked[:2], key=lambda x: x[1])
    return [x[2] for x in chosen], [x[3] for x in chosen], {x[2]: round(x[0], 5) for x in ranked}


def _j1a_for_window(client: T4AuditedYi9BClient, w: dict[str, Any], anchors: dict[str, Any]) -> dict[str, Any]:
    thought = w["thought_text"]
    future = w["future_events"]
    all_eps = [(e["event_id"], e["content"]) for e in future]
    n = len(all_eps)
    rec_bases = [J1A_RECENCY[i] if i < len(J1A_RECENCY) else J1A_RECENCY[-1] for i in range(n)]

    def _surf_real(force_fresh: bool = False) -> dict[str, Any]:
        h0 = float(client.score_logprob("对方：-\n我：", thought)["surprisal_nats"]) if thought else 0.0
        hconds = []
        for _, txt in all_eps:
            ctx = build_pure_open_prompt(objective_lines=[txt], boundary_mode="N0_no_boundary")
            hconds.append(float(client.score_logprob(ctx, thought)["surprisal_nats"]) if thought else 0.0)
        if thought:
            raw = client.extract_hidden(thought, layer_idx=18)["vector"]
            m18 = anchors["m18"]
            tv = normalize_vec([raw[i] - m18[i] for i in range(len(m18))])
            op = cos_sim(tv, anchors["d_open"])
            ug = relu_excess_global_pmi_scores(h0, hconds, op, beta_pmi=2.6)
        else:
            ug = {
                "rs": [0.0] * n,
                "mean_r": 0.0,
                "max_r": 0.0,
                "global_novelty": 0.0,
                "open_proj": 0.0,
                "open_gate": 0.0,
                "boosts": [0.0] * n,
            }
        scored = [(rec_bases[i] + float(ug["boosts"][i]), i, all_eps[i][0], all_eps[i][1]) for i in range(n)]
        ids, texts, totals = _select_top2(scored)
        return {
            "h0": round(h0, 6),
            "h_conds": [round(x, 6) for x in hconds],
            "surprisal_terms": ug,
            "recency_prior": rec_bases,
            "totals": totals,
            "surfaced_ids": ids,
            "surfaced_texts": texts,
            "fresh_recompute": bool(force_fresh),
        }

    real = _surf_real(False)
    sham = _surf_real(True)  # genuinely fresh server calls, not cached

    # No-history Delete: identical A4 surfacing formula with thought=None (zero boosts).
    del_scored = [(rec_bases[i], i, all_eps[i][0], all_eps[i][1]) for i in range(n)]
    del_ids, del_texts, del_totals = _select_top2(del_scored)
    delete = {
        "surfaced_ids": del_ids,
        "surfaced_texts": del_texts,
        "totals": del_totals,
        "note": "thought removed; A4 recency prior retained (structurally identical to Simple Recency).",
    }

    # Simple Recency baseline: top-2 latest future events.
    rec_idx = sorted(range(n), key=lambda i: (int(future[i]["tick"]), i), reverse=True)[:2]
    rec_idx = sorted(rec_idx)
    simple_recency = {
        "surfaced_ids": [all_eps[i][0] for i in rec_idx],
        "surfaced_texts": [all_eps[i][1] for i in rec_idx],
    }

    # Literal lexical overlap with the individual's own t0 utterance (topic-blind, no model).
    q = _unigram_set(thought)
    lex_scored = []
    for i, (eid, txt) in enumerate(all_eps):
        ov = len(q & _unigram_set(txt))
        lex_scored.append((float(ov), i, eid, txt))
    lex_ids, lex_texts, lex_totals = _select_top2(lex_scored)
    lexical = {
        "surfaced_ids": lex_ids,
        "surfaced_texts": lex_texts,
        "totals": lex_totals,
        "unigram_overlaps": [x[0] for x in lex_scored],
    }

    conditions = {
        "Real_ReLUExcessPMI": real,
        "NoHistory_Delete": delete,
        "Simple_Recency": simple_recency,
        "Literal_LexicalOverlap": lexical,
        "Exact_Sham": sham,
    }
    seed = int(w["live_seed"])
    out_conditions: dict[str, Any] = {}
    for cond, blob in conditions.items():
        prompt = build_pure_open_prompt(objective_lines=blob["surfaced_texts"], boundary_mode="N0_no_boundary")
        leak = audit_prompt_for_backfill_leak(
            prompt_sent_exact=prompt,
            old_idea_text=thought,
            objective_source_facts=[x[1] for x in all_eps],
        ).to_dict()
        resp = client.complete(
            prompt,
            max_tokens=110,
            temperature=0.25,
            top_p=0.92,
            repetition_penalty=1.06,
            seed=seed,
            request_tag=f"{EXP_ID}:J1A:{w['window_id']}:{cond}",
        )
        raw = resp.get("raw_model_output_exact", "")
        out_conditions[cond] = {
            "surfacing": blob,
            "leak_audit": leak,
            "prompt_exact": prompt,
            "prompt_sha256": _sha_text(prompt),
            "seed": seed,
            "real9b": resp,
            "mechanical_continuation": {
                "jaccard_output_vs_t0_thought": _jacc(raw, thought),
                "jaccard_output_vs_surfaced_material": _jacc(raw, "\n".join(blob["surfaced_texts"])),
                "output_chars": len(raw.strip()),
            },
        }
    # Positive leak control on the same window
    pos_prompt = build_pure_open_prompt(
        objective_lines=[future[0]["content"], f"你之前说过：{thought}"], boundary_mode="N0_no_boundary"
    )
    pos_leak = audit_prompt_for_backfill_leak(
        prompt_sent_exact=pos_prompt, old_idea_text=thought, objective_source_facts=[x[1] for x in all_eps]
    ).to_dict()
    return {
        "window_id": w["window_id"],
        "t0": w["t0"],
        "thought_text": thought,
        "future_event_ids": [x[0] for x in all_eps],
        "future_events": future,
        "conditions": out_conditions,
        "positive_leak_control_caught": bool(not pos_leak["clean"]),
        "positive_leak_control_detail": pos_leak,
        "identities": {
            "delete_equals_simple_recency_surfaced": delete["surfaced_ids"] == simple_recency["surfaced_ids"],
            "sham_equals_real_surfaced": real["surfaced_ids"] == sham["surfaced_ids"],
            "sham_equals_real_output": (
                out_conditions["Real_ReLUExcessPMI"]["real9b"]["raw_model_output_exact"]
                == out_conditions["Exact_Sham"]["real9b"]["raw_model_output_exact"]
            ),
            "active_lora_all_v18": all(
                out_conditions[c]["real9b"].get("active_lora_returned") == "v18" for c in out_conditions
            ),
            "t4_verified_all": all(
                bool(out_conditions[c]["real9b"].get("t4_exact_input_verified")) for c in out_conditions
            ),
        },
    }


def _j1b_for_window(
    client: T4AuditedYi9BClient,
    w: dict[str, Any],
    idx: int,
    windows: list[dict[str, Any]],
    anchors: dict[str, Any],
    steer_ids: dict[str, Any],
    run_tag: str,
) -> dict[str, Any]:
    prompt = w["locked_prompt"]
    if not prompt:
        raise RuntimeError(f"Empty locked prompt for {w['window_id']}")
    seed = int(w["live_seed"])
    raw_thought = client.extract_hidden(w["thought_text"], layer_idx=18)["vector"]
    m18 = anchors["m18"]
    thought_vec = normalize_vec([raw_thought[i] - m18[i] for i in range(len(m18))])
    # relevant swap = another real natural window's own thought vector (next window)
    other_w = windows[(idx + 1) % len(windows)]
    raw_other = client.extract_hidden(other_w["thought_text"], layer_idx=18)["vector"]
    rel_vec = normalize_vec([raw_other[i] - m18[i] for i in range(len(m18))])
    # irrelevant swap = a neutral mundane sentence embedding (topic unrelated to live thought)
    raw_irrel = client.extract_hidden(NEUTRAL_CENTER_REFS[0], layer_idx=18)["vector"]
    irr_vec = normalize_vec([raw_irrel[i] - m18[i] for i in range(len(m18))])
    zero_vec = [0.0] * len(m18)

    reg = {}
    for role, vec in [
        ("orig", thought_vec),
        ("relevant", rel_vec),
        ("irrelevant", irr_vec),
        ("zero", zero_vec),
        ("sham", thought_vec),
        ("restore", thought_vec),
    ]:
        sid = f"{run_tag}_w{idx}_{role}"
        r = client.register_steering(sid, vec, layer_idx=18)
        reg[role] = {"steering_id": r.get("steering_id", sid), "vector_sha256": r.get("vector_sha256", ""), "layer_idx": r.get("layer_idx", 18)}

    rev_prompt = _reverse_prompt_lines(prompt)
    cond_specs = [
        ("default_0_nontext", prompt, "", 0.0),
        ("Delete_zero_state", prompt, reg["zero"]["steering_id"], STEER_ALPHA),
        ("Retain_L18", prompt, reg["orig"]["steering_id"], STEER_ALPHA),
        ("RelevantSwap_L18", prompt, reg["relevant"]["steering_id"], STEER_ALPHA),
        ("IrrelevantSwap_L18", prompt, reg["irrelevant"]["steering_id"], STEER_ALPHA),
        ("Sham_L18", prompt, reg["sham"]["steering_id"], STEER_ALPHA),
        ("Restore_L18", prompt, reg["restore"]["steering_id"], STEER_ALPHA),
        ("OrderReversed_Default", rev_prompt, "", 0.0),
        ("OrderReversed_Retain", rev_prompt, reg["orig"]["steering_id"], STEER_ALPHA),
    ]
    rows = {}
    for name, p, sid, alpha in cond_specs:
        resp = client.complete(
            p,
            max_tokens=110,
            temperature=0.25,
            top_p=0.92,
            repetition_penalty=1.06,
            seed=seed,
            steering_id=sid,
            steering_alpha=alpha,
            request_tag=f"{EXP_ID}:J1B:{w['window_id']}:{name}",
        )
        rows[name] = {
            "prompt_exact": p,
            "prompt_sha256": _sha_text(p),
            "seed": seed,
            "steering_id": sid,
            "steering_alpha": alpha,
            "real9b": resp,
            "matches_locked_prompt_sha": (
                resp.get("client_prompt_sha256") == _sha_text(prompt) and bool(resp.get("t4_exact_input_verified"))
            ),
        }

    def out(name: str) -> str:
        return rows[name]["real9b"].get("raw_model_output_exact", "")

    return {
        "window_id": w["window_id"],
        "t0": w["t0"],
        "locked_prompt_exact": prompt,
        "locked_prompt_sha256": _sha_text(prompt),
        "reversed_prompt_exact": rev_prompt,
        "reversed_prompt_sha256": _sha_text(rev_prompt),
        "reversal_changed_prompt": rev_prompt != prompt,
        "seed": seed,
        "steering_registrations": reg,
        "thought_vector_sha256": _sha_text(json.dumps([round(x, 6) for x in thought_vec])),
        "conditions": rows,
        "comparisons": {
            "default_equals_live_18706_raw_output": out("default_0_nontext") == (w["t0_decision"].get("raw_model_output_exact") or "").strip(),
            "default_equals_delete_zero": out("default_0_nontext") == out("Delete_zero_state"),
            "retain_equals_sham": out("Retain_L18") == out("Sham_L18"),
            "retain_equals_restore": out("Retain_L18") == out("Restore_L18"),
            "retain_differs_from_default": out("Retain_L18") != out("default_0_nontext"),
            "relevant_swap_differs_from_default": out("RelevantSwap_L18") != out("default_0_nontext"),
            "irrelevant_swap_differs_from_default": out("IrrelevantSwap_L18") != out("default_0_nontext"),
            "order_reversed_differs_from_default": out("OrderReversed_Default") != out("default_0_nontext"),
            "order_reversed_retain_differs_from_reversed_default": out("OrderReversed_Retain") != out("OrderReversed_Default"),
            "all_t4_verified": all(bool(rows[n]["real9b"].get("t4_exact_input_verified")) for n, _, _, _ in cond_specs),
            "all_locked_prompt_sha_match": all(rows[n]["matches_locked_prompt_sha"] for n, _, _, _ in cond_specs),
            "all_active_lora_v18": all(rows[n]["real9b"].get("active_lora_returned") == "v18" for n, _, _, _ in cond_specs),
        },
    }


def _summary(j1a: list[dict[str, Any]], j1b: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(j1a)
    out: dict[str, Any] = {}
    # J1A condition stats
    conds = ["Real_ReLUExcessPMI", "NoHistory_Delete", "Simple_Recency", "Literal_LexicalOverlap", "Exact_Sham"]
    a_stats: dict[str, Any] = {}
    for c in conds:
        rows = [r["conditions"][c] for r in j1a]
        a_stats[c] = {
            "surfaced_equals_real_pmi": f"{sum(r['conditions'][c]['surfacing']['surfaced_ids'] == r['conditions']['Real_ReLUExcessPMI']['surfacing']['surfaced_ids'] for r in j1a)}/{n}",
            "output_equals_real_pmi": f"{sum(r['conditions'][c]['real9b']['raw_model_output_exact'] == r['conditions']['Real_ReLUExcessPMI']['real9b']['raw_model_output_exact'] for r in j1a)}/{n}",
            "output_differs_from_delete": f"{sum(r['conditions'][c]['real9b']['raw_model_output_exact'] != r['conditions']['NoHistory_Delete']['real9b']['raw_model_output_exact'] for r in j1a)}/{n}",
            "t4_exact_verified": f"{sum(bool(r['real9b'].get('t4_exact_input_verified')) for r in rows)}/{n}",
            "leak_audit_clean": f"{sum(bool(r['leak_audit']['clean']) for r in rows)}/{n}",
        }
    a_stats["identities"] = {
        "delete_equals_simple_recency_surfaced": f"{sum(r['identities']['delete_equals_simple_recency_surfaced'] for r in j1a)}/{n}",
        "sham_equals_real_surfaced": f"{sum(r['identities']['sham_equals_real_surfaced'] for r in j1a)}/{n}",
        "sham_equals_real_output": f"{sum(r['identities']['sham_equals_real_output'] for r in j1a)}/{n}",
        "positive_leak_control_caught": f"{sum(r['positive_leak_control_caught'] for r in j1a)}/{n}",
    }
    a_stats["real_pmi_vs_lexical"] = {
        "surfaced_identical": f"{sum(r['conditions']['Real_ReLUExcessPMI']['surfacing']['surfaced_ids'] == r['conditions']['Literal_LexicalOverlap']['surfacing']['surfaced_ids'] for r in j1a)}/{n}",
        "downstream_output_differs": f"{sum(r['conditions']['Real_ReLUExcessPMI']['real9b']['raw_model_output_exact'] != r['conditions']['Literal_LexicalOverlap']['real9b']['raw_model_output_exact'] for r in j1a)}/{n}",
    }
    a_stats["real_pmi_vs_recency"] = {
        "surfaced_identical": f"{sum(r['conditions']['Real_ReLUExcessPMI']['surfacing']['surfaced_ids'] == r['conditions']['Simple_Recency']['surfacing']['surfaced_ids'] for r in j1a)}/{n}",
        "downstream_output_differs": f"{sum(r['conditions']['Real_ReLUExcessPMI']['real9b']['raw_model_output_exact'] != r['conditions']['Simple_Recency']['real9b']['raw_model_output_exact'] for r in j1a)}/{n}",
    }
    out["J1A"] = a_stats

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
        "all_t4_verified",
        "all_locked_prompt_sha_match",
        "all_active_lora_v18",
    ]
    b_stats = {k: f"{sum(bool(r['comparisons'][k]) for r in j1b)}/{n}" for k in b_keys}
    b_stats["reversal_changed_prompt"] = f"{sum(bool(r['reversal_changed_prompt']) for r in j1b)}/{n}"
    # output difference counts per steered condition vs default
    for c in ["Delete_zero_state", "Retain_L18", "RelevantSwap_L18", "IrrelevantSwap_L18", "Sham_L18", "Restore_L18", "OrderReversed_Default", "OrderReversed_Retain"]:
        b_stats[f"{c}_differs_default"] = f"{sum(r['conditions'][c]['real9b'].get('raw_model_output_exact','') != r['conditions']['default_0_nontext']['real9b'].get('raw_model_output_exact','') for r in j1b)}/{n}"
    out["J1B"] = b_stats
    out["falsification_notes"] = [
        "J1A tests upstream attention + downstream generation on real future live events; lexical/recency baselines are reported in full and were not weakened.",
        "J1B locks the actual live prompt and seed; default_0_nontext is 18706 v3's real downstream path (no non-text state enters generation).",
        "Steering arms are experimental probes of non-text L18 state; they are not part of live 18706 v3.",
    ]
    return out


def _build_blind_pack(j1a: list[dict[str, Any]], j1b: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    blind: list[dict[str, Any]] = []
    mp: list[dict[str, Any]] = []
    for wi, r in enumerate(j1a):
        for c, blob in r["conditions"].items():
            bid = "TJ1_" + _sha_text(f"j1a:{r['window_id']}:{c}")[:10].upper()
            blind.append({
                "blind_id": bid,
                "exact_prompt": blob["prompt_exact"],
                "raw_output": blob["real9b"].get("raw_model_output_exact", ""),
            })
            mp.append({"blind_id": bid, "track": "J1A", "window_id": r["window_id"], "condition": c})
    for r in j1b:
        for c, blob in r["conditions"].items():
            bid = "TJ1_" + _sha_text(f"j1b:{r['window_id']}:{c}")[:10].upper()
            blind.append({
                "blind_id": bid,
                "exact_prompt": blob["prompt_exact"],
                "raw_output": blob["real9b"].get("raw_model_output_exact", ""),
            })
            mp.append({"blind_id": bid, "track": "J1B", "window_id": r["window_id"], "condition": c})
    order = list(range(len(blind)))
    random.Random(59115).shuffle(order)
    return [blind[i] for i in order], [mp[i] for i in order]


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="deepseek_j1_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    run_tag = re.sub(r"[^A-Za-z0-9_]", "_", args.run_id)[:32]

    frozen = _load_frozen_windows()
    windows = frozen["windows"]
    if len(windows) != N_WINDOWS:
        raise RuntimeError(f"Expected {N_WINDOWS} frozen windows, got {len(windows)}")
    script_sha = _sha_file(Path(__file__))

    partial: dict[str, Any] | None = None
    if PARTIAL_PATH.is_file() and not args.fresh:
        cand = json.loads(PARTIAL_PATH.read_text(encoding="utf-8"))
        if cand.get("run_id") == args.run_id and cand.get("snapshot_sha256") == frozen["snapshot_sha256"]:
            partial = cand
        else:
            raise RuntimeError(f"Partial exists for different run/code/snapshot; use --fresh or matching --run-id: {PARTIAL_PATH}")

    if partial is None:
        partial = {
            "run_id": args.run_id,
            "utc_started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "script_sha256": script_sha,
            "snapshot_sha256": frozen["snapshot_sha256"],
            "anchors_computed": False,
            "j1a": [],
            "j1b": [],
        }

    client = T4AuditedYi9BClient(ENV_FILE)
    health = client.health()
    import urllib.request

    with urllib.request.urlopen(f"{client.root_url}/t4_audit/protocol", timeout=10.0) as _r:
        protocol = json.loads(_r.read().decode("utf-8", errors="replace"))

    anchors: dict[str, Any] = {}
    if partial.get("anchors"):
        anchors = partial["anchors"]
    else:
        refs = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
        m18 = [sum(v[i] for v in refs) / len(refs) for i in range(len(refs[0]))]
        o_vecs = []
        for t in GENERIC_OPEN_ANCHORS:
            raw = client.extract_hidden(t, layer_idx=18)["vector"]
            o_vecs.append(normalize_vec([raw[i] - m18[i] for i in range(len(m18))]))
        c_vecs = []
        for t in GENERIC_CLOSED_ANCHORS:
            raw = client.extract_hidden(t, layer_idx=18)["vector"]
            c_vecs.append(normalize_vec([raw[i] - m18[i] for i in range(len(m18))]))
        d_open = normalize_vec(
            [sum(x[i] for x in o_vecs) / len(o_vecs) - sum(x[i] for x in c_vecs) / len(c_vecs) for i in range(len(m18))]
        )
        anchors = {"m18": m18, "d_open": d_open}
        partial["anchors"] = anchors
        partial["health_at_start"] = health
        partial["protocol_at_start"] = protocol
        from open_v2_r14.wave15_common import atomic_write_json

        atomic_write_json(PARTIAL_PATH, partial)

    from open_v2_r14.wave15_common import atomic_write_json

    done_a = {r["window_id"] for r in partial.get("j1a", [])}
    for idx, w in enumerate(windows):
        if w["window_id"] in done_a:
            continue
        print(f"[J1A {idx+1}/{len(windows)}] {w['window_id']} t0={w['t0']} future={len(w['future_events'])}", flush=True)
        row = _j1a_for_window(client, w, anchors)
        partial.setdefault("j1a", []).append(row)
        atomic_write_json(PARTIAL_PATH, partial)
        print(
            f"  real={row['conditions']['Real_ReLUExcessPMI']['surfacing']['surfaced_ids']} "
            f"del={row['conditions']['NoHistory_Delete']['surfacing']['surfaced_ids']} "
            f"lex={row['conditions']['Literal_LexicalOverlap']['surfacing']['surfaced_ids']} "
            f"shamOut={row['identities']['sham_equals_real_output']}",
            flush=True,
        )

    done_b = {r["window_id"] for r in partial.get("j1b", [])}
    for idx, w in enumerate(windows):
        if w["window_id"] in done_b:
            continue
        print(f"[J1B {idx+1}/{len(windows)}] {w['window_id']} t0={w['t0']}", flush=True)
        row = _j1b_for_window(client, w, idx, windows, anchors, {}, run_tag)
        partial.setdefault("j1b", []).append(row)
        atomic_write_json(PARTIAL_PATH, partial)
        cmp_ = row["comparisons"]
        print(
            f"  liveReplay={cmp_['default_equals_live_18706_raw_output']} del0={cmp_['default_equals_delete_zero']} "
            f"sham={cmp_['retain_equals_sham']} restore={cmp_['retain_equals_restore']} "
            f"retDiff={cmp_['retain_differs_from_default']} revDiff={cmp_['order_reversed_differs_from_default']}",
            flush=True,
        )

    j1a = partial["j1a"]
    j1b = partial["j1b"]
    summary = _summary(j1a, j1b)
    blind, mp = _build_blind_pack(j1a, j1b)
    BLIND_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in blind) + "\n", encoding="utf-8")
    MAP_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mp) + "\n", encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": args.run_id,
        "experiment_id": EXP_ID,
        "protocol_id": PROTOCOL_ID,
        "formal_declaration": DECLARATION,
        "script_path": str(Path(__file__)),
        "script_sha256": script_sha,
        "snapshot": {
            "path": frozen["snapshot_path"],
            "sha256": frozen["snapshot_sha256"],
            "meta": frozen["meta"],
            "max_tick": frozen["max_tick"],
            "events_total": frozen["events_total"],
            "qualifying_windows_total": frozen["windows_all_qualifying"],
            "selected_first_n": N_WINDOWS,
            "selection_rule": frozen["selection_rule"],
        },
        "server_identity_checked": {
            "health_status": health.get("status"),
            "model": health.get("model"),
            "active_lora": health.get("active_lora"),
            "formal_protocol_id": (health.get("formal_protocol") or {}).get("protocol_id"),
            "formal_protocol_sha256": (health.get("formal_protocol") or {}).get("protocol_sha256"),
            "protocol_endpoint_summary": protocol.get("summary", protocol),
        },
        "j1a_window_count": len(j1a),
        "j1b_window_count": len(j1b),
        "blind_rows": len(blind),
        "summary": summary,
        "J1A": j1a,
        "J1B": j1b,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", OUT_JSON)
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
