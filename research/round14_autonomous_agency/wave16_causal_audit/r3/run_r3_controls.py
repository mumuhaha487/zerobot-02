"""r3 isolated controls, gating wiring checks, boundary check, no-feedback high replay, snapshot accounting."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import time
from typing import Any
from unittest import mock

HERE = Path(__file__).resolve().parent
WAVE16 = HERE.parents[0]
R14 = HERE.parents[1]
OPEN = R14 / "open_v2_r14"
for _p in (str(R14), str(OPEN), str(WAVE16)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import open_v2_r14.r14_open_v2_natural_daemon as daemon_mod  # type: ignore
from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec, parse_explicit_protocol_call  # type: ignore
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (  # type: ignore
    GENERIC_CLOSED_ANCHORS, GENERIC_OPEN_ANCHORS, NEUTRAL_CENTER_REFS,
)
from open_v2_r14.wave15_common import parse_protocol_orig, separated_action_channel_parse  # type: ignore
from open_world_r14.open_mechanisms import OpenEpisode, PredictiveSurprisalCore, cosine_sim, embed_text_continuous  # type: ignore
import run_r1_action as r1_action  # type: ignore

RUN_ID = "wave16_r3_20261225T014119Z"
MAT_HIGH = (
    "东门仓库三号货架盘点记录：玻璃瓶十二箱。",
    "东门仓库三号货架受潮，八箱纸盒需要转移。",
)
MAT_LOW = (
    "东门仓库三号货架上周盘点有十二箱玻璃瓶。",
    "东门仓库三号货架今天盘点只剩八箱玻璃瓶。",
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 900000.0

    def time(self) -> float:
        return self.now

    def advance(self, sec: float = 12.0) -> None:
        self.now += sec


class FakeT4:
    """Capture-only virtual no-action endpoint; explicitly non-9B."""

    def __init__(self, materials: tuple[str, str], raw_response: str = "内部记录：留意环境变化。") -> None:
        self.materials = materials
        self.raw_response = raw_response
        self.calls: list[dict[str, Any]] = []

    def extract_hidden(self, text: str, *, layer_idx: int = 18, disable_lora: bool = False) -> dict[str, Any]:
        if text in NEUTRAL_CENTER_REFS:
            vec = [0.0] * 8
        elif text in GENERIC_OPEN_ANCHORS:
            vec = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        elif text in GENERIC_CLOSED_ANCHORS:
            vec = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        elif text == self.materials[0]:
            vec = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        elif text == self.materials[1]:
            vec = [0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            vec = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        return {"vector": vec}

    def complete(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        call = {
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "prompt_length": len(prompt),
            "request_tag": kwargs.get("request_tag", ""),
            "seed": kwargs.get("seed"),
            "contains_material_1": bool(self.materials[0] in prompt),
            "contains_material_2": bool(self.materials[1] in prompt),
            "is_natural": bool(kwargs.get("is_natural")),
            "fake_non_llm": True,
        }
        self.calls.append(call)
        return {
            "ok": True,
            "raw_model_output_exact": self.raw_response,
            "t4_exact_input_verified": True,
            "t4_server_audit": {"fake_non_llm": True, "note": "capture-only fake endpoint"},
            "usage": {"total_tokens": 0},
            "client_prompt_sha256": call["prompt_sha256"],
            "t4_prompt_sha256_received": call["prompt_sha256"],
        }


class BoundaryFakeT4:
    """Synthetic direction-only embeddings for the recent-24 boundary wiring check."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def extract_hidden(self, text: str, *, layer_idx: int = 18, disable_lora: bool = False) -> dict[str, Any]:
        z = [0.0] * self.dim
        if text in NEUTRAL_CENTER_REFS:
            return {"vector": z}
        if text in GENERIC_OPEN_ANCHORS:
            z[0] = 1.0; return {"vector": z}
        if text in GENERIC_CLOSED_ANCHORS:
            z[1] = 1.0; return {"vector": z}
        if text.startswith("boundary_event_"):
            idx = int(text.split("_")[-1])
            z[2 + idx] = 1.0
            return {"vector": z}
        z[0] = 1.0
        return {"vector": z}

    def complete(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("boundary control must not call complete")


def make_daemon(tmp: Path, materials: tuple[str, str], fake: Any, clock: FakeClock, *, inbox: bool = True):
    data = tmp / "data"
    data.mkdir(parents=True, exist_ok=True)
    env = tmp / "fake.env"
    env.write_text("LLM_BASE_URL=http://127.0.0.1:9\nLLM_MODEL=fake-non9b\n", encoding="utf-8")
    d = daemon_mod.OpenV2NaturalDaemon(data_dir=data, env_file=env, port=0, tick_seconds=12.0)
    d.client = fake
    inbox_dir = data / "local_inbox"
    inbox_dir.mkdir(parents=True, exist_ok=True)
    if inbox:
        for i, text in enumerate(materials, 1):
            (inbox_dir / f"mat{i}.json").write_text(json.dumps({
                "key": f"wave16_r3_mat_{i}", "source": "fixed_material", "provenance": "synthetic_wave16_r3",
                "surface_content": text, "deep_archive_detail": text,
            }, ensure_ascii=False), encoding="utf-8")
    return d


@contextlib.contextmanager
def isolated_patches(clock: FakeClock):
    with mock.patch.object(daemon_mod, "_fetch_ithome_rss_item", return_value=None), \
         mock.patch.object(daemon_mod, "_fetch_open_meteo_city", return_value=None), \
         mock.patch.object(daemon_mod, "time", clock):
        yield


def run_ticks(d, fake: Any, clock: FakeClock, start_tick: int, end_tick: int, materials: tuple[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _ in range(start_tick, end_tick + 1):
        before = len(fake.calls) if hasattr(fake, "calls") else 0
        clock.advance(12.0)
        d.step_tick()
        r = d.conn.execute(
            "SELECT tick,trigger_source,outcome_bucket,peak_residual,theta,hopfield_mode,surfaced_ids_json,"
            "t4_exact_input_verified,raw_model_output_exact,program_executed_result_json "
            "FROM decisions_v2 ORDER BY step_id DESC LIMIT 1"
        ).fetchone()
        new_calls = fake.calls[before:] if hasattr(fake, "calls") else []
        rows.append({
            "tick": int(r["tick"]), "trigger_source": r["trigger_source"], "outcome_bucket": r["outcome_bucket"],
            "peak_residual": float(r["peak_residual"]), "theta": float(r["theta"]),
            "hopfield_mode": r["hopfield_mode"], "surfaced_ids": json.loads(r["surfaced_ids_json"] or "[]"),
            "t4_exact_input_verified_fake": int(r["t4_exact_input_verified"]),
            "raw_output_empty": str(r["raw_model_output_exact"] or "") == "",
            "fake_calls": [
                {k: c[k] for k in ("prompt_sha256", "prompt_length", "request_tag", "seed",
                                   "contains_material_1", "contains_material_2", "is_natural")}
                for c in new_calls
            ],
            "state": {
                "events": int(d.conn.execute("SELECT COUNT(*) FROM events_v2").fetchone()[0]),
                "decisions": int(d.conn.execute("SELECT COUNT(*) FROM decisions_v2").fetchone()[0]),
                "thought_active": bool(d._l18_thought_vec is not None),
                "energy": float(d._l18_quiet_energy),
                "last_llm_tick": int(d.last_llm_tick),
            },
        })
    return rows


def _set_artificial_state(d, tv, proj: float, energy: float, anchor=None) -> None:
    d._ensure_l18_axes()
    if anchor is not None:
        d._l18_d_open = list(anchor)
        proj = float(cos_sim(tv, d._l18_d_open))
    d._l18_thought_vec = list(tv) if tv is not None else None
    d._l18_thought_open_proj = float(proj)
    d._l18_quiet_energy = float(energy)
    d.last_llm_tick = -20


def run_low_state_variant(tmp_root: Path, name: str, *, vector_kind: str = "m1",
                          proj_kind: str = "fixed_positive", energy: float = 1.0,
                          anchor_kind: str | None = None) -> dict[str, Any]:
    tmp = tmp_root / name
    fake = FakeT4(MAT_LOW)
    clock = FakeClock()
    d = make_daemon(tmp, MAT_LOW, fake, clock)
    try:
        with isolated_patches(clock):
            first = run_ticks(d, fake, clock, 1, 1, MAT_LOW)
            d._ensure_l18_axes()
            tv_m1 = d._l18_embed(MAT_LOW[0])
            assert tv_m1 is not None
            anchor_proj = float(cos_sim(tv_m1, d._l18_d_open))
            dim = len(tv_m1)
            if vector_kind == "m1":
                tv = tv_m1
            elif vector_kind == "orthogonal":
                tv = [0.0] * dim; tv[2] = 1.0
            elif vector_kind == "reverse":
                tv = [-x for x in tv_m1]
            else:
                raise ValueError(vector_kind)
            if anchor_kind == "normal":
                anchor = list(d._l18_d_open); proj = float(cos_sim(tv, anchor)); set_proj = proj
            elif anchor_kind == "reversed":
                anchor = [-x for x in d._l18_d_open]; proj = float(cos_sim(tv, anchor)); set_proj = proj
            elif anchor_kind == "orthogonal":
                anchor = [0.0] * dim; anchor[2] = 1.0; proj = float(cos_sim(tv, anchor)); set_proj = proj
            else:
                anchor = None
                set_proj = anchor_proj if proj_kind == "fixed_positive" else (-anchor_proj if proj_kind == "fixed_negative" else 0.0)
            _set_artificial_state(d, tv, set_proj, energy, anchor=anchor)
            rows = run_ticks(d, fake, clock, 2, 2, MAT_LOW)
    finally:
        d.conn.close()
    r = rows[0]
    return {
        "variant": name,
        "label": "artificial_wiring_check_not_natural_state",
        "ingestion_state_after_tick1": first[0]["state"],
        "fixed_inputs": {
            "vector_kind": vector_kind, "proj_kind": proj_kind, "energy": energy,
            "anchor_kind": anchor_kind or "original",
            "anchor_proj_from_original_axes": round(anchor_proj, 6),
            "artificial_open_proj_set": round(set_proj, 6),
            "last_llm_tick": -20,
        },
        "tick2": {
            "trigger_source": r["trigger_source"], "outcome_bucket": r["outcome_bucket"],
            "hopfield_mode": r["hopfield_mode"], "surfaced_ids": r["surfaced_ids"],
            "called": bool(r["fake_calls"]), "call_count": len(r["fake_calls"]),
            "prompt_contains_m1_m2": [any(c["contains_material_1"] for c in r["fake_calls"]),
                                      any(c["contains_material_2"] for c in r["fake_calls"])],
        },
    }


def high_no_feedback(tmp_root: Path) -> dict[str, Any]:
    tmp = tmp_root / "high_empty_feedback_80"
    fake = FakeT4(MAT_HIGH, raw_response="")
    clock = FakeClock()
    d = make_daemon(tmp, MAT_HIGH, fake, clock)
    try:
        with isolated_patches(clock):
            rows = run_ticks(d, fake, clock, 1, 80, MAT_HIGH)
        budget_rows = d.conn.execute("SELECT COUNT(*), SUM(ok) FROM dedicated_natural_budget_v2").fetchone()
        calls = [c for r in rows for c in r["fake_calls"]]
        seen_prompts = set(c["prompt_sha256"] for c in calls)
        triggers = {}
        outcomes = {}
        for r in rows:
            triggers[r["trigger_source"]] = triggers.get(r["trigger_source"], 0) + 1
            outcomes[r["outcome_bucket"]] = outcomes.get(r["outcome_bucket"], 0) + 1
        return {
            "label": "fake_t4_virtual_empty_response_non_9B",
            "horizon_ticks": 80,
            "called_ticks": [r["tick"] for r in rows if r["fake_calls"]],
            "call_count": sum(1 for r in rows if r["fake_calls"]),
            "trigger_counts": triggers,
            "outcome_buckets": outcomes,
            "all_calls_prompt_contains_m1_m2": all(c["contains_material_1"] and c["contains_material_2"] for c in calls),
            "all_calls_prompt_same_hash": len(seen_prompts) == 1 if calls else False,
            "unique_prompt_hash_count": len(seen_prompts),
            "all_recorded_raw_outputs_empty": all(r["raw_output_empty"] for r in rows if r["fake_calls"]),
            "budget_rows": int(budget_rows[0] or 0),
            "budget_ok_rows": int(budget_rows[1] or 0),
            "call_rows_t4_fake_verified": sum(1 for r in rows if r["fake_calls"] and r["t4_exact_input_verified_fake"] == 1),
            "state_after_tick80": rows[-1]["state"],
            "call_prompt_flags": [
                {"tick": r["tick"], "both_materials": r["fake_calls"][0]["contains_material_1"] and r["fake_calls"][0]["contains_material_2"],
                 "prompt_length": r["fake_calls"][0]["prompt_length"], "raw_output_empty": r["raw_output_empty"]}
                for r in rows if r["fake_calls"]
            ],
        }
    finally:
        d.conn.close()


def boundary_24(tmp_root: Path) -> dict[str, Any]:
    cases: dict[str, Any] = {}
    for n in (24, 25):
        tmp = tmp_root / f"boundary_{n}"
        fake = BoundaryFakeT4(dim=32)
        clock = FakeClock()
        d = make_daemon(tmp, MAT_LOW, fake, clock, inbox=False)
        try:
            d._ensure_l18_axes()
            for i in range(n):
                d._ingest_item(key=f"r3_b_{i}", source="synthetic_boundary", provenance="r3_synthetic",
                               surface=f"boundary_event_{i}", detail=f"boundary_event_{i}", tick=1)
            tv = d._l18_embed("boundary_event_0")
            d._l18_thought_vec = list(tv)
            d._l18_thought_open_proj = 0.7
            d._l18_quiet_energy = 1.0
            out = d._l18_quiet_recall(top_k=2)
            recalled = [ep.ep_id for ep in out.get("recalled", [])]
            target_ep = f"ev_{1}"
            recent_slice = list(d.hopfield.episodes[-24:])
            cases[f"n_{n}"] = {
                "episode_count": len(d.hopfield.episodes),
                "recent_slice_len": len(recent_slice),
                "target_ep_in_slice": any(ep.ep_id == target_ep for ep in recent_slice),
                "mode": out.get("mode"), "recalled_count": len(recalled),
                "recalled": recalled, "max_cos": out.get("max_cos"),
            }
        finally:
            d.conn.close()
    return {
        "label": "synthetic_direction_boundary_wiring_check_not_natural",
        "static_upper_bound": "Original step_tick and _l18_quiet_recall slice hopfield.episodes[-24:]; with N>24 episodes the earliest N-24 cannot enter the L18 quiet candidate pool for any vector/proj/energy/cooldown.",
        "cases": cases,
    }


def parser_check() -> dict[str, Any]:
    rows = []
    for m in r1_action.MARKERS:
        pc = parse_explicit_protocol_call(m["text"])
        orig = parse_protocol_orig(m["text"])
        sep = separated_action_channel_parse(m["text"])
        orig_call = bool(orig[0])
        sep_exec = bool(sep.get("execute"))
        d_call = bool(pc.is_tool_call)
        rows.append({
            "id": m["id"], "kind": m["kind"],
            "daemon_is_tool_call": d_call, "daemon_tool": pc.tool_name, "daemon_reason": pc.rejection_reason,
            "r1_wave15_orig_is_call": orig_call, "r1_separated_execute": sep_exec,
            "matches_wave15_orig": d_call == orig_call,
            "matches_r1_separated": d_call == sep_exec,
        })
    return {
        "source": "r1 fixed 14 markers read-only; 18706 daemon parser parse_explicit_protocol_call; no action executed",
        "marker_count": len(rows),
        "summary": {
            "daemon_calls": sum(r["daemon_is_tool_call"] for r in rows),
            "r1_wave15_orig_calls": sum(r["r1_wave15_orig_is_call"] for r in rows),
            "r1_separated_executes": sum(r["r1_separated_execute"] for r in rows),
            "matches_wave15_orig": sum(r["matches_wave15_orig"] for r in rows),
            "matches_r1_separated": sum(r["matches_r1_separated"] for r in rows),
            "daemon_only_vs_wave15_orig": [r["id"] for r in rows if r["daemon_is_tool_call"] and not r["r1_wave15_orig_is_call"]],
            "wave15_orig_only_vs_daemon": [r["id"] for r in rows if r["r1_wave15_orig_is_call"] and not r["daemon_is_tool_call"]],
        },
        "rows": rows,
    }


def _classify(eid: int, call_tick: int, prev_ref: int, delivered_before: set[int], event_tick: int | None) -> str:
    if eid in delivered_before:
        return "previously_actually_sent"
    if event_tick is not None and event_tick == call_tick:
        return "same_tick_new"
    if event_tick is not None and event_tick > prev_ref:
        return "interval_new"
    return "old_first_provided"


def snapshot_accounting(snapshot_path: str | None) -> dict[str, Any]:
    if not snapshot_path:
        return {"status": "not_tested", "reason": "snapshot path not provided on CLI"}
    p = Path(snapshot_path)
    if not p.is_file():
        return {"status": "not_tested", "reason": "sealed snapshot file unavailable"}
    summary_path = p.parent / "snapshot_summary.json"
    try:
        saved = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    except Exception:
        saved = {}
    con = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        meta = {str(r["key"]): str(r["value"]) for r in con.execute("SELECT key,value FROM meta_v2").fetchall()}
        tables = {t: int(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                  for t in ("meta_v2", "events_v2", "decisions_v2", "dedicated_natural_budget_v2")}
        version = meta.get("software_version")
        source_verified = bool(
            saved
            and saved.get("size") == p.stat().st_size
            and saved.get("meta_v2") == tables["meta_v2"]
            and saved.get("events_v2") == tables["events_v2"]
            and saved.get("decisions_v2") == tables["decisions_v2"]
            and saved.get("dedicated_natural_budget_v2") == tables["dedicated_natural_budget_v2"]
            and version == daemon_mod.SOFTWARE_VERSION
        )
        if not source_verified:
            return {"status": "not_tested", "reason": "sealed snapshot source/summary/version could not be verified",
                    "counts_seen": tables, "version_matches_current_source": version == daemon_mod.SOFTWARE_VERSION}
        event_ticks = {int(r["seq_id"]): int(r["tick"]) for r in con.execute("SELECT seq_id,tick FROM events_v2").fetchall()}
        event_contents = {int(r["seq_id"]): str(r["content"]) for r in con.execute("SELECT seq_id,content FROM events_v2").fetchall()}

        def ids_of(s):
            out = []
            for x in json.loads(s or "[]"):
                if isinstance(x, str) and x.startswith("ev_") and x[3:].isdigit():
                    out.append(int(x[3:]))
            return out

        decisions = con.execute(
            "SELECT step_id,tick,trigger_source,outcome_bucket,surfaced_ids_json,t4_exact_input_verified,"
            "t4_received_prompt_exact,raw_model_output_exact,client_prompt_sha256,t4_prompt_sha256_received "
            "FROM decisions_v2 ORDER BY step_id ASC"
        ).fetchall()
        budget = con.execute("SELECT ok,COUNT(*) c FROM dedicated_natural_budget_v2 GROUP BY ok").fetchall()
        budget_ok = {int(r["ok"]): int(r["c"]) for r in budget}
        quiet_rows = [r for r in decisions if r["outcome_bucket"] == "quiet_below_surprisal_theta"]
        filtered_rows = [r for r in decisions if r["outcome_bucket"] == "filtered_cooldown_or_dedicated_budget"]
        call_rows = [r for r in decisions if r["outcome_bucket"] in ("open_natural_speech_recorded", "llm_request_failed")]
        verified_rows = [r for r in call_rows if r["outcome_bucket"] == "open_natural_speech_recorded" and int(r["t4_exact_input_verified"]) == 1]
        failed_rows = [r for r in call_rows if r["outcome_bucket"] == "llm_request_failed"]
        unverified_open_rows = [r for r in call_rows if r["outcome_bucket"] == "open_natural_speech_recorded" and int(r["t4_exact_input_verified"]) != 1]

        max_quiet_run = cur = 0
        for r in decisions:
            if r["outcome_bucket"] == "quiet_below_surprisal_theta":
                cur += 1
                max_quiet_run = max(max_quiet_run, cur)
            else:
                cur = 0

        missing = {"unknown_event_refs": 0, "missing_event_tick": 0,
                   "verified_prompt_missing_or_mismatch": 0, "verified_surfaced_content_not_in_prompt": 0,
                   "verified_prompt_hash_mismatch": 0}
        categories = ("same_tick_new", "interval_new", "old_first_provided",
                      "previously_actually_sent", "failed_unverified")
        cat_attempt = {k: 0 for k in categories}
        cat_verified = {k: 0 for k in categories}
        l18_cat_attempt = {k: 0 for k in categories}
        l18_cat_verified = {k: 0 for k in categories}
        delivered: set[int] = set()
        last_attempt = -999
        last_verified = -999
        per_call: list[dict[str, Any]] = []
        l18_rows: list[dict[str, Any]] = []
        failed_surfaced_total = 0
        failed_surfaced_delivered_before = 0
        failed_event_ids: set[int] = set()
        filtered_surfaced_total = 0
        filtered_event_ids: set[int] = set()
        prev_was_failed = 0
        last_call_kind: str | None = None

        for r in filtered_rows:
            ids = ids_of(r["surfaced_ids_json"])
            filtered_surfaced_total += len(ids)
            filtered_event_ids.update(ids)

        for r in call_rows:
            tick = int(r["tick"])
            ids = ids_of(r["surfaced_ids_json"])
            outcome = r["outcome_bucket"]
            is_failed = outcome == "llm_request_failed"
            is_verified = outcome == "open_natural_speech_recorded" and int(r["t4_exact_input_verified"]) == 1
            is_unverified = (not is_failed) and (not is_verified)
            prev_attempt = last_attempt
            prev_verified = last_verified
            delivered_before = set(delivered)
            if prev_attempt != -999 and last_call_kind == "failed_unverified":
                prev_was_failed += 1
            prompt = str(r["t4_received_prompt_exact"] or "")
            if is_verified:
                hash_mismatch = str(r["client_prompt_sha256"] or "") != str(r["t4_prompt_sha256_received"] or "")
                if (not prompt) or hash_mismatch:
                    missing["verified_prompt_missing_or_mismatch"] += 1
                if hash_mismatch:
                    missing["verified_prompt_hash_mismatch"] += 1
                for eid in ids:
                    if eid not in event_contents or event_contents[eid] not in prompt:
                        missing["verified_surfaced_content_not_in_prompt"] += 1
            ev_rows = []
            for eid in ids:
                et = event_ticks.get(eid)
                if eid not in event_ticks:
                    missing["unknown_event_refs"] += 1
                if et is None:
                    missing["missing_event_tick"] += 1
                if is_failed or is_unverified:
                    ca = cv = "failed_unverified"
                    if is_failed:
                        failed_surfaced_total += 1
                        failed_event_ids.add(eid)
                        if eid in delivered_before:
                            failed_surfaced_delivered_before += 1
                else:
                    ca = _classify(eid, tick, prev_attempt, delivered_before, et)
                    cv = _classify(eid, tick, prev_verified, delivered_before, et)
                cat_attempt[ca] += 1
                cat_verified[cv] += 1
                ev_rows.append({"event_seq": eid, "event_tick": et,
                                "category_attempt_ref": ca, "category_verified_ref": cv})
            if is_verified:
                delivered.update(ids)
                last_verified = tick
            last_attempt = tick
            call_kind = "failed_unverified" if is_failed else ("unverified_open" if is_unverified else "verified_open")
            rec = {
                "tick": tick, "call_kind": call_kind,
                "prev_attempt_tick": None if prev_attempt == -999 else prev_attempt,
                "prev_verified_tick": None if prev_verified == -999 else prev_verified,
                "gap_attempt": None if prev_attempt == -999 else tick - prev_attempt,
                "gap_verified": None if prev_verified == -999 else tick - prev_verified,
                "surfaced": ev_rows,
                "trigger_source": str(r["trigger_source"]),
            }
            per_call.append(rec)
            last_call_kind = call_kind
            if r["trigger_source"] == "l18_two_axis_neural_quiet_recall":
                l18_rows.append(rec)
                for e in ev_rows:
                    l18_cat_attempt[e["category_attempt_ref"]] += 1
                    l18_cat_verified[e["category_verified_ref"]] += 1

        final_delivered = set(delivered)
        failed_later_delivered = len(failed_event_ids & final_delivered)
        l18_surfaced_total = sum(len(x["surfaced"]) for x in l18_rows)
        l18_prev_total = l18_cat_verified.get("previously_actually_sent", 0)
        src_hash = hashlib.sha256(Path(daemon_mod.__file__).read_bytes()).hexdigest()
        out = {
            "status": "verified",
            "source_verified": True,
            "backup_utc": saved.get("backup_utc"),
            "snapshot_size_bytes": p.stat().st_size,
            "source_version": daemon_mod.SOFTWARE_VERSION,
            "snapshot_version": version,
            "source_file_sha256": src_hash,
            "tables": tables,
            "full_denominators": {
                "decisions_total": len(decisions),
                "quiet_rows_not_calls": len(quiet_rows),
                "filtered_rows_not_actual_calls": len(filtered_rows),
                "actual_call_attempts": len(call_rows),
                "verified_delivery_rows": len(verified_rows),
                "failed_call_rows": len(failed_rows),
                "unverified_open_rows": len(unverified_open_rows),
                "budget_rows": int(tables["dedicated_natural_budget_v2"]),
                "budget_ok_rows": budget_ok.get(1, 0),
                "budget_failed_rows": budget_ok.get(0, 0),
                "quiet_rows_verified_nonzero": sum(1 for r in quiet_rows if int(r["t4_exact_input_verified"]) != 0),
                "filtered_rows_verified_nonzero": sum(1 for r in filtered_rows if int(r["t4_exact_input_verified"]) != 0),
                "filtered_surfaced_instances_not_sent": filtered_surfaced_total,
                "filtered_unique_events_not_sent": len(filtered_event_ids),
                "max_consecutive_quiet_rows": max_quiet_run,
                "prev_actual_call_was_failed_count": prev_was_failed,
            },
            "categories_attempt_ref": cat_attempt,
            "categories_verified_ref": cat_verified,
            "surfaced_event_instance_total": sum(cat_attempt.values()),
            "l18_quiet_recall": {
                "rows": len(l18_rows),
                "surfaced_instances": l18_surfaced_total,
                "categories_attempt_ref": l18_cat_attempt,
                "categories_verified_ref": l18_cat_verified,
                "previously_actually_sent_instances": l18_prev_total,
                "first_time_delivered_instances": l18_surfaced_total - l18_prev_total,
                "detail": l18_rows,
            },
            "failed_calls": {
                "rows": len(failed_rows),
                "surfaced_instances": failed_surfaced_total,
                "surfaced_already_delivered_before": failed_surfaced_delivered_before,
                "failed_unique_events_total": len(failed_event_ids),
                "failed_unique_events_eventually_verified": failed_later_delivered,
                "failed_unique_events_never_verified": len(failed_event_ids - final_delivered),
                "failed_ticks": [int(r["tick"]) for r in failed_rows],
                "failed_rows_detail": [x for x in per_call if x["call_kind"] == "failed_unverified"],
            },
            "missing": missing,
            "per_call": per_call,
            "notes": [
                "quiet_below_surprisal_theta rows are not calls; filtered rows are not actual model calls or deliveries.",
                "failed llm_request_failed rows are not counted as verified deliveries.",
                "L18 rows all contain surfaced material in this call's verified prompt; only a subset had actually been delivered before; the rest are first-time deliveries.",
                "No raw content, path, individual id, idempotency key or prompt text is included in public output.",
            ],
        }
        return out
    finally:
        con.close()


def _source_version() -> dict[str, Any]:
    return {
        "software_version": daemon_mod.SOFTWARE_VERSION,
        "baseline_head": "c8a34cb913e96682395449d8b083cf9d9f0527a4",
        "source_file_sha256": hashlib.sha256(Path(daemon_mod.__file__).read_bytes()).hexdigest(),
        "cross_script_version_note": "source version/hash recorded; snapshot version must match before accounting",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "diagnostics" / "r3_controls.json"))
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--skip-snapshot", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    tmp_root = Path(tempfile.mkdtemp(prefix="wave16_r3_controls_"))
    try:
        out: dict[str, Any] = {
            "run_id": RUN_ID,
            "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source": _source_version(),
            "fake_boundary": "FakeT4 capture-only virtual no-action responses, non-9B, synthetic materials; no real model/network/tools",
        }
        # residual sanity via original core
        res_pairs = {}
        for name, pair in (("high", MAT_HIGH), ("low", MAT_LOW)):
            p = PredictiveSurprisalCore(base_threshold=0.50, adapt_up=0.14, adapt_decay=0.90)
            r1 = p.ingest(OpenEpisode("ev_1", 1, "fixed", pair[0]))
            r2 = p.ingest(OpenEpisode("ev_2", 1, "fixed", pair[1]))
            w = p.evaluate_wake_and_surface(top_k=3)
            res_pairs[name] = {"cosine": round(cosine_sim(embed_text_continuous(pair[0]), embed_text_continuous(pair[1])), 4),
                               "r1": r1["residual"], "r2": r2["residual"], "wake": w["wake"], "peak": w["peak_residual"], "theta": w["theta"]}
        out["fixed_material_residuals"] = res_pairs
        out["wiring_checks"] = {
            "note": "artificial state/wiring checks using original step_tick; NOT natural states or individual ability",
            "vector_only": [
                run_low_state_variant(tmp_root, "vec_aligned", vector_kind="m1", proj_kind="fixed_positive", energy=1.0),
                run_low_state_variant(tmp_root, "vec_orthogonal", vector_kind="orthogonal", proj_kind="fixed_positive", energy=1.0),
                run_low_state_variant(tmp_root, "vec_reverse", vector_kind="reverse", proj_kind="fixed_positive", energy=1.0),
            ],
            "projection_only": [
                run_low_state_variant(tmp_root, "proj_positive", vector_kind="m1", proj_kind="fixed_positive", energy=1.0),
                run_low_state_variant(tmp_root, "proj_negative", vector_kind="m1", proj_kind="fixed_negative", energy=1.0),
                run_low_state_variant(tmp_root, "proj_zero", vector_kind="m1", proj_kind="fixed_zero", energy=1.0),
            ],
            "energy_only": [
                run_low_state_variant(tmp_root, "energy_1.0", vector_kind="m1", proj_kind="fixed_positive", energy=1.0),
                run_low_state_variant(tmp_root, "energy_0.34", vector_kind="m1", proj_kind="fixed_positive", energy=0.34),
            ],
            "anchor_direction_same_vector_candidates": [
                run_low_state_variant(tmp_root, "anchor_normal", vector_kind="m1", anchor_kind="normal", energy=1.0),
                run_low_state_variant(tmp_root, "anchor_reversed", vector_kind="m1", anchor_kind="reversed", energy=1.0),
                run_low_state_variant(tmp_root, "anchor_orthogonal", vector_kind="m1", anchor_kind="orthogonal", energy=1.0),
            ],
        }
        out["recent_24_boundary"] = boundary_24(tmp_root)
        out["high_residual_no_self_feedback"] = high_no_feedback(tmp_root)
        out["parser_18706_check"] = parser_check()
        out["snapshot_accounting"] = ({"status": "not_tested", "reason": "skip flag"} if args.skip_snapshot
                                      else snapshot_accounting(args.snapshot))
        out["wall_seconds"] = round(time.perf_counter() - t0, 3)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    w = out["wiring_checks"]
    print(json.dumps({
        "out": args.out, "wall_seconds": out["wall_seconds"],
        "vector_calls": [(x["variant"], x["tick2"]["called"], x["tick2"]["trigger_source"]) for x in w["vector_only"]],
        "proj_calls": [(x["variant"], x["tick2"]["called"], x["tick2"]["trigger_source"]) for x in w["projection_only"]],
        "energy_calls": [(x["variant"], x["tick2"]["called"], x["tick2"]["trigger_source"]) for x in w["energy_only"]],
        "anchor_calls": [(x["variant"], x["tick2"]["called"], x["tick2"]["trigger_source"]) for x in w["anchor_direction_same_vector_candidates"]],
        "boundary": out["recent_24_boundary"]["cases"],
        "high_empty_calls": out["high_residual_no_self_feedback"]["called_ticks"],
        "high_empty_ok": out["high_residual_no_self_feedback"]["all_calls_prompt_contains_m1_m2"],
        "parser_summary": out["parser_18706_check"]["summary"],
        "snapshot_status": out["snapshot_accounting"].get("status"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
