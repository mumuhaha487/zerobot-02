"""r2: isolated execution of original OpenV2 step_tick with fake T4/fake workbench.

No real model, network, external tool, live DB/inbox, or source modification.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
R14 = HERE.parents[0]
SNN_ROOT = R14 / "snn_reentry"
for _p in (str(R14), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import open_v2_r14.r14_open_v2_natural_daemon as daemon_mod  # type: ignore
from open_world_r14.open_mechanisms import OpenEpisode, PredictiveSurprisalCore, embed_text_continuous, cosine_sim  # type: ignore
from open_v2_r14.t4_audited_client import build_pure_open_prompt  # type: ignore

# Synthetic fixed materials; no private communications.
MAT_HIGH = (
    "东门仓库三号货架盘点记录：玻璃瓶十二箱。",
    "东门仓库三号货架受潮，八箱纸盒需要转移。",
)
MAT_LOW = (
    "东门仓库三号货架上周盘点有十二箱玻璃瓶。",
    "东门仓库三号货架今天盘点只剩八箱玻璃瓶。",
)
FAKE_RAW = "内部记录：留意环境变化。"


class FakeClock:
    def __init__(self) -> None:
        self.now = 900000.0
    def time(self) -> float:
        return self.now
    def advance(self, sec: float = 12.0) -> None:
        self.now += sec


class FakeT4:
    """Capture-only fake endpoint; virtual non-9B no-action response."""
    def __init__(self, materials: tuple[str, str], raw_response: str = FAKE_RAW) -> None:
        self.materials = materials
        self.raw_response = raw_response
        self.calls: list[dict[str, Any]] = []

    def extract_hidden(self, text: str, *, layer_idx: int = 18, disable_lora: bool = False) -> dict[str, Any]:
        if text in daemon_mod.NEUTRAL_CENTER_REFS:
            vec = [0.0] * 8
        elif text in daemon_mod.GENERIC_OPEN_ANCHORS:
            vec = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        elif text in daemon_mod.GENERIC_CLOSED_ANCHORS:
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


class FakeWorkbench:
    instances: list[dict[str, Any]] = []
    variant = "Real_Receipt"

    def __init__(self, *, extra_docs=None, resource_credits: int = 1) -> None:
        self.resource_credits = int(resource_credits)
        self.extra_docs = list(extra_docs or [])
        FakeWorkbench.instances.append({"resource_credits": self.resource_credits, "extra_docs": len(self.extra_docs)})

    def search_archive(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        variant = FakeWorkbench.variant
        if variant == "No_Receipt":
            return []
        if variant == "Irrelevant_Receipt":
            return [{"doc_id": "fake_irrelevant", "title": "unrelated", "body": "unrelated_synthetic_fact"}]
        if variant == "Failed_Receipt":
            return [{"doc_id": "fake_failure", "title": "failed", "body": "simulated_failure_receipt"}]
        return [{"doc_id": "fake_ok", "title": "synthetic_archive", "body": "simulated_real_receipt_alpha"}]


def _digest_state(d) -> dict[str, Any]:
    return {
        "events": int(d.conn.execute("SELECT COUNT(*) FROM events_v2").fetchone()[0]),
        "decisions": int(d.conn.execute("SELECT COUNT(*) FROM decisions_v2").fetchone()[0]),
        "thought_active": bool(d._l18_thought_vec is not None),
        "energy": float(d._l18_quiet_energy),
        "gains_count": len(d._l18_ep_syn_gain),
        "last_llm_tick": int(d.last_llm_tick),
        "surprisal_episodes": len(d.surprisal.episodes),
        "hopfield_episodes": len(d.hopfield.episodes),
    }


def make_daemon(tmp: Path, materials: tuple[str, str], fake: FakeT4, clock: FakeClock):
    data = tmp / "data"
    data.mkdir(parents=True, exist_ok=True)
    env = tmp / "fake.env"
    env.write_text("LLM_BASE_URL=http://127.0.0.1:9\nLLM_MODEL=fake-non9b\n", encoding="utf-8")
    d = daemon_mod.OpenV2NaturalDaemon(data_dir=data, env_file=env, port=0, tick_seconds=12.0)
    d.client = fake
    inbox = data / "local_inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(materials, 1):
        (inbox / f"mat{i}.json").write_text(json.dumps({
            "key": f"wave16_mat_{i}", "source": "fixed_material", "provenance": "synthetic_wave16",
            "surface_content": text, "deep_archive_detail": text,
        }, ensure_ascii=False), encoding="utf-8")
    return d


def run_ticks(d, fake: FakeT4, clock: FakeClock, start_tick: int, end_tick: int, materials: tuple[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _ in range(start_tick, end_tick + 1):
        before_calls = len(fake.calls)
        clock.advance(12.0)
        d.step_tick()
        r = d.conn.execute(
            "SELECT tick,trigger_source,outcome_bucket,peak_residual,theta,hopfield_mode,surfaced_ids_json,"
            "t4_exact_input_verified,t4_received_prompt_exact,program_interpretation_json,"
            "program_executed_result_json FROM decisions_v2 ORDER BY step_id DESC LIMIT 1"
        ).fetchone()
        new_calls = fake.calls[before_calls:]
        rows.append({
            "tick": int(r["tick"]), "trigger_source": r["trigger_source"],
            "outcome_bucket": r["outcome_bucket"], "peek_residual": float(r["peak_residual"]),
            "theta": float(r["theta"]), "hopfield_mode": r["hopfield_mode"],
            "surfaced_ids": json.loads(r["surfaced_ids_json"] or "[]"),
            "t4_exact_input_verified_fake": int(r["t4_exact_input_verified"]),
            "fake_client_calls": [
                {k: c[k] for k in ("prompt_sha256", "prompt_length", "request_tag", "seed",
                                   "contains_material_1", "contains_material_2", "is_natural")}
                for c in new_calls
            ],
            "prompt_contains_m1_m2": [any(c["contains_material_1"] for c in new_calls),
                                      any(c["contains_material_2"] for c in new_calls)],
            "program_interpretation": json.loads(r["program_interpretation_json"] or "{}"),
            "program_executed_result": json.loads(r["program_executed_result_json"] or "{}"),
            "state": _digest_state(d),
        })
    return rows


def run_scenario(tmp: Path, name: str, materials: tuple[str, str], end_tick: int,
                 *, patch_parser_tool: bool = False, workbench_variant: str = "Real_Receipt",
                 raw_response: str = FAKE_RAW) -> tuple[dict[str, Any], list[dict[str, Any]], Any]:
    fake = FakeT4(materials, raw_response=raw_response)
    clock = FakeClock()
    d = make_daemon(tmp, materials, fake, clock)
    FakeWorkbench.instances = []
    FakeWorkbench.variant = workbench_variant
    patches = [
        mock.patch.object(daemon_mod, "_fetch_ithome_rss_item", return_value=None),
        mock.patch.object(daemon_mod, "_fetch_open_meteo_city", return_value=None),
        mock.patch.object(daemon_mod, "time", clock),
    ]
    if patch_parser_tool:
        fake_pc = SimpleNamespace(
            is_tool_call=True, tool_name="archive", argument="synthetic archive query",
            to_dict=lambda: {"is_tool_call": True, "tool_name": "archive", "argument": "synthetic archive query", "injected_no_side_effect": True},
        )
        patches.append(mock.patch.object(daemon_mod, "parse_explicit_protocol_call", return_value=fake_pc))
        patches.append(mock.patch.object(daemon_mod, "OpenWorkbenchEnv", FakeWorkbench))
    for p in patches:
        p.start()
    try:
        rows = run_ticks(d, fake, clock, 1, end_tick, materials)
    finally:
        for p in reversed(patches):
            p.stop()
    summary = {
        "scenario": name, "materials": "synthetic_fixed_pair", "horizon_ticks": end_tick,
        "called_ticks": [r["tick"] for r in rows if r["fake_client_calls"]],
        "call_count": sum(1 for r in rows if r["fake_client_calls"]),
        "outcome_buckets": {},
        "trigger_counts": {},
        "workbench_instances": list(FakeWorkbench.instances),
        "final_state": _digest_state(d),
        "fake_calls": [
            {k: c[k] for k in ("prompt", "prompt_sha256", "request_tag", "seed", "contains_material_1", "contains_material_2")}
            for c in fake.calls
        ],
    }
    for r in rows:
        summary["outcome_buckets"][r["outcome_bucket"]] = summary["outcome_buckets"].get(r["outcome_bucket"], 0) + 1
        summary["trigger_counts"][r["trigger_source"]] = summary["trigger_counts"].get(r["trigger_source"], 0) + 1
    return summary, rows, d


def first_token_harness() -> dict[str, Any]:
    """CPU fixture: separate scene prefill from actual first sampled token feedback."""
    from reentry import runtime  # type: ignore
    from reentry.mapping import build_shared_maps, project_hidden  # type: ignore
    from reentry.protocol import load_protocol  # type: ignore
    from reentry.snn import PlasticSNN  # type: ignore
    from tests.fixture_backend import FixtureBackend  # type: ignore

    proto = load_protocol()
    maps = build_shared_maps(hidden_dim=32, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    fb = FixtureBackend(hidden_dim=32, hidden_mode="analog")
    events: list[tuple[int, str, np.ndarray]] = []
    request = runtime._begin_request(
        proto, phase="first_generation", input_ids=fb.encode_exact_text("neutral scene"),
        max_new_tokens=proto.generation.first_max_new_tokens, decode_seed=proto.seeds.first_decode,
        capture_layer_index=proto.model.capture_layer_index,
    )
    res = fb.generate(request, on_step=lambda h, s, k: events.append((s, k, np.asarray(h, dtype=np.float64))))
    first_token = int(res.output_ids[0]) if res.output_ids else None
    h_scene = events[0][2]
    h_first = events[1][2] if len(events) > 1 else None
    u_scene = project_hidden(h_scene, maps)
    snn_scene = PlasticSNN(proto.snn, proto.seeds.snn_init)
    r_scene = snn_scene.step(u=u_scene, noise=None, plastic=True)
    out = {
        "fixture_output_len": len(res.output_ids), "first_sampled_token": first_token,
        "callback_kinds": [(s, k) for s, k, _ in events],
        "scene_only": {"digest": snn_scene.digest(), "spikes": r_scene.spike_count, "trace_l2": float(np.linalg.norm(snn_scene.r_trace))},
    }
    if h_first is not None:
        u_real = project_hidden(h_first, maps)
        # normal first-token feedback
        sn = snn_scene.copy(); rr = sn.step(u=u_real, noise=None, plastic=True)
        # cut: zero input time step
        sc = snn_scene.copy(); rc = sc.step(u=None, noise=None, plastic=True)
        # scrambled matched norm first-token feedback (content-free random direction)
        rng = np.random.default_rng(proto.seeds.first_feedback_scramble)
        g = rng.normal(size=u_real.shape); g = g * (np.linalg.norm(u_real) / max(1e-15, np.linalg.norm(g)))
        ss = snn_scene.copy(); rs = ss.step(u=g, noise=None, plastic=True)
        out.update({
            "first_feedback": {
                "normal": {"digest": sn.digest(), "spikes": rr.spike_count, "trace_l2": float(np.linalg.norm(sn.r_trace)), "changed_from_scene": sn.digest() != snn_scene.digest()},
                "cut": {"digest": sc.digest(), "spikes": rc.spike_count, "trace_l2": float(np.linalg.norm(sc.r_trace)), "changed_from_scene": sc.digest() != snn_scene.digest()},
                "scrambled": {"digest": ss.digest(), "spikes": rs.spike_count, "trace_l2": float(np.linalg.norm(ss.r_trace)), "changed_from_scene": ss.digest() != snn_scene.digest()},
                "normal_vs_cut_digest_different": sn.digest() != sc.digest(),
                "normal_vs_scrambled_digest_different": sn.digest() != ss.digest(),
            },
            "first_token_enters_step1_feedback": True,
        })
    # Direct end: empty self-generated data separate
    fb_empty = FixtureBackend(hidden_dim=32, hidden_mode="analog", output_mode="direct_end")
    ev_empty: list[tuple[int, str, np.ndarray]] = []
    req_empty = runtime._begin_request(
        proto, phase="first_generation", input_ids=fb_empty.encode_exact_text("neutral scene"),
        max_new_tokens=proto.generation.first_max_new_tokens, decode_seed=proto.seeds.first_decode,
        capture_layer_index=proto.model.capture_layer_index,
    )
    res_empty = fb_empty.generate(req_empty, on_step=lambda h, s, k: ev_empty.append((s, k, np.asarray(h, dtype=np.float64))))
    out["empty_self_data_direct_end"] = {
        "status": res_empty.status, "output_len": len(res_empty.output_ids),
        "callback_kinds": [(s, k) for s, k, _ in ev_empty],
        "self_feedback_steps": max(0, len(ev_empty) - 1),
    }
    out["note"] = "FixtureBackend non-language CPU fixture only; not real 9B; first token sampled by fixture logits/RNG."
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "diagnostics" / "r2_original_step_tick.json"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    out: dict[str, Any] = {
        "run_id": "wave16_r2_20261225T0128Z",
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "original open_v2_r14/r14_open_v2_natural_daemon.py step_tick (v3), read-only import",
        "fake_boundary": "fake T4 capture endpoint, virtual no-action responses, non-9B; no real model/network/tools",
    }
    tmp = Path(tempfile.mkdtemp(prefix="wave16_r2_", dir=HERE))
    try:
        # residual sanity for fixed material pairs via original surprisal
        res_pairs = {}
        for name, pair in (("high", MAT_HIGH), ("low", MAT_LOW)):
            p = PredictiveSurprisalCore(base_threshold=0.50, adapt_up=0.14, adapt_decay=0.90)
            r1 = p.ingest(OpenEpisode("ev_1", 1, "fixed", pair[0]))
            r2 = p.ingest(OpenEpisode("ev_2", 1, "fixed", pair[1]))
            w = p.evaluate_wake_and_surface(top_k=3)
            res_pairs[name] = {"cosine": round(cosine_sim(embed_text_continuous(pair[0]), embed_text_continuous(pair[1])), 4),
                               "r1": r1["residual"], "r2": r2["residual"], "wake": w["wake"], "peak": w["peak_residual"], "theta": w["theta"]}
        out["fixed_material_residuals"] = res_pairs

        # 1. natural high residual original step_tick
        high_sum, high_rows, d_high = run_scenario(tmp / "high", "natural_high_residual_80ticks", MAT_HIGH, 80)
        out["scenario_1_natural_high"] = {"summary": high_sum}
        out["scenario_1_natural_high"]["ticks"] = [
            {k: r[k] for k in ("tick", "trigger_source", "outcome_bucket", "peek_residual", "theta", "hopfield_mode",
                               "surfaced_ids", "fake_client_calls", "prompt_contains_m1_m2", "state")}
            for r in high_rows
        ]
        # save DB path for restart before cleanup
        high_data = tmp / "high"

        # 2. low residual natural ingestion + artificial thought vector pair
        pair_thought = {}
        for label in ("with_thought", "without_thought"):
            fake = FakeT4(MAT_LOW)
            clock = FakeClock()
            d = make_daemon(tmp / f"low_{label}", MAT_LOW, fake, clock)
            patches = [
                mock.patch.object(daemon_mod, "_fetch_ithome_rss_item", return_value=None),
                mock.patch.object(daemon_mod, "_fetch_open_meteo_city", return_value=None),
                mock.patch.object(daemon_mod, "time", clock),
            ]
            for p in patches:
                p.start()
            try:
                rows = run_ticks(d, fake, clock, 1, 1, MAT_LOW)
                # artificial prior state, identical except thought vector
                d._ensure_l18_axes()
                d._l18_thought_vec = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                d._l18_thought_open_proj = 0.7
                d._l18_quiet_energy = 1.0
                d.last_llm_tick = -20
                if label == "without_thought":
                    d._l18_thought_vec = None
                    d._l18_thought_open_proj = 0.0
                    d._l18_quiet_energy = 0.0
                rows2 = run_ticks(d, fake, clock, 2, 80, MAT_LOW)
            finally:
                for p in reversed(patches):
                    p.stop()
            pair_thought[label] = {
                "called_ticks": [r["tick"] for r in rows2 if r["fake_client_calls"]],
                "call_count": sum(1 for r in rows2 if r["fake_client_calls"]),
                "outcome_buckets": {b: sum(1 for r in rows2 if r["outcome_bucket"] == b) for b in sorted({r["outcome_bucket"] for r in rows2})},
                "trigger_counts": {b: sum(1 for r in rows2 if r["trigger_source"] == b) for b in sorted({r["trigger_source"] for r in rows2})},
                "state_after_tick1": rows[0]["state"],
                "state_after_tick80": _digest_state(d),
                "first_call_prompt_sha256": next((c["prompt_sha256"] for c in fake.calls), None),
                "first_call_prompt_contains_m1_m2": next(((c["contains_material_1"], c["contains_material_2"]) for c in fake.calls), None),
                "fake_calls_count": len(fake.calls),
            }
        out["scenario_2_low_residual_artificial_thought_pair"] = {
            "note": "low-residual fixed materials naturally ingested once; old thought vector artificially set/cleared; pair only differs in thought vector",
            "pair": pair_thought,
        }

        # 3. same prior state only cooldown pair (high materials)
        cool_pair = {}
        for label, last_llm in (("natural_cooldown", 1), ("artificial_past_cooldown", -20)):
            fake = FakeT4(MAT_HIGH)
            clock = FakeClock()
            d = make_daemon(tmp / f"cool_{label}", MAT_HIGH, fake, clock)
            patches = [
                mock.patch.object(daemon_mod, "_fetch_ithome_rss_item", return_value=None),
                mock.patch.object(daemon_mod, "_fetch_open_meteo_city", return_value=None),
                mock.patch.object(daemon_mod, "time", clock),
            ]
            for p in patches:
                p.start()
            try:
                rows1 = run_ticks(d, fake, clock, 1, 1, MAT_HIGH)
                d.last_llm_tick = last_llm
                rows = run_ticks(d, fake, clock, 2, 20, MAT_HIGH)
            finally:
                for p in reversed(patches):
                    p.stop()
            cool_pair[label] = {
                "called_ticks_2_20": [r["tick"] for r in rows if r["fake_client_calls"]],
                "outcome_buckets_2_20": {b: sum(1 for r in rows if r["outcome_bucket"] == b) for b in sorted({r["outcome_bucket"] for r in rows})},
                "state_after_tick1": rows1[0]["state"],
                "state_after_tick20": _digest_state(d),
            }
        out["scenario_3_cooldown_pair"] = {
            "note": "identical high residual ingestion/tick1; only last_llm_tick artificially changed in B (cooldown state); artificial state labelled",
            "pair": cool_pair,
        }

        # 4. restart original loading logic on high DB
        fake_r = FakeT4(MAT_HIGH)
        clock_r = FakeClock(); clock_r.now = 900000.0 + 80 * 12.0
        d_restart = daemon_mod.OpenV2NaturalDaemon(data_dir=high_data / "data", env_file=high_data / "fake.env", port=0, tick_seconds=12.0)
        d_restart.client = fake_r
        with mock.patch.object(daemon_mod, "_fetch_ithome_rss_item", return_value=None), \
             mock.patch.object(daemon_mod, "_fetch_open_meteo_city", return_value=None), \
             mock.patch.object(daemon_mod, "time", clock_r):
            pre_restart = _digest_state(d_restart)
            rows_restart = run_ticks(d_restart, fake_r, clock_r, 81, 100, MAT_HIGH)
        out["scenario_4_restart_original_loading"] = {
            "note": "original __init__ reloads events_v2 from same temp DB; in-memory thought/energy/habituation/cooldown reset",
            "state_before_tick81": pre_restart,
            "called_ticks_81_100": [r["tick"] for r in rows_restart if r["fake_client_calls"]],
            "outcome_buckets_81_100": {b: sum(1 for r in rows_restart if r["outcome_bucket"] == b) for b in sorted({r["outcome_bucket"] for r in rows_restart})},
            "trigger_counts_81_100": {b: sum(1 for r in rows_restart if r["trigger_source"] == b) for b in sorted({r["trigger_source"] for r in rows_restart})},
            "first_ticks": [{k: r[k] for k in ("tick", "trigger_source", "outcome_bucket", "peek_residual", "theta", "hopfield_mode", "fake_client_calls")} for r in rows_restart[:5]],
        }
        d_high.conn.close()

        # 5. receipt variants through original writeback path with injected parser/fake workbench
        receipt = {}
        for variant in ("Real_Receipt", "No_Receipt", "Irrelevant_Receipt", "Failed_Receipt"):
            fake = FakeT4(MAT_HIGH, raw_response="内部记录：需要归档核对。")
            clock = FakeClock()
            d = make_daemon(tmp / f"receipt_{variant}", MAT_HIGH, fake, clock)
            FakeWorkbench.instances = []
            fake_pc = SimpleNamespace(
                is_tool_call=True, tool_name="archive", argument="synthetic archive query",
                to_dict=lambda: {"is_tool_call": True, "tool_name": "archive", "argument": "synthetic archive query", "injected_no_side_effect": True},
            )
            with mock.patch.object(daemon_mod, "_fetch_ithome_rss_item", return_value=None), \
                 mock.patch.object(daemon_mod, "_fetch_open_meteo_city", return_value=None), \
                 mock.patch.object(daemon_mod, "time", clock), \
                 mock.patch.object(daemon_mod, "parse_explicit_protocol_call", return_value=fake_pc), \
                 mock.patch.object(daemon_mod, "OpenWorkbenchEnv", FakeWorkbench):
                FakeWorkbench.variant = variant
                rows = run_ticks(d, fake, clock, 1, 30, MAT_HIGH)
            prompts = [c["prompt"] for c in fake.calls]
            receipt[variant] = {
                "call_ticks": [r["tick"] for r in rows if r["fake_client_calls"]],
                "prompt_hashes": [c["prompt_sha256"] for c in fake.calls],
                "unique_prompt_hashes": sorted(set(c["prompt_sha256"] for c in fake.calls)),
                "first_call_result": next((r["program_executed_result"] for r in rows if r["program_executed_result"].get("executed")), None),
                "program_executed_result_variants": sorted({json.dumps(r["program_executed_result"], sort_keys=True, ensure_ascii=False) for r in rows if r["program_executed_result"]}),
                "workbench_instances": list(FakeWorkbench.instances),
                "state_after_tick30": _digest_state(d),
                "budget_rows": int(d.conn.execute("SELECT COUNT(*) FROM dedicated_natural_budget_v2").fetchone()[0]),
                "next_prompt_contains_tool_receipt": any(("simulated_real_receipt_alpha" in p or "unrelated_synthetic_fact" in p or "simulated_failure_receipt" in p) for p in prompts[1:]),
            }
            d.conn.close()
        prompts_sets = {v: tuple(receipt[v]["prompt_hashes"]) for v in receipt}
        receipt_summary = {
            "variants": receipt,
            "all_next_prompt_hash_sequences_identical": len(set(prompts_sets.values())) == 1,
            "any_receipt_enters_next_prompt": any(v["next_prompt_contains_tool_receipt"] for v in receipt.values()),
            "workbench_new_per_call": all(len(v["workbench_instances"]) == len(v["call_ticks"]) for v in receipt.values()),
            "single_resource_credits_each_instance": sorted({inst["resource_credits"] for v in receipt.values() for inst in v["workbench_instances"]}),
            "hourly_budget_table_rows_match_calls": all(v["budget_rows"] == len(v["call_ticks"]) for v in receipt.values()),
        }
        out["scenario_5_receipt_writeback_pair"] = receipt_summary

        # 6. SNN first token separation
        out["scenario_6_first_token_snn_fixture"] = first_token_harness()
        out["wall_seconds"] = round(time.perf_counter() - t0, 3)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": args.out, "wall_seconds": out.get("wall_seconds"),
        "high_called_ticks": out["scenario_1_natural_high"]["summary"]["called_ticks"][:12],
        "high_call_count": out["scenario_1_natural_high"]["summary"]["call_count"],
        "thought_pair": {k: v["called_ticks"] for k, v in out["scenario_2_low_residual_artificial_thought_pair"]["pair"].items()},
        "cooldown_pair": {k: v["called_ticks_2_20"][:8] for k, v in out["scenario_3_cooldown_pair"]["pair"].items()},
        "restart_calls": out["scenario_4_restart_original_loading"]["called_ticks_81_100"],
        "receipt_prompts_identical": out["scenario_5_receipt_writeback_pair"]["all_next_prompt_hash_sequences_identical"],
        "receipt_enters_prompt": out["scenario_5_receipt_writeback_pair"]["any_receipt_enters_next_prompt"],
        "first_token": out["scenario_6_first_token_snn_fixture"].get("first_feedback"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
