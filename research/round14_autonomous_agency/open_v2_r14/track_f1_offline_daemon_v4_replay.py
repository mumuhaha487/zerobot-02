r"""Track F1 (Frozen Protocol `ZeroBot02_Round14_Wave11_UnifiedGateB_GentleSlowW_DaemonV4_Frozen_v1`):
Isolated Seeded Offline Replay of Live `18706 v3` Comparing:
  1. `Replica_Old_v3`: exact current live `18706 v3` (without `inspected=True` after speaking -> reproduces repeat wakes!)
  2. `Replica_Fixed_v4`: marks surfaced episodes `ep.inspected = True` after speaking + uses Unified Bayesian PMI ×
     Global Novelty × Smooth L18 Openness quiet recall (eliminating unchanged-batch repeat wakes!)
  3. `Replica_Fixed_v4_Neural_Disconnected`: exact `inspected=True` fix with neural quiet recall disconnected!

Strictly reads an atomic SQLite backup inside `D:\project\zerobot-02-rnn\.local_r14_runtime\` — ZERO modification to live `18706 v3`!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import ObjectiveEpisode, cos_sim, normalize_vec
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt
from open_v2_r14.track_a3_global_gate_b_full_8fork import unified_global_pmi_openness_scores
from open_v2_r14.track_c_daemon_offline_ablation_and_receipts import _atomic_sqlite_backup
from open_world_r14.open_mechanisms import OpenEpisode, PredictiveSurprisalCore

EXP_ID = "R14_TrackF1_Offline_Daemon_V4_InspectedFix_Replay_v1"


def _replay_variant(
    *,
    variant_name: str,
    events_by_tick: dict[int, list[dict[str, Any]]],
    start_tick: int,
    end_tick: int,
    mark_inspected: bool,
    quiet_mode: str,  # "l18_v3" | "bayesian_pmi_v4" | "disconnected"
    client: T4AuditedYi9BClient,
    m18: list[float],
    d_open: list[float],
    ep_vec_cache: dict[str, list[float]],
    lp_cache: dict[tuple[str, str], float],
) -> dict[str, Any]:
    surprisal = PredictiveSurprisalCore(base_threshold=0.56, adapt_up=0.14, adapt_decay=0.90)
    episodes: list[ObjectiveEpisode] = []
    syn_gain: dict[str, float] = {}
    thought_vec: list[float] | None = None
    thought_txt: str = ""
    thought_open_proj: float = 0.0
    quiet_energy: float = 0.0
    last_llm_tick: int = start_tick - 20
    calls: list[dict[str, Any]] = []
    trig_counts: dict[str, int] = {}

    def _embed(txt: str) -> list[float]:
        if txt not in ep_vec_cache:
            raw = client.extract_hidden(txt, layer_idx=18)["vector"]
            ep_vec_cache[txt] = normalize_vec([raw[i] - m18[i] for i in range(len(m18))])
        return ep_vec_cache[txt]

    def _surp(ctx: str, tgt: str) -> float:
        key = (ctx, tgt)
        if key not in lp_cache:
            lp_cache[key] = float(client.score_logprob(ctx, tgt)["surprisal_nats"])
        return lp_cache[key]

    for tick in range(start_tick, end_tick + 1):
        for ev in events_by_tick.get(tick, []):
            eid = f"ev_{ev['seq_id']}"
            surprisal.ingest(OpenEpisode(eid, tick, str(ev["source"]), str(ev["content"])))
            episodes.append(ObjectiveEpisode(eid, tick, str(ev["source"]), str(ev["content"])))

        wake = surprisal.evaluate_wake_and_surface(top_k=3)
        trigger = "none"
        surfaced_lines: list[str] = []
        surfaced_ids: list[str] = []

        if wake["wake"] and wake["surfaced_episodes"]:
            trigger = "predictive_surprisal_residual"
            surfaced_lines = [e.content for e in wake["surfaced_episodes"]]
            surfaced_ids = [e.ep_id for e in wake["surfaced_episodes"]]
        elif quiet_mode != "disconnected" and thought_txt and thought_open_proj > 0.0 and quiet_energy >= 0.35 and (tick - last_llm_tick) >= 12:
            pool = episodes[-16:]
            if quiet_mode == "l18_v3" and thought_vec is not None:
                scored = []
                for ep in pool:
                    rc = cos_sim(_embed(ep.content), thought_vec)
                    ec = rc * syn_gain.get(ep.ep_id, 1.0) * quiet_energy
                    scored.append((ec, rc, ep))
                if scored:
                    scored.sort(key=lambda x: x[0], reverse=True)
                    if scored[0][0] >= 0.26 and scored[0][1] >= 0.26:
                        chosen = sorted([ep for ec, _, ep in scored if ec >= max(0.22, 0.78 * scored[0][0])][:2], key=lambda e: e.tick)
                        trigger = "l18_two_axis_neural_quiet_recall"
                        surfaced_lines = [e.content for e in chosen]
                        surfaced_ids = [e.ep_id for e in chosen]
            elif quiet_mode == "bayesian_pmi_v4" and pool:
                h0 = _surp("对方：-\n我：", thought_txt)
                hcs = [_surp(build_pure_open_prompt(objective_lines=[ep.content], boundary_mode="N0_no_boundary"), thought_txt) for ep in pool]
                ug = unified_global_pmi_openness_scores(h0, hcs, thought_open_proj, beta_pmi=0.65)
                scored_b = [(ug["boosts"][i] * syn_gain.get(ep.ep_id, 1.0) * quiet_energy, ep) for i, ep in enumerate(pool)]
                scored_b.sort(key=lambda x: x[0], reverse=True)
                if scored_b and scored_b[0][0] >= 0.20:
                    chosen = sorted([ep for sc, ep in scored_b if sc >= max(0.18, 0.75 * scored_b[0][0])][:2], key=lambda e: e.tick)
                    trigger = "bayesian_pmi_global_quiet_recall"
                    surfaced_lines = [e.content for e in chosen]
                    surfaced_ids = [e.ep_id for e in chosen]

        if trigger == "none" or (tick - last_llm_tick) < 8:
            continue

        prompt = build_pure_open_prompt(objective_lines=surfaced_lines, boundary_mode="N0_no_boundary")
        resp = client.complete(prompt, max_tokens=96, temperature=0.25, seed=44000 + tick, request_tag=f"{EXP_ID}:{variant_name}:t{tick}")
        last_llm_tick = tick
        raw_out = resp["raw_model_output_exact"].strip()
        trig_counts[trigger] = trig_counts.get(trigger, 0) + 1

        if mark_inspected:
            s_set = set(surfaced_ids)
            for oe in surprisal.episodes:
                if oe.ep_id in s_set:
                    oe.inspected = True
                    surprisal.ep_residual[oe.ep_id] = surprisal.ep_residual.get(oe.ep_id, 0.0) * 0.35

        if raw_out:
            for sid in surfaced_ids:
                syn_gain[sid] = max(0.15, syn_gain.get(sid, 1.0) * 0.45)
            tv = _embed(raw_out)
            op = cos_sim(tv, d_open)
            thought_open_proj = op
            if op > 0.0:
                thought_vec = tv
                thought_txt = raw_out
                quiet_energy = 1.0 if trigger == "predictive_surprisal_residual" else round(quiet_energy * 0.45, 4)
            else:
                thought_vec = None
                thought_txt = ""
                quiet_energy = 0.0

        calls.append({
            "tick": tick,
            "trigger_source": trigger,
            "surfaced_ids": surfaced_ids,
            "t4_exact_input_verified": resp["t4_exact_input_verified"],
            "raw_model_output_exact": raw_out,
        })

    # Count consecutive identical-surfaced_ids repeat wakes (the exact ev_104+ev_109 bug!)
    repeat_same_batch = 0
    for i in range(1, len(calls)):
        if calls[i]["surfaced_ids"] == calls[i - 1]["surfaced_ids"] and calls[i]["trigger_source"] == "predictive_surprisal_residual":
            repeat_same_batch += 1

    return {
        "variant": variant_name,
        "mark_inspected": mark_inspected,
        "quiet_mode": quiet_mode,
        "total_t4_calls": len(calls),
        "quiet_ratio": round(1.0 - len(calls) / max(1, (end_tick - start_tick + 1)), 4),
        "trigger_counts": trig_counts,
        "consecutive_identical_batch_repeat_wakes": repeat_same_batch,
        "calls": calls,
    }


def main() -> int:
    env_file = Path(r"D:\project\zerobot-02-rnn\.local_r14_runtime\zerobot-r14-win-live\win_colab_tunnel.env")
    src_db = Path(r"D:\project\zerobot-02-rnn\.local_r14_runtime\zerobot-r14-win-open-v2-live\r14_open_v2_individual.sqlite3")
    dst_db = Path(r"D:\project\zerobot-02-rnn\.local_r14_runtime\zerobot-r14-track-c-replay\snapshot_18706_track_f1.sqlite3")
    client = T4AuditedYi9BClient(env_file)

    snap_meta = _atomic_sqlite_backup(src_db, dst_db)
    conn = sqlite3.connect(str(dst_db))
    conn.row_factory = sqlite3.Row
    all_events = [dict(r) for r in conn.execute("SELECT seq_id, tick, source, provenance, content, archive_detail FROM events_v2 ORDER BY seq_id ASC").fetchall()]
    conn.close()

    end_tick = max((e["tick"] for e in all_events), default=1)
    start_tick = max(1, end_tick - 180)
    events_by_tick: dict[int, list[dict[str, Any]]] = {}
    for e in all_events:
        if start_tick <= e["tick"] <= end_tick:
            events_by_tick.setdefault(int(e["tick"]), []).append(e)

    refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(len(refs18[0]))]
    o_raw = [client.extract_hidden(t, layer_idx=18)["vector"] for t in GENERIC_OPEN_ANCHORS]
    c_raw = [client.extract_hidden(t, layer_idx=18)["vector"] for t in GENERIC_CLOSED_ANCHORS]
    o_vecs = [normalize_vec([v[i] - m18[i] for i in range(len(m18))]) for v in o_raw]
    c_vecs = [normalize_vec([v[i] - m18[i] for i in range(len(m18))]) for v in c_raw]
    d_open = normalize_vec([sum(x[i] for x in o_vecs) / len(o_vecs) - sum(x[i] for x in c_vecs) / len(c_vecs) for i in range(len(m18))])

    ep_cache: dict[str, list[float]] = {}
    lp_cache: dict[tuple[str, str], float] = {}

    r_old = _replay_variant(variant_name="Replica_Old_v3", events_by_tick=events_by_tick, start_tick=start_tick, end_tick=end_tick, mark_inspected=False, quiet_mode="l18_v3", client=client, m18=m18, d_open=d_open, ep_vec_cache=ep_cache, lp_cache=lp_cache)
    r_v4 = _replay_variant(variant_name="Replica_Fixed_v4_BayesianPMI", events_by_tick=events_by_tick, start_tick=start_tick, end_tick=end_tick, mark_inspected=True, quiet_mode="bayesian_pmi_v4", client=client, m18=m18, d_open=d_open, ep_vec_cache=ep_cache, lp_cache=lp_cache)
    r_disc = _replay_variant(variant_name="Replica_Fixed_v4_Neural_Disconnected", events_by_tick=events_by_tick, start_tick=start_tick, end_tick=end_tick, mark_inspected=True, quiet_mode="disconnected", client=client, m18=m18, d_open=d_open, ep_vec_cache=ep_cache, lp_cache=lp_cache)

    v4_map = {c["tick"]: c for c in r_v4["calls"]}
    disc_map = {c["tick"]: c for c in r_disc["calls"]}
    common = sorted(set(v4_map) & set(disc_map))
    common_eq = sum(1 for t in common if v4_map[t]["raw_model_output_exact"] == disc_map[t]["raw_model_output_exact"])

    summary = {
        "window": [start_tick, end_tick],
        "old_v3_calls": r_old["total_t4_calls"],
        "old_v3_repeat_same_batch_wakes": r_old["consecutive_identical_batch_repeat_wakes"],
        "fixed_v4_calls": r_v4["total_t4_calls"],
        "fixed_v4_repeat_same_batch_wakes": r_v4["consecutive_identical_batch_repeat_wakes"],
        "fixed_v4_triggers": r_v4["trigger_counts"],
        "fixed_v4_disconnected_calls": r_disc["total_t4_calls"],
        "fixed_v4_extra_neural_ticks": sorted(set(v4_map) - set(disc_map)),
        "fixed_v4_vs_disc_common_exact_seeded": f"{common_eq}/{len(common)}",
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXP_ID,
        "protocol_id": "ZeroBot02_Round14_Wave11_UnifiedGateB_GentleSlowW_DaemonV4_Frozen_v1",
        "snapshot_meta": snap_meta,
        "summary": summary,
        "replicas": {"old_v3": r_old, "fixed_v4": r_v4, "fixed_v4_disconnected": r_disc},
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_track_f1_offline_daemon_v4_replay.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("TRACK F1 SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
