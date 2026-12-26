"""Isolated real Yi-1.5-9B Base NF4 diagnostic & v2 acceptance runner (ZB13 r4).

Two strictly separated parts (never uploads private DBs, never rewrites prior archives):
1) Anchor continuation diagnostic for the two prior 300s machine-wall-stopped legacy runs
   (`greenhouse` 41+2373 tok, `wooden_rod` 69+2319 tok):
   - Reads the remote prior JSON token sequences directly on the SAME T4.
   - Reconstructs exact KV (+ layer-18 modulation for `wooden_rod`) and steps the exact
     original RNG stream token-by-token through EVERY archived output position.
   - Stops IMMEDIATELY on ANY single mismatch (`cannot_reproduce_equivalent_continuation`).
   - Only if 100% of archived positions match, continues seamlessly until native EOS,
     `model_max_ctx=4096`, or the authorized wall cap.
2) Fresh open-world acceptance run of the NEW schema-v2 engine across 3 brand-new objective
   task-free Chinese scenes, with TRUE separate OS subprocess pause & resume (Process 1
   loads model, stages 3 events, pauses after event 1, exits completely; Process 2 reloads
   model in a brand-new PID, replays exact layer-18 modulations, consumes events 2 & 3,
   runs quiet steps with the non-forced opportunity gate).

All runs marked `is_formal=False`. Default stdout omits private model prose.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ST_ROOT = R14_ROOT / "island_scene_trace"
MS_ROOT = R14_ROOT / "island_material_space"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(ST_ROOT), str(MS_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from free_engine import (  # type: ignore
    FreeLifeRunner,
    FreeLifeStore,
    SAMPLING_NATIVE,
    _assoc_to_arrays,
    forward_tokens_chunked,
    make_free_config,
    read_free_status_readonly,
)
from open_world import utc_now  # type: ignore
from perception import render_open_perception  # type: ignore
from reentry.sampling import make_rng, sample_next_token  # type: ignore
from run_scene_trace import YiBaseBackend, _write_json  # type: ignore
from scene_memory import (  # type: ignore
    CenteredDeltaState,
    CenteredEpisodeAccumulator,
    PlasticSNN,
    make_shared_context,
    project_hidden,
    read_centered_delta,
    write_centered_delta,
)

# 3 brand-new objective task-free Chinese scenes (distinct from all prior batches).
R4_OPEN_SCENES: tuple[dict[str, str], ...] = (
    {
        "event_id": "r4_ev_1",
        "label": "canal_lock",
        "text": "雨停后的旧船闸边浮着几片碎木皮，石壁的水线留着一层深褐色青苔，铁栏杆上挂着滴水的测尺牌，对岸修车棚亮起一盏偏黄的灯。",
    },
    {
        "event_id": "r4_ev_2",
        "label": "laundry_yard",
        "text": "下午的院子里没人走动，几只空塑料盆扣在砖台上，晾衣绳垂着两双半干的灰袜子，风从矮墙外吹进来带着一点湿土味。",
    },
    {
        "event_id": "r4_ev_3",
        "label": "station_locker",
        "text": "县城老站厅角落摆着一排掉漆的铁皮寄存柜，其中两格门缝虚掩，地上散着一张卷了边的旧时刻表和半截干掉的粉笔。",
    },
)

R4_DECODE_SEED = 134001
R4_NOISE_SEED = 134501
R4_GATE_SEED = 134901


def _verify_and_continue_anchor(
    backend: YiBaseBackend,
    *,
    anchor_json_path: Path,
    anchor_name: str,
    model_max_ctx: int,
    max_wall_sec: float,
    mod_v_read: np.ndarray | None,
    mod_nbar: float,
    out_path: Path,
) -> dict[str, Any]:
    if not anchor_json_path.is_file():
        res = {"anchor_name": anchor_name, "status": "prior_anchor_json_missing"}
        _write_json(out_path, res)
        return res

    prior = json.loads(anchor_json_path.read_text(encoding="utf-8"))
    prefix_ids = [int(x) for x in prior["prefix_token_ids"]]
    prior_out_ids = [int(x) for x in prior["output_token_ids"]]
    decode_seed = int(prior["decode_seed"])
    sp = prior["sampling_params"]
    temp = float(sp["temperature"])
    top_p = float(sp["top_p"])
    rep_pen = float(sp["repetition_penalty"])
    stop_set = set(int(x) for x in backend.stop_token_ids)

    t0 = time.monotonic()
    deadline = t0 + float(max_wall_sec)
    rng = make_rng(decode_seed)
    mod_sched = ({len(prefix_ids) - 1: (mod_v_read, float(mod_nbar))} if mod_v_read is not None else None)
    past_kv, next_logits, applied_mods = forward_tokens_chunked(
        backend, prefix_ids, past_kv=None, chunk_size=256, mod_schedule=mod_sched
    )

    # Verify EVERY SINGLE archived sampling draw token-by-token before extending!
    running_ids = list(prefix_ids)
    matched = 0
    mismatch_detail = None
    for idx, exp_tok in enumerate(prior_out_ids):
        if time.monotonic() >= deadline:
            res = {
                "anchor_name": anchor_name,
                "status": "machine_wall_limit_during_verification",
                "matched_tokens": matched,
                "prior_tokens": len(prior_out_ids),
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }
            _write_json(out_path, res)
            print(f"[anchor_r4] {anchor_name} wall_limit during verify {matched}/{len(prior_out_ids)}", flush=True)
            return res
        prev = running_ids if rep_pen != 1.0 else ()
        got_tok = int(
            sample_next_token(
                next_logits,
                previous_token_ids=prev,
                temperature=temp,
                top_p=top_p,
                repetition_penalty=rep_pen,
                rng=rng,
            )
        )
        if got_tok != exp_tok:
            mismatch_detail = {"at_index": idx, "expected_token": exp_tok, "got_token": got_tok}
            break
        matched += 1
        running_ids.append(got_tok)
        past_kv, next_logits, _ = forward_tokens_chunked(
            backend, [got_tok], past_kv=past_kv, chunk_size=1
        )

    if mismatch_detail is not None:
        res = {
            "anchor_name": anchor_name,
            "status": "cannot_reproduce_equivalent_continuation",
            "matched_tokens": matched,
            "prior_tokens": len(prior_out_ids),
            "mismatch": mismatch_detail,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "continuation_tokens": 0,
            "applied_mods_count": len(applied_mods),
            "is_formal": False,
        }
        _write_json(out_path, res)
        print(f"[anchor_r4] {anchor_name} MISMATCH at {mismatch_detail['at_index']} (matched {matched}/{len(prior_out_ids)}) -> STOPPED", flush=True)
        return res

    # Exact parity verified across ALL prior tokens! Continue seamlessly to EOS / 4096 / wall cap.
    cont_ids: list[int] = []
    finish_reason = "eos"
    while True:
        if len(running_ids) >= model_max_ctx:
            finish_reason = "model_max_ctx_reached"
            break
        if time.monotonic() >= deadline:
            finish_reason = "machine_wall_limit"
            break
        prev = running_ids if rep_pen != 1.0 else ()
        tok = int(
            sample_next_token(
                next_logits,
                previous_token_ids=prev,
                temperature=temp,
                top_p=top_p,
                repetition_penalty=rep_pen,
                rng=rng,
            )
        )
        if tok in stop_set:
            finish_reason = "eos"
            break
        cont_ids.append(tok)
        running_ids.append(tok)
        past_kv, next_logits, _ = forward_tokens_chunked(
            backend, [tok], past_kv=past_kv, chunk_size=1
        )

    elapsed = round(time.monotonic() - t0, 2)
    res = {
        "anchor_name": anchor_name,
        "status": "verified_exact_and_continued",
        "matched_tokens": matched,
        "prior_tokens": len(prior_out_ids),
        "continuation_token_ids": cont_ids,
        "continuation_tokens": len(cont_ids),
        "continuation_text": backend.decode_tokens(cont_ids),
        "total_tokens_incl_prefix": len(running_ids),
        "finish_reason": finish_reason,
        "model_max_ctx": int(model_max_ctx),
        "elapsed_sec": elapsed,
        "applied_mods_count": len(applied_mods),
        "is_formal": False,
        "recorded_utc": utc_now(),
    }
    _write_json(out_path, res)
    print(
        f"[anchor_r4] {anchor_name} VERIFIED {matched}/{len(prior_out_ids)} -> "
        f"cont={len(cont_ids)} total={len(running_ids)} fin={finish_reason} sec={elapsed}",
        flush=True,
    )
    return res


def _reconstruct_rod_mod(backend: YiBaseBackend, proto: Any, maps: Any) -> tuple[np.ndarray, float]:
    perc_text = render_open_perception(
        tick=0, world_version=1, material_remaining=16,
        visible_objects={"s2": {"x": 4, "y": 2, "shape": "rod", "material": "wood"}},
    )
    snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
    assoc = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
    acc = CenteredEpisodeAccumulator(snn.cfg.n_neurons, backend.hidden_size)

    def _on_t(h: np.ndarray, _p: int) -> None:
        u = project_hidden(h, maps)
        rr = snn.step(u=u, noise=None, plastic=True)
        acc.add(h, snn, rr.spike_count)

    forward_tokens_chunked(backend, backend.tokenize_raw(perc_text), past_kv=None, chunk_size=256, on_token_hidden=_on_t)
    a_raw, hbar = acc.finalize_raw()
    assoc, _ = write_centered_delta(assoc, a_raw, hbar)
    v_read, _s = read_centered_delta(assoc.m_mat, snn)
    return v_read, float(assoc.nbar)


def _run_acceptance_part(
    phase: str,
    model_dir: Path,
    home: Path,
    device: str,
    turn_wall_sec: float,
    total_wall_sec: float,
) -> dict[str, Any]:
    backend = YiBaseBackend(model_dir, home / f"_hf_{phase}", device=device, layer_index=18)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model_max_ctx = int(cfg_raw.get("max_position_embeddings", 4096))
    proto, maps = make_shared_context(backend.hidden_size)
    cfg = make_free_config(
        backend_kind="dev_yi15_9b_base_nf4_non_formal",
        sampling_mode=SAMPLING_NATIVE,
        model_max_ctx=model_max_ctx,
        chunk_size=256,
        layer_index=18,
        proto=proto,
        maps=maps,
        enable_layer18_mod=True,
        decode_seed=R4_DECODE_SEED,
        noise_seed=R4_NOISE_SEED,
        gate_seed=R4_GATE_SEED,
        noise_sigma=float(proto.snn.noise_sigma),
    )
    store = FreeLifeStore(home)
    t_all = time.monotonic()
    deadline = t_all + float(total_wall_sec)
    if phase == "proc1":
        snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
        assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
        st = store.init_new(
            run_id=f"open_r4_yi9b_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}",
            backend_kind="dev_yi15_9b_base_nf4_non_formal",
            is_formal=False,
            identity=backend.identity_info,
            config=cfg,
            snn_arrays=snn0.state_arrays(),
            assoc_arrays=_assoc_to_arrays(assoc0),
            decode_rng_state=np.random.Generator(np.random.PCG64(R4_DECODE_SEED)).bit_generator.state,
            noise_rng_state=np.random.Generator(np.random.PCG64(R4_NOISE_SEED)).bit_generator.state,
            gate_rng_state=np.random.Generator(np.random.PCG64(R4_GATE_SEED)).bit_generator.state,
        )
        for sc in R4_OPEN_SCENES:
            store.enqueue_event(event_id=sc["event_id"], text=sc["text"], label=sc["label"], source_file="r4_scene_feed")
    else:
        st = store.open_for_resume(
            expected_backend_kind="dev_yi15_9b_base_nf4_non_formal",
            expected_is_formal=False,
            expected_identity=backend.identity_info,
            expected_config=cfg,
        )

    events_done = []
    gens = []
    gates = []
    try:
        runner = FreeLifeRunner(store, backend, proto, maps, st)
        if phase == "proc1":
            # Consume ONLY event 1, run opportunity gate (non-forced!), then pause cleanly & EXIT OS PROCESS!
            ev1 = store.fetch_next_unconsumed_event()
            assert ev1 is not None
            pr = runner.perceive_external_event_row(ev1, deadline_mono=deadline)
            events_done.append({"event_id": ev1["event_id"], "tokens": pr["tokens"], "spikes": pr["spikes"]})
            gate = runner.decide_opportunity(spikes=int(pr["spikes"]), is_post_event=True)
            gates.append(gate)
            if gate["gate_opened"]:
                gr = runner.generate_until_eos_or_boundary(
                    decision_source=gate["decision_source"],
                    deadline_mono=min(deadline, time.monotonic() + float(turn_wall_sec)),
                )
                gens.append({"gen_seq": gr.get("gen_seq"), "src": gate["decision_source"], "fin": gr["finish_reason"], "tokens": len(gr["output_token_ids"]), "ch": gr.get("channel_status")})
            runner.run_state = "paused_by_user"
            runner._checkpoint()
            print(f"[r4_proc1] paused cleanly: pending_events=2 ev1={ev1['event_id']} gate_open={gate['gate_opened']}", flush=True)
        else:
            # Brand-new OS process! Replays exact modulation_events, drains events 2 & 3 with non-forced gate,
            # plus 12 quiet SNN steps allowing quiet_no_call or non-spike opportunity!
            while time.monotonic() < deadline:
                ev = store.fetch_next_unconsumed_event()
                if ev is None:
                    break
                pr = runner.perceive_external_event_row(ev, deadline_mono=deadline)
                if pr["paused"]:
                    break
                events_done.append({"event_id": ev["event_id"], "tokens": pr["tokens"], "spikes": pr["spikes"]})
                gate = runner.decide_opportunity(spikes=int(pr["spikes"]), is_post_event=True)
                gates.append(gate)
                if gate["gate_opened"]:
                    gr = runner.generate_until_eos_or_boundary(
                        decision_source=gate["decision_source"],
                        deadline_mono=min(deadline, time.monotonic() + float(turn_wall_sec)),
                    )
                    gens.append({"gen_seq": gr.get("gen_seq"), "src": gate["decision_source"], "fin": gr["finish_reason"], "tokens": len(gr["output_token_ids"]), "ch": gr.get("channel_status")})
                print(f"[r4_proc2] ev={ev['event_id']} gate={gate['decision_source']} opened={gate['gate_opened']}", flush=True)

            # Brief quiet interval (12 steps, content-free, zero forced calls).
            for qi in range(12):
                if time.monotonic() >= deadline:
                    break
                qg = runner.step_quiet_and_decide(snn_steps=1)
                gates.append(qg)
                if qg["gate_opened"] and runner.last_logits is not None:
                    gr = runner.generate_until_eos_or_boundary(
                        decision_source=qg["decision_source"],
                        deadline_mono=min(deadline, time.monotonic() + float(turn_wall_sec)),
                    )
                    gens.append({"gen_seq": gr.get("gen_seq"), "src": qg["decision_source"], "fin": gr["finish_reason"], "tokens": len(gr["output_token_ids"]), "ch": gr.get("channel_status")})
                    print(f"[r4_proc2] quiet#{qi} opened={qg['decision_source']} fin={gr['finish_reason']} tok={len(gr['output_token_ids'])}", flush=True)
            runner.run_state = "clean_idle"
            runner._checkpoint()
        final_st = store.load_state()
    finally:
        store.close()

    res = {
        "phase": phase,
        "run_id": final_st["run_id"],
        "events_done": events_done,
        "gates": gates,
        "gens": gens,
        "active_context_tokens": len(final_st["active_context_token_ids"]),
        "total_tokens_perceived": final_st["total_tokens_perceived"],
        "total_tokens_generated": final_st["total_tokens_generated"],
        "elapsed_sec": round(time.monotonic() - t_all, 2),
        "is_formal": False,
    }
    _write_json(home / f"summary_{phase}.json", res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("anchors", "proc1", "proc2"))
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--prior-anchors-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--anchor-wall-sec", type=float, default=420.0)
    ap.add_argument("--turn-wall-sec", type=float, default=240.0)
    ap.add_argument("--total-wall-sec", type=float, default=600.0)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    if args.mode == "anchors":
        out_dir.mkdir(parents=True, exist_ok=True)
        backend = YiBaseBackend(args.model_dir, out_dir / "_hf_anchors", device=args.device, layer_index=18)
        cfg_raw = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
        model_max_ctx = int(cfg_raw.get("max_position_embeddings", 4096))
        proto, maps = make_shared_context(backend.hidden_size)
        padir = Path(args.prior_anchors_dir)
        r_gh = _verify_and_continue_anchor(
            backend,
            anchor_json_path=padir / "greenhouse_legacy_eos.json",
            anchor_name="greenhouse_legacy_resume",
            model_max_ctx=model_max_ctx,
            max_wall_sec=args.anchor_wall_sec,
            mod_v_read=None,
            mod_nbar=0.0,
            out_path=out_dir / "greenhouse_continuation.json",
        )
        rod_v, rod_nbar = _reconstruct_rod_mod(backend, proto, maps)
        r_rod = _verify_and_continue_anchor(
            backend,
            anchor_json_path=padir / "wooden_rod_legacy_eos.json",
            anchor_name="wooden_rod_legacy_resume",
            model_max_ctx=model_max_ctx,
            max_wall_sec=args.anchor_wall_sec,
            mod_v_read=rod_v,
            mod_nbar=rod_nbar,
            out_path=out_dir / "wooden_rod_continuation.json",
        )
        _write_json(out_dir / "anchors_r4_summary.json", {"greenhouse": r_gh["status"], "wooden_rod": r_rod["status"], "is_formal": False})
    else:
        _run_acceptance_part(args.mode, args.model_dir, out_dir, args.device, args.turn_wall_sec, args.total_wall_sec)


if __name__ == "__main__":
    main()
