"""Isolated Yi-1.5-9B Base NF4 runner for island_material_space.

Strictly separates two real-9B columns (never sharing DB, SNN, memory, or KV):
1) `positive_instructed`: 4 independent format-reachability probes with minimal neutral
   RFC-7396 format header (NO goal, NO option, NO object choice, NO standard answer).
   Tests ONLY whether Yi-1.5-9B Base can emit syntactically valid RFC-7396 deltas.
2) `open_9b`: brand-new continuous individual SQLite world (ZERO instructions, examples,
   options, old text, KV, or receipts), max 12 perception windows, max 12 optional calls
   (max_new_tokens=96). World physical occlusion advances every tick regardless of action.
   If a genuine valid self-initiated mutation occurs, forks the exact pre-consequence cut
   point into 3 short isolated counterfactual branches (`real_consequence`,
   `cost_only_revoked`, `same_cost_unrelated`).

Reuses published modules read-only (ZERO edits to prior code).
Explicitly marked is_formal=False everywhere.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ST_ROOT = R14_ROOT / "island_scene_trace"
TT_ROOT = R14_ROOT / "island_trace_transfer"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(ST_ROOT), str(TT_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from perception import render_open_perception, render_positive_reachability_prompt  # type: ignore
from run_scene_trace import YiBaseBackend, _append_jsonl, _utc_now, _write_json  # type: ignore
from run_trace_transfer import generate_from_novel_prefix_hooked  # type: ignore
from scene_memory import (  # type: ignore
    CenteredDeltaState,
    CenteredEpisodeAccumulator,
    DEFAULT_ACTIVITY_MAX_NORM,
    DEFAULT_DELTA_ETA,
    DEFAULT_MEAN_LR,
    DEFAULT_STEP_DECAY,
    PlasticSNN,
    evolve_silent_steps,
    make_shared_context,
    project_hidden,
    read_centered_delta,
    write_centered_delta,
)
from world import (  # type: ignore
    CREATE_COST,
    DEFAULT_INITIAL_CALL_BUDGET,
    DEFAULT_INITIAL_MATERIAL,
    GRID_SIZE,
    MaterialWorldStore,
    split_visible_occluded,
    validate_and_plan_patch,
)

MAX_WINDOWS = 12
MAX_NEW_TOKENS = 96
SILENCE_WAIT_STEPS = 16
COUNTERFACTUAL_WINDOWS = 4

SEED_POSITIVE_BASE = 91000
SEED_OPEN_DECODE_BASE = 92000
SEED_OPEN_NOISE_BASE = 93000
SEED_CF_DECODE_BASE = 94000
SEED_CF_NOISE_BASE = 95000


def _snn_from_arrays(cfg: Any, seed: int, arrays: dict[str, np.ndarray]) -> PlasticSNN:
    snn = PlasticSNN(cfg, seed)
    for k in ("w_rec", "input_weights", "v_mem", "refractory", "last_spikes", "pre_trace", "post_trace", "r_trace"):
        setattr(snn, k, arrays[k].copy())
    return snn


def _assoc_to_arrays(st: CenteredDeltaState) -> dict[str, np.ndarray]:
    return {
        "m_mat": st.m_mat.astype(np.float64),
        "h_mu": st.h_mu.astype(np.float64),
        "nbar": np.array([st.nbar], dtype=np.float64),
        "episodes_written": np.array([st.episodes_written], dtype=np.int64),
    }


def _assoc_from_arrays(arrays: dict[str, np.ndarray]) -> CenteredDeltaState:
    return CenteredDeltaState(
        m_mat=arrays["m_mat"].astype(np.float64, copy=True),
        h_mu=arrays["h_mu"].astype(np.float64, copy=True),
        nbar=float(arrays["nbar"][0]),
        episodes_written=int(arrays["episodes_written"][0]),
    )


def run_positive_instructed_column(
    backend: YiBaseBackend,
    proto: Any,
    out_dir: Path,
) -> dict[str, Any]:
    """Column 2: 4 isolated format-reachability probes (explicitly instructed, NO goal/option)."""
    pos_dir = out_dir / "positive_instructed"
    pos_dir.mkdir(parents=True, exist_ok=True)
    log_path = pos_dir / "positive_probes.jsonl"
    results = []
    # 4 distinct neutral world states (no shared state with open_9b!)
    probe_states = [
        (0, 1, 16, {"s1": {"x": 1, "y": 1, "shape": "block", "material": "stone"}, "s2": {"x": 4, "y": 2, "shape": "rod", "material": "wood"}}),
        (2, 1, 16, {"s1": {"x": 1, "y": 1, "shape": "block", "material": "stone"}, "s2": {"x": 4, "y": 2, "shape": "rod", "material": "wood"}}),
        (3, 2, 14, {"p1": {"x": 0, "y": 4, "shape": "disc", "material": "clay"}}),
        (5, 1, 16, {}),
    ]
    for i, (tick, ver, mat, objs) in enumerate(probe_states):
        vis, _occ = split_visible_occluded(objs, tick)
        prompt = render_positive_reachability_prompt(tick=tick, world_version=ver, material_remaining=mat, visible_objects=vis)
        gen = generate_from_novel_prefix_hooked(
            backend,
            prompt,
            max_new_tokens=MAX_NEW_TOKENS,
            decode_seed=SEED_POSITIVE_BASE + i,
            temperature=float(proto.generation.temperature),
            top_p=float(proto.generation.top_p),
            repetition_penalty=float(proto.generation.repetition_penalty),
            v_read=None,
            nbar=0.0,
        )
        plan = validate_and_plan_patch(
            gen["output_text"],
            finish_reason=gen["finish_reason"],
            current_objects=objs,
            current_version=ver,
            material_remaining=mat,
        )
        rec = {
            "column": "positive_instructed_reachability_only",
            "probe_index": i,
            "prompt_text": prompt,
            "tick": tick,
            "base_version": ver,
            "material_before": mat,
            "raw_output_text": gen["output_text"],
            "input_token_ids": gen["input_token_ids"],
            "output_token_ids": gen["output_token_ids"],
            "finish_reason": gen["finish_reason"],
            "decode_seed": gen["decode_seed"],
            "validator_accepted": plan["accepted"],
            "validator_status": plan["status"],
            "validator_reason": plan["reason"],
            "material_cost": plan["cost"],
            "ops": plan["ops"],
            "hook": gen["hook"],
        }
        results.append(rec)
        _append_jsonl(log_path, rec)
        print(f"[pos] probe={i} acc={plan['accepted']} status={plan['status']} reason={plan['reason']} txt={repr(gen['output_text'][:90])}", flush=True)

    summary = {
        "column": "positive_instructed_reachability_only",
        "is_formal": False,
        "total_probes": len(results),
        "accepted_count": sum(1 for r in results if r["validator_accepted"]),
        "noop_count": sum(1 for r in results if r["validator_status"] == "called_noop_patch"),
        "rejected_count": sum(1 for r in results if r["validator_status"] == "called_rejected_patch"),
        "prose_only_count": sum(1 for r in results if r["validator_status"] == "called_private_prose_only"),
        "empty_count": sum(1 for r in results if r["validator_status"] in ("called_empty", "called_direct_end")),
    }
    _write_json(pos_dir / "positive_summary.json", summary)
    return summary


def _step_open_world_once(
    store: MaterialWorldStore,
    backend: YiBaseBackend,
    proto: Any,
    maps: Any,
    *,
    decode_seed_base: int,
    noise_seed_base: int,
    override_patch: str | None = None,
    origin_tag: str = "open_9b_patch",
) -> dict[str, Any]:
    """Advance ONE perception window of an open continuous individual (zero instructions!)."""
    st = store.load_state()
    tick_b = st["tick"]
    ver_b = st["world_version"]
    mat_b = st["material_remaining"]
    cb_b = st["call_budget_remaining"]
    world_b = st["objects"]

    snn = _snn_from_arrays(proto.snn, proto.seeds.snn_init, st["snn_arrays"])
    assoc = _assoc_from_arrays(st["assoc_arrays"])
    vis_b, occ_b = split_visible_occluded(world_b, tick_b)
    perc_text = render_open_perception(
        tick=tick_b, world_version=ver_b, material_remaining=mat_b, visible_objects=vis_b
    )

    # 1) Perceive current objective site observation ONCE (no template/instruction/KV/old text).
    acc_p = CenteredEpisodeAccumulator(snn.cfg.n_neurons, backend.hidden_size)
    perc_spikes = 0

    def _on_tok(h: np.ndarray, _pos: int) -> None:
        nonlocal perc_spikes
        u = project_hidden(h, maps)
        rr = snn.step(u=u, noise=None, plastic=True)
        perc_spikes += int(rr.spike_count)
        acc_p.add(h, snn, rr.spike_count)

    perc_res = backend.perceive_text(perc_text, on_token_hidden=_on_tok, max_tokens=256)
    a_p_raw, hbar_p = acc_p.finalize_raw()
    assoc, wm_p = write_centered_delta(assoc, a_p_raw, hbar_p)

    # 2) Check natural SNN trigger (perception spike OR up to 16 silent noisy steps).
    triggered = perc_spikes >= int(proto.snn.event_min_spikes)
    trig_source = "snn_perception_spike" if triggered else "no_spike_silent"
    wait_steps = 0
    if not triggered:
        nrng = np.random.Generator(np.random.PCG64(int(noise_seed_base) + tick_b))
        ev = evolve_silent_steps(
            snn, assoc, SILENCE_WAIT_STEPS, noise_rng=nrng, noise_sigma=float(proto.snn.noise_sigma), stop_on_spike=True
        )
        wait_steps = int(ev["steps_run"])
        if ev["event"]:
            triggered = True
            trig_source = f"snn_silence_spike_step_{wait_steps}"

    tick_a = tick_b + 1
    if not triggered or cb_b <= 0:
        status = "no_spike_no_call" if not triggered else "call_blocked_budget"
        reason = "snn_did_not_fire" if not triggered else "call_budget_exhausted"
        store.commit_tick_step(
            tick_before=tick_b, tick_after=tick_a, version_before=ver_b, version_after=ver_b,
            status=status, reason=reason, trigger_source=trig_source, perception_text=perc_text,
            visible_objs=vis_b, occluded_objs=occ_b, world_before=world_b, world_after=world_b,
            raw_output_text=None, input_token_ids=perc_res["token_ids"], output_token_ids=[], finish_reason="not_called",
            material_before=mat_b, material_after=mat_b, material_spent=0,
            call_budget_before=cb_b, call_budget_after=cb_b, ops=[],
            meta_extra={"perc_spikes": perc_spikes, "wait_steps": wait_steps, "assoc_wrote": wm_p["wrote"], "m_fro": float(np.linalg.norm(assoc.m_mat))},
            snn_arrays=snn.state_arrays(), assoc_arrays=_assoc_to_arrays(assoc), rng_state=st["rng_state"],
            clear_in_flight=False, halt=st["failure_halted"], origin_tag=origin_tag,
        )
        return {"tick": tick_b, "status": status, "reason": reason, "material_spent": 0, "accepted": False, "ops": []}

    # 3) Atomic pre-deduct BEFORE invoking 9B!
    next_seq = st["next_decode_seq"] + 1
    cb_pre, cb_post = store.pre_deduct_call(tick_at=tick_b, next_decode_seq=next_seq)
    v_read, s_vec = read_centered_delta(assoc.m_mat, snn)

    try:
        if override_patch is not None:
            raw_out = override_patch
            out_toks: list[int] = []
            in_toks = perc_res["token_ids"]
            fin = "stop"
            hook_info = {"mod_hook_calls": 0, "dtype": "override", "alpha": 0.0, "effective_delta_norm": 0.0, "changed_values": 0}
            dseed = -1
        else:
            dseed = int(decode_seed_base) + int(st["next_decode_seq"])
            gen = generate_from_novel_prefix_hooked(
                backend,
                perc_text,
                max_new_tokens=MAX_NEW_TOKENS,
                decode_seed=dseed,
                temperature=float(proto.generation.temperature),
                top_p=float(proto.generation.top_p),
                repetition_penalty=float(proto.generation.repetition_penalty),
                v_read=v_read,
                nbar=assoc.nbar,
            )
            raw_out = gen["output_text"]
            out_toks = gen["output_token_ids"]
            in_toks = gen["input_token_ids"]
            fin = gen["finish_reason"]
            hook_info = gen["hook"]
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        store.commit_tick_step(
            tick_before=tick_b, tick_after=tick_a, version_before=ver_b, version_after=ver_b,
            status="called_failed", reason=err_msg, trigger_source=trig_source, perception_text=perc_text,
            visible_objs=vis_b, occluded_objs=occ_b, world_before=world_b, world_after=world_b,
            raw_output_text=None, input_token_ids=perc_res["token_ids"], output_token_ids=[], finish_reason="error",
            material_before=mat_b, material_after=mat_b, material_spent=0,
            call_budget_before=cb_pre, call_budget_after=cb_post, ops=[],
            meta_extra={"error": err_msg}, snn_arrays=snn.state_arrays(), assoc_arrays=_assoc_to_arrays(assoc),
            rng_state=st["rng_state"], clear_in_flight=True, halt=True, origin_tag=origin_tag,
        )
        return {"tick": tick_b, "status": "called_failed", "reason": err_msg, "material_spent": 0, "accepted": False, "ops": []}

    plan = validate_and_plan_patch(
        raw_out,
        finish_reason=fin,
        current_objects=world_b,
        current_version=ver_b,
        material_remaining=mat_b,
    )
    ver_a = ver_b + 1 if plan["accepted"] else ver_b
    mat_a = mat_b - plan["cost"]
    final_status = "called_direct_end" if (not out_toks and override_patch is None and fin == "stop") else plan["status"]

    # Feed generated text back into SNN & M? Notice NO old text is stored/replayed; only non-text
    # layer-18 latent trace enters SNN/M if non-empty, matching the continuous loop rule.
    if override_patch is None and raw_out:
        _tids, g_hseq = [], []

        def _on_gh(h: np.ndarray, _pos: int) -> None:
            g_hseq.append(h.copy())

        backend.perceive_text(raw_out, on_token_hidden=_on_gh, max_tokens=MAX_NEW_TOKENS)
        acc_g = CenteredEpisodeAccumulator(snn.cfg.n_neurons, backend.hidden_size)
        for h in g_hseq:
            u = project_hidden(h, maps)
            rr = snn.step(u=u, noise=None, plastic=True)
            acc_g.add(h, snn, rr.spike_count)
        ag_raw, hbar_g = acc_g.finalize_raw()
        assoc, _wmg = write_centered_delta(assoc, ag_raw, hbar_g)

    store.commit_tick_step(
        tick_before=tick_b, tick_after=tick_a, version_before=ver_b, version_after=ver_a,
        status=final_status, reason=plan["reason"], trigger_source=trig_source, perception_text=perc_text,
        visible_objs=vis_b, occluded_objs=occ_b, world_before=world_b, world_after=plan["next_objects"],
        raw_output_text=raw_out, input_token_ids=in_toks, output_token_ids=out_toks, finish_reason=fin,
        material_before=mat_b, material_after=mat_a, material_spent=plan["cost"],
        call_budget_before=cb_pre, call_budget_after=cb_post, ops=plan["ops"],
        meta_extra={
            "decode_seed": dseed, "perc_spikes": perc_spikes, "wait_steps": wait_steps,
            "s_l2": float(np.linalg.norm(s_vec)), "m_fro": float(np.linalg.norm(assoc.m_mat)),
            "hook": hook_info, "public_speech_channel": False,
        },
        snn_arrays=snn.state_arrays(), assoc_arrays=_assoc_to_arrays(assoc),
        rng_state=st["rng_state"], clear_in_flight=True, halt=False, origin_tag=origin_tag,
    )
    return {
        "tick": tick_b,
        "status": final_status,
        "reason": plan["reason"],
        "trigger_source": trig_source,
        "raw_output_text": raw_out,
        "material_spent": plan["cost"],
        "material_after": mat_a,
        "call_budget_after": cb_post,
        "accepted": plan["accepted"],
        "changed_keys": plan["changed_keys"],
        "ops": plan["ops"],
        "hook": hook_info,
    }


def _find_free_coord(objs: dict[str, dict[str, Any]], avoid_keys: set[str]) -> tuple[int, int]:
    occupied = {(int(v["x"]), int(v["y"])) for v in objs.values()}
    avoid_pos = {(int(objs[k]["x"]), int(objs[k]["y"])) for k in avoid_keys if k in objs}
    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            if (x, y) not in occupied and (x, y) not in avoid_pos:
                return x, y
    raise RuntimeError("no free coordinate for unrelated counterfactual")


def run_counterfactual_triplet(
    cut_db_path: Path,
    mut_info: dict[str, Any],
    backend: YiBaseBackend,
    proto: Any,
    maps: Any,
    cf_root: Path,
) -> dict[str, Any]:
    """Fork exact pre-consequence snapshot into 3 short isolated counterfactual branches."""
    cf_root.mkdir(parents=True, exist_ok=True)
    cost = int(mut_info["material_spent"])
    changed = set(mut_info["changed_keys"])
    summary: dict[str, Any] = {"cut_tick": mut_info["tick"], "cost_matched": cost, "branches": {}}

    for branch in ("real_consequence", "cost_only_revoked", "same_cost_unrelated"):
        bdir = cf_root / branch
        bdir.mkdir(parents=True, exist_ok=True)
        dst_db = bdir / "world.sqlite3"
        src = MaterialWorldStore(cut_db_path.parent)
        src.db_path = cut_db_path
        src.open_db()
        try:
            src.backup_to(dst_db)
        finally:
            if src.conn:
                src.conn.close()

        st_b = MaterialWorldStore(bdir)
        st_b.acquire_lock()
        st_b.open_db()
        try:
            cur = st_b.load_state()
            tb, vb, mb, cb = cur["tick"], cur["world_version"], cur["material_remaining"], cur["call_budget_remaining"]
            wb = cur["objects"]
            vis_b, occ_b = split_visible_occluded(wb, tb)
            perc0 = render_open_perception(tick=tb, world_version=vb, material_remaining=mb, visible_objects=vis_b)

            if branch == "real_consequence":
                wa = copy.deepcopy(wb)
                for op in mut_info["ops"]:
                    if op["op"] == "delete":
                        wa.pop(op["key"], None)
                    elif op["op"] in ("create", "modify"):
                        wa[op["key"]] = copy.deepcopy(op["after"])
                va = vb + 1
            elif branch == "cost_only_revoked":
                wa = copy.deepcopy(wb)
                va = vb + 1
            else:
                wa = copy.deepcopy(wb)
                if cost >= CREATE_COST:
                    fx, fy = _find_free_coord(wb, changed)
                    wa["cf_neu"] = {"x": fx, "y": fy, "shape": "sheet", "material": "cloth"}
                elif wb:
                    alt_k = sorted(k for k in wb.keys() if k not in changed)[0] if any(k not in changed for k in wb) else sorted(wb.keys())[0]
                    wa[alt_k] = {**wa[alt_k], "material": "iron" if wa[alt_k]["material"] != "iron" else "clay"}
                va = vb + 1

            st_b.commit_tick_step(
                tick_before=tb, tick_after=tb + 1, version_before=vb, version_after=va,
                status=f"cf_seed_{branch}", reason="counterfactual_cut_apply", trigger_source="counterfactual_fork",
                perception_text=perc0, visible_objs=vis_b, occluded_objs=occ_b,
                world_before=wb, world_after=wa, raw_output_text=mut_info.get("raw_output_text"),
                input_token_ids=[], output_token_ids=[], finish_reason="counterfactual",
                material_before=mb, material_after=mb - cost, material_spent=cost,
                call_budget_before=cb, call_budget_after=cb, ops=mut_info["ops"] if branch == "real_consequence" else [],
                meta_extra={"cf_branch": branch}, snn_arrays=cur["snn_arrays"], assoc_arrays=cur["assoc_arrays"],
                rng_state=cur["rng_state"], origin_tag=f"cf_{branch}",
            )
            step_rows = []
            for _ in range(COUNTERFACTUAL_WINDOWS):
                step_rows.append(
                    _step_open_world_once(
                        st_b, backend, proto, maps,
                        decode_seed_base=SEED_CF_DECODE_BASE, noise_seed_base=SEED_CF_NOISE_BASE,
                        origin_tag=f"cf_{branch}",
                    )
                )
            summary["branches"][branch] = step_rows
        finally:
            st_b.close()
    return summary


def run_open_9b_column(
    backend: YiBaseBackend,
    proto: Any,
    maps: Any,
    out_dir: Path,
    *,
    max_windows: int = MAX_WINDOWS,
) -> dict[str, Any]:
    """Column 3: brand-new continuous open 9B individual (ZERO instructions/options/receipts)."""
    open_dir = out_dir / "open_9b"
    open_dir.mkdir(parents=True, exist_ok=True)
    snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
    assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
    rng0 = np.random.Generator(np.random.PCG64(SEED_OPEN_NOISE_BASE))

    store = MaterialWorldStore(open_dir)
    store.init_new(
        run_id=f"open_material_yi9b_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}",
        backend_kind="dev_yi15_9b_base_nf4_non_formal",
        is_formal=False,
        identity=backend.identity_info,
        config={"max_windows": max_windows, "max_new_tokens": MAX_NEW_TOKENS, "silence_wait_steps": SILENCE_WAIT_STEPS},
        initial_material=DEFAULT_INITIAL_MATERIAL,
        initial_call_budget=DEFAULT_INITIAL_CALL_BUDGET,
        snn_arrays=snn0.state_arrays(),
        assoc_arrays=_assoc_to_arrays(assoc0),
        rng_state=rng0.bit_generator.state,
    )
    rows: list[dict[str, Any]] = []
    first_mut_info: dict[str, Any] | None = None
    first_mut_cut_db: Path | None = None
    try:
        store.backup_to(open_dir / "snap_tick0.sqlite3")
        for w in range(max_windows):
            pre_snap_path = open_dir / f"_pre_tick_{w}.sqlite3"
            if first_mut_info is None:
                store.backup_to(pre_snap_path)
            r = _step_open_world_once(
                store, backend, proto, maps,
                decode_seed_base=SEED_OPEN_DECODE_BASE, noise_seed_base=SEED_OPEN_NOISE_BASE,
            )
            rows.append(r)
            print(f"[open] tick={r['tick']} status={r['status']} reason={r['reason']} mat_spent={r['material_spent']} trig={r.get('trigger_source')} txt={repr((r.get('raw_output_text') or '')[:80])}", flush=True)
            if r["accepted"] and first_mut_info is None:
                first_mut_info = r
                first_mut_cut_db = open_dir / f"cut_before_first_mut_tick{r['tick']}.sqlite3"
                pre_snap_path.replace(first_mut_cut_db)
            elif pre_snap_path.exists():
                pre_snap_path.unlink()
            if w == 5:
                store.backup_to(open_dir / "snap_tick6.sqlite3")
            if r["status"] == "called_failed":
                break
        final_state = store.load_state()
    finally:
        store.close()

    cf_summary = None
    if first_mut_info is not None and first_mut_cut_db is not None and first_mut_cut_db.is_file():
        print(f"[open] First self-initiated valid mutation at tick={first_mut_info['tick']}; running 3 counterfactuals ...", flush=True)
        cf_summary = run_counterfactual_triplet(first_mut_cut_db, first_mut_info, backend, proto, maps, open_dir / "counterfactuals")

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    summary = {
        "column": "open_9b_continuous",
        "is_formal": False,
        "public_speech_channel": False,
        "public_speech_note": "这一版没有公开表达机会",
        "windows_run": len(rows),
        "status_counts": counts,
        "total_material_spent": sum(int(r["material_spent"]) for r in rows),
        "material_remaining_end": final_state["material_remaining"],
        "call_budget_remaining_end": final_state["call_budget_remaining"],
        "world_version_end": final_state["world_version"],
        "objects_end": final_state["objects"],
        "first_valid_mutation": first_mut_info,
        "counterfactuals": cf_summary,
        "window_rows": rows,
    }
    _write_json(open_dir / "open_summary.json", summary)
    return summary


def run_9b_batch(
    model_dir: Path,
    out_dir: Path,
    *,
    device: str = "cuda:0",
    max_windows: int = MAX_WINDOWS,
    skip_positive: bool = False,
) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty out-dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    backend = YiBaseBackend(model_dir, out_dir, device=device, layer_index=18)
    proto, maps = make_shared_context(backend.hidden_size)
    _write_json(out_dir / "run_manifest.json", {
        "created_utc": _utc_now(),
        "is_formal": False,
        "batch_kind": "material_space_slice_open_only_recovery" if skip_positive else "material_space_slice_positive_and_open",
        "identity": backend.identity_info,
        "protocol_id": proto.protocol_id,
        "protocol_sha256": proto.config_sha256,
        "shared_maps_sha256": maps.digest,
        "public_speech_channel": False,
        "public_speech_note": "这一版没有公开表达机会",
        "params": {
            "max_windows": max_windows,
            "max_new_tokens": MAX_NEW_TOKENS,
            "silence_wait_steps": SILENCE_WAIT_STEPS,
            "initial_material": DEFAULT_INITIAL_MATERIAL,
            "initial_call_budget": DEFAULT_INITIAL_CALL_BUDGET,
            "step_decay": DEFAULT_STEP_DECAY,
            "delta_eta": DEFAULT_DELTA_ETA,
            "mean_lr": DEFAULT_MEAN_LR,
            "activity_max_norm": DEFAULT_ACTIVITY_MAX_NORM,
        },
    })
    pos_sum = None if skip_positive else run_positive_instructed_column(backend, proto, out_dir)
    open_sum = run_open_9b_column(backend, proto, maps, out_dir, max_windows=max_windows)
    final_sum = {
        "finished_utc": _utc_now(),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "is_formal": False,
        "positive_instructed": pos_sum,
        "open_9b": open_sum,
    }
    _write_json(out_dir / "material_space_summary.json", final_sum)
    print(f"[DONE] ALL_WRITES_DONE total_elapsed_sec={final_sum['total_elapsed_sec']} out_dir={out_dir}", flush=True)
    return final_sum
