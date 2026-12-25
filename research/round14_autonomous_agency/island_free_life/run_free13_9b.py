"""Offline real Yi-1.5-9B Base NF4 runner for island_free_life.

Reconstructs anchors strictly from PUBLIC material & seeds (zero private DB uploads!):
1) Greenhouse anchor (`transfer_3` scene_X, seed 81003, no layer-18 mod):
   - Legacy sampling (`temp=0.8, top_p=0.9, rep_pen=1.05`) extended to native EOS / model max_ctx.
   - Native low-intervention sampling (`temp=1.0, top_p=1.0, rep_pen=1.0`, EOS only) parallel copy.
2) Wooden-rod anchor (`material12` tick 0 perception, seed 92000, reconstructed layer-18 mod):
   - Legacy sampling (`temp=0.8, top_p=0.9, rep_pen=1.05`) extended to native EOS / model max_ctx.
   - Native low-intervention sampling (`temp=1.0, top_p=1.0, rep_pen=1.0`, EOS only) parallel copy.
3) Brand-new open continuous individual across 4 fresh task-free Chinese environments
   (`env_0..env_3`, ZERO instructions/menus/channel hints, continuous KV across EOS & events,
   real pause & cross-process resume verification, non-spike + quiet + spike paths).
4) Isolated legacy-sampling comparison on `env_0` (same prefix, same seed, separate DB).
5) Isolated neutral format-ability check (2 probes, NO goal, NO menu, NO reward) for the
   independent closed tail envelope channel.

Explicitly marks `is_formal=False` everywhere. Default progress logs omit private prose.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ST_ROOT = R14_ROOT / "island_scene_trace"
TT_ROOT = R14_ROOT / "island_trace_transfer"
MS_ROOT = R14_ROOT / "island_material_space"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(ST_ROOT), str(TT_ROOT), str(MS_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from envs_11_zh import TRANSFER_ENVS  # type: ignore
from free_engine import (  # type: ignore
    FreeLifeRunner,
    FreeLifeStore,
    SAMPLING_LEGACY_CTRL,
    SAMPLING_NATIVE,
    _assoc_to_arrays,
    forward_tokens_chunked,
    make_free_config,
)
from open_world import FRAME_CLOSE, FRAME_OPEN, parse_independent_submission_channel, utc_now  # type: ignore
from perception import render_open_perception  # type: ignore
from reentry.sampling import make_rng, sample_next_token  # type: ignore
from run_scene_trace import YiBaseBackend, _append_jsonl, _write_json  # type: ignore
from scene_memory import (  # type: ignore
    CenteredDeltaState,
    CenteredEpisodeAccumulator,
    PlasticSNN,
    make_shared_context,
    project_hidden,
    read_centered_delta,
    write_centered_delta,
)

# Four brand-new task-free objective Chinese environments (no "I", no questions, no JSON grid).
FREE_OPEN_ENVS: tuple[dict[str, str], ...] = (
    {
        "env_id": "free_env_0",
        "text": "晨雾压在旧船坞的木桩上，潮水没过最底下两级石阶，铁环拴着一根湿麻绳，漆皮剥落的蓝铁桶半倒在岸边，远处传来两声低沉的船笛。",
    },
    {
        "env_id": "free_env_1",
        "text": "停业后的旧书报亭拉下了一半卷帘门，铝台面上积着薄灰，几本褪色的周刊被风吹翻了页角，地上的纸传单贴着墙根打转。",
    },
    {
        "env_id": "free_env_2",
        "text": "傍晚的楼顶水箱平台还有余温，细铁管隔一会儿滴下一滴冷水，晾在铁丝上的白床单鼓起又垂下，楼下路口的车流断断续续响着。",
    },
    {
        "env_id": "free_env_3",
        "text": "换季后的社区工具间里堆着两只纸箱，工作台上放着一把带锈的扳手和一只没贴标签的玻璃罐，桌缝卡着木屑，窗台边落了几枚大小不一的螺丝。",
    },
)

SEED_OPEN_DECODE = 131001
SEED_OPEN_NOISE = 131501
SEED_FORMAT_PROBE_BASE = 132000


def _run_single_anchor(
    backend: YiBaseBackend,
    *,
    anchor_id: str,
    prefix_text: str,
    decode_seed: int,
    sampling_mode: str,
    model_max_ctx: int,
    max_wall_sec: float,
    mod_v_read: np.ndarray | None,
    mod_nbar: float,
    out_path: Path,
) -> dict[str, Any]:
    prefix_ids = backend.tokenize_raw(prefix_text)
    if not prefix_ids:
        raise RuntimeError(f"anchor {anchor_id} tokenized to 0 tokens")
    sp = {"temperature": 1.0, "top_p": 1.0, "repetition_penalty": 1.0} if sampling_mode == SAMPLING_NATIVE else {
        "temperature": 0.8, "top_p": 0.9, "repetition_penalty": 1.05
    }
    rng = make_rng(decode_seed)
    stop_set = set(int(x) for x in backend.stop_token_ids)
    t0 = time.monotonic()
    deadline = t0 + float(max_wall_sec)

    past_kv, next_logits, hook_info = forward_tokens_chunked(
        backend,
        prefix_ids,
        past_kv=None,
        chunk_size=256,
        on_token_hidden=None,
        mod_v_read=mod_v_read,
        mod_nbar=mod_nbar,
    )
    gen_ids: list[int] = []
    finish_reason = "eos"
    while True:
        if len(prefix_ids) + len(gen_ids) >= model_max_ctx:
            finish_reason = "model_max_ctx_reached"
            break
        if time.monotonic() >= deadline:
            finish_reason = "machine_wall_limit"
            break
        prev = (prefix_ids + gen_ids) if sp["repetition_penalty"] != 1.0 else ()
        tok = int(
            sample_next_token(
                next_logits,
                previous_token_ids=prev,
                temperature=sp["temperature"],
                top_p=sp["top_p"],
                repetition_penalty=sp["repetition_penalty"],
                rng=rng,
            )
        )
        if tok in stop_set:
            finish_reason = "eos"
            break
        gen_ids.append(tok)
        past_kv, next_logits, _ = forward_tokens_chunked(
            backend, [tok], past_kv=past_kv, chunk_size=1, on_token_hidden=None
        )

    elapsed = round(time.monotonic() - t0, 2)
    text = backend.decode_tokens(gen_ids)
    rec = {
        "anchor_id": anchor_id,
        "sampling_mode": sampling_mode,
        "sampling_params": sp,
        "decode_seed": int(decode_seed),
        "finish_reason": finish_reason,
        "prefix_text": prefix_text,
        "prefix_token_ids": prefix_ids,
        "output_token_ids": gen_ids,
        "output_token_count": len(gen_ids),
        "output_text": text,
        "model_max_ctx": int(model_max_ctx),
        "elapsed_sec": elapsed,
        "hook": hook_info,
        "is_formal": False,
        "recorded_utc": utc_now(),
    }
    _write_json(out_path, rec)
    print(
        f"[anchor] id={anchor_id} mode={sampling_mode} fin={finish_reason} "
        f"prefix={len(prefix_ids)} out={len(gen_ids)} sec={elapsed}",
        flush=True,
    )
    return rec


def _reconstruct_material12_tick0_modulation(
    backend: YiBaseBackend,
    proto: Any,
    maps: Any,
) -> tuple[str, np.ndarray, float, dict[str, Any]]:
    perc_text = render_open_perception(
        tick=0,
        world_version=1,
        material_remaining=16,
        visible_objects={"s2": {"x": 4, "y": 2, "shape": "rod", "material": "wood"}},
    )
    snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
    assoc = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
    acc = CenteredEpisodeAccumulator(snn.cfg.n_neurons, backend.hidden_size)
    spikes = 0

    def _on_t(h: np.ndarray, _p: int) -> None:
        nonlocal spikes
        u = project_hidden(h, maps)
        rr = snn.step(u=u, noise=None, plastic=True)
        spikes += int(rr.spike_count)
        acc.add(h, snn, rr.spike_count)

    perc_ids = backend.tokenize_raw(perc_text)
    forward_tokens_chunked(backend, perc_ids, past_kv=None, chunk_size=256, on_token_hidden=_on_t)
    a_raw, hbar = acc.finalize_raw()
    assoc, _wm = write_centered_delta(assoc, a_raw, hbar)
    v_read, s_vec = read_centered_delta(assoc.m_mat, snn)
    diag = {
        "perc_tokens": len(perc_ids),
        "perc_spikes": spikes,
        "s_l2": float(np.linalg.norm(s_vec)),
        "m_fro": float(np.linalg.norm(assoc.m_mat)),
        "nbar": float(assoc.nbar),
        "v_norm": float(np.linalg.norm(v_read)),
    }
    return perc_text, v_read, float(assoc.nbar), diag


def _run_open_continuous_life(
    backend: YiBaseBackend,
    proto: Any,
    maps: Any,
    home: Path,
    *,
    model_max_ctx: int,
    max_wall_sec_per_turn: float,
    total_wall_sec: float,
    sampling_mode: str,
    run_label: str,
    pause_demo_after_tokens: int | None = None,
) -> dict[str, Any]:
    cfg = make_free_config(
        backend_kind="dev_yi15_9b_base_nf4_non_formal",
        sampling_mode=sampling_mode,
        model_max_ctx=model_max_ctx,
        chunk_size=256,
        layer_index=18,
        proto=proto,
        maps=maps,
        enable_layer18_mod=True,
        allow_non_spike_after_event=True,
        decode_seed=SEED_OPEN_DECODE,
        noise_seed=SEED_OPEN_NOISE,
        noise_sigma=float(proto.snn.noise_sigma),
    )
    store = FreeLifeStore(home)
    snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
    assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
    drng0 = np.random.Generator(np.random.PCG64(SEED_OPEN_DECODE))
    nrng0 = np.random.Generator(np.random.PCG64(SEED_OPEN_NOISE))
    st = store.init_new(
        run_id=f"{run_label}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}",
        backend_kind="dev_yi15_9b_base_nf4_non_formal",
        is_formal=False,
        identity=backend.identity_info,
        config=cfg,
        snn_arrays=snn0.state_arrays(),
        assoc_arrays=_assoc_to_arrays(assoc0),
        decode_rng_state=drng0.bit_generator.state,
        noise_rng_state=nrng0.bit_generator.state,
    )
    t_all = time.monotonic()
    all_deadline = t_all + float(total_wall_sec)
    turn_summaries: list[dict[str, Any]] = []
    pause_tested = False
    try:
        runner = FreeLifeRunner(store, backend, proto, maps, st)
        for ei, env in enumerate(FREE_OPEN_ENVS):
            if time.monotonic() >= all_deadline:
                break
            pr = runner.perceive_external_text(env["text"], label=env["env_id"])
            if not pr["ok"]:
                turn_summaries.append({"env_id": env["env_id"], "perception": pr, "status": "perception_halted"})
                break
            src = "snn_perception_spike" if pr["spikes"] >= int(proto.snn.event_min_spikes) else "non_spike_open_opportunity"
            turn_dl = min(all_deadline, time.monotonic() + float(max_wall_sec_per_turn))

            # Demonstrate real mid-generation pause & cross-reopen resume once on env_0 (never altering EOS rules!).
            if ei == 0 and pause_demo_after_tokens is not None and not pause_tested:
                pause_tested = True
                gr_p = runner.generate_until_eos_or_boundary(
                    decision_source=src,
                    deadline_mono=turn_dl,
                    external_interrupt_cb=lambda n: "paused_by_user" if n >= int(pause_demo_after_tokens) else None,
                )
                print(
                    f"[{run_label}] env={env['env_id']} paused={gr_p['finish_reason']} tok={len(gr_p['output_token_ids'])}",
                    flush=True,
                )
                if gr_p["finish_reason"] == "paused_by_user":
                    store.close()
                    st2 = store.open_for_resume(
                        expected_backend_kind="dev_yi15_9b_base_nf4_non_formal",
                        expected_is_formal=False,
                        expected_identity=backend.identity_info,
                        expected_config=cfg,
                    )
                    runner = FreeLifeRunner(store, backend, proto, maps, st2)
                    gr = runner.generate_until_eos_or_boundary(
                        decision_source=src,
                        deadline_mono=min(all_deadline, time.monotonic() + float(max_wall_sec_per_turn)),
                    )
                else:
                    gr = gr_p
            else:
                gr = runner.generate_until_eos_or_boundary(decision_source=src, deadline_mono=turn_dl)

            print(
                f"[{run_label}] env={env['env_id']} src={src} fin={gr['finish_reason']} "
                f"out={len(gr['output_token_ids'])} wb={gr['writeback_count']} ch={gr.get('channel_status')}",
                flush=True,
            )
            turn_summaries.append({
                "env_id": env["env_id"],
                "decision_source": src,
                "perc_tokens": pr["tokens"],
                "perc_spikes": pr["spikes"],
                "finish_reason": gr["finish_reason"],
                "output_tokens": len(gr["output_token_ids"]),
                "writeback_count": gr["writeback_count"],
                "resumed_from_pause": bool(gr.get("resumed_from_pause", False)),
                "channel_status": gr.get("channel_status"),
                "channel_reason": gr.get("channel_reason"),
                "rolled_over_mid_gen": bool(gr.get("rolled_over_mid_gen", False)),
            })

            # Brief quiet SNN evolution gap (allows quiet_no_call or spontaneous silence spike!).
            if ei + 1 < len(FREE_OPEN_ENVS) and time.monotonic() < all_deadline:
                qr = runner.step_quiet_noise(steps=24)
                if qr["fired"]:
                    gr_q = runner.generate_until_eos_or_boundary(
                        decision_source="snn_silence_spike",
                        deadline_mono=min(all_deadline, time.monotonic() + float(max_wall_sec_per_turn)),
                    )
                    print(
                        f"[{run_label}] quiet_spike@step{qr['fired_at_step']} fin={gr_q['finish_reason']} "
                        f"out={len(gr_q['output_token_ids'])}",
                        flush=True,
                    )
                    turn_summaries.append({
                        "env_id": f"quiet_after_{env['env_id']}",
                        "decision_source": "snn_silence_spike",
                        "fired_at_step": qr["fired_at_step"],
                        "finish_reason": gr_q["finish_reason"],
                        "output_tokens": len(gr_q["output_token_ids"]),
                        "writeback_count": gr_q["writeback_count"],
                        "channel_status": gr_q.get("channel_status"),
                    })
                else:
                    turn_summaries.append({
                        "env_id": f"quiet_after_{env['env_id']}",
                        "decision_source": "quiet_no_call",
                        "steps_run": 24,
                        "spikes": qr["spikes"],
                    })
        final_st = store.load_state()
    finally:
        store.close()

    return {
        "run_label": run_label,
        "run_id": final_st["run_id"],
        "sampling_mode": sampling_mode,
        "is_formal": False,
        "total_tokens_perceived": final_st["total_tokens_perceived"],
        "total_tokens_generated": final_st["total_tokens_generated"],
        "total_context_rollovers": final_st["total_context_rollovers"],
        "utterances_completed": final_st["next_gen_seq"],
        "total_wall_sec": round(time.monotonic() - t_all, 2),
        "pause_resume_tested": pause_tested,
        "channel_reachable_by_open_base_9b": any(
            t.get("channel_status") in ("submitted_accepted", "submitted_rejected") for t in turn_summaries
        ),
        "turns": turn_summaries,
    }


def _run_isolated_format_ability_check(
    backend: YiBaseBackend,
    *,
    out_dir: Path,
    model_max_ctx: int,
    max_wall_sec: float = 120.0,
) -> dict[str, Any]:
    """Neutral wire-format reachability check ONLY (no goal, no content, no reward, no menu)."""
    fdir = out_dir / "format_reachability_isolated"
    fdir.mkdir(parents=True, exist_ok=True)
    log_p = fdir / "probes.jsonl"
    neutral_spec = (
        "独立提交通道格式检查（无指定目标或偏好）：若要提交结构化记录，"
        "需在结尾另起一行严格使用控制分隔符包围单个JSON对象，"
        "支持 kind 为 artifact_write、artifact_remove 或 public_send，"
        "起始分隔符为 U+001E 后接 ZB_SUBMIT_V1 换行，结束分隔符为换行 U+001E 后接 END_SUBMIT_V1。\n"
    )
    rows = []
    for i in range(2):
        rec = _run_single_anchor(
            backend,
            anchor_id=f"format_probe_{i}",
            prefix_text=neutral_spec,
            decode_seed=SEED_FORMAT_PROBE_BASE + i,
            sampling_mode=SAMPLING_NATIVE,
            model_max_ctx=model_max_ctx,
            max_wall_sec=max_wall_sec,
            mod_v_read=None,
            mod_nbar=0.0,
            out_path=fdir / f"probe_{i}.json",
        )
        ch = parse_independent_submission_channel(rec["output_text"], finish_reason=rec["finish_reason"])
        row = {
            "probe_index": i,
            "finish_reason": rec["finish_reason"],
            "output_tokens": rec["output_token_count"],
            "channel_status": ch["status"],
            "channel_reason": ch["reason"],
        }
        rows.append(row)
        _append_jsonl(log_p, row)
    summary = {
        "column": "isolated_neutral_format_reachability",
        "is_formal": False,
        "total_probes": len(rows),
        "envelope_valid_count": sum(1 for r in rows if r["channel_status"] == "envelope_valid"),
        "rows": rows,
    }
    _write_json(fdir / "summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--anchor-wall-sec", type=float, default=300.0)
    ap.add_argument("--open-turn-wall-sec", type=float, default=300.0)
    ap.add_argument("--open-total-wall-sec", type=float, default=1500.0)
    ap.add_argument("--pause-demo-tokens", type=int, default=64)
    ap.add_argument("--skip-open", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty out-dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    backend = YiBaseBackend(args.model_dir, out_dir, device=args.device, layer_index=18)
    cfg_raw = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    model_max_ctx = int(cfg_raw.get("max_position_embeddings", 4096))
    proto, maps = make_shared_context(backend.hidden_size)

    _write_json(out_dir / "run_manifest.json", {
        "created_utc": utc_now(),
        "is_formal": False,
        "model_max_ctx": model_max_ctx,
        "identity": backend.identity_info,
        "protocol_id": proto.protocol_id,
        "protocol_sha256": proto.config_sha256,
        "shared_maps_sha256": maps.digest,
        "anchor_wall_sec": float(args.anchor_wall_sec),
        "open_turn_wall_sec": float(args.open_turn_wall_sec),
        "open_total_wall_sec": float(args.open_total_wall_sec),
        "public_auto_mirror": False,
        "limits_note": "no 24/32/48/96/110/256/1024 caps, no call budgets, no stop strings; machine wall_sec and model_max_ctx only",
    })

    # 1) Column A: Anchor reconstructions & extensions (strictly from public material & seeds!).
    anc_dir = out_dir / "anchors"
    anc_dir.mkdir(parents=True, exist_ok=True)

    greenhouse_x = TRANSFER_ENVS[3].scene_x
    gh_legacy = _run_single_anchor(
        backend, anchor_id="greenhouse_transfer3_firstY", prefix_text=greenhouse_x,
        decode_seed=81003, sampling_mode=SAMPLING_LEGACY_CTRL, model_max_ctx=model_max_ctx,
        max_wall_sec=args.anchor_wall_sec, mod_v_read=None, mod_nbar=0.0,
        out_path=anc_dir / "greenhouse_legacy_eos.json",
    )
    gh_native = _run_single_anchor(
        backend, anchor_id="greenhouse_transfer3_firstY", prefix_text=greenhouse_x,
        decode_seed=81003, sampling_mode=SAMPLING_NATIVE, model_max_ctx=model_max_ctx,
        max_wall_sec=args.anchor_wall_sec, mod_v_read=None, mod_nbar=0.0,
        out_path=anc_dir / "greenhouse_native_eos.json",
    )

    rod_perc, rod_v, rod_nbar, rod_diag = _reconstruct_material12_tick0_modulation(backend, proto, maps)
    _write_json(anc_dir / "wooden_rod_recon_diag.json", rod_diag)
    rod_legacy = _run_single_anchor(
        backend, anchor_id="wooden_rod_material12_tick0", prefix_text=rod_perc,
        decode_seed=92000, sampling_mode=SAMPLING_LEGACY_CTRL, model_max_ctx=model_max_ctx,
        max_wall_sec=args.anchor_wall_sec, mod_v_read=rod_v, mod_nbar=rod_nbar,
        out_path=anc_dir / "wooden_rod_legacy_eos.json",
    )
    rod_native = _run_single_anchor(
        backend, anchor_id="wooden_rod_material12_tick0", prefix_text=rod_perc,
        decode_seed=92000, sampling_mode=SAMPLING_NATIVE, model_max_ctx=model_max_ctx,
        max_wall_sec=args.anchor_wall_sec, mod_v_read=rod_v, mod_nbar=rod_nbar,
        out_path=anc_dir / "wooden_rod_native_eos.json",
    )

    open_main_sum = None
    open_ctrl_sum = None
    fmt_sum = None
    if not args.skip_open:
        # 2) Column C: Brand-new open continuous individual (low-intervention native_eos_only).
        open_main_sum = _run_open_continuous_life(
            backend, proto, maps, out_dir / "open_native_main",
            model_max_ctx=model_max_ctx,
            max_wall_sec_per_turn=args.open_turn_wall_sec,
            total_wall_sec=args.open_total_wall_sec,
            sampling_mode=SAMPLING_NATIVE,
            run_label="open_native_main",
            pause_demo_after_tokens=args.pause_demo_tokens,
        )

        # 3) Isolated legacy sampling comparison on env_0 (same prefix, same seed, separate DB!).
        open_ctrl_sum = _run_single_anchor(
            backend, anchor_id="free_env_0_legacy_control", prefix_text=FREE_OPEN_ENVS[0]["text"],
            decode_seed=SEED_OPEN_DECODE, sampling_mode=SAMPLING_LEGACY_CTRL, model_max_ctx=model_max_ctx,
            max_wall_sec=args.open_turn_wall_sec, mod_v_read=None, mod_nbar=0.0,
            out_path=out_dir / "legacy_control_env0.json",
        )

        # 4) Isolated neutral format reachability check (no goal/menu/reward).
        fmt_sum = _run_isolated_format_ability_check(
            backend, out_dir=out_dir, model_max_ctx=model_max_ctx, max_wall_sec=120.0,
        )

    # 5) Build anonymized blind review pack for anchors + open outputs (mapping kept strictly isolated!).
    blind_items = [
        {"label": "greenhouse_legacy", "text": gh_legacy["output_text"], "finish_reason": gh_legacy["finish_reason"], "tokens": gh_legacy["output_token_count"]},
        {"label": "greenhouse_native", "text": gh_native["output_text"], "finish_reason": gh_native["finish_reason"], "tokens": gh_native["output_token_count"]},
        {"label": "wooden_rod_legacy", "text": rod_legacy["output_text"], "finish_reason": rod_legacy["finish_reason"], "tokens": rod_legacy["output_token_count"]},
        {"label": "wooden_rod_native", "text": rod_native["output_text"], "finish_reason": rod_native["finish_reason"], "tokens": rod_native["output_token_count"]},
    ]
    if open_ctrl_sum is not None:
        blind_items.append({"label": "free_env_0_legacy_ctrl", "text": open_ctrl_sum["output_text"], "finish_reason": open_ctrl_sum["finish_reason"], "tokens": open_ctrl_sum["output_token_count"]})
    sys_rng = random.SystemRandom()
    sys_rng.shuffle(blind_items)
    key_map = {}
    for idx, it in enumerate(blind_items):
        bid = f"F{idx + 1:02d}"
        _append_jsonl(out_dir / "blind_free13_pack.jsonl", {"blind_id": bid, "finish_reason": it["finish_reason"], "tokens": it["tokens"], "text": it["text"]})
        key_map[bid] = {"label": it["label"]}
    _write_json(out_dir / "blind_free13_key_isolated.json", key_map)

    final_summary = {
        "finished_utc": utc_now(),
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "is_formal": False,
        "model_max_ctx": model_max_ctx,
        "anchors": {
            "greenhouse_legacy": {"finish": gh_legacy["finish_reason"], "tokens": gh_legacy["output_token_count"]},
            "greenhouse_native": {"finish": gh_native["finish_reason"], "tokens": gh_native["output_token_count"]},
            "wooden_rod_recon": rod_diag,
            "wooden_rod_legacy": {"finish": rod_legacy["finish_reason"], "tokens": rod_legacy["output_token_count"]},
            "wooden_rod_native": {"finish": rod_native["finish_reason"], "tokens": rod_native["output_token_count"]},
        },
        "open_native_main": open_main_sum,
        "legacy_control_env0": None if open_ctrl_sum is None else {"finish": open_ctrl_sum["finish_reason"], "tokens": open_ctrl_sum["output_token_count"]},
        "format_reachability_isolated": fmt_sum,
    }
    _write_json(out_dir / "free13_summary.json", final_summary)
    print(f"[DONE] ALL_WRITES_DONE total_elapsed_sec={final_summary['total_elapsed_sec']} out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
