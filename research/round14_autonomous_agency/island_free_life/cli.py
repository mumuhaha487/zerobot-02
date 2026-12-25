"""Standalone pure-text control CLI for island_free_life (start/status/pause/stop/resume/inject-event/fixture)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ST_ROOT = R14_ROOT / "island_scene_trace"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(ST_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from free_engine import (  # type: ignore
    FreeLifeRunner,
    FreeLifeStore,
    SAMPLING_LEGACY_CTRL,
    SAMPLING_NATIVE,
    _assoc_to_arrays,
    make_free_config,
    read_free_status_readonly,
)
from open_world import (  # type: ignore
    apply_submission_atomic,
    ensure_open_world_schema,
    format_control_envelope,
    list_active_entries,
    list_public_inbox,
    parse_independent_submission_channel,
    render_open_world_snapshot,
    utc_now,
)
from scene_memory import CenteredDeltaState, PlasticSNN, make_shared_context  # type: ignore


def run_open_medium_fixture(home_dir: str | Path) -> dict[str, Any]:
    """Deterministic engineering fixture for open medium + independent submission channel (NOT model output)."""
    import sqlite3

    home = Path(home_dir).expanduser().resolve()
    home.mkdir(parents=True, exist_ok=True)
    db = home / "fixture_world.sqlite3"
    inbox_mirror = home / "fixture_public_inbox.jsonl"
    if db.exists():
        raise FileExistsError(f"夹具目录已存在，拒绝覆盖：{db}")
    con = sqlite3.connect(str(db), isolation_level=None)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        ensure_open_world_schema(con)
        checks: dict[str, bool] = {}

        # 1) Plain prose stays private_only.
        c_prose = parse_independent_submission_channel("今天木板有点潮湿，我想先看看。", finish_reason="eos")
        checks["plain_prose_private"] = (c_prose["status"] == "private_only" and c_prose["envelope"] is None)

        # 2) Reject code fence, inline quote, trailing prose/retraction, multiple frames, non-EOS truncation.
        env_good = format_control_envelope({"kind": "artifact_write", "entry_id": "潮汐草稿", "title": "旧码头", "content": "三行记录\n水面平静"})
        checks["reject_code_fence"] = (parse_independent_submission_channel(f"```text\n{env_good}\n```", finish_reason="eos")["status"] == "envelope_rejected")
        checks["reject_inline_quote"] = (parse_independent_submission_channel(f"比如我说：{env_good}", finish_reason="eos")["status"] == "envelope_rejected")
        checks["reject_trailing_retraction"] = (parse_independent_submission_channel(f"{env_good}\n算了撤回。", finish_reason="eos")["status"] == "envelope_rejected")
        checks["reject_multiple_frames"] = (parse_independent_submission_channel(f"{env_good}\n{env_good}", finish_reason="eos")["status"] == "envelope_rejected")
        checks["reject_truncated_non_eos"] = (parse_independent_submission_channel(env_good, finish_reason="machine_wall_limit")["status"] == "envelope_rejected")
        checks["reject_duplicate_key"] = (parse_independent_submission_channel('\x1eZB_SUBMIT_V1\n{"kind":"public_send","subject":"a","subject":"b","body":"x"}\n\x1eEND_SUBMIT_V1', finish_reason="eos")["status"] == "envelope_rejected")
        checks["reject_path_traversal_id"] = (not apply_submission_atomic(
            con, {"kind": "artifact_write", "entry_id": "../evil", "title": "x", "content": "y"},
            origin="fixture_test_write", idempotency_key="fix:bad_id",
        )["accepted"])

        # 3) Natural prose FIRST, then closed EOS-terminated envelope -> accepted!
        full_with_prose = f"先记下刚才的想法，颜色偏灰蓝。\n{env_good}"
        c_ok = parse_independent_submission_channel(full_with_prose, finish_reason="eos")
        checks["prose_then_frame_valid"] = (c_ok["status"] == "envelope_valid" and "灰蓝" in c_ok["private_text"])

        r_create = apply_submission_atomic(
            con, c_ok["envelope"], origin="fixture_test_write", idempotency_key="fix:create1",
            source_gen_seq=0, inbox_mirror_path=inbox_mirror,
        )
        checks["artifact_create_ok"] = (r_create["accepted"] and r_create["receipt"]["after_version"] == 1)

        # 4) Restart idempotency: same idempotency_key never applies twice!
        r_dup = apply_submission_atomic(
            con, c_ok["envelope"], origin="fixture_test_write", idempotency_key="fix:create1",
            source_gen_seq=0, inbox_mirror_path=inbox_mirror,
        )
        checks["idempotency_no_double_apply"] = (r_dup["duplicate"] is True and list_active_entries(con)[0]["version"] == 1)

        # 5) Revise with version guard + stale conflict rejected.
        r_stale = apply_submission_atomic(
            con, {"kind": "artifact_write", "entry_id": "潮汐草稿", "title": "旧码头", "content": "旧冲突", "expected_version": 9},
            origin="fixture_test_write", idempotency_key="fix:stale",
        )
        r_rev = apply_submission_atomic(
            con, {"kind": "artifact_write", "entry_id": "潮汐草稿", "title": "旧码头v2", "content": "改写后的段落", "expected_version": 1},
            origin="fixture_test_write", idempotency_key="fix:rev2",
        )
        snap = render_open_world_snapshot(list_active_entries(con))
        checks["revise_and_reperceive_ok"] = (not r_stale["accepted"] and r_rev["accepted"] and "改写后的段落" in snap)

        # 6) Explicit local inbox delivery (private prose NOT mirrored!).
        r_pub = apply_submission_atomic(
            con, {"kind": "public_send", "subject": "夹具测试信", "body": "仅投递本地隔离收件箱"},
            origin="fixture_test_write", idempotency_key="fix:pub1", inbox_mirror_path=inbox_mirror,
        )
        inbox = list_public_inbox(con)
        checks["public_inbox_isolated_ok"] = (
            r_pub["accepted"]
            and len(inbox) == 1
            and inbox[0]["origin"] == "fixture_test_write"
            and r_pub["receipt"]["external_sent"] is False
            and "灰蓝" not in inbox[0]["body"]
        )

        # 7) Remove (tombstone keeping revision history).
        r_rem = apply_submission_atomic(
            con, {"kind": "artifact_remove", "entry_id": "潮汐草稿", "expected_version": 2},
            origin="fixture_test_write", idempotency_key="fix:rem",
        )
        revs = int(con.execute("SELECT COUNT(*) FROM entry_revisions").fetchone()[0])
        checks["remove_keeps_revisions_ok"] = (r_rem["accepted"] and len(list_active_entries(con)) == 0 and revs == 3)
    finally:
        con.close()

    return {
        "column": "open_medium_engineering_fixture",
        "origin_tag": "fixture_test_write",
        "home_dir": str(home),
        "all_checks_ok": all(checks.values()),
        "checks": checks,
        "channel_reachable_by_open_base_9b": False,
        "note": "工程夹具仅证明开放媒介与独立尾帧接口可靠，不代表裸底座模型已打通自主发起。",
    }


def _write_flag(home: Path, name: str) -> Path:
    ctrl = home.expanduser().resolve() / "control"
    ctrl.mkdir(parents=True, exist_ok=True)
    p = ctrl / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(f"utc={utc_now()}\n", encoding="utf-8")
    tmp.replace(p)
    return p


def _drain_external_events(store: FreeLifeStore) -> list[dict[str, Any]]:
    if not store.inbox_events_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    done_dir = store.inbox_events_dir / "_consumed"
    for p in sorted(store.inbox_events_dir.glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        done_dir.mkdir(parents=True, exist_ok=True)
        p.replace(done_dir / p.name)
        if isinstance(obj, dict) and isinstance(obj.get("text"), str) and obj["text"].strip():
            out.append(obj)
    return out


def _run_loop(runner: FreeLifeRunner, store: FreeLifeStore, *, max_wall_sec: float, quiet_poll_sec: float = 0.5) -> dict[str, Any]:
    deadline = time.monotonic() + float(max_wall_sec)
    events_seen = 0
    gens_done = 0
    quiet_steps = 0
    exit_reason = "running"
    while True:
        if store.stop_flag.exists():
            exit_reason = "stopped_by_user"
            break
        if store.pause_flag.exists():
            exit_reason = "paused_by_user"
            break
        if time.monotonic() >= deadline:
            exit_reason = "machine_wall_limit"
            break

        # Resume any pending mid-generation utterance FIRST (no lost state!).
        if runner.pending_gen is not None:
            gr = runner.generate_until_eos_or_boundary(decision_source="resumed_pending", deadline_mono=deadline)
            if gr["finish_reason"] in ("paused_by_user", "stopped_by_user", "machine_wall_limit"):
                exit_reason = gr["finish_reason"]
                break
            gens_done += 1
            continue

        ext_events = _drain_external_events(store)
        if ext_events:
            for ev in ext_events:
                events_seen += 1
                pr = runner.perceive_external_text(str(ev["text"]), label=str(ev.get("label", "external_event")))
                if not pr["ok"]:
                    exit_reason = str(pr.get("reason", "perception_failed"))
                    break
                if pr["spikes"] >= int(runner.proto.snn.event_min_spikes) or bool(runner.cfg["allow_non_spike_after_event"]):
                    src = "snn_perception_spike" if pr["spikes"] >= int(runner.proto.snn.event_min_spikes) else "non_spike_open_opportunity"
                    gr = runner.generate_until_eos_or_boundary(decision_source=src, deadline_mono=deadline)
                    if gr["finish_reason"] in ("paused_by_user", "stopped_by_user", "machine_wall_limit"):
                        exit_reason = gr["finish_reason"]
                        break
                    gens_done += 1
            if exit_reason != "running":
                break
            continue

        # Quiet interval: content-free background SNN evolution (no forced calls, quiet allowed!).
        qr = runner.step_quiet_noise(steps=1)
        quiet_steps += 1
        if qr["fired"] and runner.last_logits is not None:
            gr = runner.generate_until_eos_or_boundary(decision_source="snn_silence_spike", deadline_mono=deadline)
            if gr["finish_reason"] in ("paused_by_user", "stopped_by_user", "machine_wall_limit"):
                exit_reason = gr["finish_reason"]
                break
            gens_done += 1
        else:
            time.sleep(max(0.05, float(quiet_poll_sec)))

    runner.run_state = "failed_halted" if runner.run_state == "failed_halted" else exit_reason
    runner._checkpoint()
    return {
        "exit_reason": exit_reason,
        "events_seen": events_seen,
        "generations_completed": gens_done,
        "quiet_steps": quiet_steps,
        "total_tokens_perceived": runner.total_tokens_perceived,
        "total_tokens_generated": runner.total_tokens_generated,
        "active_context_tokens": len(runner.active_context_ids),
    }


def _load_yi_backend(model_dir: Path, home: Path, device: str) -> Any:
    from run_scene_trace import YiBaseBackend  # type: ignore
    return YiBaseBackend(model_dir, home / "_hf_work", device=device, layer_index=18)


def main() -> None:
    ap = argparse.ArgumentParser(description="开放自由连续个体控制入口（无思考配额/无固定词元截断）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fix = sub.add_parser("fixture", help="运行开放媒介与独立尾帧通道工程夹具")
    p_fix.add_argument("--home", type=Path, required=True)

    p_stat = sub.add_parser("status", help="只读查看运行状态（无需加载模型，不抢写锁）")
    p_stat.add_argument("--home", type=Path, required=True)

    p_pause = sub.add_parser("pause", help="请求在途个体按词元边界安全暂停")
    p_pause.add_argument("--home", type=Path, required=True)

    p_stop = sub.add_parser("stop", help="请求在途个体按词元边界安全停止")
    p_stop.add_argument("--home", type=Path, required=True)

    p_inj = sub.add_parser("inject-event", help="向开放个体投递一条中性外部事件（绝非命令）")
    p_inj.add_argument("--home", type=Path, required=True)
    p_inj.add_argument("--text", type=str, required=True)
    p_inj.add_argument("--label", type=str, default="external_event")

    p_start = sub.add_parser("start", help="新建并启动开放自由连续个体（离线 Yi-1.5-9B Base）")
    p_start.add_argument("--home", type=Path, required=True)
    p_start.add_argument("--model-dir", type=Path, required=True)
    p_start.add_argument("--device", type=str, default="cuda:0")
    p_start.add_argument("--sampling-mode", choices=(SAMPLING_NATIVE, SAMPLING_LEGACY_CTRL), default=SAMPLING_NATIVE)
    p_start.add_argument("--max-wall-sec", type=float, default=3600.0)
    p_start.add_argument("--decode-seed", type=int, default=130001)
    p_start.add_argument("--noise-seed", type=int, default=130501)
    p_start.add_argument("--chunk-size", type=int, default=256)
    p_start.add_argument("--enable-layer18-mod", action="store_true")
    p_start.add_argument("--no-non-spike-entry", action="store_true")

    p_res = sub.add_parser("resume", help="清除暂停/停止标志并跨进程原样恢复既有自由个体")
    p_res.add_argument("--home", type=Path, required=True)
    p_res.add_argument("--model-dir", type=Path, required=True)
    p_res.add_argument("--device", type=str, default="cuda:0")
    p_res.add_argument("--sampling-mode", choices=(SAMPLING_NATIVE, SAMPLING_LEGACY_CTRL), default=SAMPLING_NATIVE)
    p_res.add_argument("--max-wall-sec", type=float, default=3600.0)
    p_res.add_argument("--decode-seed", type=int, default=130001)
    p_res.add_argument("--noise-seed", type=int, default=130501)
    p_res.add_argument("--chunk-size", type=int, default=256)
    p_res.add_argument("--enable-layer18-mod", action="store_true")
    p_res.add_argument("--no-non-spike-entry", action="store_true")

    args = ap.parse_args()
    if args.cmd == "fixture":
        res = run_open_medium_fixture(args.home)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if not res["all_checks_ok"]:
            sys.exit(1)
    elif args.cmd == "status":
        print(json.dumps(read_free_status_readonly(args.home), ensure_ascii=False, indent=2))
    elif args.cmd == "pause":
        p = _write_flag(args.home, "pause.flag")
        print(json.dumps({"pause_requested": True, "flag": str(p)}, ensure_ascii=False))
    elif args.cmd == "stop":
        p = _write_flag(args.home, "stop.flag")
        print(json.dumps({"stop_requested": True, "flag": str(p)}, ensure_ascii=False))
    elif args.cmd == "inject-event":
        ev_dir = args.home.expanduser().resolve() / "control" / "inbox_events"
        ev_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{int(time.time() * 1000)}_{hashlib.sha256(args.text.encode('utf-8')).hexdigest()[:8]}.json"
        tmp = ev_dir / (fname + ".tmp")
        tmp.write_text(json.dumps({"utc": utc_now(), "label": args.label, "text": args.text}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ev_dir / fname)
        print(json.dumps({"queued": True, "event_file": fname}, ensure_ascii=False))
    elif args.cmd in ("start", "resume"):
        import numpy as np

        if float(args.max_wall_sec) <= 0:
            ap.error("--max-wall-sec 必须大于 0")
        home = args.home.expanduser().resolve()
        backend = _load_yi_backend(args.model_dir, home, args.device)
        cfg_file = json.loads((Path(args.model_dir) / "config.json").read_text(encoding="utf-8"))
        model_max_ctx = int(cfg_file.get("max_position_embeddings", 4096))
        proto, maps = make_shared_context(backend.hidden_size)
        cfg = make_free_config(
            backend_kind="dev_yi15_9b_base_nf4_non_formal",
            sampling_mode=args.sampling_mode,
            model_max_ctx=model_max_ctx,
            chunk_size=int(args.chunk_size),
            layer_index=18,
            proto=proto,
            maps=maps,
            enable_layer18_mod=bool(args.enable_layer18_mod),
            allow_non_spike_after_event=not bool(args.no_non_spike_entry),
            decode_seed=int(args.decode_seed),
            noise_seed=int(args.noise_seed),
            noise_sigma=float(proto.snn.noise_sigma),
        )
        store = FreeLifeStore(home)
        if args.cmd == "start":
            snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
            assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
            drng0 = np.random.Generator(np.random.PCG64(int(args.decode_seed)))
            nrng0 = np.random.Generator(np.random.PCG64(int(args.noise_seed)))
            st = store.init_new(
                run_id=f"free_life_yi9b_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}",
                backend_kind="dev_yi15_9b_base_nf4_non_formal",
                is_formal=False,
                identity=backend.identity_info,
                config=cfg,
                snn_arrays=snn0.state_arrays(),
                assoc_arrays=_assoc_to_arrays(assoc0),
                decode_rng_state=drng0.bit_generator.state,
                noise_rng_state=nrng0.bit_generator.state,
            )
        else:
            for fl in (store.pause_flag, store.stop_flag):
                if fl.exists():
                    fl.unlink()
            st = store.open_for_resume(
                expected_backend_kind="dev_yi15_9b_base_nf4_non_formal",
                expected_is_formal=False,
                expected_identity=backend.identity_info,
                expected_config=cfg,
            )
        try:
            runner = FreeLifeRunner(store, backend, proto, maps, st)
            summary = _run_loop(runner, store, max_wall_sec=float(args.max_wall_sec))
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        finally:
            store.close()


if __name__ == "__main__":
    main()
