"""Standalone pure-text control CLI for island_free_life (schema v2).

Only formal 01-ai/Yi-1.5-9B Base revision 80d5471b1eae28beae33e06eadbd4b48e74d4ce1
+ NF4 double quant + verified v18 LoRA + external trusted manifest is allowed on active
start/resume paths. Bare base, Qwen2.5-0.5B and Chat models fail closed before loading.

Key properties:
- `start` / `resume` default `enable_layer18_mod=True` (SNN modulation layer is ON by default)
  and `--max-wall-sec` defaults to `None` (no artificial short researcher cap; set explicitly
  only for authorized machine/session limits).
- Reliable one-by-one persistent `external_events` queue (never drops queued events on pause).
- Non-forced `activity_modulated_opportunity_v1` scheduler (allows `perceived_no_call` and
  non-spike opportunities; disclosed honestly as scheduler-owned).
- Zero private prose printed in `status` or default progress logs.
- `fixture` uses explicit out-of-band `AuthorizedSubmissionPort` (never prose tail parsing!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

import numpy as np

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
    AuthorizedSubmissionPort,
    ensure_open_world_schema,
    format_control_envelope,
    list_active_entries,
    list_public_inbox,
    list_undelivered_world_deltas,
    parse_independent_submission_channel,
    render_open_world_snapshot,
    utc_now,
)
from scene_memory import CenteredDeltaState, PlasticSNN, make_shared_context  # type: ignore


def run_open_medium_fixture(home_dir: str | Path) -> dict[str, Any]:
    """Engineering fixture proving out-of-band authorization, idempotency, rejections, receipts, and delta re-entry."""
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

        port = AuthorizedSubmissionPort("fixture_run_r4")
        port.issue_grant(origin="fixture_test_write", grant_id="g_fix", secret_token="fix-secret-nonce-1")

        # 1) Disclaimer + valid-syntax tail frame in private text MUST NEVER authorize execution!
        env_ex = format_control_envelope({"kind": "artifact_write", "entry_id": "示例草稿", "title": "演示", "content": "不要执行"})
        disclaimer_text = f"假设以下为格式示例，仅展示：\n{env_ex}"
        syn = parse_independent_submission_channel(disclaimer_text, finish_reason="eos")
        checks["syntax_parser_never_authorizes"] = (
            syn["authorized"] is False
            and syn["execution_permitted"] is False
            and syn["status"] == "envelope_syntax_only_unauthorized"
        )
        # Unauthorized attempt through port without valid token is rejected & leaves entries empty.
        r_unauth = port.submit(
            con,
            {"kind": "artifact_write", "entry_id": "未授权件", "title": "t", "content": "c"},
            grant_id=None,
            auth_token=None,
            idempotency_key="fix:unauth1",
        )
        checks["unauthorized_submit_rejected"] = (not r_unauth["accepted"] and len(list_active_entries(con)) == 0)
        # Bad token also rejected.
        r_badtok = port.submit(
            con,
            {"kind": "artifact_write", "entry_id": "错令牌", "title": "t", "content": "c"},
            grant_id="g_fix",
            auth_token="wrong",
            idempotency_key="fix:badtok1",
        )
        checks["bad_token_rejected"] = (not r_badtok["accepted"] and len(list_active_entries(con)) == 0)

        # 2) Valid authorized create + restart idempotency + noop check!
        r_create = port.submit(
            con,
            {"kind": "artifact_write", "entry_id": "潮汐草稿", "title": "旧码头", "content": "三行记录\n水面平静"},
            grant_id="g_fix",
            auth_token="fix-secret-nonce-1",
            idempotency_key="fix:create1",
            source_gen_seq=0,
            inbox_mirror_path=inbox_mirror,
        )
        r_dup = port.submit(
            con,
            {"kind": "artifact_write", "entry_id": "潮汐草稿", "title": "旧码头", "content": "三行记录\n水面平静"},
            grant_id="g_fix",
            auth_token="fix-secret-nonce-1",
            idempotency_key="fix:create1",
            source_gen_seq=0,
            inbox_mirror_path=inbox_mirror,
        )
        r_noop = port.submit(
            con,
            {"kind": "artifact_write", "entry_id": "潮汐草稿", "title": "旧码头", "content": "三行记录\n水面平静"},
            grant_id="g_fix",
            auth_token="fix-secret-nonce-1",
            idempotency_key="fix:noop1",
        )
        checks["authorized_create_and_idempotent"] = (
            r_create["accepted"]
            and r_create["receipt"]["after_version"] == 1
            and r_dup["duplicate"] is True
            and r_noop["accepted"] is True
            and r_noop["reason"] == "noop_identical_content"
            and list_active_entries(con)[0]["version"] == 1
        )

        # 3) Path traversal & stale version rejected cleanly.
        r_trav = port.submit(
            con,
            {"kind": "artifact_write", "entry_id": "../evil", "title": "x", "content": "y"},
            grant_id="g_fix",
            auth_token="fix-secret-nonce-1",
            idempotency_key="fix:trav",
        )
        r_stale = port.submit(
            con,
            {"kind": "artifact_write", "entry_id": "潮汐草稿", "title": "旧码头", "content": "冲突", "expected_version": 9},
            grant_id="g_fix",
            auth_token="fix-secret-nonce-1",
            idempotency_key="fix:stale",
        )
        r_rev = port.submit(
            con,
            {"kind": "artifact_write", "entry_id": "潮汐草稿", "title": "旧码头v2", "content": "改写后的段落", "expected_version": 1},
            grant_id="g_fix",
            auth_token="fix-secret-nonce-1",
            idempotency_key="fix:rev2",
        )
        checks["rejections_and_revise_ok"] = (
            not r_trav["accepted"]
            and not r_stale["accepted"]
            and r_rev["accepted"]
            and "改写后的段落" in render_open_world_snapshot(list_active_entries(con))
        )

        # 4) Local isolated public inbox delivery + remove keeping revision history.
        r_pub = port.submit(
            con,
            {"kind": "public_send", "subject": "夹具测试信", "body": "仅投递本地隔离收件箱"},
            grant_id="g_fix",
            auth_token="fix-secret-nonce-1",
            idempotency_key="fix:pub1",
            inbox_mirror_path=inbox_mirror,
        )
        r_rem = port.submit(
            con,
            {"kind": "artifact_remove", "entry_id": "潮汐草稿", "expected_version": 2},
            grant_id="g_fix",
            auth_token="fix-secret-nonce-1",
            idempotency_key="fix:rem",
        )
        inbox = list_public_inbox(con)
        deltas = list_undelivered_world_deltas(con)
        revs = int(con.execute("SELECT COUNT(*) FROM entry_revisions").fetchone()[0])
        checks["public_inbox_remove_and_world_deltas_ok"] = (
            r_pub["accepted"]
            and len(inbox) == 1
            and inbox[0]["origin"] == "fixture_test_write"
            and r_pub["receipt"]["external_sent"] is False
            and r_rem["accepted"]
            and len(list_active_entries(con)) == 0
            and revs == 3
            and any(d["kind"] == "entry_created" for d in deltas)
            and any(d["kind"] == "public_inbox_delivered" for d in deltas)
            and any(d["kind"] == "submission_rejected" for d in deltas)
            and any(d["kind"] == "noop" for d in deltas)
        )
    finally:
        con.close()

    return {
        "column": "open_medium_authorized_port_fixture",
        "origin_tag": "fixture_test_write",
        "home_dir": str(home),
        "all_checks_ok": all(checks.values()),
        "checks": checks,
        "subject_authorized_channel_reachable": False,
        "note": "仅验证独立授权端口、拒因、去重、本地收件与后果回流；私下自然文本永不自动执行，当前裸底座无独立授权通道。",
    }


def _write_flag(home: Path, name: str) -> Path:
    ctrl = home.expanduser().resolve() / "control"
    ctrl.mkdir(parents=True, exist_ok=True)
    p = ctrl / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(f"utc={utc_now()}\n", encoding="utf-8")
    tmp.replace(p)
    return p


def _run_loop(
    runner: FreeLifeRunner,
    store: FreeLifeStore,
    *,
    max_wall_sec: float | None = None,
    quiet_poll_sec: float = 0.5,
) -> dict[str, Any]:
    deadline = (time.monotonic() + float(max_wall_sec)) if (max_wall_sec is not None) else None
    events_consumed = 0
    gens_done = 0
    perceived_no_calls = 0
    quiet_no_calls = 0
    quiet_non_spike_opps = 0
    exit_reason = "running"

    while True:
        # Durably ingest incoming files and real world deltas into SQLite first (never drops!).
        store.stage_inbox_event_files()
        store.stage_world_deltas()

        if store.stop_flag.exists():
            exit_reason = "stopped_by_user"
            break
        if store.pause_flag.exists():
            exit_reason = "paused_by_user"
            break
        if deadline is not None and time.monotonic() >= deadline:
            exit_reason = "machine_wall_limit"
            break

        # 1) Resume any pending mid-generation utterance first (exact KV/mod/RNG continuity).
        if runner.pending_gen is not None:
            gr = runner.generate_until_eos_or_boundary(decision_source="resumed_pending", deadline_mono=deadline)
            if gr["finish_reason"] in ("paused_by_user", "stopped_by_user", "machine_wall_limit"):
                exit_reason = gr["finish_reason"]
                break
            gens_done += 1
            continue

        # 2) Consume at most ONE pending/in_progress external event reliably per iteration.
        ev_row = store.fetch_next_unconsumed_event()
        if ev_row is not None:
            pr = runner.perceive_external_event_row(ev_row, deadline_mono=deadline)
            if pr["paused"]:
                exit_reason = str(pr["pause_reason"])
                break
            events_consumed += 1
            gate = runner.decide_opportunity(spikes=int(pr["spikes"]), is_post_event=True)
            if not gate["gate_opened"]:
                perceived_no_calls += 1
                continue
            gr = runner.generate_until_eos_or_boundary(decision_source=gate["decision_source"], deadline_mono=deadline)
            if gr["finish_reason"] in ("paused_by_user", "stopped_by_user", "machine_wall_limit"):
                exit_reason = gr["finish_reason"]
                break
            gens_done += 1
            continue

        # 3) Quiet interval: content-free background SNN evolution + non-forced opportunity gate.
        gate = runner.step_quiet_and_decide(snn_steps=1)
        if gate["gate_opened"] and runner.last_logits is not None:
            if gate["decision_source"] == "quiet_opportunity_non_spike":
                quiet_non_spike_opps += 1
            gr = runner.generate_until_eos_or_boundary(decision_source=gate["decision_source"], deadline_mono=deadline)
            if gr["finish_reason"] in ("paused_by_user", "stopped_by_user", "machine_wall_limit"):
                exit_reason = gr["finish_reason"]
                break
            gens_done += 1
        else:
            quiet_no_calls += 1
            time.sleep(max(0.05, float(quiet_poll_sec)))

    runner.run_state = "failed_halted" if runner.run_state == "failed_halted" else exit_reason
    runner._checkpoint()
    return {
        "exit_reason": exit_reason,
        "events_consumed": events_consumed,
        "generations_completed": gens_done,
        "perceived_no_calls": perceived_no_calls,
        "quiet_no_calls": quiet_no_calls,
        "quiet_non_spike_opportunities": quiet_non_spike_opps,
        "total_tokens_perceived": runner.total_tokens_perceived,
        "total_tokens_generated": runner.total_tokens_generated,
        "total_context_rollovers": runner.total_context_rollovers,
        "active_context_tokens": len(runner.active_context_ids),
    }


def _load_yi_backend(model_dir: Path, adapter_dir: Path, trusted_manifest: Path, home: Path, device: str) -> Any:
    """Load ONLY formal 01-ai/Yi-1.5-9B Base + NF4 + verified v18 (fail-closed before loading)."""
    r14_root = Path(__file__).resolve().parent.parent
    internet_root = r14_root / "island_internet"
    for p in (r14_root, internet_root):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from model_bridge import FormalYi9BInternetAdapter  # type: ignore

    return FormalYi9BInternetAdapter(
        model_path=model_dir,
        adapter_path=adapter_dir,
        trusted_manifest_path=trusted_manifest,
        out_dir=home / "_hf_cache",
        device=device,
        layer_index=18,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="开放自由连续个体控制入口（schema v2，私语不授权行动，非强制调度）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fix = sub.add_parser("fixture", help="运行开放媒介与独立授权端口工程夹具")
    p_fix.add_argument("--home", type=Path, required=True)

    p_stat = sub.add_parser("status", help="只读查看运行状态（不加载模型、不抢锁、不泄露私语）")
    p_stat.add_argument("--home", type=Path, required=True)

    p_pause = sub.add_parser("pause", help="请求在途个体按词元/分块边界安全暂停")
    p_pause.add_argument("--home", type=Path, required=True)

    p_stop = sub.add_parser("stop", help="请求在途个体按词元/分块边界安全停止")
    p_stop.add_argument("--home", type=Path, required=True)

    p_inj = sub.add_parser("inject-event", help="向开放个体持久化队列投递一条中性外部事件（绝非命令）")
    p_inj.add_argument("--home", type=Path, required=True)
    p_inj.add_argument("--text", type=str, required=True)
    p_inj.add_argument("--label", type=str, default="external_event")
    p_inj.add_argument("--event-id", type=str, default=None)

    for cname, chelp in (
        ("start", "新建并启动开放自由连续个体（仅正式 Yi-1.5-9B Base + NF4 + 核验 v18，默认开启第18层调制）"),
        ("resume", "清除暂停/停止标志并跨进程原样恢复既有 v2 自由个体"),
    ):
        pc = sub.add_parser(cname, help=chelp)
        pc.add_argument("--home", type=Path, required=True)
        pc.add_argument("--model-dir", type=Path, required=True)
        pc.add_argument("--adapter-dir", type=Path, required=True)
        pc.add_argument("--trusted-manifest", type=Path, required=True)
        pc.add_argument("--device", type=str, default="cuda:0")
        pc.add_argument("--sampling-mode", choices=(SAMPLING_NATIVE, SAMPLING_LEGACY_CTRL), default=SAMPLING_NATIVE)
        pc.add_argument("--max-wall-sec", type=float, default=None, help="可选：真实系统授权运行时长上限（默认无人工短限）")
        pc.add_argument("--decode-seed", type=int, default=130001)
        pc.add_argument("--noise-seed", type=int, default=130501)
        pc.add_argument("--gate-seed", type=int, default=130901)
        pc.add_argument("--chunk-size", type=int, default=256)
        pc.add_argument("--disable-layer18-mod", action="store_true", help="仅用于消融：显式关闭第 18 层调制（默认开启）")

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
        eid = args.event_id or f"ev_{int(time.time() * 1000)}_{hashlib.sha256(args.text.encode('utf-8')).hexdigest()[:8]}"
        fname = f"{int(time.time() * 1000)}_{hashlib.sha256(eid.encode('utf-8')).hexdigest()[:8]}.json"
        tmp = ev_dir / (fname + ".tmp")
        tmp.write_text(json.dumps({"utc": utc_now(), "event_id": eid, "label": args.label, "text": args.text}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ev_dir / fname)
        print(json.dumps({"queued": True, "event_id": eid, "event_file": fname}, ensure_ascii=False))
    elif args.cmd in ("start", "resume"):
        if args.max_wall_sec is not None and float(args.max_wall_sec) <= 0:
            ap.error("--max-wall-sec 若指定则必须大于 0")
        home = args.home.expanduser().resolve()
        backend = _load_yi_backend(
            args.model_dir, args.adapter_dir, args.trusted_manifest, home, args.device
        )
        formal_backend_kind = "formal_yi15_9b_nf4_v18"
        if not bool(getattr(backend, "is_formal", False)) or str(getattr(backend, "backend_kind", "")) != formal_backend_kind:
            raise RuntimeError("[POLICY BLOCK] 自由个体启动仅允许已核验 formal_yi15_9b_nf4_v18。")
        model_max_ctx = int(backend.model_max_ctx)
        backend_identity = backend.identity()
        proto, maps = make_shared_context(backend.hidden_size)
        cfg = make_free_config(
            backend_kind=formal_backend_kind,
            sampling_mode=args.sampling_mode,
            model_max_ctx=model_max_ctx,
            chunk_size=int(args.chunk_size),
            layer_index=18,
            proto=proto,
            maps=maps,
            enable_layer18_mod=not bool(args.disable_layer18_mod),
            decode_seed=int(args.decode_seed),
            noise_seed=int(args.noise_seed),
            gate_seed=int(args.gate_seed),
            noise_sigma=float(proto.snn.noise_sigma),
        )
        store = FreeLifeStore(home)
        if args.cmd == "start":
            snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
            assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
            drng0 = np.random.Generator(np.random.PCG64(int(args.decode_seed)))
            nrng0 = np.random.Generator(np.random.PCG64(int(args.noise_seed)))
            grng0 = np.random.Generator(np.random.PCG64(int(args.gate_seed)))
            st = store.init_new(
                run_id=f"free_life_yi9b_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}",
                backend_kind=formal_backend_kind,
                is_formal=True,
                identity=backend_identity,
                config=cfg,
                snn_arrays=snn0.state_arrays(),
                assoc_arrays=_assoc_to_arrays(assoc0),
                decode_rng_state=drng0.bit_generator.state,
                noise_rng_state=nrng0.bit_generator.state,
                gate_rng_state=grng0.bit_generator.state,
            )
        else:
            for fl in (store.pause_flag, store.stop_flag):
                if fl.exists():
                    fl.unlink()
            st = store.open_for_resume(
                expected_backend_kind=formal_backend_kind,
                expected_is_formal=True,
                expected_identity=backend_identity,
                expected_config=cfg,
            )
        try:
            runner = FreeLifeRunner(store, backend, proto, maps, st)
            summary = _run_loop(runner, store, max_wall_sec=args.max_wall_sec)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        finally:
            store.close()


if __name__ == "__main__":
    main()
