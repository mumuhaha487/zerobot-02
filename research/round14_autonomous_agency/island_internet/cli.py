"""CLI entrypoint for island_internet (formal Yi-1.5-9B Base + NF4 + verified v18 LoRA)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from local_assistant_bridge import LocalIsolatedReadonlyBridge
from model_bridge import FormalYi9BInternetAdapter, reject_disallowed_backend
from release_gate_r6 import (
    compute_health_from_home,
    run_startup_preflight_gate,
    stage_pre_publish_bundle,
    verify_release_from_runtime_paths,
)
from runtime import IslandInternetRuntime
from server import create_server
from yi9b_guard import ALLOWED_REVISION  # type: ignore


def _default_home() -> Path:
    import os

    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "zerobot02_island_internet_formal"


def _cmd_status(args: argparse.Namespace) -> int:
    rt = IslandInternetRuntime(args.home)
    try:
        print(json.dumps(rt.store.overview(), ensure_ascii=False, indent=2))
        return 0
    finally:
        rt.close()


def _cmd_control(args: argparse.Namespace, action: str) -> int:
    rt = IslandInternetRuntime(args.home)
    try:
        if action == "pause":
            rt.request_pause()
        elif action == "resume":
            rt.clear_pause()
        elif action == "stop":
            rt.request_stop()
        elif action == "clear-stop":
            rt.clear_stop()
        payload = {
            "action": action,
            "status": rt.store.get_state("status"),
            "pause_requested": rt.store.get_state("pause_requested", "0"),
            "stop_requested": rt.store.get_state("stop_requested", "0"),
        }
        if action in ("resume", "clear-stop"):
            payload["gate_preview"] = verify_release_from_runtime_paths(args.home, target_mode="release")
        print(json.dumps(payload, ensure_ascii=False))
        return 0
    finally:
        rt.close()


def _cmd_serve(args: argparse.Namespace) -> int:
    rt = IslandInternetRuntime(args.home)
    srv, _tok = create_server(rt, host=args.host, port=args.port)
    actual_port = srv.server_address[1]
    print(f"[island_internet] 本地观察台已启动：http://{args.host}:{actual_port} (存档: {rt.home_dir})", flush=True)
    print("[island_internet] 按 Ctrl+C 安全退出（仅监听本机回环地址，手动浏览与个体彻底隔离）。", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[island_internet] 正在停止...", flush=True)
    finally:
        srv.server_close()
        rt.close()
    return 0


def _cmd_run_live(args: argparse.Namespace) -> int:
    # Strictly reject bare Base or any non-Yi backend BEFORE opening DB or importing torch.
    reject_disallowed_backend(args.backend)
    rt = IslandInternetRuntime(args.home, rng_seed=args.seed)
    try:
        # Respect persisted user pause/stop strictly BEFORE loading any model or running inference!
        ctrl_sig = rt._is_paused_or_stopped()
        if ctrl_sig is not None:
            print(json.dumps({"status": "blocked_by_user_control", "control": ctrl_sig, "inference_called": False}, ensure_ascii=False))
            return 2
        preflight = run_startup_preflight_gate(
            backend_name=args.backend,
            home_dir=args.home,
            model_path=args.model_path,
            adapter_path=args.adapter_path,
            trusted_manifest_path=args.trusted_manifest,
            source_revision=args.source_revision,
        )
        backend = FormalYi9BInternetAdapter(
            model_path=args.model_path,
            adapter_path=args.adapter_path,
            trusted_manifest_path=args.trusted_manifest,
            out_dir=Path(args.home).resolve() / "_hf_cache",
            proto_path=args.protocol,
            source_revision=args.source_revision,
            device=args.device,
        )
        attached = rt.attach_subject(backend, proto_path=args.protocol)
        if getattr(args, "assistant_bridge", "none") == "local_isolated_readonly":
            rt.mount_helper_executor(LocalIsolatedReadonlyBridge(rt.store))
        rt.store.set_state("status", "running")
        # Resume any technically paused pending generation / queued segments / receipts / authorized outbound actions FIRST!
        resumed_pending = rt.resume_pending_generation(per_gen_wall_sec=args.per_gen_wall_sec)
        outbound_0 = None
        if rt._is_paused_or_stopped() is None and getattr(rt._runner, "pending_gen", None) is None and rt._active_pending_queue_count() == 0:
            outbound_0 = rt.process_outbound_requests_tick(per_gen_wall_sec=args.per_gen_wall_sec)
            if rt._is_paused_or_stopped() is None and getattr(rt._runner, "pending_gen", None) is None and rt._active_pending_queue_count() > 0:
                rt.drain_pending_subject_queue(per_gen_wall_sec=args.per_gen_wall_sec)
        can_start_new = (
            rt._is_paused_or_stopped() is None
            and getattr(rt._runner, "pending_gen", None) is None
            and rt._active_pending_queue_count() == 0
        )
        refresh = rt.refresh_sources() if can_start_new else {"status": "deferred_or_blocked_pending_work", "sources": []}
        encounters = []
        if can_start_new:
            for _ in range(max(0, int(args.encounters))):
                if rt._is_paused_or_stopped() is not None:
                    break
                if getattr(rt._runner, "pending_gen", None) is not None or rt._active_pending_queue_count() > 0:
                    rt.resume_pending_generation(per_gen_wall_sec=args.per_gen_wall_sec)
                    if rt._is_paused_or_stopped() is not None or getattr(rt._runner, "pending_gen", None) is not None or rt._active_pending_queue_count() > 0:
                        break
                enc = rt.serendipity_encounter(
                    lane="subject",
                    viewport_chars=args.viewport_chars,
                    exact_segment_chars=args.viewport_chars,
                    read_mode=args.read_mode,
                    fetch_article=True,
                    per_gen_wall_sec=args.per_gen_wall_sec,
                )
                encounters.append(enc)
        # Drain final encounter's segmented continuations right away (do NOT wait for quiet steps!).
        if rt._is_paused_or_stopped() is None and (getattr(rt._runner, "pending_gen", None) is not None or rt._active_pending_queue_count() > 0):
            rt.resume_pending_generation(per_gen_wall_sec=args.per_gen_wall_sec)
        quiet_steps = []
        for _ in range(max(0, int(args.quiet_steps))):
            if rt._is_paused_or_stopped() is not None or getattr(rt._runner, "pending_gen", None) is not None or rt._active_pending_queue_count() > 0:
                break
            quiet_steps.append(rt.step_quiet_subject(snn_steps=1, per_gen_wall_sec=args.per_gen_wall_sec))
        # No default search & no scripted encounters[0] revisit! Only run isolated manual search when explicitly requested.
        search_res = None
        if args.search_query and rt._is_paused_or_stopped() is None:
            search_res = rt.search_public(args.search_query, lane="manual_browser_isolated", try_live_tangshuang=True)
        rem_pg = getattr(rt._runner, "pending_gen", None) is not None
        rem_q = rt._active_pending_queue_count()
        finite_pending = bool(rem_pg or rem_q > 0)
        if rt._is_paused_or_stopped() is None:
            rt.store.set_state("status", "paused_with_pending_work" if finite_pending else "idle")
        health_live = compute_health_from_home(args.home, process_alive=False)
        summary = {
            "run_mode": "finite_batch",
            "read_mode": args.read_mode,
            "finite_batch_ended_with_pending": finite_pending,
            "remaining_pending_gen": rem_pg,
            "remaining_pending_queue_count": rem_q,
            "preflight": {"preflight_ok": preflight["preflight_ok"], "code_sha256": preflight["code_sha256"]},
            "attached": attached,
            "resumed_pending": resumed_pending,
            "outbound_tick": outbound_0,
            "is_formal": True,
            "cuda_telemetry": backend.cuda_telemetry(),
            "refresh": refresh,
            "encounters": encounters,
            "quiet_steps": quiet_steps,
            "search_manual_isolated": search_res,
            "health_live": health_live,
            "accounting": health_live.get("accounting"),
            "overview": rt.store.overview(),
        }
        if args.summary_out:
            Path(args.summary_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "run_id": attached["run_id"],
            "is_formal": True,
            "read_mode": args.read_mode,
            "finite_batch_ended_with_pending": finite_pending,
            "remaining_pending_gen": rem_pg,
            "remaining_pending_queue_count": rem_q,
            "encounters_count": len(encounters),
            "quiet_steps_count": len(quiet_steps),
            "search_mode": search_res.get("search_mode") if search_res else None,
            "accounting": health_live.get("accounting"),
            "counts": summary["overview"]["counts"],
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        rt.close()


def _cmd_pre_publish(args: argparse.Namespace) -> int:
    ok, report = stage_pre_publish_bundle(
        args.home,
        args.out,
        target_mode=args.target_mode,
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        trusted_manifest_path=args.trusted_manifest,
        source_revision=args.source_revision,
        process_alive=False,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 3


def _cmd_manual_browse(args: argparse.Namespace) -> int:
    rt = IslandInternetRuntime(args.home)
    try:
        res = rt.browse_url(args.url, lane="manual_browser_isolated", action_kind="manual_open_url", scroll_offset=args.offset)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    finally:
        rt.close()


def _cmd_import_relay(args: argparse.Namespace) -> int:
    rt = IslandInternetRuntime(args.home)
    try:
        res = rt.ingest_relay_receipt(args.receipt)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    finally:
        rt.close()


def _cmd_search(args: argparse.Namespace) -> int:
    rt = IslandInternetRuntime(args.home)
    try:
        hits = rt.store.search_offline_cache(args.query, limit=10)
        print(json.dumps({"search_mode": "offline_cache_fallback", "hits": hits}, ensure_ascii=False, indent=2))
        return 0
    finally:
        rt.close()


def _cmd_work(args: argparse.Namespace) -> int:
    rt = IslandInternetRuntime(args.home)
    try:
        if args.work_cmd == "create":
            print(json.dumps(rt.store.create_work(title=args.title, body=args.body, author_lane="operator"), ensure_ascii=False))
        elif args.work_cmd == "revise":
            print(json.dumps(rt.store.revise_work(work_id=args.work_id, title=args.title, body=args.body), ensure_ascii=False))
        elif args.work_cmd == "undo":
            print(json.dumps(rt.store.undo_work_to_rev(work_id=args.work_id, target_rev=args.rev), ensure_ascii=False))
        return 0
    finally:
        rt.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="岛与公开互联网｜正式 Yi-1.5-9B NF4 + v18 隔离只读环境")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status")
    p_st.add_argument("--home", default=str(_default_home()))

    for act in ("pause", "resume", "stop", "clear-stop"):
        pa = sub.add_parser(act)
        pa.add_argument("--home", default=str(_default_home()))

    p_sv = sub.add_parser("serve")
    p_sv.add_argument("--home", default=str(_default_home()))
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=18722)

    p_rl = sub.add_parser("run-live")
    p_rl.add_argument("--home", required=True)
    p_rl.add_argument("--backend", default="formal_yi9b")
    p_rl.add_argument("--model-path", required=True)
    p_rl.add_argument("--source-revision", default=None, help="不得用默认修订掩盖缺失实测；留空时仅核对实际清单/快照。")
    p_rl.add_argument("--adapter-path", required=True)
    p_rl.add_argument("--trusted-manifest", required=True)
    p_rl.add_argument("--protocol", default=None)
    p_rl.add_argument("--device", default="cuda:0")
    p_rl.add_argument("--seed", type=int, default=1402026)
    p_rl.add_argument("--encounters", type=int, default=3)
    p_rl.add_argument("--quiet-steps", type=int, default=8)
    p_rl.add_argument("--read-mode", choices=("full_segmented", "fragment_browse"), default="full_segmented")
    p_rl.add_argument("--viewport-chars", type=int, default=None, help="留空时全文模式按实际词元与上下文预算分段，浏览模式默认700字。")
    p_rl.add_argument("--assistant-bridge", choices=("none", "local_isolated_readonly"), default="none", help="可选挂载本机只读隔离助手桥（不联网、不调强模型）。")
    p_rl.add_argument("--per-gen-wall-sec", type=float, default=90.0)
    p_rl.add_argument("--search-query", default=None)
    p_rl.add_argument("--summary-out", default=None)

    p_pp = sub.add_parser("pre-publish")
    p_pp.add_argument("--home", required=True)
    p_pp.add_argument("--out", required=True, help="临时预检输出目录（任何关键缺陷均不写入）")
    p_pp.add_argument("--target-mode", choices=("release", "research_closeout"), default="release")
    p_pp.add_argument("--model-path", default=None)
    p_pp.add_argument("--adapter-path", default=None)
    p_pp.add_argument("--trusted-manifest", default=None)
    p_pp.add_argument("--source-revision", default=None, help="不得用默认修订掩盖缺失实测；留空时仅核对实际清单/快照。")

    p_dp = sub.add_parser("deploy-preflight")
    p_dp.add_argument("--bundle", required=True)
    p_dp.add_argument("--preserve-dir", default=None)

    p_do = sub.add_parser("deploy-orchestrate-check")
    p_do.add_argument("--bundle", required=True)
    p_do.add_argument("--preserve-dir", required=True)
    p_do.add_argument("--session-marker", required=True)
    p_do.add_argument("--host-key-policy", default="RejectPolicy")
    p_do.add_argument("--known-hosts-present", action="store_true")
    p_do.add_argument("--allow-local-relay-fallback", action="store_true")

    p_mb = sub.add_parser("manual-browse")
    p_mb.add_argument("--home", required=True)
    p_mb.add_argument("--url", required=True)
    p_mb.add_argument("--offset", type=int, default=0)

    p_ir = sub.add_parser("import-relay")
    p_ir.add_argument("--home", required=True)
    p_ir.add_argument("--receipt", required=True)

    p_ab = sub.add_parser("assistant-bridge-run", help="人工诊断专用：经本机只读隔离助手桥执行一条显式请求（不进入自然档）")
    p_ab.add_argument("--home", required=True)
    p_ab.add_argument("--verbatim-text", required=True)
    p_ab.add_argument("--bridge-mode", choices=("offline_snapshot_search", "loopback_http_get"), default="offline_snapshot_search")
    p_ab.add_argument("--query", default="")
    p_ab.add_argument("--url", default="")
    p_ab.add_argument("--task-label", default="manual_cli_diag")

    p_sq = sub.add_parser("search")
    p_sq.add_argument("--home", required=True)
    p_sq.add_argument("--query", required=True)

    p_wk = sub.add_parser("work")
    wk_sub = p_wk.add_subparsers(dest="work_cmd", required=True)
    wc = wk_sub.add_parser("create")
    wc.add_argument("--home", required=True)
    wc.add_argument("--title", required=True)
    wc.add_argument("--body", required=True)
    wr = wk_sub.add_parser("revise")
    wr.add_argument("--home", required=True)
    wr.add_argument("--work-id", required=True)
    wr.add_argument("--title", required=True)
    wr.add_argument("--body", required=True)
    wu = wk_sub.add_parser("undo")
    wu.add_argument("--home", required=True)
    wu.add_argument("--work-id", required=True)
    wu.add_argument("--rev", type=int, required=True)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "status":
        return _cmd_status(args)
    if args.cmd in ("pause", "resume", "stop", "clear-stop"):
        return _cmd_control(args, args.cmd)
    if args.cmd == "serve":
        return _cmd_serve(args)
    if args.cmd == "run-live":
        return _cmd_run_live(args)
    if args.cmd == "pre-publish":
        return _cmd_pre_publish(args)
    if args.cmd == "deploy-preflight":
        from deploy_control import verify_deploy_bundle_preflight

        res = verify_deploy_bundle_preflight(args.bundle, preserve_dir=args.preserve_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 2
    if args.cmd == "deploy-orchestrate-check":
        from deploy_control import orchestrate_remote_diagnostic_session

        res = orchestrate_remote_diagnostic_session(
            bundle_tar=args.bundle,
            preserve_dir=args.preserve_dir,
            session_marker=args.session_marker,
            host_key_policy=args.host_key_policy,
            known_hosts_present=bool(args.known_hosts_present),
            allow_local_relay_fallback=bool(args.allow_local_relay_fallback),
            # Strictly offline check mode: zero SSH, zero VM launch, zero network transfer!
            run_remote_session_fn=None,
            ssh_connector_fn=None,
            remote_stat_fn=None,
            remote_read_cmdline_fn=None,
            remote_kill_fn=None,
            stop_vm_fn=None,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 2
    if args.cmd == "manual-browse":
        return _cmd_manual_browse(args)
    if args.cmd == "import-relay":
        return _cmd_import_relay(args)
    if args.cmd == "assistant-bridge-run":
        rt = IslandInternetRuntime(args.home)
        try:
            bridge = LocalIsolatedReadonlyBridge(rt.store)
            rt.mount_helper_executor(bridge)
            res = rt.submit_operator_manual_request(
                verbatim_text=args.verbatim_text,
                action_params={
                    "bridge_mode": args.bridge_mode,
                    "query": args.query or args.verbatim_text,
                    "url": args.url,
                },
                task_label=args.task_label,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get("status") == "ok" else 2
        finally:
            rt.close()
    if args.cmd == "search":
        return _cmd_search(args)
    if args.cmd == "work":
        return _cmd_work(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
