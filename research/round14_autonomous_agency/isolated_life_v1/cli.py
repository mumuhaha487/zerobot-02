"""Chinese console CLI for isolated_life_v1 (schema v2)."""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from backends import DevQwenBackend, FormalYiAdapter, discover_complete_qwen_snapshot
from engine import DEFAULT_INITIAL_BUDGET, DEFAULT_MAX_NEW_TOKENS, IslandEngine, make_runtime_config
from reentry.protocol import load_protocol  # type: ignore (path added by backends)
from store import (
    IslandStore,
    StateMismatchError,
    canonical_sha256,
    default_home_for_backend,
    read_status_readonly,
    refill_budget_standalone,
)

DEFAULT_INTERACTIVE_PACE_MS = 250
MAX_ALLOWED_NEW_TOKENS = 256


def _expected_backend_kind(backend_choice: str) -> str:
    if backend_choice == "formal":
        return "formal_yi15_9b_v18"
    if backend_choice == "dev-cuda":
        return "dev_qwen25_05b_cuda"
    return "dev_qwen25_05b"


def _format_speeches(speeches: list[dict[str, Any]]) -> str:
    if not speeches:
        return "最近真实发言：暂无。"
    lines = ["最近真实发言："]
    stop_labels = {
        "native_eos": "原生结束符(已核词元)",
        "eos": "原生结束符(本地词元命中)",
        "stop": "停止原因未核(服务端stop缺EOS词元证据)",
        "stop_unverified": "停止原因未核(缺EOS词元证据)",
        "stop_string_hit": "命中停止词",
        "forced_stop": "人工/系统强制停止",
        "length": "达长度上限截断",
        "machine_wall_limit": "时间片暂停",
        "disconnect": "断线中断",
        "abort": "明确中止",
        "error": "异常失败",
        "in_flight": "调用中断未完成",
        "context_window_rollover": "上下文窗口滑动",
        "ui_preview_only": "界面预览截断(非完整原文)",
    }
    for ev in speeches:
        raw_txt = ev["output_text"] or ""
        shown = raw_txt.replace("\r", "\\r").replace("\n", "\\n")
        fin_raw = str(ev.get("finish_reason") or "unknown")
        fin_zh = stop_labels.get(fin_raw, f"未知原因({fin_raw})")
        trunc_note = ""
        if fin_raw == "length":
            trunc_note = "（已截断：达长度上限，非自然结束）"
        elif fin_raw in ("stop", "stop_unverified"):
            trunc_note = "（原因未核：仅凭 stop 标记不能判定为原生结束符）"
        elif fin_raw == "stop_string_hit":
            trunc_note = "（非自然结束：命中停止词）"
        elif fin_raw in ("machine_wall_limit", "disconnect", "error", "forced_stop", "abort", "in_flight"):
            trunc_note = f"（未说完：{fin_zh}）"
        elif raw_txt.endswith("\ufffd"):
            trunc_note = "（末尾可能截断：UTF-8 替换符）"
        st_label = {
            "called_nonempty": "有输出",
            "called_direct_end": "直接结束",
            "called_empty_text": "空文本",
            "in_flight_incomplete": "未完成/中断",
            "failed": "失败",
        }.get(str(ev["status"]), str(ev["status"]))
        extra = f" 原话：{shown}{trunc_note}" if shown else ""
        err = f" 错误：{ev['error']}" if ev["error"] else ""
        lines.append(
            f"  #{ev['seq']} 步{ev['step_at']} [{st_label}|停止={fin_zh}({fin_raw})] 写回={ev['writeback_count']} "
            f"预算={ev['budget_before']}->{ev['budget_after']}{extra}{err}"
        )
    return "\n".join(lines)


def _format_status(st: dict[str, Any]) -> str:
    kind = "正式" if st["is_formal"] else "非正式开发联调"
    lines = [
        f"=== 个体状态（{kind} | schema v{st['schema_version']}）===",
        f"存档位置：{st['home']}",
        f"运行号：{st['run_id']} | 后端：{st['backend_kind']}",
        f"步数：{st['step_count']} | 感知：{st['perception_count']} | 唤醒调用：{st['generation_calls_total']}",
        f"预算：剩余 {st['budget_remaining']} / 累计 {st['budget_granted_total']}（已耗 {st['budget_spent']}）",
        f"背景噪声：{'开' if st['noise_enabled'] else '关'} | 故障停呼：{'是' if st['failure_halted'] else '否'} | 调用未完成：{'是' if st['call_in_flight'] else '否'}",
        f"关联记忆M范数：{st['assoc_matrix_fro']:.4f}（段数={st['assoc_episodes_written']}, 质量={st['assoc_mass']:.4f}, 尺度={st['assoc_nbar']:.4f}）",
        f"身份指纹：{st['identity_sha256'][:16]} | 配置指纹：{st['config_sha256'][:16]}",
        _format_speeches(st.get("recent_speeches") or []),
    ]
    if st.get("recent_events"):
        lines.append("最近记录（含静默耗尽/感知）：")
        for ev in st["recent_events"][-4:]:
            lines.append(
                f"  #{ev['seq']} 步{ev['step_at']} [{ev['kind']}/{ev['status']}] 预算={ev['budget_before']}->{ev['budget_after']}"
            )
    return "\n".join(lines)


def _build_backend(args: argparse.Namespace, proto: Any, home: Path) -> Any:
    if args.backend != "formal":
        raise RuntimeError(
            "[POLICY BLOCK] isolated_life_v1 已禁用 dev / dev-cuda (Qwen2.5-0.5B)。"
            "ZeroBot-02 唯一允许底座为 01-ai/Yi-1.5-9B Base (80d5471b1eae28beae33e06eadbd4b48e74d4ce1)。"
        )
    return FormalYiAdapter(
        model_path=args.model_path or "",
        adapter_path=args.adapter_path or "",
        trusted_manifest_path=args.trusted_manifest or "",
        protocol=proto,
        out_dir=home / "_formal_offline_env",
    )


def _print_help() -> None:
    print(
        "用法（仅以 / 开头为命令，事件原文和模型输出绝不当作命令）：\n"
        "  直接输入中文并回车  -> 作为环境事件感知（不强制回复，不扣唤醒预算）\n"
        "  /状态  查看总状态    /发言  查看最近真实发言    /预算  查看预算\n"
        "  /补给 N  增加预算    /恢复  手动解除中断/失败停呼（保留已扣费与记录）\n"
        "  /静默  关背景噪声    /噪声  开背景噪声\n"
        "  /帮助  显示帮助      /退出  保存并退出"
    )


def _halt_hint(engine: IslandEngine) -> str:
    reason = "上次生成未完成/中断" if engine.call_in_flight else "上次生成失败"
    return (
        f"[提示] 检测到{reason}，当前处于停呼状态（已扣预算与原始记录已保留，不会自动重试）。"
        "确认要继续时，请输入 /恢复（或重启时加 --clear-halt）。"
    )


def _validate_args(args: argparse.Namespace) -> None:
    if args.steps is not None and int(args.steps) < 0:
        raise ValueError(f"--steps 不能为负数（当前：{args.steps}）。")
    if not (1 <= int(args.max_new_tokens) <= MAX_ALLOWED_NEW_TOKENS):
        raise ValueError(f"--max-new-tokens 必须在 1 到 {MAX_ALLOWED_NEW_TOKENS} 之间（当前：{args.max_new_tokens}）。")
    if int(args.budget) < 0:
        raise ValueError(f"--budget 不能为负数（当前：{args.budget}）。")
    if args.refill is not None and int(args.refill) <= 0:
        raise ValueError(f"--refill 必须为正整数（当前：{args.refill}）。")
    if not (1 <= int(args.threads) <= 4):
        raise ValueError(f"--threads 必须在 1 到 4 之间（当前：{args.threads}）。")
    if args.pace_ms is not None and int(args.pace_ms) < 0:
        raise ValueError(f"--pace-ms 不能为负数（当前：{args.pace_ms}）。")
    if args.backend == "dev-cuda":
        dev_s = str(args.cuda_device or "").strip().lower()
        if dev_s != "cuda" and not (dev_s.startswith("cuda:") and dev_s[5:].isdigit()):
            raise ValueError(f"--backend dev-cuda 时 --cuda-device 必须为 cuda 或 cuda:N（禁止回退 CPU，当前：{args.cuda_device!r}）。")
        if args.cuda_dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"不支持的 --cuda-dtype：{args.cuda_dtype!r}")


def _run_interactive(engine: IslandEngine, pace_ms: int) -> int:
    if engine.identity["is_formal"]:
        kind = "正式"
    elif engine.identity["backend_kind"] == "dev_qwen25_05b_cuda":
        kind = f"非正式开发联调（本机 Qwen2.5-0.5B CUDA {engine.identity.get('device')} / {engine.identity.get('load_dtype')}）"
    else:
        kind = "非正式开发联调（本机 Qwen2.5-0.5B CPU）"
    print("=" * 60)
    print(f"连续个体控制台 | {kind}")
    print(engine.status_brief())
    print(f"存档：{engine.store.home.resolve()}")
    if engine.failure_halted or engine.call_in_flight:
        print(_halt_hint(engine))
    _print_help()
    print("=" * 60)

    cmd_q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        while True:
            try:
                line = sys.stdin.readline()
            except Exception:
                cmd_q.put(None)
                return
            if line == "":
                cmd_q.put(None)
                return
            cmd_q.put(line.rstrip("\r\n"))

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    pace_sec = max(0.0, float(pace_ms) / 1000.0)
    try:
        while True:
            while True:
                try:
                    raw = cmd_q.get_nowait()
                except queue.Empty:
                    break
                if raw is None:
                    print("\n输入结束，正在保存并退出...")
                    return 0
                if not raw.strip():
                    continue
                if raw.startswith("/"):
                    parts = raw.strip().split()
                    cmd = parts[0].lower()
                    if cmd in ("/退出", "/quit", "/exit"):
                        print("正在保存并退出...")
                        return 0
                    if cmd in ("/状态", "/status"):
                        engine.checkpoint()
                        print(_format_status(read_status_readonly(engine.store.home, expected_backend_kind=engine.identity["backend_kind"])))
                    elif cmd in ("/发言", "/speeches"):
                        engine.checkpoint()
                        st = read_status_readonly(engine.store.home, expected_backend_kind=engine.identity["backend_kind"])
                        print(_format_speeches(st.get("recent_speeches") or []))
                    elif cmd in ("/预算", "/budget"):
                        print(f"预算：剩余 {engine.budget_remaining} / 累计 {engine.budget_granted_total}（已耗 {engine.budget_spent}）")
                    elif cmd in ("/补给", "/refill"):
                        if len(parts) != 2 or not parts[1].isdigit() or int(parts[1]) <= 0:
                            print("[提示] 用法：/补给 正整数（例如 /补给 4）")
                        else:
                            try:
                                bal = engine.refill(int(parts[1]))
                                print(f"已补给 {parts[1]}，当前剩余预算：{bal}")
                            except Exception as exc:
                                print(f"[补给未执行] {type(exc).__name__}: {exc}")
                    elif cmd in ("/恢复", "/resume"):
                        try:
                            cleared = engine.clear_halt_manual()
                            if cleared:
                                print("已手动解除停呼；已扣预算与原始未完成/失败记录均已保留，不会自动重放。")
                            else:
                                print("当前没有挂起的停呼状态，无需恢复。")
                        except Exception as exc:
                            print(f"[恢复未执行] {type(exc).__name__}: {exc}")
                    elif cmd in ("/静默", "/nonoise"):
                        engine.set_noise(False)
                        print("已关闭背景噪声并持久化。")
                    elif cmd in ("/噪声", "/noise"):
                        engine.set_noise(True)
                        print("已开启背景噪声并持久化。")
                    elif cmd in ("/帮助", "/help"):
                        _print_help()
                    else:
                        print(f"[提示] 未知命令：{cmd}（输入 /帮助 查看）")
                else:
                    try:
                        engine.ingest_event(raw)
                    except Exception as exc:
                        print(f"[输入未接受，程序继续运行] {type(exc).__name__}: {exc}")

            engine.step_once()
            if engine.step_count % 1000 == 0:
                print(engine.status_brief())
            if pace_sec > 0.0:
                time.sleep(pace_sec)
    except KeyboardInterrupt:
        if engine.was_interrupted_in_flight:
            print(
                "\n[中断] 本次生成被 Ctrl+C 打断：已保留预扣预算和“未完成/中断”记录，未提交部分写回。"
                "下次启动会自动停呼，确认后可输入 /恢复（或加 --clear-halt）手动继续。"
            )
        else:
            print("\n收到退出信号，正在安全保存并退出...")
        return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="独立连续个体中文控制台（schema v2）")
    ap.add_argument("--backend", choices=("dev", "dev-cuda", "formal"), default="dev", help="dev=CPU 开发；dev-cuda=严格 CUDA 开发（禁回退）；formal=Yi-1.5-9B NF4+v18")
    ap.add_argument("--cuda-device", default="cuda:0", help="仅 --backend dev-cuda 使用（如 cuda:0）")
    ap.add_argument("--cuda-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16", help="仅 --backend dev-cuda 使用")
    ap.add_argument("--home", default=None, help="存档目录（未指定时 dev 与 formal 各自使用仓库外独立默认目录）")
    ap.add_argument("--model-path", default=None, help="显式底座模型本地目录（formal 必填；dev 可选覆盖）")
    ap.add_argument("--adapter-path", default=None, help="显式适配器本地目录（formal 必填）")
    ap.add_argument("--trusted-manifest", default=None, help="正式外部可信 SHA-256 清单 JSON（formal 必填）")
    ap.add_argument("--new", action="store_true", help="新建个体存档（若已存在则拒绝覆盖）")
    ap.add_argument("--status", action="store_true", help="只读查看状态与最近发言（不加载模型，校验后端身份）")
    ap.add_argument("--refill", type=int, default=None, help="明确补给 N 次预算（不加载模型，校验后端身份）")
    ap.add_argument("--event", action="append", default=[], help="非交互注入中文环境事件原文（可重复）")
    ap.add_argument("--event-id", action="append", default=[], help="可选幂等事件 ID（与 --event 一一对应）")
    ap.add_argument("--steps", type=int, default=None, help="非交互运行恰好 N 步后保存退出")
    noise_grp = ap.add_mutually_exclusive_group()
    noise_grp.add_argument("--noise", action="store_true", help="显式开启并持久化背景噪声")
    noise_grp.add_argument("--no-noise", action="store_true", help="显式关闭并持久化背景噪声")
    ap.add_argument("--budget", type=int, default=DEFAULT_INITIAL_BUDGET, help="新建个体时的初始唤醒预算")
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="每次唤醒生成的最大 token 数")
    ap.add_argument("--threads", type=int, default=4, help="CPU 线程数上限（1-4）")
    ap.add_argument("--pace-ms", type=int, default=None, help="交互步进节流毫秒（默认交互 250，有限步 0）")
    ap.add_argument("--clear-halt", action="store_true", help="排查故障或中断后显式解除停呼")
    ap.add_argument("--json", action="store_true", help="非交互模式输出紧凑 JSON")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_args(args)
    home = Path(args.home) if args.home else default_home_for_backend(args.backend)
    exp_kind = _expected_backend_kind(args.backend)
    noise_override: bool | None = True if args.noise else (False if args.no_noise else None)

    if args.refill is not None:
        res = refill_budget_standalone(home, args.refill, expected_backend_kind=exp_kind)
        if args.json:
            print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        else:
            print(f"已补给 {res['delta']}，当前剩余预算：{res['budget_remaining']}（累计 {res['budget_granted_total']}）")
        return 0

    if args.status:
        st = read_status_readonly(home, expected_backend_kind=exp_kind)
        if args.json:
            print(json.dumps(st, ensure_ascii=False, indent=2))
        else:
            print(_format_status(st))
        return 0

    # Acquire exclusive writer lock and precheck DB/schema/overwrite/identity/config BEFORE loading model weights.
    store = IslandStore(home)
    store.open_and_lock()
    try:
        saved = store.precheck_before_model_load(create_new=bool(args.new), expected_backend_kind=exp_kind)
        proto = load_protocol()
        if saved is not None:
            exp_cfg_sha = canonical_sha256(make_runtime_config(proto, max_new_tokens=args.max_new_tokens))
            if saved["config_sha256"] != exp_cfg_sha:
                raise StateMismatchError(
                    f"运行配置不匹配，拒绝续接（未加载模型）：存档 {saved['config_sha256'][:12]} != 当前 {exp_cfg_sha[:12]}。"
                )
        backend = _build_backend(args, proto, home)

        non_interactive = bool(args.event) or (args.steps is not None)
        pace_ms = (0 if non_interactive else DEFAULT_INTERACTIVE_PACE_MS) if args.pace_ms is None else max(0, int(args.pace_ms))

        def _emit(msg: str) -> None:
            if not args.json:
                print(msg, flush=True)

        engine = IslandEngine(
            store=store,
            backend=backend,
            proto=proto,
            max_new_tokens=args.max_new_tokens,
            noise_override=noise_override,
            create_new=bool(args.new),
            initial_budget=int(args.budget),
            clear_halt=bool(args.clear_halt),
            on_notice=_emit,
        )
        try:
            if non_interactive:
                if (engine.failure_halted or engine.call_in_flight) and not args.json:
                    print(_halt_hint(engine))
                results_events = []
                for idx, txt in enumerate(args.event):
                    eid = args.event_id[idx] if idx < len(args.event_id) else None
                    results_events.append(engine.ingest_event(txt, event_id=eid))
                wake_results = []
                n_steps = int(args.steps) if args.steps is not None else 0
                for _ in range(n_steps):
                    r = engine.step_once()
                    if r.get("event"):
                        wake_results.append(r)
                engine.checkpoint()
                if args.json:
                    print(json.dumps({
                        "ok": True,
                        "run_id": engine.run_id,
                        "backend_kind": engine.identity["backend_kind"],
                        "is_formal": engine.identity["is_formal"],
                        "step_count": engine.step_count,
                        "perception_count": engine.perception_count,
                        "generation_calls_total": engine.generation_calls_total,
                        "budget_remaining": engine.budget_remaining,
                        "noise_enabled": engine.noise_enabled,
                        "assoc_matrix_fro": float(np.linalg.norm(engine.assoc_matrix)),
                        "assoc_episodes_written": engine.assoc_episodes_written,
                        "events_ingested": results_events,
                        "wake_results": wake_results,
                    }, ensure_ascii=False))
                else:
                    print(engine.status_brief())
                return 0
            return _run_interactive(engine, pace_ms=pace_ms)
        finally:
            engine.checkpoint()
    finally:
        store.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
