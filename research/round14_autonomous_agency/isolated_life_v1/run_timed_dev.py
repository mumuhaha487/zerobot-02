"""Timed offline observation runner for the isolated Qwen2.5-0.5B dev individual.

Strictly starts the monotonic clock AFTER model loading succeeds, enforces
explicit pacing (resource throttle only, not a speech timer), never auto-refills
budget, never forces speech, refuses to overwrite/reuse existing archives, stops
without retrying on failure, and writes an atomic verifiable summary JSON.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from backends import DevQwenBackend, discover_complete_qwen_snapshot
from engine import DEFAULT_INITIAL_BUDGET, DEFAULT_MAX_NEW_TOKENS, IslandEngine
from reentry.protocol import load_protocol  # type: ignore
from store import (
    ArchiveExistsError,
    IslandStore,
    default_home_for_backend,
    read_status_readonly,
    utc_now,
)

MAX_ALLOWED_NEW_TOKENS = 256


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _auto_fresh_home(backend_choice: str) -> Path:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return default_home_for_backend(backend_choice) / f"timed_{stamp}"


def _build_dev_backend(args: argparse.Namespace, home: Path) -> DevQwenBackend:
    snap = discover_complete_qwen_snapshot(args.model_path)
    if args.backend == "dev-cuda":
        return DevQwenBackend(
            snap,
            threads=args.threads,
            hf_cache_dir=home / "_hf_offline_env",
            device=args.cuda_device,
            cuda_dtype=args.cuda_dtype,
        )
    return DevQwenBackend(snap, threads=args.threads, hf_cache_dir=home / "_hf_offline_env", device="cpu")


def _next_report_time(t_start: float, now: float, report_every: float) -> float:
    elapsed = max(0.0, now - t_start)
    ratio = elapsed / report_every
    if not math.isfinite(ratio):
        return math.inf
    try:
        nxt = t_start + (math.floor(ratio) + 1) * report_every
    except OverflowError:
        return math.inf
    if not math.isfinite(nxt) or nxt <= now:
        return math.inf
    return nxt


def _validate_args(args: argparse.Namespace) -> None:
    dur = float(args.duration_seconds)
    if not math.isfinite(dur) or dur <= 0.0:
        raise ValueError(f"--duration-seconds 必须为正有限数（当前：{args.duration_seconds}）。")
    if int(args.pace_ms) < 0:
        raise ValueError(f"--pace-ms 不能为负数（当前：{args.pace_ms}）。")
    rep = float(args.report_every_seconds)
    if not math.isfinite(rep) or rep <= 0.0:
        raise ValueError(f"--report-every-seconds 必须为正有限数（当前：{args.report_every_seconds}）。")
    if not (1 <= int(args.max_new_tokens) <= MAX_ALLOWED_NEW_TOKENS):
        raise ValueError(f"--max-new-tokens 必须在 1 到 {MAX_ALLOWED_NEW_TOKENS} 之间。")
    if int(args.budget) < 0:
        raise ValueError("--budget 不能为负数。")
    if not (1 <= int(args.threads) <= 4):
        raise ValueError("--threads 必须在 1 到 4 之间。")
    if args.backend == "dev-cuda":
        ds = str(args.cuda_device or "").strip().lower()
        if ds != "cuda" and not (ds.startswith("cuda:") and ds[5:].isdigit()):
            raise ValueError(f"--backend dev-cuda 时 --cuda-device 必须为 cuda 或 cuda:N（禁止回退 CPU，当前：{args.cuda_device!r}）。")
        if args.cuda_dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"不支持的 --cuda-dtype：{args.cuda_dtype!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="独立开发个体定时离线观察入口（仅全新存档，不自动补给）")
    ap.add_argument("--backend", choices=("dev-cuda", "dev"), default="dev-cuda", help="dev-cuda=严格本机 CUDA（默认，禁回退）；dev=本机 CPU")
    ap.add_argument("--home", default=None, help="必须为尚未使用的全新目录（省略则在对应默认根下建时间戳子目录）")
    ap.add_argument("--duration-seconds", type=float, default=7200.0, help="模型加载成功后按单调时钟运行的真实秒数（默认 7200）")
    ap.add_argument("--pace-ms", type=int, default=250, help="每步节流毫秒（仅限资源，非发言定时器；默认 250）")
    ap.add_argument("--report-every-seconds", type=float, default=60.0, help="定期输出简短进度的间隔秒数（默认 60）")
    ap.add_argument("--event", action="append", default=[], help="可选初始外部中文事件（默认空，不强制）")
    ap.add_argument("--event-id", action="append", default=[], help="可选幂等事件 ID")
    ap.add_argument("--budget", type=int, default=DEFAULT_INITIAL_BUDGET, help="初始唤醒预算（默认 4，不自动补给）")
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="每次唤醒生成上限（1..256，默认 24）")
    ap.add_argument("--threads", type=int, default=4, help="CPU 线程上限（1..4）")
    ap.add_argument("--no-noise", action="store_true", help="关闭无内容背景噪声")
    ap.add_argument("--model-path", default=None, help="可选覆盖本地完整 Qwen2.5-0.5B-Instruct 目录")
    ap.add_argument("--cuda-device", default="cuda:0", help="仅 dev-cuda 使用")
    ap.add_argument("--cuda-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16", help="仅 dev-cuda 使用")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_args(args)
    home = Path(args.home) if args.home else _auto_fresh_home(args.backend)
    summary_path = home / "timed_summary.json"
    db_path = home / "island.sqlite3"
    if db_path.exists() or summary_path.exists():
        raise ArchiveExistsError(f"定时观察要求全新独立存档，拒绝覆盖或重用：{home}")

    exp_kind = "dev_qwen25_05b_cuda" if args.backend == "dev-cuda" else "dev_qwen25_05b"
    store = IslandStore(home)
    store.open_and_lock()
    try:
        store.precheck_before_model_load(create_new=True, expected_backend_kind=exp_kind)
        proto = load_protocol()
        print(f"[timed] 正在加载模型（backend={args.backend}，未开始计时）...", flush=True)
        backend = _build_dev_backend(args, home)

        engine = IslandEngine(
            store=store,
            backend=backend,
            proto=proto,
            max_new_tokens=args.max_new_tokens,
            noise_override=not bool(args.no_noise),
            create_new=True,
            initial_budget=int(args.budget),
            on_notice=lambda msg: print(msg, flush=True),
        )

        # Monotonic clock starts strictly AFTER model load and archive init succeeded.
        t_start = time.monotonic()
        t_deadline = t_start + float(args.duration_seconds)
        t_next_report = t_start + float(args.report_every_seconds)
        wall_start = utc_now()
        pace_sec = max(0.0, float(args.pace_ms) / 1000.0)

        counts = {
            "steps_run": 0,
            "silent_no_spike": 0,
            "spike_steps": 0,
            "called_nonempty": 0,
            "called_direct_end": 0,
            "called_empty_text": 0,
            "not_called_budget_exhausted": 0,
            "not_called_halted_after_failure": 0,
            "failed": 0,
            "writeback_tokens_total": 0,
        }
        first_gen_utc: str | None = None
        last_gen_utc: str | None = None
        first_gen_elapsed: float | None = None
        last_gen_elapsed: float | None = None
        stop_reason = "deadline_reached"
        error_detail = ""
        cuda_peak_seen = None

        cuda_load_mb = getattr(backend, "cuda_allocated_after_load_mb", None)
        cuda_load_extra = f" | 加载后显存={cuda_load_mb:.2f}MB" if isinstance(cuda_load_mb, (int, float)) else ""
        print(
            f"[timed] 开始计时：{wall_start} | 目标={args.duration_seconds}s | 节流={args.pace_ms}ms | "
            f"后端={engine.identity['backend_kind']} | 运行号={engine.run_id} | 存档={home.resolve()}{cuda_load_extra}",
            flush=True,
        )

        def _record_cuda_peak() -> None:
            nonlocal cuda_peak_seen
            if hasattr(backend, "cuda_stats"):
                cs = backend.cuda_stats()
                if cs is not None:
                    pm = cs.get("max_memory_allocated_mb")
                    if isinstance(pm, (int, float)):
                        cuda_peak_seen = pm if cuda_peak_seen is None else max(cuda_peak_seen, pm)

        try:
            init_ok = True
            try:
                for idx, txt in enumerate(args.event):
                    eid = args.event_id[idx] if idx < len(args.event_id) else None
                    engine.ingest_event(txt, event_id=eid)
            except Exception as exc:
                counts["failed"] += 1
                stop_reason = "runtime_failure_halted"
                error_detail = f"initial_event_failed: {type(exc).__name__}: {exc}"
                print(f"[timed] 初始事件处理失败，已封存退出（不继续运行）：{error_detail}", flush=True)
                init_ok = False

            if init_ok and args.event:
                _record_cuda_peak()

            while init_ok:
                now_m = time.monotonic()
                if now_m >= t_deadline:
                    break
                step_t0 = now_m
                try:
                    r = engine.step_once()
                except Exception as exc:
                    counts["failed"] += 1
                    stop_reason = "runtime_failure_halted"
                    error_detail = f"{type(exc).__name__}: {exc}"
                    print(f"[timed] 运行异常已停止（不重试）：{error_detail}", flush=True)
                    break

                counts["steps_run"] += 1
                had_event = bool(r.get("event"))
                if not had_event:
                    counts["silent_no_spike"] += 1
                else:
                    counts["spike_steps"] += 1
                    st = str(r.get("status") or "")
                    if st in counts:
                        counts[st] += 1
                    if st in ("called_nonempty", "called_direct_end", "called_empty_text"):
                        now_utc = utc_now()
                        el = round(time.monotonic() - t_start, 3)
                        if first_gen_utc is None:
                            first_gen_utc = now_utc
                            first_gen_elapsed = el
                        last_gen_utc = now_utc
                        last_gen_elapsed = el
                        counts["writeback_tokens_total"] += int(r.get("writeback_count") or 0)
                    _record_cuda_peak()
                    if st == "failed":
                        stop_reason = "runtime_failure_halted"
                        error_detail = "model_call_failed_halted"
                        print("[timed] 检测到模型调用失败，已保留现场并停止（不刷重试）。", flush=True)
                        break

                now_after = time.monotonic()
                if now_after >= t_next_report:
                    el = now_after - t_start
                    extra = f" peakVRAM={cuda_peak_seen:.1f}MB" if cuda_peak_seen is not None else ""
                    print(
                        f"[timed] {el:.1f}/{args.duration_seconds:.0f}s 步={counts['steps_run']} "
                        f"无放电={counts['silent_no_spike']} 放电步={counts['spike_steps']} "
                        f"生成={counts['called_nonempty']} "
                        f"直止={counts['called_direct_end']} 空={counts['called_empty_text']} "
                        f"耗尽阻={counts['not_called_budget_exhausted']} 失败={counts['failed']} "
                        f"预算={engine.budget_remaining}/{engine.budget_granted_total} "
                        f"M={float(np.linalg.norm(engine.assoc_matrix)):.2f}{extra}",
                        flush=True,
                    )
                    t_next_report = _next_report_time(t_start, now_after, float(args.report_every_seconds))

                if pace_sec > 0.0:
                    rem_step = (step_t0 + pace_sec) - time.monotonic()
                    rem_total = t_deadline - time.monotonic()
                    wait_s = min(rem_step, rem_total)
                    if wait_s > 0.0:
                        time.sleep(wait_s)
        except KeyboardInterrupt:
            stop_reason = "interrupted_ctrl_c"
            print("\n[timed] 收到 Ctrl+C，正在封存汇总并退出...", flush=True)
        finally:
            engine.checkpoint()

        elapsed_total = round(time.monotonic() - t_start, 3)
        wall_end = utc_now()
        ro = read_status_readonly(home, expected_backend_kind=exp_kind)
        cuda_final = backend.cuda_stats() if hasattr(backend, "cuda_stats") else None
        if cuda_final is not None and cuda_peak_seen is not None:
            cuda_final["observed_max_memory_allocated_mb"] = cuda_peak_seen

        summary = {
            "run_id": engine.run_id,
            "is_formal": False,
            "backend_kind": engine.identity["backend_kind"],
            "stop_reason": stop_reason,
            "error_detail": error_detail,
            "wall_start_utc": wall_start,
            "wall_end_utc": wall_end,
            "target_duration_seconds": float(args.duration_seconds),
            "actual_elapsed_monotonic_seconds": elapsed_total,
            "pace_ms": int(args.pace_ms),
            "noise_enabled": bool(engine.noise_enabled),
            "identity_sha256": ro["identity_sha256"],
            "config_sha256": ro["config_sha256"],
            "model_identity": {
                k: engine.identity.get(k)
                for k in (
                    "model_type", "hidden_size", "num_hidden_layers", "vocab_size",
                    "load_dtype", "device", "param_dtypes", "cuda_device_name",
                    "cuda_total_mem_mb", "files_sha256",
                    "torch_version", "transformers_version",
                )
                if k in engine.identity
            },
            "cuda_telemetry": cuda_final,
            "counts": counts,
            "perception_count": ro["perception_count"],
            "first_gen_utc": first_gen_utc,
            "last_gen_utc": last_gen_utc,
            "first_gen_elapsed_sec": first_gen_elapsed,
            "last_gen_elapsed_sec": last_gen_elapsed,
            "budget": {
                "initial": int(args.budget),
                "remaining": ro["budget_remaining"],
                "spent": ro["budget_spent"],
                "granted_total": ro["budget_granted_total"],
            },
            "failure_halted": ro["failure_halted"],
            "call_in_flight": ro["call_in_flight"],
            "assoc_matrix_fro_end": ro["assoc_matrix_fro"],
            "assoc_episodes_written_end": ro["assoc_episodes_written"],
            "archive_db_file": "island.sqlite3",
            "summary_file": "timed_summary.json",
        }
        _write_json_atomic(summary_path, summary)
        print(
            f"[timed] 已封存退出：{stop_reason} | 用时={elapsed_total}s | 步={counts['steps_run']} | "
            f"生成={counts['called_nonempty']} | 耗尽阻={counts['not_called_budget_exhausted']} | "
            f"失败={counts['failed']} | 预算={ro['budget_remaining']}/{ro['budget_granted_total']} | "
            f"汇总={summary_path.resolve()}",
            flush=True,
        )
        return 0 if stop_reason == "deadline_reached" else 1
    finally:
        store.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
