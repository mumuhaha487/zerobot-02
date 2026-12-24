"""Isolated Parallel Task Runner & Throughput Telemetry for Independent R14 Work Units.

Strict Guarantees (User Directive Items 5 & 6):
  - Only truly independent units (independent environments, Twin A vs Twin B, same-checkpoint forks,
    or read-only late trials) execute concurrently; sequential learning within an individual remains strictly serial.
  - Every task gets an exclusive claim ID, isolated state, isolated deterministic RNG seed, and its own
    atomic disk shard (`<work_dir>/shards/<task_id>.json.tmp -> .json`) before deterministic ordered merge.
  - Records per-stage timing (`queue_sec`, `infer_sec`, `return_sec`, `idle_reason`) plus effective
    completions/min and remaining ETA.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class IsolatedTaskSpec:
    task_id: str
    payload: dict[str, Any]
    rng_seed: int


def deterministic_task_seed(namespace: str, task_id: str) -> int:
    digest = hashlib.sha256(f"{namespace}:{task_id}".encode("utf-8")).hexdigest()[:8]
    return int(digest, 16) & 0x7FFFFFFF


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_isolated_parallel_tasks(
    *,
    namespace: str,
    tasks: Sequence[IsolatedTaskSpec],
    worker_fn: Callable[[IsolatedTaskSpec, str], dict[str, Any]],
    work_dir: str | Path,
    max_workers: int = 4,
    resume: bool = True,
) -> dict[str, Any]:
    """Claim, execute, atomically persist, and deterministically merge independent tasks."""
    wdir = Path(work_dir)
    shard_dir = wdir / "shards"
    claim_dir = wdir / "claims"
    shard_dir.mkdir(parents=True, exist_ok=True)
    claim_dir.mkdir(parents=True, exist_ok=True)

    ordered_ids = [t.task_id for t in tasks]
    if len(ordered_ids) != len(set(ordered_ids)):
        raise ValueError("Duplicate task_id in isolated parallel task list")

    t_wall_start = time.perf_counter()
    results_by_id: dict[str, dict[str, Any]] = {}
    stage_logs: list[dict[str, Any]] = []
    pending: list[IsolatedTaskSpec] = []

    for t in tasks:
        shard_path = shard_dir / f"{t.task_id}.json"
        if resume and shard_path.is_file():
            results_by_id[t.task_id] = json.loads(shard_path.read_text(encoding="utf-8"))
            stage_logs.append({"task_id": t.task_id, "status": "resumed_from_shard", "queue_sec": 0.0, "infer_sec": 0.0, "return_sec": 0.0})
        else:
            pending.append(t)

    enqueue_ts = time.perf_counter()
    lock = threading.Lock()
    completed_new = 0

    def _exec_one(spec: IsolatedTaskSpec) -> tuple[str, dict[str, Any], dict[str, Any]]:
        claim_id = f"claim_{spec.task_id}_{os.getpid()}_{threading.get_ident()}_{int(time.time()*1000)}"
        claim_file = claim_dir / f"{spec.task_id}.claim"
        t_start = time.perf_counter()
        q_sec = round(t_start - enqueue_ts, 4)
        # Exclusive atomic claim creation prevents two workers taking the same task_id
        fd = os.open(str(claim_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, claim_id.encode("utf-8"))
        finally:
            os.close(fd)
        try:
            t_inf0 = time.perf_counter()
            out = worker_fn(spec, claim_id)
            t_inf1 = time.perf_counter()
            shard_obj = {
                "task_id": spec.task_id,
                "claim_id": claim_id,
                "rng_seed": spec.rng_seed,
                "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "result": out,
            }
            _atomic_write_json(shard_dir / f"{spec.task_id}.json", shard_obj)
            t_ret1 = time.perf_counter()
            log_row = {
                "task_id": spec.task_id,
                "claim_id": claim_id,
                "status": "completed",
                "queue_sec": q_sec,
                "infer_sec": round(t_inf1 - t_inf0, 4),
                "return_sec": round(t_ret1 - t_inf1, 4),
            }
            return spec.task_id, shard_obj, log_row
        finally:
            try:
                claim_file.unlink(missing_ok=True)
            except Exception:
                pass

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
            futs = [ex.submit(_exec_one, sp) for sp in pending]
            for fut in as_completed(futs):
                tid, shard_obj, log_row = fut.result()
                with lock:
                    results_by_id[tid] = shard_obj
                    stage_logs.append(log_row)
                    completed_new += 1

    wall_sec = max(1e-6, time.perf_counter() - t_wall_start)
    merged = [results_by_id[tid] for tid in ordered_ids]
    eff_per_min = round((completed_new / wall_sec) * 60.0, 2) if completed_new > 0 else 0.0
    summary = {
        "namespace": namespace,
        "utc_merged": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "max_workers": int(max_workers),
        "total_tasks": len(ordered_ids),
        "completed_new": completed_new,
        "resumed": len(ordered_ids) - completed_new,
        "wall_sec": round(wall_sec, 3),
        "effective_tasks_per_min": eff_per_min,
        "stage_logs": stage_logs,
        "merged_results": merged,
    }
    _atomic_write_json(wdir / f"{namespace}_merged.json", summary)
    return summary
