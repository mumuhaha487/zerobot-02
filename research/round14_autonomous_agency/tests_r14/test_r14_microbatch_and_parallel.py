"""Unit tests for R14 Single-Model Dynamic Micro-Batching & Isolated Parallel Task Runner."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import tempfile
import time
import unittest

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from infra_r14.parallel_task_runner_r14 import (
    IsolatedTaskSpec,
    deterministic_task_seed,
    run_isolated_parallel_tasks,
)
from infra_r14.serve_base_batched_r14 import DynamicMicroBatchCoordinator
import serve_base


class _MockRuntime:
    def __init__(self) -> None:
        self.generate_lock = asyncio.Lock()
        self.model = object()
        self.tokenizer = object()
        self.loaded_model_name = "mock-9b"
        self.default_temperature = 0.0
        self.default_top_p = 1.0
        self.default_repetition_penalty = 1.06
        self.profile_extra_stop_tokens = ()
        self.batches_seen: list[list[str]] = []

    def _generate_sync(self, req: serve_base.CompletionRequest, *, min_new_tokens: int | None = None) -> dict:
        time.sleep(0.03)
        self.batches_seen.append([str(req.prompt)])
        return {
            "id": "m1",
            "model": self.loaded_model_name,
            "choices": [{"index": 0, "text": f"ANS:{req.prompt}", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(str(req.prompt)), "completion_tokens": 5, "total_tokens": len(str(req.prompt)) + 5},
        }


class _TestableBatcher(DynamicMicroBatchCoordinator):
    def _run_compatible_batch_sync(self, batch_items):
        if len(batch_items) == 1:
            return [self.runtime._generate_sync(batch_items[0].req)]
        time.sleep(0.04)
        self.runtime.batches_seen.append([str(it.req.prompt) for it in batch_items])
        return [
            {
                "id": f"mb_{i}",
                "model": self.runtime.loaded_model_name,
                "batch_size_executed": len(batch_items),
                "choices": [{"index": 0, "text": f"ANS:{it.req.prompt}", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(str(it.req.prompt)), "completion_tokens": 5, "total_tokens": len(str(it.req.prompt)) + 5},
            }
            for i, it in enumerate(batch_items)
        ]


class TestMicroBatchAndParallelRunner(unittest.TestCase):
    def test_compatible_batching_no_crosstalk_and_incompatible_split(self) -> None:
        async def _run() -> None:
            rt = _MockRuntime()
            b = _TestableBatcher(rt, max_batch_size=4, batch_wait_ms=25.0)
            # 3 compatible greedy prompts + 1 incompatible T=0.5 prompt submitted concurrently
            r1 = serve_base.CompletionRequest(prompt="P1", max_tokens=20, temperature=0.0, top_p=1.0)
            r2 = serve_base.CompletionRequest(prompt="P2", max_tokens=24, temperature=0.0, top_p=1.0)
            r3 = serve_base.CompletionRequest(prompt="P3", max_tokens=20, temperature=0.0, top_p=1.0)
            r4 = serve_base.CompletionRequest(prompt="P4_HOT", max_tokens=20, temperature=0.5, top_p=0.9)
            out1, out2, out3, out4 = await asyncio.gather(
                b.submit(r1), b.submit(r2), b.submit(r3), b.submit(r4)
            )
            await b.stop()
            # Zero cross-talk: every future receives strictly its OWN answer!
            self.assertEqual(out1["choices"][0]["text"], "ANS:P1")
            self.assertEqual(out2["choices"][0]["text"], "ANS:P2")
            self.assertEqual(out3["choices"][0]["text"], "ANS:P3")
            self.assertEqual(out4["choices"][0]["text"], "ANS:P4_HOT")
            # Compatible 3 prompts coalesced into 1 batch; incompatible T=0.5 ran separately!
            self.assertIn(["P1", "P2", "P3"], rt.batches_seen)
            self.assertIn(["P4_HOT"], rt.batches_seen)

        asyncio.run(_run())

    def test_natural_priority_lane_preempts_offline_queue(self) -> None:
        async def _run() -> None:
            rt = _MockRuntime()
            b = _TestableBatcher(rt, max_batch_size=2, batch_wait_ms=40.0)
            # Occupy GPU lock with 1 request, then enqueue offline + natural
            f0 = asyncio.create_task(b.submit(serve_base.CompletionRequest(prompt="BUSY", max_tokens=20, temperature=0.0)))
            await asyncio.sleep(0.005)
            f_off = asyncio.create_task(b.submit(serve_base.CompletionRequest(prompt="OFFLINE", max_tokens=20, temperature=0.5)))
            f_nat = asyncio.create_task(b.submit(serve_base.CompletionRequest(prompt="NATURAL", max_tokens=20, temperature=0.2), is_natural_priority=True))
            await asyncio.gather(f0, f_off, f_nat)
            await b.stop()
            flat = [p for batch in rt.batches_seen for p in batch]
            self.assertLess(flat.index("NATURAL"), flat.index("OFFLINE"))

        asyncio.run(_run())

    def test_isolated_parallel_tasks_atomic_merge_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            specs = [
                IsolatedTaskSpec(task_id=f"T{i}", payload={"x": i}, rng_seed=deterministic_task_seed("ns", f"T{i}"))
                for i in range(6)
            ]

            def _worker(sp: IsolatedTaskSpec, claim_id: str) -> dict:
                time.sleep(0.02)
                return {"val": sp.payload["x"] * 10, "seed": sp.rng_seed, "claim": claim_id}

            s1 = run_isolated_parallel_tasks(namespace="test_ns", tasks=specs, worker_fn=_worker, work_dir=td, max_workers=3, resume=True)
            self.assertEqual(s1["completed_new"], 6)
            self.assertEqual([r["task_id"] for r in s1["merged_results"]], [f"T{i}" for i in range(6)])
            self.assertEqual([r["result"]["val"] for r in s1["merged_results"]], [0, 10, 20, 30, 40, 50])

            # Second call with resume=True skips all 6 already-persisted shards cleanly!
            s2 = run_isolated_parallel_tasks(namespace="test_ns", tasks=specs, worker_fn=_worker, work_dir=td, max_workers=3, resume=True)
            self.assertEqual(s2["completed_new"], 0)
            self.assertEqual(s2["resumed"], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
