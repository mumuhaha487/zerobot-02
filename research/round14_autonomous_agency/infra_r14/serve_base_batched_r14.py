"""Independent Dynamic Micro-Batching Wrapper over `colab/serve_base.py` for Round 14.

Strict Engineering & Scientific Invariants (User Directive Item 4):
  - Single model instance + single `/v1/completions` generation entrypoint (NEVER spawns dual models,
    NEVER deletes `generate_lock` unsafely!).
  - Coalesces concurrent compatible `/v1/completions` requests arriving within a brief micro-window
    (`batch_wait_ms`, default 25ms) up to `max_batch_size` (tested at 1, 2, 4, optionally 8).
  - Strict compatibility key: `(adapter_slot, temperature, top_p, repetition_penalty, no_repeat_ngram_size,
    min_new_tokens, tuple(stop_list))` plus greedy-safe batching (`T==0.0` or explicit stochastic batching).
    Incompatible params NEVER share a GPU forward pass.
  - Per-request isolated decoding & accounting: each item in a batch gets its OWN exact `prompt_tokens`,
    `completion_tokens`, individual `max_tokens` clamp, individual `StopSequenceCriteria` stop length,
    individual `trim_stop_sequences`, and individual OpenAI completion JSON returned strictly to its own
    waiting `asyncio.Future` (zero cross-request bleed!).
  - Natural-priority fast lane: requests with header `X-ZeroBot-Priority: natural` jump to the front of
    the queue and flush immediately (`0ms` coalescing delay) so persistent natural observation is NEVER starved!
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import time
from typing import Any
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status

# Ensure parent repo's `colab/serve_base.py` is importable cleanly
_REPO_ROOT = Path(__file__).resolve().parents[3]
for _cand in (_REPO_ROOT / "colab", Path("/content/work/colab"), Path(r"D:\project\zerobot-02\colab")):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import serve_base  # type: ignore[import-not-found]


@dataclass
class _PendingItem:
    req: serve_base.CompletionRequest
    compat_key: tuple[Any, ...]
    priority: int  # 0 = natural high priority, 1 = normal offline batch
    enqueued_at: float
    future: asyncio.Future[dict[str, Any]]
    stop_list: list[str]
    eff_temp: float
    eff_top_p: float
    eff_rep: float
    eff_ngram: int
    eff_min_new: int | None
    requested_max_tokens: int


class DynamicMicroBatchCoordinator:
    """Single-model dynamic micro-batcher holding `runtime.generate_lock` strictly for one batched GPU pass."""

    def __init__(
        self,
        runtime: serve_base.BaseModelRuntime,
        *,
        max_batch_size: int = 4,
        batch_wait_ms: float = 25.0,
    ) -> None:
        self.runtime = runtime
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_wait_ms = max(0.0, float(batch_wait_ms))
        self._queue: list[_PendingItem] = []
        self._wakeup = asyncio.Event()
        self._worker_task: asyncio.Task[None] | None = None
        self._closed = False
        self.stats: dict[str, Any] = {
            "configured_max_batch_size": self.max_batch_size,
            "configured_batch_wait_ms": self.batch_wait_ms,
            "total_requests": 0,
            "total_batches": 0,
            "max_batch_size_seen": 0,
            "natural_priority_requests": 0,
            "sum_queue_wait_ms": 0.0,
            "sum_infer_ms": 0.0,
        }

    def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._closed = False
            self._worker_task = asyncio.create_task(self._dispatch_loop())

    async def stop(self) -> None:
        self._closed = True
        self._wakeup.set()
        if self._worker_task is not None:
            try:
                await self._worker_task
            except Exception:
                pass

    def _resolve_params(self, req: serve_base.CompletionRequest) -> tuple[tuple[Any, ...], list[str], float, float, float, int, int | None]:
        rt = self.runtime
        if req.stop is None:
            stop_list = serve_base._filter_active_stop_sequences(
                [*serve_base.EFFECTIVE_STOP_SEQUENCES, *rt.profile_extra_stop_tokens]
            )
        elif isinstance(req.stop, str):
            base_stops = [req.stop] if req.stop else []
            stop_list = serve_base._filter_active_stop_sequences([*base_stops, *rt.profile_extra_stop_tokens])
        else:
            base_stops = [s for s in req.stop if s]
            stop_list = serve_base._filter_active_stop_sequences([*base_stops, *rt.profile_extra_stop_tokens])

        eff_temp = (
            float(req.temperature)
            if "temperature" in req.model_fields_set
            else float(rt.default_temperature if rt.default_temperature is not None else req.temperature)
        )
        eff_top_p = (
            float(req.top_p)
            if "top_p" in req.model_fields_set
            else float(rt.default_top_p if rt.default_top_p is not None else req.top_p)
        )
        eff_rep = (
            float(req.repetition_penalty)
            if "repetition_penalty" in req.model_fields_set
            else float(rt.default_repetition_penalty if rt.default_repetition_penalty is not None else req.repetition_penalty)
        )
        eff_ngram = int(req.no_repeat_ngram_size) if "no_repeat_ngram_size" in req.model_fields_set else serve_base.DEFAULT_NO_REPEAT_NGRAM_SIZE
        eff_min_new = int(req.min_new_tokens) if (req.min_new_tokens is not None and int(req.min_new_tokens) > 0) else None
        slot_key = str(req.adapter or "soul").strip() or "soul"
        # Group strictly compatible parameters (and keep max_tokens within 2x bucket so short calls never wait on huge ones)
        mt = int(req.max_tokens)
        mt_bucket = 32 if mt <= 32 else (64 if mt <= 64 else (128 if mt <= 128 else 256))
        compat_key = (slot_key, round(eff_temp, 4), round(eff_top_p, 4), round(eff_rep, 4), eff_ngram, eff_min_new, mt_bucket, tuple(stop_list))
        return compat_key, stop_list, eff_temp, eff_top_p, eff_rep, eff_ngram, eff_min_new

    async def submit(self, req: serve_base.CompletionRequest, *, is_natural_priority: bool = False) -> dict[str, Any]:
        # Already-batched prompt list or batch_size==1 bypasses coalescing cleanly while still honoring generate_lock
        if isinstance(req.prompt, list) or self.max_batch_size <= 1:
            t0 = time.perf_counter()
            res = await self.runtime.complete(req, min_new_tokens=req.min_new_tokens)
            self.stats["total_requests"] += 1
            self.stats["total_batches"] += 1
            self.stats["max_batch_size_seen"] = max(self.stats["max_batch_size_seen"], 1)
            self.stats["sum_infer_ms"] += (time.perf_counter() - t0) * 1000.0
            if is_natural_priority:
                self.stats["natural_priority_requests"] += 1
            return res

        self.start()
        compat_key, stop_list, eff_temp, eff_top_p, eff_rep, eff_ngram, eff_min_new = self._resolve_params(req)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        item = _PendingItem(
            req=req,
            compat_key=compat_key,
            priority=0 if is_natural_priority else 1,
            enqueued_at=time.perf_counter(),
            future=fut,
            stop_list=stop_list,
            eff_temp=eff_temp,
            eff_top_p=eff_top_p,
            eff_rep=eff_rep,
            eff_ngram=eff_ngram,
            eff_min_new=eff_min_new,
            requested_max_tokens=int(req.max_tokens),
        )
        if is_natural_priority:
            self.stats["natural_priority_requests"] += 1
            # Insert ahead of all normal-priority requests (FIFO among natural requests)
            ins_idx = 0
            while ins_idx < len(self._queue) and self._queue[ins_idx].priority == 0:
                ins_idx += 1
            self._queue.insert(ins_idx, item)
        else:
            self._queue.append(item)
        self._wakeup.set()
        return await fut

    def _run_compatible_batch_sync(self, batch_items: list[_PendingItem]) -> list[dict[str, Any]]:
        """Execute ONE left-padded batched forward pass over strictly compatible prompts and slice per-request cleanly."""
        if len(batch_items) == 1:
            return [self.runtime._generate_sync(batch_items[0].req, min_new_tokens=batch_items[0].eff_min_new)]

        import torch
        from transformers import LogitsProcessorList, StoppingCriteriaList

        rt = self.runtime
        if rt.model is None or rt.tokenizer is None:
            raise RuntimeError("Base model is not loaded")

        first = batch_items[0]
        effective_slot, effective_lora, disable_for_call = rt._select_adapter_for_request(first.req.adapter)
        prompts = [str(it.req.prompt) for it in batch_items]
        max_new_all = max(it.requested_max_tokens for it in batch_items)

        # Ensure left-padding so generated tokens start at a unified `prompt_len` without right-pad corruption!
        rt.tokenizer.padding_side = "left"
        if rt.tokenizer.pad_token_id is None and rt.tokenizer.eos_token_id is not None:
            rt.tokenizer.pad_token_id = rt.tokenizer.eos_token_id

        encoded = rt.tokenizer(prompts, return_tensors="pt", add_special_tokens=False, padding=True)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        if int(input_ids.shape[1]) > rt.max_input_tokens:
            input_ids = input_ids[:, -rt.max_input_tokens :]
            attention_mask = attention_mask[:, -rt.max_input_tokens :]

        per_item_prompt_tokens = [int(attention_mask[i].sum().item()) for i in range(len(batch_items))]
        target_device = getattr(rt.model, "device", None)
        if target_device is not None:
            input_ids = input_ids.to(target_device)
            attention_mask = attention_mask.to(target_device)

        prompt_len = int(input_ids.shape[1])
        eos_ids: set[int] = set()
        if rt.tokenizer.eos_token_id is not None:
            eos_ids.add(int(rt.tokenizer.eos_token_id))
        unk_id = getattr(rt.tokenizer, "unk_token_id", None)
        for tok in dict.fromkeys([*serve_base.SPECIAL_STOP_TOKENS, *rt.profile_extra_stop_tokens]):
            try:
                tid = rt.tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    eos_ids.add(tid)
            except Exception:
                pass

        criteria = serve_base.StopSequenceCriteria(
            tokenizer=rt.tokenizer,
            prompt_len=prompt_len,
            stop_sequences=first.stop_list,
            eos_token_ids=eos_ids,
        )
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": int(max_new_all),
            "do_sample": first.eff_temp > 0.0,
            "repetition_penalty": first.eff_rep,
            "stopping_criteria": StoppingCriteriaList([criteria]),
            "pad_token_id": rt.tokenizer.pad_token_id if rt.tokenizer.pad_token_id is not None else rt.tokenizer.eos_token_id,
            "eos_token_id": list(eos_ids) if eos_ids else rt.tokenizer.eos_token_id,
        }
        if first.eff_min_new is not None and first.eff_min_new > 0:
            gen_kwargs["min_new_tokens"] = min(first.eff_min_new, max(1, max_new_all - 4))
        if first.eff_ngram > 0:
            gen_kwargs["logits_processor"] = LogitsProcessorList(
                [serve_base.GeneratedOnlyNoRepeatNGramLogitsProcessor(ngram_size=max(4, first.eff_ngram), prompt_len=prompt_len)]
            )
        if first.eff_temp > 0.0:
            gen_kwargs["temperature"] = first.eff_temp
            gen_kwargs["top_p"] = first.eff_top_p

        disable_ctx = (
            rt.model.disable_adapter()
            if (disable_for_call and hasattr(rt.model, "disable_adapter") and callable(rt.model.disable_adapter))
            else nullcontext()
        )
        with disable_ctx, torch.inference_mode():
            output_ids = rt.model.generate(**gen_kwargs)

        created_ts = int(time.time())
        responses: list[dict[str, Any]] = []
        for i, it in enumerate(batch_items):
            row = output_ids[i]
            stop_len = criteria.stop_lengths.get(i)
            eff_cap = min(it.requested_max_tokens, stop_len) if stop_len is not None else it.requested_max_tokens
            generated_ids = row[prompt_len : prompt_len + eff_cap]
            comp_len = len(generated_ids)
            raw_text = rt.tokenizer.decode(generated_ids, skip_special_tokens=False)
            cleaned_text, matched = serve_base.trim_stop_sequences(raw_text, it.stop_list)
            stopped = matched or (i in criteria.stop_lengths) or (comp_len < it.requested_max_tokens)
            ptok = per_item_prompt_tokens[i]
            responses.append({
                "id": f"cmpl-{uuid.uuid4().hex[:16]}",
                "object": "text_completion",
                "created": created_ts,
                "model": rt.loaded_model_name,
                "active_lora": effective_lora,
                "adapter_slot": effective_slot,
                "batch_size_executed": len(batch_items),
                "choices": [{"index": 0, "text": cleaned_text, "finish_reason": "stop" if stopped else "length"}],
                "usage": {
                    "prompt_tokens": ptok,
                    "completion_tokens": comp_len,
                    "total_tokens": ptok + comp_len,
                },
            })
        return responses

    async def _dispatch_loop(self) -> None:
        while not self._closed:
            if not self._queue:
                self._wakeup.clear()
                await self._wakeup.wait()
                if self._closed:
                    break
                continue

            # Natural-priority item flushes immediately (0ms wait); offline batch waits up to batch_wait_ms to coalesce
            head = self._queue[0]
            if head.priority > 0 and self.batch_wait_ms > 0.0 and len(self._queue) < self.max_batch_size:
                deadline = head.enqueued_at + (self.batch_wait_ms / 1000.0)
                while True:
                    compat_cnt = sum(1 for x in self._queue if x.compat_key == head.compat_key)
                    if compat_cnt >= self.max_batch_size or self._queue[0].priority == 0:
                        break
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    await asyncio.sleep(min(rem, 0.005))

            # Pop head + up to (max_batch_size - 1) strictly compatible queued requests
            if not self._queue:
                continue
            head = self._queue.pop(0)
            batch_items = [head]
            if self.max_batch_size > 1:
                remaining: list[_PendingItem] = []
                for it in self._queue:
                    if len(batch_items) < self.max_batch_size and it.compat_key == head.compat_key:
                        batch_items.append(it)
                    else:
                        remaining.append(it)
                self._queue = remaining

            now = time.perf_counter()
            for it in batch_items:
                self.stats["sum_queue_wait_ms"] += (now - it.enqueued_at) * 1000.0

            t_inf = time.perf_counter()
            try:
                async with self.runtime.generate_lock:
                    results = await asyncio.to_thread(self._run_compatible_batch_sync, batch_items)
                inf_ms = (time.perf_counter() - t_inf) * 1000.0
                self.stats["total_requests"] += len(batch_items)
                self.stats["total_batches"] += 1
                self.stats["max_batch_size_seen"] = max(self.stats["max_batch_size_seen"], len(batch_items))
                self.stats["sum_infer_ms"] += inf_ms
                for it, res in zip(batch_items, results):
                    if not it.future.done():
                        it.future.set_result(res)
            except Exception as exc:
                for it in batch_items:
                    if not it.future.done():
                        it.future.set_exception(exc)

    def get_stats(self) -> dict[str, Any]:
        tb = max(1, int(self.stats["total_batches"]))
        tr = max(1, int(self.stats["total_requests"]))
        return {
            **self.stats,
            "queue_depth_now": len(self._queue),
            "mean_batch_size": round(self.stats["total_requests"] / tb, 3) if self.stats["total_batches"] else 0.0,
            "avg_queue_wait_ms": round(self.stats["sum_queue_wait_ms"] / tr, 2) if self.stats["total_requests"] else 0.0,
            "avg_batch_infer_ms": round(self.stats["sum_infer_ms"] / tb, 2) if self.stats["total_batches"] else 0.0,
        }


def create_batched_serve_app(
    runtime: serve_base.BaseModelRuntime | None = None,
    *,
    api_key: str | None = None,
    load_on_startup: bool = False,
    max_batch_size: int | None = None,
    batch_wait_ms: float | None = None,
) -> FastAPI:
    rt = runtime or serve_base.BaseModelRuntime()
    eff_bs = int(max_batch_size if max_batch_size is not None else os.environ.get("R14_MAX_BATCH_SIZE", "4"))
    eff_wait = float(batch_wait_ms if batch_wait_ms is not None else os.environ.get("R14_BATCH_WAIT_MS", "25"))
    batcher = DynamicMicroBatchCoordinator(rt, max_batch_size=eff_bs, batch_wait_ms=eff_wait)

    app = FastAPI(title="ZeroBot-02 R14 Micro-Batched Single-Model Server")
    app.state.runtime = rt
    app.state.batcher = batcher

    def require_auth(request: Request, authorization: str | None = Header(default=None)) -> None:
        expected = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        serve_base._verify_bearer_api_key(authorization, expected)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        is_ready = rt.model is not None
        alloc_mb, reserved_mb = serve_base._read_cuda_vram_mb()
        return {
            "status": "ok" if is_ready else "loading",
            "model": rt.loaded_model_name,
            "model_profile": rt.model_profile,
            "active_lora": rt.active_lora,
            "adapters": dict(rt.loaded_adapters),
            "active_adapter_slot": rt.active_adapter_slot,
            "vram_allocated_mb": alloc_mb,
            "vram_reserved_mb": reserved_mb,
            "device": rt.device,
            "microbatch": batcher.get_stats(),
        }

    @app.post("/v1/completions", dependencies=[Depends(require_auth)])
    async def completions(
        req: serve_base.CompletionRequest,
        x_zerobot_priority: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if rt.model is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not ready")
        if isinstance(req.prompt, list) and req.max_tokens > 160:
            raise HTTPException(status_code=422, detail="Batch sampling supports at most 160 new tokens")
        is_nat = str(x_zerobot_priority or "").strip().lower() == "natural"
        try:
            return await batcher.submit(req, is_natural_priority=is_nat)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except serve_base.AdapterNotLoadedError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.post("/internal/config_batch", dependencies=[Depends(require_auth)])
    async def config_batch(payload: dict[str, Any]) -> dict[str, Any]:
        """Allow controlled non-heldout benchmark switching of max_batch_size (1/2/4/8) without reloading model."""
        if "max_batch_size" in payload:
            batcher.max_batch_size = max(1, min(8, int(payload["max_batch_size"])))
            batcher.stats["configured_max_batch_size"] = batcher.max_batch_size
        if "batch_wait_ms" in payload:
            batcher.batch_wait_ms = max(0.0, min(200.0, float(payload["batch_wait_ms"])))
            batcher.stats["configured_batch_wait_ms"] = batcher.batch_wait_ms
        return {"ok": True, "microbatch": batcher.get_stats()}

    return app
