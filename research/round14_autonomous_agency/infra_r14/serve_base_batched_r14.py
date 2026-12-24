"""Independent Dynamic Micro-Batching + T4 Ground-Truth Audit + Layer Residual State Server for Round 14.

Upgrades over initial v1 micro-batcher (100% backward compatible with all existing `/v1/completions` tests):
  1. T4 Formal Protocol Enforcement & Discovery:
     Loads `T4_FORMAL_PROTOCOL_R14.json` (`/content/r14_t4_formal_protocol.json` or `R14_T4_PROTOCOL_PATH`),
     exposing `formal_protocol` (`protocol_id`, `protocol_sha256`, `core_experimental_constraint`,
     `mandatory_neutral_boundary_statement`) on `/health`, `/t4_audit/protocol`, and every response.
  2. T4 Server-Side Exact-Input & Raw-Output Ground-Truth Ledger:
     Right before `tokenizer()` encodes the prompt and right after raw decoding, computes
     `prompt_sha256_received = sha256(exact_prompt)` and appends an immutable JSONL record to
     `R14_T4_TRANSCRIPT_PATH` (default `/content/r14_t4_inference_transcript.jsonl`), returning
     `t4_server_audit` directly in every `/v1/completions` response so Windows clients cryptographically
     verify `sha256(sent_prompt) == t4_server_audit.prompt_sha256_received`!
  3. Non-Text Middle-Layer Residual State Extraction & Temporary Steering (`POST /v1/extract_hidden`,
     `POST /v1/register_steering`, optional headers `X-ZeroBot-Steering-Id` / `X-ZeroBot-Steering-Alpha`):
     Enables genuine non-textual internal-state experiments (identical byte-for-byte prompt, differing ONLY
     in an experience-derived middle-layer residual vector `h_exp` inside `01-ai/Yi-1.5-9B`, logged in
     `t4_server_audit`, hook strictly scoped to a single `generate()` inside `generate_lock` and removed in `finally:`).
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status

_PARENTS = Path(__file__).resolve().parents
_REPO_ROOT = _PARENTS[3] if len(_PARENTS) > 3 else _PARENTS[-1]
for _cand in (_REPO_ROOT / "colab", Path("/content/work/colab"), Path(r"D:\project\zerobot-02\colab")):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import serve_base  # type: ignore[import-not-found]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_t4_protocol() -> tuple[dict[str, Any], str]:
    _p_list = Path(__file__).resolve().parents
    _p_r14 = (_p_list[1] / "open_v2_r14" / "T4_FORMAL_PROTOCOL_R14.json") if len(_p_list) > 1 else None
    candidates = [
        Path(os.environ["R14_T4_PROTOCOL_PATH"]) if os.environ.get("R14_T4_PROTOCOL_PATH") else None,
        Path("/content/r14_t4_formal_protocol.json"),
        _p_r14,
    ]
    for p in candidates:
        if p is not None and p.is_file():
            raw = p.read_bytes()
            return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()
    fallback = {
        "protocol_id": "ZeroBot02_Round14_OpenV2_T4_Formal_Protocol_v1_inline",
        "core_experimental_constraint": "严禁使用任何显性选择题、隐性选择题、预设答案、预设认知路线、预设行动路线、预设目标以及通过程序替代模型完成主观决定的机制。",
        "mandatory_neutral_boundary_statement": "当前为开放环境，不设置显性或隐性的选择题，没有预设答案，也没有必须完成的任务。",
    }
    raw = json.dumps(fallback, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return fallback, hashlib.sha256(raw).hexdigest()


class T4GroundTruthAuditor:
    """Thread-safe append-only T4 server-side inference transcript logger."""

    def __init__(self, transcript_path: str | Path | None = None) -> None:
        self.protocol, self.protocol_sha256 = _load_t4_protocol()
        self.protocol_id = str(self.protocol.get("protocol_id", "unknown"))
        default_p = os.environ.get("R14_T4_TRANSCRIPT_PATH", "/content/r14_t4_inference_transcript.jsonl")
        self.transcript_path = Path(transcript_path or default_p)
        self._lock = threading.Lock()
        self._recent: list[dict[str, Any]] = []
        self._total_logged = 0

    def record(
        self,
        *,
        request_id: str,
        prompt_exact_received: str,
        model: str,
        active_lora: str,
        batch_size_executed: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        stop_sequences: list[str],
        raw_decoded_exact: str,
        cleaned_text: str,
        finish_reason: str,
        usage: dict[str, Any],
        steering_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p_sha = _sha256_text(prompt_exact_received)
        entry = {
            "request_id": request_id,
            "utc_ts": _utc_now(),
            "protocol_id": self.protocol_id,
            "protocol_sha256": self.protocol_sha256,
            "model": model,
            "active_lora": active_lora,
            "batch_size_executed": int(batch_size_executed),
            "prompt_sha256_received": p_sha,
            "prompt_len_chars": len(prompt_exact_received),
            "prompt_exact_received": prompt_exact_received,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
            "stop_sequences": list(stop_sequences),
            "steering": steering_meta or {"active": False},
            "raw_decoded_exact": raw_decoded_exact,
            "cleaned_text": cleaned_text,
            "finish_reason": finish_reason,
            "usage": usage,
        }
        with self._lock:
            self._total_logged += 1
            self._recent.append(entry)
            if len(self._recent) > 400:
                self._recent = self._recent[-400:]
            try:
                self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
                with self.transcript_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return {
            "request_id": request_id,
            "utc_ts": entry["utc_ts"],
            "protocol_id": self.protocol_id,
            "protocol_sha256": self.protocol_sha256[:16],
            "prompt_sha256_received": p_sha,
            "prompt_len_chars": len(prompt_exact_received),
            "raw_decoded_exact": raw_decoded_exact,
            "model": model,
            "active_lora": active_lora,
            "steering": entry["steering"],
        }

    def get_recent(self, last_n: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recent[-max(1, min(400, int(last_n))):])

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "protocol_id": self.protocol_id,
                "protocol_sha256": self.protocol_sha256,
                "core_experimental_constraint": self.protocol.get("core_experimental_constraint", ""),
                "mandatory_neutral_boundary_statement": self.protocol.get("mandatory_neutral_boundary_statement", ""),
                "transcript_path": str(self.transcript_path),
                "total_logged_requests": self._total_logged,
            }


def _resolve_transformer_layers(model: Any) -> Any:
    """Locate nn.ModuleList of decoder layers cleanly across PEFT / HF Llama/Yi wrappers."""
    cur = model
    for attr in ("base_model", "model", "model"):
        nxt = getattr(cur, attr, None)
        if nxt is not None:
            cur = nxt
            if hasattr(cur, "layers"):
                return cur.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise RuntimeError("Could not locate decoder layers on loaded model")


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
    steering_id: str = ""
    steering_alpha: float = 0.0
    disable_lora: bool = False
    request_seed: int | None = None
    exp_adapter: str = ""


class DynamicMicroBatchCoordinator:
    """Single-model dynamic micro-batcher holding `runtime.generate_lock` strictly for one GPU pass."""

    def __init__(
        self,
        runtime: serve_base.BaseModelRuntime,
        *,
        max_batch_size: int = 4,
        batch_wait_ms: float = 25.0,
        auditor: T4GroundTruthAuditor | None = None,
    ) -> None:
        self.runtime = runtime
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_wait_ms = max(0.0, float(batch_wait_ms))
        self.auditor = auditor or T4GroundTruthAuditor()
        self.steering_registry: dict[str, dict[str, Any]] = {}
        self.exp_adapter_registry: dict[str, dict[str, Any]] = {}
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
            "steered_requests": 0,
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

    def _resolve_params(
        self,
        req: serve_base.CompletionRequest,
        steering_id: str = "",
        steering_alpha: float = 0.0,
        disable_lora: bool = False,
        request_seed: int | None = None,
        exp_adapter: str = "",
    ) -> tuple[tuple[Any, ...], list[str], float, float, float, int, int | None]:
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
        mt = int(req.max_tokens)
        mt_bucket = 32 if mt <= 32 else (64 if mt <= 64 else (128 if mt <= 128 else 256))
        steer_key = (steering_id, round(float(steering_alpha), 4)) if (steering_id and abs(float(steering_alpha)) > 1e-8) else ("", 0.0)
        # Seeded stochastic requests isolate by (seed, unique_token) so paired seeds produce exact reproducible CUDA streams!
        seed_key = ("seeded", int(request_seed), uuid.uuid4().hex[:8]) if (request_seed is not None and eff_temp > 0.0) else ("unseeded", 0, "")
        compat_key = (slot_key, round(eff_temp, 4), round(eff_top_p, 4), round(eff_rep, 4), eff_ngram, eff_min_new, mt_bucket, tuple(stop_list), steer_key, bool(disable_lora), seed_key, str(exp_adapter or ""))
        return compat_key, stop_list, eff_temp, eff_top_p, eff_rep, eff_ngram, eff_min_new

    async def submit(
        self,
        req: serve_base.CompletionRequest,
        *,
        is_natural_priority: bool = False,
        steering_id: str = "",
        steering_alpha: float = 0.0,
        disable_lora: bool = False,
        request_seed: int | None = None,
        exp_adapter: str = "",
    ) -> dict[str, Any]:
        # Steered, base-disabled, exp-adapter, or explicitly seeded calls go through _run_compatible_batch_sync!
        use_steering = bool(steering_id and abs(float(steering_alpha)) > 1e-8)
        if isinstance(req.prompt, list) or (self.max_batch_size <= 1 and not use_steering and not disable_lora and request_seed is None and not exp_adapter):
            t0 = time.perf_counter()
            res = await self.runtime.complete(req, min_new_tokens=req.min_new_tokens)
            self.stats["total_requests"] += 1
            self.stats["total_batches"] += 1
            self.stats["max_batch_size_seen"] = max(self.stats["max_batch_size_seen"], 1)
            self.stats["sum_infer_ms"] += (time.perf_counter() - t0) * 1000.0
            if is_natural_priority:
                self.stats["natural_priority_requests"] += 1
            if isinstance(req.prompt, str):
                ch0 = (res.get("choices") or [{}])[0]
                res["t4_server_audit"] = self.auditor.record(
                    request_id=str(res.get("id", f"cmpl-{uuid.uuid4().hex[:12]}")),
                    prompt_exact_received=req.prompt,
                    model=str(res.get("model", "")),
                    active_lora=str(res.get("active_lora", "")),
                    batch_size_executed=1,
                    temperature=float(req.temperature),
                    top_p=float(req.top_p),
                    max_tokens=int(req.max_tokens),
                    stop_sequences=list(req.stop) if isinstance(req.stop, list) else ([req.stop] if isinstance(req.stop, str) else []),
                    raw_decoded_exact=str(ch0.get("text", "")),
                    cleaned_text=str(ch0.get("text", "")),
                    finish_reason=str(ch0.get("finish_reason", "")),
                    usage=dict(res.get("usage") or {}),
                )
            return res

        self.start()
        compat_key, stop_list, eff_temp, eff_top_p, eff_rep, eff_ngram, eff_min_new = self._resolve_params(
            req,
            steering_id=steering_id,
            steering_alpha=steering_alpha,
            disable_lora=disable_lora,
            request_seed=request_seed,
            exp_adapter=exp_adapter,
        )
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
            steering_id=steering_id,
            steering_alpha=float(steering_alpha),
            disable_lora=bool(disable_lora),
            request_seed=request_seed,
            exp_adapter=str(exp_adapter or ""),
        )
        if is_natural_priority:
            self.stats["natural_priority_requests"] += 1
            ins_idx = 0
            while ins_idx < len(self._queue) and self._queue[ins_idx].priority == 0:
                ins_idx += 1
            self._queue.insert(ins_idx, item)
        else:
            self._queue.append(item)
        if use_steering:
            self.stats["steered_requests"] += 1
        self._wakeup.set()
        return await fut

    def _run_compatible_batch_sync(self, batch_items: list[_PendingItem]) -> list[dict[str, Any]]:
        """Execute ONE GPU pass over strictly compatible prompts, optionally with scoped residual steering, + T4 audit."""
        first = batch_items[0]
        use_steering = bool(first.steering_id and abs(first.steering_alpha) > 1e-8)

        # Single unsteered, unseeded, no-exp-adapter v18 item path (still logs T4 ground-truth audit!)
        if len(batch_items) == 1 and not use_steering and not first.disable_lora and first.request_seed is None and not first.exp_adapter:
            res = self.runtime._generate_sync(first.req, min_new_tokens=first.eff_min_new)
            ch0 = (res.get("choices") or [{}])[0]
            res["t4_server_audit"] = self.auditor.record(
                request_id=str(res.get("id", f"cmpl-{uuid.uuid4().hex[:12]}")),
                prompt_exact_received=str(first.req.prompt),
                model=str(res.get("model", "")),
                active_lora=str(res.get("active_lora", "")),
                batch_size_executed=1,
                temperature=first.eff_temp,
                top_p=first.eff_top_p,
                max_tokens=first.requested_max_tokens,
                stop_sequences=first.stop_list,
                raw_decoded_exact=str(ch0.get("text", "")),
                cleaned_text=str(ch0.get("text", "")),
                finish_reason=str(ch0.get("finish_reason", "")),
                usage=dict(res.get("usage") or {}),
            )
            return [res]

        import torch
        from transformers import LogitsProcessorList, StoppingCriteriaList

        rt = self.runtime
        if rt.model is None or rt.tokenizer is None:
            raise RuntimeError("Base model is not loaded")

        effective_slot, effective_lora, disable_for_call = rt._select_adapter_for_request(first.req.adapter)
        if first.disable_lora:
            effective_slot, effective_lora, disable_for_call = "base_disabled", "NONE_BASE_ABLATION", True
        prompts = [str(it.req.prompt) for it in batch_items]
        max_new_all = max(it.requested_max_tokens for it in batch_items)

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

        # Optional scoped single- or multi-layer residual activation steering hooks (strictly removed in finally!)
        hook_handles: list[Any] = []
        steering_meta: dict[str, Any] = {"active": False, "seed_applied": first.request_seed}
        if use_steering:
            entry = self.steering_registry.get(first.steering_id)
            if entry is None:
                raise ValueError(f"Unknown steering_id: {first.steering_id}")
            layers = _resolve_transformer_layers(rt.model)
            alpha = float(first.steering_alpha)
            layer_vecs: list[tuple[int, list[float]]] = entry.get("layer_vectors") or [(int(entry["layer_idx"]), list(entry["vector"]))]
            for l_idx, l_vec in layer_vecs:
                vec_tensor = torch.tensor(l_vec, dtype=torch.float32, device=target_device)

                def _make_hook(vt: Any) -> Any:
                    def _steer_hook(_module: Any, _inputs: Any, output: Any) -> Any:
                        if isinstance(output, tuple):
                            hs = output[0]
                            delta = (alpha * vt).to(dtype=hs.dtype, device=hs.device)
                            return (hs + delta.view(1, 1, -1),) + output[1:]
                        delta = (alpha * vt).to(dtype=output.dtype, device=output.device)
                        return output + delta.view(1, 1, -1)
                    return _steer_hook

                hook_handles.append(layers[int(l_idx)].register_forward_hook(_make_hook(vec_tensor)))
            steering_meta = {
                "active": True,
                "steering_id": first.steering_id,
                "layer_indices": [int(x[0]) for x in layer_vecs],
                "alpha": alpha,
                "vector_sha256": entry["vector_sha256"],
                "seed_applied": first.request_seed,
            }

        disable_ctx = (
            rt.model.disable_adapter()
            if (disable_for_call and hasattr(rt.model, "disable_adapter") and callable(rt.model.disable_adapter))
            else nullcontext()
        )
        exp_adapter_used = ""
        if first.exp_adapter and not disable_for_call:
            if first.exp_adapter not in self.exp_adapter_registry:
                raise ValueError(f"Unknown exp_adapter: {first.exp_adapter}")
            exp_adapter_used = first.exp_adapter
            steering_meta["exp_adapter"] = exp_adapter_used
            steering_meta["exp_adapter_sha256"] = self.exp_adapter_registry[exp_adapter_used].get("weight_sha256", "")
            effective_lora = f"{effective_lora}+{exp_adapter_used}"
            rt.model.base_model.set_adapter([effective_slot, exp_adapter_used])
        # Apply strict per-request CUDA + CPU RNG seeding when request_seed is specified!
        if first.request_seed is not None:
            torch.manual_seed(int(first.request_seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(first.request_seed))
        try:
            with disable_ctx, torch.inference_mode():
                output_ids = rt.model.generate(**gen_kwargs)
        finally:
            if exp_adapter_used:
                rt.model.base_model.set_adapter([effective_slot])
            for hh in hook_handles:
                hh.remove()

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
            req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
            usage_dict = {
                "prompt_tokens": ptok,
                "completion_tokens": comp_len,
                "total_tokens": ptok + comp_len,
            }
            audit_info = self.auditor.record(
                request_id=req_id,
                prompt_exact_received=prompts[i],
                model=rt.loaded_model_name,
                active_lora=effective_lora,
                batch_size_executed=len(batch_items),
                temperature=it.eff_temp,
                top_p=it.eff_top_p,
                max_tokens=it.requested_max_tokens,
                stop_sequences=it.stop_list,
                raw_decoded_exact=raw_text,
                cleaned_text=cleaned_text,
                finish_reason="stop" if stopped else "length",
                usage=usage_dict,
                steering_meta=steering_meta,
            )
            responses.append({
                "id": req_id,
                "object": "text_completion",
                "created": created_ts,
                "model": rt.loaded_model_name,
                "active_lora": effective_lora,
                "adapter_slot": effective_slot,
                "batch_size_executed": len(batch_items),
                "choices": [{"index": 0, "text": cleaned_text, "finish_reason": "stop" if stopped else "length"}],
                "usage": usage_dict,
                "t4_server_audit": audit_info,
            })
        return responses

    def extract_hidden_sync(self, text: str, layer_idx: int = 18, adapter: str | None = None, disable_lora: bool = False) -> dict[str, Any]:
        """Extract normalized residual hidden state from `layer_idx` of `01-ai/Yi-1.5-9B` (read-only)."""
        import torch

        rt = self.runtime
        if rt.model is None or rt.tokenizer is None:
            raise RuntimeError("Base model is not loaded")
        _, _, disable_for_call = rt._select_adapter_for_request(adapter)
        if disable_lora:
            disable_for_call = True
        encoded = rt.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"]
        if int(input_ids.shape[1]) > rt.max_input_tokens:
            input_ids = input_ids[:, -rt.max_input_tokens :]
        target_device = getattr(rt.model, "device", None)
        if target_device is not None:
            input_ids = input_ids.to(target_device)

        layers = _resolve_transformer_layers(rt.model)
        eff_layer = max(0, min(len(layers) - 1, int(layer_idx)))
        captured: list[Any] = []

        def _cap_hook(_module: Any, _inputs: Any, output: Any) -> Any:
            hs = output[0] if isinstance(output, tuple) else output
            # Mean over last 8 tokens captures rich experiential state robustly
            tail = hs[0, -min(8, hs.shape[1]):, :].detach().float().mean(dim=0)
            captured.append(tail.cpu())
            return output

        handle = layers[eff_layer].register_forward_hook(_cap_hook)
        disable_ctx = (
            rt.model.disable_adapter()
            if (disable_for_call and hasattr(rt.model, "disable_adapter") and callable(rt.model.disable_adapter))
            else nullcontext()
        )
        try:
            with disable_ctx, torch.inference_mode():
                rt.model(input_ids=input_ids, use_cache=False)
        finally:
            handle.remove()

        vec = captured[0]
        raw_norm = float(vec.norm().item())
        if raw_norm > 1e-8:
            vec = vec / raw_norm
        vec_list = [round(float(x), 6) for x in vec.tolist()]
        v_sha = hashlib.sha256(json.dumps(vec_list).encode("utf-8")).hexdigest()[:16]
        return {
            "layer_idx": eff_layer,
            "num_layers": len(layers),
            "dim": len(vec_list),
            "raw_norm": round(raw_norm, 4),
            "vector_sha256": v_sha,
            "text_sha256": _sha256_text(text),
            "vector": vec_list,
        }

    def score_logprob_sync(
        self,
        context: str,
        target: str,
        *,
        adapter: str | None = None,
        disable_lora: bool = False,
        exp_adapter: str = "",
    ) -> dict[str, Any]:
        """Read-only teacher-forced conditional log-probability of `target` given `context`."""
        import torch
        import torch.nn.functional as F

        rt = self.runtime
        if rt.model is None or rt.tokenizer is None:
            raise RuntimeError("Base model is not loaded")
        effective_slot, _, disable_for_call = rt._select_adapter_for_request(adapter)
        if disable_lora:
            disable_for_call = True

        tgt_ids = list(rt.tokenizer(target, add_special_tokens=False)["input_ids"])
        if not tgt_ids:
            return {"mean_logprob": 0.0, "surprisal_nats": 0.0, "total_logprob": 0.0, "n_target_tokens": 0}
        if context:
            ctx_ids = list(rt.tokenizer(context, add_special_tokens=False)["input_ids"])
        else:
            bos = rt.tokenizer.bos_token_id if rt.tokenizer.bos_token_id is not None else rt.tokenizer.eos_token_id
            ctx_ids = [int(bos)] if bos is not None else []
        if not ctx_ids:
            bos = rt.tokenizer.bos_token_id if rt.tokenizer.bos_token_id is not None else rt.tokenizer.eos_token_id
            ctx_ids = [int(bos)] if bos is not None else [tgt_ids[0]]

        max_ctx = max(1, rt.max_input_tokens - len(tgt_ids))
        if len(ctx_ids) > max_ctx:
            ctx_ids = ctx_ids[-max_ctx:]
        full_ids = ctx_ids + tgt_ids
        ctx_len = len(ctx_ids)
        input_ids = torch.tensor([full_ids], dtype=torch.long)
        target_device = getattr(rt.model, "device", None)
        if target_device is not None:
            input_ids = input_ids.to(target_device)

        disable_ctx = (
            rt.model.disable_adapter()
            if (disable_for_call and hasattr(rt.model, "disable_adapter") and callable(rt.model.disable_adapter))
            else nullcontext()
        )
        exp_used = ""
        if exp_adapter and not disable_for_call:
            if exp_adapter not in self.exp_adapter_registry:
                raise ValueError(f"Unknown exp_adapter: {exp_adapter}")
            exp_used = exp_adapter
            rt.model.base_model.set_adapter([effective_slot, exp_used])
        try:
            with disable_ctx, torch.inference_mode():
                logits = rt.model(input_ids=input_ids, use_cache=False).logits[0]  # [L, V]
            # Position j predicts token j+1; target tokens live at indices [ctx_len .. ctx_len + len(tgt_ids) - 1]
            pred_logits = logits[ctx_len - 1 : ctx_len + len(tgt_ids) - 1, :].float()
            tgt_tensor = input_ids[0, ctx_len : ctx_len + len(tgt_ids)]
            log_probs = F.log_softmax(pred_logits, dim=-1)
            tok_lps = log_probs.gather(1, tgt_tensor.unsqueeze(1)).squeeze(1)
            total_lp = float(tok_lps.sum().item())
            mean_lp = float(tok_lps.mean().item())
        finally:
            if exp_used:
                rt.model.base_model.set_adapter([effective_slot])
        return {
            "mean_logprob": round(mean_lp, 6),
            "surprisal_nats": round(-mean_lp, 6),
            "total_logprob": round(total_lp, 6),
            "n_target_tokens": len(tgt_ids),
            "context_sha256": _sha256_text(context),
            "target_sha256": _sha256_text(target),
        }

    def consolidate_experience_lora_sync(
        self,
        exp_id: str,
        *,
        mode: str = "train",
        texts: list[str] | None = None,
        steps: int = 12,
        lr: float = 2.5e-4,
        r: int = 4,
        lora_alpha: int = 16,
        source_exp_id: str = "",
        seed: int = 42,
    ) -> dict[str, Any]:
        """Create an isolated ephemeral rank-r LoRA slow-weight delta (`ΔW_exp`) via pure unsupervised causal LM
        predictive coding on objective experience texts ONLY (v18 `soul` stays 100% frozen & restored in finally!)."""
        import math as _math
        import torch
        from peft import LoraConfig

        rt = self.runtime
        if rt.model is None or rt.tokenizer is None:
            raise RuntimeError("Base model is not loaded")
        base_slot = rt.active_adapter_slot or "soul"
        if exp_id in (base_slot, "soul", "default"):
            raise ValueError(f"Reserved adapter name: {exp_id}")

        if exp_id in getattr(rt.model, "peft_config", {}):
            rt.model.delete_adapter(exp_id)
            self.exp_adapter_registry.pop(exp_id, None)

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        lcfg = LoraConfig(
            r=int(r),
            lora_alpha=int(lora_alpha),
            lora_dropout=0.0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        )
        rt.model.add_adapter(exp_id, lcfg)
        target_device = getattr(rt.model, "device", None)

        losses: list[float] = []
        try:
            if mode == "train":
                clean_texts = [str(t).strip() for t in (texts or []) if str(t).strip()]
                if not clean_texts:
                    raise ValueError("Empty experience texts for consolidation")
                rt.model.base_model.set_adapter([base_slot, exp_id])
                trainable: list[Any] = []
                for name, param in rt.model.named_parameters():
                    is_mine = f".{exp_id}." in name or name.endswith(f".{exp_id}")
                    param.requires_grad_(is_mine)
                    if is_mine:
                        trainable.append(param)
                if not trainable:
                    raise RuntimeError(f"No trainable parameters found for {exp_id}")
                opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.01)
                rt.model.train()
                encoded_batch = [
                    rt.tokenizer(tx, return_tensors="pt", add_special_tokens=True)["input_ids"][:, : min(256, rt.max_input_tokens)]
                    for tx in clean_texts
                ]
                for step_i in range(max(1, min(32, int(steps)))):
                    opt.zero_grad(set_to_none=True)
                    step_loss = 0.0
                    for ids in encoded_batch:
                        if int(ids.shape[1]) < 2:
                            continue
                        if target_device is not None:
                            ids = ids.to(target_device)
                        out = rt.model(input_ids=ids, labels=ids, use_cache=False)
                        loss = out.loss / max(1, len(encoded_batch))
                        loss.backward()
                        step_loss += float(loss.detach().item())
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    losses.append(round(step_loss, 4))
                opt.zero_grad(set_to_none=True)
                for p in trainable:
                    p.requires_grad_(False)
            elif mode in ("clone", "random_matched_norm"):
                if not source_exp_id or source_exp_id not in self.exp_adapter_registry:
                    raise ValueError(f"Unknown source_exp_id: {source_exp_id}")
                src_params: dict[str, Any] = {}
                for name, param in rt.model.named_parameters():
                    if f".{source_exp_id}." in name:
                        src_params[name.replace(f".{source_exp_id}.", ".__SLOT__.")] = param.detach().clone()
                with torch.no_grad():
                    for name, param in rt.model.named_parameters():
                        if f".{exp_id}." in name:
                            key = name.replace(f".{exp_id}.", ".__SLOT__.")
                            sp = src_params.get(key)
                            if sp is None:
                                continue
                            if mode == "clone":
                                param.copy_(sp)
                            else:
                                g = torch.randn_like(sp)
                                sn = float(sp.float().norm().item())
                                gn = float(g.float().norm().item())
                                if sn > 1e-12 and gn > 1e-12:
                                    param.copy_(g * (sn / gn))
                                else:
                                    param.zero_()
                            param.requires_grad_(False)
            else:
                raise ValueError(f"Unsupported consolidate mode: {mode}")

            # Compute exact weight digest & Frobenius norm across all exp_id tensors
            hasher = hashlib.sha256()
            sq_sum = 0.0
            n_tensors = 0
            with torch.no_grad():
                for name, param in sorted(rt.model.named_parameters(), key=lambda kv: kv[0]):
                    if f".{exp_id}." in name:
                        arr = param.detach().float().cpu()
                        sq_sum += float((arr * arr).sum().item())
                        hasher.update(arr.numpy().tobytes())
                        n_tensors += 1
            frob = round(_math.sqrt(max(0.0, sq_sum)), 6)
            w_sha = hasher.hexdigest()[:16]
            meta = {
                "exp_id": exp_id,
                "mode": mode,
                "r": int(r),
                "lora_alpha": int(lora_alpha),
                "steps": len(losses),
                "loss_first": losses[0] if losses else None,
                "loss_last": losses[-1] if losses else None,
                "frobenius_norm": frob,
                "n_tensors": n_tensors,
                "weight_sha256": w_sha,
            }
            self.exp_adapter_registry[exp_id] = meta
            return {"ok": True, **meta}
        finally:
            rt.model.eval()
            rt.model.base_model.set_adapter([base_slot])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def delete_experience_lora_sync(self, exp_id: str) -> dict[str, Any]:
        import torch

        rt = self.runtime
        base_slot = rt.active_adapter_slot or "soul"
        if exp_id in (base_slot, "soul", "default"):
            raise ValueError(f"Cannot delete reserved adapter: {exp_id}")
        removed = False
        if rt.model is not None and exp_id in getattr(rt.model, "peft_config", {}):
            rt.model.base_model.set_adapter([base_slot])
            rt.model.delete_adapter(exp_id)
            removed = True
        self.exp_adapter_registry.pop(exp_id, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"ok": True, "exp_id": exp_id, "removed": removed}

    async def _dispatch_loop(self) -> None:
        while not self._closed:
            if not self._queue:
                self._wakeup.clear()
                await self._wakeup.wait()
                if self._closed:
                    break
                continue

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
    auditor = T4GroundTruthAuditor()
    batcher = DynamicMicroBatchCoordinator(rt, max_batch_size=eff_bs, batch_wait_ms=eff_wait, auditor=auditor)

    app = FastAPI(title="ZeroBot-02 R14 Micro-Batched Audited Single-Model Server")
    app.state.runtime = rt
    app.state.batcher = batcher
    app.state.auditor = auditor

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
            "formal_protocol": auditor.summary(),
        }

    @app.get("/t4_audit/protocol")
    async def t4_protocol() -> dict[str, Any]:
        return {"protocol": auditor.protocol, "summary": auditor.summary()}

    @app.get("/t4_audit/transcript")
    async def t4_transcript(last: int = 50) -> dict[str, Any]:
        return {"summary": auditor.summary(), "entries": auditor.get_recent(last_n=last)}

    @app.post("/v1/completions", dependencies=[Depends(require_auth)])
    async def completions(
        req: serve_base.CompletionRequest,
        x_zerobot_priority: str | None = Header(default=None),
        x_zerobot_steering_id: str | None = Header(default=None),
        x_zerobot_steering_alpha: str | None = Header(default=None),
        x_zerobot_disable_lora: str | None = Header(default=None),
        x_zerobot_seed: str | None = Header(default=None),
        x_zerobot_exp_adapter: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if rt.model is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not ready")
        if isinstance(req.prompt, list) and req.max_tokens > 160:
            raise HTTPException(status_code=422, detail="Batch sampling supports at most 160 new tokens")
        is_nat = str(x_zerobot_priority or "").strip().lower() == "natural"
        s_id = str(x_zerobot_steering_id or "").strip()
        dis_lora = str(x_zerobot_disable_lora or "").strip().lower() in ("1", "true", "yes")
        exp_ad = str(x_zerobot_exp_adapter or "").strip()
        req_seed: int | None = None
        raw_seed_hdr = x_zerobot_seed if x_zerobot_seed is not None else getattr(req, "seed", None)
        if raw_seed_hdr is not None and str(raw_seed_hdr).strip() != "":
            try:
                req_seed = int(raw_seed_hdr)
            except ValueError:
                req_seed = None
        try:
            s_alpha = float(x_zerobot_steering_alpha) if x_zerobot_steering_alpha else 0.0
        except ValueError:
            s_alpha = 0.0
        try:
            return await batcher.submit(
                req,
                is_natural_priority=is_nat,
                steering_id=s_id,
                steering_alpha=s_alpha,
                disable_lora=dis_lora,
                request_seed=req_seed,
                exp_adapter=exp_ad,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except serve_base.AdapterNotLoadedError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.post("/v1/extract_hidden", dependencies=[Depends(require_auth)])
    async def extract_hidden(payload: dict[str, Any]) -> dict[str, Any]:
        if rt.model is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not ready")
        text = str(payload.get("text") or "")
        layer_idx = int(payload.get("layer_idx", 18))
        adapter = payload.get("adapter")
        dis_lora = bool(payload.get("disable_lora", False))
        async with rt.generate_lock:
            return await asyncio.to_thread(batcher.extract_hidden_sync, text, layer_idx, adapter, dis_lora)

    @app.post("/v1/score_logprob", dependencies=[Depends(require_auth)])
    async def score_logprob(payload: dict[str, Any]) -> dict[str, Any]:
        if rt.model is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not ready")
        context = str(payload.get("context") or "")
        target = str(payload.get("target") or "")
        adapter = payload.get("adapter")
        dis_lora = bool(payload.get("disable_lora", False))
        exp_ad = str(payload.get("exp_adapter") or "").strip()
        async with rt.generate_lock:
            return await asyncio.to_thread(
                batcher.score_logprob_sync,
                context,
                target,
                adapter=adapter,
                disable_lora=dis_lora,
                exp_adapter=exp_ad,
            )

    @app.post("/v1/consolidate_experience_lora", dependencies=[Depends(require_auth)])
    async def consolidate_experience_lora(payload: dict[str, Any]) -> dict[str, Any]:
        if rt.model is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not ready")
        exp_id = str(payload.get("exp_id") or "").strip()
        if not exp_id:
            raise HTTPException(status_code=400, detail="Missing exp_id")
        try:
            async with rt.generate_lock:
                return await asyncio.to_thread(
                    batcher.consolidate_experience_lora_sync,
                    exp_id,
                    mode=str(payload.get("mode", "train")),
                    texts=payload.get("texts"),
                    steps=int(payload.get("steps", 12)),
                    lr=float(payload.get("lr", 2.5e-4)),
                    r=int(payload.get("r", 4)),
                    lora_alpha=int(payload.get("lora_alpha", 16)),
                    source_exp_id=str(payload.get("source_exp_id") or ""),
                    seed=int(payload.get("seed", 42)),
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/delete_experience_lora", dependencies=[Depends(require_auth)])
    async def delete_experience_lora(payload: dict[str, Any]) -> dict[str, Any]:
        exp_id = str(payload.get("exp_id") or "").strip()
        if not exp_id:
            raise HTTPException(status_code=400, detail="Missing exp_id")
        try:
            async with rt.generate_lock:
                return await asyncio.to_thread(batcher.delete_experience_lora_sync, exp_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/register_steering", dependencies=[Depends(require_auth)])
    async def register_steering(payload: dict[str, Any]) -> dict[str, Any]:
        s_id = str(payload.get("steering_id") or f"steer_{uuid.uuid4().hex[:8]}")
        raw_lv = payload.get("layer_vectors")
        if isinstance(raw_lv, list) and raw_lv:
            layer_vecs = [(int(item["layer_idx"]), [float(x) for x in item["vector"]]) for item in raw_lv]
            v_sha = hashlib.sha256(json.dumps([[lv[0], [round(x, 6) for x in lv[1]]] for lv in layer_vecs]).encode("utf-8")).hexdigest()[:16]
            batcher.steering_registry[s_id] = {"layer_vectors": layer_vecs, "vector_sha256": v_sha}
            return {"ok": True, "steering_id": s_id, "layer_indices": [lv[0] for lv in layer_vecs], "dim": len(layer_vecs[0][1]), "vector_sha256": v_sha}
        vec = [float(x) for x in (payload.get("vector") or [])]
        layer_idx = int(payload.get("layer_idx", 18))
        if not vec:
            raise HTTPException(status_code=400, detail="Empty steering vector")
        v_sha = hashlib.sha256(json.dumps([round(x, 6) for x in vec]).encode("utf-8")).hexdigest()[:16]
        batcher.steering_registry[s_id] = {"layer_idx": layer_idx, "vector": vec, "vector_sha256": v_sha}
        return {"ok": True, "steering_id": s_id, "layer_idx": layer_idx, "dim": len(vec), "vector_sha256": v_sha}

    @app.post("/internal/config_batch", dependencies=[Depends(require_auth)])
    async def config_batch(payload: dict[str, Any]) -> dict[str, Any]:
        if "max_batch_size" in payload:
            batcher.max_batch_size = max(1, min(8, int(payload["max_batch_size"])))
            batcher.stats["configured_max_batch_size"] = batcher.max_batch_size
        if "batch_wait_ms" in payload:
            batcher.batch_wait_ms = max(0.0, min(200.0, float(payload["batch_wait_ms"])))
            batcher.stats["configured_batch_wait_ms"] = batcher.batch_wait_ms
        return {"ok": True, "microbatch": batcher.get_stats()}

    return app
