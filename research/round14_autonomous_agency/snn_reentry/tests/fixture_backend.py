"""Fixed TEST FIXTURE backend implementing the runtime's backend interface.

This is NOT a language model, NOT a fallback, and NOT used for research runs or
any simulated research score.  It exists only so interface/invariant tests can
exercise orchestration without a real 9B asset.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Callable

import numpy as np

from reentry.model_entry import GenerationRequest, GenerationResult
from reentry.protocol import ProtocolError
from reentry.sampling import make_rng, sample_next_token


class FixtureTokenizer:
    """Byte-to-id fixture; empty text maps to zero ids and inserts nothing."""

    def __init__(self, bos_token_id: int | None = 1) -> None:
        self.bos_token_id = bos_token_id
        self.eos_token_id = 0
        self.vocab_size = 128

    def __len__(self) -> int:
        return self.vocab_size

    def encode_exact_text(self, text: str) -> list[int]:
        if not text:
            return []
        return [10 + (b % 100) for b in text.encode("utf-8")]

    def decode_ids(self, ids: list[int]) -> str:
        if not ids:
            return ""
        return "fixture:" + ",".join(str(int(x)) for x in ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.decode_ids(ids)


@dataclass
class FixtureBackend:
    hidden_dim: int = 32
    bos_token: int | None = 1
    output_mode: str = "nonempty"       # nonempty | direct_end | empty_text | fail
    fail_phase: str = ""
    hidden_mode: str = "zero"           # zero | analog | strong
    output_len_by_phase: dict[str, int] = field(default_factory=lambda: {
        "first_generation": 4, "unrelated": 3, "reentry": 2,
    })
    calls: list[dict[str, Any]] = field(default_factory=list)

    def identity(self) -> dict[str, Any]:
        return {
            "backend_class": "FixtureBackendNotAModel",
            "expected_base": "01-ai/Yi-1.5-9B",
            "expected_adapter": "v18",
            "hidden_size": int(self.hidden_dim),
            "vocab_size": 128,
            "bos_token_id": self.bos_token,
            "eos_token_ids": [0],
            "active_adapters": ["v18"],
            "trainable_parameters": 0,
            "model_eval": True,
            "device": "fixture-cpu",
        }

    def bos_token_id(self) -> int | None:
        return self.bos_token

    def encode_exact_text(self, text: str) -> list[int]:
        return FixtureTokenizer(self.bos_token).encode_exact_text(text)

    def decode_ids(self, ids: list[int]) -> str:
        if self.output_mode == "empty_text" and ids:
            return "   "
        return FixtureTokenizer(self.bos_token).decode_ids(ids)

    def _hidden(self, prompt_ids: list[int], step: int) -> np.ndarray:
        if self.hidden_mode == "zero":
            return np.zeros(self.hidden_dim, dtype=np.float64)
        if self.hidden_mode == "strong":
            base = 20.0 if (sum(prompt_ids) + step) % 2 == 0 else -20.0
            return np.full(self.hidden_dim, base, dtype=np.float64)
        base = (1.0 + ((sum(prompt_ids) + 3 * step) % 5)) / 3.0
        return np.linspace(-1.0, 1.0, self.hidden_dim, dtype=np.float64) * base

    def _logits(self, step: int) -> np.ndarray:
        # Fixed non-semantic logits; only used to test RNG/stream interfaces.
        x = np.arange(128, dtype=np.float64)
        return (np.sin((x + 1.0) * (step + 1.0) * 0.17) * 1.5).astype(np.float64)

    def generate(self, request: GenerationRequest,
                 on_step: Callable[[np.ndarray, int, str], None] | None = None) -> GenerationResult:
        if not request.fresh_cache:
            raise ProtocolError("fixture backend requires fresh_cache=True")
        self.calls.append({
            "phase": request.phase,
            "input_ids": list(request.input_ids),
            "max_new_tokens": int(request.max_new_tokens),
            "decode_seed": int(request.decode_seed),
            "fresh_cache": bool(request.fresh_cache),
            "capture_layer_index": request.capture_layer_index,
            "modulation_active": bool(request.modulation.active) if request.modulation is not None else False,
            "modulation_mode": request.modulation.mode if request.modulation is not None else "none",
            "modulation_layer_index": request.modulation_layer_index,
            "modulation_trace_sha256": (
                hashlib.sha256(
                    np.ascontiguousarray(request.modulation.snn_trace, dtype=np.float64).tobytes()
                ).hexdigest()
                if request.modulation is not None else None
            ),
        })
        if self.fail_phase == request.phase:
            raise RuntimeError(f"fixture failure in phase {request.phase}")

        rng = make_rng(request.decode_seed)
        generated: list[int] = []
        finish_reason = "length"

        if self.output_mode == "direct_end":
            if on_step is not None:
                on_step(self._hidden(list(request.input_ids), 0), 0, "scene_prefill")
            finish_reason = "stop"
            return GenerationResult(
                status="called_direct_end", prompt_ids=list(request.input_ids), output_ids=[],
                output_text="", finish_reason=finish_reason, used_fresh_cache=True, branch_meta={},
            )

        n_tokens = int(self.output_len_by_phase.get(request.phase, 2))
        n_tokens = max(1, min(n_tokens, int(request.max_new_tokens)))
        # Prefill step plus generated-token forward steps, mirroring the real loop.
        for step in range(n_tokens):
            if on_step is not None:
                kind = "scene_prefill" if step == 0 else "generated_token_feedback"
                on_step(self._hidden(list(request.input_ids), step), step, kind)
            tok = sample_next_token(
                self._logits(step),
                temperature=request.temperature,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
                rng=rng,
                previous_token_ids=generated,
            )
            if int(tok) in set(int(s) for s in request.stop_token_ids):
                finish_reason = "stop"
                tok = None
                break
            generated.append(int(tok))
        if generated:
            text = self.decode_ids(generated)
            status = "called_nonempty" if text.strip() else "called_empty_text"
        else:
            status = "called_direct_end" if finish_reason == "stop" else "called_empty_text"
            text = ""
        return GenerationResult(
            status=status,
            prompt_ids=list(request.input_ids),
            output_ids=list(generated),
            output_text=text,
            finish_reason=finish_reason,
            used_fresh_cache=True,
            branch_meta={},
        )
