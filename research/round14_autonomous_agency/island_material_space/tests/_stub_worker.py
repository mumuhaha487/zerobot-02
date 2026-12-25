"""Test-only CPU tiny PyTorch stub backend & subprocess worker (NOT a 9B model, never wired into CLI)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_material_9b as rm  # type: ignore
from scene_memory import make_shared_context  # type: ignore

STUB_BACKEND_KIND = "test_cpu_stub_not_9b"
STUB_LAYER_INDEX = 1
STUB_HIDDEN_SIZE = 16
STUB_VOCAB_SIZE = 96

# Fixed tiny reversible byte-free token table for deterministic pipeline tests only.
_SPECIAL_STRINGS = (
    '{"base_version":1,"objects":{"c1":{"x":3,"y":3,"shape":"disc","material":"clay"}}}',
    '{"base_version":2,"objects":{"s1":{"shape":"ring"}}}',
    '{"base_version":1,"objects":{"s1":{"shape":"ring"}}}',
    "私有见闻_含新增物",
    "私有见闻_仅初物",
    "私有见闻_见无关物",
    "私有日记_无改动",
    "片段A",
    "片段B",
    "片段C",
)


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int, scale: float) -> None:
        super().__init__()
        self.hidden = hidden
        self.scale = scale

    def forward(self, x: torch.Tensor, pos_offset: int) -> torch.Tensor:
        # Position- and content-dependent deterministic hidden (no randomness).
        seq_len = x.shape[1]
        pos = torch.arange(pos_offset, pos_offset + seq_len, device=x.device, dtype=x.dtype).view(1, seq_len, 1)
        return x * self.scale + (pos + 1.0) * 0.25


class _TinyCausalModel(nn.Module):
    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        with torch.no_grad():
            g = torch.Generator().manual_seed(1234)
            self.embed.weight.copy_(torch.randn(vocab, hidden, generator=g) * 1.5)
        self.layers = nn.ModuleList([_TinyBlock(hidden, 1.0), _TinyBlock(hidden, 1.25)])
        self.vocab = vocab
        self.hidden = hidden
        # Test-only script controller (set before each generation call by backend).
        self.scripted_ids: list[int] = [2]
        self.forward_trace: list[dict[str, Any]] = []
        self.fail_after_decode_step: int | None = None

    def forward(self, input_ids: torch.Tensor, past_key_values: dict[str, Any] | None = None, use_cache: bool = True):
        if past_key_values is None:
            pos_offset = 0
            all_ids = input_ids.clone()
            is_prefill = True
        else:
            pos_offset = int(past_key_values["len"])
            all_ids = torch.cat([past_key_values["all_ids"], input_ids], dim=1)
            is_prefill = False

        decode_step = None if is_prefill else int(past_key_values["decode_step"])
        self.forward_trace.append({
            "is_prefill": is_prefill,
            "pos_offset": pos_offset,
            "input_ids": input_ids[0].tolist(),
            "total_len": int(all_ids.shape[1]),
        })
        if (not is_prefill) and self.fail_after_decode_step is not None and decode_step == self.fail_after_decode_step:
            raise RuntimeError("injected_mid_call_failure")

        h = self.embed(input_ids)
        for blk in self.layers:
            out = blk(h, pos_offset)
            h = out[0] if isinstance(out, tuple) else out

        # Deterministic next-token logits picking scripted_ids[cursor] cleanly.
        cursor = 0 if is_prefill else (decode_step + 1)
        logits = torch.full((1, input_ids.shape[1], self.vocab), -50.0, dtype=torch.float32)
        if cursor < len(self.scripted_ids):
            target = int(self.scripted_ids[cursor])
            logits[0, -1, target] = 50.0
        else:
            logits[0, -1, 2] = 50.0

        new_kv = (
            {"len": int(all_ids.shape[1]), "all_ids": all_ids, "decode_step": 0 if is_prefill else decode_step + 1}
            if use_cache
            else None
        )
        return SimpleNamespace(logits=logits, past_key_values=new_kv)


class TinyFakeBackend:
    """Small deterministic CPU torch backend mimicking layer-hooked CausalLM."""

    def __init__(
        self,
        *,
        load_elapsed_sec: float = 0.01,
        weight_sha: str = "stub_weight_sha_v1",
        mode: str = "normal",
        hidden_size: int = STUB_HIDDEN_SIZE,
    ) -> None:
        self.torch = torch
        self.device = "cpu"
        self.hidden_size = int(hidden_size)
        self.layer_index = STUB_LAYER_INDEX
        self.stop_token_ids = (2,)
        self.model = _TinyCausalModel(STUB_VOCAB_SIZE, self.hidden_size)
        self.model.eval()
        self.layers = self.model.layers
        self.mode = mode
        self.perceive_calls: list[str] = []
        self._id_to_tok: dict[int, str] = {10 + i: s for i, s in enumerate(_SPECIAL_STRINGS)}
        self._tok_to_id: dict[str, int] = {s: 10 + i for i, s in enumerate(_SPECIAL_STRINGS)}
        self.identity_info = {
            "is_formal": False,
            "kind": STUB_BACKEND_KIND,
            "model_role": "cpu_unit_test_stub_not_9b",
            "hidden_size": self.hidden_size,
            "num_hidden_layers": len(self.layers),
            "layer_index": self.layer_index,
            "device": "cpu",
            "files_sha256": {"stub.safetensors": weight_sha},
            "load_elapsed_sec": float(load_elapsed_sec),
            "cuda_allocated_after_load_mb": 0.0,
        }

    def tokenize_raw(self, text: str) -> list[int]:
        if text in self._tok_to_id:
            return [self._tok_to_id[text]]
        # Include observable object presence markers in deterministic prefix IDs.
        ids = [1]
        if '"c1"' in text:
            ids.append(30)
        if '"u1"' in text:
            ids.append(31)
        if '"s1"' in text:
            ids.append(32)
        if '"s2"' in text:
            ids.append(33)
        if '"shape":"ring"' in text:
            ids.append(34)
        for b in text.encode("utf-8")[:6]:
            ids.append(40 + (b % 40))
        return ids

    def decode_tokens(self, ids: list[int]) -> str:
        return "".join(self._id_to_tok.get(int(i), f"<{int(i)}>") for i in ids)

    def _select_script(self, text: str) -> list[int]:
        # Strictly deterministic scripted outputs based on test mode and objective text tokens.
        if self.mode == "no_action":
            return [self._tok_to_id["私有日记_无改动"], 2]
        if self.mode == "fail_mid_call":
            self.model.fail_after_decode_step = 1
            return [self._tok_to_id["片段A"], self._tok_to_id["片段B"], self._tok_to_id["片段C"], 2]
        if self.mode == "single_obj_modify":
            if "第0时刻" in text:
                return [self._tok_to_id['{"base_version":1,"objects":{"s1":{"shape":"ring"}}}'], 2]
            return [self._tok_to_id["私有日记_无改动"], 2]
        # Default "normal": valid mutation at tick 0 (c1 create), distinct perception echo at tick 1+,
        # second valid mutation at tick 2 (s1 modify) to verify no second first-mutation cut!
        if "第0时刻" in text:
            return [self._tok_to_id['{"base_version":1,"objects":{"c1":{"x":3,"y":3,"shape":"disc","material":"clay"}}}'], 2]
        if "第2时刻" in text:
            return [self._tok_to_id['{"base_version":2,"objects":{"s1":{"shape":"ring"}}}'], 2]
        if '"c1"' in text:
            return [self._tok_to_id["私有见闻_含新增物"], 2]
        if '"u1"' in text:
            return [self._tok_to_id["私有见闻_见无关物"], 2]
        return [self._tok_to_id["私有见闻_仅初物"], 2]

    def perceive_text(
        self,
        text: str,
        *,
        on_token_hidden: Callable[[np.ndarray, int], None],
        max_tokens: int = 256,
    ) -> dict[str, Any]:
        self.perceive_calls.append(text)
        ids = self.tokenize_raw(text)[:max_tokens]
        captured: list[np.ndarray] = []

        def _cap(_m: Any, _i: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            captured.append(h[0, :, :].detach().to(torch.float64).cpu().numpy())
            return out

        handle = self.layers[self.layer_index].register_forward_hook(_cap)
        try:
            with torch.inference_mode():
                self.model.scripted_ids = self._select_script(text)
                inp = torch.tensor([ids], dtype=torch.long, device=self.device)
                out = self.model(input_ids=inp, use_cache=False)
                dtype_str = str(out.logits.dtype)
        finally:
            handle.remove()

        h_seq = captured[0]
        for pos in range(len(ids)):
            on_token_hidden(h_seq[pos], pos)
        # Re-arm script for the upcoming generation call on the exact same text.
        self.model.scripted_ids = self._select_script(text)
        return {"token_ids": ids, "dtype": dtype_str, "tokens_fed": len(ids)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("init", "resume"))
    ap.add_argument("--home", type=Path, required=True)
    ap.add_argument("--windows", type=int, required=True)
    ap.add_argument("--load-sec", type=float, default=0.01)
    ap.add_argument("--weight-sha", type=str, default="stub_weight_sha_v1")
    ap.add_argument("--mode", type=str, default="normal")
    ap.add_argument("--run-cf", action="store_true")
    ap.add_argument("--cf-windows", type=int, default=4)
    args = ap.parse_args()

    backend = TinyFakeBackend(load_elapsed_sec=args.load_sec, weight_sha=args.weight_sha, mode=args.mode)
    proto, maps = make_shared_context(backend.hidden_size)
    if args.action == "init":
        res = rm.run_open_9b_column(
            backend,
            proto,
            maps,
            args.home,
            max_windows=args.windows,
            backend_kind=STUB_BACKEND_KIND,
            is_formal=False,
            layer_index=STUB_LAYER_INDEX,
            counterfactual_windows=args.cf_windows,
            run_counterfactuals=args.run_cf,
        )
    else:
        res = rm.resume_open_9b_column(
            args.home,
            backend,
            proto,
            maps,
            add_windows=args.windows,
            backend_kind=STUB_BACKEND_KIND,
            is_formal=False,
            layer_index=STUB_LAYER_INDEX,
            counterfactual_windows=args.cf_windows,
            run_counterfactuals=args.run_cf,
        )
    print(json.dumps({"ok": True, "tick_end": res["tick_end"], "windows_run": res["windows_run"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
