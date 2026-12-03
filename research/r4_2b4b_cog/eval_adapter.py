"""Frozen-model interface for Round 4. Stage 1 only constructs SmolCPUBackend.

Single-item methods return the final token's hidden state and next-token logits
or a bounded greedy continuation. All lengths exclude batch padding. A prefix
is a CPU matrix [slots, hidden_size], preceding the text embeddings. A readout
fused with body data AFTER this API adds zero LM slots.

HF CPU batches retain input order; omit logits when only training a readout.
generate_batch(..., return_hidden=True) consumes the final emitted ID as well,
without any decode/encode roundtrip. Stage 2's optional load_gguf_backend()
requires explicit authorization and EOS IDs from that model's GGUF metadata.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT.parent / "astra_bridge_lab" / "model_cache" / "SmolLM2-135M"
GGUF_BRIDGE_PATH = ROOT.parent / "r4_shared" / "gguf_gpu_bridge.py"
MODEL_SHA256 = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"


@dataclass(frozen=True)
class Feature:
    hidden: Any                 # CPU float32 ndarray [hidden_size]
    logits: Any | None          # CPU float32 ndarray [vocab_size]
    text_tokens: int
    prefix_slots: int

    @property
    def kv_tokens(self) -> int:
        """Logical context slots, even for an uncached feature forward."""
        return self.text_tokens + self.prefix_slots


@dataclass(frozen=True)
class Thought:
    text: str
    token_ids: tuple[int, ...]  # Includes EOS when emitted.
    prompt_tokens: int
    hidden: Any | None = None   # Optional hidden of final consumed token.

    @property
    def generated_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def kv_tokens(self) -> int:
        """Logical length for a readout including every emitted token."""
        return self.prompt_tokens + self.generated_tokens


class ModelBackend(ABC):
    supports_continuous_prefix = False

    @abstractmethod
    def extract_hidden_and_logits(self, text: str, continuous_prefix=None) -> Feature:
        """Return final hidden and full logits. Reject an unsupported prefix."""

    @abstractmethod
    def generate_short_thought(self, prompt: str, max_tokens: int = 16) -> Thought:
        """Independent greedy generation, stopping at EOS or max_tokens (0..16)."""

    def extract_batch(self, texts, continuous_prefixes=None, *, batch_size=16,
                      return_logits=False) -> list[Feature]:
        prefixes = [None] * len(texts) if continuous_prefixes is None else continuous_prefixes
        if len(prefixes) != len(texts):
            raise ValueError("Supply one prefix per text")
        if any(p is not None for p in prefixes) and not self.supports_continuous_prefix:
            raise NotImplementedError("Backend has no verified mixed continuous/text prefix path")
        features = []
        for text, prefix in zip(texts, prefixes):
            f = self.extract_hidden_and_logits(text, prefix)
            features.append(f if return_logits else Feature(f.hidden, None, f.text_tokens, f.prefix_slots))
        return features

    def generate_batch(self, prompts, max_tokens=16, *, batch_size=16,
                       return_hidden=False) -> list[Thought]:
        if return_hidden:
            raise NotImplementedError("Backend must supply hidden after exact generated IDs")
        return [self.generate_short_thought(p, max_tokens) for p in prompts]


def _cpu_environment():
    sys.dont_write_bytecode = True
    runtime = ROOT / "_runtime"
    tmp = runtime / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(tmp)
    for key in ("TMPDIR", "TEMP", "TMP"):
        os.environ[key] = str(tmp)
    for key, sub in {
        "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HUGGINGFACE_HUB_CACHE": "hf/hub",
        "HF_MODULES_CACHE": "hf/modules", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "xdg",
        "TORCHINDUCTOR_CACHE_DIR": "inductor", "TRITON_CACHE_DIR": "triton",
        "MPLCONFIGDIR": "matplotlib",
    }.items():
        os.environ[key] = str(runtime / sub)
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "4"


def _batches(lengths, batch_size):
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    for start in range(0, len(order), batch_size):
        yield order[start:start + batch_size]


class SmolCPUBackend(ModelBackend):
    supports_continuous_prefix = True

    def __init__(self):
        _cpu_environment()
        import torch

        if torch.version.cuda is not None:
            raise RuntimeError("Stage 1 requires the installed CPU-only PyTorch build")
        torch.set_num_threads(4)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # May already be fixed by the caller.
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with (MODEL_PATH / "model.safetensors").open("rb") as weights:
            if hashlib.file_digest(weights, "sha256").hexdigest() != MODEL_SHA256:
                raise ValueError("Local SmolLM2-135M weights differ from the pinned SHA-256")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_PATH), local_files_only=True, trust_remote_code=False, use_fast=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_PATH), dtype=torch.float32, attn_implementation="sdpa",
            local_files_only=True, trust_remote_code=False, use_safetensors=True,
        ).cpu().eval().requires_grad_(False)
        self.hidden_size = self.model.config.hidden_size
        self.max_context = self.model.config.max_position_embeddings
        self.eos_id = self.tokenizer.eos_token_id
        self.pad_id = self.eos_id

    def _tokens(self, texts: Sequence[str]):
        if isinstance(texts, (str, bytes)) or any(not isinstance(t, str) for t in texts):
            raise TypeError("Expected a sequence of strings")
        if not texts:
            return []
        return self.tokenizer(list(texts), add_special_tokens=False, padding=False,
                              return_attention_mask=False)["input_ids"]

    def _prefix(self, value):
        if value is None:
            return None
        t = self.torch
        if isinstance(value, t.Tensor) and value.device.type != "cpu":
            raise ValueError("Continuous prefix must reside on the CPU")
        prefix = t.as_tensor(value, dtype=t.float32, device="cpu").detach()
        if prefix.ndim != 2 or prefix.shape[1] != self.hidden_size:
            raise ValueError(f"Expected [slots,{self.hidden_size}] continuous prefix")
        if not t.isfinite(prefix).all().item():
            raise ValueError("Continuous prefix contains NaN or Inf")
        return prefix

    def _last(self, ids, prefixes):
        t = self.torch
        nslots = [0 if p is None else len(p) for p in prefixes]
        lengths = [p + len(row) for p, row in zip(nslots, ids)]
        width = max(lengths)
        if min(lengths) <= 0 or width > self.max_context:
            raise ValueError(f"Context length must be in 1..{self.max_context}")
        padded = t.full((len(ids), width), self.pad_id, dtype=t.long, device="cpu")
        for i, row in enumerate(ids):
            padded[i, nslots[i]:lengths[i]] = t.tensor(row, dtype=t.long, device="cpu")
        mask = None
        if min(lengths) != width:
            mask = t.arange(width, device="cpu")[None, :] < t.tensor(lengths, device="cpu")[:, None]
        if any(nslots):
            emb = self.model.get_input_embeddings()(padded)
            for i, p in enumerate(prefixes):
                if nslots[i]:
                    emb[i, :nslots[i]] = p
            inputs = {"inputs_embeds": emb}
        else:
            inputs = {"input_ids": padded}
        out = self.model.model(**inputs, attention_mask=mask, use_cache=False)
        return out.last_hidden_state[t.arange(len(ids), device="cpu"),
                                     t.tensor(lengths, device="cpu") - 1]

    def extract_hidden_and_logits(self, text, continuous_prefix=None):
        return self.extract_batch([text], [continuous_prefix], return_logits=True)[0]

    def extract_batch(self, texts, continuous_prefixes=None, *, batch_size=16,
                      return_logits=False):
        ids = self._tokens(texts)
        prefixes = ([None] * len(ids) if continuous_prefixes is None else
                    [self._prefix(p) for p in continuous_prefixes])
        if len(prefixes) != len(ids):
            raise ValueError("Supply one prefix per text")
        slots = [0 if p is None else len(p) for p in prefixes]
        results = [None] * len(ids)
        lengths = [n + len(row) for n, row in zip(slots, ids)]
        with self.torch.inference_mode():
            for ix in _batches(lengths, batch_size):
                h = self._last([ids[j] for j in ix], [prefixes[j] for j in ix])
                logits = self.model.get_output_embeddings()(h).numpy() if return_logits else None
                h = h.numpy()
                for b, j in enumerate(ix):
                    results[j] = Feature(h[b], None if logits is None else logits[b],
                                         len(ids[j]), slots[j])
        return results

    def generate_short_thought(self, prompt, max_tokens=16):
        return self.generate_batch([prompt], max_tokens)[0]

    def generate_batch(self, prompts, max_tokens=16, *, batch_size=16, return_hidden=False):
        if type(max_tokens) is not int or not 0 <= max_tokens <= 16:
            raise ValueError("max_tokens must be an integer in 0..16")
        ids = self._tokens(prompts)
        lengths = [len(row) for row in ids]
        if lengths and (min(lengths) <= 0 or max(lengths) + max_tokens > self.max_context):
            raise ValueError("Provide nonempty prompts with space for the generation budget")
        results = [None] * len(ids)
        with self.torch.inference_mode():
            for ix in _batches(lengths, batch_size):
                segment = self._generate_group([ids[j] for j in ix], max_tokens, return_hidden)
                for j, result in zip(ix, segment):
                    results[j] = result
        return results

    def _generate_group(self, ids, budget, return_hidden):
        t = self.torch
        width = max(map(len, ids))
        shape = (len(ids), width)
        current = t.full(shape, self.pad_id, dtype=t.long, device="cpu")
        mask = t.zeros(shape, dtype=t.long, device="cpu")
        for i, row in enumerate(ids):
            current[i, -len(row):] = t.tensor(row, dtype=t.long, device="cpu")
            mask[i, -len(row):] = 1
        pos = (mask.cumsum(dim=1) - 1).clamp_min_(0)
        active = [True] * len(ids)
        outputs = [[] for _ in ids]
        final_h = [None] * len(ids)
        cache = None
        capture = []
        # Step zero consumes the prompt. Step n consumes the nth emitted ID.
        for step in range(budget + int(return_hidden)):
            out = self.model.model(input_ids=current, attention_mask=mask, position_ids=pos,
                                   past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            h = out.last_hidden_state[:, -1, :]
            if step == 0 and budget == 0:
                capture = list(range(len(ids)))
            for i in capture:
                final_h[i] = h[i].numpy().copy()
            if step == budget or not any(active):
                break
            nxt = self.model.get_output_embeddings()(h).argmax(dim=-1)
            choices = nxt.tolist()
            capture = []
            for i, (live, token) in enumerate(zip(active, choices)):
                if live:
                    outputs[i].append(token)
                    if token == self.eos_id or step + 1 == budget:
                        active[i] = False
                        if return_hidden:
                            capture.append(i)
            if not any(active) and not capture:
                break
            current = nxt[:, None]
            pos = pos[:, -1:] + 1
            mask = t.cat([mask, t.ones_like(current)], dim=1)
        return [
            Thought(self.tokenizer.decode(row, skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False),
                    tuple(row), len(prompt), hidden)
            for row, prompt, hidden in zip(outputs, ids, final_h)
        ]


class _GGUFBackend(ModelBackend):
    """Single-sequence GGUFBridge adapter. All rows start from an empty KV cache."""

    def __init__(self, bridge, eos_token_ids, verify_prefix):
        import numpy as np
        self.bridge = bridge
        self.hidden_size = bridge.dim
        self.eos_ids = frozenset(eos_token_ids)
        if not self.eos_ids or not all(type(i) is int and 0 <= i < bridge.vocab_size
                                      for i in self.eos_ids):
            raise ValueError("Supply valid EOS IDs from the selected model's GGUF metadata")
        if verify_prefix:
            ids = bridge.tokenize("A blue notebook has pages.")
            if len(ids) < 2:
                raise ValueError("Prefix equivalence gate needs at least two tokens")
            bridge.reset()
            ref, h = bridge.forward(tokens=ids, return_hidden=True)
            bridge.reset()
            bridge.forward(embd=bridge.token_embeddings(ids[:1]))
            z, mixed = bridge.forward(tokens=ids[1:], return_hidden=True)
            self.prefix_gate = (float(np.max(np.abs(ref - z))), float(np.max(np.abs(h - mixed))))
            self.supports_continuous_prefix = bool(np.isfinite(self.prefix_gate).all()
                                                   and max(self.prefix_gate) <= .001
                                                   and np.argmax(z) == np.argmax(ref))
            bridge.reset()
        else:
            self.prefix_gate = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.bridge.close()

    def extract_hidden_and_logits(self, text, continuous_prefix=None):
        b = self.bridge
        ids = b.tokenize(text)
        n = 0 if continuous_prefix is None else len(continuous_prefix)
        if continuous_prefix is not None and not self.supports_continuous_prefix:
            raise NotImplementedError("Continuous prefix disabled: mixed-input gate did not pass")
        if not 0 < len(ids) + n <= b.ctx:
            raise ValueError("Input is empty or exceeds the GGUF context")
        b.reset()
        if n:
            out = b.forward(embd=continuous_prefix, return_hidden=not ids)
        if ids:
            out = b.forward(tokens=ids, return_hidden=True)
        logits, hidden = out
        return Feature(hidden, logits, len(ids), n)

    def generate_short_thought(self, prompt, max_tokens=16):
        return self.generate_batch([prompt], max_tokens)[0]

    def generate_batch(self, prompts, max_tokens=16, *, batch_size=16, return_hidden=False):
        if type(max_tokens) is not int or not 0 <= max_tokens <= 16:
            raise ValueError("max_tokens must be an integer in 0..16")
        b = self.bridge
        results = []
        for prompt in prompts:
            ids = b.tokenize(prompt)
            if not ids or len(ids) + max_tokens > b.ctx:
                raise ValueError("Provide nonempty prompts with space for the generation budget")
            b.reset()
            generated, hidden = [], None
            current = ids
            for _ in range(max_tokens):
                logits = b.forward(tokens=current)
                token = int(logits.argmax())
                generated.append(token)
                current = [token]
                if token in self.eos_ids:
                    break
            if return_hidden:
                _, hidden = b.forward(tokens=current, return_hidden=True)
            results.append(Thought(b.detokenize(generated) if generated else "", tuple(generated),
                                   len(ids), hidden))
        return results


def load_gguf_backend(*, stage2_authorized=False, bridge_factory: Callable | None = None,
                      **kwargs) -> ModelBackend:
    """Only after release: supply model='2b' or '4b', eos_token_ids=[...], and
    optional verify_prefix=True. The default wraps r4_shared.GGUFBridge. A
    successful equivalence gate enables mixed prefix/text; late fusion needs
    only text. bridge_factory(shared_module, **kwargs) supports alternate ABIs.
    """
    if not stage2_authorized:
        raise PermissionError("Stage 2 authorization is required before loading the shared bridge")
    if not GGUF_BRIDGE_PATH.is_file():
        raise FileNotFoundError(GGUF_BRIDGE_PATH)
    spec = importlib.util.spec_from_file_location("r4_shared_gguf_gpu_bridge", GGUF_BRIDGE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load shared module {GGUF_BRIDGE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        if bridge_factory is not None:
            backend = bridge_factory(module, **kwargs)
        elif callable(getattr(module, "create_eval_backend", None)):
            backend = module.create_eval_backend(**kwargs)
        elif hasattr(module, "GGUFBridge"):
            if not (GGUF_BRIDGE_PATH.parent / "r4_llama.dll").is_file():
                raise FileNotFoundError("Track 4A must provide r4_llama.dll in r4_shared")
            eos = kwargs.pop("eos_token_ids", None)
            if not eos:
                raise ValueError("Set eos_token_ids from the selected GGUF metadata")
            verify_prefix = kwargs.pop("verify_prefix", False)
            bridge = module.GGUFBridge(**kwargs)
            try:
                backend = _GGUFBackend(bridge, eos, verify_prefix)
            except BaseException:
                bridge.close()
                raise
        else:
            raise TypeError("Supply bridge_factory(shared_module, **kwargs) for Track 4A's ABI")
        if not isinstance(backend, ModelBackend):
            raise TypeError("GGUF adapter must implement ModelBackend")
        return backend
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
