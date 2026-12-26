"""Explicit real-model entry for frozen 01-ai/Yi-1.5-9B Base + v18.

This entry never downloads, never falls back to a fixture or a smaller model,
and fails explicitly when local assets or dependencies are absent.  It has not
been executed with the real 9B in the current offline environment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .branch import ModulationSpec, TorchActivationBranch, modulation_meta
from .protocol import (
    EmptyStartInputError,
    FormalAssetError,
    MissingDependencyError,
    Protocol,
    ProtocolError,
    sha256_bytes,
    sha256_file,
)
from .sampling import make_rng, sample_next_token


@dataclass
class GenerationRequest:
    phase: str
    input_ids: list[int]
    max_new_tokens: int
    decode_seed: int
    temperature: float
    top_p: float
    repetition_penalty: float
    stop_token_ids: tuple[int, ...]
    capture_layer_index: int | None
    fresh_cache: bool = True
    modulation: ModulationSpec | None = None
    modulation_layer_index: int | None = None


@dataclass
class GenerationResult:
    status: str
    prompt_ids: list[int]
    output_ids: list[int]
    output_text: str
    finish_reason: str
    error: str = ""
    used_fresh_cache: bool = True
    branch_meta: dict[str, Any] = field(default_factory=dict)


def _offline_env(out_dir: Path) -> dict[str, str]:
    hf_home = out_dir / "_hf_home"
    hf_home.mkdir(parents=True, exist_ok=True)
    vals = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HOME": str(hf_home),
    }
    os.environ.update(vals)
    return vals


def _find_weight_files(model_dir: Path) -> list[Path]:
    pats = ("*.safetensors", "*.bin", "*.pt", "*.pth")
    found: list[Path] = []
    for pat in pats:
        found.extend(sorted(model_dir.glob(pat)))
    return [p for p in found if p.is_file() and p.stat().st_size > 0]


def _has_tokenizer_files(model_dir: Path) -> bool:
    names = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json")
    return any((model_dir / name).is_file() for name in names)


def validate_local_assets(model_path: str | Path, adapter_path: str | Path) -> dict[str, Any]:
    """Check explicit local directories before importing a model library."""
    mp = Path(model_path).expanduser().resolve()
    ap = Path(adapter_path).expanduser().resolve()
    errors: list[str] = []
    if not mp.is_dir():
        errors.append(f"model_path is not an existing local directory: {mp}")
    else:
        if not (mp / "config.json").is_file():
            errors.append(f"missing model config.json in {mp}")
        if not _has_tokenizer_files(mp):
            errors.append(f"missing tokenizer files in {mp}")
        if not _find_weight_files(mp):
            errors.append(f"missing local model weight files (*.safetensors/*.bin) in {mp}")
    if not ap.is_dir():
        errors.append(f"adapter_path is not an existing local directory: {ap}")
    else:
        if not (ap / "adapter_config.json").is_file():
            errors.append(f"missing adapter_config.json in {ap}")
        if not ((ap / "adapter_model.safetensors").is_file() or (ap / "adapter_model.bin").is_file()):
            errors.append(f"missing adapter_model.safetensors/.bin in {ap}")
    if errors:
        raise FormalAssetError("; ".join(errors))

    small_files: dict[str, str] = {}
    for p in [mp / "config.json", ap / "adapter_config.json"]:
        small_files[str(p)] = sha256_file(p)
    for pat in ("adapter_model.safetensors", "adapter_model.bin"):
        q = ap / pat
        if q.is_file():
            small_files[str(q)] = sha256_file(q)
    return {
        "model_path": str(mp),
        "adapter_path": str(ap),
        "model_weight_files": [
            {"name": p.name, "size_bytes": p.stat().st_size} for p in _find_weight_files(mp)
        ],
        "adapter_weight_sha256": {k: v for k, v in small_files.items() if "adapter" in Path(k).name},
        "config_sha256": {k: v for k, v in small_files.items() if Path(k).name == "config.json"},
    }


def _require_deps() -> dict[str, bool]:
    required = ("torch", "transformers", "peft", "bitsandbytes", "accelerate")
    present = {name: importlib.util.find_spec(name) is not None for name in required}
    missing = [name for name, ok in present.items() if not ok]
    if missing:
        raise MissingDependencyError(
            "missing real-model dependencies: " + ", ".join(missing) +
            " (nothing was installed or substituted)"
        )
    return present


def resolve_transformer_layers(model: Any) -> Any:
    """Locate the decoder layer ModuleList across PEFT/HF wrappers."""
    cur = model
    for attr in ("base_model", "model", "model"):
        nxt = getattr(cur, attr, None)
        if nxt is not None:
            cur = nxt
            if hasattr(cur, "layers"):
                return cur.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise FormalAssetError("could not locate decoder layers on the loaded model")


class FormalBackend:
    """Frozen Yi-1.5-9B Base + v18, NF4, local-only, no fallback."""

    def __init__(self, model_path: Path, adapter_path: Path, protocol: Protocol, layer_list: Any,
                 tokenizer: Any, model: Any, torch_mod: Any, asset_audit: dict[str, Any],
                 offline_env: dict[str, str], before_hashes: dict[str, str]) -> None:
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.protocol = protocol
        self.layers = layer_list
        self.tokenizer = tokenizer
        self.model = model
        self.torch = torch_mod
        self.asset_audit = asset_audit
        self.offline_env = offline_env
        self.before_hashes = before_hashes
        self.device = protocol.model.device
        self.active_adapters = tuple(self._active_adapters())
        self.trainable_parameters = int(sum(1 for p in self.model.parameters() if p.requires_grad))
        if self.trainable_parameters != 0:
            raise FormalAssetError("formal model is not frozen: trainable parameters remain")
        if protocol.model.expected_adapter_name not in self.active_adapters:
            raise FormalAssetError(
                f"v18 adapter is not active; active_adapters={self.active_adapters}"
            )
        bos = getattr(self.tokenizer, "bos_token_id", None)
        self._bos_token_id = int(bos) if isinstance(bos, (int, np.integer)) else None
        self._vocab_size = int(len(self.tokenizer))
        if self._bos_token_id is not None and not (0 <= self._bos_token_id < self._vocab_size):
            self._bos_token_id = None
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, (list, tuple)):
            self._eos_ids = tuple(int(x) for x in eos)
        elif isinstance(eos, (int, np.integer)):
            self._eos_ids = (int(eos),)
        else:
            self._eos_ids = ()
        self._stop_ids = tuple(sorted(set(self._eos_ids) | set(protocol.generation.stop_token_ids)))
        bad_stop = [t for t in self._stop_ids if not (0 <= t < self._vocab_size)]
        if bad_stop:
            raise FormalAssetError(f"stop token ids outside tokenizer vocabulary: {bad_stop}")
        self._inference_count = 0

    @classmethod
    def from_local_assets(cls, model_path: str | Path, adapter_path: str | Path,
                          protocol: Protocol, out_dir: str | Path) -> "FormalBackend":
        out = Path(out_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        asset_audit = validate_local_assets(model_path, adapter_path)
        env_vals = _offline_env(out)
        _require_deps()

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise MissingDependencyError("CUDA is not available; formal NF4 9B entry requires the authorized GPU runtime")
        if not str(protocol.model.device).startswith("cuda"):
            raise ProtocolError("formal entry requires a CUDA device profile")

        mp = Path(asset_audit["model_path"])
        ap = Path(asset_audit["adapter_path"])
        before_hashes = {
            str(p): sha256_file(p) for p in [mp / "config.json", ap / "adapter_config.json"]
            + [ap / n for n in ("adapter_model.safetensors", "adapter_model.bin") if (ap / n).is_file()]
        }
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(mp), local_files_only=True, use_fast=True, trust_remote_code=False
            )
            if protocol.model.load_4bit_nf4:
                req_cd = str(protocol.model.bnb_compute_dtype or "").strip().lower().replace("torch.", "")
                if req_cd != "float16":
                    raise ProtocolError(f"frozen T4 protocol requires bnb_compute_dtype='float16', got {protocol.model.bnb_compute_dtype!r}")
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=bool(protocol.model.bnb_4bit_use_double_quant),
                    bnb_4bit_compute_dtype=torch.float16,
                )
            else:
                raise ProtocolError("frozen protocol requires NF4 4-bit")
            base = AutoModelForCausalLM.from_pretrained(
                str(mp),
                quantization_config=bnb,
                device_map={"": protocol.model.device},
                low_cpu_mem_usage=True,
                local_files_only=True,
                trust_remote_code=False,
            )
            model = PeftModel.from_pretrained(
                base, str(ap), adapter_name=protocol.model.expected_adapter_name, is_trainable=False
            )
        except (FormalAssetError, MissingDependencyError, ProtocolError):
            raise
        except Exception as exc:
            raise FormalAssetError(f"failed to load explicit formal assets offline: {type(exc).__name__}: {exc}") from exc

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        layers = resolve_transformer_layers(model)
        n_layers = len(layers)
        for idx_name, idx in (
            ("capture_layer_index", protocol.model.capture_layer_index),
            ("modulation_layer_index", protocol.model.modulation_layer_index),
        ):
            if not (0 <= idx < n_layers):
                raise FormalAssetError(f"{idx_name}={idx} outside model layer count {n_layers}")

        after_hashes = {p: sha256_file(Path(p)) for p in before_hashes}
        if after_hashes != before_hashes:
            raise FormalAssetError("local formal asset files changed during load; cache isolation failed")
        asset_audit["asset_files_unchanged_after_load"] = True
        asset_audit["offline_env"] = env_vals
        return cls(mp, ap, protocol, layers, tokenizer, model, torch, asset_audit, env_vals, before_hashes)

    def _active_adapters(self) -> list[str]:
        val = getattr(self.model, "active_adapters", None)
        if val is None:
            val = getattr(self.model, "active_adapter", None)
        if isinstance(val, str):
            return [val]
        if isinstance(val, (list, tuple)):
            return [str(x) for x in val]
        configs = getattr(self.model, "peft_config", {}) or {}
        return [str(k) for k in configs.keys()]

    def identity(self) -> dict[str, Any]:
        cfg = getattr(self.model, "config", None)
        peft_cfg = getattr(self.model, "peft_config", {}) or {}
        adapter_ranks = {}
        for k, v in peft_cfg.items():
            adapter_ranks[str(k)] = {
                "r": getattr(v, "r", None),
                "lora_alpha": getattr(v, "lora_alpha", None),
                "target_modules": sorted([str(x) for x in getattr(v, "target_modules", []) or []]),
            }
        hidden_size = getattr(cfg, "hidden_size", None)
        if hidden_size is None:
            raise FormalAssetError("model config has no hidden_size; cannot build shared maps")
        try:
            import transformers, peft
            versions = {"torch": self.torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
        except Exception:
            versions = {"torch": getattr(self.torch, "__version__", "unknown")}
        return {
            "backend_class": "FormalBackend",
            "expected_base": self.protocol.model.expected_base,
            "expected_adapter": self.protocol.model.expected_adapter_name,
            "config_model_type": getattr(cfg, "model_type", None),
            "config_name_or_path": getattr(cfg, "_name_or_path", None),
            "hidden_size": int(hidden_size),
            "num_hidden_layers": len(self.layers),
            "vocab_size": self._vocab_size,
            "bos_token_id": self._bos_token_id,
            "eos_token_ids": list(self._eos_ids),
            "stop_token_ids": list(self._stop_ids),
            "active_adapters": list(self.active_adapters),
            "adapter_configs": adapter_ranks,
            "trainable_parameters": self.trainable_parameters,
            "model_eval": not bool(getattr(self.model, "training", True)),
            "device": self.device,
            "offline_env": self.offline_env,
            "asset_audit": self.asset_audit,
            "versions": versions,
            "cuda_device_name": self.torch.cuda.get_device_name(0) if self.torch.cuda.is_available() else None,
        }

    def cuda_telemetry(self) -> dict[str, float | None]:
        """Transient per-call VRAM telemetry kept strictly separate from invariant model identity."""
        if not self.torch.cuda.is_available():
            return {"cuda_memory_allocated_mb": None, "cuda_max_memory_allocated_mb": None}
        return {
            "cuda_memory_allocated_mb": round(self.torch.cuda.memory_allocated() / (1024 * 1024), 2),
            "cuda_max_memory_allocated_mb": round(self.torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
        }

    def bos_token_id(self) -> int | None:
        return self._bos_token_id

    def encode_exact_text(self, text: str) -> list[int]:
        # No template, no chat markers, no implicit BOS/text are inserted.
        enc = self.tokenizer(text, add_special_tokens=False, return_attention_mask=False)
        ids = [int(x) for x in enc["input_ids"]]
        return ids

    def decode_ids(self, ids: list[int]) -> str:
        return str(self.tokenizer.decode(ids, skip_special_tokens=False))

    def generate(self, request: GenerationRequest,
                 on_step: Callable[[np.ndarray, int, str], None] | None = None) -> GenerationResult:
        if not request.fresh_cache:
            raise ProtocolError("every model call must use a fresh cache")
        if not request.input_ids:
            raise EmptyStartInputError("empty input_ids; no text or BOS was inserted")
        if any((not isinstance(t, (int, np.integer))) or t < 0 or t >= self._vocab_size for t in request.input_ids):
            raise ProtocolError("input token id outside tokenizer vocabulary")
        if request.capture_layer_index is not None and not (0 <= request.capture_layer_index < len(self.layers)):
            raise ProtocolError("capture layer index out of range")
        if request.modulation is not None and request.modulation.active:
            if request.modulation_layer_index is None:
                raise ProtocolError("modulation requires modulation_layer_index")
            if not (0 <= request.modulation_layer_index < len(self.layers)):
                raise ProtocolError("modulation layer index out of range")

        torch = self.torch
        device = next(self.model.parameters()).device
        rng = make_rng(request.decode_seed)
        stop_set = set(int(x) for x in request.stop_token_ids) | set(self._eos_ids)
        generated: list[int] = []
        finish_reason = "length"
        branch: TorchActivationBranch | None = None
        capture_handle: Any = None
        captured: dict[str, np.ndarray] = {}
        past = None
        attention_mask = None

        def _capture_hook(_module: Any, _inputs: Any, output: Any) -> Any:
            hs = output[0] if isinstance(output, tuple) else output
            if torch.is_tensor(hs) and hs.ndim == 3:
                captured["hidden"] = hs[0, -1, :].detach().to(dtype=torch.float32, device="cpu").numpy().astype(np.float64)
            return output

        failure_error = ""
        try:
            if request.capture_layer_index is not None:
                capture_handle = self.layers[request.capture_layer_index].register_forward_hook(_capture_hook)
            if request.modulation is not None and request.modulation.active:
                branch = TorchActivationBranch(
                    self.layers[int(request.modulation_layer_index)], request.modulation,
                    int(request.modulation_layer_index),
                ).attach()

            next_token: int | None = None
            for step in range(int(request.max_new_tokens)):
                if step == 0:
                    step_ids = torch.tensor([list(request.input_ids)], dtype=torch.long, device=device)
                    attention_mask = torch.ones_like(step_ids)
                else:
                    if next_token is None:
                        break
                    step_ids = torch.tensor([[int(next_token)]], dtype=torch.long, device=device)
                    attention_mask = torch.cat(
                        [attention_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1
                    )
                captured.clear()
                with torch.inference_mode():
                    out = self.model(
                        input_ids=step_ids,
                        attention_mask=attention_mask,
                        past_key_values=past,
                        use_cache=True,
                        return_dict=True,
                    )
                past = out.past_key_values
                logits = out.logits[0, -1, :].detach().to(dtype=torch.float32, device="cpu").numpy()
                # Step 0 is the prefill representation of the scene prompt, NOT a
                # newly sampled token.  Step >=1 is driven by a previously sampled
                # self-generated token.  Call on_step before sampling this step's
                # next token so the kind is structurally explicit.
                input_kind = "scene_prefill" if step == 0 else "generated_token_feedback"
                if on_step is not None and "hidden" in captured:
                    on_step(captured.pop("hidden"), step, input_kind)
                next_token = sample_next_token(
                    logits,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    repetition_penalty=request.repetition_penalty,
                    rng=rng,
                    previous_token_ids=generated,
                )
                if int(next_token) in stop_set:
                    finish_reason = "stop"
                    next_token = None
                    break
                generated.append(int(next_token))
                self._inference_count += 1
            if finish_reason == "length" and next_token is None and not generated:
                finish_reason = "stop"
        except Exception as exc:
            # Preserve any partial raw output; failures are explicit, never treated as quiet.
            failure_error = f"{type(exc).__name__}: {exc}"
        finally:
            if branch is not None:
                branch.remove()
            if capture_handle is not None:
                capture_handle.remove()
            past = None
            captured.clear()

        if failure_error:
            finish_reason = "error"
            text = self.decode_ids(generated) if generated else ""
            status = "failed"
        elif not generated:
            status = "called_direct_end" if finish_reason == "stop" else "called_empty_text"
            text = ""
        else:
            text = self.decode_ids(generated)
            status = "called_nonempty" if text.strip() else "called_empty_text"

        bmeta: dict[str, Any] = {}
        if request.modulation is not None:
            active = bool(request.modulation.active and branch is not None)
            bmeta = modulation_meta(
                request.modulation,
                protocol=self.protocol,
                layer_index=int(request.modulation_layer_index or 0),
                active=active,
                stats=branch.stats() if branch is not None else {},
            )
        return GenerationResult(
            status=status,
            prompt_ids=list(int(x) for x in request.input_ids),
            output_ids=list(generated),
            output_text=text,
            finish_reason=finish_reason,
            error=failure_error,
            used_fresh_cache=True,
            branch_meta=bmeta,
        )
