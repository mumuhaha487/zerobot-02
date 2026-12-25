"""Explicit offline backends for isolated_life_v1 (schema v2).

1) DevQwenBackend: strictly offline local-cache Qwen2.5-0.5B-Instruct on CPU.
   Verifies model_type='qwen2', hidden_size=896, num_hidden_layers=24, and
   computes SHA-256 of config, tokenizer, and weight files. Identity excludes
   absolute paths and HF_HOME.
2) FormalYiAdapter: requires explicit --model-path, --adapter-path, AND an
   external --trusted-manifest JSON listing expected SHA-256s for ALL base
   weight/config/tokenizer files and ALL adapter files, plus expected base
   declarations. Delegates NF4 GPU loading strictly to FormalBackend.
   Never falls back or downgrades.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
SNN_ROOT = HERE.parent / "snn_reentry"
if str(SNN_ROOT) not in sys.path:
    sys.path.insert(0, str(SNN_ROOT))

from reentry.model_entry import FormalBackend, resolve_transformer_layers  # type: ignore
from reentry.protocol import FormalAssetError, sha256_file  # type: ignore
from reentry.sampling import make_rng, sample_next_token  # type: ignore

EXPECTED_DEV_MODEL_TYPE = "qwen2"
EXPECTED_DEV_HIDDEN = 896
EXPECTED_DEV_LAYERS = 24
FORMAL_MANIFEST_KIND = "zerobot02_formal_asset_manifest_v1"
_TOKENIZER_CANDIDATES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json", "merges.txt")
_WEIGHT_PATTERNS = ("*.safetensors", "*.bin", "*.pt", "*.pth")


class BackendAssetError(RuntimeError):
    """Required local model files or manifests are absent/invalid. Never falls back."""


class EmptyInputError(RuntimeError):
    """An external event text encoded to zero tokens; no filler token inserted."""


def _set_offline_env(cache_dir: Path | None = None) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_dir)


def _list_weight_files(d: Path) -> list[Path]:
    found = [p for pat in _WEIGHT_PATTERNS for p in d.glob(pat) if p.is_file()]
    return sorted(found, key=lambda x: x.name)


def _is_complete_hf_dir(d: Path) -> bool:
    if not d.is_dir() or not (d / "config.json").is_file():
        return False
    tok_ok = any((d / n).is_file() for n in ("tokenizer.json", "tokenizer_config.json", "vocab.json"))
    if not tok_ok:
        return False
    weights = [p for p in _list_weight_files(d) if p.stat().st_size > 0]
    return len(weights) > 0


def discover_complete_qwen_snapshot(explicit_path: str | Path | None = None) -> Path:
    """Locate a complete offline Qwen2.5-0.5B-Instruct snapshot directory."""
    if explicit_path is not None:
        p = Path(explicit_path).expanduser().resolve()
        if not _is_complete_hf_dir(p):
            raise BackendAssetError(f"指定的开发模型目录不完整（缺 config/tokenizer/权重文件）：{p}")
        return p
    hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots"
    if not hub.is_dir():
        raise BackendAssetError(f"未找到本地 Qwen2.5-0.5B-Instruct 缓存目录：{hub}")
    candidates = sorted([d for d in hub.iterdir() if _is_complete_hf_dir(d)], key=lambda x: x.name)
    if not candidates:
        raise BackendAssetError(f"缓存目录下未发现含完整权重文件的快照：{hub}")
    return candidates[0].resolve()


def _hash_dir_files(d: Path, filenames: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in sorted(set(filenames)):
        p = d / name
        if p.is_file():
            out[name] = sha256_file(p)
    return out


def verify_formal_trusted_manifest(
    model_path: str | Path,
    adapter_path: str | Path,
    manifest_path: str | Path,
    expected_base: str,
) -> dict[str, Any]:
    """Verify formal base + adapter files against an external trusted SHA-256 manifest."""
    if not manifest_path:
        raise FormalAssetError("正式入口必须提供外部可信清单 --trusted-manifest（缺少则阻断，不允许只凭目录名或 slot 认定正式模型）。")
    mp = Path(model_path).expanduser().resolve()
    ap = Path(adapter_path).expanduser().resolve()
    mf = Path(manifest_path).expanduser().resolve()
    if not mf.is_file():
        raise FormalAssetError(f"外部可信清单文件不存在：{mf}")
    if not mp.is_dir():
        raise FormalAssetError(f"正式底座目录不存在：{mp}")
    if not ap.is_dir():
        raise FormalAssetError(f"正式适配器目录不存在：{ap}")
    try:
        manifest = json.loads(mf.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FormalAssetError(f"外部可信清单 JSON 无法解析：{exc}") from exc

    if manifest.get("manifest_kind") != FORMAL_MANIFEST_KIND:
        raise FormalAssetError(f"可信清单类型不符：{manifest.get('manifest_kind')}（期望 {FORMAL_MANIFEST_KIND}）。")
    decl_base = str(manifest.get("expected_base_name_or_path") or "")
    if decl_base != expected_base:
        raise FormalAssetError(f"清单声明底座不符：{decl_base} != {expected_base}")

    base_map = manifest.get("base_files_sha256")
    adapter_map = manifest.get("adapter_files_sha256")
    if not isinstance(base_map, dict) or not base_map:
        raise FormalAssetError("可信清单缺少 base_files_sha256。")
    if not isinstance(adapter_map, dict) or not adapter_map:
        raise FormalAssetError("可信清单缺少 adapter_files_sha256。")

    if "config.json" not in base_map:
        raise FormalAssetError("可信清单 base_files_sha256 未覆盖 config.json。")
    if not any(k in base_map for k in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")):
        raise FormalAssetError("可信清单 base_files_sha256 未覆盖分词器文件。")
    actual_base_weights = {p.name for p in _list_weight_files(mp)}
    if not actual_base_weights:
        raise FormalAssetError(f"正式底座目录缺少权重文件：{mp}")
    unmanifested_base = sorted(actual_base_weights - set(base_map.keys()))
    if unmanifested_base:
        raise FormalAssetError(f"正式底座目录存在清单未覆盖的权重分片：{unmanifested_base}")

    if "adapter_config.json" not in adapter_map:
        raise FormalAssetError("可信清单 adapter_files_sha256 未覆盖 adapter_config.json。")
    actual_adapter_weights = {p.name for p in _list_weight_files(ap)}
    if not actual_adapter_weights:
        raise FormalAssetError(f"正式适配器目录缺少权重文件：{ap}")
    unmanifested_adp = sorted(actual_adapter_weights - set(adapter_map.keys()))
    if unmanifested_adp:
        raise FormalAssetError(f"正式适配器目录存在清单未覆盖的权重文件：{unmanifested_adp}")

    for rel, exp_sha in sorted(base_map.items()):
        fp = mp / rel
        if not fp.is_file():
            raise FormalAssetError(f"正式底座缺少清单文件：{rel}")
        got = sha256_file(fp)
        if got.lower() != str(exp_sha).lower():
            raise FormalAssetError(f"正式底座文件指纹不符：{rel}（期望 {str(exp_sha)[:12]}，实际 {got[:12]}）")
    for rel, exp_sha in sorted(adapter_map.items()):
        fp = ap / rel
        if not fp.is_file():
            raise FormalAssetError(f"正式适配器缺少清单文件：{rel}")
        got = sha256_file(fp)
        if got.lower() != str(exp_sha).lower():
            raise FormalAssetError(f"正式适配器文件指纹不符：{rel}（期望 {str(exp_sha)[:12]}，实际 {got[:12]}）")

    base_cfg = json.loads((mp / "config.json").read_text(encoding="utf-8"))
    adp_cfg = json.loads((ap / "adapter_config.json").read_text(encoding="utf-8"))
    for key_m, key_c in (
        ("expected_base_model_type", "model_type"),
        ("expected_hidden_size", "hidden_size"),
        ("expected_num_hidden_layers", "num_hidden_layers"),
        ("expected_vocab_size", "vocab_size"),
    ):
        if key_m not in manifest:
            raise FormalAssetError(f"可信清单缺少字段：{key_m}")
        if base_cfg.get(key_c) != manifest[key_m]:
            raise FormalAssetError(
                f"正式底座 config.json 字段 {key_c}={base_cfg.get(key_c)} 与清单 {manifest[key_m]} 不符。"
            )
    adp_base = str(adp_cfg.get("base_model_name_or_path") or "")
    if adp_base != expected_base:
        raise FormalAssetError(
            f"适配器 base_model_name_or_path={adp_base!r} 与期望正式底座 {expected_base!r} 不符（拒绝凭目录名或 slot 冒充）。"
        )
    return {
        "manifest_sha256": sha256_file(mf),
        "expected_base_name_or_path": decl_base,
        "expected_base_model_type": manifest["expected_base_model_type"],
        "expected_hidden_size": int(manifest["expected_hidden_size"]),
        "expected_num_hidden_layers": int(manifest["expected_num_hidden_layers"]),
        "expected_vocab_size": int(manifest["expected_vocab_size"]),
        "base_files_sha256": {k: str(v).lower() for k, v in sorted(base_map.items())},
        "adapter_files_sha256": {k: str(v).lower() for k, v in sorted(adapter_map.items())},
    }


def _collect_stop_ids(tokenizer: Any, model: Any, vocab_size: int) -> tuple[int, ...]:
    ids: set[int] = set()
    for src in (getattr(tokenizer, "eos_token_id", None), getattr(getattr(model, "config", None), "eos_token_id", None)):
        if isinstance(src, (list, tuple)):
            for x in src:
                if isinstance(x, (int, np.integer)) and 0 <= int(x) < vocab_size:
                    ids.add(int(x))
        elif isinstance(src, (int, np.integer)) and 0 <= int(src) < vocab_size:
            ids.add(int(src))
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, (int, np.integer)) and 0 <= int(tid) < vocab_size:
                ids.add(int(tid))
        except Exception:
            pass
    return tuple(sorted(ids))


@dataclass
class PerceptionResult:
    input_token_ids: list[int]
    hidden_steps: int
    dtype: str


@dataclass
class WakeGenerationResult:
    status: str  # called_nonempty | called_direct_end | called_empty_text | failed
    start_kind: str  # confirmed_bos | zero_inputs_embeds_no_bos
    start_input_ids: list[int]
    output_token_ids: list[int]
    output_text: str
    finish_reason: str  # stop | length | error
    dtype: str
    h0_norm: float
    v_norm: float
    alpha: float
    effective_delta_norm: float
    changed_values: int
    mod_hook_calls: int
    writeback_count: int
    error: str = ""
    param_device: str | None = None
    param_dtype: str | None = None
    cuda_memory_allocated_mb: float | None = None
    cuda_max_memory_allocated_mb: float | None = None


def _perceive_all_tokens(
    *,
    torch_mod: Any,
    model: Any,
    layers: Any,
    tokenizer: Any,
    device: Any,
    text: str,
    capture_layer_index: int,
    max_tokens: int,
    on_token_hidden: Callable[[np.ndarray, int], None],
) -> PerceptionResult:
    """Single template-free forward pass; feed EVERY token position's hidden state sequentially."""
    enc = tokenizer(text, add_special_tokens=False, return_attention_mask=False)
    ids = [int(x) for x in enc["input_ids"]]
    if not ids:
        raise EmptyInputError("输入文本编码后为空，未注入占位符。")
    if len(ids) > max_tokens:
        raise ValueError(f"输入事件过长（{len(ids)} tokens > 上限 {max_tokens} tokens），请缩短后输入。")

    captured: dict[str, Any] = {}

    def _cap(_m: Any, _inp: Any, out: Any) -> Any:
        hs = out[0] if isinstance(out, tuple) else out
        captured["hidden_seq"] = hs[0, :, :].detach().to(dtype=torch_mod.float32, device="cpu").numpy().astype(np.float64)
        captured["dtype"] = str(hs.dtype)
        return out

    h = layers[int(capture_layer_index)].register_forward_hook(_cap)
    try:
        with torch_mod.inference_mode():
            t_ids = torch_mod.tensor([ids], dtype=torch_mod.long, device=device)
            model(input_ids=t_ids, use_cache=False, return_dict=True)
    finally:
        h.remove()

    hseq = captured["hidden_seq"]
    for pos in range(hseq.shape[0]):
        on_token_hidden(hseq[pos], pos)
    return PerceptionResult(input_token_ids=ids, hidden_steps=int(hseq.shape[0]), dtype=str(captured["dtype"]))


def _generate_single_step_intervention(
    *,
    torch_mod: Any,
    model: Any,
    layers: Any,
    tokenizer: Any,
    stop_ids: tuple[int, ...],
    confirmed_bos_id: int | None,
    hidden_size: int,
    capture_layer_index: int,
    modulation_layer_index: int,
    max_new_tokens: int,
    decode_seed: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    read_v: np.ndarray,
    nbar: float,
    on_generated_hidden: Callable[[np.ndarray, int, int], None],
) -> WakeGenerationResult:
    """Single-step native-scale h0' blend at step 0 ONLY, then remove hook; full writeback for generated tokens."""
    torch = torch_mod
    device = next(model.parameters()).device
    emb_dtype = model.get_input_embeddings().weight.dtype
    vocab_size = int(len(tokenizer))
    stop_set = set(int(x) for x in stop_ids)
    eps = 1e-8

    v_vec = np.asarray(read_v, dtype=np.float64).reshape(-1)
    if v_vec.size != hidden_size or not np.all(np.isfinite(v_vec)):
        raise ValueError("associative read vector shape mismatch or non-finite")
    v_norm = float(np.linalg.norm(v_vec))
    nbar_f = max(0.0, float(nbar))
    alpha_target = float(0.5 * np.tanh(v_norm / (nbar_f + eps))) if (v_norm > 1e-12 and nbar_f > 1e-12) else 0.0

    if confirmed_bos_id is not None and 0 <= int(confirmed_bos_id) < vocab_size:
        start_kind = "confirmed_bos"
        start_input_ids = [int(confirmed_bos_id)]
    else:
        start_kind = "zero_inputs_embeds_no_bos"
        start_input_ids = []

    info: dict[str, Any] = {
        "mod_hook_calls": 0,
        "dtype": str(emb_dtype),
        "h0_norm": 0.0,
        "alpha": 0.0,
        "effective_delta_norm": 0.0,
        "changed_values": 0,
    }
    captured: dict[str, np.ndarray] = {}

    def _mod_once_hook(_mod: Any, _inp: Any, out: Any) -> Any:
        hs = out[0] if isinstance(out, tuple) else out
        rest = out[1:] if isinstance(out, tuple) else None
        before = hs[0, -1, :]
        info["dtype"] = str(hs.dtype)
        info["mod_hook_calls"] += 1
        h0_np = before.detach().to(dtype=torch.float32, device="cpu").numpy().astype(np.float64)
        h0_norm = float(np.linalg.norm(h0_np))
        info["h0_norm"] = h0_norm
        if alpha_target <= 0.0 or h0_norm <= 1e-12:
            info["alpha"] = 0.0
            return out
        info["alpha"] = alpha_target
        h0_new = (1.0 - alpha_target) * h0_np + alpha_target * h0_norm * (v_vec / (v_norm + eps))
        new_t = torch.as_tensor(h0_new, dtype=hs.dtype, device=hs.device)
        new_hs = hs.clone()
        new_hs[0, -1, :] = new_t
        after = new_hs[0, -1, :]
        info["changed_values"] = int((after != before).sum().item())
        info["effective_delta_norm"] = float(
            torch.linalg.norm((after - before).detach().to(dtype=torch.float64, device="cpu")).item()
        )
        return new_hs if rest is None else (new_hs,) + rest

    def _capture_hook(_mod: Any, _inp: Any, out: Any) -> Any:
        hs = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(hs) and hs.ndim == 3:
            captured["hidden"] = hs[0, -1, :].detach().to(dtype=torch.float32, device="cpu").numpy().astype(np.float64)
        return out

    rng = make_rng(decode_seed)
    generated: list[int] = []
    writeback_count = 0
    finish_reason = "length"
    error = ""
    past = None
    attn_mask = None
    mod_h = None
    cap_h = None

    if device.type == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except Exception:
            pass

    try:
        mod_h = layers[int(modulation_layer_index)].register_forward_hook(_mod_once_hook)
        with torch.inference_mode():
            for step in range(int(max_new_tokens)):
                captured.clear()
                if step == 0:
                    attn_mask = torch.ones((1, 1), dtype=torch.long, device=device)
                    if start_kind == "confirmed_bos":
                        out = model(
                            input_ids=torch.tensor([start_input_ids], dtype=torch.long, device=device),
                            attention_mask=attn_mask,
                            past_key_values=None,
                            use_cache=True,
                            return_dict=True,
                        )
                    else:
                        zero_emb = torch.zeros((1, 1, hidden_size), dtype=emb_dtype, device=device)
                        out = model(
                            inputs_embeds=zero_emb,
                            attention_mask=attn_mask,
                            past_key_values=None,
                            use_cache=True,
                            return_dict=True,
                        )
                    # Remove intervention IMMEDIATELY after step 0; attach capture ONLY for generated tokens.
                    mod_h.remove()
                    mod_h = None
                    cap_h = layers[int(capture_layer_index)].register_forward_hook(_capture_hook)
                else:
                    prev_tok = generated[-1]
                    attn_mask = torch.cat(
                        [attn_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1
                    )
                    out = model(
                        input_ids=torch.tensor([[int(prev_tok)]], dtype=torch.long, device=device),
                        attention_mask=attn_mask,
                        past_key_values=past,
                        use_cache=True,
                        return_dict=True,
                    )
                    if "hidden" in captured:
                        on_generated_hidden(captured.pop("hidden"), step - 1, int(prev_tok))
                        writeback_count += 1

                past = out.past_key_values
                logits = out.logits[0, -1, :].detach().to(dtype=torch.float32, device="cpu").numpy()
                nxt = int(
                    sample_next_token(
                        logits,
                        temperature=temperature,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        rng=rng,
                        previous_token_ids=generated,
                    )
                )
                if nxt in stop_set:
                    finish_reason = "stop"
                    break
                generated.append(nxt)

            if finish_reason == "length" and generated and writeback_count < len(generated):
                last_tok = generated[-1]
                captured.clear()
                attn_mask = torch.cat(
                    [attn_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1
                )
                model(
                    input_ids=torch.tensor([[int(last_tok)]], dtype=torch.long, device=device),
                    attention_mask=attn_mask,
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )
                if "hidden" in captured:
                    on_generated_hidden(captured.pop("hidden"), len(generated) - 1, int(last_tok))
                    writeback_count += 1
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        finish_reason = "error"
    finally:
        if mod_h is not None:
            mod_h.remove()
        if cap_h is not None:
            cap_h.remove()
        past = None
        captured.clear()

    if any(t in stop_set for t in generated):
        generated = [t for t in generated if t not in stop_set]

    if error:
        status = "failed"
        text = str(tokenizer.decode(generated, skip_special_tokens=False)) if generated else ""
    elif not generated:
        status = "called_direct_end" if finish_reason == "stop" else "called_empty_text"
        text = ""
    else:
        text = str(tokenizer.decode(generated, skip_special_tokens=False))
        status = "called_nonempty" if text.strip() else "called_empty_text"

    cuda_alloc_mb: float | None = None
    cuda_peak_mb: float | None = None
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            cuda_alloc_mb = round(float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0), 2)
            cuda_peak_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    return WakeGenerationResult(
        status=status,
        start_kind=start_kind,
        start_input_ids=start_input_ids,
        output_token_ids=generated,
        output_text=text,
        finish_reason=finish_reason,
        dtype=str(info["dtype"]),
        h0_norm=float(info["h0_norm"]),
        v_norm=v_norm,
        alpha=float(info["alpha"]),
        effective_delta_norm=float(info["effective_delta_norm"]),
        changed_values=int(info["changed_values"]),
        mod_hook_calls=int(info["mod_hook_calls"]),
        writeback_count=int(writeback_count),
        error=error,
        param_device=str(device),
        param_dtype=str(emb_dtype),
        cuda_memory_allocated_mb=cuda_alloc_mb,
        cuda_max_memory_allocated_mb=cuda_peak_mb,
    )


class DevQwenBackend:
    """Explicit offline development backend using cached Qwen2.5-0.5B-Instruct (CPU default or strict CUDA)."""

    backend_kind = "dev_qwen25_05b"
    is_formal = False

    def __init__(
        self,
        snapshot_dir: Path,
        threads: int = 4,
        hf_cache_dir: Path | None = None,
        device: str = "cpu",
        cuda_dtype: str = "bfloat16",
    ) -> None:
        t_clamped = max(1, min(4, int(threads)))
        _set_offline_env(hf_cache_dir)
        dev_str = str(device or "cpu").strip().lower()
        use_cuda = dev_str.startswith("cuda")
        if not use_cuda and dev_str != "cpu":
            raise BackendAssetError(f"不支持的开发设备：{device!r}（仅支持 cpu 或 cuda[:index]）。")

        cfg_path = Path(snapshot_dir).resolve() / "config.json"
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if raw_cfg.get("model_type") != EXPECTED_DEV_MODEL_TYPE:
            raise BackendAssetError(f"开发模型 model_type 不符：{raw_cfg.get('model_type')} != {EXPECTED_DEV_MODEL_TYPE}")
        if int(raw_cfg.get("hidden_size", -1)) != EXPECTED_DEV_HIDDEN:
            raise BackendAssetError(f"开发模型 hidden_size 不符：{raw_cfg.get('hidden_size')} != {EXPECTED_DEV_HIDDEN}")
        if int(raw_cfg.get("num_hidden_layers", -1)) != EXPECTED_DEV_LAYERS:
            raise BackendAssetError(f"开发模型 num_hidden_layers 不符：{raw_cfg.get('num_hidden_layers')} != {EXPECTED_DEV_LAYERS}")

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if use_cuda:
            if not torch.cuda.is_available():
                raise BackendAssetError("请求使用 CUDA，但当前环境 torch.cuda.is_available() 为 False（严格拒绝回退至 CPU）。")
            if dev_str == "cuda":
                dev_idx = 0
            elif dev_str.startswith("cuda:") and dev_str[5:].isdigit():
                dev_idx = int(dev_str[5:])
            else:
                raise BackendAssetError(f"无效的 CUDA 设备名：{device!r}")
            if not (0 <= dev_idx < int(torch.cuda.device_count())):
                raise BackendAssetError(f"CUDA 设备编号越界：{dev_idx}（可用数 {torch.cuda.device_count()}）。")
            dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
            if cuda_dtype not in dtype_map:
                raise BackendAssetError(f"不支持的 CUDA 精度：{cuda_dtype!r}（仅支持 bfloat16/float16/float32）。")
            load_torch_dtype = dtype_map[cuda_dtype]
            target_device = torch.device(f"cuda:{dev_idx}")
            self.backend_kind = "dev_qwen25_05b_cuda"
        else:
            load_torch_dtype = torch.float32
            target_device = torch.device("cpu")
            self.backend_kind = "dev_qwen25_05b"

        torch.set_num_threads(t_clamped)
        self.torch = torch
        self.snapshot_dir = Path(snapshot_dir).resolve()
        self.threads = t_clamped
        self.device = target_device
        self.use_cuda = use_cuda

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.snapshot_dir),
            local_files_only=True,
            use_fast=True,
            trust_remote_code=False,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.snapshot_dir),
            local_files_only=True,
            trust_remote_code=False,
            dtype=load_torch_dtype,
            low_cpu_mem_usage=True,
        )
        if use_cuda:
            self.model.to(target_device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if sum(1 for p in self.model.parameters() if p.requires_grad) != 0:
            raise BackendAssetError("开发模型未完全冻结。")
        if use_cuda:
            bad_dev = [str(p.device) for p in self.model.parameters() if p.device.type != "cuda" or p.device.index != target_device.index]
            if bad_dev:
                raise BackendAssetError(f"模型存在未迁移至 {target_device} 的参数（拒绝隐式 CPU 混合）：{bad_dev[:3]}")

        self.layers = resolve_transformer_layers(self.model)
        self.hidden_size = int(self.model.config.hidden_size)
        self.num_layers = int(len(self.layers))
        self.vocab_size = int(len(self.tokenizer))
        if self.hidden_size != EXPECTED_DEV_HIDDEN or self.num_layers != EXPECTED_DEV_LAYERS:
            raise BackendAssetError("加载后的开发模型结构与预期 qwen2/896/24 不符。")

        tok_bos = getattr(self.tokenizer, "bos_token_id", None)
        if isinstance(tok_bos, (int, np.integer)) and 0 <= int(tok_bos) < self.vocab_size:
            self.confirmed_bos_id: int | None = int(tok_bos)
        else:
            self.confirmed_bos_id = None
        self.stop_ids = _collect_stop_ids(self.tokenizer, self.model, self.vocab_size)
        if self.confirmed_bos_id is not None and self.confirmed_bos_id in self.stop_ids:
            self.confirmed_bos_id = None

        weight_names = [p.name for p in _list_weight_files(self.snapshot_dir)]
        tok_names = [n for n in _TOKENIZER_CANDIDATES if (self.snapshot_dir / n).is_file()]
        files_sha = _hash_dir_files(self.snapshot_dir, ["config.json"] + tok_names + weight_names)

        # Keep CPU identity byte-for-byte identical to existing schema v2 CPU archives.
        base_ident: dict[str, Any] = {
            "backend_kind": self.backend_kind,
            "is_formal": False,
            "model_type": EXPECTED_DEV_MODEL_TYPE,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_layers,
            "vocab_size": self.vocab_size,
            "confirmed_bos_token_id": self.confirmed_bos_id,
            "stop_token_ids": list(self.stop_ids),
            "load_dtype": str(load_torch_dtype),
            "files_sha256": files_sha,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        }
        self._param_dtypes: list[str] | None = None
        self._cuda_device_name: str | None = None
        self.cuda_allocated_after_load_mb: float | None = None
        if use_cuda:
            param_dtypes = sorted({str(p.dtype) for p in self.model.parameters()})
            device_name = str(torch.cuda.get_device_name(target_device))
            props = torch.cuda.get_device_properties(target_device)
            self._param_dtypes = param_dtypes
            self._cuda_device_name = device_name
            # Instantaneous VRAM after load is telemetry, kept out of permanent identity.
            self.cuda_allocated_after_load_mb = round(
                float(torch.cuda.memory_allocated(target_device)) / (1024.0 * 1024.0), 2
            )
            base_ident["device"] = str(target_device)
            base_ident["param_dtypes"] = param_dtypes
            base_ident["cuda_device_name"] = device_name
            base_ident["cuda_total_mem_mb"] = round(float(props.total_memory) / (1024.0 * 1024.0), 2)
        self._identity = base_ident

    def cuda_stats(self) -> dict[str, Any] | None:
        if not self.use_cuda or not self.torch.cuda.is_available():
            return None
        dev = self.device
        return {
            "device": str(dev),
            "param_dtypes": list(self._param_dtypes) if self._param_dtypes is not None else [],
            "cuda_device_name": self._cuda_device_name,
            "cuda_allocated_after_load_mb": self.cuda_allocated_after_load_mb,
            "memory_allocated_mb": round(float(self.torch.cuda.memory_allocated(dev)) / (1024.0 * 1024.0), 2),
            "memory_reserved_mb": round(float(self.torch.cuda.memory_reserved(dev)) / (1024.0 * 1024.0), 2),
            "max_memory_allocated_mb": round(float(self.torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2),
        }

    def identity(self) -> dict[str, Any]:
        return dict(self._identity)

    def perceive_event(
        self,
        text: str,
        *,
        capture_layer_index: int,
        max_tokens: int,
        on_token_hidden: Callable[[np.ndarray, int], None],
    ) -> PerceptionResult:
        return _perceive_all_tokens(
            torch_mod=self.torch,
            model=self.model,
            layers=self.layers,
            tokenizer=self.tokenizer,
            device=next(self.model.parameters()).device,
            text=text,
            capture_layer_index=capture_layer_index,
            max_tokens=max_tokens,
            on_token_hidden=on_token_hidden,
        )

    def generate_wake(
        self,
        *,
        capture_layer_index: int,
        modulation_layer_index: int,
        max_new_tokens: int,
        decode_seed: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        read_v: np.ndarray,
        nbar: float,
        on_generated_hidden: Callable[[np.ndarray, int, int], None],
    ) -> WakeGenerationResult:
        return _generate_single_step_intervention(
            torch_mod=self.torch,
            model=self.model,
            layers=self.layers,
            tokenizer=self.tokenizer,
            stop_ids=self.stop_ids,
            confirmed_bos_id=self.confirmed_bos_id,
            hidden_size=self.hidden_size,
            capture_layer_index=capture_layer_index,
            modulation_layer_index=modulation_layer_index,
            max_new_tokens=max_new_tokens,
            decode_seed=decode_seed,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            read_v=read_v,
            nbar=nbar,
            on_generated_hidden=on_generated_hidden,
        )


class FormalYiAdapter:
    """Explicit formal entry requiring external trusted manifest + FormalBackend.from_local_assets."""

    backend_kind = "formal_yi15_9b_v18"
    is_formal = True

    def __init__(
        self,
        model_path: str | Path,
        adapter_path: str | Path,
        trusted_manifest_path: str | Path,
        protocol: Any,
        out_dir: str | Path,
    ) -> None:
        if not model_path or not adapter_path or not trusted_manifest_path:
            raise FormalAssetError(
                "正式入口必须显式提供 --model-path、--adapter-path 和外部可信清单 --trusted-manifest，不允许自动回退。"
            )
        manifest_audit = verify_formal_trusted_manifest(
            model_path,
            adapter_path,
            trusted_manifest_path,
            expected_base=str(protocol.model.expected_base),
        )
        self.inner = FormalBackend.from_local_assets(model_path, adapter_path, protocol, out_dir)
        ident = self.inner.identity()
        self.hidden_size = int(ident["hidden_size"])
        self.num_layers = int(ident["num_hidden_layers"])
        self.vocab_size = int(ident["vocab_size"])
        self.confirmed_bos_id = self.inner.bos_token_id()
        self.stop_ids = tuple(int(x) for x in ident["stop_token_ids"])
        self._identity = {
            "backend_kind": self.backend_kind,
            "is_formal": True,
            "expected_base": ident["expected_base"],
            "expected_adapter": ident["expected_adapter"],
            "model_type": manifest_audit["expected_base_model_type"],
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_layers,
            "vocab_size": self.vocab_size,
            "confirmed_bos_token_id": self.confirmed_bos_id,
            "stop_token_ids": list(self.stop_ids),
            "active_adapters": ident["active_adapters"],
            "manifest_sha256": manifest_audit["manifest_sha256"],
            "base_files_sha256": manifest_audit["base_files_sha256"],
            "adapter_files_sha256": manifest_audit["adapter_files_sha256"],
        }

    def identity(self) -> dict[str, Any]:
        return dict(self._identity)

    def perceive_event(
        self,
        text: str,
        *,
        capture_layer_index: int,
        max_tokens: int,
        on_token_hidden: Callable[[np.ndarray, int], None],
    ) -> PerceptionResult:
        return _perceive_all_tokens(
            torch_mod=self.inner.torch,
            model=self.inner.model,
            layers=self.inner.layers,
            tokenizer=self.inner.tokenizer,
            device=next(self.inner.model.parameters()).device,
            text=text,
            capture_layer_index=capture_layer_index,
            max_tokens=max_tokens,
            on_token_hidden=on_token_hidden,
        )

    def generate_wake(
        self,
        *,
        capture_layer_index: int,
        modulation_layer_index: int,
        max_new_tokens: int,
        decode_seed: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        read_v: np.ndarray,
        nbar: float,
        on_generated_hidden: Callable[[np.ndarray, int, int], None],
    ) -> WakeGenerationResult:
        return _generate_single_step_intervention(
            torch_mod=self.inner.torch,
            model=self.inner.model,
            layers=self.inner.layers,
            tokenizer=self.inner.tokenizer,
            stop_ids=self.stop_ids,
            confirmed_bos_id=self.confirmed_bos_id,
            hidden_size=self.hidden_size,
            capture_layer_index=capture_layer_index,
            modulation_layer_index=modulation_layer_index,
            max_new_tokens=max_new_tokens,
            decode_seed=decode_seed,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            read_v=read_v,
            nbar=nbar,
            on_generated_hidden=on_generated_hidden,
        )
