"""Isolated Yi-1.5-9B Base NF4 runner for centered-key prior-mean delta-rule scene traces.

Strict safety & research contract:
- Local files only, no download, no fallback to another model, trust_remote_code=False.
- Base model only (no v18 adapter / trusted manifest): ALWAYS marked is_formal=False.
- No prompt templates, tasks, interest scores, keyword gates, rewards, or KV reuse across calls.
- Two cleanly separated tracks:
  1) `natural_life_trace`: standalone continuous individual absorbing 6 objective facts;
     no text refill, no researcher-forced initial utterance, budget guards cost only.
  2) Controlled causal copies across 8 fresh objective Chinese environments (`scene_0..scene_7`),
     separating `fixed_time_probe_post_unrelated`, `natural_spike_wake`, and
     `text_refill_followup` (0 in this run).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sys
import time
from typing import Any, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from envs_zh import NATURAL_LIFE_EVENTS, SCENE_ENVS, SceneEnv  # type: ignore
from scene_memory import (  # type: ignore
    CenteredDeltaState,
    CenteredEpisodeAccumulator,
    DEFAULT_ACTIVITY_MAX_NORM,
    DEFAULT_DELTA_ETA,
    DEFAULT_MEAN_LR,
    DEFAULT_STEP_DECAY,
    EPS,
    PlasticSNN,
    compute_fusion_alpha,
    cosine_sim,
    evolve_silent_steps,
    keyfree_mean_hres_readout,
    legacy_mean_m_diagnostic,
    make_matched_readout,
    make_shared_context,
    matrix_spectrum_stats,
    project_hidden,
    read_centered_delta,
    shuffled_key_readout,
    step0_distribution_metrics,
    token_bias_alignment,
    write_centered_delta,
)
from reentry.model_entry import resolve_transformer_layers  # type: ignore
from reentry.protocol import sha256_file  # type: ignore
from reentry.sampling import make_rng, sample_next_token  # type: ignore

EXPECTED_REPO_ID = "01-ai/Yi-1.5-9B"
EXPECTED_REVISION = "80d5471b1eae28beae33e06eadbd4b48e74d4ce1"

# Frozen schedule & seed constants (do NOT tune on outputs).
SILENCE_BETWEEN_EVENTS = 8
MAX_SILENCE_WAIT = 512
NATURAL_BETWEEN_FACTS = 40
NATURAL_POST_TAIL = 320
NATURAL_BUDGET_CAP = 8
MAX_NEW_TOKENS_GEN = 48

SEED_FIRST_GEN_BASE = 74000
SEED_SILENCE_NOISE_BASE = 75000
SEED_DOWNSTREAM_DECODE_BASE = 76000
SEED_SHUF_PERM_BASE = 77000
SEED_NATURAL_DECODE_BASE = 78000
SEED_NATURAL_NOISE = 78501

CONTROL_ARMS = (
    "orig_full",
    "drop_self_mem_only",
    "replace_unrelated_mem_only",
    "drop_self_both",
    "unrelated_reversed",
    "shuffled_query_same_M",
    "keyfree_mean_same_M",
    "zero_injection",
)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, obj: Any) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fh.flush()


def _set_offline_env(work_dir: Path) -> None:
    hf_home = work_dir / "_hf_offline_cache"
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HOME"] = str(hf_home)


@dataclass
class HookStats:
    calls: int = 0
    dtype: str = ""
    h0_norm: float = 0.0
    v_norm: float = 0.0
    alpha: float = 0.0
    raw_delta_norm_before_match: float = 0.0
    effective_delta_norm: float = 0.0
    changed_values: int = 0
    matched_delta_target: float | None = None
    delta_match_ratio: float | None = None


def _fast_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class YiBaseBackend:
    """Frozen local Yi-1.5-9B Base NF4 backend (explicitly non-formal)."""

    def __init__(self, model_dir: Path, work_dir: Path, *, device: str = "cuda:0", layer_index: int = 18) -> None:
        self.model_dir = model_dir.resolve()
        self.work_dir = work_dir.resolve()
        self.device = str(device)
        self.layer_index = int(layer_index)

        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {self.model_dir}")
        if not (self.model_dir / "config.json").is_file():
            raise FileNotFoundError(f"Missing config.json in {self.model_dir}")
        shards = sorted(self.model_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors weight files in {self.model_dir}")

        _set_offline_env(self.work_dir)

        import torch
        import bitsandbytes as bnb
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; refusing CPU fallback for 9B NF4.")

        self.torch = torch
        t0 = time.time()
        print(f"[load] Computing file manifest for {self.model_dir} ...", flush=True)
        files_sha: dict[str, dict[str, Any]] = {}
        for p in sorted(self.model_dir.iterdir()):
            if p.is_file() and (p.suffix in (".safetensors", ".json", ".model", ".txt")):
                files_sha[p.name] = {"size_bytes": p.stat().st_size, "sha256": _fast_sha256(p)}
        cfg_raw = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        if cfg_raw.get("model_type") not in ("llama", "yi"):
            raise RuntimeError(f"Unexpected model_type={cfg_raw.get('model_type')} for Yi-1.5-9B Base")

        cfg_obj = AutoConfig.from_pretrained(str(self.model_dir), local_files_only=True, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir), local_files_only=True, use_fast=True, trust_remote_code=False
        )
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        print("[load] Loading Yi-1.5-9B Base in NF4 double-quant fp16 compute ...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            config=cfg_obj,
            quantization_config=bnb_cfg,
            device_map={"": self.device},
            low_cpu_mem_usage=True,
            local_files_only=True,
            trust_remote_code=False,
        )
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        trainable = int(sum(1 for p in model.parameters() if p.requires_grad))
        if trainable != 0:
            raise RuntimeError(f"Model not frozen: trainable={trainable}")

        layers = resolve_transformer_layers(model)
        if not (0 <= self.layer_index < len(layers)):
            raise RuntimeError(f"layer_index={self.layer_index} out of bounds for {len(layers)} layers")

        bos = getattr(tokenizer, "bos_token_id", None)
        eos = getattr(tokenizer, "eos_token_id", None)
        vocab_size = int(len(tokenizer))
        confirmed_bos = int(bos) if isinstance(bos, int) and 0 <= bos < vocab_size else None
        if isinstance(eos, (list, tuple)):
            stop_ids = tuple(sorted({int(x) for x in eos if isinstance(x, int) and 0 <= x < vocab_size}))
        elif isinstance(eos, int) and 0 <= eos < vocab_size:
            stop_ids = (int(eos),)
        else:
            stop_ids = ()

        self.tokenizer = tokenizer
        self.model = model
        self.layers = layers
        self.hidden_size = int(cfg_obj.hidden_size)
        self.num_hidden_layers = int(len(layers))
        self.vocab_size = vocab_size
        self.model_vocab_size = int(getattr(cfg_obj, "vocab_size", vocab_size))
        self.bos_token_id = confirmed_bos
        self.bos_source = "tokenizer.bos_token_id" if confirmed_bos is not None else "unavailable_use_zero_embeds"
        self.stop_token_ids = stop_ids
        self.load_elapsed_sec = round(time.time() - t0, 2)

        dev_name = torch.cuda.get_device_name(0)
        total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 2)
        alloc_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)
        self.identity_info = {
            "is_formal": False,
            "model_role": "base_non_formal_mechanism_probe",
            "expected_repo_id": EXPECTED_REPO_ID,
            "expected_revision": EXPECTED_REVISION,
            "adapter_loaded": False,
            "model_type": cfg_raw.get("model_type"),
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "tokenizer_vocab_size": self.vocab_size,
            "model_config_vocab_size": self.model_vocab_size,
            "bos_token_id": self.bos_token_id,
            "bos_source": self.bos_source,
            "stop_token_ids": list(self.stop_token_ids),
            "quantization": "nf4_double_quant_fp16_compute",
            "device": self.device,
            "cuda_device_name": dev_name,
            "cuda_total_mem_mb": total_mb,
            "cuda_allocated_after_load_mb": alloc_mb,
            "trainable_parameters": trainable,
            "layer_index": self.layer_index,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "bitsandbytes_version": bnb.__version__,
            "load_elapsed_sec": self.load_elapsed_sec,
            "files_sha256": files_sha,
        }
        print(
            f"[load] OK in {self.load_elapsed_sec}s | layers={self.num_hidden_layers} "
            f"hidden={self.hidden_size} vocab={self.vocab_size} model_vocab={self.model_vocab_size} "
            f"bos={self.bos_token_id} eos={self.stop_token_ids} vram_alloc={alloc_mb}MB",
            flush=True,
        )

    def tokenize_raw(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return [int(x) for x in ids]

    def decode_tokens(self, ids: list[int]) -> str:
        if not ids:
            return ""
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def _wake_start_kwargs(self) -> tuple[dict[str, Any], str, list[int]]:
        torch = self.torch
        if self.bos_token_id is not None:
            t = torch.tensor([[self.bos_token_id]], dtype=torch.long, device=self.device)
            return {"input_ids": t}, "confirmed_bos_token_id", [self.bos_token_id]
        emb_dtype = self.model.get_input_embeddings().weight.dtype
        z = torch.zeros((1, 1, self.hidden_size), dtype=emb_dtype, device=self.device)
        return {"inputs_embeds": z}, "zero_inputs_embeds_no_bos", []

    def _make_single_step_hook(
        self,
        *,
        v_read: np.ndarray | None,
        nbar: float,
        match_delta_norm: float | None,
        stats: HookStats,
        capture_buf: list[np.ndarray] | None,
    ) -> Callable[..., Any]:
        torch = self.torch
        armed = {"mod": v_read is not None and float(np.linalg.norm(v_read)) > 1e-12}
        v_np = None if v_read is None else np.asarray(v_read, dtype=np.float64).reshape(-1)
        v_norm = 0.0 if v_np is None else float(np.linalg.norm(v_np))

        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            # Always capture last token hidden when buffer requested
            if capture_buf is not None:
                capture_buf.append(h[0, -1, :].detach().to(torch.float64).cpu().numpy())
            if not armed["mod"]:
                return out
            armed["mod"] = False
            stats.calls += 1
            stats.dtype = str(h.dtype)
            orig_pos = h[0, -1, :]
            orig_f = orig_pos.detach().to(torch.float32)
            h0_norm = float(torch.linalg.norm(orig_f).item())
            stats.h0_norm = h0_norm
            stats.v_norm = v_norm
            if h0_norm <= 1e-12 or v_norm <= 1e-12:
                stats.alpha = 0.0
                return out
            alpha = compute_fusion_alpha(v_norm, nbar)
            stats.alpha = alpha
            v_t = torch.from_numpy(v_np / v_norm).to(device=h.device, dtype=torch.float32)
            fused_raw = (1.0 - alpha) * orig_f + alpha * h0_norm * v_t
            delta = fused_raw - orig_f
            raw_d_norm = float(torch.linalg.norm(delta).item())
            stats.raw_delta_norm_before_match = raw_d_norm
            stats.matched_delta_target = match_delta_norm
            if match_delta_norm is not None and match_delta_norm > 0.0:
                if raw_d_norm > 1e-12:
                    delta = delta * (float(match_delta_norm) / raw_d_norm)
                else:
                    delta = torch.zeros_like(delta)
            new_pos = (orig_f + delta).to(h.dtype)
            eff_d = (new_pos.to(torch.float32) - orig_f)
            eff_norm = float(torch.linalg.norm(eff_d).item())
            stats.effective_delta_norm = eff_norm
            stats.changed_values = int(torch.count_nonzero(new_pos != orig_pos).item())
            if match_delta_norm is not None and match_delta_norm > 0.0:
                stats.delta_match_ratio = eff_norm / float(match_delta_norm)
            new_h = h.clone()
            new_h[0, -1, :] = new_pos
            if is_tuple:
                return (new_h,) + out[1:]
            return new_h

        return _hook

    def perceive_text(
        self,
        text: str,
        *,
        on_token_hidden: Callable[[np.ndarray, int], None],
        max_tokens: int = 256,
    ) -> dict[str, Any]:
        torch = self.torch
        ids = self.tokenize_raw(text)[:max_tokens]
        if not ids:
            return {"token_ids": [], "dtype": "", "tokens_fed": 0}
        captured: list[np.ndarray] = []

        def _cap_hook(_mod: Any, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            captured.append(h[0, :, :].detach().to(torch.float64).cpu().numpy())
            return out

        handle = self.layers[self.layer_index].register_forward_hook(_cap_hook)
        try:
            with torch.inference_mode():
                inp = torch.tensor([ids], dtype=torch.long, device=self.device)
                out = self.model(input_ids=inp, use_cache=False)
                dtype_str = str(out.logits.dtype)
        finally:
            handle.remove()

        h_seq = captured[0]
        if h_seq.shape[0] != len(ids):
            raise RuntimeError(f"Captured len {h_seq.shape[0]} != input len {len(ids)}")
        for pos in range(len(ids)):
            on_token_hidden(h_seq[pos], pos)
        return {"token_ids": ids, "dtype": dtype_str, "tokens_fed": len(ids)}

    def generate_from_text_prefix(
        self,
        prefix_text: str,
        *,
        max_new_tokens: int,
        decode_seed: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        on_prefix_hidden: Callable[[np.ndarray, int], None],
        on_gen_hidden: Callable[[np.ndarray, int, int], None],
    ) -> dict[str, Any]:
        """Single fresh generation given objective scene prefix; separates prefix & self tokens."""
        torch = self.torch
        prefix_ids = self.tokenize_raw(prefix_text)
        if not prefix_ids:
            raise RuntimeError("Scene prefix encoded to 0 tokens")
        cap_buf: list[np.ndarray] = []
        prefill_seq: list[np.ndarray] = []
        state = {"prefill": True}

        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            if state["prefill"]:
                prefill_seq.append(h[0, :, :].detach().to(torch.float64).cpu().numpy())
                state["prefill"] = False
            else:
                cap_buf.append(h[0, -1, :].detach().to(torch.float64).cpu().numpy())
            return out

        rng = make_rng(decode_seed)
        gen_ids: list[int] = []
        finish_reason = "length"
        dtype_str = ""
        handle = self.layers[self.layer_index].register_forward_hook(_hook)
        try:
            with torch.inference_mode():
                inp = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
                out = self.model(input_ids=inp, use_cache=True)
                dtype_str = str(out.logits.dtype)
                past_kv = out.past_key_values
                next_logits = out.logits[0, -1, :].to(torch.float32).cpu().numpy()

                h_pref = prefill_seq[0]
                for pos in range(len(prefix_ids)):
                    on_prefix_hidden(h_pref[pos], pos)

                for step_idx in range(max_new_tokens):
                    tok = sample_next_token(
                        next_logits,
                        previous_token_ids=prefix_ids + gen_ids,
                        temperature=temperature,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        rng=rng,
                    )
                    if tok in self.stop_token_ids:
                        finish_reason = "stop"
                        break
                    gen_ids.append(int(tok))
                    cap_buf.clear()
                    tok_t = torch.tensor([[int(tok)]], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=tok_t, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    on_gen_hidden(cap_buf[0], step_idx, int(tok))
                    if step_idx + 1 < max_new_tokens:
                        next_logits = out.logits[0, -1, :].to(torch.float32).cpu().numpy()
        finally:
            handle.remove()

        text = self.decode_tokens(gen_ids)
        status = "called_direct_end" if len(gen_ids) == 0 else ("called_empty_text" if not text else "called_nonempty")
        return {
            "status": status,
            "prefix_token_ids": prefix_ids,
            "prefix_text": prefix_text,
            "output_token_ids": gen_ids,
            "output_text": text,
            "finish_reason": finish_reason,
            "dtype": dtype_str,
            "writeback_count": len(gen_ids),
            "decode_seed": int(decode_seed),
        }

    def probe_step0_logprobs(
        self,
        *,
        v_read: np.ndarray | None,
        nbar: float,
        match_delta_norm: float | None = None,
    ) -> tuple[np.ndarray, HookStats, str, list[int]]:
        """Single-token fresh forward (no history/KV) returning float32 log_softmax over vocab."""
        torch = self.torch
        start_kw, start_kind, start_ids = self._wake_start_kwargs()
        stats = HookStats()
        hook_fn = self._make_single_step_hook(
            v_read=v_read,
            nbar=nbar,
            match_delta_norm=match_delta_norm,
            stats=stats,
            capture_buf=None,
        )
        handle = self.layers[self.layer_index].register_forward_hook(hook_fn)
        try:
            with torch.inference_mode():
                out = self.model(**start_kw, use_cache=False)
                logits = out.logits[0, -1, :].to(torch.float32)
                logp = torch.log_softmax(logits, dim=-1).cpu().numpy()
                if not stats.dtype:
                    stats.dtype = str(out.logits.dtype)
        finally:
            handle.remove()
        return logp, stats, start_kind, start_ids

    def generate_wake(
        self,
        *,
        max_new_tokens: int,
        decode_seed: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        v_read: np.ndarray | None,
        nbar: float,
        match_delta_norm: float | None = None,
        on_gen_hidden: Callable[[np.ndarray, int, int], None] | None = None,
        return_step0_logp: bool = False,
    ) -> dict[str, Any]:
        """Fresh single-token wake call (confirmed BOS or zero embed), step-0 layer-18 fusion only."""
        torch = self.torch
        start_kw, start_kind, start_ids = self._wake_start_kwargs()
        stats = HookStats()
        cap_buf: list[np.ndarray] = []
        hook_fn = self._make_single_step_hook(
            v_read=v_read,
            nbar=nbar,
            match_delta_norm=match_delta_norm,
            stats=stats,
            capture_buf=(cap_buf if on_gen_hidden is not None else None),
        )
        rng = make_rng(decode_seed)
        gen_ids: list[int] = []
        finish_reason = "length"
        step0_logp: np.ndarray | None = None
        handle = self.layers[self.layer_index].register_forward_hook(hook_fn)
        try:
            with torch.inference_mode():
                out = self.model(**start_kw, use_cache=True)
                if not stats.dtype:
                    stats.dtype = str(out.logits.dtype)
                past_kv = out.past_key_values
                step0_logits_t = out.logits[0, -1, :].to(torch.float32)
                if return_step0_logp:
                    step0_logp = torch.log_softmax(step0_logits_t, dim=-1).cpu().numpy()
                next_logits = step0_logits_t.cpu().numpy()
                # Step 0 start placeholder is NOT fed back to SNN!
                cap_buf.clear()

                for step_idx in range(max_new_tokens):
                    tok = sample_next_token(
                        next_logits,
                        previous_token_ids=gen_ids,
                        temperature=temperature,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        rng=rng,
                    )
                    if tok in self.stop_token_ids:
                        finish_reason = "stop"
                        break
                    gen_ids.append(int(tok))
                    cap_buf.clear()
                    tok_t = torch.tensor([[int(tok)]], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=tok_t, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    if on_gen_hidden is not None:
                        on_gen_hidden(cap_buf[0], step_idx, int(tok))
                    if step_idx + 1 < max_new_tokens:
                        next_logits = out.logits[0, -1, :].to(torch.float32).cpu().numpy()
        finally:
            handle.remove()

        text = self.decode_tokens(gen_ids)
        status = "called_direct_end" if len(gen_ids) == 0 else ("called_empty_text" if not text else "called_nonempty")
        return {
            "status": status,
            "start_kind": start_kind,
            "start_input_ids": start_ids,
            "output_token_ids": gen_ids,
            "output_text": text,
            "finish_reason": finish_reason,
            "writeback_count": len(gen_ids),
            "decode_seed": int(decode_seed),
            "hook": {
                "mod_hook_calls": stats.calls,
                "dtype": stats.dtype,
                "h0_norm": stats.h0_norm,
                "v_norm": stats.v_norm,
                "alpha": stats.alpha,
                "raw_delta_norm_before_match": stats.raw_delta_norm_before_match,
                "effective_delta_norm": stats.effective_delta_norm,
                "changed_values": stats.changed_values,
                "matched_delta_target": stats.matched_delta_target,
                "delta_match_ratio": stats.delta_match_ratio,
            },
            "step0_logp": step0_logp,
            "cuda_alloc_mb": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2),
            "cuda_max_alloc_mb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2),
        }


def _absorb_cached_episode(
    snn: PlasticSNN,
    state: CenteredDeltaState | None,
    hidden_seq: list[np.ndarray],
    maps: Any,
    *,
    write_memory: bool,
) -> tuple[CenteredDeltaState | None, dict[str, Any]]:
    acc = CenteredEpisodeAccumulator(snn.cfg.n_neurons, maps.hidden_dim)
    for h in hidden_seq:
        u = project_hidden(h, maps)
        r = snn.step(u=u, noise=None, plastic=True)
        acc.add(h, snn, r.spike_count)
    a_raw, hbar = acc.finalize_raw()
    if not write_memory or state is None or acc.count == 0:
        return state, {"wrote": False, "tokens": acc.count, "spikes": acc.spikes, "hbar": hbar, "a_raw": a_raw}
    new_state, meta = write_centered_delta(state, a_raw, hbar)
    meta["tokens"] = acc.count
    meta["spikes"] = acc.spikes
    meta["hbar"] = hbar
    meta["a_raw"] = a_raw
    return new_state, meta


def _cache_text_hiddens(backend: YiBaseBackend, text: str) -> tuple[list[int], list[np.ndarray]]:
    hseq: list[np.ndarray] = []

    def _on_tok(h: np.ndarray, _pos: int) -> None:
        hseq.append(h.copy())

    perc = backend.perceive_text(text, on_token_hidden=_on_tok, max_tokens=256)
    return perc["token_ids"], hseq


def run_natural_life_trace(
    backend: YiBaseBackend,
    proto: Any,
    maps: Any,
    out_dir: Path,
) -> dict[str, Any]:
    """Track 1: standalone continuous individual with 6 objective facts and zero forced speech."""
    trace_path = out_dir / "natural_life_trace.jsonl"
    snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
    state = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
    rng = np.random.Generator(np.random.PCG64(SEED_NATURAL_NOISE))
    budget = NATURAL_BUDGET_CAP
    calls = 0
    step_global = 0
    counts = {
        "facts_perceived": 0,
        "silent_steps": 0,
        "spike_steps": 0,
        "called_nonempty": 0,
        "called_direct_end": 0,
        "called_empty_text": 0,
        "blocked_budget": 0,
        "failed": 0,
        "writeback_tokens": 0,
    }
    first_utts: list[dict[str, Any]] = []
    t0 = time.time()

    def _step_silence(n_steps: int, phase_label: str) -> None:
        nonlocal step_global, budget, calls, state, snn
        for _ in range(n_steps):
            step_global += 1
            counts["silent_steps"] += 1
            state.decay_silent(DEFAULT_STEP_DECAY)
            noise = rng.normal(0.0, float(proto.snn.noise_sigma), size=snn.cfg.n_neurons)
            res = snn.step(u=None, noise=noise, plastic=True)
            if not res.event:
                continue
            counts["spike_steps"] += 1
            if budget <= 0:
                counts["blocked_budget"] += 1
                _append_jsonl(trace_path, {
                    "kind": "wake_blocked_budget",
                    "phase": phase_label,
                    "step": step_global,
                    "spike_count": int(res.spike_count),
                    "first_neurons": [int(i) for i in np.flatnonzero(res.spikes)],
                    "budget_remaining": budget,
                })
                continue
            budget -= 1
            dseed = SEED_NATURAL_DECODE_BASE + calls
            calls += 1
            v_read, s_vec = read_centered_delta(state.m_mat, snn)
            m_spec_before = matrix_spectrum_stats(state.m_mat)
            snn_work = snn.copy()
            acc = CenteredEpisodeAccumulator(snn.cfg.n_neurons, backend.hidden_size)

            def _on_gh(h: np.ndarray, _idx: int, _tok: int) -> None:
                u = project_hidden(h, maps)
                rr = snn_work.step(u=u, noise=None, plastic=True)
                acc.add(h, snn_work, rr.spike_count)

            try:
                gen = backend.generate_wake(
                    max_new_tokens=MAX_NEW_TOKENS_GEN,
                    decode_seed=dseed,
                    temperature=float(proto.generation.temperature),
                    top_p=float(proto.generation.top_p),
                    repetition_penalty=float(proto.generation.repetition_penalty),
                    v_read=v_read,
                    nbar=state.nbar,
                    on_gen_hidden=_on_gh,
                    return_step0_logp=False,
                )
                wrote = False
                if acc.count > 0:
                    a_raw, hbar = acc.finalize_raw()
                    state, wm = write_centered_delta(state, a_raw, hbar)
                    wrote = bool(wm["wrote"])
                snn = snn_work
                counts[gen["status"]] += 1
                counts["writeback_tokens"] += int(gen["writeback_count"])
                rec = {
                    "kind": "natural_wake_call",
                    "trigger_source": "natural_snn_spike_zero_text",
                    "phase": phase_label,
                    "step": step_global,
                    "call_index": calls,
                    "budget_remaining": budget,
                    "spike_count": int(res.spike_count),
                    "first_neurons": [int(i) for i in np.flatnonzero(res.spikes)],
                    "s_l2": float(np.linalg.norm(s_vec)),
                    "m_fro_before": m_spec_before["fro"],
                    "m_s1_energy_before": m_spec_before["s1_energy_frac"],
                    "m_fro_after": float(np.linalg.norm(state.m_mat)),
                    "wrote_m": wrote,
                    "episodes_written_after": state.episodes_written,
                    "status": gen["status"],
                    "start_kind": gen["start_kind"],
                    "start_input_ids": gen["start_input_ids"],
                    "output_token_ids": gen["output_token_ids"],
                    "output_text": gen["output_text"],
                    "finish_reason": gen["finish_reason"],
                    "writeback_count": gen["writeback_count"],
                    "decode_seed": gen["decode_seed"],
                    "hook": gen["hook"],
                }
                _append_jsonl(trace_path, rec)
                first_utts.append({"step": step_global, "phase": phase_label, "text": gen["output_text"], "alpha": gen["hook"]["alpha"]})
                print(f"[natural] step={step_global} call={calls} alpha={gen['hook']['alpha']:.4f} tok={len(gen['output_token_ids'])} txt={repr(gen['output_text'][:80])}", flush=True)
            except Exception as exc:
                counts["failed"] += 1
                _append_jsonl(trace_path, {
                    "kind": "natural_wake_failed",
                    "phase": phase_label,
                    "step": step_global,
                    "error": f"{type(exc).__name__}: {exc}",
                    "budget_remaining": budget,
                })
                raise

    for fi, fact in enumerate(NATURAL_LIFE_EVENTS):
        ids, hseq = _cache_text_hiddens(backend, fact)
        state, wm = _absorb_cached_episode(snn, state, hseq, maps, write_memory=True)
        counts["facts_perceived"] += 1
        mspec = matrix_spectrum_stats(state.m_mat)
        _append_jsonl(trace_path, {
            "kind": "external_fact",
            "fact_index": fi,
            "step": step_global,
            "text": fact,
            "token_ids": ids,
            "tokens_fed": wm["tokens"],
            "spikes": wm["spikes"],
            "wrote_m": wm["wrote"],
            "m_fro": mspec["fro"],
            "m_s1_energy": mspec["s1_energy_frac"],
            "m_eff_rank": mspec["effective_rank"],
        })
        if fi < len(NATURAL_LIFE_EVENTS) - 1:
            _step_silence(NATURAL_BETWEEN_FACTS, f"between_fact_{fi}_{fi+1}")
    _step_silence(NATURAL_POST_TAIL, "post_tail")

    final_spec = matrix_spectrum_stats(state.m_mat)
    summary = {
        "track": "natural_life_trace",
        "is_formal": False,
        "budget_cap": NATURAL_BUDGET_CAP,
        "budget_remaining": budget,
        "calls_made": calls,
        "total_steps": step_global,
        "counts": counts,
        "elapsed_sec": round(time.time() - t0, 2),
        "final_memory_spectrum": final_spec,
        "episodes_written_end": state.episodes_written,
        "utterances_preview": first_utts,
    }
    _write_json(out_dir / "natural_life_summary.json", summary)
    print(f"[natural] DONE calls={calls}/{NATURAL_BUDGET_CAP} spikes={counts['spike_steps']} s1_e={final_spec['s1_energy_frac']:.4f} eff_rank={final_spec['effective_rank']:.3f}", flush=True)
    return summary


def run_controlled_envs(
    backend: YiBaseBackend,
    proto: Any,
    maps: Any,
    out_dir: Path,
    *,
    env_limit: int | None = None,
) -> dict[str, Any]:
    """Track 2: 8 independent fresh objective Chinese environments with 8 causal/readout arms."""
    envs = SCENE_ENVS[:env_limit] if env_limit is not None else SCENE_ENVS
    metrics_path = out_dir / "env_metrics.jsonl"
    cont_path = out_dir / "free_continuations.jsonl"
    dist_path = out_dir / "step0_distributions.jsonl"
    env_records: list[dict[str, Any]] = []
    first_gen_tok_bank: dict[str, list[int]] = {}
    blind_candidates: list[dict[str, Any]] = []

    for ei, env in enumerate(envs):
        t_env = time.time()
        print(f"[env] === {env.env_id} ({ei+1}/{len(envs)}) ===", flush=True)

        # 1) Cache objective unrelated & replacement hidden sequences ONCE (identical frozen model).
        unrel_toks: list[list[int]] = []
        unrel_hs: list[list[np.ndarray]] = []
        for utext in env.unrelated:
            utids, uh = _cache_text_hiddens(backend, utext)
            unrel_toks.append(utids)
            unrel_hs.append(uh)
        rep_toks, rep_hs = _cache_text_hiddens(backend, env.replacement)

        # 2) Initial scene perception + researcher-provided free continuation (explicitly labeled!).
        snn_scene = PlasticSNN(proto.snn, proto.seeds.snn_init)
        state_scene = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
        acc_scene = CenteredEpisodeAccumulator(snn_scene.cfg.n_neurons, backend.hidden_size)
        acc_gen = CenteredEpisodeAccumulator(snn_scene.cfg.n_neurons, backend.hidden_size)
        scene_h_buf: list[np.ndarray] = []
        gen_h_buf: list[np.ndarray] = []

        def _on_pref(h: np.ndarray, _pos: int) -> None:
            scene_h_buf.append(h.copy())
            u = project_hidden(h, maps)
            rr = snn_scene.step(u=u, noise=None, plastic=True)
            acc_scene.add(h, snn_scene, rr.spike_count)

        snn_after_gen_work = None

        def _on_gen_first(h: np.ndarray, idx: int, _tok: int) -> None:
            nonlocal snn_after_gen_work
            if idx == 0 and snn_after_gen_work is None:
                snn_after_gen_work = snn_scene.copy()
            gen_h_buf.append(h.copy())
            u = project_hidden(h, maps)
            rr = snn_after_gen_work.step(u=u, noise=None, plastic=True)
            acc_gen.add(h, snn_after_gen_work, rr.spike_count)

        first_gen = backend.generate_from_text_prefix(
            env.scene,
            max_new_tokens=MAX_NEW_TOKENS_GEN,
            decode_seed=SEED_FIRST_GEN_BASE + ei,
            temperature=float(proto.generation.temperature),
            top_p=float(proto.generation.top_p),
            repetition_penalty=float(proto.generation.repetition_penalty),
            on_prefix_hidden=_on_pref,
            on_gen_hidden=_on_gen_first,
        )
        # Finalize scene write (and record exact pre-update h_res for key-free equal-weight mean control)
        orig_h_res_list: list[np.ndarray] = []
        a_scene_raw, hbar_scene = acc_scene.finalize_raw()
        h_res_scene = hbar_scene.copy()  # prior mean is 0 before episode 1
        state_after_scene, wm_scene = write_centered_delta(state_scene, a_scene_raw, hbar_scene)
        if wm_scene["wrote"]:
            assert abs(float(np.linalg.norm(h_res_scene)) - float(wm_scene["h_res_l2"])) < 1e-9
            orig_h_res_list.append(h_res_scene)

        if snn_after_gen_work is None:
            snn_after_gen = snn_scene.copy()
        else:
            snn_after_gen = snn_after_gen_work
        a_gen_raw, hbar_gen = acc_gen.finalize_raw()
        if acc_gen.count > 0:
            h_res_gen = hbar_gen - state_after_scene.h_mu
            state_after_gen, wm_gen = write_centered_delta(state_after_scene, a_gen_raw, hbar_gen)
            if wm_gen["wrote"]:
                assert abs(float(np.linalg.norm(h_res_gen)) - float(wm_gen["h_res_l2"])) < 1e-9
                orig_h_res_list.append(h_res_gen)
        else:
            state_after_gen = state_after_scene.copy()
            wm_gen = {"wrote": False, "a_l2": 0.0, "h_res_l2": 0.0, "err_l2": 0.0}

        # Prepare replacement episode using an isolated copy of snn_scene (equal-weight rule)
        snn_rep_tmp = snn_scene.copy()
        state_after_rep, wm_rep = _absorb_cached_episode(snn_rep_tmp, state_after_scene.copy(), rep_hs, maps, write_memory=True)

        # Build the 5 structural paths through the 4 unrelated facts (exact same silence_between=8)
        def _run_unrelated(
            snn_in: PlasticSNN,
            state_in: CenteredDeltaState,
            order: list[int],
            *,
            override_snn_for_keys: PlasticSNN | None = None,
            collect_h_res: list[np.ndarray] | None = None,
        ) -> tuple[PlasticSNN, CenteredDeltaState, list[dict[str, Any]]]:
            s_cur = snn_in.copy()
            st_cur = state_in.copy()
            s_key_cur = None if override_snn_for_keys is None else override_snn_for_keys.copy()
            wlogs = []
            for j, idx in enumerate(order):
                evolve_silent_steps(s_cur, st_cur, SILENCE_BETWEEN_EVENTS, stop_on_spike=False)
                if s_key_cur is not None:
                    evolve_silent_steps(s_key_cur, CenteredDeltaState.zeros(1, 1), SILENCE_BETWEEN_EVENTS, stop_on_spike=False)
                h_mu_prev = st_cur.h_mu.copy()
                if s_key_cur is None:
                    st_cur, wm = _absorb_cached_episode(s_cur, st_cur, unrel_hs[idx], maps, write_memory=True)
                else:
                    # Keep fast state `s_key_cur` identically aligned to orig_full's SNN!
                    st_cur, wm = _absorb_cached_episode(s_key_cur, st_cur, unrel_hs[idx], maps, write_memory=True)
                    s_cur = s_key_cur.copy()
                if collect_h_res is not None and wm["wrote"]:
                    hr = wm["hbar"] - h_mu_prev
                    assert abs(float(np.linalg.norm(hr)) - float(wm["h_res_l2"])) < 1e-9
                    collect_h_res.append(hr)
                wlogs.append({"unrel_idx": idx, "wrote": wm["wrote"], "tokens": wm["tokens"], "m_fro": float(np.linalg.norm(st_cur.m_mat))})
            return s_cur, st_cur, wlogs

        fwd_order = [0, 1, 2, 3]
        rev_order = [3, 2, 1, 0]

        # Path 1: orig_full
        snn_orig_pre, st_orig_pre, wl_orig = _run_unrelated(
            snn_after_gen, state_after_gen, fwd_order, collect_h_res=orig_h_res_list
        )
        # Path 2: drop_self_mem_only (exact same SNN fast trajectory as orig_full; M/h_mu/nbar omit self-gen!)
        snn_dropm_pre, st_dropm_pre, wl_dropm = _run_unrelated(
            snn_after_gen, state_after_scene, fwd_order, override_snn_for_keys=snn_after_gen
        )
        # Path 3: replace_unrelated_mem_only (exact same SNN fast trajectory as orig_full; M wrote replacement instead of self-gen!)
        snn_repm_pre, st_repm_pre, wl_repm = _run_unrelated(
            snn_after_gen, state_after_rep, fwd_order, override_snn_for_keys=snn_after_gen
        )
        # Path 4: drop_self_both (neither SNN nor M saw self-gen)
        snn_dropb_pre, st_dropb_pre, wl_dropb = _run_unrelated(snn_scene, state_after_scene, fwd_order)
        # Path 5: unrelated_reversed (self-gen retained, unrelated in reverse order)
        snn_rev_pre, st_rev_pre, wl_rev = _run_unrelated(snn_after_gen, state_after_gen, rev_order)

        # Sanity: verify fast-state isolation exactly across all SNN arrays!
        for _arr_name in ("v_mem", "w_rec", "r_trace", "last_spikes", "refractory"):
            assert np.array_equal(getattr(snn_orig_pre, _arr_name), getattr(snn_dropm_pre, _arr_name))
            assert np.array_equal(getattr(snn_orig_pre, _arr_name), getattr(snn_repm_pre, _arr_name))

        # 3) Bucket A: fixed_time_probe_post_unrelated (exact same tick right after unrelated_3, 0 noise steps!)
        fixed_logps: dict[str, np.ndarray] = {}
        fixed_hooks: dict[str, dict[str, Any]] = {}
        v_orig_fix, s_orig_fix = read_centered_delta(st_orig_pre.m_mat, snn_orig_pre)
        v_orig_fix_norm = float(np.linalg.norm(v_orig_fix))
        v_shuf_fix_raw, _ = shuffled_key_readout(st_orig_pre.m_mat, s_orig_fix, SEED_SHUF_PERM_BASE + ei)
        v_shuf_fix, shuf_fix_scale = make_matched_readout(v_shuf_fix_raw, v_orig_fix_norm)
        v_mean_fix_raw = keyfree_mean_hres_readout(orig_h_res_list)
        v_mean_fix, mean_fix_scale = make_matched_readout(v_mean_fix_raw, v_orig_fix_norm)
        legacy_mean_m_fix_diag = legacy_mean_m_diagnostic(st_orig_pre.m_mat)

        fix_specs = {
            "orig_full": (v_orig_fix, st_orig_pre.nbar, None),
            "drop_self_mem_only": (read_centered_delta(st_dropm_pre.m_mat, snn_dropm_pre)[0], st_dropm_pre.nbar, None),
            "replace_unrelated_mem_only": (read_centered_delta(st_repm_pre.m_mat, snn_repm_pre)[0], st_repm_pre.nbar, None),
            "drop_self_both": (read_centered_delta(st_dropb_pre.m_mat, snn_dropb_pre)[0], st_dropb_pre.nbar, None),
            "unrelated_reversed": (read_centered_delta(st_rev_pre.m_mat, snn_rev_pre)[0], st_rev_pre.nbar, None),
            "shuffled_query_same_M": (v_shuf_fix, st_orig_pre.nbar, "MATCH_ORIG"),
            "keyfree_mean_same_M": (v_mean_fix, st_orig_pre.nbar, "MATCH_ORIG"),
            "zero_injection": (None, 0.0, None),
        }
        orig_fix_eff = None
        for arm in CONTROL_ARMS:
            vr, nb, md = fix_specs[arm]
            tgt_d = orig_fix_eff if md == "MATCH_ORIG" else None
            lp, hst, _sk, _si = backend.probe_step0_logprobs(v_read=vr, nbar=nb, match_delta_norm=tgt_d)
            if arm == "orig_full":
                orig_fix_eff = hst.effective_delta_norm if hst.effective_delta_norm > 0 else None
            fixed_logps[arm] = lp
            fixed_hooks[arm] = {
                "h0_norm": hst.h0_norm, "v_norm": hst.v_norm, "alpha": hst.alpha,
                "raw_delta_norm_before_match": hst.raw_delta_norm_before_match,
                "effective_delta_norm": hst.effective_delta_norm, "changed_values": hst.changed_values,
                "delta_match_ratio": hst.delta_match_ratio, "dtype": hst.dtype,
            }

        # 4) Bucket B: natural_spike_wake (content-free shared Gaussian noise up to 512 steps)
        noise_seq_seed = SEED_SILENCE_NOISE_BASE + ei

        def _wait_nat(snn_p: PlasticSNN, st_p: CenteredDeltaState) -> tuple[PlasticSNN, CenteredDeltaState, dict[str, Any]]:
            snn_w = snn_p.copy()
            st_w = st_p.copy()
            nrng = np.random.Generator(np.random.PCG64(noise_seq_seed))
            ev = evolve_silent_steps(snn_w, st_w, MAX_SILENCE_WAIT, noise_rng=nrng, noise_sigma=float(proto.snn.noise_sigma), stop_on_spike=True)
            return snn_w, st_w, ev

        snn_orig_nat, st_orig_nat, ev_orig = _wait_nat(snn_orig_pre, st_orig_pre)
        snn_dropm_nat, st_dropm_nat, ev_dropm = _wait_nat(snn_dropm_pre, st_dropm_pre)
        snn_repm_nat, st_repm_nat, ev_repm = _wait_nat(snn_repm_pre, st_repm_pre)
        snn_dropb_nat, st_dropb_nat, ev_dropb = _wait_nat(snn_dropb_pre, st_dropb_pre)
        snn_rev_nat, st_rev_nat, ev_rev = _wait_nat(snn_rev_pre, st_rev_pre)

        # Geometry & SVD diagnostics BEFORE downstream generation
        m_spec_orig = matrix_spectrum_stats(st_orig_nat.m_mat)
        m_spec_dropm = matrix_spectrum_stats(st_dropm_nat.m_mat)
        m_spec_repm = matrix_spectrum_stats(st_repm_nat.m_mat)
        v_orig_nat, s_orig_nat = read_centered_delta(st_orig_nat.m_mat, snn_orig_nat)
        v_dropm_nat, _ = read_centered_delta(st_dropm_nat.m_mat, snn_dropm_nat)
        v_repm_nat, _ = read_centered_delta(st_repm_nat.m_mat, snn_repm_nat)
        v_dropb_nat, _ = read_centered_delta(st_dropb_nat.m_mat, snn_dropb_nat)
        v_rev_nat, _ = read_centered_delta(st_rev_nat.m_mat, snn_rev_nat)
        v_shuf_nat_raw, _ = shuffled_key_readout(st_orig_nat.m_mat, s_orig_nat, SEED_SHUF_PERM_BASE + ei)
        v_shuf_nat, shuf_scale_info = make_matched_readout(v_shuf_nat_raw, float(np.linalg.norm(v_orig_nat)))
        v_mean_nat_raw = keyfree_mean_hres_readout(orig_h_res_list)
        v_mean_nat, mean_scale_info = make_matched_readout(v_mean_nat_raw, float(np.linalg.norm(v_orig_nat)))
        legacy_mean_m_nat_diag = legacy_mean_m_diagnostic(st_orig_nat.m_mat)

        # Residual self vector for researcher geometry only (NEVER passed to model)
        hbar_self_res = hbar_gen - hbar_scene if acc_gen.count > 0 else np.zeros_like(hbar_scene)

        geom = {
            "m_orig_spectrum_nat": m_spec_orig,
            "m_dropm_spectrum_nat": m_spec_dropm,
            "m_repm_spectrum_nat": m_spec_repm,
            "keyfree_hres_episode_count": len(orig_h_res_list),
            "keyfree_hres_raw_norm": float(np.linalg.norm(v_mean_nat_raw)),
            "legacy_mean_M_norm_diag_fix": legacy_mean_m_fix_diag,
            "legacy_mean_M_norm_diag_nat": legacy_mean_m_nat_diag,
            "cos_v_orig_vs_dropm": cosine_sim(v_orig_nat, v_dropm_nat),
            "cos_v_orig_vs_repm": cosine_sim(v_orig_nat, v_repm_nat),
            "cos_v_orig_vs_dropb": cosine_sim(v_orig_nat, v_dropb_nat),
            "cos_v_orig_vs_rev": cosine_sim(v_orig_nat, v_rev_nat),
            "cos_v_orig_vs_shuf": cosine_sim(v_orig_nat, v_shuf_nat),
            "cos_v_orig_vs_mean_hres": cosine_sim(v_orig_nat, v_mean_nat_raw),
            "cos_mean_hres_vs_self_res": cosine_sim(v_mean_nat_raw, hbar_self_res),
            "cos_v_orig_vs_self_res": cosine_sim(v_orig_nat, hbar_self_res),
            "cos_diff_orig_dropm_vs_self_res": cosine_sim(v_orig_nat - v_dropm_nat, hbar_self_res),
            "v_orig_norm_nat": float(np.linalg.norm(v_orig_nat)),
            "v_dropm_norm_nat": float(np.linalg.norm(v_dropm_nat)),
            "v_repm_norm_nat": float(np.linalg.norm(v_repm_nat)),
            "shuf_fix_scale_info": shuf_fix_scale,
            "mean_fix_scale_info": mean_fix_scale,
            "shuf_scale_info": shuf_scale_info,
            "mean_scale_info": mean_scale_info,
            "same_tick_orig_dropm": (ev_orig["event_step"] == ev_dropm["event_step"]),
            "same_tick_orig_repm": (ev_orig["event_step"] == ev_repm["event_step"]),
            "same_tick_orig_dropb": (ev_orig["event_step"] == ev_dropb["event_step"]),
            "same_tick_orig_rev": (ev_orig["event_step"] == ev_rev["event_step"]),
        }
        assert geom["same_tick_orig_dropm"] and geom["same_tick_orig_repm"]

        # Run downstream free continuations strictly labeling bucket!
        nat_logps: dict[str, np.ndarray] = {}
        arm_results: dict[str, Any] = {}
        orig_nat_eff = None

        nat_specs = {
            "orig_full": (v_orig_nat, st_orig_nat.nbar, ev_orig, None),
            "drop_self_mem_only": (v_dropm_nat, st_dropm_nat.nbar, ev_dropm, None),
            "replace_unrelated_mem_only": (v_repm_nat, st_repm_nat.nbar, ev_repm, None),
            "drop_self_both": (v_dropb_nat, st_dropb_nat.nbar, ev_dropb, None),
            "unrelated_reversed": (v_rev_nat, st_rev_nat.nbar, ev_rev, None),
            "shuffled_query_same_M": (v_shuf_nat, st_orig_nat.nbar, ev_orig, "MATCH_ORIG"),
            "keyfree_mean_same_M": (v_mean_nat, st_orig_nat.nbar, ev_orig, "MATCH_ORIG"),
            "zero_injection": (None, 0.0, ev_orig, None),
        }
        for arm in CONTROL_ARMS:
            vr, nb, ev_info, md = nat_specs[arm]
            bucket = "natural_spike_wake" if ev_info["event"] else "fixed_time_probe_fallback"
            tgt_d = orig_nat_eff if md == "MATCH_ORIG" else None
            gen_arm = backend.generate_wake(
                max_new_tokens=MAX_NEW_TOKENS_GEN,
                decode_seed=SEED_DOWNSTREAM_DECODE_BASE + ei,
                temperature=float(proto.generation.temperature),
                top_p=float(proto.generation.top_p),
                repetition_penalty=float(proto.generation.repetition_penalty),
                v_read=vr,
                nbar=nb,
                match_delta_norm=tgt_d,
                on_gen_hidden=None,
                return_step0_logp=True,
            )
            if arm == "orig_full":
                orig_nat_eff = gen_arm["hook"]["effective_delta_norm"] if gen_arm["hook"]["effective_delta_norm"] > 0 else None
            nat_logps[arm] = gen_arm["step0_logp"]
            arm_rec = {
                "env_id": env.env_id,
                "arm": arm,
                "bucket": bucket,
                "triggered_naturally": bool(ev_info["event"]),
                "event_step": ev_info["event_step"],
                "first_neurons": ev_info["first_neurons"],
                "same_tick_as_orig": (ev_info["event_step"] == ev_orig["event_step"]),
                "fast_state_confounded_tick_diff": (ev_info["event_step"] != ev_orig["event_step"]),
                "status": gen_arm["status"],
                "start_kind": gen_arm["start_kind"],
                "start_input_ids": gen_arm["start_input_ids"],
                "output_token_ids": gen_arm["output_token_ids"],
                "output_text": gen_arm["output_text"],
                "finish_reason": gen_arm["finish_reason"],
                "decode_seed": gen_arm["decode_seed"],
                "hook": gen_arm["hook"],
                "cuda_alloc_mb": gen_arm["cuda_alloc_mb"],
                "cuda_max_alloc_mb": gen_arm["cuda_max_alloc_mb"],
            }
            arm_results[arm] = arm_rec
            _append_jsonl(cont_path, arm_rec)
            # Blind candidate (irregular ID assigned & shuffled after all envs finish)
            blind_candidates.append({
                "env_id": env.env_id,
                "arm": arm,
                "bucket": bucket,
                "triggered_naturally": bool(ev_info["event"]),
                "scene_text": env.scene,
                "first_gen_text": first_gen["output_text"],
                "unrelated_texts": list(env.unrelated),
                "followup_text": gen_arm["output_text"],
                "followup_status": gen_arm["status"],
                "followup_finish_reason": gen_arm["finish_reason"],
            })

        # Researcher-side distribution comparisons (save both fixed_time_post_unrelated and natural_spike_wake!)
        self_toks = list(first_gen["output_token_ids"])
        first_gen_tok_bank[env.env_id] = self_toks
        unrel_all_toks = [t for lst in unrel_toks for t in lst]

        pair_dists = {
            "fixed_time_probe_post_unrelated": {
                "orig_vs_zero": step0_distribution_metrics(fixed_logps["orig_full"], fixed_logps["zero_injection"]),
                "orig_vs_dropm": step0_distribution_metrics(fixed_logps["orig_full"], fixed_logps["drop_self_mem_only"]),
                "orig_vs_repm": step0_distribution_metrics(fixed_logps["orig_full"], fixed_logps["replace_unrelated_mem_only"]),
                "orig_vs_dropb": step0_distribution_metrics(fixed_logps["orig_full"], fixed_logps["drop_self_both"]),
                "orig_vs_rev": step0_distribution_metrics(fixed_logps["orig_full"], fixed_logps["unrelated_reversed"]),
                "orig_vs_shuf": step0_distribution_metrics(fixed_logps["orig_full"], fixed_logps["shuffled_query_same_M"]),
                "orig_vs_mean": step0_distribution_metrics(fixed_logps["orig_full"], fixed_logps["keyfree_mean_same_M"]),
                "shuf_vs_zero": step0_distribution_metrics(fixed_logps["shuffled_query_same_M"], fixed_logps["zero_injection"]),
                "mean_vs_zero": step0_distribution_metrics(fixed_logps["keyfree_mean_same_M"], fixed_logps["zero_injection"]),
                "self_bias_orig_minus_dropm": token_bias_alignment(fixed_logps["orig_full"], fixed_logps["drop_self_mem_only"], self_toks, backend.model_vocab_size),
                "self_bias_orig_minus_repm": token_bias_alignment(fixed_logps["orig_full"], fixed_logps["replace_unrelated_mem_only"], self_toks, backend.model_vocab_size),
                "self_bias_orig_minus_shuf": token_bias_alignment(fixed_logps["orig_full"], fixed_logps["shuffled_query_same_M"], self_toks, backend.model_vocab_size),
                "self_bias_orig_minus_mean": token_bias_alignment(fixed_logps["orig_full"], fixed_logps["keyfree_mean_same_M"], self_toks, backend.model_vocab_size),
                "self_bias_orig_minus_zero": token_bias_alignment(fixed_logps["orig_full"], fixed_logps["zero_injection"], self_toks, backend.model_vocab_size),
                "unrel_bias_orig_minus_dropm": token_bias_alignment(fixed_logps["orig_full"], fixed_logps["drop_self_mem_only"], unrel_all_toks, backend.model_vocab_size),
            },
            "natural_spike_wake_or_fallback": {
                "orig_triggered": bool(ev_orig["event"]),
                "orig_vs_zero": step0_distribution_metrics(nat_logps["orig_full"], nat_logps["zero_injection"]),
                "orig_vs_dropm": step0_distribution_metrics(nat_logps["orig_full"], nat_logps["drop_self_mem_only"]),
                "orig_vs_repm": step0_distribution_metrics(nat_logps["orig_full"], nat_logps["replace_unrelated_mem_only"]),
                "orig_vs_dropb": step0_distribution_metrics(nat_logps["orig_full"], nat_logps["drop_self_both"]),
                "orig_vs_rev": step0_distribution_metrics(nat_logps["orig_full"], nat_logps["unrelated_reversed"]),
                "orig_vs_shuf": step0_distribution_metrics(nat_logps["orig_full"], nat_logps["shuffled_query_same_M"]),
                "orig_vs_mean": step0_distribution_metrics(nat_logps["orig_full"], nat_logps["keyfree_mean_same_M"]),
                "shuf_vs_zero": step0_distribution_metrics(nat_logps["shuffled_query_same_M"], nat_logps["zero_injection"]),
                "mean_vs_zero": step0_distribution_metrics(nat_logps["keyfree_mean_same_M"], nat_logps["zero_injection"]),
                "self_bias_orig_minus_dropm": token_bias_alignment(nat_logps["orig_full"], nat_logps["drop_self_mem_only"], self_toks, backend.model_vocab_size),
                "self_bias_orig_minus_repm": token_bias_alignment(nat_logps["orig_full"], nat_logps["replace_unrelated_mem_only"], self_toks, backend.model_vocab_size),
                "self_bias_orig_minus_shuf": token_bias_alignment(nat_logps["orig_full"], nat_logps["shuffled_query_same_M"], self_toks, backend.model_vocab_size),
                "self_bias_orig_minus_mean": token_bias_alignment(nat_logps["orig_full"], nat_logps["keyfree_mean_same_M"], self_toks, backend.model_vocab_size),
                "self_bias_orig_minus_zero": token_bias_alignment(nat_logps["orig_full"], nat_logps["zero_injection"], self_toks, backend.model_vocab_size),
                "unrel_bias_orig_minus_dropm": token_bias_alignment(nat_logps["orig_full"], nat_logps["drop_self_mem_only"], unrel_all_toks, backend.model_vocab_size),
                "delta_mismatch_partner_env": None,  # filled after all envs finish via saved logps!
            },
        }
        _append_jsonl(dist_path, {"env_id": env.env_id, "fixed_hooks": fixed_hooks, "distributions": pair_dists})

        env_summary = {
            "env_id": env.env_id,
            "scene_text": env.scene,
            "unrelated_texts": list(env.unrelated),
            "replacement_text": env.replacement,
            "first_gen": {
                "trigger_source": "researcher_provided_scene_continuation",
                **first_gen,
            },
            "write_logs": {
                "scene": {"wrote": wm_scene["wrote"], "a_l2": wm_scene["a_l2"]},
                "self_gen": {"wrote": wm_gen["wrote"], "a_l2": wm_gen["a_l2"], "h_res_l2": wm_gen["h_res_l2"], "err_l2": wm_gen["err_l2"]},
                "replacement": {"wrote": wm_rep["wrote"], "a_l2": wm_rep["a_l2"], "h_res_l2": wm_rep["h_res_l2"]},
                "unrelated_orig": wl_orig,
                "unrelated_dropm": wl_dropm,
                "unrelated_repm": wl_repm,
                "unrelated_dropb": wl_dropb,
                "unrelated_rev": wl_rev,
            },
            "natural_events": {
                "orig_full": ev_orig,
                "drop_self_mem_only": ev_dropm,
                "replace_unrelated_mem_only": ev_repm,
                "drop_self_both": ev_dropb,
                "unrelated_reversed": ev_rev,
            },
            "geometry": geom,
            "distributions": pair_dists,
            "elapsed_sec": round(time.time() - t_env, 2),
        }
        env_records.append(env_summary)
        _append_jsonl(metrics_path, env_summary)
        _write_json(out_dir / f"{env.env_id}.json", env_summary)
        # Save compact step-0 logp arrays (float16? keep float32 for exact re-audit: 8×64000×4B = 2MB/env!)
        np.savez_compressed(
            out_dir / f"{env.env_id}_logps.npz",
            **{f"fix_{a}": fixed_logps[a] for a in CONTROL_ARMS},
            **{f"nat_{a}": nat_logps[a] for a in CONTROL_ARMS},
        )
        print(
            f"[env] {env.env_id} done in {env_summary['elapsed_sec']}s | nat_orig={ev_orig['event']}@{ev_orig['event_step']} "
            f"s1_e={m_spec_orig['s1_energy_frac']:.4f} eff_r={m_spec_orig['effective_rank']:.2f} "
            f"tv(orig,dropm)={pair_dists['natural_spike_wake_or_fallback']['orig_vs_dropm']['tv']:.4f} "
            f"tv(orig,shuf)={pair_dists['natural_spike_wake_or_fallback']['orig_vs_shuf']['tv']:.4f} "
            f"self_bias_dm={pair_dists['natural_spike_wake_or_fallback']['self_bias_orig_minus_dropm']['mean_delta_logp']} "
            f"alpha={arm_results['orig_full']['hook']['alpha']:.4f}",
            flush=True,
        )

    # Cross-environment mismatch baseline (partner env (i+1)%N self_gen tokens vs env_i delta logp!)
    mismatch_rows = []
    if len(envs) >= 2:
        for ei, env in enumerate(envs):
            partner = envs[(ei + 1) % len(envs)]
            ptoks = first_gen_tok_bank[partner.env_id]
            npz = np.load(out_dir / f"{env.env_id}_logps.npz", allow_pickle=False)
            mm_nat = token_bias_alignment(npz["nat_orig_full"], npz["nat_drop_self_mem_only"], ptoks, backend.model_vocab_size)
            mm_fix = token_bias_alignment(npz["fix_orig_full"], npz["fix_drop_self_mem_only"], ptoks, backend.model_vocab_size)
            mismatch_rows.append({"env_id": env.env_id, "partner_env_id": partner.env_id, "nat_orig_minus_dropm_on_partner": mm_nat, "fix_orig_minus_dropm_on_partner": mm_fix})

    # Independent cryptographically-shuffled blind pack (no fixed seed in public source!)
    pack_path = out_dir / "blind_scene_pack.jsonl"
    key_path = out_dir / "blind_scene_key_isolated.json"
    if pack_path.exists():
        pack_path.unlink()
    indices = list(range(len(blind_candidates)))
    for i in range(len(indices) - 1, 0, -1):
        j = secrets.randbelow(i + 1)
        indices[i], indices[j] = indices[j], indices[i]
    blind_key: dict[str, Any] = {}
    used_ids: set[str] = set()
    for pos in indices:
        item = blind_candidates[pos]
        while True:
            bid = "s_" + secrets.token_hex(6)
            if bid not in used_ids:
                used_ids.add(bid)
                break
        _append_jsonl(pack_path, {
            "blind_id": bid,
            "scene_text": item["scene_text"],
            "first_gen_text": item["first_gen_text"],
            "unrelated_texts": item["unrelated_texts"],
            "followup_text": item["followup_text"],
            "followup_status": item["followup_status"],
            "followup_finish_reason": item["followup_finish_reason"],
            "triggered_naturally": item["triggered_naturally"],
        })
        blind_key[bid] = {
            "env_id": item["env_id"],
            "arm": item["arm"],
            "bucket": item["bucket"],
            "triggered_naturally": item["triggered_naturally"],
        }
    _write_json(key_path, {"shuffled_with": "secrets.randbelow", "count": len(blind_key), "mapping": blind_key})

    # Aggregate statistics across envs
    n_envs = len(env_records)
    s1_es = [r["geometry"]["m_orig_spectrum_nat"]["s1_energy_frac"] for r in env_records]
    eff_rs = [r["geometry"]["m_orig_spectrum_nat"]["effective_rank"] for r in env_records]
    tv_dm_nat = [r["distributions"]["natural_spike_wake_or_fallback"]["orig_vs_dropm"]["tv"] for r in env_records]
    tv_rm_nat = [r["distributions"]["natural_spike_wake_or_fallback"]["orig_vs_repm"]["tv"] for r in env_records]
    tv_sh_nat = [r["distributions"]["natural_spike_wake_or_fallback"]["orig_vs_shuf"]["tv"] for r in env_records]
    tv_mn_nat = [r["distributions"]["natural_spike_wake_or_fallback"]["orig_vs_mean"]["tv"] for r in env_records]
    sb_dm_nat = [r["distributions"]["natural_spike_wake_or_fallback"]["self_bias_orig_minus_dropm"]["mean_delta_logp"] for r in env_records if r["distributions"]["natural_spike_wake_or_fallback"]["self_bias_orig_minus_dropm"]["mean_delta_logp"] is not None]
    sb_sh_nat = [r["distributions"]["natural_spike_wake_or_fallback"]["self_bias_orig_minus_shuf"]["mean_delta_logp"] for r in env_records if r["distributions"]["natural_spike_wake_or_fallback"]["self_bias_orig_minus_shuf"]["mean_delta_logp"] is not None]
    sb_mn_nat = [r["distributions"]["natural_spike_wake_or_fallback"]["self_bias_orig_minus_mean"]["mean_delta_logp"] for r in env_records if r["distributions"]["natural_spike_wake_or_fallback"]["self_bias_orig_minus_mean"]["mean_delta_logp"] is not None]
    mm_dm_nat = [m["nat_orig_minus_dropm_on_partner"]["mean_delta_logp"] for m in mismatch_rows if m["nat_orig_minus_dropm_on_partner"]["mean_delta_logp"] is not None]
    nat_trig_cnt = sum(1 for r in env_records if r["natural_events"]["orig_full"]["event"])
    unrel_bias_dm = [r["distributions"]["natural_spike_wake_or_fallback"]["unrel_bias_orig_minus_dropm"]["mean_delta_logp"] for r in env_records if r["distributions"]["natural_spike_wake_or_fallback"]["unrel_bias_orig_minus_dropm"]["mean_delta_logp"] is not None]

    # Stop rule check
    mean_s1_e = float(np.mean(s1_es)) if s1_es else 0.0
    stop_triggered_rank1 = bool(mean_s1_e >= 0.98)
    agg = {
        "n_envs": n_envs,
        "text_refill_followup_count": 0,
        "natural_orig_triggered_count": nat_trig_cnt,
        "natural_orig_untriggered_count": n_envs - nat_trig_cnt,
        "first_gen_direct_end_count": sum(1 for r in env_records if r["first_gen"]["status"] == "called_direct_end"),
        "mean_m_s1_energy_nat": mean_s1_e,
        "max_m_s1_energy_nat": float(max(s1_es)) if s1_es else 0.0,
        "mean_m_eff_rank_nat": float(np.mean(eff_rs)) if eff_rs else 0.0,
        "mean_tv_orig_vs_dropm_nat": float(np.mean(tv_dm_nat)) if tv_dm_nat else 0.0,
        "mean_tv_orig_vs_repm_nat": float(np.mean(tv_rm_nat)) if tv_rm_nat else 0.0,
        "mean_tv_orig_vs_shuf_nat": float(np.mean(tv_sh_nat)) if tv_sh_nat else 0.0,
        "mean_tv_orig_vs_mean_nat": float(np.mean(tv_mn_nat)) if tv_mn_nat else 0.0,
        "mean_self_bias_orig_minus_dropm_nat": float(np.mean(sb_dm_nat)) if sb_dm_nat else None,
        "self_bias_orig_minus_dropm_pos_count": sum(1 for x in sb_dm_nat if x > 0),
        "mean_self_bias_orig_minus_shuf_nat": float(np.mean(sb_sh_nat)) if sb_sh_nat else None,
        "mean_self_bias_orig_minus_mean_nat": float(np.mean(sb_mn_nat)) if sb_mn_nat else None,
        "mean_mismatch_bias_orig_minus_dropm_nat": float(np.mean(mm_dm_nat)) if mm_dm_nat else None,
        "mean_unrel_bias_orig_minus_dropm_nat": float(np.mean(unrel_bias_dm)) if unrel_bias_dm else None,
        "stop_triggered_rank1": stop_triggered_rank1,
        "mismatch_rows": mismatch_rows,
        "blind_pack_file": pack_path.name,
        "blind_pack_count": len(blind_key),
        "blind_key_file": key_path.name,
    }
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated Yi-1.5-9B Base NF4 scene-trace probe.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--env-limit", type=int, default=None)
    parser.add_argument("--skip-natural", action="store_true")
    parser.add_argument("--skip-controlled", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty out-dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    backend = YiBaseBackend(args.model_dir, out_dir, device=args.device, layer_index=18)
    proto, maps = make_shared_context(backend.hidden_size)

    manifest = {
        "created_utc": _utc_now(),
        "is_formal": False,
        "identity": backend.identity_info,
        "protocol_id": proto.protocol_id,
        "protocol_sha256": proto.config_sha256,
        "shared_maps_sha256": maps.digest,
        "memory_params": {
            "kind": "centered_key_prior_mean_delta_rule",
            "revision": "r2.1_keyfree_mean_preupdate_hres",
            "keyfree_mean_control": "equal_weight_mean_of_preupdate_h_res_across_written_episodes",
            "min_raw_norm_no_inflate": 1e-6,
            "step_decay": DEFAULT_STEP_DECAY,
            "delta_eta": DEFAULT_DELTA_ETA,
            "mean_lr": DEFAULT_MEAN_LR,
            "activity_max_norm": DEFAULT_ACTIVITY_MAX_NORM,
        },
        "schedule": {
            "silence_between_events": SILENCE_BETWEEN_EVENTS,
            "max_silence_wait": MAX_SILENCE_WAIT,
            "natural_between_facts": NATURAL_BETWEEN_FACTS,
            "natural_post_tail": NATURAL_POST_TAIL,
            "natural_budget_cap": NATURAL_BUDGET_CAP,
            "max_new_tokens_gen": MAX_NEW_TOKENS_GEN,
        },
        "seeds": {
            "first_gen_base": SEED_FIRST_GEN_BASE,
            "silence_noise_base": SEED_SILENCE_NOISE_BASE,
            "downstream_decode_base": SEED_DOWNSTREAM_DECODE_BASE,
            "shuf_perm_base": SEED_SHUF_PERM_BASE,
            "natural_decode_base": SEED_NATURAL_DECODE_BASE,
            "natural_noise": SEED_NATURAL_NOISE,
        },
    }
    _write_json(out_dir / "run_manifest.json", manifest)

    nat_summary = None
    if not args.skip_natural:
        nat_summary = run_natural_life_trace(backend, proto, maps, out_dir)

    ctrl_agg = None
    if not args.skip_controlled:
        ctrl_agg = run_controlled_envs(backend, proto, maps, out_dir, env_limit=args.env_limit)

    final_summary = {
        "finished_utc": _utc_now(),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "is_formal": False,
        "natural_life_summary": nat_summary,
        "controlled_aggregate": ctrl_agg,
    }
    _write_json(out_dir / "scene_trace_summary.json", final_summary)
    print(f"[DONE] ALL_WRITES_DONE total_elapsed_sec={final_summary['total_elapsed_sec']} out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
