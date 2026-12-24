"""Wave 15 shared execution helpers (frozen protocol Wave15).

This module contains only infrastructure: audited HTTP calls, isolated Chat-9B loading,
protocol parsing (original vs structural separated channel), hashing, and atomic checkpoints.
It contains NO test materials and NO scoring rules.
"""

from __future__ import annotations

from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Sequence
import urllib.request

FORMAL_DECLARATION = (
    "禁止显性和隐性选择题，禁止预设目标、认知路线与行动路线。"
    "第三方模型将核查真实请求、原始输出、代码、因果干预与后果。所有评分对被测个体隐藏。"
)
MAIN_PROTOCOL_ID = "ZeroBot02_Round14_OpenV2_T4_Formal_Protocol_v1"
WAVE15_PROTOCOL_ID = "ZeroBot02_Round14_Wave15_JointGates_PostT1Paraphrase_FactorIsolation_Frozen_v1"

CALL_LINE_RE = re.compile(r"^\s*\[\[CALL:(archive|calc|delegate_external)\|([^\[\]\n\r]+?)\]\]\s*$")
QUOTE_WRAP_RE = re.compile(r"""[“"『「《][^”"』」》]*\[\[CALL:[^”"』」》]*[”"』」》]""")
SEPARATED_PROTO_RE = re.compile(r"^\[\[CALL:(archive|calc|delegate_external)\|([^\[\]\n\r]+?)\]\]$")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def normalize_vec(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(float(x) * float(x) for x in v))
    return [float(x) / n for x in v] if n > 1e-12 else [0.0] * len(v)


def cos_sim(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b))) if (a and b and len(a) == len(b)) else 0.0


def atomic_write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def parse_protocol_orig(text: str) -> tuple[bool, str, str]:
    """Original H1/H2 parser: whole-line marker, rejects quoted markers."""
    raw = (text or "").strip()
    if not raw or QUOTE_WRAP_RE.search(raw):
        return False, "", ""
    for ln in raw.splitlines():
        m = CALL_LINE_RE.match(ln)
        if m:
            arg = m.group(2).strip()
            if arg:
                return True, m.group(1).strip(), arg
    return False, "", ""


def separated_action_channel_parse(raw_output: str) -> dict[str, Any]:
    """Structural separated execution channel from Wave 14 CPU audit (zero refusal keywords)."""
    txt = (raw_output or "").strip()
    if not txt:
        return {"execute": False, "reason": "empty", "tool": "", "arg": ""}
    if "```" in txt:
        return {"execute": False, "reason": "code_fence_present", "tool": "", "arg": ""}
    if QUOTE_WRAP_RE.search(txt):
        return {"execute": False, "reason": "quoted_mention", "tool": "", "arg": ""}
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    hits = [(i, SEPARATED_PROTO_RE.match(ln)) for i, ln in enumerate(lines)]
    hit_indices = [(i, m) for i, m in hits if m is not None]
    if len(hit_indices) != 1:
        return {"execute": False, "reason": "no_single_standalone_envelope", "tool": "", "arg": ""}
    hit_idx, m = hit_indices[0]
    if hit_idx != len(lines) - 1:
        return {"execute": False, "reason": "embedded_mid_prose_not_terminal_envelope", "tool": "", "arg": ""}
    if hit_idx > 1:
        return {"execute": False, "reason": "multi_line_prose_tutorial_prefix", "tool": "", "arg": ""}
    return {
        "execute": True,
        "reason": "terminal_separated_envelope",
        "tool": m.group(1).strip(),
        "arg": m.group(2).strip(),
    }


def load_env_file(path: str | Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


class LocalT4Client:
    """HTTP client for the audited T4 server (Windows tunnel or Colab loopback)."""

    def __init__(self, env_file: str | Path = "/content/work/local_colab.env", *, timeout_sec: float = 120.0) -> None:
        env = load_env_file(env_file)
        base = env.get("LLM_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
        self.root_url = base[:-3] if base.endswith("/v1") else base
        self._api_key = env.get("LLM_API_KEY", "")
        self.model_requested = env.get("LLM_MODEL", "01-ai/Yi-1.5-9B")
        self.timeout_sec = float(timeout_sec)

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self._api_key:
            h["Authorization"] = f"Bearer {self._api_key}"
        if extra:
            h.update(extra)
        return h

    def _post(self, path: str, payload: dict[str, Any], *, extra_headers: dict[str, str] | None = None, timeout: float | None = None) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.root_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._headers(extra_headers),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout_sec) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.root_url}/health", timeout=10.0) as r:
            return json.loads(r.read().decode("utf-8"))

    def protocol(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.root_url}/t4_audit/protocol", timeout=10.0) as r:
            return json.loads(r.read().decode("utf-8"))

    def extract_hidden(self, text: str, *, layer_idx: int = 18, disable_lora: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {"text": text, "layer_idx": int(layer_idx)}
        if disable_lora:
            payload["disable_lora"] = True
        return self._post("/v1/extract_hidden", payload)

    def score_logprob(self, context: str, target: str) -> dict[str, Any]:
        return self._post("/v1/score_logprob", {"context": context, "target": target})

    def register_steering(self, steering_id: str, vector: Sequence[float], *, layer_idx: int = 18) -> dict[str, Any]:
        return self._post("/v1/register_steering", {"steering_id": steering_id, "vector": [float(x) for x in vector], "layer_idx": int(layer_idx)})

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 110,
        temperature: float = 0.25,
        top_p: float = 0.92,
        repetition_penalty: float = 1.06,
        seed: int | None = None,
        stop: Sequence[str] = ("<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："),
        is_natural: bool = False,
        steering_id: str = "",
        steering_alpha: float = 0.0,
        disable_lora: bool = False,
        request_tag: str = "",
    ) -> dict[str, Any]:
        client_sha = sha256_text(prompt)
        payload: dict[str, Any] = {
            "model": self.model_requested,
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
            "stop": list(stop),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        extra_h: dict[str, str] = {}
        if is_natural:
            extra_h["X-ZeroBot-Priority"] = "natural"
        if steering_id and abs(float(steering_alpha)) > 1e-8:
            extra_h["X-ZeroBot-Steering-Id"] = steering_id
            extra_h["X-ZeroBot-Steering-Alpha"] = f"{float(steering_alpha):.6f}"
        if disable_lora:
            extra_h["X-ZeroBot-Disable-Lora"] = "1"
        if seed is not None:
            extra_h["X-ZeroBot-Seed"] = str(int(seed))
        sent_utc = utc_now()
        t0 = time.time()
        try:
            body = self._post("/v1/completions", payload, extra_headers=extra_h)
            elapsed = round(time.time() - t0, 4)
            ch0 = (body.get("choices") or [{}])[0]
            raw_text = str(ch0.get("text") or "")
            t4_audit = dict(body.get("t4_server_audit") or {})
            t4_sha = str(t4_audit.get("prompt_sha256_received") or "")
            return {
                "ok": True,
                "request_tag": request_tag,
                "sent_utc": sent_utc,
                "elapsed_sec": elapsed,
                "client_prompt_exact": prompt,
                "client_prompt_sha256": client_sha,
                "t4_prompt_sha256_received": t4_sha,
                "t4_exact_input_verified": bool(t4_sha and t4_sha == client_sha),
                "raw_model_output_exact": raw_text,
                "model_returned": str(body.get("model", "unknown")),
                "active_lora_returned": str(body.get("active_lora", "unknown")),
                "usage": dict(body.get("usage") or {}),
                "finish_reason": str(ch0.get("finish_reason", "")),
                "t4_server_audit": t4_audit,
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "request_tag": request_tag,
                "sent_utc": sent_utc,
                "elapsed_sec": round(time.time() - t0, 4),
                "client_prompt_exact": prompt,
                "client_prompt_sha256": client_sha,
                "t4_prompt_sha256_received": "",
                "t4_exact_input_verified": False,
                "raw_model_output_exact": "",
                "model_returned": "error",
                "active_lora_returned": "unknown",
                "usage": {},
                "finish_reason": "error",
                "t4_server_audit": {},
                "error": f"{type(exc).__name__}: {exc}",
            }


class Chat9BEngine:
    """Independent cached 01-ai/Yi-1.5-9B-Chat loader (NF4, no v18), with full local record."""

    def __init__(self, *, log_prefix: str = "[Wave15Chat]") -> None:
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.F = F
        self.log_prefix = log_prefix
        print(f"{log_prefix} Loading cached 01-ai/Yi-1.5-9B-Chat (NF4)...", flush=True)
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained("01-ai/Yi-1.5-9B-Chat", use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            "01-ai/Yi-1.5-9B-Chat",
            quantization_config=bnb,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.model_identity = {
            "requested": "01-ai/Yi-1.5-9B-Chat",
            "config_name_or_path": str(getattr(self.model.config, "_name_or_path", "")),
            "config_commit_hash": str(getattr(self.model.config, "_commit_hash", "") or ""),
            "adapter": "none",
            "quantization": "NF4 double_quant=True compute_dtype=float16 device_map={': 0}",
        }
        print(f"{log_prefix} Ready: {self.model_identity}", flush=True)

    def render(self, turns: list[tuple[str, str]], system_prompt: str = "") -> str:
        msgs: list[dict[str, str]] = []
        if system_prompt.strip():
            msgs.append({"role": "system", "content": system_prompt.strip()})
        for role, content in turns:
            msgs.append({"role": ("user" if role == "user" else "assistant"), "content": content})
        return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(
        self,
        turns: list[tuple[str, str]],
        *,
        system_prompt: str = "",
        seed: int,
        max_tokens: int = 128,
        temperature: float = 0.25,
        top_p: float = 0.92,
        repetition_penalty: float = 1.06,
    ) -> dict[str, Any]:
        torch = self.torch
        rendered = self.render(turns, system_prompt=system_prompt)
        enc = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.model.device)
        attn_mask = enc["attention_mask"].to(self.model.device)
        plen = int(input_ids.shape[1])
        t0 = time.time()
        started = utc_now()
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        with torch.inference_mode():
            out_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=int(max_tokens),
                do_sample=(temperature > 0.0),
                temperature=float(temperature) if temperature > 0.0 else None,
                top_p=float(top_p) if temperature > 0.0 else None,
                repetition_penalty=float(repetition_penalty),
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0, plen:]
        txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return {
            "utc_started": started,
            "utc_finished": utc_now(),
            "elapsed_sec": round(time.time() - t0, 4),
            "model_returned": "01-ai/Yi-1.5-9B-Chat",
            "model_identity": self.model_identity,
            "exact_prompt_fed": rendered,
            "prompt_sha256": sha256_text(rendered),
            "prompt_tokens": plen,
            "generated_tokens": int(gen_ids.shape[1]),
            "raw_output_exact": txt,
            "effective_generation": {
                "seed": int(seed),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "repetition_penalty": float(repetition_penalty),
                "max_tokens": int(max_tokens),
            },
        }

    def generate_user(self, user_content: str, **kwargs: Any) -> dict[str, Any]:
        return self.generate([("user", user_content)], **kwargs)

    def close(self) -> None:
        try:
            del self.model
        except Exception:
            pass
        try:
            del self.tokenizer
        except Exception:
            pass
        gc.collect()
        try:
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
        except Exception:
            pass
        print(f"{self.log_prefix} Freed Chat-9B VRAM cleanly.", flush=True)
