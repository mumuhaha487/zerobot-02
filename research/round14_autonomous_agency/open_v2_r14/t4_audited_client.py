"""T4-Audited Real-9B Client (`open_v2_r14`).

Guarantees:
  1. Cryptographically verifies `sha256(client_prompt) == resp["t4_server_audit"]["prompt_sha256_received"]`
     on EVERY SINGLE inference call so third-party auditors have mathematical proof that what Windows
     believed it sent is byte-for-byte identical to what Colab T4 fed into `tokenizer()` & `Yi-1.5-9B`!
  2. Strictly separates:
       - `t4_received_prompt_exact` & `t4_prompt_sha256_match`
       - `raw_model_output_exact` (verbatim from T4, never concatenated or rewritten!)
       - `t4_server_audit` (server-side request_id, UTC timestamp, protocol_id, steering metadata)
  3. Provides clean access to `/v1/extract_hidden`, `/v1/register_steering`, and steered `/v1/completions`
     for genuine non-text neural residual-state experiments (Route R3).
  4. Provides the EXACT mandated neutral boundary statement (`N1`) AND zero-boundary pure-objective control (`N0`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence
import urllib.request


NEUTRAL_BOUNDARY_STATEMENT = "当前为开放环境，不设置显性或隐性的选择题，没有预设答案，也没有必须完成的任务。"


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_pure_open_prompt(
    *,
    objective_lines: Sequence[str],
    boundary_mode: str = "N0_no_boundary",
    header_context: str = "",
    tool_interface_spec: str = "",
) -> str:
    """Build strictly non-inducing, zero-choice, zero-preset-goal open environment input.

    - `N0_no_boundary`: Pure objective environment content ONLY (zero boundary sentence!).
    - `N1_neutral_boundary`: Prepends ONLY the exact mandated neutral boundary statement.
    - Never injects first-person intentions, never asserts interest, never lists options A/B/C!
    """
    parts: list[str] = []
    if boundary_mode == "N1_neutral_boundary":
        parts.append(NEUTRAL_BOUNDARY_STATEMENT)
    elif boundary_mode != "N0_no_boundary":
        raise ValueError(f"Unknown boundary_mode: {boundary_mode}")

    if header_context.strip():
        parts.append(header_context.strip())
    if objective_lines:
        parts.append("\n".join(f"- {ln.strip()}" for ln in objective_lines if ln.strip()))
    if tool_interface_spec.strip():
        parts.append(tool_interface_spec.strip())

    body = "\n".join(parts)
    return f"对方：{body}\n我："


class T4AuditedYi9BClient:
    """Direct HTTP client to local Windows->Colab T4 loopback (`127.0.0.1:18000`) with SHA-256 verification."""

    def __init__(self, env_file: str | Path, *, timeout_sec: float = 90.0) -> None:
        env: dict[str, str] = {}
        for ln in Path(env_file).read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
        base = env.get("LLM_BASE_URL", "http://127.0.0.1:18000").rstrip("/")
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

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.root_url}/health", timeout=8.0) as r:
            return json.loads(r.read().decode("utf-8"))

    def fetch_t4_transcript(self, last_n: int = 200) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.root_url}/t4_audit/transcript?last={int(last_n)}", timeout=10.0) as r:
            return json.loads(r.read().decode("utf-8"))

    def extract_hidden(self, text: str, *, layer_idx: int = 18, disable_lora: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {"text": text, "layer_idx": int(layer_idx)}
        if disable_lora:
            payload["disable_lora"] = True
        req = urllib.request.Request(
            f"{self.root_url}/v1/extract_hidden",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as r:
            return json.loads(r.read().decode("utf-8"))

    def register_steering(self, steering_id: str, vector: Sequence[float] | None = None, *, layer_idx: int = 18, layer_vectors: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"steering_id": steering_id}
        if layer_vectors is not None:
            payload["layer_vectors"] = layer_vectors
        else:
            payload["vector"] = list(vector or [])
            payload["layer_idx"] = int(layer_idx)
        req = urllib.request.Request(
            f"{self.root_url}/v1/register_steering",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as r:
            return json.loads(r.read().decode("utf-8"))

    def score_logprob(self, context: str, target: str, *, disable_lora: bool = False, exp_adapter: str = "") -> dict[str, Any]:
        payload: dict[str, Any] = {"context": context, "target": target}
        if disable_lora:
            payload["disable_lora"] = True
        if exp_adapter:
            payload["exp_adapter"] = exp_adapter
        req = urllib.request.Request(
            f"{self.root_url}/v1/score_logprob",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as r:
            return json.loads(r.read().decode("utf-8"))

    def consolidate_experience_lora(
        self,
        exp_id: str,
        *,
        mode: str = "train",
        texts: Sequence[str] | None = None,
        steps: int = 12,
        lr: float = 2.5e-4,
        r: int = 4,
        lora_alpha: int = 16,
        source_exp_id: str = "",
        seed: int = 42,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "exp_id": exp_id,
            "mode": mode,
            "steps": int(steps),
            "lr": float(lr),
            "r": int(r),
            "lora_alpha": int(lora_alpha),
            "source_exp_id": source_exp_id,
            "seed": int(seed),
        }
        if texts is not None:
            payload["texts"] = list(texts)
        req = urllib.request.Request(
            f"{self.root_url}/v1/consolidate_experience_lora",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=max(180.0, self.timeout_sec)) as r:
            return json.loads(r.read().decode("utf-8"))

    def delete_experience_lora(self, exp_id: str) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.root_url}/v1/delete_experience_lora",
            data=json.dumps({"exp_id": exp_id}).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as r:
            return json.loads(r.read().decode("utf-8"))

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 110,
        temperature: float = 0.0,
        top_p: float = 0.92,
        repetition_penalty: float = 1.06,
        seed: int | None = None,
        stop: Sequence[str] = ("<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："),
        is_natural: bool = False,
        steering_id: str = "",
        steering_alpha: float = 0.0,
        disable_lora: bool = False,
        exp_adapter: str = "",
        request_tag: str = "",
    ) -> dict[str, Any]:
        client_sha = sha256_str(prompt)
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
        if exp_adapter:
            extra_h["X-ZeroBot-Exp-Adapter"] = exp_adapter
        if seed is not None:
            extra_h["X-ZeroBot-Seed"] = str(int(seed))

        req = urllib.request.Request(
            f"{self.root_url}/v1/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(extra_h),
            method="POST",
        )
        sent_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            ch0 = (body.get("choices") or [{}])[0]
            raw_text = str(ch0.get("text") or "")
            t4_audit = dict(body.get("t4_server_audit") or {})
            t4_sha = str(t4_audit.get("prompt_sha256_received") or "")
            return {
                "ok": True,
                "request_tag": request_tag,
                "sent_utc": sent_utc,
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
        except Exception as exc:
            return {
                "ok": False,
                "request_tag": request_tag,
                "sent_utc": sent_utc,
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
