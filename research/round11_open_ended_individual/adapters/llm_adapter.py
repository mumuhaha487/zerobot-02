"""Real LLM Inference Adapters with honest offline degradation & token/latency metering.

Supports:
1. Yi9BCompletionsAdapter: Calls the project's live self-hosted 01-ai/Yi-1.5-9B endpoint
   (`POST /v1/completions`, NF4 4-bit, read-only inference — NEVER modifies or reloads LoRAs!).
2. NullOfflineAdapter: Honest offline mode — NEVER fabricates synthetic model responses!
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
import urllib.error
import urllib.request
from typing import Any


@dataclass
class LLMCallResult:
    ok: bool
    text: str
    model_id: str
    active_lora: str
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float
    error: str = ""
    raw_finish_reason: str = ""


class BaseLLMAdapter:
    model_name: str = "unknown"

    def is_online(self) -> bool:
        return False

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.92,
        stop: list[str] | None = None,
    ) -> LLMCallResult:
        raise NotImplementedError


class NullOfflineAdapter(BaseLLMAdapter):
    """Strictly honest offline adapter — refuses to fake outputs when no model is available."""

    model_name = "offline_none"

    def is_online(self) -> bool:
        return False

    def complete(self, prompt: str, *, max_tokens: int = 96, temperature: float = 0.0, top_p: float = 0.92, stop: list[str] | None = None) -> LLMCallResult:
        return LLMCallResult(
            ok=False,
            text="",
            model_id="offline_none",
            active_lora="",
            prompt_tokens=0,
            completion_tokens=0,
            latency_sec=0.0,
            error="model_offline",
        )


class Yi9BCompletionsAdapter(BaseLLMAdapter):
    """Read-only HTTP client for live self-hosted 01-ai/Yi-1.5-9B (`/v1/completions`).

    Includes polite rate-limiting, automatic circuit-breaker cooldown on outage, and zero mutation
    of upstream server state. Credentials are read strictly from in-memory configuration and never logged.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model_id: str = "01-ai/Yi-1.5-9B",
        timeout_sec: float = 28.0,
        min_interval_sec: float = 1.2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model_name = model_id
        self.timeout_sec = float(timeout_sec)
        self.min_interval_sec = float(min_interval_sec)
        self._last_call_ts: float = 0.0
        self._online: bool = True
        self._consecutive_failures: int = 0
        self._cooldown_until: float = 0.0
        self.active_lora: str = "unknown"
        self.total_calls: int = 0
        self.total_failures: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0

    def is_online(self) -> bool:
        if time.time() < self._cooldown_until:
            return False
        return self._online

    def force_offline_for_test(self, offline: bool) -> None:
        """Engineering fault-injection hook (tests outage degradation & recovery)."""
        self._online = not offline
        self._cooldown_until = (time.time() + 3600.0) if offline else 0.0

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.92,
        stop: list[str] | None = None,
    ) -> LLMCallResult:
        now = time.time()
        if now < self._cooldown_until:
            return LLMCallResult(
                ok=False, text="", model_id=self.model_name, active_lora=self.active_lora,
                prompt_tokens=0, completion_tokens=0, latency_sec=0.0, error="circuit_breaker_open",
            )

        wait = self.min_interval_sec - (now - self._last_call_ts)
        if wait > 0:
            time.sleep(wait)

        url = self.base_url + "/completions"
        payload: dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repetition_penalty": 1.05,
        }
        if stop:
            payload["stop"] = list(stop)

        headers = {
            "Content-Type": "application/json",
            "User-Agent": "ZeroBot-Individual-01/1.0",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        self._last_call_ts = time.time()
        self.total_calls += 1
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            elapsed = round(time.perf_counter() - t0, 3)
            data = json.loads(raw)
            choice = (data.get("choices") or [{}])[0]
            txt = str(choice.get("text", "")).strip()
            usage = data.get("usage") or {}
            pt = int(usage.get("prompt_tokens", 0))
            ct = int(usage.get("completion_tokens", 0))
            lora = str(data.get("active_lora", self.active_lora))
            self.active_lora = lora
            self._online = True
            self._consecutive_failures = 0
            self.total_prompt_tokens += pt
            self.total_completion_tokens += ct
            return LLMCallResult(
                ok=True,
                text=txt,
                model_id=str(data.get("model", self.model_name)),
                active_lora=lora,
                prompt_tokens=pt,
                completion_tokens=ct,
                latency_sec=elapsed,
                raw_finish_reason=str(choice.get("finish_reason", "")),
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 3)
            self._consecutive_failures += 1
            self.total_failures += 1
            if self._consecutive_failures >= 2:
                self._online = False
                self._cooldown_until = time.time() + min(120.0, 15.0 * self._consecutive_failures)
            return LLMCallResult(
                ok=False,
                text="",
                model_id=self.model_name,
                active_lora=self.active_lora,
                prompt_tokens=0,
                completion_tokens=0,
                latency_sec=elapsed,
                error=f"{type(exc).__name__}: {str(exc)[:160]}",
            )

    def probe_recovery(self) -> bool:
        """Attempt lightweight single-token health recovery when circuit breaker expires."""
        self._cooldown_until = 0.0
        res = self.complete("Ping.", max_tokens=2, temperature=0.0)
        return res.ok

    def stats(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "active_lora": self.active_lora,
            "online": self.is_online(),
            "total_calls": self.total_calls,
            "total_failures": self.total_failures,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "consecutive_failures": self._consecutive_failures,
        }
