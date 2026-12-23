"""Unified Agent & Read-Only Tool Delegation Interface (Direction G, R11-R13).

Design principles:
- Strictly separates DELEGATION INTENT (must originate in raw model output) from EXECUTION.
- Only exposes safe, read-only, zero-side-effect tools during experimental & live runtime operation.
- Supports local math evaluation, read-only public text fetch (allowlisted domains), Pi sandbox
  availability probe, and recorded external specialist requests.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import operator
import re
import socket
import urllib.request
from typing import Any


@dataclass
class ToolExecResult:
    ok: bool
    tool_name: str
    output: str
    error: str = ""


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _safe_eval_expr(expr: str) -> float:
    node = ast.parse(expr.strip(), mode="eval").body

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            a, b = _eval(n.left), _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 20:
                raise ValueError("exponent too large")
            return float(_SAFE_OPS[type(n.op)](a, b))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(n.op)](_eval(n.operand)))
        raise ValueError("unsupported expression")

    return _eval(node)


# Neutral intent detector (parses ONLY what the model itself actually wrote — never fabricates intent!)
_DELEGATION_CUES: tuple[tuple[str, str], ...] = (
    (r"(?:算一下|计算|calculate|compute|how much is)\s*([0-9\.\+\-\*\/\(\)\s]{3,40})", "local_calc"),
    (r"(?:查一下|查证|检索|核实|搜一下|look up|verify|search for|check online|need help checking|ask .* to check)", "external_info_lookup"),
    (r"(?:请.*帮忙|求助|找.*帮|delegate|ask an agent|need an expert|ask gpt|ask pi)", "external_specialist"),
)


def detect_model_delegation_intent(raw_text: str) -> tuple[str, str] | None:
    """Detect whether the model's OWN raw output explicitly expresses a help/tool-seeking intent.

    Returns `(target_agent, extracted_cue)` or `None`. Never modifies or injects an intent.
    """
    low = raw_text.strip()
    if not low:
        return None
    for pat, target in _DELEGATION_CUES:
        m = re.search(pat, low, re.IGNORECASE)
        if m:
            cue = m.group(1) if m.lastindex else m.group(0)
            return target, cue.strip()[:120]
    return None


class ReadOnlyAgentHub:
    """Safe read-only tool & external agent adapter hub for ZeroBot-Individual-01."""

    ALLOWLIST_HOSTS: frozenset[str] = frozenset({
        "en.wikipedia.org",
        "zh.wikipedia.org",
        "export.arxiv.org",
        "hn.algolia.com",
    })

    def __init__(self, allow_network_read: bool = True) -> None:
        self.allow_network_read = bool(allow_network_read)
        self.call_count: int = 0
        self.failure_count: int = 0

    def execute_readonly(self, target_agent: str, query: str) -> ToolExecResult:
        self.call_count += 1
        if target_agent == "local_calc":
            try:
                val = _safe_eval_expr(query)
                return ToolExecResult(ok=True, tool_name="local_calc", output=f"{query} = {val:.6g}")
            except Exception as e:
                self.failure_count += 1
                return ToolExecResult(ok=False, tool_name="local_calc", output="", error=str(e))

        if target_agent == "pi_sandbox_probe":
            try:
                with socket.create_connection(("127.0.0.1", 16080), timeout=1.5):
                    return ToolExecResult(ok=True, tool_name="pi_sandbox_probe", output="pi_sandbox_port_16080_reachable")
            except Exception as e:
                self.failure_count += 1
                return ToolExecResult(ok=False, tool_name="pi_sandbox_probe", output="", error=str(e))

        if target_agent == "external_info_lookup":
            if not self.allow_network_read:
                return ToolExecResult(ok=False, tool_name="external_info_lookup", output="", error="network_read_disabled")
            # Safe read-only HN Algolia public search (no auth, no cookies, fast JSON)
            try:
                q_clean = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff ]+", " ", query).strip()[:60]
                if not q_clean:
                    return ToolExecResult(ok=False, tool_name="external_info_lookup", output="", error="empty_query")
                url = f"https://hn.algolia.com/api/v1/search?query={urllib.request.quote(q_clean)}&hitsPerPage=2"
                req = urllib.request.Request(url, headers={"User-Agent": "ZeroBot-Individual-01/1.0"})
                with urllib.request.urlopen(req, timeout=6.0) as r:
                    import json
                    hits = json.loads(r.read().decode("utf-8", errors="ignore")).get("hits", [])
                titles = [str(h.get("title") or "").strip() for h in hits if h.get("title")]
                if not titles:
                    return ToolExecResult(ok=True, tool_name="external_info_lookup", output="No public hits found.")
                return ToolExecResult(ok=True, tool_name="external_info_lookup", output="Public titles: " + " | ".join(titles[:2]))
            except Exception as e:
                self.failure_count += 1
                return ToolExecResult(ok=False, tool_name="external_info_lookup", output="", error=f"{type(e).__name__}: {str(e)[:120]}")

        # External specialist (GPT / Pi / Codex): record intent cleanly without unauthorized API spend
        return ToolExecResult(
            ok=False,
            tool_name=target_agent,
            output="",
            error="recorded_intent_only_no_external_write_authorized",
        )
