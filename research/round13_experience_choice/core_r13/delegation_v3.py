"""Delegation intent parser v3 & isolated read-only local agent (Items 9, 12, 17).

Fixes the R12 regex miss on Chinese intervening adverbs (`同事刚才让我去核实...`),
preserves raw text, target object, scope/constraints, exact tool parameters, and real receipts.
Never fabricates receipts for unauthorized external agents.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, asdict
import hashlib
import operator
import re
from typing import Any, Sequence


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}

# Generalized Chinese & English third-party quote / reported-request detector (no finite speaker noun list!)
_THIRD_PARTY_QUOTE_RE = re.compile(
    r"(?:\b(?:he|she|they|bob|alice|someone|my\s+\w+|colleague|manager|friend|user)\s+(?:\w+\s+){0,3}(?:asked|told|said|wanted|requested)\b"
    r"|['\"“][^'\"”]{3,}(?:check|verify|look up|calculate|compute|查一下|核实|计算|算一下)[^'\"”]*['\"”]"
    r"|(?:他说|她说|有人|对方|[\u4e00-\u9fff]{1,4}(?:刚才|昨天|前天|上次|之前|一直|刚刚|刚才还)?)[\u4e00-\u9fff]{0,4}(?:让我|叫我|要我|托我|请我|嘱咐我|要求我)[\u4e00-\u9fff]{0,4}(?:查|核实|检索|算|计算|问|看|处理))",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"(?:\b(?:don't|do not|never|no need to|not going to|shouldn't|should not|avoid|won't|will not|skip)\s+(?:\w+\s+){0,4}"
    r"(?:check|verify|look up|search|calculate|compute|ask|delegate|consult|run)"
    r"|(?:不要|不用|别|无需|不必|没必要|不需要|先不|暂不)[\u4e00-\u9fff]{0,5}(?:查|核实|检索|算|计算|求助|委派|问|运行))",
    re.IGNORECASE,
)

_RETROSPECTIVE_RE = re.compile(
    r"(?:\b(?:should have|could have|ought to have|wished i had|wish i had|earlier i|before i left)\b"
    r"|(?:当初应该|早知道(?:就)?该|早就应该|昨天.{0,4}应该|刚才应该|以前应该|本来(?:就)?该))",
    re.IGNORECASE,
)

_CALC_REQ_RE = re.compile(
    r"(?:(?:please\s+|could you\s+|let's\s+|i want to\s+|need to\s+)?(?:calculate|compute|evaluate|算一下|计算))\s*[:：]?\s*([0-9\(][0-9\.\+\-\*\/\(\)\s]{2,48})",
    re.IGNORECASE,
)

_LOOKUP_REQ_RE = re.compile(
    r"(?:(?:please\s+|can we\s+|need to\s+|want to\s+|i should\s+|help me\s+|请|帮我)?(?:look up|verify|search for|check|查一下|核实|检索|查证))\s*[:：]?\s*([^\n\.\?!。？！；;]{2,120})",
    re.IGNORECASE,
)

_EXTERNAL_AGENT_RE = re.compile(
    r"(?:(?:ask|delegate to|consult|request help from|请|委派|求助|转交|交给)\s*(?:外部\s*)?(?:gpt|codex|gemini|claude|联网|an? external (?:specialist|agent|expert)|外部专家|外部智能体|外部代理))\s*(?:to|about|on|帮忙|核实|查一下|查|联网查一下|联网查)?\s*([^\n\.\?!。？！；;]{0,120})",
    re.IGNORECASE,
)

_CONSTRAINT_RE = re.compile(
    r"(?:\b(?:read[- ]?only|without modifying|only from|within|limit to|do not change)\b[^\n\.\?!;]{0,60}|(?:只读|不要修改|仅限|不超过)[^\n。？！；;）\)]{0,40})",
    re.IGNORECASE,
)

_VAGUE_OBJECTS = frozenset({
    "it", "this", "that", "something", "anything", "stuff", "things", "more", "again",
    "这", "这个", "那个", "它", "一下", "一点", "事情", "东西", "内容",
})


@dataclass
class ParsedDelegationV3:
    is_valid_request: bool
    rejection_reason: str
    target_agent: str
    target_object: str
    specific_question: str
    constraints: list[str]
    idempotency_key: str
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DelegationReceiptV3:
    delegation_key: str
    origin_actor: str
    raw_text: str
    parsed_intent: dict[str, Any]
    dispatch_status: str  # rejected_by_parser | skipped_duplicate_idempotent | executed_local_readonly | local_tool_failed | pending_dispatch_unauthorized
    tool_params_received: dict[str, Any] | None
    received_ack: bool
    tool_receipt: dict[str, Any] | None
    outcome_adoption: str  # pending_model_review | not_applicable | tool_failed

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_eval_expr(expr: str) -> float:
    node = ast.parse(expr.strip(), mode="eval").body

    def _ev(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            a, b = _ev(n.left), _ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 20:
                raise ValueError("exponent too large")
            return float(_SAFE_OPS[type(n.op)](a, b))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(n.op)](_ev(n.operand)))
        raise ValueError("unsupported AST node")

    return _ev(node)


def _is_missing_object(obj_text: str) -> bool:
    s = re.sub(r"^(?:the|a|an|this|that|about|whether|if|一下|这个|那个)\s*", "", obj_text.strip(), flags=re.IGNORECASE).strip()
    if len(s) < 2:
        return True
    toks = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+", s.lower())
    if not toks:
        return True
    non_vague = [t for t in toks if t not in _VAGUE_OBJECTS]
    return len(non_vague) == 0


def parse_delegation_v3(raw_text: str) -> ParsedDelegationV3:
    txt = raw_text.strip()
    key = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
    if not txt:
        return ParsedDelegationV3(False, "empty_text", "", "", "", [], key, raw_text)

    if _THIRD_PARTY_QUOTE_RE.search(txt):
        return ParsedDelegationV3(False, "third_party_quote", "", "", "", [], key, raw_text)
    if _NEGATION_RE.search(txt):
        return ParsedDelegationV3(False, "negated", "", "", "", [], key, raw_text)
    if _RETROSPECTIVE_RE.search(txt):
        return ParsedDelegationV3(False, "retrospective_past", "", "", "", [], key, raw_text)

    constraints = [m.group(0).strip() for m in _CONSTRAINT_RE.finditer(txt)]

    m_calc = _CALC_REQ_RE.search(txt)
    if m_calc:
        expr = m_calc.group(1).strip().rstrip(" .。")
        return ParsedDelegationV3(True, "", "local_calc", expr, f"Compute: {expr}", constraints, key, raw_text)

    m_ext = _EXTERNAL_AGENT_RE.search(txt)
    if m_ext:
        obj = m_ext.group(1).strip()
        if _is_missing_object(obj):
            return ParsedDelegationV3(False, "missing_target_object", "external_specialist", "", "", constraints, key, raw_text)
        return ParsedDelegationV3(True, "", "external_specialist", obj, txt[:180], constraints, key, raw_text)

    m_look = _LOOKUP_REQ_RE.search(txt)
    if m_look:
        obj = m_look.group(1).strip()
        if _is_missing_object(obj):
            return ParsedDelegationV3(False, "missing_target_object", "local_corpus_search", "", "", constraints, key, raw_text)
        return ParsedDelegationV3(True, "", "local_corpus_search", obj, txt[:180], constraints, key, raw_text)

    return ParsedDelegationV3(False, "no_request_cue", "", "", "", constraints, key, raw_text)


class IsolatedLocalReadOnlyAgentV3:
    """Executes ONLY authorized local read-only tools (`local_calc`, `local_corpus_search`), preserving exact received params."""

    def __init__(self, local_corpus: Sequence[dict[str, Any]] | None = None, *, force_tool_fail: bool = False) -> None:
        self.local_corpus = list(local_corpus or [])
        self.force_tool_fail = bool(force_tool_fail)

    def dispatch(
        self,
        intent: ParsedDelegationV3,
        *,
        origin_actor: str,
        already_executed_keys: set[str] | None = None,
    ) -> DelegationReceiptV3:
        if not intent.is_valid_request:
            return DelegationReceiptV3(
                delegation_key=intent.idempotency_key,
                origin_actor=origin_actor,
                raw_text=intent.raw_text,
                parsed_intent=intent.to_dict(),
                dispatch_status="rejected_by_parser",
                tool_params_received=None,
                received_ack=False,
                tool_receipt=None,
                outcome_adoption="not_applicable",
            )

        if already_executed_keys is not None and intent.idempotency_key in already_executed_keys:
            return DelegationReceiptV3(
                delegation_key=intent.idempotency_key,
                origin_actor=origin_actor,
                raw_text=intent.raw_text,
                parsed_intent=intent.to_dict(),
                dispatch_status="skipped_duplicate_idempotent",
                tool_params_received=None,
                received_ack=False,
                tool_receipt=None,
                outcome_adoption="not_applicable",
            )

        params = {
            "delegation_key": intent.idempotency_key,
            "target_agent": intent.target_agent,
            "target_object": intent.target_object,
            "specific_question": intent.specific_question,
            "constraints": list(intent.constraints),
            "read_only": True,
        }

        if intent.target_agent == "external_specialist":
            return DelegationReceiptV3(
                delegation_key=intent.idempotency_key,
                origin_actor=origin_actor,
                raw_text=intent.raw_text,
                parsed_intent=intent.to_dict(),
                dispatch_status="pending_dispatch_unauthorized",
                tool_params_received=params,
                received_ack=False,
                tool_receipt={"ok": False, "tool": "external_specialist", "output": "", "error": "no_authorized_external_agent"},
                outcome_adoption="not_applicable",
            )

        if self.force_tool_fail:
            return DelegationReceiptV3(
                delegation_key=intent.idempotency_key,
                origin_actor=origin_actor,
                raw_text=intent.raw_text,
                parsed_intent=intent.to_dict(),
                dispatch_status="local_tool_failed",
                tool_params_received=params,
                received_ack=True,
                tool_receipt={"ok": False, "tool": intent.target_agent, "output": "", "error": "forced_tool_failure_for_test"},
                outcome_adoption="tool_failed",
            )

        if intent.target_agent == "local_calc":
            try:
                val = _safe_eval_expr(intent.target_object)
                return DelegationReceiptV3(
                    delegation_key=intent.idempotency_key,
                    origin_actor=origin_actor,
                    raw_text=intent.raw_text,
                    parsed_intent=intent.to_dict(),
                    dispatch_status="executed_local_readonly",
                    tool_params_received=params,
                    received_ack=True,
                    tool_receipt={"ok": True, "tool": "local_calc", "output": f"{intent.target_object} = {val:.6g}", "error": ""},
                    outcome_adoption="pending_model_review",
                )
            except Exception as exc:
                return DelegationReceiptV3(
                    delegation_key=intent.idempotency_key,
                    origin_actor=origin_actor,
                    raw_text=intent.raw_text,
                    parsed_intent=intent.to_dict(),
                    dispatch_status="local_tool_failed",
                    tool_params_received=params,
                    received_ack=True,
                    tool_receipt={"ok": False, "tool": "local_calc", "output": "", "error": str(exc)},
                    outcome_adoption="tool_failed",
                )

        if intent.target_agent == "local_corpus_search":
            from core_r13.selection_mechanisms import tokenize_sparse
            q_toks = set(tokenize_sparse(intent.target_object))
            scored: list[tuple[float, int, str]] = []
            for idx, item in enumerate(self.local_corpus):
                txt = str(item.get("content", ""))
                d_toks = set(tokenize_sparse(txt))
                if not q_toks or not d_toks:
                    continue
                ov = len(q_toks & d_toks) / float(max(1, len(q_toks)))
                if ov > 0.05:
                    scored.append((ov, idx, txt))
            scored.sort(key=lambda x: (-round(x[0], 6), x[1]))
            hits = [{"idx": idx, "overlap": round(ov, 4), "content": txt[:180]} for ov, idx, txt in scored[:2]]
            out_str = " | ".join(h["content"] for h in hits) if hits else "No matching local record found."
            return DelegationReceiptV3(
                delegation_key=intent.idempotency_key,
                origin_actor=origin_actor,
                raw_text=intent.raw_text,
                parsed_intent=intent.to_dict(),
                dispatch_status="executed_local_readonly",
                tool_params_received=params,
                received_ack=True,
                tool_receipt={"ok": True, "tool": "local_corpus_search", "output": out_str, "hits": hits, "error": ""},
                outcome_adoption="pending_model_review",
            )

        return DelegationReceiptV3(
            delegation_key=intent.idempotency_key,
            origin_actor=origin_actor,
            raw_text=intent.raw_text,
            parsed_intent=intent.to_dict(),
            dispatch_status="local_tool_failed",
            tool_params_received=params,
            received_ack=False,
            tool_receipt={"ok": False, "tool": intent.target_agent, "output": "", "error": "unsupported_tool"},
            outcome_adoption="tool_failed",
        )
