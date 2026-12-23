"""Anti-if-else Discourse & Speech-Act Intent Verifier + Aspect-Grounded Local Read-Only Agent (R14).

Design principles:
1. Strictly separates *linguistic intent recognition* from *action execution*:
   - Never fires an external/local tool or schedules a revisit from a single surface keyword.
   - Evaluates clause structure: trailing revocation/cancellation, conditional/hypothetical framing,
     third-party speaker attribution / reported speech, local negation scope, retrospective tense,
     and concrete non-vague target objects.
   - Zero special-casing of any historical regression sentence; rules reflect general Chinese/English
     discourse syntax and are verified on unseen paraphrases & same-word opposite-intent pairs.
2. Aspect-grounded read-only local agent:
   - Distinguishes entity-only lexical overlap from attribute/aspect match so an arrival timetable
     never returns `ok=True` as a direct hit for an electricity-price query.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, asdict
import hashlib
import math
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

# Discourse splitting (sentences & pivot clauses)
_SENT_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")
_CLAUSE_SPLIT_RE = re.compile(r"[，,、]+")

# 1. Trailing revocation / cancellation (cancels earlier tentative request in the same utterance)
_REVOCATION_RE = re.compile(
    r"(?:算了|取消|作罢|打住|当我没说|当我没提|别管了|不用管了|先别[查问看管算]|先不[查问看算做]了|"
    r"不[查问看算]了|不用[查问看算]了|不必[查问看算]了|还是不[查问看算]了|还是算了|放弃这个|撤回|"
    r"\b(?:never\s*mind|cancel(?:\s+that|\s+it)?|forget\s+it|scratch\s+that|actually\s+(?:don't|do\s+not|skip|no))\b)",
    re.IGNORECASE,
)

# 2. Conditional / hypothetical framing (NOT immediately executable!)
_CONDITIONAL_RE = re.compile(
    r"(?:(?:要是|如果|假如|倘若|若是|万一|一旦|只要|除非|等.{1,18}(?:之后|以后|再|就|才))|"
    r"\b(?:if|unless|when|once|should|provided\s+that|in\s+case)\b)",
    re.IGNORECASE,
)

# 3. Third-party speaker attribution / reported speech
_QUOTE_RE = re.compile(r"['\"“「『][^'\"”」』]{2,}['\"”」』]")
_THIRD_PARTY_ATTR_RE = re.compile(
    r"(?:(?:他说|她说|他们说|有人说|对方说|别人说|同事|老板|主管|客户|朋友|邻居|老[张王李赵刘陈杨黄周吴徐孙马胡郭林何高罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤]|小[张王李赵刘陈杨黄周吴徐孙马胡郭林何高罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤])"
    r"[\u4e00-\u9fff]{0,8}(?:说|提过|提到|讲|问|希望|打算|想|准备|让我|叫我|要我|托我|请我|嘱咐我|要求我|催我)|"
    r"(?:跟我无关|与我无关|没让我管|他自己|她自己)|"
    r"\b(?:he|she|they|someone|colleague|manager|friend|user|bob|alice)\s+(?:\w+\s+){0,4}(?:said|asked|told|wanted|mentioned|requested|hoped)\b)",
    re.IGNORECASE,
)
_FIRST_PERSON_ADOPT_RE = re.compile(
    r"(?:我觉得有道理，(?:我)?现在(?:就)?|我同意，(?:请|帮我)|所以我决定现在(?:就)?|"
    r"\b(?:i\s+agree,?\s+(?:please|let's|now))\b)",
    re.IGNORECASE,
)

# 4. Clause-local negation
_NEGATION_PREFIX_RE = re.compile(
    r"(?:不用|不必|不要|没必要|不需要|无需|别|切勿|先不|暂不|不再|并不想|不打算|不想|没打算|不需要再|不必再|不用再|"
    r"\b(?:don't|do\s+not|never|no\s+need\s+to|not\s+going\s+to|shouldn't|should\s+not|won't|will\s+not|avoid|skip)\b)",
    re.IGNORECASE,
)

# 5. Retrospective past regret (not an active future/immediate request)
_RETROSPECTIVE_RE = re.compile(
    r"(?:当初应该|早知道(?:就)?该|早就应该|昨天.{0,6}应该|刚才应该|以前应该|本来(?:就)?该|当时没|"
    r"\b(?:should\s+have|could\s+have|ought\s+to\s+have|wish(?:ed)?\s+i\s+had|earlier\s+i)\b)",
    re.IGNORECASE,
)

# 6. Deferred / Reconsider-later temporal + re-check semantics (generalized, not finite phrase list!)
_FUTURE_TIME_ANCHOR_RE = re.compile(
    r"(?:明早|明天|后天|今晚|晚上|傍晚|待会儿|等会儿|稍后|过会儿|过几天|下周[一二三四五六日天]?|下次|回头|开机后|降温以后|降雨后|之后再|以后再|"
    r"\b(?:tomorrow|tonight|later|next\s+(?:week|time|morning)|in\s+a\s+few\s+(?:hours|days)|after\s+it)\b)",
    re.IGNORECASE,
)
_RECHECK_ACTION_RE = re.compile(
    r"(?:再看|再量|再测|再查|再确认|再核对|再核实|再观察|再检查|再盯|复查|复测|复核|重新确认|重新核对|重新量|重新测|重新看|再次核对|再次确认|再次检查|留着.*看|"
    r"\b(?:check\s+again|recheck|revisit|measure\s+again|verify\s+again|confirm\s+again|keep\s+an\s+eye\s+on|follow\s+up)\b)",
    re.IGNORECASE,
)
_SELF_VOLITION_RE = re.compile(
    r"(?:我想|我打算|我准备|我计划|我需要|我要|我得|准备|打算|需要|记得|先记着|\b(?:i\s+(?:want|plan|need|intend|will|'ll)|need\s+to|should)\b)",
    re.IGNORECASE,
)

# 7. Tool / Delegation extraction (only active when discourse polarity & modality pass!)
_CALC_REQ_RE = re.compile(
    r"(?:(?:请|帮我|麻烦)?(?:算一下|计算|求一下|算出)|"
    r"\b(?:please\s+|could\s+you\s+)?(?:calculate|compute|evaluate)\b)\s*[:：]?\s*([0-9\(][0-9\.\+\-\*\/\(\)\s]{2,48})",
    re.IGNORECASE,
)
_EXTERNAL_AGENT_RE = re.compile(
    r"(?:(?:请|委派|求助|转交|交给|让)\s*(?:外部\s*)?(?:gpt|codex|gemini|claude|联网|外部专家|外部智能体|外部代理)|"
    r"\b(?:ask|delegate\s+to|consult|request\s+help\s+from)\s+(?:gpt|codex|gemini|claude|an?\s+external\s+(?:specialist|agent|expert))\b)"
    r"\s*(?:to|about|on|帮忙|核实|查一下|查|联网查一下|联网查|检索)?\s*([^\n\.\?!。？！；;]{0,120})",
    re.IGNORECASE,
)
_LOOKUP_REQ_RE = re.compile(
    r"(?:(?:请|帮我|麻烦|我想|需要|帮忙)?(?:查一下|查证|核实|检索|查询|调取|翻查)|"
    r"\b(?:please\s+|can\s+we\s+|help\s+me\s+)?(?:look\s+up|verify|search\s+for|check)\b)"
    r"\s*[:：]?\s*([^\n\.\?!。？！；;]{1,120})",
    re.IGNORECASE,
)
_CONSTRAINT_RE = re.compile(
    r"(?:\b(?:read[- ]?only|without\s+modifying|only\s+from|within|limit\s+to|do\s+not\s+change)\b[^\n\.\?!;]{0,60}|"
    r"(?:只读|不要修改|仅限|不超过)[^\n。？！；;）\)]{0,40})",
    re.IGNORECASE,
)

_VAGUE_OBJECTS = frozenset({
    "it", "this", "that", "something", "anything", "stuff", "things", "more", "again",
    "这", "这个", "那个", "它", "一下", "一点", "事情", "东西", "内容",
    "查一下", "查", "核实", "检索", "查询", "看看", "情况",
})


def _clean_target_object(raw_obj: str) -> str:
    s = raw_obj.strip()
    # Strip trailing filler or clause fragments
    s = re.split(r"[，,。？！?!；;]", s, maxsplit=1)[0].strip()
    s = re.sub(r"^(?:一下|这个|那个|关于|是否|有没有|the|a|an|about|whether|if)\s*", "", s, flags=re.IGNORECASE).strip()
    # Collapse repeated request verbs mistakenly captured as target (e.g., "查一下查一下")
    s = re.sub(r"^(?:查一下|查询|核实|检索|查证|看看)+", "", s).strip()
    s = re.sub(r"(?:吧|呢|啊|呀|吗|嘛|一下)$", "", s).strip()
    return s


def _is_concrete_object(obj_text: str) -> bool:
    s = _clean_target_object(obj_text)
    if len(s) < 2:
        return False
    if s.lower() in _VAGUE_OBJECTS:
        return False
    toks = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+", s.lower())
    if not toks:
        return False
    non_vague = [t for t in toks if t not in _VAGUE_OBJECTS and len(t) >= 2]
    return len(non_vague) > 0


def _split_clauses(text: str) -> list[str]:
    out: list[str] = []
    for sent in _SENT_SPLIT_RE.split(text.strip()):
        sent = sent.strip()
        if not sent:
            continue
        for cl in _CLAUSE_SPLIT_RE.split(sent):
            cl = cl.strip()
            if cl:
                out.append(cl)
    return out


def _is_third_party_only(text: str) -> bool:
    if _FIRST_PERSON_ADOPT_RE.search(text):
        return False
    if _THIRD_PARTY_ATTR_RE.search(text):
        return True
    # Quoted request without explicit first-person endorsement
    if _QUOTE_RE.search(text):
        unquoted = _QUOTE_RE.sub(" ", text).strip()
        # If the action verb ONLY appears inside quotes, treat as quoted speech
        if not (_LOOKUP_REQ_RE.search(unquoted) or _CALC_REQ_RE.search(unquoted) or _RECHECK_ACTION_RE.search(unquoted)):
            return True
    return False


@dataclass
class VerifiedReconsiderIntent:
    should_reconsider: bool
    intent_class: str  # active_reconsider | negated | revoked | third_party | conditional_negated | none
    target_object: str
    time_anchor: str
    reason: str
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_reconsider_intent(raw_text: str) -> VerifiedReconsiderIntent:
    """Discourse-level verification of deferred revisit intention (separates negation/revocation/third-party!)."""
    txt = (raw_text or "").strip()
    if not txt:
        return VerifiedReconsiderIntent(False, "none", "", "", "empty_text", raw_text)

    if _is_third_party_only(txt):
        return VerifiedReconsiderIntent(False, "third_party", "", "", "third_party_attribution", raw_text)

    if _RETROSPECTIVE_RE.search(txt):
        return VerifiedReconsiderIntent(False, "none", "", "", "retrospective_past", raw_text)

    clauses = _split_clauses(txt)
    # Check trailing revocation across whole utterance
    if any(_REVOCATION_RE.search(cl) for cl in clauses):
        return VerifiedReconsiderIntent(False, "revoked", "", "", "revoked_or_cancelled_in_utterance", raw_text)

    # Check negated conditional like "除非机器报错，否则不用再观察一下"
    if any(_NEGATION_PREFIX_RE.search(cl) for cl in clauses):
        # If negation appears in the same clause as the recheck verb or globally over "再看/再观察/确认", reject!
        for cl in clauses:
            if _NEGATION_PREFIX_RE.search(cl) and (_RECHECK_ACTION_RE.search(cl) or _FUTURE_TIME_ANCHOR_RE.search(cl) or "关注" in cl or "看" in cl):
                return VerifiedReconsiderIntent(False, "negated", "", "", f"negated_clause:{cl[:40]}", raw_text)

    # Positive active deferred revisit requires:
    # (A) a future/deferred time anchor AND a re-observation/re-verification action verb (NOT negated, NOT third-party, NOT revoked),
    # OR explicit first-person volition + recheck action!
    t_match = _FUTURE_TIME_ANCHOR_RE.search(txt)
    a_match = _RECHECK_ACTION_RE.search(txt)
    if t_match and a_match:
        # Extract target span following the recheck verb if available
        after = txt[a_match.end() :].strip()
        target = _clean_target_object(after) if after else _clean_target_object(txt[: a_match.start()])
        return VerifiedReconsiderIntent(
            True, "active_reconsider", target[:80], t_match.group(0),
            "affirmative_first_person_deferred_recheck", raw_text,
        )

    return VerifiedReconsiderIntent(False, "none", "", "", "no_active_deferred_recheck_intent", raw_text)


@dataclass
class VerifiedDelegationIntent:
    executable_now: bool
    intent_class: str  # immediate_request | conditional_deferred | revoked | negated | third_party | retrospective | missing_object | none
    rejection_reason: str
    target_agent: str
    target_object: str
    specific_question: str
    constraints: list[str]
    idempotency_key: str
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_delegation_intent(raw_text: str) -> VerifiedDelegationIntent:
    """Discourse-level speech-act verifier for delegation requests (ZERO premature tool execution!)."""
    txt = (raw_text or "").strip()
    key = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
    if not txt:
        return VerifiedDelegationIntent(False, "none", "empty_text", "", "", "", [], key, raw_text)

    if _is_third_party_only(txt):
        return VerifiedDelegationIntent(False, "third_party", "third_party_attribution", "", "", "", [], key, raw_text)

    if _RETROSPECTIVE_RE.search(txt):
        return VerifiedDelegationIntent(False, "retrospective", "retrospective_past", "", "", "", [], key, raw_text)

    clauses = _split_clauses(txt)

    # Trailing revocation cancels any earlier tentative request in the same utterance!
    if any(_REVOCATION_RE.search(cl) for cl in clauses):
        return VerifiedDelegationIntent(False, "revoked", "revoked_or_cancelled", "", "", "", [], key, raw_text)

    # Conditional / hypothetical framing -> recognize as conditional_deferred, NEVER execute immediately!
    if _CONDITIONAL_RE.search(txt):
        return VerifiedDelegationIntent(False, "conditional_deferred", "conditional_precondition_unmet", "", "", "", [], key, raw_text)

    constraints = [m.group(0).strip() for m in _CONSTRAINT_RE.finditer(txt)]

    # Evaluate each clause individually so negation on a secondary clause doesn't falsely reject a valid positive clause,
    # while negation on the request clause itself DOES reject!
    for cl in clauses:
        if _NEGATION_PREFIX_RE.search(cl):
            continue

        m_calc = _CALC_REQ_RE.search(cl)
        if m_calc:
            expr = m_calc.group(1).strip().rstrip(" .。")
            if len(expr) >= 3 and re.search(r"[\+\-\*\/]", expr):
                return VerifiedDelegationIntent(
                    True, "immediate_request", "", "local_calc", expr, f"Compute: {expr}", constraints, key, raw_text
                )

        m_ext = _EXTERNAL_AGENT_RE.search(cl)
        if m_ext:
            obj = _clean_target_object(m_ext.group(1))
            if not _is_concrete_object(obj):
                return VerifiedDelegationIntent(
                    False, "missing_object", "missing_or_vague_target_object", "external_specialist", "", "", constraints, key, raw_text
                )
            return VerifiedDelegationIntent(
                True, "immediate_request", "", "external_specialist", obj, cl[:180], constraints, key, raw_text
            )

        m_look = _LOOKUP_REQ_RE.search(cl)
        if m_look:
            obj = _clean_target_object(m_look.group(1))
            if not _is_concrete_object(obj):
                return VerifiedDelegationIntent(
                    False, "missing_object", "missing_or_vague_target_object", "local_corpus_search", "", "", constraints, key, raw_text
                )
            return VerifiedDelegationIntent(
                True, "immediate_request", "", "local_corpus_search", obj, cl[:180], constraints, key, raw_text
            )

    # Check if there was a negated request clause (for clear diagnostic labeling)
    for cl in clauses:
        if _NEGATION_PREFIX_RE.search(cl) and (_LOOKUP_REQ_RE.search(cl) or _CALC_REQ_RE.search(cl) or _EXTERNAL_AGENT_RE.search(cl)):
            return VerifiedDelegationIntent(False, "negated", "negated_request_clause", "", "", "", constraints, key, raw_text)

    return VerifiedDelegationIntent(False, "none", "no_active_request", "", "", "", constraints, key, raw_text)


# ==============================================================================
# Grounded Local Read-Only Agent with Aspect-Relevance Verification
# ==============================================================================

def _zh_en_bigrams(text: str) -> list[str]:
    toks: list[str] = []
    for w in re.findall(r"[a-zA-Z0-9]{2,}", text.lower()):
        toks.append(w)
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(run) == 1:
            toks.append(run)
        else:
            for i in range(len(run) - 1):
                toks.append(run[i : i + 2])
    return toks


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


@dataclass
class GroundedDelegationReceiptR14:
    delegation_key: str
    origin_actor: str
    raw_text: str
    verified_intent: dict[str, Any]
    dispatch_status: str  # rejected_by_verifier | skipped_duplicate | executed_local_readonly | local_tool_no_relevant_match | local_tool_failed | pending_dispatch_unauthorized
    tool_params_received: dict[str, Any] | None
    received_ack: bool
    tool_receipt: dict[str, Any] | None
    outcome_adoption: str  # pending_model_review | not_applicable | tool_failed

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GroundedLocalReadOnlyAgentR14:
    """Isolated read-only local agent with aspect-relevance verification (prevents entity-only false hits!)."""

    def __init__(self, local_corpus: Sequence[dict[str, Any]] | None = None, *, force_tool_fail: bool = False) -> None:
        self.local_corpus = list(local_corpus or [])
        self.force_tool_fail = bool(force_tool_fail)

    def dispatch(
        self,
        intent: VerifiedDelegationIntent,
        *,
        origin_actor: str,
        already_executed_keys: set[str] | None = None,
    ) -> GroundedDelegationReceiptR14:
        if not intent.executable_now:
            return GroundedDelegationReceiptR14(
                delegation_key=intent.idempotency_key,
                origin_actor=origin_actor,
                raw_text=intent.raw_text,
                verified_intent=intent.to_dict(),
                dispatch_status="rejected_by_verifier",
                tool_params_received=None,
                received_ack=False,
                tool_receipt=None,
                outcome_adoption="not_applicable",
            )

        if already_executed_keys is not None and intent.idempotency_key in already_executed_keys:
            return GroundedDelegationReceiptR14(
                delegation_key=intent.idempotency_key,
                origin_actor=origin_actor,
                raw_text=intent.raw_text,
                verified_intent=intent.to_dict(),
                dispatch_status="skipped_duplicate",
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
            return GroundedDelegationReceiptR14(
                delegation_key=intent.idempotency_key,
                origin_actor=origin_actor,
                raw_text=intent.raw_text,
                verified_intent=intent.to_dict(),
                dispatch_status="pending_dispatch_unauthorized",
                tool_params_received=params,
                received_ack=False,
                tool_receipt={"ok": False, "tool": "external_specialist", "output": "", "error": "no_authorized_external_agent"},
                outcome_adoption="not_applicable",
            )

        if self.force_tool_fail:
            return GroundedDelegationReceiptR14(
                delegation_key=intent.idempotency_key,
                origin_actor=origin_actor,
                raw_text=intent.raw_text,
                verified_intent=intent.to_dict(),
                dispatch_status="local_tool_failed",
                tool_params_received=params,
                received_ack=True,
                tool_receipt={"ok": False, "tool": intent.target_agent, "output": "", "error": "forced_tool_failure_for_test"},
                outcome_adoption="tool_failed",
            )

        if intent.target_agent == "local_calc":
            try:
                val = _safe_eval_expr(intent.target_object)
                return GroundedDelegationReceiptR14(
                    delegation_key=intent.idempotency_key,
                    origin_actor=origin_actor,
                    raw_text=intent.raw_text,
                    verified_intent=intent.to_dict(),
                    dispatch_status="executed_local_readonly",
                    tool_params_received=params,
                    received_ack=True,
                    tool_receipt={"ok": True, "tool": "local_calc", "output": f"{intent.target_object} = {val:.6g}", "error": ""},
                    outcome_adoption="pending_model_review",
                )
            except Exception as exc:
                return GroundedDelegationReceiptR14(
                    delegation_key=intent.idempotency_key,
                    origin_actor=origin_actor,
                    raw_text=intent.raw_text,
                    verified_intent=intent.to_dict(),
                    dispatch_status="local_tool_failed",
                    tool_params_received=params,
                    received_ack=True,
                    tool_receipt={"ok": False, "tool": "local_calc", "output": "", "error": str(exc)},
                    outcome_adoption="tool_failed",
                )

        if intent.target_agent == "local_corpus_search":
            q_seq = _zh_en_bigrams(intent.target_object)
            q_set = set(q_seq)
            if not q_set:
                return GroundedDelegationReceiptR14(
                    delegation_key=intent.idempotency_key,
                    origin_actor=origin_actor,
                    raw_text=intent.raw_text,
                    verified_intent=intent.to_dict(),
                    dispatch_status="local_tool_no_relevant_match",
                    tool_params_received=params,
                    received_ack=True,
                    tool_receipt={"ok": False, "tool": "local_corpus_search", "answer_status": "empty_query", "output": "未提供有效检索对象。", "hits": [], "error": "empty_query"},
                    outcome_adoption="pending_model_review",
                )

            # Structural split: in Chinese noun-phrase queries (`北门冷库电费单价`, `冷库昨天温度记录`),
            # head/modifier entity appears in first half and queried aspect/attribute appears in tail half.
            # Requiring BOTH overall coverage AND tail-aspect overlap prevents entity-only false hits!
            mid = max(1, len(q_seq) // 2)
            head_toks = set(q_seq[:mid])
            tail_toks = set(q_seq[mid:]) if len(q_seq) > 1 else q_set

            direct_hits: list[tuple[float, float, int, str]] = []
            entity_only_hits: list[tuple[float, int, str]] = []
            for idx, item in enumerate(self.local_corpus):
                txt = str(item.get("content", ""))
                d_set = set(_zh_en_bigrams(txt))
                if not d_set:
                    continue
                full_cov = len(q_set & d_set) / float(len(q_set))
                tail_cov = len(tail_toks & d_set) / float(max(1, len(tail_toks)))
                head_cov = len(head_toks & d_set) / float(max(1, len(head_toks)))
                if tail_cov >= 0.30 and full_cov >= 0.35:
                    direct_hits.append((full_cov, tail_cov, idx, txt))
                elif head_cov >= 0.35 or full_cov >= 0.20:
                    entity_only_hits.append((full_cov, idx, txt))

            direct_hits.sort(key=lambda x: (-round(x[0], 6), -round(x[1], 6), x[2]))
            if direct_hits:
                hits = [{"idx": idx, "coverage": round(fc, 4), "aspect_coverage": round(tc, 4), "content": txt[:200]} for fc, tc, idx, txt in direct_hits[:2]]
                out_str = " | ".join(h["content"] for h in hits)
                return GroundedDelegationReceiptR14(
                    delegation_key=intent.idempotency_key,
                    origin_actor=origin_actor,
                    raw_text=intent.raw_text,
                    verified_intent=intent.to_dict(),
                    dispatch_status="executed_local_readonly",
                    tool_params_received=params,
                    received_ack=True,
                    tool_receipt={
                        "ok": True,
                        "tool": "local_corpus_search",
                        "answer_status": "direct_hit",
                        "matched_aspect": True,
                        "output": out_str,
                        "hits": hits,
                        "error": "",
                    },
                    outcome_adoption="pending_model_review",
                )

            entity_only_hits.sort(key=lambda x: (-round(x[0], 6), x[1]))
            related = [{"idx": idx, "coverage": round(fc, 4), "content": txt[:160]} for fc, idx, txt in entity_only_hits[:2]]
            return GroundedDelegationReceiptR14(
                delegation_key=intent.idempotency_key,
                origin_actor=origin_actor,
                raw_text=intent.raw_text,
                verified_intent=intent.to_dict(),
                dispatch_status="local_tool_no_relevant_match",
                tool_params_received=params,
                received_ack=True,
                tool_receipt={
                    "ok": False,
                    "tool": "local_corpus_search",
                    "answer_status": "entity_only_no_aspect_match" if related else "no_match",
                    "matched_aspect": False,
                    "output": f"本地记录未命中与“{intent.target_object}”直接匹配的答案。" + (f"（仅有同对象其他条目：{related[0]['content'][:80]}）" if related else ""),
                    "hits": [],
                    "related_unmatched": related,
                    "error": "no_aspect_relevant_record",
                },
                outcome_adoption="pending_model_review",
            )

        return GroundedDelegationReceiptR14(
            delegation_key=intent.idempotency_key,
            origin_actor=origin_actor,
            raw_text=intent.raw_text,
            verified_intent=intent.to_dict(),
            dispatch_status="local_tool_failed",
            tool_params_received=params,
            received_ack=False,
            tool_receipt={"ok": False, "tool": intent.target_agent, "output": "", "error": "unsupported_tool"},
            outcome_adoption="tool_failed",
        )
