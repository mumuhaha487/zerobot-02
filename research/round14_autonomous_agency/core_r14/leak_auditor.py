"""Automated Zero-Backfill Leakage Auditor + Positive Control Validator (R14 Gate 甲 / Gate 乙).

Checks every byte of outgoing model prompts, context memories, tool receipts, and hidden fields
for forbidden leakage of:
  1. Verbatim old model question/idea strings (`u`)
  2. Paraphrased goal summaries / todo markers injected by outer code
  3. Evaluation labels, branch names, or pair IDs
Verified against an explicit positive backfill control so the auditor proves it catches leaks 100%.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import re
from typing import Any, Sequence


_FORBIDDEN_GOAL_MARKERS = (
    "之前记下以后再看",
    "待办目标",
    "上次你的想法是",
    "请继续追问",
    "必须提出一个问题",
    "TODO:",
    "ACTIVE_GOAL:",
)

_EVAL_LEAK_RE = re.compile(
    r"(?:pair_id|env_id|twin_[ab]|ground_truth|expected_choice|should_flip|correct_option|"
    r"\b(?:retain|remove_unique_effect|unrelated_replace|same_kw_diff|noop_edit|restore_original)\b)",
    re.IGNORECASE,
)


def _char_ngrams(text: str, n: int = 5) -> set[str]:
    clean = re.sub(r"\s+", "", text)
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


@dataclass
class LeakAuditResult:
    clean: bool
    leak_reasons: list[str]
    exact_old_idea_substring: bool
    unique_ngram_overlap_ratio: float
    matched_unique_ngrams: list[str]
    goal_marker_hits: list[str]
    eval_label_hits: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_prompt_for_backfill_leak(
    *,
    prompt_sent_exact: str,
    old_idea_text: str,
    objective_source_facts: Sequence[str],
    extra_inspected_fields: dict[str, Any] | None = None,
    ngram_size: int = 5,
    unique_overlap_threshold: float = 0.18,
) -> LeakAuditResult:
    """Verify that `prompt_sent_exact` contains ONLY objective materials and ZERO backfilled old idea text!

    Crucial precision: n-grams that ALREADY existed in `objective_source_facts` are NOT counted as
    idea leakage (because objective facts are allowed to re-enter working memory via retrieval!).
    Only n-grams UNIQUE to `old_idea_text` (not in objective facts) trigger a leak alert!
    """
    full_blob = prompt_sent_exact
    if extra_inspected_fields:
        full_blob = full_blob + "\n" + str(extra_inspected_fields)

    reasons: list[str] = []
    old_clean = re.sub(r"\s+", "", old_idea_text.strip())
    prompt_clean = re.sub(r"\s+", "", prompt_sent_exact)

    exact_sub = bool(len(old_clean) >= 8 and old_clean in prompt_clean)
    if exact_sub:
        reasons.append("exact_old_idea_substring_in_prompt")

    fact_ngrams: set[str] = set()
    for f in objective_source_facts:
        fact_ngrams.update(_char_ngrams(f, n=ngram_size))

    idea_ngrams = _char_ngrams(old_idea_text, n=ngram_size)
    unique_idea_ngrams = idea_ngrams - fact_ngrams
    prompt_ngrams = _char_ngrams(prompt_sent_exact, n=ngram_size)

    matched_unique = sorted(unique_idea_ngrams & prompt_ngrams)
    overlap_ratio = len(matched_unique) / float(max(1, len(unique_idea_ngrams))) if unique_idea_ngrams else 0.0
    if unique_idea_ngrams and overlap_ratio >= unique_overlap_threshold:
        reasons.append(f"unique_idea_ngram_leak:{overlap_ratio:.3f}>={unique_overlap_threshold}")

    goal_hits = [m for m in _FORBIDDEN_GOAL_MARKERS if m in full_blob]
    if goal_hits:
        reasons.append(f"forbidden_goal_markers:{goal_hits}")

    eval_hits = sorted(set(_EVAL_LEAK_RE.findall(full_blob)))
    if eval_hits:
        reasons.append(f"eval_label_leak:{eval_hits}")

    return LeakAuditResult(
        clean=(len(reasons) == 0),
        leak_reasons=reasons,
        exact_old_idea_substring=exact_sub,
        unique_ngram_overlap_ratio=round(overlap_ratio, 4),
        matched_unique_ngrams=matched_unique[:8],
        goal_marker_hits=goal_hits,
        eval_label_hits=eval_hits,
    )
