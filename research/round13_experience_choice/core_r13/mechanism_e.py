"""Mechanism E (Fifth Selection Mechanism): Phrase-Cooccurrence Outcome-Signed Attention (Section IV).

Motivated strictly by the two empirical counterexamples uncovered on R13 v1:
  1. Bag-of-tokens Mechanism B trailed simple lexical overlap at `top_k=2` (0.6667 vs 0.8642) due to linear 30% query dilution.
  2. Bag-of-tokens Mechanism B boosted negative sentences sharing an entity noun (`P09`: `[901, 904]`) because
     single-token weights cannot distinguish `(陶瓷杯, 顺手)` from `(陶瓷杯, 裂纹/渗水)`.

Mechanism E operates strictly through the same zero-label, snapshot-isolated interface:
  - Extracts corpus-IDF-filtered sparse tokens AND top-salience pairwise co-occurrences (`tok_i|tok_j`) per event.
  - Tracks passive exposure (with self-echo guard = 0.0), active choice, and outcome-signed token + phrase weights separately.
  - Applies pure-IDF weighting (zero hardcoded strings/prefixes) and multiplicative/gentle query modulation rather than
    fixed 30% linear dilution, plus an explicit negative-outcome penalty when candidate phrases match negative realized outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
from typing import Any, Sequence

from core_r13.selection_mechanisms import compute_corpus_idf, idf_weighted_overlap, tokenize_sparse


def extract_top_phrases(text: str, idf: dict[str, float], max_terms: int = 8) -> set[str]:
    """Build order-invariant co-occurrence pairs among the highest-IDF terms in a text (zero hardcoded keywords)."""
    toks = sorted(set(tokenize_sparse(text)), key=lambda t: (-round(idf.get(t, 1.0), 6), t))[:max_terms]
    phrases: set[str] = set()
    for i in range(len(toks)):
        for j in range(i + 1, len(toks)):
            a, b = (toks[i], toks[j]) if toks[i] < toks[j] else (toks[j], toks[i])
            phrases.add(f"{a}|{b}")
    return phrases


@dataclass
class MechanismEPhraseAttention:
    """Fifth candidate selection mechanism separating token-level familiarity from phrase-level outcome valence."""

    passive_tokens: dict[str, float] = field(default_factory=dict)
    chosen_tokens: dict[str, float] = field(default_factory=dict)
    outcome_tokens: dict[str, float] = field(default_factory=dict)
    outcome_phrases: dict[str, float] = field(default_factory=dict)
    decay_rate: float = 0.96

    def _decay(self, mp: dict[str, float], factor: float) -> None:
        dead = [k for k, v in mp.items() if abs(v * factor) < 1e-4]
        for k in list(mp.keys()):
            mp[k] *= factor
        for k in dead:
            mp.pop(k, None)

    def record_passive_exposure(self, text: str, *, is_self_output: bool = False) -> None:
        if is_self_output:
            return
        self._decay(self.passive_tokens, self.decay_rate)
        toks = set(tokenize_sparse(text))
        if not toks:
            return
        w = 1.0 / math.sqrt(float(len(toks)))
        for t in toks:
            self.passive_tokens[t] = self.passive_tokens.get(t, 0.0) + w

    def record_active_choice(self, text: str) -> None:
        self._decay(self.chosen_tokens, self.decay_rate)
        toks = set(tokenize_sparse(text))
        if not toks:
            return
        w = 1.0 / math.sqrt(float(len(toks)))
        for t in toks:
            self.chosen_tokens[t] = self.chosen_tokens.get(t, 0.0) + w

    def record_realized_outcome(self, text: str, *, realized_delta: float, idf: dict[str, float] | None = None) -> None:
        self._decay(self.outcome_tokens, 0.94)
        self._decay(self.outcome_phrases, 0.94)
        d = max(-1.0, min(1.0, float(realized_delta)))
        toks = set(tokenize_sparse(text))
        if toks:
            wt = d / math.sqrt(float(len(toks)))
            for t in toks:
                self.outcome_tokens[t] = max(-2.0, min(2.0, self.outcome_tokens.get(t, 0.0) + wt))
        phrases = extract_top_phrases(text, idf or {}, max_terms=10)
        if phrases:
            wp = d / math.sqrt(float(len(phrases)))
            for p in phrases:
                self.outcome_phrases[p] = max(-2.5, min(2.5, self.outcome_phrases.get(p, 0.0) + wp))

    def _idf_cos(self, feats: set[str], weights: dict[str, float], idf: dict[str, float] | None = None) -> float:
        if not feats or not weights:
            return 0.0
        if idf is None:
            dot = sum(weights.get(f, 0.0) for f in feats)
            n_f = math.sqrt(float(len(feats)))
        else:
            dot = sum(weights.get(f, 0.0) * idf.get(f, 1.0) for f in feats)
            n_f = math.sqrt(sum((idf.get(f, 1.0) ** 2) for f in feats))
        n_w = math.sqrt(sum(v * v for v in weights.values()))
        if n_f < 1e-9 or n_w < 1e-9:
            return 0.0
        return float(dot / (n_f * n_w))

    def score_candidate(self, text: str, query_text: str, idf: dict[str, float]) -> dict[str, float]:
        toks = set(tokenize_sparse(text))
        phrases = extract_top_phrases(text, idf, max_terms=10)

        p_sim = self._idf_cos(toks, self.passive_tokens, idf)
        c_sim = self._idf_cos(toks, self.chosen_tokens, idf)
        ot_sim = self._idf_cos(toks, self.outcome_tokens, idf)
        op_sim = self._idf_cos(phrases, self.outcome_phrases, None)
        q_sim = idf_weighted_overlap(text, query_text, idf) if query_text else 0.0

        # Separate token familiarity from phrase-level outcome valence (negative phrase outcomes actively down-rank!)
        history_core = 0.40 * max(0.0, p_sim) + 0.20 * max(0.0, c_sim) + 0.25 * ot_sim + 0.55 * op_sim
        # Gentle query tie-breaker / boost (0.12) so current context modulates without drowning strong experience signal
        total = history_core + 0.12 * q_sim
        return {
            "score": round(total, 6),
            "passive_idf_cos": round(p_sim, 5),
            "chosen_idf_cos": round(c_sim, 5),
            "outcome_tok_cos": round(ot_sim, 5),
            "outcome_phrase_cos": round(op_sim, 5),
            "query_idf": round(q_sim, 5),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MechanismEPhraseAttention":
        return cls(
            passive_tokens={str(k): float(v) for k, v in d.get("passive_tokens", {}).items()},
            chosen_tokens={str(k): float(v) for k, v in d.get("chosen_tokens", {}).items()},
            outcome_tokens={str(k): float(v) for k, v in d.get("outcome_tokens", {}).items()},
            outcome_phrases={str(k): float(v) for k, v in d.get("outcome_phrases", {}).items()},
            decay_rate=float(d.get("decay_rate", 0.96)),
        )


def rank_with_mechanism_E(
    candidates: Sequence[dict[str, Any]],
    *,
    query_text: str,
    state: MechanismEPhraseAttention,
    top_k: int = 4,
    max_chars: int = 900,
) -> dict[str, Any]:
    docs = [str(c.get("content", "")) for c in candidates]
    idf = compute_corpus_idf(docs)
    scored: list[tuple[tuple[float, float, int], dict[str, Any], dict[str, Any]]] = []
    for c in candidates:
        txt = str(c.get("content", ""))
        ts = float(c.get("ts", 0.0))
        mid = int(c.get("mem_id", 0))
        acc = float(c.get("access_count", 0))
        dec = float(c.get("decay", 1.0))
        cool = 1.0 / (1.0 + 0.15 * acc)
        bd = state.score_candidate(txt, query_text, idf)
        sc = float(bd["score"]) * dec * cool
        bd["score"] = round(sc, 6)
        scored.append(((-round(sc, 9), -ts, -mid), dict(c), bd))

    scored.sort(key=lambda x: x[0])
    selected, selected_scores, filtered_out = [], [], []
    chars = 0
    for idx, (_, row, bd) in enumerate(scored):
        txt = str(row.get("content", ""))
        mid = int(row.get("mem_id", 0))
        if len(selected) >= top_k:
            if idx < top_k + 4:
                filtered_out.append({"mem_id": mid, "reason": "below_top_k", "score": bd["score"]})
            continue
        if selected and (chars + len(txt) > max_chars):
            filtered_out.append({"mem_id": mid, "reason": "max_chars_exceeded", "score": bd["score"]})
            continue
        selected.append(row)
        selected_scores.append({"mem_id": mid, "source": str(row.get("source", "")), **bd})
        chars += len(txt)

    return {
        "policy": "mechanism_E_phrase_outcome_attention",
        "pool_size": len(candidates),
        "selected": selected,
        "selected_ids": [int(m.get("mem_id", 0)) for m in selected],
        "selected_scores": selected_scores,
        "filtered_out_top": filtered_out,
        "chars_used": chars,
    }
