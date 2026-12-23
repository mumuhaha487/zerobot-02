"""Three switchable retrieval policies sharing the exact daemon retrieval entrypoint (Items 5 & 7).

Strict Pre-Registered Protocol Invariants:
- Identical candidate pool (`limit_pool=250`, quarantined guesses excluded from factual recall).
- Identical visible count (`top_k=4`), identical visible character budget (`max_chars=900`).
- Identical timestamps, access counts, and decay values across policies via STRICT READ-ONLY snapshot queries
  (`mutate_access_count=False` during comparisons so Policy A NEVER mutates Policy B/C!).
- Pre-registered deterministic tie-breaking: `(-round(score, 9), -float(ts), -int(mem_id))`.
- Three switchable policies:
    Policy A (`legacy_salience_recency`) : R11 formula `(0.65 * overlap + 0.35 * salience) * decay * cool`
    Policy B (`feature_mean_retrieval`)  : `(0.50 * overlap + 0.50 * max(0, cos(mem_vec, feature_mean))) * decay * cool`
    Policy C (`h_entity_ranked_retrieval`): `(0.50 * overlap + 0.50 * max(0, cos(mem_vec, h_entity))) * decay * cool`
"""

from __future__ import annotations

from dataclasses import dataclass
import sqlite3
from typing import Any, Literal, Sequence
import numpy as np

from core_r12.text_representation import (
    cosine_sim,
    embed_multilingual_latent,
    lexical_overlap_multilingual,
    r11_embed_text_latent,
    r11_extract_tokens,
)

PolicyName = Literal[
    "policy_A_legacy_salience_recency",
    "policy_B_feature_mean",
    "policy_C_h_entity",
]

ALLOWED_FACTUAL_KINDS = ("observed_fact", "external_info", "executed_action", "falsified_belief")


@dataclass(frozen=True)
class RetrievalConfig:
    policy: PolicyName = "policy_A_legacy_salience_recency"
    top_k: int = 4
    limit_pool: int = 250
    max_chars: int = 900
    quarantine_guesses: bool = True
    use_multilingual_embed: bool = True
    latent_dim: int = 12
    # Pre-registered fixed weights (NEVER tuned on held-out data!)
    w_lex_legacy: float = 0.65
    w_sal_legacy: float = 0.35
    w_lex_pref: float = 0.50
    w_pref_cos: float = 0.50
    access_cool_alpha: float = 0.15


def load_candidate_pool_readonly(
    conn: sqlite3.Connection,
    *,
    limit_pool: int = 250,
    quarantine_guesses: bool = True,
) -> list[dict[str, Any]]:
    """Load an immutable snapshot of candidate memories WITHOUT mutating any SQLite row."""
    conn.row_factory = sqlite3.Row
    if quarantine_guesses:
        placeholders = ",".join("?" for _ in ALLOWED_FACTUAL_KINDS)
        rows = conn.execute(
            f"SELECT * FROM memories WHERE kind IN ({placeholders}) ORDER BY mem_id DESC LIMIT ?",
            (*ALLOWED_FACTUAL_KINDS, int(limit_pool)),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM memories ORDER BY mem_id DESC LIMIT ?",
            (int(limit_pool),),
        ).fetchall()
    return [dict(r) for r in rows]


def _r11_query_overlap(query_text: str, doc_text: str) -> float:
    q_toks = set(r11_extract_tokens(query_text))
    if not q_toks:
        return 0.0
    m_toks = set(r11_extract_tokens(doc_text))
    return float(len(q_toks & m_toks) / max(1, len(q_toks)))


def rank_candidates_isolated(
    candidates: Sequence[dict[str, Any]],
    query_text: str,
    *,
    config: RetrievalConfig,
    feature_mean_vec: np.ndarray | None = None,
    h_entity_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """Pure, side-effect-free ranking over a frozen candidate snapshot.

    Returns selected memories (capped by `top_k` and `max_chars`) plus full score breakdown for auditability.
    """
    embed_fn = embed_multilingual_latent if config.use_multilingual_embed else r11_embed_text_latent

    scored_rows: list[tuple[tuple[float, float, int], dict[str, Any], dict[str, float]]] = []
    for row in candidates:
        content = str(row["content"])
        sal = float(row.get("salience", 1.0))
        dec = float(row.get("decay", 1.0))
        acc = float(row.get("access_count", 0))
        cool = 1.0 / (1.0 + config.access_cool_alpha * acc)

        if config.policy == "policy_A_legacy_salience_recency":
            lex = _r11_query_overlap(query_text, content) if not config.use_multilingual_embed else lexical_overlap_multilingual(query_text, content)
            pref_cos = 0.0
            score = (config.w_lex_legacy * lex + config.w_sal_legacy * sal) * dec * cool
        elif config.policy == "policy_B_feature_mean":
            lex = lexical_overlap_multilingual(query_text, content)
            m_vec = embed_fn(content, dim=config.latent_dim)
            pref_cos = max(0.0, cosine_sim(m_vec, feature_mean_vec)) if feature_mean_vec is not None else 0.0
            score = (config.w_lex_pref * lex + config.w_pref_cos * pref_cos) * dec * cool
        elif config.policy == "policy_C_h_entity":
            lex = lexical_overlap_multilingual(query_text, content)
            m_vec = embed_fn(content, dim=config.latent_dim)
            pref_cos = max(0.0, cosine_sim(m_vec, h_entity_vec)) if h_entity_vec is not None else 0.0
            score = (config.w_lex_pref * lex + config.w_pref_cos * pref_cos) * dec * cool
        else:
            raise ValueError(f"Unknown retrieval policy: {config.policy}")

        # Pre-registered deterministic tie-breaker: score DESC, ts DESC, mem_id DESC
        sort_key = (-round(float(score), 9), -float(row.get("ts", 0.0)), -int(row.get("mem_id", 0)))
        scored_rows.append((
            sort_key,
            dict(row),
            {
                "score": round(float(score), 6),
                "lex": round(float(lex), 6),
                "pref_cos": round(float(pref_cos), 6),
                "salience": round(sal, 4),
                "decay": round(dec, 4),
                "cool": round(cool, 4),
            },
        ))

    scored_rows.sort(key=lambda x: x[0])

    selected: list[dict[str, Any]] = []
    selected_scores: list[dict[str, Any]] = []
    char_used = 0
    for _, row, bd in scored_rows:
        if len(selected) >= config.top_k:
            break
        txt = str(row["content"])
        if selected and (char_used + len(txt) > config.max_chars):
            continue
        selected.append(row)
        selected_scores.append({"mem_id": int(row["mem_id"]), "kind": str(row["kind"]), **bd})
        char_used += len(txt)

    return {
        "policy": config.policy,
        "pool_size": len(candidates),
        "selected": selected,
        "selected_ids": [int(m["mem_id"]) for m in selected],
        "selected_scores": selected_scores,
        "chars_used": char_used,
    }


def commit_access_counts(conn: sqlite3.Connection, mem_ids: Sequence[int]) -> None:
    """Explicitly commit access_count increments ONLY in live runtime mode (never during comparative audits)."""
    if not mem_ids:
        return
    for mid in mem_ids:
        conn.execute("UPDATE memories SET access_count = access_count + 1 WHERE mem_id = ?", (int(mid),))
    conn.commit()
