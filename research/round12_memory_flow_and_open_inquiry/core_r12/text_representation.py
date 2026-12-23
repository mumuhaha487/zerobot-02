"""Text representation audit utilities & interpretable multilingual lexical baseline (Item 6).

Provides:
1. Exact copy of Round 11 `embed_text_latent` (for faithful auditing of Chinese, IDs, entities, order, paraphrases).
2. `tokenize_multilingual`: zero-label, zero-LLM tokenizer properly splitting Chinese characters + bigrams
   AND English words while separating/optionally stripping source IDs (e.g. `bg_stream:39`, `hn_story:51018861`).
3. `embed_multilingual_latent`: continuous projection built on multilingual tokens (eliminating whole-sentence Chinese hash collapse).
4. `MultilingualLexicalRetriever`: interpretable BM25-lite / TF-IDF cosine baseline for Item 6 & Item 7.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable, Sequence
import numpy as np


_EN_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "was", "were", "are", "is",
    "have", "has", "had", "into", "over", "after", "while", "when", "then", "than",
    "only", "about", "there", "their", "they", "them", "been", "being", "will", "would",
    "could", "should", "not", "but", "all", "one", "two", "its", "per", "also", "just",
})
_ZH_STOP = frozenset({"的", "了", "在", "是", "和", "与", "也", "都", "就", "而", "及", "把", "被", "将", "对", "这", "那", "一个", "没有", "我们", "他们"})
_SOURCE_ID_RE = re.compile(r"\b(?:bg_stream|hn_story|sc|id|seq|item|log|entry|note)[_:\-#]?\d+\b", re.IGNORECASE)


def r11_embed_text_latent(text: str, dim: int = 12) -> np.ndarray:
    """Exact copy of Round 11 `runtime/individual_daemon.py:L77-L89` for transparent auditing."""
    vec = np.zeros(dim, dtype=np.float64)
    toks = re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]{2,}", text.lower())
    if not toks:
        return vec
    for tok in toks[:48]:
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign
    nrm = float(np.linalg.norm(vec))
    return (vec / (nrm + 1e-8)) * 1.4


def r11_extract_tokens(text: str) -> list[str]:
    """Exact token list extracted by Round 11 `embed_text_latent`."""
    return re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]{2,}", text.lower())


def tokenize_multilingual(text: str, *, strip_source_ids: bool = True, include_numbers: bool = False) -> list[str]:
    """Interpretable multilingual tokenizer: English words + Chinese char unigrams & overlapping bigrams."""
    cleaned = _SOURCE_ID_RE.sub(" ", text) if strip_source_ids else text
    toks: list[str] = []
    # English alphabetic tokens
    for w in re.findall(r"[a-zA-Z]{2,}", cleaned.lower()):
        if w not in _EN_STOP:
            toks.append(w)
    # Optional numeric tokens (separated from entity anchors unless requested)
    if include_numbers:
        for num in re.findall(r"\d+(?:\.\d+)?", cleaned):
            toks.append(f"num:{num}")
    # Chinese contiguous runs -> char unigrams + overlapping bigrams (fixes R11 whole-clause collapse!)
    for run in re.findall(r"[\u4e00-\u9fff]+", cleaned):
        chars = list(run)
        for ch in chars:
            if ch not in _ZH_STOP:
                toks.append(ch)
        for i in range(len(chars) - 1):
            bg = chars[i] + chars[i + 1]
            if bg not in _ZH_STOP:
                toks.append(bg)
    return toks


def embed_multilingual_latent(text: str, dim: int = 12, *, strip_source_ids: bool = True) -> np.ndarray:
    """Continuous signed-hash projection over multilingual tokens (order-invariant bag of words/bigrams)."""
    vec = np.zeros(dim, dtype=np.float64)
    toks = tokenize_multilingual(text, strip_source_ids=strip_source_ids, include_numbers=False)
    if not toks:
        return vec
    for tok in toks[:96]:
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        # Give Chinese bigrams & multi-char English words slightly higher weight than single chars
        weight = 1.2 if len(tok) >= 2 else 0.65
        vec[idx] += sign * weight
    nrm = float(np.linalg.norm(vec))
    return (vec / (nrm + 1e-8)) * 1.4


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def lexical_overlap_multilingual(query: str, doc: str, *, strip_source_ids: bool = True) -> float:
    """Symmetric Dice/F1 lexical overlap on multilingual tokens (interpretable, [0, 1])."""
    qt = set(tokenize_multilingual(query, strip_source_ids=strip_source_ids))
    dt = set(tokenize_multilingual(doc, strip_source_ids=strip_source_ids))
    if not qt or not dt:
        return 0.0
    inter = len(qt & dt)
    return float(2.0 * inter / (len(qt) + len(dt)))


class MultilingualLexicalRetriever:
    """Zero-label, interpretable TF-IDF cosine retriever supporting Chinese & English (Item 6 baseline)."""

    def __init__(self, *, strip_source_ids: bool = True) -> None:
        self.strip_source_ids = bool(strip_source_ids)

    def rank(self, query: str, docs: Sequence[str], *, top_k: int = 4) -> list[tuple[int, float]]:
        doc_toks = [tokenize_multilingual(d, strip_source_ids=self.strip_source_ids) for d in docs]
        q_toks = tokenize_multilingual(query, strip_source_ids=self.strip_source_ids)
        if not q_toks or not docs:
            return [(i, 0.0) for i in range(min(top_k, len(docs)))]

        n_docs = len(docs)
        df: dict[str, int] = {}
        for dt in doc_toks:
            for t in set(dt):
                df[t] = df.get(t, 0) + 1

        def _tfidf(toks: Iterable[str]) -> dict[str, float]:
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            vec: dict[str, float] = {}
            for t, c in tf.items():
                idf = math.log((n_docs + 1.0) / (df.get(t, 0) + 1.0)) + 1.0
                vec[t] = (1.0 + math.log(c)) * idf
            return vec

        qv = _tfidf(q_toks)
        qn = math.sqrt(sum(v * v for v in qv.values())) + 1e-12
        scores: list[tuple[int, float]] = []
        for idx, dt in enumerate(doc_toks):
            dv = _tfidf(dt)
            dn = math.sqrt(sum(v * v for v in dv.values())) + 1e-12
            dot = sum(qv[t] * dv[t] for t in qv.keys() & dv.keys())
            scores.append((idx, float(dot / (qn * dn))))
        scores.sort(key=lambda x: (-round(x[1], 9), x[0]))
        return scores[:top_k]
