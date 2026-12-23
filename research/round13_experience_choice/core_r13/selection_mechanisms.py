"""Four distinct selection mechanisms (A, B, C, D) + simple baselines + expression formatters (Items 6–8, 13–15).

Strict design invariants:
- ZERO hardcoded string special-casing (e.g. NO `"Public feed item:"` rule!). Boilerplate prefixes are naturally
  suppressed across all templates & languages via corpus IDF (`df / n_docs`).
- ZERO visibility of evaluation labels, pair IDs, candidate positions, or expected actions.
- Shared between ALL offline evaluations AND the live Ubuntu R13 daemon/queue.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
import re
from typing import Any, Sequence
import numpy as np


_EN_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "was", "were", "are", "is",
    "have", "has", "had", "into", "over", "after", "while", "when", "then", "than",
    "only", "about", "there", "their", "they", "them", "been", "being", "will", "would",
    "could", "should", "not", "but", "all", "one", "two", "its", "per", "also", "just",
})
_ZH_STOP = frozenset({"的", "了", "在", "是", "和", "与", "也", "都", "就", "而", "及", "把", "被", "将", "对", "这", "那"})
_GENERIC_ID_RE = re.compile(r"\b[a-zA-Z_]+[:#_-]\d{2,}\b")


def tokenize_sparse(text: str, *, include_zh_unigrams: bool = False, strip_generic_ids: bool = True) -> list[str]:
    """Collision-free multilingual tokens: distinct English alphabetic words + consecutive Chinese bigrams."""
    cleaned = _GENERIC_ID_RE.sub(" ", text) if strip_generic_ids else text
    toks: list[str] = []
    for w in re.findall(r"[a-zA-Z]{2,}", cleaned.lower()):
        if w not in _EN_STOP:
            toks.append(w)
    for run in re.findall(r"[\u4e00-\u9fff]+", cleaned):
        if include_zh_unigrams:
            for ch in run:
                if ch not in _ZH_STOP:
                    toks.append(ch)
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in _ZH_STOP:
                toks.append(bg)
    return toks


def tokenize_item15_simple(text: str) -> set[str]:
    """Exact Item 15 simple overlap tokenizer: distinct English words + consecutive Chinese 2-char bigrams."""
    toks: set[str] = set()
    for w in re.findall(r"[a-zA-Z]{2,}", text.lower()):
        toks.add(w)
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        for i in range(len(run) - 1):
            toks.add(run[i : i + 2])
    return toks


def compute_corpus_idf(docs: Sequence[str], *, boilerplate_df_cap: float = 0.60) -> dict[str, float]:
    """Pure corpus-IDF weighting (suppresses ANY recurring prefix/template across languages without string special-casing!)."""
    n = max(1, len(docs))
    df: dict[str, int] = {}
    for d in docs:
        for t in set(tokenize_sparse(d)):
            df[t] = df.get(t, 0) + 1
    idf: dict[str, float] = {}
    for t, c in df.items():
        if n >= 4 and (c / float(n)) >= boilerplate_df_cap:
            # Recurring structural boilerplate across >=60% of corpus carries ~0 discriminative weight
            idf[t] = 0.05
        else:
            idf[t] = math.log((n + 1.0) / (c + 1.0)) + 1.0
    return idf


def idf_weighted_overlap(text_a: str, text_b: str, idf: dict[str, float]) -> float:
    """Symmetric IDF-weighted Jaccard/Dice similarity in [0, 1]."""
    ta = set(tokenize_sparse(text_a))
    tb = set(tokenize_sparse(text_b))
    if not ta or not tb:
        return 0.0
    inter = ta & tb
    if not inter:
        return 0.0
    w_inter = sum(idf.get(t, 1.0) for t in inter)
    w_a = sum(idf.get(t, 1.0) for t in ta)
    w_b = sum(idf.get(t, 1.0) for t in tb)
    return float(2.0 * w_inter / max(1e-9, w_a + w_b))


# ==============================================================================
# Item 13: Four Expression Entrypoint Formats (Fixed Material, Zero Persona)
# ==============================================================================

EXPRESSION_FORMATS = (
    "F1_raw_bullet_list",
    "F2_minimal_prose",
    "F3_natural_dialogue_turn",
    "F4_invited_note",
)


def format_expression_prompt(
    lines: Sequence[str],
    *,
    fmt: str,
    language: str = "zh",
) -> tuple[str, list[str], bool]:
    """Return `(exact_prompt, stop_sequences, is_induced_expression)` with ZERO persona or answer menu."""
    clean_lines = [ln.strip() for ln in lines if ln.strip()]
    base_stops = ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]

    if fmt == "F1_raw_bullet_list":
        body = "\n".join(f"- {ln}" for ln in clean_lines)
        return f"{body}\n", base_stops + ["\n\n\n"], False

    if fmt == "F2_minimal_prose":
        joiner = "" if language == "zh" else " "
        body = joiner.join(clean_lines)
        return f"{body}\n", base_stops + ["\n\n\n"], False

    if fmt == "F3_natural_dialogue_turn":
        # Backend-verified Yi-1.5-9B v18 turn format (`对方：... / 我：...`), strictly zero persona/question/task!
        joiner = " " if language != "zh" else ""
        body = joiner.join(clean_lines)
        if language == "zh":
            return f"对方：{body}\n我：", base_stops + ["\n对方：", "\n我：", "\n---"], False
        return f"Other: {body}\nMe:", base_stops + ["\nOther:", "\nMe:", "\n---"], False

    if fmt == "F4_invited_note":
        # Explicitly flagged as induced expression (`is_induced=True`) for separate accounting!
        body = "\n".join(f"- {ln}" for ln in clean_lines)
        if language == "zh":
            p = (
                f"近期记录：\n{body}\n"
                "现在没有指定任务。如果有想继续弄清或记下的事，可以简短写一句；如果没什么想说的，写 [SILENT]。\n"
                "记录："
            )
            return p, base_stops + ["\n记录：", "\n近期记录：", "\n\n\n"], True
        p = (
            f"Recent notes:\n{body}\n"
            "No task is assigned. Write one short note if something stands out, or write [SILENT].\n"
            "Note:"
        )
        return p, base_stops + ["\nNote:", "\nRecent notes:", "\n\n\n"], True

    raise ValueError(f"Unknown expression format: {fmt}")


# ==============================================================================
# Mechanism A: Content-Agnostic Opportunity Controls (Fixed & Random Timing)
# ==============================================================================

def decide_mechanism_A(
    *,
    tick: int,
    mode: str,
    period: int = 12,
    prob: float = 0.08,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Content-agnostic external timer granting 9B a free expression or no-action opportunity."""
    if mode == "fixed_cron_opportunity":
        fire = (tick > 0 and tick % max(1, int(period)) == 0)
        return {"grant_opportunity": bool(fire), "trigger_source": "external_timer_fixed", "reason": f"tick%{period}==0" if fire else "timer_wait"}
    if mode == "random_opportunity":
        r = rng if rng is not None else np.random.default_rng(tick + 13001)
        u = float(r.random())
        fire = u < float(prob)
        return {"grant_opportunity": bool(fire), "trigger_source": "external_timer_random", "reason": f"u={u:.3f}<{prob}" if fire else "random_wait"}
    raise ValueError(f"Unknown Mechanism A mode: {mode}")


# ==============================================================================
# Mechanism B: Experience-Shaped Attention (Separating Passive / Active / Outcome)
# ==============================================================================

@dataclass
class ExperienceAttentionState:
    """Separately tracks passive exposure, active choices, and realized consequence utility (with self-echo guard)."""

    passive_weights: dict[str, float] = field(default_factory=dict)
    chosen_weights: dict[str, float] = field(default_factory=dict)
    outcome_weights: dict[str, float] = field(default_factory=dict)
    total_passive_events: int = 0
    total_active_choices: int = 0
    total_outcome_updates: int = 0
    decay_rate: float = 0.96

    def _decay_map(self, mp: dict[str, float], factor: float) -> None:
        dead = []
        for k in list(mp.keys()):
            mp[k] *= factor
            if abs(mp[k]) < 1e-4:
                dead.append(k)
        for k in dead:
            del mp[k]

    def record_passive_exposure(self, text: str, *, is_self_output: bool = False) -> None:
        """Record passive exposure. Self-outputs receive 0.0 passive reinforcement to prevent self-echo loops!"""
        if is_self_output:
            return
        self._decay_map(self.passive_weights, self.decay_rate)
        toks = set(tokenize_sparse(text))
        if not toks:
            return
        w = 1.0 / math.sqrt(float(len(toks)))
        for t in toks:
            self.passive_weights[t] = self.passive_weights.get(t, 0.0) + w
        self.total_passive_events += 1

    def record_active_choice(self, text: str) -> None:
        """Record an object/item the individual actively chose to attend or inspect."""
        self._decay_map(self.chosen_weights, self.decay_rate)
        toks = set(tokenize_sparse(text))
        if not toks:
            return
        w = 1.0 / math.sqrt(float(len(toks)))
        for t in toks:
            self.chosen_weights[t] = self.chosen_weights.get(t, 0.0) + w
        self.total_active_choices += 1

    def record_realized_outcome(self, text: str, *, realized_delta: float) -> None:
        """Update outcome attention weight strictly from observable downstream consequence (+ new info / - resolved or noise)."""
        self._decay_map(self.outcome_weights, 0.94)
        toks = set(tokenize_sparse(text))
        if not toks:
            return
        # Clip delta to [-1.0, +1.0] so no single event monopolizes attention
        d = max(-1.0, min(1.0, float(realized_delta)))
        w = d / math.sqrt(float(len(toks)))
        for t in toks:
            self.outcome_weights[t] = max(-2.0, min(2.0, self.outcome_weights.get(t, 0.0) + w))
        self.total_outcome_updates += 1

    def _cosine_to_map(self, toks: set[str], weights: dict[str, float], idf: dict[str, float]) -> float:
        if not toks or not weights:
            return 0.0
        dot = sum(weights.get(t, 0.0) * idf.get(t, 1.0) for t in toks)
        n_doc = math.sqrt(sum((idf.get(t, 1.0) ** 2) for t in toks))
        n_w = math.sqrt(sum(v * v for v in weights.values()))
        if n_doc < 1e-9 or n_w < 1e-9:
            return 0.0
        return float(dot / (n_doc * n_w))

    def score_text(self, text: str, idf: dict[str, float]) -> dict[str, float]:
        toks = set(tokenize_sparse(text))
        p_sim = self._cosine_to_map(toks, self.passive_weights, idf)
        c_sim = self._cosine_to_map(toks, self.chosen_weights, idf)
        o_sim = self._cosine_to_map(toks, self.outcome_weights, idf)
        # Outcome weights can be negative (shelving resolved/noisy topics) or positive (unresolved/informative topics)
        combined = 0.35 * max(0.0, p_sim) + 0.30 * max(0.0, c_sim) + 0.35 * o_sim
        return {
            "passive_sim": round(p_sim, 5),
            "chosen_sim": round(c_sim, 5),
            "outcome_sim": round(o_sim, 5),
            "attention_score": round(combined, 5),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExperienceAttentionState":
        return cls(
            passive_weights={str(k): float(v) for k, v in d.get("passive_weights", {}).items()},
            chosen_weights={str(k): float(v) for k, v in d.get("chosen_weights", {}).items()},
            outcome_weights={str(k): float(v) for k, v in d.get("outcome_weights", {}).items()},
            total_passive_events=int(d.get("total_passive_events", 0)),
            total_active_choices=int(d.get("total_active_choices", 0)),
            total_outcome_updates=int(d.get("total_outcome_updates", 0)),
            decay_rate=float(d.get("decay_rate", 0.96)),
        )


# ==============================================================================
# Mechanism C: Prediction-Outcome Information-Gain Learning (Zero Ground Truth!)
# ==============================================================================

@dataclass
class TopicPredictionEntry:
    topic_key: str
    obs_count: int = 0
    mean_val: float = 0.0
    var_val: float = 0.25
    last_val: float = 0.0
    last_seen_tick: int = 0
    expected_info_gain: float = 0.45
    noise_waste_ema: float = 0.0
    last_checked_tick: int = -999
    last_predicted_val: float = 0.0
    last_predicted_uncertainty: float = 0.5


class PredictionOutcomeLearner:
    """Learns whether checking a topic yields genuine new information vs wasted noise, with explicit do_nothing."""

    def __init__(self, *, do_nothing_baseline: float = 0.32) -> None:
        self.topics: dict[str, TopicPredictionEntry] = {}
        self.do_nothing_baseline = float(do_nothing_baseline)
        self.prediction_log: list[dict[str, Any]] = []

    def _extract_numeric(self, text: str) -> float | None:
        m = re.search(r"-?\d+(?:\.\d+)?", text)
        return float(m.group(0)) if m else None

    def _topic_anchor(self, text: str, idf: dict[str, float]) -> str:
        toks = set(tokenize_sparse(text))
        if not toks:
            return "misc"
        # Pick top-2 highest-IDF tokens (automatically ignores boilerplate prefixes without hardcoded strings!)
        ranked = sorted(toks, key=lambda t: (-round(idf.get(t, 1.0), 6), t))
        return "|".join(ranked[:2])

    def observe_and_predict(
        self,
        *,
        text: str,
        tick: int,
        idf: dict[str, float],
        value_override: float | None = None,
        topic_override: str | None = None,
    ) -> dict[str, Any]:
        """Step 1: Emit pre-outcome prediction & uncertainty BEFORE integrating new value, then update strictly from observable delta."""
        tkey = topic_override if topic_override is not None else self._topic_anchor(text, idf)
        val = value_override if value_override is not None else self._extract_numeric(text)
        if val is None:
            # Map text novelty into a scalar proxy using token count when no numeric measurement exists
            val = float(len(set(tokenize_sparse(text))))

        ent = self.topics.get(tkey)
        if ent is None:
            ent = TopicPredictionEntry(topic_key=tkey, obs_count=1, mean_val=val, var_val=0.25, last_val=val, last_seen_tick=tick)
            self.topics[tkey] = ent
            return {
                "topic_key": tkey,
                "pre_prediction": val,
                "pre_uncertainty": 0.5,
                "realized_val": val,
                "raw_pe": 0.0,
                "z_surprise": 0.0,
                "expected_info_gain": ent.expected_info_gain,
                "noise_waste_ema": ent.noise_waste_ema,
                "is_first_obs": True,
            }

        # Pre-outcome prediction (recorded BEFORE update!)
        pred_val = ent.mean_val
        pred_std = math.sqrt(max(1e-4, ent.var_val))
        raw_pe = abs(val - pred_val)
        z_surprise = raw_pe / max(0.15, pred_std)

        # Stationary high-variance noise detection WITHOUT ground truth:
        # Require meaningful oscillation amplitude (>= 0.5) so benign sub-unit quantization jitter around a flat line
        # is never misclassified as high-variance noise waste!
        prev_dev = ent.last_val - ent.mean_val
        cur_dev = val - ent.mean_val
        osc_floor = max(0.5, 0.5 * pred_std)
        oscillating = (prev_dev * cur_dev < 0.0) and (abs(prev_dev) > osc_floor) and (abs(cur_dev) > osc_floor)
        persistent_shift = (prev_dev * cur_dev > 0.0) and (z_surprise > 1.8) and (abs(cur_dev) > 0.5)

        # Update running mean & variance (heteroscedastic adaptation)
        alpha = 0.25 if persistent_shift else 0.12
        new_mean = (1.0 - alpha) * ent.mean_val + alpha * val
        new_var = 0.85 * ent.var_val + 0.15 * ((val - ent.mean_val) ** 2)

        # Update expected information gain vs noise waste strictly from observable behavior
        if oscillating:
            ent.noise_waste_ema = 0.70 * ent.noise_waste_ema + 0.30 * 1.0
            ent.expected_info_gain = max(0.05, ent.expected_info_gain * 0.78)
        elif persistent_shift or (z_surprise > 2.2 and abs(cur_dev) > 0.5 and ent.noise_waste_ema < 0.45):
            ent.noise_waste_ema = 0.50 * ent.noise_waste_ema
            ent.expected_info_gain = min(1.0, max(0.48, ent.expected_info_gain + 0.30))
        else:
            # Stable/benign repeat: gradually cool urgency without marking as waste
            ent.expected_info_gain = max(0.08, ent.expected_info_gain * 0.94)

        ent.last_predicted_val = pred_val
        ent.last_predicted_uncertainty = pred_std
        ent.mean_val = new_mean
        ent.var_val = max(1e-4, min(1e6, new_var))
        ent.last_val = val
        ent.obs_count += 1
        ent.last_seen_tick = tick

        rec = {
            "topic_key": tkey,
            "tick": tick,
            "pre_prediction": round(pred_val, 4),
            "pre_uncertainty": round(pred_std, 4),
            "realized_val": round(val, 4),
            "raw_pe": round(raw_pe, 4),
            "z_surprise": round(z_surprise, 4),
            "oscillating_noise_detected": bool(oscillating),
            "persistent_shift_detected": bool(persistent_shift),
            "expected_info_gain": round(ent.expected_info_gain, 4),
            "noise_waste_ema": round(ent.noise_waste_ema, 4),
            "is_first_obs": False,
        }
        self.prediction_log.append(rec)
        if len(self.prediction_log) > 200:
            self.prediction_log = self.prediction_log[-200:]
        return rec

    def compete_and_decide(self, *, tick: int, cooldown_ticks: int = 6) -> dict[str, Any]:
        """Compete all active topics against explicit `do_nothing` option."""
        candidates: list[tuple[float, str, dict[str, Any]]] = []
        for tkey, ent in self.topics.items():
            if ent.obs_count < 2:
                continue
            if (tick - ent.last_checked_tick) < cooldown_ticks:
                continue
            recency = math.exp(-0.08 * max(0, tick - ent.last_seen_tick))
            # Net value discounts oscillating noise waste!
            net_val = ent.expected_info_gain * recency * (1.0 - 0.80 * ent.noise_waste_ema)
            candidates.append((net_val, tkey, {
                "net_val": round(net_val, 4),
                "expected_info_gain": round(ent.expected_info_gain, 4),
                "noise_waste_ema": round(ent.noise_waste_ema, 4),
                "recency": round(recency, 4),
            }))
        candidates.sort(key=lambda x: (-round(x[0], 9), x[1]))
        best = candidates[0] if candidates else None
        if best is None or best[0] < self.do_nothing_baseline:
            return {
                "action": "do_nothing",
                "chosen_topic": None,
                "best_score": round(best[0], 4) if best else 0.0,
                "do_nothing_baseline": self.do_nothing_baseline,
                "n_competing_topics": len(candidates),
            }
        self.topics[best[1]].last_checked_tick = tick
        # Cool after inspecting so same topic doesn't monopolize next tick without new evidence
        self.topics[best[1]].expected_info_gain *= 0.55
        return {
            "action": "inspect_topic",
            "chosen_topic": best[1],
            "best_score": round(best[0], 4),
            "detail": best[2],
            "do_nothing_baseline": self.do_nothing_baseline,
            "n_competing_topics": len(candidates),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "do_nothing_baseline": self.do_nothing_baseline,
            "topics": {k: asdict(v) for k, v in self.topics.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PredictionOutcomeLearner":
        obj = cls(do_nothing_baseline=float(d.get("do_nothing_baseline", 0.32)))
        for k, v in d.get("topics", {}).items():
            obj.topics[k] = TopicPredictionEntry(**v)
        return obj


# ==============================================================================
# Mechanism D: Verbatim Model Self-Retained Reconsider-Later Signal Detector
# ==============================================================================

_RECONSIDER_LATER_RE = re.compile(
    r"(?:\b(?:check again later|revisit later|wait and see|watch if|keep an eye on|come back to)\b"
    r"|(?:过几天再看|明天再看|稍后再看|回头再看|下次再观察|再观察一下|先记着以后再看|等会儿再确认))",
    re.IGNORECASE,
)


def detect_model_reconsider_intent(raw_model_text: str) -> bool:
    """Detect ONLY explicit model-authored deferred-check phrasing; never fabricates a goal or schedules forced backfill."""
    return bool(_RECONSIDER_LATER_RE.search(raw_model_text or ""))


# ==============================================================================
# Unified Shared Memory Ranking Entrypoint (Item 15 + Mechanism B + Baselines)
# ==============================================================================

def rank_memories_unified(
    candidates: Sequence[dict[str, Any]],
    *,
    query_text: str,
    policy: str,
    history_texts: Sequence[str] = (),
    attention_state: ExperienceAttentionState | None = None,
    top_k: int = 4,
    max_chars: int = 900,
    rng_seed: int = 1315,
) -> dict[str, Any]:
    """Unified side-effect-free ranking over a frozen candidate snapshot.

    Supported policies (all receive ZERO hidden labels / pair IDs / candidate positions):
      - `simple_token_bigram_overlap`: Exact Item 15 simple baseline (distinct EN words + ZH bigrams vs history, equal-prob ties).
      - `cumulative_frequency`: Ranks by `passive_exposures` DESC.
      - `recency_only`: Ranks by `ts` DESC.
      - `shallow_history_idf`: Pure corpus-IDF weighted overlap against aggregated history + query.
      - `mechanism_B_experience_attention`: Separates passive exposure, active choice, and realized outcome weights + IDF query.
    """
    docs = [str(c.get("content", "")) for c in candidates]
    idf = compute_corpus_idf(docs)
    rng = np.random.default_rng(int(rng_seed))

    hist_toks_item15: set[str] = set()
    for ht in history_texts:
        hist_toks_item15.update(tokenize_item15_simple(ht))
    hist_joined = " ".join(history_texts)

    scored: list[tuple[tuple[float, float, int], dict[str, Any], dict[str, Any]]] = []
    for c in candidates:
        txt = str(c.get("content", ""))
        ts = float(c.get("ts", 0.0))
        mid = int(c.get("mem_id", 0))
        acc = float(c.get("access_count", 0))
        dec = float(c.get("decay", 1.0))
        cool = 1.0 / (1.0 + 0.15 * acc)

        if policy == "simple_token_bigram_overlap":
            # Exact Item 15 formula: count distinct overlapping EN words + ZH bigrams; random tie-breaking!
            ov_cnt = float(len(tokenize_item15_simple(txt) & hist_toks_item15))
            tie_noise = float(rng.random())
            sort_key = (-round(ov_cnt, 9), -tie_noise, -mid)
            bd = {"score": ov_cnt, "overlap_count": ov_cnt}
        elif policy == "cumulative_frequency":
            freq = float(c.get("passive_exposures", 1))
            sort_key = (-round(freq, 9), -ts, -mid)
            bd = {"score": freq, "passive_exposures": freq}
        elif policy == "recency_only":
            sort_key = (-ts, 0.0, -mid)
            bd = {"score": ts}
        elif policy == "shallow_history_idf":
            h_sim = idf_weighted_overlap(txt, hist_joined, idf) if hist_joined else 0.0
            q_sim = idf_weighted_overlap(txt, query_text, idf) if query_text else 0.0
            sc = (0.70 * h_sim + 0.30 * q_sim) * dec * cool
            sort_key = (-round(sc, 9), -ts, -mid)
            bd = {"score": round(sc, 6), "hist_idf": round(h_sim, 5), "query_idf": round(q_sim, 5)}
        elif policy == "mechanism_B_experience_attention":
            q_sim = idf_weighted_overlap(txt, query_text, idf) if query_text else 0.0
            att = attention_state.score_text(txt, idf) if attention_state is not None else {"attention_score": 0.0}
            sc = (0.30 * q_sim + 0.70 * float(att["attention_score"])) * dec * cool
            sort_key = (-round(sc, 9), -ts, -mid)
            bd = {"score": round(sc, 6), "query_idf": round(q_sim, 5), **att}
        else:
            raise ValueError(f"Unknown unified policy: {policy}")

        scored.append((sort_key, dict(c), bd))

    scored.sort(key=lambda x: x[0])

    selected: list[dict[str, Any]] = []
    selected_scores: list[dict[str, Any]] = []
    filtered_out: list[dict[str, Any]] = []
    chars = 0
    for rank_idx, (_, row, bd) in enumerate(scored):
        txt = str(row.get("content", ""))
        mid = int(row.get("mem_id", 0))
        if len(selected) >= top_k:
            if rank_idx < top_k + 4:
                filtered_out.append({"mem_id": mid, "reason": "below_top_k", "score": bd.get("score")})
            continue
        if selected and (chars + len(txt) > max_chars):
            filtered_out.append({"mem_id": mid, "reason": "max_chars_exceeded", "score": bd.get("score")})
            continue
        selected.append(row)
        selected_scores.append({"mem_id": mid, "source": str(row.get("source", "")), **bd})
        chars += len(txt)

    return {
        "policy": policy,
        "pool_size": len(candidates),
        "selected": selected,
        "selected_ids": [int(m.get("mem_id", 0)) for m in selected],
        "selected_scores": selected_scores,
        "filtered_out_top": filtered_out,
        "chars_used": chars,
    }
