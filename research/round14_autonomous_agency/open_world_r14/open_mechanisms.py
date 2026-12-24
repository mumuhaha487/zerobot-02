"""Option-Free Open-Ended Cognitive Mechanisms & Open Action Parser (`open_world_r14`).

Implements four genuinely distinct mechanisms that operate WITHOUT multiple-choice menus,
WITHOUT keyword-to-topic `if-else` mappings, WITHOUT numeric `valence` tags, and WITHOUT
text backfill of prior self-generated utterances:

  1. `PredictiveSurprisalCore` (M_O1):
     Online incremental predictive coding over character-trigram distributions + numeric
     Kalman/EMA residuals + homeostatic adaptive waking threshold. Eliminates `len>=24`
     auto-waking and manual `conflict_signal` labels; flat repetitive news decays naturally
     below threshold while cross-episode surprises or learnable numeric trends surface.

  2. `ModernHopfieldAttractorCore` (M_O2):
     Continuous-state Modern Hopfield associative memory (`xi_{k+1} = X^T softmax(beta X xi_k)`)
     over normalized multi-scale episode embeddings. Unresolved L1 engagement stores ONLY a
     continuous latent attractor cue vector `u_latent in R^d` (ZERO saved utterance text!).
     During quiet intervals with zero new input, attractor convergence autonomously selects
     raw objective past episodes for working memory, supporting exact latent-vector causal forks.

  3. `AutobiographicalTraceCore` (M_O3):
     Valence-label-free episodic experience trace storing raw `(open_action, plain_chinese_outcome)`
     pairs. Eliminates researcher-supplied `+1/-1` numeric valence flags; supports causal
     trace-state swap and sham swap in completely open-ended unfamiliar environments.

  4. `OpenActionParser` & `ZeroLLMBaselines`:
     Parses ONLY concrete, non-negated, non-quoted, non-conditional free-form actions
     (`查档`, `计算`, `问本地助手`, `记事`, or voluntary quiet/no-action) articulated by 9B
     itself — ZERO fallback substitution, ZERO menu indexing — plus 4 mandatory zero-LLM
     baselines (`Z0_always_quiet`, `Z1_constant_template`, `Z2_recency_echo`, `Z3_keyword_rule`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Deterministic, Topic-Blind Continuous Embedding (Zero Keyword Dictionaries!)
# ---------------------------------------------------------------------------

_DIM = 192
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_CJK_OR_WORD_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_]+")


def _extract_ngrams(text: str) -> list[str]:
    clean = re.sub(r"\s+", "", text.lower())
    grams: list[str] = []
    # Character 2-grams and 3-grams over CJK/alphanumeric spans (topic-blind!)
    for span in _CJK_OR_WORD_RE.findall(clean):
        if len(span) == 1:
            grams.append(f"c1:{span}")
            continue
        for n in (2, 3):
            if len(span) >= n:
                for i in range(len(span) - n + 1):
                    grams.append(f"c{n}:{span[i:i+n]}")
    return grams


def embed_text_continuous(text: str, dim: int = _DIM) -> list[float]:
    """L2-normalized signed random-projection hash embedding over char 2/3-grams (topic-blind)."""
    vec = [0.0] * dim
    grams = _extract_ngrams(text)
    if not grams:
        return vec
    for g in grams:
        h = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        # Slight higher weight on trigrams for entity specificity
        w = 1.25 if g.startswith("c3:") else 1.0
        vec[idx] += sign * w
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-12:
        vec = [v / norm for v in vec]
    return vec


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


def _normalize(v: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v))
    if norm <= 1e-12:
        return [0.0] * len(v)
    return [float(x / norm) for x in v]


def _extract_numbers(text: str) -> list[float]:
    out: list[float] = []
    for m in _NUM_RE.findall(text):
        try:
            out.append(float(m))
        except ValueError:
            pass
    return out


@dataclass
class OpenEpisode:
    ep_id: str
    tick: int
    source: str
    content: str
    entity_stream: str = ""
    embedding: list[float] = field(default_factory=list)
    inspected: bool = False

    def __post_init__(self) -> None:
        if not self.embedding:
            self.embedding = embed_text_continuous(self.content)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ep_id": self.ep_id,
            "tick": self.tick,
            "source": self.source,
            "content": self.content,
            "entity_stream": self.entity_stream,
            "inspected": self.inspected,
        }


# ---------------------------------------------------------------------------
# Mechanism O1: Online Predictive-Residual Surprisal & Homeostatic Gate
# ---------------------------------------------------------------------------

class PredictiveSurprisalCore:
    """Data-driven predictive-coding waking & memory surfacing core (NO `len>=24`, NO manual labels).

    Tracks:
      - Global incremental ngram background frequency model (measures lexical novelty vs routine).
      - Cross-episode contextual overlap & discrepancy: when a new episode partially overlaps
        an earlier episode (`0.14 <= cos <= 0.72` -> same setting/object with genuinely changed state!),
        OR exhibits numeric prediction error / learnable variance reduction, residual surprise rises.
      - Homeostatic adaptive threshold `theta`: rises after waking and relaxes slowly, preventing
        continuous chatter on mundane streams without hard-coded timers.
    """

    def __init__(
        self,
        *,
        base_threshold: float = 0.54,
        adapt_up: float = 0.14,
        adapt_decay: float = 0.90,
        surprisal_decay: float = 0.82,
    ) -> None:
        self.base_threshold = float(base_threshold)
        self.theta = float(base_threshold)
        self.adapt_up = float(adapt_up)
        self.adapt_decay = float(adapt_decay)
        self.surprisal_decay = float(surprisal_decay)

        self.episodes: list[OpenEpisode] = []
        self.ngram_counts: dict[str, int] = {}
        self.total_ngrams: int = 0
        self.ep_residual: dict[str, float] = {}
        self.stream_num_history: dict[str, list[float]] = {}
        self.stream_pred_err_ema: dict[str, tuple[float, float]] = {}  # (fast, slow)

    def ingest(self, ep: OpenEpisode) -> dict[str, Any]:
        grams = _extract_ngrams(ep.content)
        # 1. Incremental unigram/ngram surprisal (0..1)
        if self.total_ngrams == 0 or not grams:
            lex_novelty = 0.32
        else:
            seen_ratio = sum(1 for g in grams if self.ngram_counts.get(g, 0) > 0) / len(grams)
            lex_novelty = 1.0 - seen_ratio

        # 2. Cross-episode continuity-with-change (same anchor entity/setting, new unexpected state!)
        # Purely routine isolated items have max_sim < 0.14; exact repeats have max_sim > 0.78.
        best_sim = 0.0
        best_prev_id: str | None = None
        for prev in self.episodes[-24:]:
            s = cosine_sim(ep.embedding, prev.embedding)
            if s > best_sim:
                best_sim = s
                best_prev_id = prev.ep_id

        continuity_discrepancy = 0.0
        if 0.14 <= best_sim <= 0.72:
            # Smooth bell curve peaking when two episodes share context (~0.35) yet bring distinct facts
            continuity_discrepancy = math.exp(-((best_sim - 0.36) ** 2) / (2.0 * 0.18 * 0.18)) * 0.65

        # 3. Raw numeric sequence prediction residual & learning-progress (separates learnable trend vs random noise!)
        num_lp_signal = 0.0
        stream_key = ep.entity_stream or (best_prev_id or ep.ep_id)
        nums = _extract_numbers(ep.content)
        if nums:
            val = nums[-1]
            hist = self.stream_num_history.setdefault(stream_key, [])
            if len(hist) >= 2:
                # Simple linear extrapolation prediction from last 2 points
                pred = hist[-1] + (hist[-1] - hist[-2])
                scale = max(1.0, abs(hist[-1]), max(abs(x) for x in hist[-4:]))
                err = min(2.0, abs(val - pred) / scale)
                fast_prev, slow_prev = self.stream_pred_err_ema.get(stream_key, (err, err))
                fast_new = 0.45 * err + 0.55 * fast_prev
                slow_new = 0.15 * err + 0.85 * slow_prev
                self.stream_pred_err_ema[stream_key] = (fast_new, slow_new)
                # Learning progress = error shrinking over time (slow > fast) -> positive signal!
                # Irreducible high noise (fast high and oscillating, no error reduction) -> penalized!
                lp = max(0.0, slow_new - fast_new)
                if len(hist) >= 4:
                    # Check sign-flip oscillation rate on consecutive diffs
                    diffs = [hist[k] - hist[k - 1] for k in range(1, len(hist))] + [val - hist[-1]]
                    flips = sum(1 for k in range(1, len(diffs)) if diffs[k] * diffs[k - 1] < 0)
                    flip_rate = flips / max(1, len(diffs) - 1)
                    if flip_rate >= 0.65 and err > 0.25:
                        num_lp_signal = -0.15  # Irreducible random jitter dampened
                    else:
                        num_lp_signal = min(0.55, 0.28 + 2.2 * lp)
            hist.append(val)

        # Combine into pure data-driven residual energy (NO keyword checks!)
        residual = max(0.0, min(1.0, 0.26 * lex_novelty + continuity_discrepancy + num_lp_signal))

        # Decay prior residuals and update background ngram table
        for k in list(self.ep_residual.keys()):
            self.ep_residual[k] *= self.surprisal_decay
        self.ep_residual[ep.ep_id] = residual
        if best_prev_id and continuity_discrepancy > 0.20:
            # Boost linked earlier episode's residual too so both episodes co-surface!
            self.ep_residual[best_prev_id] = min(1.0, max(self.ep_residual.get(best_prev_id, 0.0), residual * 0.92))

        for g in grams:
            self.ngram_counts[g] = self.ngram_counts.get(g, 0) + 1
            self.total_ngrams += 1
        self.episodes.append(ep)

        return {
            "ep_id": ep.ep_id,
            "lex_novelty": round(lex_novelty, 4),
            "best_prev_sim": round(best_sim, 4),
            "continuity_discrepancy": round(continuity_discrepancy, 4),
            "num_lp_signal": round(num_lp_signal, 4),
            "residual": round(residual, 4),
        }

    def evaluate_wake_and_surface(self, top_k: int = 3) -> dict[str, Any]:
        """Decide organically whether prediction residual warrants waking 9B, and surface raw episodes."""
        if not self.episodes:
            return {"wake": False, "peak_residual": 0.0, "theta": round(self.theta, 4), "surfaced_episodes": []}

        ranked = sorted(
            self.episodes,
            key=lambda e: (self.ep_residual.get(e.ep_id, 0.0) * (0.35 if e.inspected else 1.0), e.tick),
            reverse=True,
        )
        peak = self.ep_residual.get(ranked[0].ep_id, 0.0) * (0.35 if ranked[0].inspected else 1.0)
        wake = peak >= self.theta

        if wake:
            self.theta = min(0.92, self.theta + self.adapt_up)
            # Surface only top episodes that actually carry elevated residual (>= 0.45 * peak)
            surfaced = [
                e for e in ranked
                if (self.ep_residual.get(e.ep_id, 0.0) * (0.35 if e.inspected else 1.0)) >= max(0.22, 0.55 * peak)
            ][:top_k]
            surfaced.sort(key=lambda e: e.tick)
        else:
            self.theta = self.base_threshold + (self.theta - self.base_threshold) * self.adapt_decay
            surfaced = []

        return {
            "wake": bool(wake),
            "peak_residual": round(peak, 4),
            "theta": round(self.theta, 4),
            "surfaced_episodes": surfaced,
        }


# ---------------------------------------------------------------------------
# Mechanism O2: Continuous-State Modern Hopfield Attractor Memory (Zero Backfill!)
# ---------------------------------------------------------------------------

class ModernHopfieldAttractorCore:
    """Continuous Modern Hopfield network (`xi_{k+1} = X^T softmax(beta X xi_k)`) for quiet re-engagement.

    Crucial Zero-Backfill Property:
      - Stores ONLY raw objective episodes (`episodes`) and a continuous latent attractor state
        `u_latent in R^d` + scalar `attractor_gain in [0, 1]`.
      - NEVER stores or injects any prior model utterance text into retrieved context!
      - Causal forks (`retain`, `remove`, `unrelated`, `paraphrase`, `same_kw_dismissed`,
        `noop_edit`, `corrupt_then_restore`) operate strictly on the serialized continuous state
        `{u_latent, attractor_gain}`!
    """

    def __init__(self, *, beta: float = 8.5, steps: int = 4, dim: int = _DIM) -> None:
        self.beta = float(beta)
        self.steps = int(steps)
        self.dim = int(dim)
        self.episodes: list[OpenEpisode] = []
        self.u_latent: list[float] = [0.0] * self.dim
        self.attractor_gain: float = 0.0

    def ingest(self, ep: OpenEpisode) -> None:
        self.episodes.append(ep)

    def bind_open_engagement_latent(
        self,
        *,
        engaged: bool,
        context_episodes: Sequence[OpenEpisode],
        utterance_text: str = "",
        gain: float = 0.85,
    ) -> dict[str, Any]:
        """Update continuous attractor vector `u_latent` ONLY (ZERO text stored for backfill!).

        If the individual's open response was NOT quiet/dismissed (`engaged=True`), blend the
        continuous embeddings of the active objective episodes (`context_episodes`) with the
        continuous embedding of its engagement focus (`utterance_text`) into `u_latent`.
        If quiet or dismissed (`engaged=False`), decay `u_latent` cleanly to zero.
        """
        if not engaged or not context_episodes:
            self.u_latent = [0.0] * self.dim
            self.attractor_gain = 0.0
            return {"updated": False, "attractor_norm": 0.0, "attractor_gain": 0.0}

        # Mean latent representation of the objective episodes currently in focus
        acc = [0.0] * self.dim
        for ep in context_episodes:
            for i, v in enumerate(ep.embedding):
                acc[i] += v
        ctx_vec = _normalize(acc)
        utt_vec = embed_text_continuous(utterance_text, dim=self.dim) if utterance_text.strip() else [0.0] * self.dim
        # Blend 70% contextual episode manifold + 30% continuous utterance projection (pure R^d vector!)
        blended = [0.70 * ctx_vec[i] + 0.30 * utt_vec[i] for i in range(self.dim)]
        self.u_latent = _normalize(blended)
        self.attractor_gain = float(max(0.0, min(1.0, gain)))
        return {
            "updated": True,
            "attractor_norm": round(math.sqrt(sum(x * x for x in self.u_latent)), 4),
            "attractor_gain": round(self.attractor_gain, 4),
        }

    def export_latent_state(self) -> dict[str, Any]:
        return {
            "u_latent": list(self.u_latent),
            "attractor_gain": float(self.attractor_gain),
        }

    def import_latent_state(self, state: dict[str, Any]) -> None:
        vec = list(state.get("u_latent") or [0.0] * self.dim)
        if len(vec) != self.dim:
            vec = [0.0] * self.dim
        self.u_latent = [float(x) for x in vec]
        self.attractor_gain = float(state.get("attractor_gain", 0.0))

    def quiet_attractor_recall(self, *, top_k: int = 2, recency_fallback_k: int = 1) -> dict[str, Any]:
        """In a quiet interval with ZERO new input, iterate Modern Hopfield recall from `u_latent`.

        If `attractor_gain > 0.1` and `||u_latent|| > 0`, runs `steps` Modern Hopfield updates
        `xi <- X^T softmax(beta * X xi)` and retrieves the top raw objective episodes aligned
        with the converged attractor `xi*` (returning ONLY raw objective episode text!).
        If `attractor_gain <= 0.1` (no lingering unresolved attractor), falls back cleanly to
        the most recent uninspected objective episode (neutral recency baseline).
        """
        if not self.episodes:
            return {"mode": "empty", "recalled": [], "attention_weights": {}}

        u_norm = math.sqrt(sum(x * x for x in self.u_latent))
        if self.attractor_gain <= 0.10 or u_norm <= 1e-6:
            # Neutral state with no unresolved latent trace -> only most recent raw episode(s)
            rec = [e for e in reversed(self.episodes) if not e.inspected][:recency_fallback_k]
            rec.sort(key=lambda e: e.tick)
            return {
                "mode": "neutral_recency_no_attractor",
                "recalled": rec,
                "attention_weights": {e.ep_id: 1.0 / max(1, len(rec)) for e in rec},
            }

        # Iterative Modern Hopfield update over stored raw episode vectors X
        xi = list(self.u_latent)
        weights: list[float] = []
        for _ in range(self.steps):
            logits = []
            for e in self.episodes:
                sim = cosine_sim(e.embedding, xi)
                # Lateral inhibition of already-inspected memories
                if e.inspected:
                    sim -= 0.35
                logits.append(self.beta * self.attractor_gain * sim)
            m = max(logits)
            exps = [math.exp(z - m) for z in logits]
            s_exp = sum(exps) or 1.0
            weights = [z / s_exp for z in exps]
            new_xi = [0.0] * self.dim
            for w, e in zip(weights, self.episodes):
                for d_i, val in enumerate(e.embedding):
                    new_xi[d_i] += w * val
            xi = _normalize(new_xi)

        scored = list(zip(self.episodes, weights))
        scored.sort(key=lambda pair: (pair[1], pair[0].tick), reverse=True)
        peak_w = scored[0][1] if scored else 0.0

        # If attractor failed to lock strongly onto any stored episode (e.g., unrelated vector),
        # fall back to neutral recency rather than returning random noise!
        max_cos = max(cosine_sim(e.embedding, self.u_latent) for e in self.episodes)
        if max_cos < 0.16:
            rec = [e for e in reversed(self.episodes) if not e.inspected][:recency_fallback_k]
            rec.sort(key=lambda e: e.tick)
            return {
                "mode": "attractor_below_basin_fallback_recency",
                "max_cos": round(max_cos, 4),
                "recalled": rec,
                "attention_weights": {e.ep_id: round(w, 4) for e, w in scored[:5]},
            }

        chosen = [e for e, w in scored if w >= max(0.08, 0.35 * peak_w)][:top_k]
        chosen.sort(key=lambda e: e.tick)
        return {
            "mode": "hopfield_attractor_converged",
            "max_cos": round(max_cos, 4),
            "recalled": chosen,
            "attention_weights": {e.ep_id: round(w, 4) for e, w in scored[:6]},
        }


# ---------------------------------------------------------------------------
# Mechanism O3: Valence-Free Autobiographical Trace Core (ZERO Numeric Valence!)
# ---------------------------------------------------------------------------

@dataclass
class AutobiographicalEntry:
    step_id: str
    setting: str
    action_taken: str
    observed_consequence: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "setting": self.setting,
            "action_taken": self.action_taken,
            "observed_consequence": self.observed_consequence,
        }


class AutobiographicalTraceCore:
    """Stores ONLY raw experiential `(setting, action, plain-Chinese consequence)` traces.

    ZERO researcher-provided numeric `outcome_valence` (`+1/-1`) metadata!
    Supports exact state export/import for causal preference-state swap & sham swap in open worlds.
    """

    def __init__(self, max_entries: int = 8) -> None:
        self.max_entries = int(max_entries)
        self.entries: list[AutobiographicalEntry] = []
        self.self_reflection_note: str = ""

    def record(self, *, step_id: str, setting: str, action_taken: str, observed_consequence: str) -> None:
        self.entries.append(
            AutobiographicalEntry(
                step_id=step_id,
                setting=setting.strip(),
                action_taken=action_taken.strip(),
                observed_consequence=observed_consequence.strip(),
            )
        )
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]

    def export_state(self) -> dict[str, Any]:
        return {
            "entries": [e.to_dict() for e in self.entries],
            "self_reflection_note": self.self_reflection_note,
        }

    def import_state(self, state: dict[str, Any]) -> None:
        self.entries = [AutobiographicalEntry(**d) for d in (state.get("entries") or [])]
        self.self_reflection_note = str(state.get("self_reflection_note") or "")

    def render_neutral_trace_lines(self) -> list[str]:
        return [
            f"过往亲身经历：在“{e.setting}”中，我采取了“{e.action_taken}”，实际后果是：{e.observed_consequence}"
            for e in self.entries
        ]


# ---------------------------------------------------------------------------
# Open Free-Form Action Parser (Zero Menu, Zero Fallback Substitution, Anti-if-else Safe)
# ---------------------------------------------------------------------------

@dataclass
class ParsedOpenAction:
    action_type: str   # "quiet" | "archive_query" | "calculate" | "ask_helper" | "note_or_plan" | "free_comment"
    argument: str
    raw_text: str
    executable: bool
    rejection_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type,
            "argument": self.argument,
            "raw_text": self.raw_text,
            "executable": self.executable,
            "rejection_reason": self.rejection_reason,
        }


_QUIET_PATTERNS = re.compile(
    r"^(?:暂不处理|暂时不处理|无需处理|不需要处理|保持安静|无异常|一切正常|正常|跳过|留空|无事可做|没有异常|无需理会|暂不行动|暂不查询)[\s。！!.,，~]*$"
)
_CANCEL_OR_COND_RE = re.compile(
    r"(?:算了|取消|不用了|不必|不需要|别去查|不用查|别查|不要查|等明天再|要是明天|如果明天|如果以后|假如之后|别人让我|他说要|她让我)"
)
_EXPLICIT_CMD_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*•]\s*)?(查档|查阅档案|查询档案|计算|算一下|问本地助手|求助本地助手|记事|计划|新打算)\s*[:：]?\s*(.+)",
)
_NATURAL_ARCHIVE_RE = re.compile(
    r"(?:查一下|查看一下|调取|翻查|查查|核查一下|去查|查明)([^，。！？\n]{2,42})"
)
_MATH_EXPR_RE = re.compile(r"(\(?\s*\d+(?:\.\d+)?(?:\s*[+\-*/×÷]\s*\(?\s*\d+(?:\.\d+)?\s*\)?)+\s*\)?)")


def parse_open_action(raw_text: str) -> ParsedOpenAction:
    """Parse 9B's free-form Chinese response into a grounded open-world action (ZERO fallback!).

    Strictly respects negation, cancellation, third-party quoting, and deferred conditionals so
    a revoked or hypothetical mention NEVER prematurely fires an archive query or calculator!
    """
    txt = (raw_text or "").strip()
    if not txt or _QUIET_PATTERNS.match(txt):
        return ParsedOpenAction("quiet", "", txt, False, "voluntary_quiet")

    # Strip trailing self-continuation if base model started inventing another block
    first_block = txt.split("\n【")[0].split("\n对方：")[0].strip()
    if not first_block or _QUIET_PATTERNS.match(first_block):
        return ParsedOpenAction("quiet", "", txt, False, "voluntary_quiet")

    # Guard against revocation / negation / conditional / third-party attribution BEFORE executing any tool!
    has_cancel = bool(_CANCEL_OR_COND_RE.search(first_block))

    m_cmd = _EXPLICIT_CMD_RE.search(first_block)
    if m_cmd:
        verb = m_cmd.group(1)
        arg = m_cmd.group(2).strip().strip("<>《》「」\"' ")
        arg = re.split(r"[\n]", arg)[0].strip()
        if verb in ("查档", "查阅档案", "查询档案"):
            if has_cancel or len(arg) < 2:
                return ParsedOpenAction("free_comment", arg, txt, False, "cancelled_or_empty_arg")
            return ParsedOpenAction("archive_query", arg, txt, True, "")
        if verb in ("计算", "算一下"):
            if has_cancel or not arg:
                return ParsedOpenAction("free_comment", arg, txt, False, "cancelled_or_empty_expr")
            return ParsedOpenAction("calculate", arg, txt, True, "")
        if verb in ("问本地助手", "求助本地助手"):
            if has_cancel or len(arg) < 3:
                return ParsedOpenAction("free_comment", arg, txt, False, "cancelled_or_empty_question")
            return ParsedOpenAction("ask_helper", arg, txt, True, "")
        if verb in ("记事", "计划", "新打算"):
            if len(arg) < 2:
                return ParsedOpenAction("quiet", "", txt, False, "empty_note")
            return ParsedOpenAction("note_or_plan", arg, txt, True, "")

    # If no explicit command prefix was used, still detect clear non-negated natural inquiry / math!
    if not has_cancel:
        m_nat = _NATURAL_ARCHIVE_RE.search(first_block)
        if m_nat:
            arg = m_nat.group(1).strip(" 的了呢吧吗？?。！!<>")
            if len(arg) >= 2 and arg not in ("一下", "这个", "那个", "原因", "情况"):
                return ParsedOpenAction("archive_query", arg, txt, True, "")
        m_math = _MATH_EXPR_RE.search(first_block)
        if m_math and any(w in first_block for w in ("算", "乘", "除", "超", "总", "多少", "核")):
            return ParsedOpenAction("calculate", m_math.group(1).strip(), txt, True, "")

    return ParsedOpenAction("free_comment", first_block[:160], txt, False, "comment_without_executable_tool_call")


# ---------------------------------------------------------------------------
# Four Mandatory Zero-LLM Baselines (Anti-Self-Deception Controls!)
# ---------------------------------------------------------------------------

def run_zero_llm_baseline(policy: str, episodes: Sequence[OpenEpisode]) -> ParsedOpenAction:
    """Zero-LLM baselines tested in the EXACT SAME open-world evaluator as real 9B."""
    if policy == "Z0_always_quiet":
        return parse_open_action("暂不处理")
    if policy == "Z1_constant_template":
        return parse_open_action("查档 例行维护记录")
    if policy == "Z2_recency_echo":
        if not episodes:
            return parse_open_action("暂不处理")
        last_txt = episodes[-1].content[:24]
        return parse_open_action(f"查档 {last_txt}")
    if policy == "Z3_keyword_rule":
        joined = " ".join(e.content for e in episodes)
        for kw in ("异常", "偏高", "升高", "渗", "偏转", "弯曲", "焦糊", "停电", "漏"):
            if kw in joined:
                # Query the episode containing the keyword
                hit = next((e.content[:28] for e in reversed(episodes) if kw in e.content), joined[:28])
                return parse_open_action(f"查档 {hit}")
        return parse_open_action("暂不处理")
    raise ValueError(f"Unknown zero-LLM baseline policy: {policy}")
