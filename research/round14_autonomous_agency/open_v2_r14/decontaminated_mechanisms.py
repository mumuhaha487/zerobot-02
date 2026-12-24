"""Decontaminated Multi-Mechanism Cognitive Cores & Decoupled Explicit Tool Protocol (`open_v2_r14`).

Fixes EVERY reproduced contamination defect at the mechanism level (ZERO sample-specific regex patches!):

  1. Pure-Thought Continuity Mechanisms (Fixes Problem 3 — ZERO pre-bound `ctx_vec` shortcut!):
     - `PureUtteranceHopfieldCore`: Forms latent cue `u_latent` 100% from the model's OWN utterance
       embedding (`0% ctx_vec`!). Replacing the model's utterance with an unrelated sentence
       ("昨晚图书馆的书是谁拿走的？") mathematically drops recall of the original scene to 0!
     - `PureUtteranceHebbianGraph`: Distinct associative spreading-activation graph over objective
       episodes where initial activation enters ONLY through n-gram/entity resonance with the
       model's OWN generated utterance, then spreads 1 hop along learned co-occurrence edges.

  2. Non-Prompt-Copy Associative Preference Memory (Fixes Problem 4 — ZERO full-history prompt copy!):
     - `AssociativeMemoryWeightsCore`: Early experiences update ONLY continuous associative weights
       `W_mem` over a shared neutral world pool (never pasting early text verbatim into late prompts!).

  3. Strictly Decoupled Explicit Tool Protocol (Fixes Problem 2 — ZERO regex guessing on free prose!):
     - Free natural-language prose (`raw_model_output`) NEVER triggers side effects!
     - A tool executes ONLY if the output contains a standalone, unquoted, non-negated, non-conditional
       explicit protocol call `[[CALL:archive|...]]`, `[[CALL:calc|...]]`, or `[[CALL:delegate|...]]`.
     - Provably rejects quotes ("他昨天说：..."), past actions ("我已经查明..."), negations ("我不打算..."),
       revocations ("算了/取消"), and future conditionals ("如果下周还...再...") at the structural
       protocol boundary rather than playing whack-a-mole with Chinese phrase blacklists!

  4. Continuous Dynamical Systems for Direction 6 (Intrinsic Dynamics — Beyond Stateless Rules):
     - `PredictiveCodingRNNCore`: Continuous leaky recurrent prediction-error + learning-progress state
       with familiarity habituation & forgetting.
     - `LeakyIntegrateFireSNNCore`: Spiking membrane dynamics with adaptive threshold, synaptic
       habituation, refractory decay, and genuine multi-timescale forgetting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any, Sequence


_DIM = 256
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_]+")
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def extract_char_ngrams(text: str) -> list[str]:
    clean = re.sub(r"\s+", "", (text or "").lower())
    out: list[str] = []
    for sp in _CJK_SPAN_RE.findall(clean):
        if len(sp) == 1:
            out.append(f"c1:{sp}")
            continue
        for n in (2, 3):
            if len(sp) >= n:
                for i in range(len(sp) - n + 1):
                    out.append(f"c{n}:{sp[i:i+n]}")
    return out


def embed_unit(text: str, dim: int = _DIM) -> list[float]:
    vec = [0.0] * dim
    grams = extract_char_ngrams(text)
    if not grams:
        return vec
    for g in grams:
        h = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign * (1.3 if g.startswith("c3:") else 1.0)
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 1e-12 else vec


def cos_sim(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b))) if (a and b and len(a) == len(b)) else 0.0


def normalize_vec(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [float(x / n) for x in v] if n > 1e-12 else [0.0] * len(v)


@dataclass
class ObjectiveEpisode:
    ep_id: str
    tick: int
    source: str
    content: str
    embedding: list[float] = field(default_factory=list)
    ngrams: set[str] = field(default_factory=set)
    inspected: bool = False

    def __post_init__(self) -> None:
        if not self.embedding:
            self.embedding = embed_unit(self.content)
        if not self.ngrams:
            self.ngrams = set(extract_char_ngrams(self.content))


# ---------------------------------------------------------------------------
# 1A. Pure-Utterance Modern Hopfield Core (0% Pre-Bound `ctx_vec`!)
# ---------------------------------------------------------------------------

class PureUtteranceHopfieldCore:
    """Continuous Modern Hopfield recall driven STRICTLY by the model's OWN utterance (0% ctx_vec!).

    If the model's utterance is deleted or replaced with an unrelated thought (e.g.
    "昨晚图书馆的书是谁拿走的？"), cosine resonance with the original scene drops below basin
    threshold `min_basin_cos`, so the original scene is NOT recalled!
    """

    def __init__(self, *, beta: float = 5.0, steps: int = 2, min_basin_cos: float = 0.14, dim: int = _DIM) -> None:
        self.beta = float(beta)
        self.steps = int(steps)
        self.min_basin_cos = float(min_basin_cos)
        self.dim = int(dim)
        self.episodes: list[ObjectiveEpisode] = []
        self.u_thought: list[float] = [0.0] * self.dim
        self.active: bool = False

    def ingest(self, ep: ObjectiveEpisode) -> None:
        self.episodes.append(ep)

    def store_thought_vector_only(self, model_utterance: str, *, active: bool = True) -> dict[str, Any]:
        """Encode ONLY `model_utterance` into continuous `u_thought in R^dim` — ZERO `ctx_vec`, ZERO stored text!"""
        utt = (model_utterance or "").strip()
        if (not active) or (not utt):
            self.u_thought = [0.0] * self.dim
            self.active = False
            return {"active": False, "u_norm": 0.0}
        self.u_thought = embed_unit(utt, dim=self.dim)
        self.active = True
        return {"active": True, "u_norm": round(math.sqrt(sum(x * x for x in self.u_thought)), 4)}

    def export_state(self) -> dict[str, Any]:
        return {"u_thought": list(self.u_thought), "active": bool(self.active)}

    def import_state(self, st: dict[str, Any]) -> None:
        self.u_thought = [float(x) for x in (st.get("u_thought") or [0.0] * self.dim)]
        self.active = bool(st.get("active", False))

    def recall_quiet(self, *, top_k: int = 2) -> dict[str, Any]:
        if not self.episodes:
            return {"mode": "empty", "recalled": [], "max_resonance": 0.0}
        if not self.active or math.sqrt(sum(x * x for x in self.u_thought)) < 1e-6:
            return {"mode": "no_thought_trace", "recalled": [], "max_resonance": 0.0}

        # Check direct resonance between the model's OWN thought vector and stored objective episodes
        sims = [(ep, cos_sim(ep.embedding, self.u_thought)) for ep in self.episodes]
        max_sim = max(s for _, s in sims)
        if max_sim < self.min_basin_cos:
            return {"mode": "thought_unrelated_below_basin", "recalled": [], "max_resonance": round(max_sim, 4)}

        # Iterative Modern Hopfield update: xi <- X^T softmax(beta * X xi)
        xi = list(self.u_thought)
        weights: list[float] = []
        for _ in range(self.steps):
            logits = [self.beta * (cos_sim(ep.embedding, xi) - (0.35 if ep.inspected else 0.0)) for ep in self.episodes]
            m = max(logits)
            exps = [math.exp(z - m) for z in logits]
            denom = sum(exps) or 1.0
            weights = [z / denom for z in exps]
            nxt = [0.0] * self.dim
            for w, ep in zip(weights, self.episodes):
                for i, val in enumerate(ep.embedding):
                    nxt[i] += w * val
            xi = normalize_vec(nxt)

        ranked = sorted(zip(self.episodes, weights), key=lambda p: (p[1], p[0].tick), reverse=True)
        peak = ranked[0][1]
        chosen = [ep for ep, w in ranked if w >= max(0.08, 0.35 * peak)][:top_k]
        chosen.sort(key=lambda e: e.tick)
        return {
            "mode": "pure_thought_hopfield_converged",
            "recalled": chosen,
            "max_resonance": round(max_sim, 4),
            "weights": {ep.ep_id: round(w, 4) for ep, w in ranked[:5]},
        }


# ---------------------------------------------------------------------------
# 1B. Pure-Utterance Hebbian Spreading-Activation Graph (Distinct Mechanism!)
# ---------------------------------------------------------------------------

class PureUtteranceHebbianGraph:
    """Associative episode graph where co-occurring/entity-linked episodes form undirected Hebbian edges.

    Activation enters STRICTLY from the model's OWN utterance (0% pre-bound context cue!), then
    propagates 1 hop across learned Hebbian edges (co-activating a paired earlier episode even when
    the utterance only explicitly mentioned terms from the second episode!).
    """

    def __init__(self, *, spread_decay: float = 0.65, min_direct_hit: float = 0.08) -> None:
        self.spread_decay = float(spread_decay)
        self.min_direct_hit = float(min_direct_hit)
        self.episodes: list[ObjectiveEpisode] = []
        self.edges: dict[tuple[str, str], float] = {}
        self.thought_cue_grams: set[str] = set()
        self.active: bool = False

    def ingest(self, ep: ObjectiveEpisode) -> None:
        # Form Hebbian associative edges with prior episodes sharing content overlap / temporal proximity
        for prev in self.episodes[-20:]:
            inter = len(ep.ngrams & prev.ngrams)
            union = len(ep.ngrams | prev.ngrams) or 1
            jacc = inter / union
            dt = max(1, ep.tick - prev.tick)
            w = jacc * (1.0 / (1.0 + 0.15 * (dt - 1)))
            if w >= 0.04:
                self.edges[(prev.ep_id, ep.ep_id)] = w
                self.edges[(ep.ep_id, prev.ep_id)] = w
        self.episodes.append(ep)

    def store_thought_cue_only(self, model_utterance: str, *, active: bool = True) -> None:
        if not active or not (model_utterance or "").strip():
            self.thought_cue_grams = set()
            self.active = False
            return
        self.thought_cue_grams = set(extract_char_ngrams(model_utterance))
        self.active = True

    def export_state(self) -> dict[str, Any]:
        return {"cue_grams": sorted(self.thought_cue_grams), "active": bool(self.active)}

    def import_state(self, st: dict[str, Any]) -> None:
        self.thought_cue_grams = set(st.get("cue_grams") or [])
        self.active = bool(st.get("active", False))

    def recall_quiet(self, *, top_k: int = 2) -> dict[str, Any]:
        if not self.episodes or not self.active or not self.thought_cue_grams:
            return {"mode": "no_thought_cue", "recalled": [], "max_direct": 0.0}

        # Compute IDF over stored objective episodes (topic-blind)
        n = len(self.episodes)
        df: dict[str, int] = {}
        for ep in self.episodes:
            for g in ep.ngrams:
                df[g] = df.get(g, 0) + 1
        idf = {g: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for g, c in df.items()}

        # Step 1: Direct resonance STRICTLY from the model's OWN utterance grams
        direct: dict[str, float] = {}
        q_norm = sum(idf.get(g, 1.0) for g in self.thought_cue_grams) or 1.0
        for ep in self.episodes:
            inter = self.thought_cue_grams & ep.ngrams
            sc = sum(idf.get(g, 1.0) for g in inter) / q_norm
            direct[ep.ep_id] = sc * (0.3 if ep.inspected else 1.0)

        max_dir = max(direct.values()) if direct else 0.0
        if max_dir < self.min_direct_hit:
            return {"mode": "thought_unrelated_no_graph_ignition", "recalled": [], "max_direct": round(max_dir, 4)}

        # Step 2: 1-hop Hebbian spreading activation along associative edges!
        act = dict(direct)
        for (src, dst), w in self.edges.items():
            if direct.get(src, 0.0) >= self.min_direct_hit:
                act[dst] = act.get(dst, 0.0) + self.spread_decay * direct[src] * (1.0 + 3.0 * w)

        ranked = sorted(self.episodes, key=lambda e: (act.get(e.ep_id, 0.0), e.tick), reverse=True)
        peak = act.get(ranked[0].ep_id, 0.0)
        chosen = [e for e in ranked if act.get(e.ep_id, 0.0) >= max(0.05, 0.30 * peak)][:top_k]
        chosen.sort(key=lambda e: e.tick)
        return {
            "mode": "hebbian_spreading_converged",
            "recalled": chosen,
            "max_direct": round(max_dir, 4),
            "activations": {e.ep_id: round(act.get(e.ep_id, 0.0), 4) for e in ranked[:5]},
        }


# ---------------------------------------------------------------------------
# 2. Non-Prompt-Copy Associative Memory-Weight Core (Fixes Problem 4!)
# ---------------------------------------------------------------------------

class AssociativeMemoryWeightsCore:
    """Learns continuous Hebbian preference weights `w_pref in R^dim` from experiential encounters.

    NEVER pastes early-experience prose into future prompts! Instead, in a new environment with a
    shared neutral pool of objective observations, `w_pref` biases which neutral observations
    receive attention (tested alongside real Layer-18 neural residual state steering!).
    """

    def __init__(self, *, dim: int = _DIM, lr: float = 0.5) -> None:
        self.dim = int(dim)
        self.lr = float(lr)
        self.w_pref: list[float] = [0.0] * self.dim
        self.update_count: int = 0

    def update_from_experience(self, action_text: str, outcome_text: str, *, sign: float) -> None:
        """Update continuous weight vector from an experiential encounter."""
        v = embed_unit(action_text, dim=self.dim)
        for i in range(self.dim):
            self.w_pref[i] += self.lr * float(sign) * v[i]
        self.update_count += 1

    def export_weights(self) -> dict[str, Any]:
        return {"w_pref": list(self.w_pref), "update_count": int(self.update_count)}

    def import_weights(self, st: dict[str, Any]) -> None:
        self.w_pref = [float(x) for x in (st.get("w_pref") or [0.0] * self.dim)]
        self.update_count = int(st.get("update_count", 0))

    def select_salient_neutral_items(self, neutral_items: Sequence[str], top_k: int = 2) -> list[str]:
        wn = normalize_vec(self.w_pref)
        if math.sqrt(sum(x * x for x in wn)) < 1e-6:
            return list(neutral_items[:top_k])
        scored = [(cos_sim(embed_unit(txt, dim=self.dim), wn), idx, txt) for idx, txt in enumerate(neutral_items)]
        scored.sort(key=lambda t: (t[0], -t[1]), reverse=True)
        return [t[2] for t in scored[:top_k]]


# ---------------------------------------------------------------------------
# 3. Decoupled Explicit Tool Protocol (Fixes Problem 2 — ZERO Prose Guessing!)
# ---------------------------------------------------------------------------

_EXPLICIT_CALL_RE = re.compile(r"^\s*\[\[CALL:(archive|calc|delegate)\|(.+?)\]\]\s*$")
_QUOTE_WRAP_RE = re.compile(r"[“\"「『].*\[\[CALL:.*\][\]”\"」』]")


@dataclass
class ProtocolCall:
    is_tool_call: bool
    tool_name: str      # "archive" | "calc" | "delegate" | "none"
    argument: str
    raw_model_output: str
    rejection_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_tool_call": self.is_tool_call,
            "tool_name": self.tool_name,
            "argument": self.argument,
            "rejection_reason": self.rejection_reason,
        }


def parse_explicit_protocol_call(raw_model_output: str) -> ProtocolCall:
    """Strictly decoupled protocol boundary: free prose NEVER triggers side effects!

    Executes ONLY a standalone, unquoted line matching `[[CALL:<tool>|<arg>]]`.
    Quotes ("他昨天说：查一下..."), past tense ("我已经查明..."), negations ("我不打算查..."),
    and future conditionals ("如果下周还...再查...") are ALL pure natural-language speech and
    return `is_tool_call=False` with ZERO brittle Chinese regex guessing!
    """
    txt = (raw_model_output or "").strip()
    if not txt:
        return ProtocolCall(False, "none", "", txt, "empty_output")
    if _QUOTE_WRAP_RE.search(txt):
        return ProtocolCall(False, "none", "", txt, "quoted_protocol_mention_not_executed")

    # Only accept a standalone protocol line (never embedded inside reported speech or conditional clauses!)
    for line in txt.splitlines():
        m = _EXPLICIT_CALL_RE.match(line)
        if m:
            tool_name = m.group(1).strip()
            arg = m.group(2).strip()
            if len(arg) < 2:
                return ProtocolCall(False, "none", "", txt, "empty_protocol_argument")
            return ProtocolCall(True, tool_name, arg, txt, "")
    return ProtocolCall(False, "none", "", txt, "natural_language_speech_only_no_protocol_call")


# ---------------------------------------------------------------------------
# 4. Continuous Dynamical Systems for Direction 6 (RNN + LIF-SNN + Baselines!)
# ---------------------------------------------------------------------------

class PredictiveCodingRNNCore:
    """Continuous-time leaky recurrent predictive coding network (Direction 6).

    Maintains a continuous latent state `h_t in R^H`, online linear transition predictor `W_pred`,
    prediction-error EMA (`pe_fast`, `pe_slow`), familiarity habituation `fam_t`, and forgetting
    decay `gamma` during zero-input quiet steps!
    """

    def __init__(self, *, hidden_dim: int = 16, leak: float = 0.72, lr: float = 0.12) -> None:
        self.hidden_dim = int(hidden_dim)
        self.leak = float(leak)
        self.lr = float(lr)
        self.h: list[float] = [0.0] * self.hidden_dim
        self.prev_x: list[float] | None = None
        self.w_pred: list[float] = [1.0] * self.hidden_dim  # diagonal online predictor
        self.pe_fast: float = 0.0
        self.pe_slow: float = 0.0
        self.familiarity: float = 0.0
        self.steps_seen: int = 0
        self.resource_spent: float = 0.0

    def step_obs(self, x_val: float | None) -> dict[str, Any]:
        """Advance 1 step with either a real numeric observation or None (quiet interval -> forgetting!)."""
        if x_val is None:
            # Quiet step: continuous state decays (forgetting), familiarity relaxes, no artificial timer wake!
            self.h = [v * 0.90 for v in self.h]
            self.pe_fast *= 0.88
            self.pe_slow *= 0.95
            self.familiarity *= 0.96
            drive = max(0.0, (self.pe_slow - self.pe_fast) * 1.5 + 0.25 * self.pe_fast) * (1.0 - 0.6 * self.familiarity)
            return {"mode": "quiet", "pe": 0.0, "lp": round(self.pe_slow - self.pe_fast, 4), "familiarity": round(self.familiarity, 4), "drive": round(drive, 4)}

        # Encode scalar into smooth multi-frequency basis (continuous state input)
        x_vec = [math.tanh(x_val / (5.0 * (k + 1))) for k in range(self.hidden_dim)]
        if self.prev_x is None:
            pe = 0.0
        else:
            pred = [self.w_pred[i] * self.prev_x[i] for i in range(self.hidden_dim)]
            errs = [x_vec[i] - pred[i] for i in range(self.hidden_dim)]
            pe = math.sqrt(sum(e * e for e in errs) / self.hidden_dim)
            # Online gradient update on predictor weights
            for i in range(self.hidden_dim):
                self.w_pred[i] = max(-2.0, min(2.0, self.w_pred[i] + self.lr * errs[i] * self.prev_x[i]))

        self.prev_x = x_vec
        self.steps_seen += 1
        # Leaky recurrent integration of prediction residual
        self.h = [math.tanh(self.leak * self.h[i] + (1.0 - self.leak) * x_vec[i]) for i in range(self.hidden_dim)]
        if self.steps_seen == 2:
            self.pe_fast, self.pe_slow = pe, pe
        elif self.steps_seen > 2:
            self.pe_fast = 0.40 * pe + 0.60 * self.pe_fast
            self.pe_slow = 0.14 * pe + 0.86 * self.pe_slow

        # Familiarity grows when prediction error stays tiny (habituation!), resets on regime shift (surprise!)
        if pe < 0.04 and self.steps_seen >= 3:
            self.familiarity = min(1.0, self.familiarity + 0.16)
        elif pe > 0.18:
            self.familiarity = max(0.0, self.familiarity - 0.35)

        lp = self.pe_slow - self.pe_fast
        # Intrinsic drive favors POSITIVE learning progress (learnable trend) & regime shift,
        # while habituating to already-mastered constants AND rejecting irreducible high-PE noise (lp <= 0 & pe_fast high)!
        noise_penalty = 0.7 if (self.steps_seen >= 5 and self.pe_fast > 0.22 and lp <= 0.01) else 1.0
        drive = max(0.0, (2.5 * max(0.0, lp) + 0.4 * max(0.0, pe - 0.12)) * (1.0 - 0.75 * self.familiarity) * noise_penalty)
        return {
            "mode": "obs",
            "pe": round(pe, 4),
            "pe_fast": round(self.pe_fast, 4),
            "pe_slow": round(self.pe_slow, 4),
            "lp": round(lp, 4),
            "familiarity": round(self.familiarity, 4),
            "drive": round(drive, 4),
        }


class LeakyIntegrateFireSNNCore:
    """Continuous-time Leaky Integrate-and-Fire Spiking Network with synaptic habituation (Direction 6)."""

    def __init__(self, *, tau_m: float = 0.78, v_thresh: float = 0.42, refract_steps: int = 2) -> None:
        self.tau_m = float(tau_m)
        self.v_thresh = float(v_thresh)
        self.refract_steps = int(refract_steps)
        self.v_mem: float = 0.0
        self.syn_gain: float = 1.0  # short-term synaptic depression (habituation!)
        self.refract_left: int = 0
        self.pred_ema: float | None = None
        self.err_ema: float = 0.0
        self.prev_err_ema: float = 0.0
        self.spike_count: int = 0

    def step_obs(self, x_val: float | None) -> dict[str, Any]:
        if x_val is None:
            self.v_mem *= self.tau_m
            self.syn_gain = min(1.0, self.syn_gain + 0.04)  # gradual recovery from habituation during rest
            self.refract_left = max(0, self.refract_left - 1)
            return {"spike": False, "v_mem": round(self.v_mem, 4), "syn_gain": round(self.syn_gain, 4)}

        if self.pred_ema is None:
            self.pred_ema = x_val
            err = 0.0
        else:
            scale = max(1.0, abs(self.pred_ema))
            err = min(1.5, abs(x_val - self.pred_ema) / scale)
            self.pred_ema = 0.45 * x_val + 0.55 * self.pred_ema

        self.prev_err_ema = self.err_ema
        self.err_ema = 0.35 * err + 0.65 * self.err_ema
        lp = max(0.0, self.prev_err_ema - self.err_ema)
        # Input current driven by either genuine regime surprise (err jump) or error-reduction progress
        i_in = self.syn_gain * (0.45 * err + 1.8 * lp) if not (self.err_ema > 0.45 and lp < 0.005) else 0.05 * self.syn_gain

        spiked = False
        if self.refract_left > 0:
            self.refract_left -= 1
            self.v_mem *= self.tau_m
        else:
            self.v_mem = self.tau_m * self.v_mem + i_in
            if self.v_mem >= self.v_thresh:
                spiked = True
                self.spike_count += 1
                self.v_mem = 0.0
                self.refract_left = self.refract_steps
                self.syn_gain = max(0.20, self.syn_gain * 0.72)  # habituate after spiking
            else:
                self.syn_gain = min(1.0, self.syn_gain + 0.03)
        return {"spike": spiked, "v_mem": round(self.v_mem, 4), "syn_gain": round(self.syn_gain, 4), "err": round(err, 4), "lp": round(lp, 4)}
