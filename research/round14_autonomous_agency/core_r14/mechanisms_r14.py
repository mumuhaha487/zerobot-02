"""Three Mechanistically Distinct Anti-if-else Cognitive Architectures + Equal-Resource Simple Baselines (R14).

All mechanisms operate under ONE unified zero-label interface:
  - ZERO visibility of env_id, pair_id, branch labels, option ground truth, or ability ground truth.
  - ZERO hardcoded keyword->action mappings, ZERO forced winner pinning, ZERO fixed-cron faked agency.
  - Strictly clean serializable `preference_state` / `internal_state` so causal swap & sham-swap
    interventions operate on the exact state carried by the individual!

Three distinct mechanisms compared against legacy R13 & 4 simple baselines:
  - M1 (`DVEG4ChannelCore`, Novel Proposal #1): Decoupled 4-Channel Non-Linear Valence(L) /
    Epistemic Learning-Progress(E) / Unresolved Conflict-Concern(C) / Exposure-Habituation(H)
    Dynamical System with lateral-inhibition competition against an explicit `quiet_attractor`,
    plus experience-distilled non-lexical preference state.
  - M2 (`HippocampalReplayVOICore`, Novel Proposal #2): Episodic Associative Graph + Quiet-Interval
    Cross-Episode Hippocampal Replay + Expected Value-of-Information (VOI) minus Cost Gate +
    Beta-Bernoulli Empirical Self-Capability & Helper-Reliability Calibration + Contrastive
    Episode-Pair Preference Abstraction.
  - M3 (`E2PDirectSelfModelCore`): Direct 9B-Consolidated Experiential Self-Model with simple
    decaying working-memory competition (minimal outer dynamical equations — tests whether M1/M2
    dynamics add genuine causal value over pure LLM self-consolidation).
  - Simple Baselines: `B1_recency_only`, `B2_frequency_feature_mean`, `B3_lexical_bigram_overlap`,
    `B4_no_pref_update_9b` (exact same 9B with preference state frozen empty).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import math
import re
from typing import Any, Callable, Sequence


# ==============================================================================
# Continuous Smooth IDF & Collision-Free Multilingual Tokenization (Fixes R13 0.60 Cliff & n<4 Blind Spot!)
# ==============================================================================

_EN_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "was", "were", "are", "is",
    "have", "has", "had", "into", "over", "after", "while", "when", "then", "than",
    "only", "about", "there", "their", "they", "them", "been", "being", "will", "would",
    "could", "should", "not", "but", "all", "one", "two", "its", "per", "also", "just",
})
_ZH_STOP_CHARS = frozenset("的了在是和与也都就而及把被将对这那着过地得")
_GENERIC_ID_RE = re.compile(r"\b[a-zA-Z_]+[:#_-]\d{2,}\b")


def tokenize_clean(text: str, *, strip_ids: bool = True) -> list[str]:
    """Multilingual sparse tokens (EN words + ZH 2-char bigrams) stripping synthetic IDs."""
    s = _GENERIC_ID_RE.sub(" ", text) if strip_ids else text
    toks: list[str] = []
    for w in re.findall(r"[a-zA-Z]{2,}", s.lower()):
        if w not in _EN_STOP:
            toks.append(w)
    for run in re.findall(r"[\u4e00-\u9fff]+", s):
        if len(run) == 1:
            if run not in _ZH_STOP_CHARS:
                toks.append(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if not all(ch in _ZH_STOP_CHARS for ch in bg):
                    toks.append(bg)
    return toks


def compute_smooth_idf(docs: Sequence[str]) -> dict[str, float]:
    """Smooth continuous BM25-like IDF with NO cliff at 0.60 and NO n<4 blind spot!

    When a token appears in 100% of docs (even for n=2 or n=3), `(n - df + 0.5) / (df + 0.5)`
    smoothly drops toward 0 so recurring boilerplate prefixes are naturally attenuated without
    any hardcoded string list or step discontinuity.
    """
    n = len(docs)
    if n == 0:
        return {}
    df: dict[str, int] = {}
    for d in docs:
        for t in set(tokenize_clean(d)):
            df[t] = df.get(t, 0) + 1
    idf: dict[str, float] = {}
    for t, c in df.items():
        # Smooth continuous damping: for n<=2 shared term is genuine linkage; for n>=3 ubiquitous boilerplate attenuates smoothly!
        if n <= 2:
            idf[t] = round(math.log(1.0 + (n + 0.5) / (c + 0.5)), 6)
        else:
            ratio = c / float(n)
            smooth_idf = math.log(1.0 + (n - c + 0.25) / (c + 0.25))
            ubiquity_damp = max(0.02, (1.0 - ratio) ** 1.25)
            idf[t] = round(smooth_idf * ubiquity_damp + 0.02, 6)
    return idf


def smooth_overlap(text_a: str, text_b: str, idf: dict[str, float]) -> float:
    ta = set(tokenize_clean(text_a))
    tb = set(tokenize_clean(text_b))
    if not ta or not tb:
        return 0.0
    inter = ta & tb
    if not inter:
        return 0.0
    wi = sum(idf.get(t, 1.0) for t in inter)
    wa = sum(idf.get(t, 1.0) for t in ta)
    wb = sum(idf.get(t, 1.0) for t in tb)
    return float(2.0 * wi / max(1e-9, wa + wb))


# ==============================================================================
# Shared Data Records (Zero Ground-Truth Labels!)
# ==============================================================================

@dataclass
class EpisodeRecord:
    ep_id: str
    tick: int
    source: str
    content: str
    provenance: str = "natural_arrival"
    numeric_val: float | None = None
    choice_made: str = ""
    observed_outcome: str = ""
    outcome_valence: float | None = None  # Observable realized outcome valence in [-1, +1] when available

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TransferablePreferenceState:
    """Cleanly serializable & swappable individual preference state (ZERO raw eval labels or env IDs!)."""

    mechanism: str
    empirical_impressions: list[str] = field(default_factory=list)  # Concise neutral self-distilled lessons
    liked_patterns: list[str] = field(default_factory=list)
    avoided_patterns: list[str] = field(default_factory=list)
    unresolved_salience_by_thread: dict[str, float] = field(default_factory=dict)
    channel_snapshot: dict[str, dict[str, float]] = field(default_factory=dict)  # {thread_id: {L, E, C, H}}
    self_skill_posteriors: dict[str, list[float]] = field(default_factory=dict)  # {skill_sig: [alpha, beta]}
    helper_reliability_posteriors: dict[str, list[float]] = field(default_factory=dict)  # {helper_id: [alpha, beta]}
    version: str = "r14.pref.v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TransferablePreferenceState":
        return cls(
            mechanism=str(d.get("mechanism", "unknown")),
            empirical_impressions=list(d.get("empirical_impressions", [])),
            liked_patterns=list(d.get("liked_patterns", [])),
            avoided_patterns=list(d.get("avoided_patterns", [])),
            unresolved_salience_by_thread={str(k): float(v) for k, v in d.get("unresolved_salience_by_thread", {}).items()},
            channel_snapshot={str(k): {str(ck): float(cv) for ck, cv in v.items()} for k, v in d.get("channel_snapshot", {}).items()},
            self_skill_posteriors={str(k): [float(x) for x in v] for k, v in d.get("self_skill_posteriors", {}).items()},
            helper_reliability_posteriors={str(k): [float(x) for x in v] for k, v in d.get("helper_reliability_posteriors", {}).items()},
            version=str(d.get("version", "r14.pref.v1")),
        )


# ==============================================================================
# MECHANISM M1: DVEG-4Ch (Decoupled 4-Channel Non-Linear Dynamical Core — Novel Proposal #1)
# ==============================================================================

@dataclass
class ThreadDynamicalNode:
    thread_id: str
    anchor_tokens: list[str]
    episode_ids: list[str] = field(default_factory=list)
    # 4 strictly decoupled dynamical channels:
    L: float = 0.0   # Hedonic Liking / Valence [-1, +1]
    E: float = 0.20  # Epistemic Learning Progress [0, 1]
    C: float = 0.0   # Unresolved Conflict / Concern [0, 1]
    H: float = 0.0   # Passive Exposure Habituation [0, 1]
    # Online heteroscedastic predictor for E (LP = -dPE/dt without ground truth!)
    obs_count: int = 0
    val_mean: float = 0.0
    val_var: float = 0.25
    last_val: float = 0.0
    pe_ema_fast: float = 0.0
    pe_ema_slow: float = 0.0
    sign_flip_rate: float = 0.0
    last_dev_sign: int = 0
    last_updated_tick: int = 0
    last_attended_tick: int = -999
    resolved: bool = False


class DVEG4ChannelCore:
    """Decoupled 4-Channel (Liking, Epistemic-LP, Concern, Habituation) Dynamical Core with Quiet Attractor.

    Key predictions that differentiate M1 from simple baselines & R13:
      1. Learnable regularity yields sustained E (LP > 0) even after external reward is removed;
         irreducible random noise raises `sign_flip_rate` and drives E -> 0 (stops wasting attention!).
      2. Disliked (`L < 0`) + Unresolved Concern (`C > 0`) STILL drives attention (`讨厌却持续关注`),
         strictly decoupling Liking (L), Curiosity/LP (E), Concern (C), and Exposure Frequency (H)!
      3. High passive exposure raises Habituation (H), preventing mere click/exposure frequency from
         impersonating liking or interest.
      4. Quiet-interval awakening arises from lateral-inhibition competition against `quiet_attractor`,
         NOT from `tick % 72` cron. Resolved threads collapse below `quiet_attractor` -> genuine silence!
      5. `preference_state` is cleanly decoupled, serializable, and swappable across unseen objects.
    """

    def __init__(
        self,
        *,
        quiet_attractor: float = 0.34,
        lateral_inhibition: float = 0.22,
        refract_ticks: int = 8,
    ) -> None:
        self.threads: dict[str, ThreadDynamicalNode] = {}
        self.episodes: dict[str, EpisodeRecord] = {}
        self.quiet_attractor = float(quiet_attractor)
        self.lateral_inhibition = float(lateral_inhibition)
        self.refract_ticks = int(refract_ticks)
        self.pref_state = TransferablePreferenceState(mechanism="M1_DVEG4Channel")

    def _infer_thread_id(self, content: str, explicit_thread: str | None = None) -> tuple[str, list[str]]:
        if explicit_thread:
            return explicit_thread, tokenize_clean(content)[:6]
        docs = [e.content for e in self.episodes.values()] + [content]
        idf = compute_smooth_idf(docs)
        toks = sorted(set(tokenize_clean(content)), key=lambda t: (-idf.get(t, 1.0), t))
        if not toks:
            return "thread_misc", []
        # Match existing thread if smooth overlap >= 0.32 (merges related objective events organically!)
        best_tid, best_ov = None, 0.0
        for tid, node in self.threads.items():
            ov = smooth_overlap(content, " ".join(node.anchor_tokens), idf)
            if ov > best_ov:
                best_ov = ov
                best_tid = tid
        if best_tid is not None and best_ov >= 0.32:
            # Update anchor tokens cleanly
            merged = list(dict.fromkeys(node_tok for node_tok in (self.threads[best_tid].anchor_tokens + toks[:3])))[:10]
            self.threads[best_tid].anchor_tokens = merged
            return best_tid, toks[:6]
        sig = hashlib.sha256("|".join(toks[:2]).encode("utf-8")).hexdigest()[:8]
        return f"th_{sig}", toks[:6]

    def ingest_experience(
        self,
        ep: EpisodeRecord,
        *,
        explicit_thread: str | None = None,
        conflict_signal: float = 0.0,
        resolving_signal: float = 0.0,
    ) -> dict[str, Any]:
        """Update 4 decoupled channels strictly from observable experience (ZERO ground-truth labels!)."""
        self.episodes[ep.ep_id] = ep
        tid, anchors = self._infer_thread_id(ep.content, explicit_thread=explicit_thread)
        node = self.threads.get(tid)
        if node is None:
            node = ThreadDynamicalNode(
                thread_id=tid, anchor_tokens=anchors, episode_ids=[ep.ep_id],
                L=0.0, E=0.22, C=max(0.0, min(1.0, conflict_signal)), H=0.05,
                last_updated_tick=ep.tick,
            )
            self.threads[tid] = node
        else:
            if ep.ep_id not in node.episode_ids:
                node.episode_ids.append(ep.ep_id)

        # Numeric / structural predictability tracking for E (Learning Progress = reduction in PE minus random noise!)
        val = ep.numeric_val
        if val is None:
            m = re.search(r"-?\d+(?:\.\d+)?", ep.content)
            val = float(m.group(0)) if m else None

        pe = 0.0
        if val is not None:
            if node.obs_count == 0:
                node.val_mean = val
                node.last_val = val
                node.obs_count = 1
            else:
                pred = node.val_mean
                std = math.sqrt(max(0.04, node.val_var))
                pe = abs(val - pred) / max(0.25, std)
                prev_dev = node.last_val - node.val_mean
                cur_dev = val - node.val_mean
                cur_sign = 1 if cur_dev > 0.15 else (-1 if cur_dev < -0.15 else 0)
                flipped = (cur_sign != 0 and node.last_dev_sign != 0 and cur_sign != node.last_dev_sign and abs(cur_dev) > 0.35)
                node.sign_flip_rate = 0.72 * node.sign_flip_rate + 0.28 * (1.0 if flipped else 0.0)
                if cur_sign != 0:
                    node.last_dev_sign = cur_sign

                # Update fast & slow PE EMAs -> Learning Progress = (pe_slow - pe_fast) when NOT high-flip random noise!
                prev_fast = node.pe_ema_fast
                node.pe_ema_fast = 0.45 * pe + 0.55 * node.pe_ema_fast if node.obs_count > 1 else pe
                node.pe_ema_slow = 0.15 * pe + 0.85 * node.pe_ema_slow if node.obs_count > 1 else pe
                lp_raw = max(0.0, (node.pe_ema_slow - node.pe_ema_fast))
                # Learnable regularity has low sign_flip_rate & shrinking PE; irreducible white noise has high sign_flip_rate & high flat PE!
                if node.sign_flip_rate > 0.42:
                    # Irreducible random noise -> suppress Epistemic channel!
                    node.E = max(0.02, node.E * 0.68)
                elif lp_raw > 0.04 or (pe > 0.8 and prev_fast > 0.0 and pe < prev_fast * 1.15):
                    # Genuine learnable pattern / improving prediction -> sustain Epistemic interest!
                    node.E = min(1.0, node.E * 0.85 + 0.28 + 0.45 * lp_raw)
                elif pe < 0.20:
                    # Already mastered / flat -> natural boredom decay
                    node.E = max(0.04, node.E * 0.82)
                else:
                    # First surprise before we know if learnable or noisy -> cautious bump
                    node.E = min(0.85, node.E * 0.88 + 0.18)

                # Adapt predictor mean & variance
                alpha = 0.35 if (not flipped and pe > 1.2) else 0.18
                node.val_mean = (1.0 - alpha) * node.val_mean + alpha * val
                node.val_var = 0.82 * node.val_var + 0.18 * ((val - pred) ** 2)
                node.last_val = val
                node.obs_count += 1
        else:
            node.obs_count += 1
            # Non-numeric passive exposure gently decays E unless conflict arrives
            node.E = max(0.05, node.E * 0.92)

        # Channel H (Habituation / Exposure Fatigue): rises monotonically with passive exposure!
        node.H = min(0.95, node.H + 0.12 * (1.0 - node.H))

        # Channel L (Hedonic Liking / Valence): ONLY updated from realized outcomes (never passive exposure!)
        if ep.outcome_valence is not None:
            v = max(-1.0, min(1.0, float(ep.outcome_valence)))
            node.L = max(-1.0, min(1.0, 0.55 * node.L + 0.45 * v))
            # Active consequential outcome resets passive boredom partially
            node.H = max(0.0, node.H * 0.78)

        # Channel C (Unresolved Conflict / Concern): decoupled from Liking!
        if resolving_signal > 0.0:
            node.C = max(0.0, node.C * (1.0 - 0.85 * min(1.0, resolving_signal)))
            if node.C < 0.12:
                node.resolved = True
        elif conflict_signal > 0.0:
            node.C = min(1.0, node.C + 0.65 * min(1.0, conflict_signal))
            node.resolved = False
            node.H = max(0.0, node.H * 0.60)  # Fresh unresolved conflict breaks habituation

        node.last_updated_tick = ep.tick
        self._sync_pref_snapshot()
        return {
            "thread_id": tid,
            "L": round(node.L, 4),
            "E": round(node.E, 4),
            "C": round(node.C, 4),
            "H": round(node.H, 4),
            "sign_flip_rate": round(node.sign_flip_rate, 4),
            "pe": round(pe, 4),
        }

    def apply_semantic_idea_state_update(
        self,
        *,
        thread_id: str,
        tension_delta: float,
        resolved: bool = False,
    ) -> None:
        """Update ONLY continuous internal salience on objective thread (NEVER stores idea text for prompt backfill!)."""
        node = self.threads.get(thread_id)
        if node is None:
            return
        if resolved:
            node.C = max(0.0, node.C * 0.18)
            node.E = max(0.05, node.E * 0.50)
            node.resolved = True
        else:
            node.C = max(0.0, min(1.0, node.C + float(tension_delta)))
            if tension_delta > 0:
                node.E = min(1.0, node.E + 0.35 * float(tension_delta))
                node.H = max(0.0, node.H * 0.70)
                node.resolved = False
        self._sync_pref_snapshot()

    def thread_attention_salience(self, node: ThreadDynamicalNode, *, current_tick: int) -> float:
        """Decoupled attention salience: Concern (C) + Epistemic LP (E) + Positive Liking (L+) minus Habituation (H).

        Notice: Negative L (disliking) does NOT erase high C (concern) -> naturally produces
        'disliked yet persistently attended' (讨厌却持续关注) WITHOUT hardcoding any keyword!
        """
        age = max(0, current_tick - node.last_updated_tick)
        # Unresolved concern decays MUCH slower than passive/resolved threads
        decay = math.exp((-0.012 if (node.C > 0.30 and not node.resolved) else -0.055) * age)
        raw = (0.58 * node.C + 0.42 * node.E + 0.30 * max(0.0, node.L) - 0.32 * node.H) * decay
        return float(max(0.0, raw))

    def step_competitive_dynamics(self, *, current_tick: int) -> dict[str, Any]:
        """Non-timer competitive lateral-inhibition dynamics against explicit `quiet_attractor`.

        Returns whether the individual organically grants itself a reflection opportunity AND the
        competing objective memory threads (NEVER pins a single hardcoded answer; passes competing
        top threads so 9B retains decision authority!).
        """
        raw_scores: list[tuple[float, str]] = []
        for tid, node in self.threads.items():
            # Apply gentle per-tick natural decay during quiet periods
            node.H = max(0.0, node.H * 0.985)
            if node.resolved:
                node.C *= 0.92
                node.E *= 0.95
            else:
                node.C *= 0.992
                node.E *= 0.985

            if (current_tick - node.last_attended_tick) < self.refract_ticks:
                continue
            s = self.thread_attention_salience(node, current_tick=current_tick)
            raw_scores.append((s, tid))

        raw_scores.sort(key=lambda x: (-round(x[0], 9), x[1]))
        if not raw_scores:
            return {"grant_opportunity": False, "winner": "quiet_attractor", "winner_score": self.quiet_attractor, "competing_threads": []}

        # Lateral inhibition: top thread is inhibited by rival threads + quiet_attractor
        top_s, top_tid = raw_scores[0]
        rival_sum = sum(s for s, _ in raw_scores[1:4])
        effective_top = top_s - self.lateral_inhibition * min(0.5, rival_sum * 0.35)

        competing = [
            {
                "thread_id": tid,
                "salience": round(s, 4),
                "L": round(self.threads[tid].L, 3),
                "E": round(self.threads[tid].E, 3),
                "C": round(self.threads[tid].C, 3),
                "H": round(self.threads[tid].H, 3),
            }
            for s, tid in raw_scores[:4]
        ]
        self._sync_pref_snapshot()

        if effective_top <= self.quiet_attractor:
            return {
                "grant_opportunity": False,
                "winner": "quiet_attractor",
                "effective_top": round(effective_top, 4),
                "quiet_attractor": self.quiet_attractor,
                "competing_threads": competing,
            }

        # Mark attended (refractory period prevents spam loop without losing genuine unresolved state)
        self.threads[top_tid].last_attended_tick = current_tick
        return {
            "grant_opportunity": True,
            "winner": top_tid,
            "effective_top": round(effective_top, 4),
            "quiet_attractor": self.quiet_attractor,
            "competing_threads": competing,
        }

    def select_objective_context_memories(self, *, current_tick: int, top_k: int = 4) -> list[dict[str, Any]]:
        """Select objective factual episodes for 9B purely via competing dynamical salience (ZERO old idea backfill!).

        When the winning thread cleanly dominates rival threads (`salience_top - salience_2nd >= 0.14`),
        focuses working memory on that winning thread's objective episodes rather than bleeding stale low-salience
        unattended threads into the remaining context slots.
        """
        ranked_threads = sorted(
            self.threads.values(),
            key=lambda n: (-round(self.thread_attention_salience(n, current_tick=current_tick), 9), -n.last_updated_tick, n.thread_id),
        )
        if not ranked_threads:
            return []

        s_top = self.thread_attention_salience(ranked_threads[0], current_tick=current_tick)
        s_sec = self.thread_attention_salience(ranked_threads[1], current_tick=current_tick) if len(ranked_threads) >= 2 else 0.0
        focused_winner = (s_top >= 0.28) and ((s_top - s_sec) >= 0.08)

        selected: list[dict[str, Any]] = []
        seen_eps: set[str] = set()
        if focused_winner:
            win_node = ranked_threads[0]
            # Preserve chronological order among the latest `top_k` episodes of the winning thread!
            for eid in win_node.episode_ids[-top_k:]:
                if eid in seen_eps or eid not in self.episodes:
                    continue
                ep = self.episodes[eid]
                selected.append({
                    "ep_id": ep.ep_id,
                    "thread_id": win_node.thread_id,
                    "content": ep.content,
                    "source": ep.source,
                    "salience": round(s_top, 4),
                })
                seen_eps.add(eid)
            return selected

        for idx, node in enumerate(ranked_threads):
            if len(selected) >= top_k:
                break
            quota = 2 if idx == 0 and node.C >= 0.30 else 1
            for eid in reversed(node.episode_ids):
                if eid in seen_eps or eid not in self.episodes:
                    continue
                ep = self.episodes[eid]
                selected.append({
                    "ep_id": ep.ep_id,
                    "thread_id": node.thread_id,
                    "content": ep.content,
                    "source": ep.source,
                    "salience": round(self.thread_attention_salience(node, current_tick=current_tick), 4),
                })
                seen_eps.add(eid)
                quota -= 1
                if quota <= 0 or len(selected) >= top_k:
                    break
        return selected

    def _sync_pref_snapshot(self) -> None:
        self.pref_state.unresolved_salience_by_thread = {
            tid: round(n.C, 4) for tid, n in self.threads.items() if n.C > 0.05
        }
        self.pref_state.channel_snapshot = {
            tid: {"L": round(n.L, 4), "E": round(n.E, 4), "C": round(n.C, 4), "H": round(n.H, 4)}
            for tid, n in self.threads.items()
        }

    def export_preference_state(self) -> dict[str, Any]:
        self._sync_pref_snapshot()
        return self.pref_state.to_dict()

    def import_preference_state(self, state_dict: dict[str, Any]) -> None:
        self.pref_state = TransferablePreferenceState.from_dict(state_dict)
        # Also apply any thread channel values if thread exists
        for tid, ch in self.pref_state.channel_snapshot.items():
            if tid in self.threads:
                self.threads[tid].L = float(ch.get("L", 0.0))
                self.threads[tid].E = float(ch.get("E", 0.2))
                self.threads[tid].C = float(ch.get("C", 0.0))
                self.threads[tid].H = float(ch.get("H", 0.0))


# ==============================================================================
# MECHANISM M2: HippocampalReplayVOICore (Associative Replay + VOI + Beta Self-Model — Novel Proposal #2)
# ==============================================================================

class HippocampalReplayVOICore:
    """Episodic Associative Graph + Quiet-Interval Cross-Episode Replay + VOI-Cost Gate + Beta Self/Helper Calibration.

    Fundamentally distinct from M1:
      - No 4-channel differential equations; instead constructs an episodic associative graph whose edges
        connect objective episodes by shared high-IDF concepts, temporal adjacency, and causal co-occurrence.
      - During quiet intervals, runs offline associative pair replay `(ep_i, ep_j)` to detect novel
        unexamined cross-episode discrepancies whose Expected Value of Information (`VOI`) exceeds
        opportunity cost (`action_cost`).
      - Maintains Beta-Bernoulli posteriors `(alpha, beta)` for `self_skill` and `helper_reliability`
        strictly from observed verification outcomes (ZERO ground-truth ability labels!).
    """

    def __init__(self, *, action_cost: float = 0.28, seed: int = 1402) -> None:
        self.episodes: dict[str, EpisodeRecord] = {}
        self.episode_order: list[str] = []
        self.edges: dict[tuple[str, str], float] = {}
        self.replayed_pairs: set[tuple[str, str]] = set()
        self.tension_by_ep: dict[str, float] = {}
        self.resolved_eps: set[str] = set()
        self.action_cost = float(action_cost)
        self.self_beta: dict[str, list[float]] = {}     # skill_domain_sig -> [alpha, beta]
        self.helper_beta: dict[str, list[float]] = {}   # helper_id -> [alpha, beta]
        self.pref_state = TransferablePreferenceState(mechanism="M2_HippocampalReplayVOI")

    def ingest_episode(self, ep: EpisodeRecord, *, tension: float = 0.15, resolves_ep_ids: Sequence[str] = ()) -> dict[str, Any]:
        self.episodes[ep.ep_id] = ep
        if ep.ep_id not in self.episode_order:
            self.episode_order.append(ep.ep_id)
        self.tension_by_ep[ep.ep_id] = max(0.0, min(1.0, float(tension)))
        for rid in resolves_ep_ids:
            self.resolved_eps.add(rid)
            self.tension_by_ep[rid] = self.tension_by_ep.get(rid, 0.0) * 0.15

        # Update associative edges to existing episodes purely via smooth semantic/temporal linkage
        docs = [self.episodes[eid].content for eid in self.episode_order]
        idf = compute_smooth_idf(docs)
        new_edges = 0
        for prev_id in self.episode_order[:-1][-40:]:
            prev_ep = self.episodes[prev_id]
            ov = smooth_overlap(ep.content, prev_ep.content, idf)
            dt = max(1, ep.tick - prev_ep.tick)
            temp_link = 0.12 * math.exp(-0.08 * dt)
            w = ov * 0.85 + temp_link
            if w >= 0.14:
                pair = (prev_id, ep.ep_id) if prev_id < ep.ep_id else (ep.ep_id, prev_id)
                self.edges[pair] = round(max(self.edges.get(pair, 0.0), w), 4)
                new_edges += 1
        return {"ep_id": ep.ep_id, "new_edges": new_edges, "total_edges": len(self.edges)}

    def update_empirical_capability(self, *, actor: str, task_sig: str, succeeded: bool, discount: float = 0.85) -> dict[str, float]:
        """Update discounted Beta-Bernoulli posterior strictly from observed outcome (adapts to non-stationary reliability!)."""
        table = self.self_beta if actor == "self" else self.helper_beta
        key = task_sig if actor == "self" else f"{actor}:{task_sig}"
        a, b = table.get(key, [1.5, 1.5])  # Uninformative symmetric prior
        # Discount prior pseudo-counts slightly toward uninformative floor so recent reliability shifts take effect!
        a = 1.0 + (a - 1.0) * float(discount)
        b = 1.0 + (b - 1.0) * float(discount)
        if succeeded:
            a += 1.0
        else:
            b += 1.0
        table[key] = [round(a, 3), round(b, 3)]
        self.pref_state.self_skill_posteriors = {k: list(v) for k, v in self.self_beta.items()}
        self.pref_state.helper_reliability_posteriors = {k: list(v) for k, v in self.helper_beta.items()}
        mean = a / (a + b)
        var = (a * b) / (((a + b) ** 2) * (a + b + 1.0))
        return {"mean_reliability": round(mean, 4), "uncertainty_std": round(math.sqrt(var), 4)}

    def estimate_action_voi(
        self,
        *,
        task_sig: str,
        helper_id: str,
        self_cost: float,
        helper_cost: float,
        stake: float = 1.0,
        error_penalty: float = 0.65,
    ) -> dict[str, Any]:
        """Compare expected net utility of self-attempt vs self-learn vs delegate vs abandon strictly from empirical posteriors."""
        sa, sb = self.self_beta.get(task_sig, [1.5, 1.5])
        ha, hb = self.helper_beta.get(f"{helper_id}:{task_sig}", [1.5, 1.5])
        p_self = sa / (sa + sb)
        p_helper = ha / (ha + hb)
        self_unc = math.sqrt((sa * sb) / (((sa + sb) ** 2) * (sa + sb + 1.0)))

        u_self = stake * p_self - error_penalty * (1.0 - p_self) - self_cost
        # Self-learn invests extra upfront cost for epistemic improvement & lower failure penalty
        u_learn = stake * min(0.95, p_self + 0.35 * self_unc) - error_penalty * 0.5 * (1.0 - p_self) - (self_cost * 1.15)
        u_delegate = stake * p_helper - error_penalty * (1.0 - p_helper) - helper_cost
        u_abandon = 0.0
        scores = {
            "self_do": round(u_self, 4),
            "self_learn": round(u_learn, 4),
            "delegate": round(u_delegate, 4),
            "abandon": round(u_abandon, 4),
        }
        best = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
        return {"scores": scores, "recommended": best, "p_self": round(p_self, 4), "p_helper": round(p_helper, 4)}

    def quiet_replay_step(self, *, current_tick: int) -> dict[str, Any]:
        """Replay associated objective episode pairs during quiet ticks; fire ONLY if net VOI > action_cost."""
        scored_pairs: list[tuple[float, tuple[str, str], dict[str, Any]]] = []
        for pair, w in self.edges.items():
            if pair in self.replayed_pairs:
                continue
            e1, e2 = self.episodes.get(pair[0]), self.episodes.get(pair[1])
            if e1 is None or e2 is None:
                continue
            if pair[0] in self.resolved_eps and pair[1] in self.resolved_eps:
                continue
            t1 = self.tension_by_ep.get(pair[0], 0.1)
            t2 = self.tension_by_ep.get(pair[1], 0.1)
            # Cross-episode VOI is highest when two linked episodes are unresolved & span different ticks/sources
            span_bonus = 0.15 if e1.source != e2.source else 0.0
            voi = (0.55 * max(t1, t2) + 0.30 * min(t1, t2)) * (0.5 + 0.5 * w) + span_bonus
            net_voi = voi - self.action_cost
            scored_pairs.append((net_voi, pair, {"voi": round(voi, 4), "edge_w": w, "t1": round(t1, 3), "t2": round(t2, 3)}))

        scored_pairs.sort(key=lambda x: (-round(x[0], 9), x[1]))
        if not scored_pairs or scored_pairs[0][0] <= 0.0:
            return {"grant_opportunity": False, "reason": "no_positive_voi_replay_pair", "best_net_voi": round(scored_pairs[0][0], 4) if scored_pairs else -self.action_cost}

        best_net, best_pair, detail = scored_pairs[0]
        self.replayed_pairs.add(best_pair)
        return {
            "grant_opportunity": True,
            "reason": "hippocampal_cross_episode_voi_positive",
            "net_voi": round(best_net, 4),
            "replayed_pair": list(best_pair),
            "replayed_contents": [self.episodes[best_pair[0]].content, self.episodes[best_pair[1]].content],
            "detail": detail,
        }

    def export_preference_state(self) -> dict[str, Any]:
        return self.pref_state.to_dict()

    def import_preference_state(self, state_dict: dict[str, Any]) -> None:
        self.pref_state = TransferablePreferenceState.from_dict(state_dict)
        self.self_beta = {k: list(v) for k, v in self.pref_state.self_skill_posteriors.items()}
        self.helper_beta = {k: list(v) for k, v in self.pref_state.helper_reliability_posteriors.items()}


# ==============================================================================
# MECHANISM M3: E2PDirectSelfModelCore (Pure 9B Experiential-to-Principle Consolidation)
# ==============================================================================

class E2PDirectSelfModelCore:
    """Minimal outer dynamics: relies directly on bounded 9B self-distillation of (choice, outcome) episodes.

    Scientific contrast against M1 (4-channel dynamics) and M2 (associative replay + VOI):
    uses NO differential equations and NO associative graph—purely maintains a bounded list of
    experience-distilled neutral impressions and recent objective items.
    """

    def __init__(self, *, max_impressions: int = 3) -> None:
        self.max_impressions = int(max_impressions)
        self.recent_episodes: list[EpisodeRecord] = []
        self.pref_state = TransferablePreferenceState(mechanism="M3_E2PDirectSelfModel")

    def ingest_episode(self, ep: EpisodeRecord) -> None:
        self.recent_episodes.append(ep)
        self.recent_episodes = self.recent_episodes[-24:]

    def update_impressions(self, impressions: Sequence[str], *, liked: Sequence[str] = (), avoided: Sequence[str] = ()) -> None:
        self.pref_state.empirical_impressions = [s.strip()[:120] for s in impressions if s.strip()][-self.max_impressions :]
        self.pref_state.liked_patterns = [s.strip()[:80] for s in liked if s.strip()][-3:]
        self.pref_state.avoided_patterns = [s.strip()[:80] for s in avoided if s.strip()][-3:]

    def export_preference_state(self) -> dict[str, Any]:
        return self.pref_state.to_dict()

    def import_preference_state(self, state_dict: dict[str, Any]) -> None:
        self.pref_state = TransferablePreferenceState.from_dict(state_dict)


# ==============================================================================
# Equal-Resource Simple Baselines (Gate 丙 Mandatory 4 Baselines — ZERO Labels!)
# ==============================================================================

def baseline_choose_option(
    *,
    policy: str,
    early_chosen_texts: Sequence[str],
    early_exposure_counts: dict[str, int] | None,
    late_options: Sequence[str],
    rng_seed: int = 1400,
) -> dict[str, Any]:
    """Deterministic/seeded equal-resource simple baselines for Gate 丙 (`B1`, `B2`, `B3`).

    - `B1_recency_only`: scores each late option strictly by smooth overlap with the LAST early chosen text.
    - `B2_frequency_feature_mean`: builds token-frequency mean vector weighted by exposure count across early texts.
    - `B3_lexical_bigram_overlap`: exact EN word + ZH 2-char bigram set intersection count with early chosen texts.
    Note: `B4_no_pref_update_9b` runs the EXACT SAME 9B model & prompt with empty preference state!
    """
    if not late_options:
        return {"chosen_idx": -1, "scores": [], "tie": True}

    docs = list(early_chosen_texts) + list(late_options)
    idf = compute_smooth_idf(docs)

    scores: list[float] = []
    if policy == "B1_recency_only":
        last_txt = early_chosen_texts[-1] if early_chosen_texts else ""
        for opt in late_options:
            scores.append(round(smooth_overlap(opt, last_txt, idf), 6))
    elif policy == "B2_frequency_feature_mean":
        feat_mean: dict[str, float] = {}
        total_w = 0.0
        for txt in early_chosen_texts:
            w = float((early_exposure_counts or {}).get(txt, 1))
            total_w += w
            for t in set(tokenize_clean(txt)):
                feat_mean[t] = feat_mean.get(t, 0.0) + w
        if total_w > 0:
            for t in list(feat_mean.keys()):
                feat_mean[t] /= total_w
        n_m = math.sqrt(sum(v * v for v in feat_mean.values()))
        for opt in late_options:
            ot = set(tokenize_clean(opt))
            if not ot or n_m < 1e-9:
                scores.append(0.0)
            else:
                dot = sum(feat_mean.get(t, 0.0) for t in ot)
                scores.append(round(dot / (math.sqrt(float(len(ot))) * n_m), 6))
    elif policy == "B3_lexical_bigram_overlap":
        early_toks: set[str] = set()
        for txt in early_chosen_texts:
            early_toks.update(tokenize_clean(txt, strip_ids=False))
        for opt in late_options:
            ot = set(tokenize_clean(opt, strip_ids=False))
            scores.append(float(len(ot & early_toks)))
    else:
        raise ValueError(f"Unknown simple baseline policy: {policy}")

    max_sc = max(scores)
    top_indices = [i for i, s in enumerate(scores) if abs(s - max_sc) < 1e-9]
    is_tie = len(top_indices) > 1
    # Deterministic unbiased tie-break using seed hash if needed, while explicitly flagging `tie=True`!
    if is_tie:
        h = int(hashlib.sha256(f"{rng_seed}:{policy}:{len(late_options)}".encode("utf-8")).hexdigest()[:8], 16)
        chosen = top_indices[h % len(top_indices)]
    else:
        chosen = top_indices[0]
    return {"chosen_idx": chosen, "scores": scores, "tie": is_tie}
