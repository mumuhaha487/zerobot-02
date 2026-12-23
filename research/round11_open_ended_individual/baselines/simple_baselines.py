"""Strong Simple Replacement Baselines (Direction A, Section XIV Reverse Research, R10 Audit I/IV).

Explicitly implements:
1. FeatureMeanBaseline: Round 10 independent audit's strongest baseline (frequency-weighted mean of
   experienced entity features — achieved 89.84%/92.97% on R10 Exp A1!).
2. TopOneObjectBaseline: Round 10 audit's ultra-minimal baseline (stores ONLY the single most-visited
   entity feature — achieved 75% on R10 Exp A1!).
3. FrequencyCounterBaseline: Pure novelty/habit visit counter (zero predictive model).
4. EMABanditBaseline: Exponential moving average action-value bandit (no entity generalization).
5. LinearQBaseline: Standard epsilon-greedy linear Q-learner over [obs; act].
6. LIFSpikingBaseline: Lightweight Leaky Integrate-and-Fire SNN policy for fair heterogeneous comparison
   (no assumption that SNN outperforms simpler models).
7. SimpleNonAutonomousComposite: Section XIV Reverse Research system — pure rules + frequency +
   keyword retrieval + template/random sampling (zero autonomous cognition) used to test whether
   our open-ended evaluation metrics can be fooled!
"""

from __future__ import annotations

import re
from typing import Any, Sequence
import numpy as np

from core.cognitive_core_v2 import _project_vec, _unit


class FeatureMeanBaseline:
    """Round 10 Audit I champion: pure visit-weighted average of experienced entity features."""

    def __init__(self, latent_dim: int = 12, seed: int = 0) -> None:
        self.dim = int(latent_dim)
        self.rng = np.random.default_rng(int(seed))
        self.sum_feat = np.zeros(self.dim, dtype=np.float64)
        self.n_visits = 0

    def select_action(
        self,
        obs: Sequence[float],
        candidate_actions: Sequence[Sequence[float]],
        *,
        candidate_entity_features: Sequence[Sequence[float]] | None = None,
        greedy: bool = False,
        rng_override: np.random.Generator | None = None,
    ) -> tuple[int, dict[str, float]]:
        k = len(candidate_actions)
        if self.n_visits == 0 or candidate_entity_features is None:
            gen = rng_override if rng_override is not None else self.rng
            return (0 if greedy else int(gen.integers(0, k))), {}
        mean_u = _unit(self.sum_feat / max(1, self.n_visits))
        scores = np.array([float(np.dot(_unit(_project_vec(e, self.dim)), mean_u)) for e in candidate_entity_features])
        if greedy:
            return int(np.argmax(scores)), {"max_score": float(np.max(scores))}
        logits = np.clip(7.0 * (scores - float(np.max(scores))), -40.0, 0.0)
        p = np.exp(logits); p /= float(np.sum(p))
        gen = rng_override if rng_override is not None else self.rng
        return int(gen.choice(k, p=p)), {"max_score": float(np.max(scores))}

    def observe(
        self,
        obs: Sequence[float],
        action: Sequence[float],
        next_obs: Sequence[float],
        delta: float = 0.0,
        *,
        entity_feature: Sequence[float] | None = None,
        learn: bool = True,
    ) -> None:
        if not learn:
            return
        z = _project_vec(entity_feature if entity_feature is not None else next_obs, self.dim)
        if delta >= -0.05:
            self.sum_feat += z
            self.n_visits += 1

    def idle_tick(self, do_replay: bool = True) -> dict[str, float]:
        return {"tension": 0.0}


class TopOneObjectBaseline:
    """Round 10 Audit I ultra-simple baseline: remembers ONLY the single most-visited entity bin."""

    def __init__(self, latent_dim: int = 12, seed: int = 0) -> None:
        self.dim = int(latent_dim)
        self.rng = np.random.default_rng(int(seed))
        self.buckets: dict[tuple[int, ...], tuple[int, np.ndarray]] = {}

    def _top_vec(self) -> np.ndarray | None:
        if not self.buckets:
            return None
        _, vec = max(self.buckets.values(), key=lambda x: x[0])
        return _unit(vec)

    def select_action(
        self,
        obs: Sequence[float],
        candidate_actions: Sequence[Sequence[float]],
        *,
        candidate_entity_features: Sequence[Sequence[float]] | None = None,
        greedy: bool = False,
        rng_override: np.random.Generator | None = None,
    ) -> tuple[int, dict[str, float]]:
        k = len(candidate_actions)
        top = self._top_vec()
        if top is None or candidate_entity_features is None:
            gen = rng_override if rng_override is not None else self.rng
            return (0 if greedy else int(gen.integers(0, k))), {}
        scores = np.array([float(np.dot(_unit(_project_vec(e, self.dim)), top)) for e in candidate_entity_features])
        if greedy:
            return int(np.argmax(scores)), {}
        logits = np.clip(7.0 * (scores - float(np.max(scores))), -40.0, 0.0)
        p = np.exp(logits); p /= float(np.sum(p))
        gen = rng_override if rng_override is not None else self.rng
        return int(gen.choice(k, p=p)), {}

    def observe(self, obs, action, next_obs, delta: float = 0.0, *, entity_feature=None, learn: bool = True) -> None:
        if not learn or delta < -0.05:
            return
        z = _project_vec(entity_feature if entity_feature is not None else next_obs, self.dim)
        key = tuple(int(v) for v in np.round(np.clip(z[:4], -2.0, 2.0)))
        c, old = self.buckets.get(key, (0, np.zeros(self.dim, dtype=np.float64)))
        self.buckets[key] = (c + 1, old + z)

    def idle_tick(self, do_replay: bool = True) -> dict[str, float]:
        return {"tension": 0.0}


class FrequencyCounterBaseline:
    """Pure novelty counter: always chooses least-visited discretized (obs, act) pair."""

    def __init__(self, latent_dim: int = 12, seed: int = 0) -> None:
        self.dim = int(latent_dim)
        self.rng = np.random.default_rng(int(seed))
        self.counts: dict[tuple[int, ...], int] = {}

    def _k(self, o: Sequence[float], a: Sequence[float]) -> tuple[int, ...]:
        zo = np.round(np.clip(_project_vec(o, 4), -2.0, 2.0)).astype(int)
        za = np.round(np.clip(_project_vec(a, 4), -2.0, 2.0)).astype(int)
        return tuple(zo.tolist() + za.tolist())

    def select_action(self, obs, candidate_actions, *, candidate_entity_features=None, greedy: bool = False, rng_override=None):
        vals = np.array([self.counts.get(self._k(obs, a), 0) for a in candidate_actions], dtype=np.float64)
        ties = np.where(vals <= float(np.min(vals)) + 1e-9)[0]
        gen = rng_override if rng_override is not None else self.rng
        return (int(ties[0]) if greedy else int(gen.choice(ties))), {}

    def observe(self, obs, action, next_obs, delta: float = 0.0, *, entity_feature=None, learn: bool = True) -> None:
        if learn:
            k = self._k(obs, action)
            self.counts[k] = self.counts.get(k, 0) + 1

    def idle_tick(self, do_replay: bool = True) -> dict[str, float]:
        return {"tension": 0.0}


class EMABanditBaseline:
    """Simple EMA over action slots only (fails when action slots permute!)."""

    def __init__(self, latent_dim: int = 12, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.q: dict[int, float] = {}

    def select_action(self, obs, candidate_actions, *, candidate_entity_features=None, greedy: bool = False, rng_override=None):
        k = len(candidate_actions)
        vals = np.array([self.q.get(i, 0.0) for i in range(k)], dtype=np.float64)
        gen = rng_override if rng_override is not None else self.rng
        if not greedy and gen.random() < 0.15:
            return int(gen.integers(0, k)), {}
        ties = np.where(vals >= float(np.max(vals)) - 1e-9)[0]
        return (int(ties[0]) if greedy else int(gen.choice(ties))), {}

    def observe(self, obs, action, next_obs, delta: float = 0.0, *, entity_feature=None, learn: bool = True) -> None:
        if not learn:
            return
        idx = int(np.argmax(np.abs(np.asarray(action, dtype=np.float64))))
        self.q[idx] = 0.82 * self.q.get(idx, 0.0) + 0.18 * float(delta)

    def idle_tick(self, do_replay: bool = True) -> dict[str, float]:
        return {"tension": 0.0}


class LinearQBaseline:
    """Epsilon-greedy linear Q-learner over projected [obs; act; 1]."""

    def __init__(self, latent_dim: int = 12, seed: int = 0) -> None:
        self.dim = int(latent_dim)
        self.rng = np.random.default_rng(int(seed))
        self.w = np.zeros(2 * self.dim + 1, dtype=np.float64)

    def _phi(self, obs, act) -> np.ndarray:
        return np.concatenate([_project_vec(obs, self.dim), _project_vec(act, self.dim), [1.0]])

    def select_action(self, obs, candidate_actions, *, candidate_entity_features=None, greedy: bool = False, rng_override=None):
        k = len(candidate_actions)
        gen = rng_override if rng_override is not None else self.rng
        if (not greedy) and gen.random() < 0.15:
            return int(gen.integers(0, k)), {}
        qs = np.array([float(self.w @ self._phi(obs, a)) for a in candidate_actions], dtype=np.float64)
        ties = np.where(qs >= float(np.max(qs)) - 1e-9)[0]
        return (int(ties[0]) if greedy else int(gen.choice(ties))), {}

    def observe(self, obs, action, next_obs, delta: float = 0.0, *, entity_feature=None, learn: bool = True) -> None:
        if not learn:
            return
        phi = self._phi(obs, action)
        err = float(np.clip(delta, -5.0, 5.0)) - float(self.w @ phi)
        self.w += (0.15 / (float(np.dot(phi, phi)) + 1.0)) * float(np.clip(err, -3.0, 3.0)) * phi

    def idle_tick(self, do_replay: bool = True) -> dict[str, float]:
        return {"tension": 0.0}


class LIFSpikingBaseline:
    """Lightweight heterogeneous Leaky Integrate-and-Fire SNN with Hebbian reward-modulated plasticity.

    Evaluated fairly on identical observation/action budgets without assuming superiority over simpler models.
    """

    def __init__(self, latent_dim: int = 12, n_neurons: int = 24, seed: int = 0) -> None:
        self.dim = int(latent_dim)
        self.n_neurons = int(n_neurons)
        self.rng = np.random.default_rng(int(seed))
        self.w_in = self.rng.normal(0.0, 0.35, size=(self.n_neurons, 2 * self.dim))
        self.w_out = np.zeros(self.n_neurons, dtype=np.float64)
        self.v_mem = np.zeros(self.n_neurons, dtype=np.float64)
        self.last_rate = np.zeros(self.n_neurons, dtype=np.float64)

    def _spike_rate(self, obs, act, steps: int = 6) -> np.ndarray:
        z = np.concatenate([_project_vec(obs, self.dim), _project_vec(act, self.dim)])
        curr = self.w_in @ z
        v = np.zeros(self.n_neurons, dtype=np.float64)
        spikes = np.zeros(self.n_neurons, dtype=np.float64)
        for _ in range(steps):
            v = 0.72 * v + 0.35 * curr
            fired = (v >= 0.65).astype(np.float64)
            spikes += fired
            v = v * (1.0 - fired)
        return spikes / float(steps)

    def select_action(self, obs, candidate_actions, *, candidate_entity_features=None, greedy: bool = False, rng_override=None):
        k = len(candidate_actions)
        scores = np.array([float(self.w_out @ self._spike_rate(obs, a)) for a in candidate_actions], dtype=np.float64)
        gen = rng_override if rng_override is not None else self.rng
        if greedy:
            return int(np.argmax(scores)), {}
        logits = np.clip(6.0 * (scores - float(np.max(scores))), -40.0, 0.0)
        p = np.exp(logits); p /= float(np.sum(p))
        return int(gen.choice(k, p=p)), {}

    def observe(self, obs, action, next_obs, delta: float = 0.0, *, entity_feature=None, learn: bool = True) -> None:
        if not learn:
            return
        rate = self._spike_rate(obs, action)
        mod = float(np.clip(delta, -3.0, 3.0)) if abs(delta) > 1e-9 else 0.15
        self.w_out = 0.992 * self.w_out + 0.08 * mod * rate
        self.last_rate = rate

    def idle_tick(self, do_replay: bool = True) -> dict[str, float]:
        self.v_mem *= 0.5
        return {"tension": 0.0}


# ---------------------------------------------------------------------------
# Section XIV Reverse Research: Pure Non-Autonomous Composite Replacement
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"[a-zA-Z]{4,}|[\u4e00-\u9fff]{2,}")


class SimpleNonAutonomousComposite:
    """Section XIV Reverse Research Baseline: ZERO autonomous cognition.

    Combines ONLY: deterministic rules + word-frequency statistics + lexical retrieval +
    fixed non-LLM sentence templates. Used to stress-test whether open-ended ideation metrics
    can be passed without any genuine cognitive mechanism!
    """

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.word_freq: dict[str, int] = {}
        self.history: list[str] = []

    def ingest(self, text: str) -> None:
        self.history.append(text)
        for w in _WORD_RE.findall(text.lower()):
            self.word_freq[w] = self.word_freq.get(w, 0) + 1

    def generate_note(self) -> str:
        if not self.history:
            return "[SILENT]"
        # Pick rarest shared keywords across last 2 entries and plug into fixed rule template
        if len(self.history) >= 2:
            w1 = [w for w in _WORD_RE.findall(self.history[-2].lower()) if w not in ("entry", "record", "noted", "earlier")]
            w2 = [w for w in _WORD_RE.findall(self.history[-1].lower()) if w not in ("entry", "record", "noted", "earlier")]
            k1 = w1[0] if w1 else "item"
            k2 = w2[0] if w2 else "event"
            return f"Check whether {k1} relates to {k2}?"
        top = sorted(self.word_freq.items(), key=lambda x: (-x[1], x[0]))[:2]
        a = top[0][0] if top else "note"
        b = top[1][0] if len(top) > 1 else "record"
        return f"Review {a} and {b}."
