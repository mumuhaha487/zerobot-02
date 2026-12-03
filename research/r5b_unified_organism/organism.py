"""Text-only perception and a shared, energy-trained rate-circuit body (CPU only)."""

import math
import random
import re
from collections import Counter
from typing import Protocol


class PerceptionBridge(Protocol):
    """Emit a bounded anonymous code; equal perceptual bins have identical vectors."""

    def encode(self, text: str) -> tuple[float, ...]: ...


def _words(text):
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def _unit(row):
    length = math.sqrt(sum(v * v for v in row.values()))
    return {k: v / length for k, v in row.items()} if length else {}


def _dot(x, y):
    return sum(v * y.get(k, 0.) for k, v in x.items())


class BoWBridge:
    """Frozen TF-IDF/spherical k-means fitted on training strings, without labels."""

    def __init__(self, idf, centers):
        self.idf, self.centers = idf, centers

    @classmethod
    def fit(cls, train_texts, k=5):
        # Canonical bags make both fitting and inference invariant to word order.
        docs = sorted(set(tuple(sorted(_words(t))) for t in train_texts))
        if not docs or k < 1:
            raise ValueError("BoW fitting needs training text and k >= 1")
        freq = Counter(w for doc in docs for w in set(doc))
        idf = {w: 1. + math.log((1. + len(docs)) / (1. + n)) for w, n in freq.items()}
        rows = [_unit({w: c * idf[w] for w, c in Counter(d).items()}) for d in docs]
        k = min(k, len(rows))
        centers = [rows[0]]
        best = [_dot(x, centers[0]) for x in rows]
        for _ in range(1, k):
            centers.append(rows[min(range(len(rows)), key=best.__getitem__)])
            best = [max(s, _dot(x, centers[-1])) for s, x in zip(best, rows)]
        for _ in range(10):
            groups = [Counter() for _ in centers]
            for x in rows:
                j = max(range(k), key=lambda i: _dot(x, centers[i]))
                groups[j].update(x)
            new = [_unit(group) if group else old for group, old in zip(groups, centers)]
            if new == centers:
                break
            centers = new
        return cls(idf, centers)

    def encode(self, text):
        counts = Counter(sorted(_words(text)))
        x = {w: c * self.idf[w] for w, c in counts.items() if w in self.idf}
        k = len(self.centers)
        j = max(range(k), key=lambda i: _dot(x, self.centers[i])) if x else k
        return tuple(float(i == j) for i in range(k + 1))


def _observation(vector):
    values = tuple(map(float, vector))
    if not values or not all(map(math.isfinite, values)):
        raise ValueError("expected finite anonymous sensory vector")
    return (0, *values)


def _mask(allowed):
    a = tuple(sorted(allowed))
    if not a or len(set(a)) != len(a) or any(i not in (0, 1, 2) for i in a):
        raise ValueError("motor mask must contain distinct action indices in 0..2")
    return a


def _rates(scores, legal, explore):
    """Four relaxation steps of excitatory self-drive / lateral inhibition."""
    n = len(legal)
    if n == 1:
        return tuple(float(j == legal[0]) for j in range(3))
    ordered = sorted((scores[a] for a in legal), reverse=True)
    center = .5 * (ordered[0] + ordered[1])
    drive = [13. * (scores[a] - center) for a in legal]
    v = [0.] * n
    for _ in range(4):
        mean = sum(v) / n
        v = [math.tanh(u + 1.20 * (r - mean)) for u, r in zip(drive, v)]
    logits = [2.2 * r + .65 * u for u, r in zip(drive, v)]
    top = max(logits)
    ex = [math.exp(x - top) for x in logits]
    z = sum(ex)
    noise = .16 if explore else .01
    out = [0.] * 3
    for a, w in zip(legal, ex):
        out[a] = (1. - noise) * w / z + noise / n
    return tuple(out)


class Body:
    """One policy for all ecologies. Input: sensory bins, legal motors, metered flow."""

    MODES = ("dual", "model_free", "stateless")
    GAMMA = .97
    LAMBDA = .91

    def __init__(self, mode="dual", seed=0):
        if mode not in self.MODES:
            raise ValueError("unknown body mode: " + str(mode))
        self.mode = mode
        self.rng = random.Random(seed)
        self.fast, self.slow, self.trace, self.baseline = {}, {}, {}, {}
        self.R, self.T, self.anchor = {}, {}, {}
        self._last = None

    def begin(self):
        """A new encounter has no motor eligibility from the preceding encounter."""
        self.trace.clear()
        self._last = None

    def _return(self, key):
        n, r = self.R.get(key, (0, 0.))
        return n / (n + 1.) * r

    def _drift(self, key):
        n, r = self.R.get(key, (0, 0.))
        return abs(r - self.anchor.get(key, r)) if n >= 10 else 0.

    def _probs(self, s, legal, explore, horizon):
        if horizon not in (1, 2):
            raise ValueError("decision horizon must be one or two")
        if self.mode == "stateless":
            return tuple(1. / len(legal) if a in legal else 0. for a in range(3))
        slow = self.slow.get(s, (0., 0., 0.))
        fast = self.fast.get(s, slow)
        motor = [(.50 * f + .50 * w) if explore else w for f, w in zip(fast, slow)]
        if self.mode == "model_free":
            return _rates(motor, legal, explore)
        q = [0.] * 3
        n_seen, drift, choice = 0, 0., 0.
        for a in legal:
            key = s, a
            n_seen += self.R.get(key, (0, 0.))[0]
            q[a] = self._return(key)
            drift = max(drift, self._drift(key))
            if horizon == 2:
                for (dest, options), mass in self.T.get(key, {}).items():
                    q[a] += self.GAMMA * mass * max(self._return((dest, b)) for b in options)
                    drift = max(drift, mass * max(self._drift((dest, b)) for b in options))
                choice = max(choice, sum(m for (_, bs), m in self.T.get(key, {}).items()
                                         if len(bs) > 1))
        # Prediction gets more weight where another choice is reachable or where
        # recent metered outcomes have shifted from their long-run estimate.
        trust = n_seen / (n_seen + 9.) * (.30 + .67 * max(choice, min(1., (drift / .075) ** 2)))
        scores = [(1. - trust) * w + trust * expected for w, expected in zip(motor, q)]
        return _rates(scores, legal, explore)

    def probs(self, obs, allowed, explore=False, horizon=2):
        return self._probs(_observation(obs), _mask(allowed), explore, horizon)

    def choose(self, obs, allowed, explore=True, u=None, horizon=2):
        s, legal = _observation(obs), _mask(allowed)
        p = self._probs(s, legal, explore, horizon)
        if self.mode != "stateless":
            self._last = s, legal, explore, horizon, p
        u = self.rng.random() if u is None else float(u)
        if not 0. <= u < 1.:
            raise ValueError("choice quantile must be in [0, 1)")
        for a in legal[:-1]:
            u -= p[a]
            if u < 0.:
                return a
        return legal[-1]

    def _model_step(self, s, a, flow, dest=None, allowed=()):
        key = s, a
        n, old = self.R.get(key, (0, 0.))
        n += 1
        step = max(1. / n, .10)
        r = old + step * (flow - old)
        anchor = self.anchor.get(key, old if n > 1 else r)
        self.anchor[key] = anchor + .012 * (r - anchor)
        self.R[key] = n, r
        edges = self.T.setdefault(key, {})
        for target in edges:
            edges[target] *= 1. - step
        if dest is not None:
            target = dest, allowed
            edges[target] = edges.get(target, 0.) + step

    def update(self, obs, action, allowed, flows, next_obs=None, next_allowed=(),
               *, explore=True, horizon=2):
        """Learn after delivery, in order. Idle ticks are not additional decisions.

        A one-tick action can lead to an actual next observation. With multiple
        ticks, the sole intermediate option is passive waiting. Its publicly
        observable state contains the last sensory bin and the motor just used.
        """
        s, legal = _observation(obs), _mask(allowed)
        if action not in legal:
            raise ValueError("ineligible motor")
        ticks = (float(flows),) if isinstance(flows, (int, float)) else tuple(map(float, flows))
        if not ticks or not all(map(math.isfinite, ticks)):
            raise ValueError("expected finite metered energy increments")
        if next_obs is None and next_allowed:
            raise ValueError("next motors without a next observation")
        if next_obs is not None and len(ticks) != 1:
            raise ValueError("deliver passive settlement before the next decision")
        dest = _observation(next_obs) if next_obs is not None else None
        options = _mask(next_allowed) if dest is not None else ()
        if self.mode == "stateless":
            self._last = None
            return
        tag = (s, legal, explore, horizon)
        p = (self._last[-1] if self._last and self._last[:4] == tag
             else self._probs(*tag))
        self._last = None
        for offset, delta in enumerate(ticks):
            for row in self.trace.values():
                for j in range(3):
                    row[j] *= self.LAMBDA
            if offset == 0:
                row = self.trace.setdefault(s, [0.] * 3)
                for j in legal:
                    row[j] += (j == action) - p[j]
            idx = s, offset
            base = self.baseline.get(idx, 0.)
            error = delta - base
            self.baseline[idx] = base + .045 * error
            for k, eligibility in self.trace.items():
                slow = self.slow.setdefault(k, [0.] * 3)
                fast = self.fast.get(k)
                if fast is None:
                    fast = self.fast[k] = slow.copy()
                for j, e in enumerate(eligibility):
                    fast[j] = max(-.27, min(.27, .9996 * fast[j] + .28 * error * e))
                    slow[j] += .028 * (fast[j] - slow[j])
        if self.mode == "dual":
            if len(ticks) > 1:
                dest, options = (1, action, *s[1:]), (0,)
                settlement = sum(self.GAMMA ** t * d for t, d in enumerate(ticks[1:]))
                self._model_step(dest, 0, settlement)
            self._model_step(s, action, ticks[0], dest, options)

    def export_persistent(self):
        """JSON whitelist: consolidated weights, physical transitions and energy."""
        return {
            "slow": [[list(s), w.copy()] for s, w in sorted(self.slow.items())],
            "T": [[list(s), a, [[list(d), list(bs), p] for (d, bs), p in sorted(edges.items())]]
                  for (s, a), edges in sorted(self.T.items())],
            "R": [[list(s), a, n, r] for (s, a), (n, r) in sorted(self.R.items())],
        }

    @classmethod
    def from_persistent(cls, payload, *, mode="dual", seed=0):
        if set(payload) != {"slow", "T", "R"}:
            raise ValueError("invalid cold-restart whitelist")
        b = cls(mode, seed)
        if mode != "stateless":
            b.slow = {tuple(s): list(w) for s, w in payload["slow"]}
        if mode == "dual":
            b.R = {(tuple(s), a): (n, r) for s, a, n, r in payload["R"]}
            b.T = {(tuple(s), a): {(tuple(d), tuple(bs)): p for d, bs, p in edges}
                   for s, a, edges in payload["T"]}
        return b

    def cold(self, seed=0):
        return self.from_persistent(self.export_persistent(), mode=self.mode, seed=seed)

    def swap_slow(self, other):
        self.slow, other.slow = other.slow, self.slow

    def clear_slow(self):
        self.slow = {}
