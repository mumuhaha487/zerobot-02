"""Shared bounded motor competition. Time is measured in simulated milliseconds."""
import math

import numpy as np


DEFAULT_STRENGTH = 1.6
STEP_MS = 25.0
TAU_MS = 30.0
READOUT_GAIN = .75


def advance(logits, state, mask=None, duration_ms=200, strength=DEFAULT_STRENGTH):
    """Advance one motor circuit for all rows; inactive physical ports have zero mass."""
    z = np.asarray(logits, dtype=float)
    x = np.asarray(state, dtype=float)
    if z.ndim != 2 or z.shape != x.shape or z.shape[1] != 4:
        raise ValueError('logits and state must have the same (batch, 4) shape')
    if not math.isfinite(duration_ms) or duration_ms < 0 or not math.isfinite(strength) or strength < 0:
        raise ValueError('duration and feedback gain must be finite and nonnegative')
    valid = None if mask is None else np.asarray(mask, dtype=bool)
    if valid is not None and (valid.shape != (4,) or not valid.any()):
        raise ValueError('mask must select at least one of four ports')
    # Only potential differences drive the competition: each peer subtracts its share.
    if valid is not None:
        z, x = z[:, valid], x[:, valid]
    u = z - z.mean(axis=1, keepdims=True)
    if strength == 0.0:
        alpha = -math.expm1(-duration_ms / TAU_MS)
        x = x + alpha * (np.tanh(u) - x)
    else:
        n = int(math.ceil(duration_ms / STEP_MS))
        if n:
            a = -math.expm1(-duration_ms / (n * TAU_MS))
            if x.shape[1] == 2:
                # Antisymmetric target: the mean leaks away; the difference is scalar.
                d = (x[:, 1] - x[:, 0]) * .5
                cm = (x[:, 0] + x[:, 1]) * (.5 * math.exp(-duration_ms / TAU_MS))
                for _ in range(n):
                    d = d + a * (np.tanh(u[:, 1] + strength * d) - d)
                x = np.stack((cm - d, cm + d), axis=1)
            else:
                for _ in range(n):
                    peer = x.mean(axis=1, keepdims=True)
                    x = x + a * (np.tanh(u + strength * (x - peer)) - x)
    score = z + READOUT_GAIN * x
    rates = np.exp(score - score.max(axis=1, keepdims=True))
    p = rates / rates.sum(axis=1, keepdims=True)
    if valid is None:
        return p, x
    prob, expanded = np.zeros_like(logits, dtype=float), np.zeros_like(logits, dtype=float)
    prob[:, valid], expanded[:, valid] = p, x
    return prob, expanded
