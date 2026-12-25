"""Explicit, phase-local random streams and token sampling.

No seed is derived from elapsed ticks, wake time, first-segment length, or a
previous random draw.  Each phase/arm gets a fresh RNG from a frozen named seed.
"""
from __future__ import annotations

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(int(seed)))


def sample_next_token(
    logits: np.ndarray,
    *,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    rng: np.random.Generator,
    previous_token_ids: list[int] | tuple[int, ...] = (),
) -> int:
    """Sample one token id from a 1-D logit vector.

    Temperature 0.0 is deterministic greedy decoding and consumes no RNG draw.
    The RNG must already belong to the current phase only.
    """
    arr = np.asarray(logits, dtype=np.float64).reshape(-1).copy()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("logits must be a non-empty finite vector")

    if repetition_penalty != 1.0 and previous_token_ids:
        for tok in dict.fromkeys(int(t) for t in previous_token_ids):
            if 0 <= tok < arr.size:
                arr[tok] = arr[tok] / repetition_penalty if arr[tok] > 0 else arr[tok] * repetition_penalty

    if temperature <= 0.0:
        return int(np.argmax(arr))

    scaled = arr / float(temperature)
    scaled -= float(np.max(scaled))
    probs = np.exp(scaled)
    total = float(probs.sum())
    if not np.isfinite(total) or total <= 0.0:
        return int(np.argmax(arr))
    probs /= total

    if top_p < 1.0:
        order = np.argsort(-probs, kind="stable")
        sorted_probs = probs[order]
        cumulative = np.cumsum(sorted_probs)
        keep = cumulative <= float(top_p)
        # Always keep the first token above the nucleus boundary.
        keep[0] = True
        if not keep.all():
            first_over = int(np.argmax(~keep))
            keep[: first_over + 1] = True
        filtered = np.zeros_like(probs)
        filtered[order[keep]] = sorted_probs[keep]
        z = float(filtered.sum())
        if not np.isfinite(z) or z <= 0.0:
            return int(np.argmax(arr))
        probs = filtered / z

    return int(rng.choice(arr.size, p=probs))
