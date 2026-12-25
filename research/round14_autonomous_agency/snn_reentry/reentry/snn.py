"""Minimal local-plastic LIF SNN and content-free silence evolution.

Shared state kept across phases: the recurrent weight matrix W plus membrane,
refractory, eligibility traces, and filtered spike trace.  There is no slot for
the first answer, no answer vector, no KV state, and no protected first item.
STDP is local (pre/post traces and spikes only); there is no reward or label.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import ProtocolError, SNNConfig, sha256_bytes


@dataclass
class StepResult:
    spike_count: int
    spikes: np.ndarray
    v_mean: float
    v_max: float
    event: bool


@dataclass
class SilenceResult:
    mode: str
    steps_run: int
    event: bool
    event_step: int | None
    spike_counts: list[int]
    noise_sigma: float
    end_digest: str


class PlasticSNN:
    """LIF network with local trace-based STDP.

    W_rec[post, pre]: rows index post-synaptic neurons and columns index
    pre-synaptic neurons.  In `W_rec @ last_spikes`, the pre-synaptic column
    decides the current sign: excitatory pre-synaptic columns j < n_exc stay in
    [0, w_max], and inhibitory pre-synaptic columns j >= n_exc stay in
    [-w_max, 0].  Thus an inhibitory neuron's spikes inhibit post-synaptic
    targets instead of only suppressing other inhibitory cells.
    """

    def __init__(self, cfg: SNNConfig, seed: int) -> None:
        self.cfg = cfg
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        n = cfg.n_neurons
        self.n_exc = int(cfg.n_exc)
        self.n_inh = int(cfg.n_inh)
        self.input_weights = rng.normal(
            0.0, float(cfg.input_weight_scale) / math.sqrt(max(1, cfg.n_input_features)),
            size=(n, int(cfg.n_input_features)),
        ).astype(np.float64)
        rec = np.abs(rng.normal(0.0, float(cfg.w_init_scale), size=(n, n)))
        pre_sign = np.ones(n, dtype=np.float64)
        pre_sign[self.n_exc:] = -1.0
        rec = rec * pre_sign[None, :]
        np.fill_diagonal(rec, 0.0)
        self.w_rec = self._clip_weights(rec)

        self.v_mem = np.full(n, float(cfg.v_rest), dtype=np.float64)
        self.refractory = np.zeros(n, dtype=np.int64)
        self.last_spikes = np.zeros(n, dtype=bool)
        self.pre_trace = np.zeros(n, dtype=np.float64)
        self.post_trace = np.zeros(n, dtype=np.float64)
        self.r_trace = np.zeros(n, dtype=np.float64)

    def _clip_weights(self, w: np.ndarray) -> np.ndarray:
        out = np.asarray(w, dtype=np.float64).copy()
        wmax = float(self.cfg.w_max)
        out[:, : self.n_exc] = np.clip(out[:, : self.n_exc], 0.0, wmax)
        out[:, self.n_exc:] = np.clip(out[:, self.n_exc:], -wmax, 0.0)
        np.fill_diagonal(out, 0.0)
        return out

    def copy(self) -> "PlasticSNN":
        other = object.__new__(PlasticSNN)
        other.cfg = self.cfg
        other.n_exc = self.n_exc
        other.n_inh = self.n_inh
        other.input_weights = self.input_weights.copy()
        other.w_rec = self.w_rec.copy()
        other.v_mem = self.v_mem.copy()
        other.refractory = self.refractory.copy()
        other.last_spikes = self.last_spikes.copy()
        other.pre_trace = self.pre_trace.copy()
        other.post_trace = self.post_trace.copy()
        other.r_trace = self.r_trace.copy()
        return other

    def step(
        self,
        *,
        u: np.ndarray | None = None,
        noise: np.ndarray | None = None,
        plastic: bool = True,
    ) -> StepResult:
        cfg = self.cfg
        n = cfg.n_neurons
        if u is not None:
            uv = np.asarray(u, dtype=np.float64).reshape(-1)
            if uv.size != cfg.n_input_features or not np.all(np.isfinite(uv)):
                raise ProtocolError("SNN input vector has wrong shape or non-finite values")
        if noise is not None:
            nv = np.asarray(noise, dtype=np.float64).reshape(-1)
            if nv.size != n or not np.all(np.isfinite(nv)):
                raise ProtocolError("SNN noise vector has wrong shape or non-finite values")
        else:
            nv = None

        current = self.w_rec @ self.last_spikes.astype(np.float64)
        if u is not None:
            current = current + float(cfg.input_gain) * (self.input_weights @ uv)
        if nv is not None:
            current = current + nv

        active = self.refractory <= 0
        v_candidate = float(cfg.v_rest) + float(cfg.membrane_decay) * (self.v_mem - float(cfg.v_rest)) + current
        spikes = active & (v_candidate >= float(cfg.v_th))

        new_v = self.v_mem.copy()
        new_ref = np.maximum(0, self.refractory - 1)
        new_v[~active] = float(cfg.v_reset)
        still_active = active & ~spikes
        new_v[still_active] = v_candidate[still_active]
        new_v[spikes] = float(cfg.v_reset)
        new_ref[spikes] = int(cfg.refractory_steps)

        if plastic and np.any(spikes):
            pre_prev = self.pre_trace
            post_prev = self.post_trace
            s = spikes.astype(np.float64)
            # Local STDP: LTP when a post spike follows pre activity; LTD when a
            # pre spike follows prior post activity. No labels, reward, or target.
            dw = float(cfg.a_plus) * np.outer(s, pre_prev) - float(cfg.a_minus) * np.outer(post_prev, s)
            self.w_rec = self._clip_weights(self.w_rec + dw)

        self.pre_trace = float(cfg.trace_decay) * self.pre_trace + spikes.astype(np.float64)
        self.post_trace = float(cfg.trace_decay) * self.post_trace + spikes.astype(np.float64)
        self.r_trace = float(cfg.r_trace_decay) * self.r_trace + spikes.astype(np.float64)
        self.v_mem = new_v
        self.refractory = new_ref
        self.last_spikes = spikes
        count = int(spikes.sum())
        return StepResult(
            spike_count=count,
            spikes=spikes.copy(),
            v_mean=float(np.mean(new_v)),
            v_max=float(np.max(new_v)),
            event=bool(count >= int(cfg.event_min_spikes)),
        )

    def state_arrays(self) -> dict[str, np.ndarray]:
        return {
            "w_rec": self.w_rec,
            "input_weights": self.input_weights,
            "v_mem": self.v_mem,
            "refractory": self.refractory,
            "last_spikes": self.last_spikes,
            "pre_trace": self.pre_trace,
            "post_trace": self.post_trace,
            "r_trace": self.r_trace,
        }

    def digest(self) -> str:
        h = hashlib.sha256()
        for name, arr in self.state_arrays().items():
            a = np.ascontiguousarray(arr)
            h.update(name.encode("ascii"))
            h.update(a.dtype.str.encode("ascii"))
            h.update(a.tobytes())
        return h.hexdigest()

    def save_npz(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **self.state_arrays())


def evolve_silence(snn: PlasticSNN, mode: str, noise_seed: int) -> SilenceResult:
    """Evolve with no observations and no dialogue wrapper.

    `silent_exact`: zero external input and zero noise.
    `background_noise`: zero external input plus content-free Gaussian current
    noise from a dedicated RNG stream (fixed sigma).  Event criterion is purely
    the spike threshold every step; no step relaxes it and no step forces a call.
    """
    cfg = snn.cfg
    if mode not in ("silent_exact", "background_noise"):
        raise ProtocolError(f"unknown silence mode: {mode}")
    rng = np.random.Generator(np.random.PCG64(int(noise_seed))) if mode == "background_noise" else None
    sigma = float(cfg.noise_sigma) if mode == "background_noise" else 0.0
    counts: list[int] = []
    event_step: int | None = None
    for step in range(1, int(cfg.max_silence_steps) + 1):
        noise = rng.normal(0.0, sigma, size=cfg.n_neurons) if rng is not None else None
        res = snn.step(u=None, noise=noise, plastic=True)
        counts.append(res.spike_count)
        if res.event:
            event_step = step
            break
    return SilenceResult(
        mode=mode,
        steps_run=len(counts),
        event=event_step is not None,
        event_step=event_step,
        spike_counts=counts,
        noise_sigma=sigma,
        end_digest=snn.digest(),
    )
