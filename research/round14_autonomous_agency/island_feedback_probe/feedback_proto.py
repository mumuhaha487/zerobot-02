"""Minimal centered-key delta-rule associative memory with weak bounded silent feedback.

Single mechanistic change relative to isolated_life_v1 schema v2:
  1) Spatially center the SNN activity key/query across neurons (removing the
     global uniform firing mode without zeroing out the first episode).
  2) Update associative matrix M via the online delta rule on the mean-centered
     episode hidden vector (first episode uses prior mean 0 so it is NOT zeroed out).
  3) Optionally feed readout v = M^T s back into silent SNN steps through the
     existing fixed orthonormal projector `bn_input` with smooth bounded gain
     that preserves small-signal linearity (zero stays zero, tiny NEVER inflated).

No task prompts, timers, keywords, similarity gates, rewards, or forced speech.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# Frozen prototype constants (never tuned on outputs).
DEFAULT_STEP_DECAY = 0.999
DEFAULT_DELTA_ETA = 0.2
DEFAULT_MEAN_LR = 0.2
DEFAULT_ACTIVITY_MAX_NORM = 1.0
DEFAULT_FEEDBACK_GAIN = 0.5
EPS = 1e-8


def bound_l2(vec: np.ndarray, max_norm: float = DEFAULT_ACTIVITY_MAX_NORM) -> np.ndarray:
    """Upper-bound L2 norm only; zero stays zero, small vectors are NEVER inflated."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    nrm = float(np.linalg.norm(v))
    if nrm <= 1e-12:
        return np.zeros_like(v)
    if nrm > max_norm:
        return v * (max_norm / nrm)
    return v


def spatial_center_and_bound(raw_activity: np.ndarray, max_norm: float = DEFAULT_ACTIVITY_MAX_NORM) -> np.ndarray:
    """Zero-mean across neurons (does not require prior episodes), then L2 upper-bound."""
    v = np.asarray(raw_activity, dtype=np.float64).reshape(-1)
    if v.size == 0 or not np.all(np.isfinite(v)):
        return np.zeros_like(v)
    centered = v - float(np.mean(v))
    return bound_l2(centered, max_norm=max_norm)


def raw_snn_activity(snn: Any) -> np.ndarray:
    pos_v = np.maximum(0.0, snn.v_mem - float(snn.cfg.v_rest))
    return snn.r_trace + pos_v


def centered_snn_query(snn: Any, max_norm: float = DEFAULT_ACTIVITY_MAX_NORM) -> np.ndarray:
    return spatial_center_and_bound(raw_snn_activity(snn), max_norm=max_norm)


@dataclass
class CenteredDeltaState:
    m_mat: np.ndarray          # [n_neurons, hidden_dim]
    h_mu: np.ndarray           # [hidden_dim] running mean of written episodes (0 before ep 1)
    nbar: float = 0.0          # EMA native scale of residual hidden vectors
    episodes_written: int = 0

    @classmethod
    def zeros(cls, n_neurons: int, hidden_dim: int) -> "CenteredDeltaState":
        return cls(
            m_mat=np.zeros((int(n_neurons), int(hidden_dim)), dtype=np.float64),
            h_mu=np.zeros(int(hidden_dim), dtype=np.float64),
            nbar=0.0,
            episodes_written=0,
        )

    def copy(self) -> "CenteredDeltaState":
        return CenteredDeltaState(
            m_mat=self.m_mat.copy(),
            h_mu=self.h_mu.copy(),
            nbar=float(self.nbar),
            episodes_written=int(self.episodes_written),
        )

    def decay_silent(self, step_decay: float = DEFAULT_STEP_DECAY) -> None:
        self.m_mat = self.m_mat * float(step_decay)


class CenteredEpisodeAccumulator:
    """Transient per-episode mean accumulator; discarded after one write."""

    def __init__(self, n_neurons: int, hidden_dim: int) -> None:
        self.sum_raw_phi = np.zeros(int(n_neurons), dtype=np.float64)
        self.sum_h = np.zeros(int(hidden_dim), dtype=np.float64)
        self.count = 0
        self.spikes = 0

    def add(self, h: np.ndarray, snn: Any, spike_count: int) -> None:
        self.sum_raw_phi += raw_snn_activity(snn)
        self.sum_h += np.asarray(h, dtype=np.float64).reshape(-1)
        self.count += 1
        self.spikes += int(spike_count)

    def finalize_raw(self) -> tuple[np.ndarray, np.ndarray]:
        if self.count == 0:
            return np.zeros_like(self.sum_raw_phi), np.zeros_like(self.sum_h)
        return (self.sum_raw_phi / self.count), (self.sum_h / self.count)


def write_centered_delta(
    state: CenteredDeltaState,
    a_raw: np.ndarray,
    hbar: np.ndarray,
    *,
    delta_eta: float = DEFAULT_DELTA_ETA,
    mean_lr: float = DEFAULT_MEAN_LR,
    max_norm: float = DEFAULT_ACTIVITY_MAX_NORM,
) -> tuple[CenteredDeltaState, dict[str, Any]]:
    """One delta-rule update with spatially centered key and running-mean residual target.

    Episode 1 uses prior mean 0 so the first episode is NOT zeroed out.
    Subsequent episodes subtract the prior running mean h_mu (before updating h_mu).
    """
    out = state.copy()
    a = spatial_center_and_bound(a_raw, max_norm=max_norm)
    h = np.asarray(hbar, dtype=np.float64).reshape(-1)
    a_norm = float(np.linalg.norm(a))
    h_norm = float(np.linalg.norm(h))
    if a_norm <= 1e-12 or h_norm <= 1e-12:
        return out, {"wrote": False, "a_l2": a_norm, "h_res_l2": 0.0, "err_l2": 0.0}

    if out.episodes_written == 0:
        h_res = h.copy()
        h_mu_new = h.copy()
    else:
        h_res = h - out.h_mu
        h_mu_new = (1.0 - float(mean_lr)) * out.h_mu + float(mean_lr) * h

    h_res_norm = float(np.linalg.norm(h_res))
    pred = out.m_mat.T @ a
    err = h_res - pred
    err_norm = float(np.linalg.norm(err))
    out.m_mat = out.m_mat + float(delta_eta) * np.outer(a, err)
    out.h_mu = h_mu_new

    if out.episodes_written == 0 or out.nbar <= 1e-12:
        out.nbar = h_res_norm if h_res_norm > 1e-12 else h_norm
    else:
        out.nbar = (1.0 - float(mean_lr)) * out.nbar + float(mean_lr) * h_res_norm

    cap = 4.0 * max(out.nbar, h_res_norm, h_norm, 1.0)
    m_fro = float(np.linalg.norm(out.m_mat))
    if m_fro > cap:
        out.m_mat = out.m_mat * (cap / m_fro)

    out.episodes_written += 1
    return out, {
        "wrote": True,
        "a_l2": a_norm,
        "hbar_l2": h_norm,
        "h_res_l2": h_res_norm,
        "pred_l2": float(np.linalg.norm(pred)),
        "err_l2": err_norm,
        "m_fro_after": float(np.linalg.norm(out.m_mat)),
        "nbar_after": float(out.nbar),
    }


def read_centered_delta(
    m_mat: np.ndarray,
    snn: Any,
    *,
    max_norm: float = DEFAULT_ACTIVITY_MAX_NORM,
) -> tuple[np.ndarray, np.ndarray]:
    s = centered_snn_query(snn, max_norm=max_norm)
    if float(np.linalg.norm(s)) <= 1e-12 or float(np.linalg.norm(m_mat)) <= 1e-12:
        return np.zeros(m_mat.shape[1], dtype=np.float64), s
    return m_mat.T @ s, s


def compute_silent_feedback_u(
    v_read: np.ndarray,
    nbar: float,
    bn_input: np.ndarray,
    *,
    feedback_gain: float = DEFAULT_FEEDBACK_GAIN,
) -> tuple[np.ndarray | None, float]:
    """Bounded weak current input vector for `PlasticSNN.step(u=...)`.

    Projects directly through the fixed orthonormal `bn_input` (NOT RMS-normalized!)
    so small readout vectors decay linearly to zero and are NEVER inflated to full scale.
    Strictly bounded: ||u||_2 <= feedback_gain.
    """
    g = float(feedback_gain)
    if g <= 0.0 or float(nbar) <= 1e-12:
        return None, 0.0
    v = np.asarray(v_read, dtype=np.float64).reshape(-1)
    v_norm = float(np.linalg.norm(v))
    if v_norm <= 1e-12:
        return None, 0.0
    scale = g * float(np.tanh(v_norm / (float(nbar) + EPS)))
    v_dir = v / v_norm
    u = scale * (bn_input @ v_dir)
    return u, float(np.linalg.norm(u))


def make_orthogonal_row_transform(n_neurons: int, seed: int) -> np.ndarray:
    """Norm- and singular-value-preserving orthogonal matrix Q on the SNN key axis.

    Applying M_sham = Q @ M keeps ||M||_F and all singular values exact while
    destroying the correspondence between specific SNN neurons and hidden vectors.
    """
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    mat = rng.standard_normal((int(n_neurons), int(n_neurons)))
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return np.ascontiguousarray(q * signs, dtype=np.float64)


def svd_spectrum(mat: np.ndarray, top_k: int = 8) -> dict[str, Any]:
    svals = np.linalg.svd(mat, compute_uv=False)
    top = [float(x) for x in svals[:top_k]]
    s1 = top[0] if top else 0.0
    total_e = float(np.sum(svals * svals))
    eff_rank = float((np.sum(svals) ** 2) / (np.sum(svals * svals) + 1e-18)) if s1 > 1e-12 else 0.0
    ratios = [float(x / s1) if s1 > 1e-12 else 0.0 for x in top]
    return {
        "top_singular_values": top,
        "ratio_to_s1": ratios,
        "fro_norm": float(np.sqrt(total_e)),
        "effective_rank_l1_l2": eff_rank,
        "top1_energy_frac": float((s1 * s1) / total_e) if total_e > 1e-18 else 0.0,
    }


def step_silence_with_optional_feedback(
    snn: Any,
    m_mat: np.ndarray | None,
    nbar: float,
    bn_input: np.ndarray,
    noise: np.ndarray | None,
    *,
    feedback_gain: float = 0.0,
    step_decay: float = DEFAULT_STEP_DECAY,
) -> tuple[Any, np.ndarray | None, float, float]:
    """Advance one silent SNN step with optional bounded feedback from M."""
    u_fb: np.ndarray | None = None
    u_norm = 0.0
    v_norm = 0.0
    if m_mat is not None and feedback_gain > 0.0:
        m_mat = m_mat * float(step_decay)
        v_fb, _s = read_centered_delta(m_mat, snn)
        v_norm = float(np.linalg.norm(v_fb))
        u_fb, u_norm = compute_silent_feedback_u(v_fb, nbar, bn_input, feedback_gain=feedback_gain)
    elif m_mat is not None:
        m_mat = m_mat * float(step_decay)
    res = snn.step(u=u_fb, noise=noise, plastic=True)
    return res, m_mat, u_norm, v_norm
