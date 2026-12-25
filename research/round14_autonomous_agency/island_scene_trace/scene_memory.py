"""Shared centered-key prior-mean delta-rule memory & matched-strength readout helpers.

Reuses:
- snn_reentry.reentry.{snn, mapping, protocol}
- island_feedback_probe.feedback_proto.{CenteredDeltaState, write_centered_delta, ...}

No reward, keyword, topic slot, or future-data leakage.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
SNN_ROOT = R14_ROOT / "snn_reentry"
FB_ROOT = R14_ROOT / "island_feedback_probe"
for _p in (str(SNN_ROOT), str(FB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from feedback_proto import (  # type: ignore
    CenteredDeltaState,
    CenteredEpisodeAccumulator,
    DEFAULT_ACTIVITY_MAX_NORM,
    DEFAULT_DELTA_ETA,
    DEFAULT_MEAN_LR,
    DEFAULT_STEP_DECAY,
    EPS,
    bound_l2,
    centered_snn_query,
    raw_snn_activity,
    read_centered_delta,
    spatial_center_and_bound,
    write_centered_delta,
)
from reentry.mapping import SharedMaps, build_shared_maps, project_hidden  # type: ignore
from reentry.protocol import Protocol, load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore


def matrix_spectrum_stats(mat: np.ndarray) -> dict[str, Any]:
    m = np.asarray(mat, dtype=np.float64)
    fro = float(np.linalg.norm(m))
    if fro <= 1e-12:
        return {
            "fro": 0.0,
            "s1": 0.0,
            "s2": 0.0,
            "top5": [0.0, 0.0, 0.0, 0.0, 0.0],
            "s1_energy_frac": 0.0,
            "effective_rank": 0.0,
        }
    svals = np.linalg.svd(m, compute_uv=False)
    s_sum = float(np.sum(svals))
    e_sum = float(np.sum(svals ** 2))
    p = svals / (s_sum + 1e-30)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-30))))
    top5 = [float(x) for x in svals[:5]]
    while len(top5) < 5:
        top5.append(0.0)
    return {
        "fro": fro,
        "s1": float(svals[0]),
        "s2": float(svals[1]) if svals.size > 1 else 0.0,
        "top5": top5,
        "s1_energy_frac": float((svals[0] ** 2) / (e_sum + 1e-30)),
        "effective_rank": eff_rank,
    }


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def evolve_silent_steps(
    snn: PlasticSNN,
    state: CenteredDeltaState,
    steps: int,
    *,
    noise_rng: np.random.Generator | None = None,
    noise_sigma: float = 0.0,
    step_decay: float = DEFAULT_STEP_DECAY,
    stop_on_spike: bool = False,
) -> dict[str, Any]:
    """Advance silent steps with real M decay and no text/KV/timer injection."""
    steps_run = 0
    event = False
    first_neurons: list[int] = []
    total_spikes = 0
    for _ in range(int(steps)):
        steps_run += 1
        state.decay_silent(step_decay)
        noise = (
            noise_rng.normal(0.0, float(noise_sigma), size=snn.cfg.n_neurons)
            if (noise_rng is not None and float(noise_sigma) > 0.0)
            else None
        )
        res = snn.step(u=None, noise=noise, plastic=True)
        total_spikes += int(res.spike_count)
        if res.event:
            event = True
            first_neurons = [int(i) for i in np.flatnonzero(res.spikes)]
            if stop_on_spike:
                break
    return {
        "steps_run": steps_run,
        "event": event,
        "event_step": steps_run if event else None,
        "first_neurons": first_neurons,
        "total_spikes": total_spikes,
    }


def make_matched_readout(
    raw_v: np.ndarray,
    target_norm: float,
    *,
    min_raw_norm: float = 1e-6,
) -> tuple[np.ndarray, dict[str, float]]:
    """Scale a control readout vector to match ||v_orig|| WITHOUT inflating near-zero noise."""
    v = np.asarray(raw_v, dtype=np.float64).reshape(-1)
    raw_n = float(np.linalg.norm(v))
    tgt = float(target_norm)
    if raw_n <= float(min_raw_norm) or tgt <= float(min_raw_norm):
        return np.zeros_like(v), {
            "raw_norm": raw_n,
            "target_norm": tgt,
            "scaled_norm": 0.0,
            "scale": 0.0,
            "skipped_near_zero": 1.0 if raw_n <= float(min_raw_norm) else 0.0,
        }
    scale = tgt / raw_n
    out = v * scale
    return out, {
        "raw_norm": raw_n,
        "target_norm": tgt,
        "scaled_norm": float(np.linalg.norm(out)),
        "scale": scale,
        "skipped_near_zero": 0.0,
    }


def compute_fusion_alpha(v_norm: float, nbar: float) -> float:
    if v_norm <= 1e-12:
        return 0.0
    return float(0.5 * np.tanh(float(v_norm) / (float(nbar) + EPS)))


def compute_single_step_fused(h0: np.ndarray, v_read: np.ndarray, nbar: float) -> tuple[np.ndarray, dict[str, float]]:
    """Reference numpy implementation matching the PyTorch layer-18 single-step hook."""
    h = np.asarray(h0, dtype=np.float64).reshape(-1)
    v = np.asarray(v_read, dtype=np.float64).reshape(-1)
    h_norm = float(np.linalg.norm(h))
    v_norm = float(np.linalg.norm(v))
    if h_norm <= 1e-12 or v_norm <= 1e-12:
        return h.copy(), {"h0_norm": h_norm, "v_norm": v_norm, "alpha": 0.0, "effective_delta_norm": 0.0}
    alpha = compute_fusion_alpha(v_norm, nbar)
    v_unit = v / v_norm
    h_new = (1.0 - alpha) * h + alpha * h_norm * v_unit
    return h_new, {
        "h0_norm": h_norm,
        "v_norm": v_norm,
        "alpha": alpha,
        "effective_delta_norm": float(np.linalg.norm(h_new - h)),
    }


def shuffled_key_readout(m_mat: np.ndarray, s_vec: np.ndarray, perm_seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(int(perm_seed)))
    perm = rng.permutation(s_vec.size)
    s_perm = s_vec[perm]
    if float(np.linalg.norm(s_perm)) <= 1e-12 or float(np.linalg.norm(m_mat)) <= 1e-12:
        return np.zeros(m_mat.shape[1], dtype=np.float64), s_perm
    return m_mat.T @ s_perm, s_perm


def keyfree_mean_hres_readout(h_res_list: list[np.ndarray]) -> np.ndarray:
    """Equal-weight key-free mean of pre-update h_res vectors across written episodes.

    Does NOT multiply by the spatially centered SNN key (which cancels column sums to 0).
    """
    if not h_res_list:
        return np.zeros(0, dtype=np.float64)
    arr = [np.asarray(x, dtype=np.float64).reshape(-1) for x in h_res_list]
    return np.mean(np.stack(arr, axis=0), axis=0)


def legacy_mean_m_diagnostic(m_mat: np.ndarray) -> float:
    """Diagnostic norm of mean(M, axis=0); mathematically ~0 when keys are centered."""
    if m_mat.size == 0:
        return 0.0
    return float(np.linalg.norm(np.mean(m_mat, axis=0)))


def keyfree_mean_readout(m_mat: np.ndarray) -> np.ndarray:
    """Legacy diagnostic helper retained for reference only (expected ~0 under centered keys)."""
    if float(np.linalg.norm(m_mat)) <= 1e-12:
        return np.zeros(m_mat.shape[1], dtype=np.float64)
    return np.mean(m_mat, axis=0)


def step0_distribution_metrics(
    logp_a: np.ndarray,
    logp_b: np.ndarray,
) -> dict[str, float]:
    """Full-vocabulary step-0 distribution distance (TV, KL(a||b), JS, L2 logp)."""
    la = np.asarray(logp_a, dtype=np.float64)
    lb = np.asarray(logp_b, dtype=np.float64)
    pa = np.exp(la)
    pb = np.exp(lb)
    tv = float(0.5 * np.sum(np.abs(pa - pb)))
    kl_ab = float(np.sum(pa * (la - lb)))
    m = 0.5 * (pa + pb)
    log_m = np.log(m + 1e-30)
    js = float(0.5 * np.sum(pa * (la - log_m)) + 0.5 * np.sum(pb * (lb - log_m)))
    l2_logp = float(np.linalg.norm(la - lb))
    return {"tv": tv, "kl_ab": kl_ab, "js": js, "l2_logp": l2_logp}


def token_bias_alignment(
    logp_arm: np.ndarray,
    logp_ctrl: np.ndarray,
    target_token_ids: list[int],
    vocab_size: int,
) -> dict[str, Any]:
    """Researcher-side surface token distribution tendency (NOT semantic proof)."""
    valid = [int(t) for t in target_token_ids if 0 <= int(t) < int(vocab_size)]
    if not valid:
        return {"n_tokens": 0, "mean_delta_logp": None, "cos_delta_vs_q": None}
    delta = np.asarray(logp_arm, dtype=np.float64) - np.asarray(logp_ctrl, dtype=np.float64)
    counts = np.bincount(np.asarray(valid, dtype=np.int64), minlength=int(vocab_size)).astype(np.float64)
    q = counts / np.sum(counts)
    return {
        "n_tokens": len(valid),
        "n_unique": int(np.count_nonzero(counts)),
        "mean_delta_logp": float(np.dot(delta, q)),
        "cos_delta_vs_q": cosine_sim(delta, q),
    }


def make_shared_context(hidden_dim: int, proto: Protocol | None = None) -> tuple[Protocol, SharedMaps]:
    p = load_protocol() if proto is None else proto
    maps = build_shared_maps(hidden_dim=int(hidden_dim), seeds=p.seeds, snn=p.snn, branch=p.branch)
    return p, maps


__all__ = [
    "CenteredDeltaState",
    "CenteredEpisodeAccumulator",
    "DEFAULT_ACTIVITY_MAX_NORM",
    "DEFAULT_DELTA_ETA",
    "DEFAULT_MEAN_LR",
    "DEFAULT_STEP_DECAY",
    "EPS",
    "PlasticSNN",
    "SharedMaps",
    "bound_l2",
    "centered_snn_query",
    "compute_fusion_alpha",
    "compute_single_step_fused",
    "cosine_sim",
    "evolve_silent_steps",
    "keyfree_mean_hres_readout",
    "keyfree_mean_readout",
    "legacy_mean_m_diagnostic",
    "make_matched_readout",
    "make_shared_context",
    "matrix_spectrum_stats",
    "project_hidden",
    "raw_snn_activity",
    "read_centered_delta",
    "shuffled_key_readout",
    "spatial_center_and_bound",
    "step0_distribution_metrics",
    "token_bias_alignment",
    "write_centered_delta",
]
