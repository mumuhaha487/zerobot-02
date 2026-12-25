"""Minimal local STDP + optional homeostatic plasticity wrapper and post-hoc readouts.

Literature inspiration only (NOT proof for this system, NOT task replication):
  - Bi & Poo 1998: asymmetric local STDP window
  - Turrigiano 2008: homeostatic synaptic scaling / intrinsic excitability balance
  - Lazar et al. 2009 (SORN): local STDP + synaptic normalization + IP threshold
  - Science 2010 (doi:10.1126/science.1195870): comparing spontaneous activity vs evoked

No rewards, labels, menus, rankings, keywords, timers, or interest scores enter learning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from envs_zh import FWD_PAIRS, REV_PAIRS


@dataclass(frozen=True)
class SNNVariant:
    name: str
    a_plus: float
    a_minus: float
    enable_synaptic_scaling: bool
    enable_ip_threshold: bool
    ip_eta: float = 0.0
    ip_target_rate: float = 0.05
    theta_limit: float = 0.4


def make_variants(base_a_plus: float, base_a_minus: float) -> tuple[SNNVariant, SNNVariant]:
    # Primary: exact frozen_protocol_v2 STDP rates with zero extra rule.
    raw_v2 = SNNVariant(
        name="raw_v2_stdp",
        a_plus=float(base_a_plus),
        a_minus=float(base_a_minus),
        enable_synaptic_scaling=False,
        enable_ip_threshold=False,
    )
    # Pre-registered homeostatic variant (frozen BEFORE running, zero output tuning).
    sorn_homeo = SNNVariant(
        name="sorn_homeostatic_stdp",
        a_plus=0.005,
        a_minus=0.005,
        enable_synaptic_scaling=True,
        enable_ip_threshold=True,
        ip_eta=0.002,
        ip_target_rate=0.05,
        theta_limit=0.4,
    )
    return raw_v2, sorn_homeo


class HomeostaticSNN:
    """Thin wrapper over PlasticSNN adding optional local row-sum scaling and IP threshold."""

    def __init__(self, base_snn: Any, variant: SNNVariant) -> None:
        self.snn = base_snn.copy()
        self.variant = variant
        n = int(self.snn.cfg.n_neurons)
        self.n_exc = int(self.snn.n_exc)
        self.theta = np.zeros(n, dtype=np.float64)
        # Preserve each neuron's initial incoming excitatory & inhibitory total strength.
        self.target_exc_sum = np.sum(self.snn.w_rec[:, : self.n_exc], axis=1).copy()
        self.target_inh_sum = np.sum(np.abs(self.snn.w_rec[:, self.n_exc :]), axis=1).copy()

    def copy(self) -> "HomeostaticSNN":
        other = object.__new__(HomeostaticSNN)
        other.snn = self.snn.copy()
        other.variant = self.variant
        other.n_exc = self.n_exc
        other.theta = self.theta.copy()
        other.target_exc_sum = self.target_exc_sum.copy()
        other.target_inh_sum = self.target_inh_sum.copy()
        return other

    def _apply_synaptic_scaling(self) -> None:
        w = self.snn.w_rec
        exc = np.maximum(0.0, w[:, : self.n_exc])
        inh = np.minimum(0.0, w[:, self.n_exc :])
        exc_sum = np.sum(exc, axis=1)
        inh_sum = np.sum(np.abs(inh), axis=1)
        for i in range(w.shape[0]):
            if self.target_exc_sum[i] > 1e-12 and exc_sum[i] > 1e-12:
                exc[i] *= self.target_exc_sum[i] / exc_sum[i]
            if self.target_inh_sum[i] > 1e-12 and inh_sum[i] > 1e-12:
                inh[i] *= self.target_inh_sum[i] / inh_sum[i]
        w[:, : self.n_exc] = exc
        w[:, self.n_exc :] = inh
        np.fill_diagonal(w, 0.0)
        self.snn.w_rec = self.snn._clip_weights(w)

    def step(
        self,
        *,
        u: np.ndarray | None = None,
        noise: np.ndarray | None = None,
        plastic: bool = True,
    ) -> Any:
        cfg = self.snn.cfg
        n = int(cfg.n_neurons)
        # Apply local intrinsic threshold shift via equivalent bias current on candidate step
        # without mutating cfg.v_th globally.
        if self.variant.enable_ip_threshold and np.any(self.theta != 0.0):
            nv = (-self.theta) if noise is None else (np.asarray(noise, dtype=np.float64) - self.theta)
        else:
            nv = noise

        pre_prev = self.snn.pre_trace.copy()
        post_prev = self.snn.post_trace.copy()
        w_before = self.snn.w_rec.copy()
        res = self.snn.step(u=u, noise=nv, plastic=False)

        if plastic:
            spikes_f = res.spikes.astype(np.float64)
            if np.any(res.spikes):
                dw = self.variant.a_plus * np.outer(spikes_f, pre_prev) - self.variant.a_minus * np.outer(post_prev, spikes_f)
                self.snn.w_rec = self.snn._clip_weights(w_before + dw)
                if self.variant.enable_synaptic_scaling:
                    self._apply_synaptic_scaling()
            if self.variant.enable_ip_threshold:
                self.theta = np.clip(
                    self.theta + self.variant.ip_eta * (spikes_f - self.variant.ip_target_rate),
                    -self.variant.theta_limit,
                    self.variant.theta_limit,
                )
        return res


def probe_evoked_responses(
    snn_ref: HomeostaticSNN,
    event_u_seqs: list[list[np.ndarray]],
) -> np.ndarray:
    """Read-only evoked mean spike/subthreshold response vectors (never mutates snn_ref)."""
    n = int(snn_ref.snn.cfg.n_neurons)
    vecs = np.zeros((len(event_u_seqs), n), dtype=np.float64)
    for idx, u_seq in enumerate(event_u_seqs):
        work = snn_ref.copy()
        acc = np.zeros(n, dtype=np.float64)
        for u in u_seq:
            r = work.step(u=u, noise=None, plastic=False)
            acc += r.spikes.astype(np.float64) + 0.2 * np.maximum(0.0, work.snn.v_mem - float(work.snn.cfg.v_rest))
        if u_seq:
            acc /= float(len(u_seq))
        vecs[idx] = acc
    return vecs


def _center_and_unit_rows(mat: np.ndarray) -> np.ndarray:
    centered = mat - np.mean(mat, axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    out = np.zeros_like(centered)
    mask = norms[:, 0] > 1e-12
    out[mask] = centered[mask] / norms[mask]
    return out


def weight_directional_score(delta_w: np.ndarray, resp_vecs: np.ndarray) -> dict[str, float]:
    """Researcher-side readout: r_Y^T ΔW r_X for forward minus reverse pairs (raw & centered)."""
    r_raw = resp_vecs.copy()
    r_norms = np.linalg.norm(r_raw, axis=1, keepdims=True)
    r_raw_u = np.where(r_norms > 1e-12, r_raw / np.maximum(r_norms, 1e-12), 0.0)
    r_cen_u = _center_and_unit_rows(resp_vecs)

    def _pair_diff(r: np.ndarray) -> tuple[float, float, float]:
        fwd = float(np.mean([r[j] @ (delta_w @ r[i]) for i, j in FWD_PAIRS]))
        rev = float(np.mean([r[j] @ (delta_w @ r[i]) for i, j in REV_PAIRS]))
        return fwd, rev, fwd - rev

    rf, rr, rd = _pair_diff(r_raw_u)
    cf, cr, cd = _pair_diff(r_cen_u)
    return {
        "raw_fwd": rf,
        "raw_rev": rr,
        "raw_dir_score": rd,
        "centered_fwd": cf,
        "centered_rev": cr,
        "centered_dir_score": cd,
    }


def spontaneous_transition_bias(
    snn_post: HomeostaticSNN,
    resp_vecs: np.ndarray,
    noise_seeds: list[int],
    n_steps: int,
    sigma: float,
    *,
    obs_plastic: bool = False,
) -> dict[str, Any]:
    """Measure lag-1 spontaneous spike transition asymmetry under paired common noise.

    Caller must pass obs_plastic explicitly (False freezes W and theta during observation).
    """
    r_cen = _center_and_unit_rows(resp_vecs)
    n = int(snn_post.snn.cfg.n_neurons)
    stream_biases: list[float] = []
    total_spikes = 0
    total_lag1_pairs = 0
    first_steps: list[int] = []

    for sd in noise_seeds:
        work = snn_post.copy()
        rng = np.random.Generator(np.random.PCG64(int(sd)))
        prev_s: np.ndarray | None = None
        first_t: int | None = None
        stream_sum = 0.0
        stream_cnt = 0
        for t in range(1, int(n_steps) + 1):
            nv = rng.normal(0.0, sigma, size=n)
            res = work.step(u=None, noise=nv, plastic=bool(obs_plastic))
            s = res.spikes.astype(np.float64)
            spk = int(res.spike_count)
            total_spikes += spk
            if first_t is None and res.event:
                first_t = t
            if prev_s is not None and (spk > 0 or np.any(prev_s > 0.0)):
                p_prev = r_cen @ prev_s
                p_curr = r_cen @ s
                fwd = float(np.mean([p_curr[j] * p_prev[i] for i, j in FWD_PAIRS]))
                rev = float(np.mean([p_curr[j] * p_prev[i] for i, j in REV_PAIRS]))
                stream_sum += (fwd - rev)
                stream_cnt += 1
                total_lag1_pairs += 1
            prev_s = s
        if first_t is not None:
            first_steps.append(first_t)
        if stream_cnt > 0:
            stream_biases.append(stream_sum / stream_cnt)

    return {
        "obs_plastic": bool(obs_plastic),
        "n_noise_streams": len(noise_seeds),
        "total_spikes": total_spikes,
        "total_lag1_active_pairs": total_lag1_pairs,
        "mean_first_spike_step": float(np.mean(first_steps)) if first_steps else None,
        "triggered_streams": len(first_steps),
        "mean_lag1_dir_bias": float(np.mean(stream_biases)) if stream_biases else 0.0,
        "std_lag1_dir_bias": float(np.std(stream_biases)) if stream_biases else 0.0,
        "pos_streams": sum(1 for x in stream_biases if x > 0.0),
        "neg_streams": sum(1 for x in stream_biases if x < 0.0),
    }


def eval_surface_markov_and_recency(
    core_texts: list[str],
    tail_texts: list[str],
    core_vocab: tuple[str, str, str, str],
    renamed_vocab: tuple[str, str, str, str],
) -> dict[str, Any]:
    """Empirically fit a surface-string 1st-order Markov table and recency rule on seen stream.

    Evaluates BOTH on seen core_vocab transitions AND on unseen renamed_vocab strings
    (with uniform fallback over candidate targets when key/pair is unseen; never hardcoded).
    """
    counts: dict[str, dict[str, float]] = {}
    full_stream = list(core_texts) + list(tail_texts)
    for a, b in zip(full_stream[:-1], full_stream[1:]):
        d = counts.setdefault(a, {})
        d[b] = d.get(b, 0.0) + 1.0

    def _prob(src: str, dst: str, candidates: tuple[str, str, str, str]) -> tuple[float, bool]:
        d = counts.get(src)
        if not d:
            return 1.0 / float(len(candidates)), False
        denom = sum(d.values())
        if denom <= 0.0:
            return 1.0 / float(len(candidates)), False
        return d.get(dst, 0.0) / denom, True

    seen_fwd_vals = [_prob(core_vocab[i], core_vocab[j], core_vocab)[0] for i, j in FWD_PAIRS]
    seen_rev_vals = [_prob(core_vocab[i], core_vocab[j], core_vocab)[0] for i, j in REV_PAIRS]
    unseen_fwd_res = [_prob(renamed_vocab[i], renamed_vocab[j], renamed_vocab) for i, j in FWD_PAIRS]
    unseen_rev_res = [_prob(renamed_vocab[i], renamed_vocab[j], renamed_vocab) for i, j in REV_PAIRS]

    # Empirical recency predictor: always predicts the final observed string in the stream.
    last_seen = full_stream[-1] if full_stream else ""
    rec_seen_fwd = float(np.mean([1.0 if core_vocab[j] == last_seen else 0.0 for _, j in FWD_PAIRS]))
    rec_seen_rev = float(np.mean([1.0 if core_vocab[j] == last_seen else 0.0 for _, j in REV_PAIRS]))
    rec_unseen_fwd = float(np.mean([1.0 if renamed_vocab[j] == last_seen else 0.0 for _, j in FWD_PAIRS]))
    rec_unseen_rev = float(np.mean([1.0 if renamed_vocab[j] == last_seen else 0.0 for _, j in REV_PAIRS]))
    # Empirical online next-token accuracy of recency (predict x[t] = x[t-1]) on core stream
    rec_online_hits = sum(1 for a, b in zip(core_texts[:-1], core_texts[1:]) if a == b)

    return {
        "markov_fwd_prob": float(np.mean(seen_fwd_vals)),
        "markov_rev_prob": float(np.mean(seen_rev_vals)),
        "markov_dir_score_seen": float(np.mean(seen_fwd_vals) - np.mean(seen_rev_vals)),
        "markov_unseen_lookup_hits": sum(1 for _, hit in unseen_fwd_res + unseen_rev_res if hit),
        "markov_unseen_fwd_prob": float(np.mean([v for v, _ in unseen_fwd_res])),
        "markov_unseen_rev_prob": float(np.mean([v for v, _ in unseen_rev_res])),
        "markov_dir_score_unseen_renamed": float(
            np.mean([v for v, _ in unseen_fwd_res]) - np.mean([v for v, _ in unseen_rev_res])
        ),
        "recency_last_seen_text": last_seen,
        "recency_seen_dir_score": rec_seen_fwd - rec_seen_rev,
        "recency_unseen_dir_score": rec_unseen_fwd - rec_unseen_rev,
        "recency_online_next_accuracy": float(rec_online_hits / max(1, len(core_texts) - 1)),
    }


def markov_and_recency_baselines(core_seq: list[int], n_states: int = 4) -> dict[str, Any]:
    """Deprecated numeric helper retained only for backward test compatibility."""
    counts = np.zeros((n_states, n_states), dtype=np.float64)
    for a, b in zip(core_seq[:-1], core_seq[1:]):
        counts[a, b] += 1.0
    row_sum = np.maximum(np.sum(counts, axis=1, keepdims=True), 1e-12)
    probs = counts / row_sum
    fwd_seen = float(np.mean([probs[i, j] for i, j in FWD_PAIRS]))
    rev_seen = float(np.mean([probs[i, j] for i, j in REV_PAIRS]))
    return {
        "markov_fwd_prob": fwd_seen,
        "markov_rev_prob": rev_seen,
        "markov_dir_score_seen": fwd_seen - rev_seen,
        "recency_last_symbol": int(core_seq[-1]),
    }
