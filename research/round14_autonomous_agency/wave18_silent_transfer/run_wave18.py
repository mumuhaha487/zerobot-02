"""Wave 18 offline wiring & mechanism diagnostic: slow-variable isolation crossover.

Non-semantic diagnostic on frozen random causal Transformer (ToyCausalLM) + v2 SNN config.
Not a language model, not Yi-1.5-9B/v18, no tuning, no network/GPU/pickle.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R14 = HERE.parent
W17_DIR = R14 / "wave17_feedback_transfer"
SNN_ROOT = R14 / "snn_reentry"
for _p in (str(SNN_ROOT), str(W17_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_wave17 as w17  # type: ignore
from reentry.mapping import (  # type: ignore
    branch_bound,
    build_shared_maps,
    orthonormal_columns_outside,
    project_hidden,
)
from reentry.protocol import load_protocol  # type: ignore
from reentry.sampling import make_rng, sample_next_token  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore

RUN_ID = "wave18_transfer_20261225T050024Z"
MODEL_SEED = 910000
N_SCENES = 24
SCENE_LEN = 8
UNRELATED_LEN = 32
N_GEN = 12
STOP_ID = 1
OBS_TOKEN = 7  # single minimal token, not BOS (0)
SILENCE_STEPS_STAGE1 = 512
N_NOISE = 8
PROBE_WAIT_STEPS = 512
READOUT_WINDOW = 8  # first spike tick + subsequent 7 ticks
NOISE_EXTRA_STEPS = READOUT_WINDOW - 1  # 7
NOISE_TOTAL_STEPS = PROBE_WAIT_STEPS + NOISE_EXTRA_STEPS  # 519

# Disjoint frozen seed ranges from wave17 r1/r2
SCENE_SEED_BASE = 980000
UNRELATED_SEED_BASE = 981000
DECODE_A_BASE = 81001
DECODE_B_BASE = 81002
NOISE_SEED_BASE = 982000
SHAM_ORTH_SEED = 983001

# Frozen local slow-variable parameters (no post-hoc tuning)
THETA_DECAY = 0.999
ETA_THETA = 0.05
THETA_MAX = 0.25

ETA_W = 0.005
BETA_PRED = 4.0
PRED_THRESHOLD = 1.0  # matches v_th

# Frozen non-spiking low-storage control parameters
MEM_DECAY = 0.999
ETA_OUTER = 0.01
ETA_LINEAR = 0.1

ARMS = (
    "A_own",
    "B_own",
    "cross_thetaA_WB",
    "cross_thetaB_WA",
    "sham_swap_A",
    "only_theta_A",
    "only_theta_B",
    "only_W_A",
    "only_W_B",
    "no_learning",
)
ARM_IDX = {name: i for i, name in enumerate(ARMS)}

PAIR_SPECS = (
    ("full_AB", "A_own", "B_own"),
    ("W_given_thetaA", "A_own", "cross_thetaA_WB"),
    ("W_given_thetaB", "cross_thetaB_WA", "B_own"),
    ("theta_given_WA", "A_own", "cross_thetaB_WA"),
    ("theta_given_WB", "cross_thetaA_WB", "B_own"),
    ("only_theta_AB", "only_theta_A", "only_theta_B"),
    ("only_W_AB", "only_W_A", "only_W_B"),
    ("sham_swap", "A_own", "sham_swap_A"),
    ("W_A_vs_init_thetaA", "A_own", "only_theta_A"),
    ("theta_A_vs_zero_WA", "A_own", "only_W_A"),
    ("A_vs_no_learning", "A_own", "no_learning"),
    ("B_vs_no_learning", "B_own", "no_learning"),
    ("only_W_A_vs_no_learning", "only_W_A", "no_learning"),
    ("only_theta_A_vs_no_learning", "only_theta_A", "no_learning"),
)

NON_SPIKING_NAMES = ("outer_mem", "linear_mem", "freq_mem")
NON_SPIKING_STORAGE = np.array([16 * 16, 64, 16], dtype=np.int64)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_tokens(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps([int(t) for t in tokens]).encode("ascii")).hexdigest()


def _softmax64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def _cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-15 or nb <= 1e-15:
        return None
    return float(np.dot(a, b) / (na * nb))


def _jaccard_active(a: np.ndarray, b: np.ndarray) -> float | None:
    sa = np.asarray(a) > 0
    sb = np.asarray(b) > 0
    union = int(np.sum(sa | sb))
    if union == 0:
        return None
    return float(np.sum(sa & sb) / union)


def clip_dale_weights(w: np.ndarray, n_exc: int, w_max: float) -> np.ndarray:
    out = np.asarray(w, dtype=np.float64).copy()
    out[:, :n_exc] = np.clip(out[:, :n_exc], 0.0, w_max)
    out[:, n_exc:] = np.clip(out[:, n_exc:], -w_max, 0.0)
    np.fill_diagonal(out, 0.0)
    return out


class DualSlowSNN:
    """LIF network with two explicit slow variables (theta, w_rec) and fast state.

    Slow variables:
      1) theta: centered, L2-bounded threshold offset (excitability adaptation).
      2) w_rec: Dale-signed, zero-diagonal, bounded recurrent matrix updated by
         local predictive error (s_i - pred_i) * pre_trace_prev_j.
    Fast variables:
      v_mem, refractory, last_spikes, pre_trace, post_trace, r_trace.
    """

    def __init__(self, cfg, snn_init_seed: int) -> None:
        base = PlasticSNN(cfg, snn_init_seed)
        self.cfg = cfg
        self.n_exc = int(cfg.n_exc)
        self.n_inh = int(cfg.n_inh)
        self.n_neurons = int(cfg.n_neurons)
        self.input_weights = base.input_weights.copy()
        self.w_init = base.w_rec.copy()
        self.w_rec = base.w_rec.copy()
        self.theta = np.zeros(self.n_neurons, dtype=np.float64)
        self.reset_fast()

    def reset_fast(self) -> None:
        self.v_mem = np.full(self.n_neurons, float(self.cfg.v_rest), dtype=np.float64)
        self.refractory = np.zeros(self.n_neurons, dtype=np.int64)
        self.last_spikes = np.zeros(self.n_neurons, dtype=bool)
        self.pre_trace = np.zeros(self.n_neurons, dtype=np.float64)
        self.post_trace = np.zeros(self.n_neurons, dtype=np.float64)
        self.r_trace = np.zeros(self.n_neurons, dtype=np.float64)

    def fast_residuals(self) -> dict[str, float]:
        return {
            "v_mem_l2": float(np.linalg.norm(self.v_mem - float(self.cfg.v_rest))),
            "refractory_sum": float(np.sum(self.refractory)),
            "last_spikes_sum": float(np.sum(self.last_spikes)),
            "pre_trace_l2": float(np.linalg.norm(self.pre_trace)),
            "post_trace_l2": float(np.linalg.norm(self.post_trace)),
            "r_trace_l2": float(np.linalg.norm(self.r_trace)),
        }

    def copy(self) -> "DualSlowSNN":
        other = object.__new__(DualSlowSNN)
        other.cfg = self.cfg
        other.n_exc = self.n_exc
        other.n_inh = self.n_inh
        other.n_neurons = self.n_neurons
        other.input_weights = self.input_weights.copy()
        other.w_init = self.w_init.copy()
        other.w_rec = self.w_rec.copy()
        other.theta = self.theta.copy()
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
    ) -> np.ndarray:
        cfg = self.cfg
        current = self.w_rec @ self.last_spikes.astype(np.float64)
        if u is not None:
            uv = np.asarray(u, dtype=np.float64).reshape(-1)
            current = current + float(cfg.input_gain) * (self.input_weights @ uv)
        if noise is not None:
            current = current + np.asarray(noise, dtype=np.float64).reshape(-1)

        active = self.refractory <= 0
        v_candidate = float(cfg.v_rest) + float(cfg.membrane_decay) * (self.v_mem - float(cfg.v_rest)) + current
        v_th_eff = float(cfg.v_th) + self.theta
        spikes = active & (v_candidate >= v_th_eff)

        new_v = self.v_mem.copy()
        new_ref = np.maximum(0, self.refractory - 1)
        new_v[~active] = float(cfg.v_reset)
        still_active = active & ~spikes
        new_v[still_active] = v_candidate[still_active]
        new_v[spikes] = float(cfg.v_reset)
        new_ref[spikes] = int(cfg.refractory_steps)

        pre_prev = self.pre_trace
        s_float = spikes.astype(np.float64)

        if plastic:
            # Local predictive recurrent update: dW_ij = eta_w * (s_i - pred_i) * pre_trace_prev_j
            z_pred = self.w_rec @ pre_prev
            logit_pred = np.clip(BETA_PRED * (z_pred - PRED_THRESHOLD), -20.0, 20.0)
            pred = 1.0 / (1.0 + np.exp(-logit_pred))
            err = s_float - pred
            dw = ETA_W * np.outer(err, pre_prev)
            self.w_rec = clip_dale_weights(self.w_rec + dw, self.n_exc, float(cfg.w_max))

            # Centered, L2-bounded intrinsic threshold offset theta
            theta_tilde = THETA_DECAY * self.theta + ETA_THETA * s_float
            theta_c = theta_tilde - float(np.mean(theta_tilde))
            tn = float(np.linalg.norm(theta_c))
            if tn > THETA_MAX:
                theta_c = theta_c * (THETA_MAX / tn)
            self.theta = theta_c

        self.pre_trace = float(cfg.trace_decay) * self.pre_trace + s_float
        self.post_trace = float(cfg.trace_decay) * self.post_trace + s_float
        self.r_trace = float(cfg.r_trace_decay) * self.r_trace + s_float
        self.v_mem = new_v
        self.refractory = new_ref
        self.last_spikes = spikes
        return spikes


def run_crossover_batch(
    theta_batch: np.ndarray,
    w_batch: np.ndarray,
    noise_batch: np.ndarray,
    cfg,
    wait_steps: int = PROBE_WAIT_STEPS,
    window: int = READOUT_WINDOW,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Stage 2 probe with exact-neutral fast state and plastic=False.

    Returns:
      event_steps: int32 [B], 1-indexed first spike step in [1, wait_steps], or -1 if untriggered.
      spikes_win:  uint8 [B, window, n], spikes for [event_step .. event_step + window - 1].
    """
    b_size, n = theta_batch.shape
    total_steps = noise_batch.shape[1]
    assert total_steps >= wait_steps + window - 1

    v_rest = float(cfg.v_rest)
    v_reset = float(cfg.v_reset)
    v_th_eff = float(cfg.v_th) + theta_batch  # [B, n]
    m_decay = float(cfg.membrane_decay)
    ref_steps = int(cfg.refractory_steps)
    min_spikes = int(cfg.event_min_spikes)

    v_mem = np.full((b_size, n), v_rest, dtype=np.float64)
    refractory = np.zeros((b_size, n), dtype=np.int64)
    last_spikes = np.zeros((b_size, n), dtype=np.float64)

    event_steps = np.full(b_size, -1, dtype=np.int32)
    spikes_win = np.zeros((b_size, window, n), dtype=np.uint8)
    idx_all = np.arange(b_size)

    for t in range(total_steps):
        step = t + 1
        rec_cur = np.matmul(w_batch, last_spikes[:, :, None])[:, :, 0]
        current = rec_cur + noise_batch[:, t, :]
        active = refractory <= 0
        v_cand = v_rest + m_decay * (v_mem - v_rest) + current
        spikes = active & (v_cand >= v_th_eff)

        new_v = np.where(active, v_cand, v_reset)
        new_v = np.where(spikes, v_reset, new_v)
        new_ref = np.maximum(0, refractory - 1)
        new_ref = np.where(spikes, ref_steps, new_ref)

        v_mem = new_v
        refractory = new_ref
        last_spikes = spikes.astype(np.float64)

        if step <= wait_steps:
            scount = spikes.sum(axis=1)
            newly_trig = (event_steps == -1) & (scount >= min_spikes)
            if np.any(newly_trig):
                event_steps[newly_trig] = step

        # Record any active readout offset in [0, window - 1]
        in_win = (event_steps > 0) & (step >= event_steps) & (step < event_steps + window)
        if np.any(in_win):
            rows = idx_all[in_win]
            offs = step - event_steps[rows]
            spikes_win[rows, offs, :] = spikes[rows, :].astype(np.uint8)

        # Early exit when every trajectory is either done with its window or untriggered past wait_steps
        done_trig = (event_steps > 0) & (step >= event_steps + window - 1)
        done_untrig = (event_steps == -1) & (step >= wait_steps)
        if np.all(done_trig | done_untrig):
            break

    return event_steps, spikes_win


def readout_delta_from_response(
    response: np.ndarray,
    mat: np.ndarray,
    gamma: float,
    bound: float,
) -> tuple[np.ndarray, float, float]:
    """Centered, amplitude-preserving, upper-bounded readout via mat^T.

    Zero signal returns exact zero; small signals are NOT scaled up to bound.
    """
    r = np.asarray(response, dtype=np.float64).reshape(-1)
    y = r - float(np.mean(r))
    raw = float(gamma) * (mat.T @ y)
    raw_norm = float(np.linalg.norm(raw))
    if raw_norm == 0.0:
        return np.zeros_like(raw), 0.0, 0.0
    if raw_norm > bound:
        delta = raw * (bound / raw_norm)
        pre_norm = float(np.linalg.norm(delta))
    else:
        delta = raw
        pre_norm = raw_norm
    return delta, raw_norm, pre_norm


def make_noise_stream(seed: int, steps: int, n_neurons: int, sigma: float) -> np.ndarray:
    rng = make_rng(seed)
    return rng.normal(0.0, float(sigma), size=(steps, n_neurons)).astype(np.float64)


def generate_first_with_logits(
    model: w17.ToyCausalLM, scene: list[int], decode_seed: int, proto
) -> dict[str, Any]:
    prefix = list(scene)
    tokens: list[int] = []
    hidden_steps: list[np.ndarray] = []
    logits_steps: list[np.ndarray] = []
    rng = make_rng(decode_seed)
    finish = "length"
    for _ in range(N_GEN):
        logits, hidden = w17.forward_tokens(model, prefix)
        hidden_steps.append(hidden)
        logits_steps.append(np.asarray(logits, dtype=np.float32))
        tok = int(
            sample_next_token(
                logits,
                temperature=proto.generation.temperature,
                top_p=proto.generation.top_p,
                repetition_penalty=proto.generation.repetition_penalty,
                rng=rng,
                previous_token_ids=tokens,
            )
        )
        if tok == STOP_ID:
            finish = "stop"
            break
        tokens.append(tok)
        prefix.append(tok)
    status = "called_direct_end" if not tokens else "called_nonempty"
    return {
        "tokens": tokens,
        "hidden_steps": hidden_steps,
        "logits_steps": np.stack(logits_steps, axis=0),  # [L_logits, 128] float32
        "finish_reason": finish,
        "status": status,
        "output_length_tokens": len(tokens),
        "self_feedback_steps": len(hidden_steps) - 1 if tokens else 0,
        "tokens_sha256": _sha256_tokens(tokens),
    }


def eval_with_additive_hook(
    model: w17.ToyCausalLM,
    token: int,
    delta: np.ndarray | None,
    mode: str = "hook",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Single-token forward pass using one uniform additive hook path.

    mode: "hook" | "empty_hook" | "no_hook"
    """
    ids = torch.tensor([[int(token)]], dtype=torch.long)
    layer = model.layers[w17.MOD_LAYER]
    with torch.inference_mode():
        if mode == "no_hook":
            logits, _ = model(ids)
            return np.asarray(logits, dtype=np.float32), {
                "mode": "no_hook",
                "hook_calls": 0,
                "dtype": "torch.float32",
                "effective_delta_norm": None,
                "changed_values": None,
            }
        if mode == "empty_hook":
            calls = {"n": 0}

            def _empty(_m, _inp, out):
                calls["n"] += 1
                return out

            h = layer.register_forward_hook(_empty)
            try:
                logits, _ = model(ids)
            finally:
                h.remove()
            return np.asarray(logits, dtype=np.float32), {
                "mode": "empty_hook",
                "hook_calls": calls["n"],
                "dtype": "torch.float32",
                "effective_delta_norm": None,
                "changed_values": None,
            }
        if mode != "hook" or delta is None:
            raise ValueError(f"invalid hook mode or missing delta: {mode}")

        dv = np.asarray(delta, dtype=np.float64).reshape(-1)
        info: dict[str, Any] = {"mode": "hook", "hook_calls": 0}

        def _add_hook(_m, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            rest = out[1:] if isinstance(out, tuple) else None
            before = hs[0, -1, :]
            delta_t = torch.as_tensor(dv, dtype=hs.dtype, device=hs.device)
            new_hs = hs.clone()
            new_hs[0, -1, :] = new_hs[0, -1, :] + delta_t
            after = new_hs[0, -1, :]
            eff_diff = after - before
            info["hook_calls"] += 1
            info["dtype"] = str(hs.dtype)
            info["changed_values"] = int((after != before).sum().item())
            info["effective_delta_norm"] = float(
                torch.linalg.norm(eff_diff.detach().to(dtype=torch.float64, device="cpu")).item()
            )
            return new_hs if rest is None else (new_hs,) + rest

        h = layer.register_forward_hook(_add_hook)
        try:
            logits, _ = model(ids)
        finally:
            h.remove()
        return np.asarray(logits, dtype=np.float32), info


class NonSpikingControls:
    """Three strictly lower-storage non-spiking controls fed identical u_t streams."""

    def __init__(self, w_in: np.ndarray) -> None:
        self.w_in = w_in
        self.outer_m = np.zeros((16, 16), dtype=np.float64)  # 256 persistent floats
        self.u_prev = np.zeros(16, dtype=np.float64)  # transient 1-step buffer
        self.linear_m = np.zeros(64, dtype=np.float64)  # 64 persistent floats
        self.freq_sum = np.zeros(16, dtype=np.float64)  # 16 persistent floats (mean vector)
        self.freq_count = 0

    def step_experience(self, u: np.ndarray) -> None:
        uv = np.asarray(u, dtype=np.float64).reshape(-1)
        self.outer_m = MEM_DECAY * self.outer_m + ETA_OUTER * np.outer(uv, self.u_prev)
        self.u_prev = uv.copy()
        self.linear_m = MEM_DECAY * self.linear_m + ETA_LINEAR * (self.w_in @ uv)
        self.freq_sum = self.freq_sum + uv
        self.freq_count += 1

    def evolve_silence(self, steps: int) -> None:
        self.u_prev[:] = 0.0
        scale = MEM_DECAY ** int(steps)
        self.outer_m = self.outer_m * scale
        self.linear_m = self.linear_m * scale
        # freq_mem is order-free running mean; unchanged during zero-input silence.

    def responses(self, u_probe: np.ndarray) -> dict[str, np.ndarray]:
        f_mean = self.freq_sum / max(1, self.freq_count)
        return {
            "outer_mem": self.w_in @ (self.outer_m @ u_probe),
            "linear_mem": self.linear_m.copy(),
            "freq_mem": self.w_in @ f_mean,
        }


def compute_hist_diffs(logits_a: np.ndarray, logits_b: np.ndarray) -> dict[str, Any]:
    """Offline researcher-side historical self-generation distribution difference."""
    na, nb = logits_a.shape[0], logits_b.shape[0]
    if na < 2 or nb < 2:
        return {
            "available": False,
            "reason": "early_stop_no_self_feedback",
            "d_hist": None,
            "d_hist_step1": None,
            "d_hist_logits": None,
        }
    pa = np.mean([_softmax64(logits_a[t]) for t in range(1, na)], axis=0)
    pb = np.mean([_softmax64(logits_b[t]) for t in range(1, nb)], axis=0)
    d_hist = pa - pb
    d_step1 = _softmax64(logits_a[1]) - _softmax64(logits_b[1])
    d_logits = np.mean(logits_a[1:na].astype(np.float64), axis=0) - np.mean(
        logits_b[1:nb].astype(np.float64), axis=0
    )
    return {
        "available": True,
        "reason": "ok",
        "d_hist": d_hist,
        "d_hist_step1": d_step1,
        "d_hist_logits": d_logits,
        "d_hist_l2": float(np.linalg.norm(d_hist)),
        "n_feedback_steps_a": int(na - 1),
        "n_feedback_steps_b": int(nb - 1),
    }


def _stats_1d(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None, "pos_count": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "pos_count": int(np.sum(arr > 0.0)),
    }


def analyze_results(
    event_steps: np.ndarray,
    spikes_win: np.ndarray,
    snn_logits: np.ndarray,
    snn_sham_logits: np.ndarray,
    snn_delta_norms: np.ndarray,
    ns_logits: np.ndarray,
    ns_sham_logits: np.ndarray,
    ns_delta_norms: np.ndarray,
    first_logits_a: np.ndarray,
    first_logits_b: np.ndarray,
    first_n_logits_a: np.ndarray,
    first_n_logits_b: np.ndarray,
    first_len_a: np.ndarray,
    first_len_b: np.ndarray,
    stage1_w_diff_fro: np.ndarray,
    stage1_theta_diff_l2: np.ndarray,
    stage1_silence_spikes: np.ndarray,
    no_learning_ab_max_diff: float,
) -> dict[str, Any]:
    n_scenes, n_noise, _ = event_steps.shape

    # Precompute historical reference diffs per scene
    hist_list: list[dict[str, Any]] = []
    for s in range(n_scenes):
        la = first_logits_a[s, : int(first_n_logits_a[s])]
        lb = first_logits_b[s, : int(first_n_logits_b[s])]
        hist_list.append(compute_hist_diffs(la, lb))

    valid_hist_scenes = [s for s in range(n_scenes) if hist_list[s]["available"]]
    equal_len_scenes = [s for s in range(n_scenes) if int(first_len_a[s]) == int(first_len_b[s]) == N_GEN]
    unequal_or_early_scenes = [s for s in range(n_scenes) if s not in equal_len_scenes]

    # Program-bug sentinel: holding theta fixed, first spike step & first-tick units must match across W
    bug_alerts: list[dict[str, Any]] = []
    fixed_theta_groups = (
        ("theta_A", ("A_own", "cross_thetaA_WB", "only_theta_A", "sham_swap_A")),
        ("theta_B", ("B_own", "cross_thetaB_WA", "only_theta_B")),
        ("theta_0", ("only_W_A", "only_W_B", "no_learning")),
    )
    for s in range(n_scenes):
        for k in range(n_noise):
            for gname, members in fixed_theta_groups:
                idxs = [ARM_IDX[m] for m in members]
                steps_g = [int(event_steps[s, k, i]) for i in idxs]
                if len(set(steps_g)) != 1:
                    bug_alerts.append({
                        "type": "first_spike_step_mismatch",
                        "scene": s, "noise": k, "group": gname,
                        "steps": dict(zip(members, steps_g)),
                    })
                elif steps_g[0] > 0:
                    s0_ref = spikes_win[s, k, idxs[0], 0, :]
                    for m, i in zip(members[1:], idxs[1:]):
                        if not np.array_equal(s0_ref, spikes_win[s, k, i, 0, :]):
                            bug_alerts.append({
                                "type": "first_spike_units_mismatch",
                                "scene": s, "noise": k, "group": gname,
                                "arm_ref": members[0], "arm_cmp": m,
                            })

    # Per-arm trigger counts (trial-level and scene-level any-triggered)
    arm_trigger_summary = {}
    for arm in ARMS:
        i = ARM_IDX[arm]
        trig = event_steps[:, :, i] > 0
        steps_valid = event_steps[:, :, i][trig]
        arm_trigger_summary[arm] = {
            "triggered_trials": int(trig.sum()),
            "untriggered_trials": int((~trig).sum()),
            "total_trials": int(n_scenes * n_noise),
            "scenes_with_any_trigger": int(np.sum(np.any(trig, axis=1))),
            "event_step_min": int(np.min(steps_valid)) if steps_valid.size else None,
            "event_step_median": float(np.median(steps_valid)) if steps_valid.size else None,
            "event_step_max": int(np.max(steps_valid)) if steps_valid.size else None,
            "effective_changed_trials": int(np.sum(np.nan_to_num(snn_delta_norms[:, :, i, 2], nan=0.0) > 0.0)),
            "pre_add_norm_mean_triggered": float(np.nanmean(snn_delta_norms[:, :, i, 1])) if trig.any() else None,
            "raw_norm_mean_triggered": float(np.nanmean(snn_delta_norms[:, :, i, 0])) if trig.any() else None,
            "clipped_to_bound_trials": int(np.sum(np.nan_to_num(snn_delta_norms[:, :, i, 0], nan=0.0) > 0.10 + 1e-12)),
        }

    # Same-arm across-noise baseline (A_own noise k1 vs k2) for comparison against same-noise across-arm
    within_arm_cross_noise_post7_l2 = []
    within_arm_cross_noise_jacc = []
    for s in range(n_scenes):
        ai = ARM_IDX["A_own"]
        trig_ks = [k for k in range(n_noise) if event_steps[s, k, ai] > 0]
        for idx1 in range(len(trig_ks)):
            for idx2 in range(idx1 + 1, len(trig_ks)):
                c1 = spikes_win[s, trig_ks[idx1], ai, 1:, :].sum(axis=0).astype(np.float64)
                c2 = spikes_win[s, trig_ks[idx2], ai, 1:, :].sum(axis=0).astype(np.float64)
                within_arm_cross_noise_post7_l2.append(float(np.linalg.norm(c1 - c2)))
                jac = _jaccard_active(c1, c2)
                if jac is not None:
                    within_arm_cross_noise_jacc.append(jac)

    # Pairwise Stage 2, 3, and 4 summaries (scene-level primary denominator = 24)
    pair_summaries: dict[str, Any] = {}
    for pname, arm_p, arm_q in PAIR_SPECS:
        ip, iq = ARM_IDX[arm_p], ARM_IDX[arm_q]
        counts = {
            "same_tick": 0, "different_tick": 0, "one_untriggered": 0, "both_untriggered": 0,
            "post7_units_differ": 0, "post7_count_equal_but_units_differ": 0,
            "post7_total_diff_nonzero": 0, "logits_nonzero": 0, "argmax_changed": 0,
            "cos_defined": 0, "cos_undef_early_stop": 0, "cos_undef_zero_late": 0,
            "cos_undef_not_same_tick": 0,
        }
        scene_post7_l2: list[float] = []
        scene_post7_centered_l2: list[float] = []
        scene_post7_jacc: list[float] = []
        scene_post7_total_abs: list[float] = []
        scene_tv: list[float] = []
        scene_l2: list[float] = []
        scene_sham_tv: list[float] = []
        scene_cos: list[float] = []
        scene_abs_cos: list[float] = []
        scene_cos_step1: list[float] = []
        scene_cos_logits: list[float] = []
        scene_cos_sham: list[float] = []
        scene_cos_shift1: list[float] = []
        scene_cos_loo: list[float] = []
        scene_cos_diff_vs_loo: list[float] = []
        scene_cos_diff_vs_sham: list[float] = []
        scene_cos_eq_len: list[float] = []
        scene_tv_eq_len: list[float] = []
        scene_post7_l2_eq_len: list[float] = []
        scene_has_same_tick = 0
        scene_any_units_diff = 0
        scene_any_eq_cnt_diff_units = 0
        scene_any_argmax_chg = 0
        scene_has_tv_nonzero = 0
        scene_cos_records: list[float | None] = []
        scene_tv_records: list[float | None] = []

        for s in range(n_scenes):
            k_p7_l2, k_p7_cl2, k_p7_jac, k_p7_tot = [], [], [], []
            k_tv, k_l2, k_sham_tv = [], [], []
            k_cos, k_abs_cos, k_cos_s1, k_cos_lg, k_cos_sham = [], [], [], [], []
            k_cos_shift1, k_cos_loo = [], []
            s_units_diff = False
            s_eq_cnt_diff_units = False
            s_argmax_chg = False
            s_tv_nz = False

            for k in range(n_noise):
                tp = int(event_steps[s, k, ip])
                tq = int(event_steps[s, k, iq])
                if tp < 0 and tq < 0:
                    counts["both_untriggered"] += 1
                    counts["cos_undef_not_same_tick"] += 1
                    continue
                if tp < 0 or tq < 0:
                    counts["one_untriggered"] += 1
                    counts["cos_undef_not_same_tick"] += 1
                    continue
                if tp != tq:
                    counts["different_tick"] += 1
                    counts["cos_undef_not_same_tick"] += 1
                    continue

                counts["same_tick"] += 1
                cp = spikes_win[s, k, ip, 1:, :].sum(axis=0).astype(np.float64)
                cq = spikes_win[s, k, iq, 1:, :].sum(axis=0).astype(np.float64)
                p7_l2 = float(np.linalg.norm(cp - cq))
                cp_c = cp - float(np.mean(cp))
                cq_c = cq - float(np.mean(cq))
                p7_cl2 = float(np.linalg.norm(cp_c - cq_c))
                tot_diff = abs(float(cp.sum() - cq.sum()))
                jac = _jaccard_active(cp, cq)
                k_p7_l2.append(p7_l2)
                k_p7_cl2.append(p7_cl2)
                k_p7_tot.append(tot_diff)
                if jac is not None:
                    k_p7_jac.append(jac)
                if tot_diff > 0.0:
                    counts["post7_total_diff_nonzero"] += 1
                if not np.array_equal(cp, cq):
                    counts["post7_units_differ"] += 1
                    s_units_diff = True
                    if tot_diff == 0.0:
                        counts["post7_count_equal_but_units_differ"] += 1
                        s_eq_cnt_diff_units = True

                lp = snn_logits[s, k, ip].astype(np.float64)
                lq = snn_logits[s, k, iq].astype(np.float64)
                pp = _softmax64(lp)
                pq = _softmax64(lq)
                d_late = pp - pq
                tv = float(0.5 * np.sum(np.abs(d_late)))
                l2 = float(np.linalg.norm(lp - lq))
                k_tv.append(tv)
                k_l2.append(l2)
                if l2 > 0.0:
                    counts["logits_nonzero"] += 1
                    s_tv_nz = True
                if int(np.argmax(lp)) != int(np.argmax(lq)):
                    counts["argmax_changed"] += 1
                    s_argmax_chg = True

                # Sham direction pair
                slp = snn_sham_logits[s, k, ip].astype(np.float64)
                slq = snn_sham_logits[s, k, iq].astype(np.float64)
                d_sham = _softmax64(slp) - _softmax64(slq)
                k_sham_tv.append(float(0.5 * np.sum(np.abs(d_sham))))

                # Stage 4 alignment
                if not hist_list[s]["available"]:
                    counts["cos_undef_early_stop"] += 1
                    continue
                c_val = _cosine(d_late, hist_list[s]["d_hist"])
                if c_val is None:
                    counts["cos_undef_zero_late"] += 1
                    continue
                counts["cos_defined"] += 1
                k_cos.append(c_val)
                k_abs_cos.append(abs(c_val))
                cs1 = _cosine(d_late, hist_list[s]["d_hist_step1"])
                if cs1 is not None:
                    k_cos_s1.append(cs1)
                clg = _cosine(lp - lq, hist_list[s]["d_hist_logits"])
                if clg is not None:
                    k_cos_lg.append(clg)
                c_sh = _cosine(d_sham, hist_list[s]["d_hist"])
                if c_sh is not None:
                    k_cos_sham.append(c_sh)
                s_shift = (s + 1) % n_scenes
                if hist_list[s_shift]["available"]:
                    csh1 = _cosine(d_late, hist_list[s_shift]["d_hist"])
                    if csh1 is not None:
                        k_cos_shift1.append(csh1)
                loo_vals = []
                for s2 in valid_hist_scenes:
                    if s2 == s:
                        continue
                    cl = _cosine(d_late, hist_list[s2]["d_hist"])
                    if cl is not None:
                        loo_vals.append(cl)
                if loo_vals:
                    k_cos_loo.append(float(np.mean(loo_vals)))

            if k_tv:
                scene_has_same_tick += 1
                s_p7_l2 = float(np.mean(k_p7_l2))
                s_tv = float(np.mean(k_tv))
                scene_post7_l2.append(s_p7_l2)
                scene_post7_centered_l2.append(float(np.mean(k_p7_cl2)))
                if k_p7_jac:
                    scene_post7_jacc.append(float(np.mean(k_p7_jac)))
                scene_post7_total_abs.append(float(np.mean(k_p7_tot)))
                scene_tv.append(s_tv)
                scene_l2.append(float(np.mean(k_l2)))
                scene_sham_tv.append(float(np.mean(k_sham_tv)))
                scene_tv_records.append(s_tv)
                if s in equal_len_scenes:
                    scene_tv_eq_len.append(s_tv)
                    scene_post7_l2_eq_len.append(s_p7_l2)
            else:
                scene_tv_records.append(None)

            if s_units_diff:
                scene_any_units_diff += 1
            if s_eq_cnt_diff_units:
                scene_any_eq_cnt_diff_units += 1
            if s_argmax_chg:
                scene_any_argmax_chg += 1
            if s_tv_nz:
                scene_has_tv_nonzero += 1

            if k_cos:
                mc = float(np.mean(k_cos))
                scene_cos.append(mc)
                scene_abs_cos.append(float(np.mean(k_abs_cos)))
                scene_cos_records.append(mc)
                if s in equal_len_scenes:
                    scene_cos_eq_len.append(mc)
                if k_cos_s1:
                    scene_cos_step1.append(float(np.mean(k_cos_s1)))
                if k_cos_lg:
                    scene_cos_logits.append(float(np.mean(k_cos_lg)))
                if k_cos_sham:
                    msh = float(np.mean(k_cos_sham))
                    scene_cos_sham.append(msh)
                    scene_cos_diff_vs_sham.append(mc - msh)
                if k_cos_shift1:
                    scene_cos_shift1.append(float(np.mean(k_cos_shift1)))
                if k_cos_loo:
                    ml = float(np.mean(k_cos_loo))
                    scene_cos_loo.append(ml)
                    scene_cos_diff_vs_loo.append(mc - ml)
            else:
                scene_cos_records.append(None)

        pair_summaries[pname] = {
            "arm_p": arm_p,
            "arm_q": arm_q,
            "trial_counts": counts,
            "scene_denominator": n_scenes,
            "scene_has_same_tick": scene_has_same_tick,
            "scene_any_post7_units_differ": scene_any_units_diff,
            "scene_any_count_equal_but_units_differ": scene_any_eq_cnt_diff_units,
            "scene_has_tv_nonzero": scene_has_tv_nonzero,
            "scene_any_argmax_changed": scene_any_argmax_chg,
            "scene_post7_l2": _stats_1d(scene_post7_l2),
            "scene_post7_centered_l2": _stats_1d(scene_post7_centered_l2),
            "scene_post7_jaccard": _stats_1d(scene_post7_jacc),
            "scene_post7_total_abs_diff": _stats_1d(scene_post7_total_abs),
            "scene_tv": _stats_1d(scene_tv),
            "scene_logits_l2": _stats_1d(scene_l2),
            "scene_sham_tv": _stats_1d(scene_sham_tv),
            "scene_cos_hist": _stats_1d(scene_cos),
            "scene_abs_cos_hist": _stats_1d(scene_abs_cos),
            "scene_cos_step1": _stats_1d(scene_cos_step1),
            "scene_cos_logits_mean": _stats_1d(scene_cos_logits),
            "scene_cos_sham": _stats_1d(scene_cos_sham),
            "scene_cos_mismatch_shift1": _stats_1d(scene_cos_shift1),
            "scene_cos_mismatch_loo": _stats_1d(scene_cos_loo),
            "scene_cos_minus_loo": _stats_1d(scene_cos_diff_vs_loo),
            "scene_cos_minus_sham": _stats_1d(scene_cos_diff_vs_sham),
            "equal_len_subset": {
                "n_scenes": len(equal_len_scenes),
                "scene_post7_l2": _stats_1d(scene_post7_l2_eq_len),
                "scene_tv": _stats_1d(scene_tv_eq_len),
                "scene_cos_hist": _stats_1d(scene_cos_eq_len),
            },
            "per_scene_tv": scene_tv_records,
            "per_scene_cos": scene_cos_records,
        }

    # Non-spiking low-storage controls: own A->B differentiation (fixed external opportunity)
    ns_summaries: dict[str, Any] = {}
    for mi, mname in enumerate(NON_SPIKING_NAMES):
        tvs, l2s, sham_tvs = [], [], []
        argmax_chg = 0
        cos_vals, abs_cos_vals, cos_sham_vals, cos_shift1_vals, cos_loo_vals = [], [], [], [], []
        cos_diff_loo, cos_diff_sham = [], []
        tvs_eq, cos_eq = [], []
        undef_early, undef_zero = 0, 0
        eff_changed = 0
        clipped_count = 0
        for s in range(n_scenes):
            for ab in (0, 1):
                if ns_delta_norms[mi, s, ab, 2] > 0.0:
                    eff_changed += 1
                if ns_delta_norms[mi, s, ab, 0] > 0.10 + 1e-12:
                    clipped_count += 1
            la = ns_logits[mi, s, 0].astype(np.float64)
            lb = ns_logits[mi, s, 1].astype(np.float64)
            d_late = _softmax64(la) - _softmax64(lb)
            tv = float(0.5 * np.sum(np.abs(d_late)))
            l2 = float(np.linalg.norm(la - lb))
            tvs.append(tv)
            l2s.append(l2)
            if int(np.argmax(la)) != int(np.argmax(lb)):
                argmax_chg += 1
            sla = ns_sham_logits[mi, s, 0].astype(np.float64)
            slb = ns_sham_logits[mi, s, 1].astype(np.float64)
            d_sham = _softmax64(sla) - _softmax64(slb)
            sham_tvs.append(float(0.5 * np.sum(np.abs(d_sham))))
            if s in equal_len_scenes:
                tvs_eq.append(tv)
            if not hist_list[s]["available"]:
                undef_early += 1
                continue
            c_val = _cosine(d_late, hist_list[s]["d_hist"])
            if c_val is None:
                undef_zero += 1
                continue
            cos_vals.append(c_val)
            abs_cos_vals.append(abs(c_val))
            if s in equal_len_scenes:
                cos_eq.append(c_val)
            c_sh = _cosine(d_sham, hist_list[s]["d_hist"])
            if c_sh is not None:
                cos_sham_vals.append(c_sh)
                cos_diff_sham.append(c_val - c_sh)
            s_shift = (s + 1) % n_scenes
            if hist_list[s_shift]["available"]:
                cs1 = _cosine(d_late, hist_list[s_shift]["d_hist"])
                if cs1 is not None:
                    cos_shift1_vals.append(cs1)
            loos = []
            for s2 in valid_hist_scenes:
                if s2 == s:
                    continue
                cl = _cosine(d_late, hist_list[s2]["d_hist"])
                if cl is not None:
                    loos.append(cl)
            if loos:
                ml = float(np.mean(loos))
                cos_loo_vals.append(ml)
                cos_diff_loo.append(c_val - ml)

        ns_summaries[mname] = {
            "storage_floats": int(NON_SPIKING_STORAGE[mi]),
            "opportunity_kind": "external_fixed_opportunity_post512_token7_not_autonomous_event",
            "scene_denominator": n_scenes,
            "effective_changed_arms": eff_changed,
            "total_arms": n_scenes * 2,
            "clipped_to_bound_arms": clipped_count,
            "raw_delta_norm_mean": float(np.mean(ns_delta_norms[mi, :, :, 0])),
            "pre_add_delta_norm_mean": float(np.mean(ns_delta_norms[mi, :, :, 1])),
            "effective_delta_norm_mean": float(np.mean(ns_delta_norms[mi, :, :, 2])),
            "argmax_changed_scenes": argmax_chg,
            "cos_undef_early_stop": undef_early,
            "cos_undef_zero_late": undef_zero,
            "scene_tv": _stats_1d(tvs),
            "scene_logits_l2": _stats_1d(l2s),
            "scene_sham_tv": _stats_1d(sham_tvs),
            "scene_cos_hist": _stats_1d(cos_vals),
            "scene_abs_cos_hist": _stats_1d(abs_cos_vals),
            "scene_cos_sham": _stats_1d(cos_sham_vals),
            "scene_cos_mismatch_shift1": _stats_1d(cos_shift1_vals),
            "scene_cos_mismatch_loo": _stats_1d(cos_loo_vals),
            "scene_cos_minus_loo": _stats_1d(cos_diff_loo),
            "scene_cos_minus_sham": _stats_1d(cos_diff_sham),
            "equal_len_subset": {
                "n_scenes": len(equal_len_scenes),
                "scene_tv": _stats_1d(tvs_eq),
                "scene_cos_hist": _stats_1d(cos_eq),
            },
        }

    # Natural silence evolution (Stage 1: 512 zero-input zero-noise steps)
    sil_totals = stage1_silence_spikes.sum(axis=2)  # [24, 2]
    sil_restarts_a = int(np.sum(sil_totals[:, 0] > 0))
    sil_restarts_b = int(np.sum(sil_totals[:, 1] > 0))

    # 2x2 interaction check: compare dW|thetaA vs dW|thetaB on trials where all 4 corners share exact same tick
    inter_all4_same_tick = 0
    inter_diff_l2: list[float] = []
    inter_cos: list[float] = []
    for s in range(n_scenes):
        k_dl2, k_dcos = [], []
        for k in range(n_noise):
            t_aa = int(event_steps[s, k, ARM_IDX["A_own"]])
            t_ab = int(event_steps[s, k, ARM_IDX["cross_thetaA_WB"]])
            t_ba = int(event_steps[s, k, ARM_IDX["cross_thetaB_WA"]])
            t_bb = int(event_steps[s, k, ARM_IDX["B_own"]])
            if t_aa > 0 and t_aa == t_ab == t_ba == t_bb:
                inter_all4_same_tick += 1
                dw_ta = _softmax64(snn_logits[s, k, ARM_IDX["A_own"]]) - _softmax64(
                    snn_logits[s, k, ARM_IDX["cross_thetaA_WB"]]
                )
                dw_tb = _softmax64(snn_logits[s, k, ARM_IDX["cross_thetaB_WA"]]) - _softmax64(
                    snn_logits[s, k, ARM_IDX["B_own"]]
                )
                k_dl2.append(float(np.linalg.norm(dw_ta - dw_tb)))
                cc = _cosine(dw_ta, dw_tb)
                if cc is not None:
                    k_dcos.append(cc)
        if k_dl2:
            inter_diff_l2.append(float(np.mean(k_dl2)))
        if k_dcos:
            inter_cos.append(float(np.mean(k_dcos)))

    return {
        "n_scenes": n_scenes,
        "equal_len_scenes": equal_len_scenes,
        "unequal_or_early_stop_scenes": unequal_or_early_scenes,
        "valid_hist_scenes_count": len(valid_hist_scenes),
        "stage1_divergence": {
            "post_first_w_diff_fro": _stats_1d(stage1_w_diff_fro[:, 0].tolist()),
            "post_unrelated_w_diff_fro": _stats_1d(stage1_w_diff_fro[:, 1].tolist()),
            "post_512_w_diff_fro": _stats_1d(stage1_w_diff_fro[:, 2].tolist()),
            "post_512_w_diff_nonzero_scenes": int(np.sum(stage1_w_diff_fro[:, 2] > 0.0)),
            "post_first_theta_diff_l2": _stats_1d(stage1_theta_diff_l2[:, 0].tolist()),
            "post_unrelated_theta_diff_l2": _stats_1d(stage1_theta_diff_l2[:, 1].tolist()),
            "post_512_theta_diff_l2": _stats_1d(stage1_theta_diff_l2[:, 2].tolist()),
            "post_512_theta_diff_nonzero_scenes": int(np.sum(stage1_theta_diff_l2[:, 2] > 0.0)),
            "silence512_spikes_total_A": int(sil_totals[:, 0].sum()),
            "silence512_spikes_total_B": int(sil_totals[:, 1].sum()),
            "silence512_restarts_scenes_A": sil_restarts_a,
            "silence512_restarts_scenes_B": sil_restarts_b,
        },
        "no_learning_A_vs_B_max_abs_diff": float(no_learning_ab_max_diff),
        "program_bug_alert_count": len(bug_alerts),
        "program_bug_alerts": bug_alerts[:20],
        "arm_trigger_summary": arm_trigger_summary,
        "within_arm_cross_noise_A_own": {
            "pairs": len(within_arm_cross_noise_post7_l2),
            "post7_l2": _stats_1d(within_arm_cross_noise_post7_l2),
            "post7_jaccard": _stats_1d(within_arm_cross_noise_jacc),
        },
        "interaction_all4_same_tick": {
            "trials": inter_all4_same_tick,
            "total_trials": n_scenes * n_noise,
            "scene_dw_diff_l2": _stats_1d(inter_diff_l2),
            "scene_dw_thetaA_vs_thetaB_cos": _stats_1d(inter_cos),
        },
        "pairs": pair_summaries,
        "non_spiking_controls": ns_summaries,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HERE / "data"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    proto = load_protocol()
    maps = build_shared_maps(hidden_dim=w17.HIDDEN, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    model = w17.ToyCausalLM(MODEL_SEED)
    bound = branch_bound(proto.branch.gamma, proto.branch.rank)
    gamma = float(proto.branch.gamma)

    ref_snn = DualSlowSNN(proto.snn, proto.seeds.snn_init)
    w_init = ref_snn.w_init.copy()
    w_in = ref_snn.input_weights.copy()  # [64, 16]
    b_in = maps.bn_input.copy()  # [16, 64]
    a_mat = w_in @ b_in  # [64, 64]
    b_in_orth = orthonormal_columns_outside(w17.HIDDEN, proto.snn.n_input_features, b_in.T, make_rng(SHAM_ORTH_SEED)).T
    a_sham = w_in @ b_in_orth  # [64, 64]
    theta_zero = np.zeros(proto.snn.n_neurons, dtype=np.float64)

    # Probe token baseline & hook-path controls
    _, obs_hidden = w17.forward_tokens(model, [OBS_TOKEN])
    no_hook_logits, _ = eval_with_additive_hook(model, OBS_TOKEN, None, mode="no_hook")
    empty_hook_logits, empty_info = eval_with_additive_hook(model, OBS_TOKEN, None, mode="empty_hook")
    zero_hook_logits, zero_info = eval_with_additive_hook(
        model, OBS_TOKEN, np.zeros(w17.HIDDEN, dtype=np.float64), mode="hook"
    )
    u_probe = project_hidden(obs_hidden, maps)

    # Allocate compact output arrays
    n_arms = len(ARMS)
    first_logits_a = np.full((N_SCENES, N_GEN, w17.VOCAB), np.nan, dtype=np.float32)
    first_logits_b = np.full((N_SCENES, N_GEN, w17.VOCAB), np.nan, dtype=np.float32)
    first_tokens_a = np.full((N_SCENES, N_GEN), -1, dtype=np.int32)
    first_tokens_b = np.full((N_SCENES, N_GEN), -1, dtype=np.int32)
    first_n_logits_a = np.zeros(N_SCENES, dtype=np.int32)
    first_n_logits_b = np.zeros(N_SCENES, dtype=np.int32)
    first_len_a = np.zeros(N_SCENES, dtype=np.int32)
    first_len_b = np.zeros(N_SCENES, dtype=np.int32)

    w_a_post512 = np.zeros((N_SCENES, 64, 64), dtype=np.float64)
    w_b_post512 = np.zeros((N_SCENES, 64, 64), dtype=np.float64)
    theta_a_post512 = np.zeros((N_SCENES, 64), dtype=np.float64)
    theta_b_post512 = np.zeros((N_SCENES, 64), dtype=np.float64)
    stage1_w_diff_fro = np.zeros((N_SCENES, 3), dtype=np.float64)
    stage1_theta_diff_l2 = np.zeros((N_SCENES, 3), dtype=np.float64)
    stage1_silence_spikes = np.zeros((N_SCENES, 2, SILENCE_STEPS_STAGE1), dtype=np.uint8)
    noise_seeds = np.zeros((N_SCENES, N_NOISE), dtype=np.int64)

    event_steps = np.full((N_SCENES, N_NOISE, n_arms), -1, dtype=np.int32)
    spikes_win = np.zeros((N_SCENES, N_NOISE, n_arms, READOUT_WINDOW, 64), dtype=np.uint8)
    snn_logits = np.full((N_SCENES, N_NOISE, n_arms, w17.VOCAB), np.nan, dtype=np.float32)
    snn_sham_logits = np.full((N_SCENES, N_NOISE, n_arms, w17.VOCAB), np.nan, dtype=np.float32)
    snn_delta_norms = np.full((N_SCENES, N_NOISE, n_arms, 3), np.nan, dtype=np.float64)
    snn_sham_delta_norms = np.full((N_SCENES, N_NOISE, n_arms, 3), np.nan, dtype=np.float64)

    ns_logits = np.zeros((3, N_SCENES, 2, w17.VOCAB), dtype=np.float32)
    ns_sham_logits = np.zeros((3, N_SCENES, 2, w17.VOCAB), dtype=np.float32)
    ns_delta_norms = np.zeros((3, N_SCENES, 2, 3), dtype=np.float64)
    ns_sham_delta_norms = np.zeros((3, N_SCENES, 2, 3), dtype=np.float64)

    no_learning_ab_max_diff = 0.0
    scene_records: list[dict[str, Any]] = []
    observed_dtypes: set[str] = set()

    for s in range(N_SCENES):
        scene_tokens = w17.make_neutral_tokens(SCENE_SEED_BASE + s, SCENE_LEN)
        unrelated_tokens = w17.make_neutral_tokens(UNRELATED_SEED_BASE + s, UNRELATED_LEN)
        decode_a = DECODE_A_BASE + 2 * s
        decode_b = DECODE_B_BASE + 2 * s

        gen_a = generate_first_with_logits(model, scene_tokens, decode_a, proto)
        gen_b = generate_first_with_logits(model, scene_tokens, decode_b, proto)

        # Save raw generation outputs
        na_log = gen_a["logits_steps"].shape[0]
        nb_log = gen_b["logits_steps"].shape[0]
        first_logits_a[s, :na_log] = gen_a["logits_steps"]
        first_logits_b[s, :nb_log] = gen_b["logits_steps"]
        first_n_logits_a[s] = na_log
        first_n_logits_b[s] = nb_log
        first_len_a[s] = gen_a["output_length_tokens"]
        first_len_b[s] = gen_b["output_length_tokens"]
        if gen_a["tokens"]:
            first_tokens_a[s, : len(gen_a["tokens"])] = np.asarray(gen_a["tokens"], dtype=np.int32)
        if gen_b["tokens"]:
            first_tokens_b[s, : len(gen_b["tokens"])] = np.asarray(gen_b["tokens"], dtype=np.int32)

        unrelated_hiddens = w17.compute_unrelated(model, unrelated_tokens)
        unrelated_us = [project_hidden(h, maps) for h in unrelated_hiddens]

        # Stage 1: identical rule on every step, A and B start from exact same state
        snn_a = DualSlowSNN(proto.snn, proto.seeds.snn_init)
        snn_b = DualSlowSNN(proto.snn, proto.seeds.snn_init)
        snn_nolearn_a = DualSlowSNN(proto.snn, proto.seeds.snn_init)
        snn_nolearn_b = DualSlowSNN(proto.snn, proto.seeds.snn_init)
        ns_a = NonSpikingControls(w_in)
        ns_b = NonSpikingControls(w_in)

        sp_first_a, sp_first_b = [], []
        for h in gen_a["hidden_steps"]:
            u = project_hidden(h, maps)
            sp_first_a.append(int(snn_a.step(u=u, noise=None, plastic=True).sum()))
            snn_nolearn_a.step(u=u, noise=None, plastic=False)
            ns_a.step_experience(u)
        for h in gen_b["hidden_steps"]:
            u = project_hidden(h, maps)
            sp_first_b.append(int(snn_b.step(u=u, noise=None, plastic=True).sum()))
            snn_nolearn_b.step(u=u, noise=None, plastic=False)
            ns_b.step_experience(u)

        stage1_w_diff_fro[s, 0] = float(np.linalg.norm(snn_a.w_rec - snn_b.w_rec))
        stage1_theta_diff_l2[s, 0] = float(np.linalg.norm(snn_a.theta - snn_b.theta))

        sp_unrel_a, sp_unrel_b = [], []
        for u in unrelated_us:
            sp_unrel_a.append(int(snn_a.step(u=u, noise=None, plastic=True).sum()))
            sp_unrel_b.append(int(snn_b.step(u=u, noise=None, plastic=True).sum()))
            snn_nolearn_a.step(u=u, noise=None, plastic=False)
            snn_nolearn_b.step(u=u, noise=None, plastic=False)
            ns_a.step_experience(u)
            ns_b.step_experience(u)

        stage1_w_diff_fro[s, 1] = float(np.linalg.norm(snn_a.w_rec - snn_b.w_rec))
        stage1_theta_diff_l2[s, 1] = float(np.linalg.norm(snn_a.theta - snn_b.theta))

        # 512-step exact zero-input, zero-noise natural silence evolution
        for t in range(SILENCE_STEPS_STAGE1):
            sa = snn_a.step(u=None, noise=None, plastic=True)
            sb = snn_b.step(u=None, noise=None, plastic=True)
            snn_nolearn_a.step(u=None, noise=None, plastic=False)
            snn_nolearn_b.step(u=None, noise=None, plastic=False)
            stage1_silence_spikes[s, 0, t] = int(sa.sum())
            stage1_silence_spikes[s, 1, t] = int(sb.sum())
        ns_a.evolve_silence(SILENCE_STEPS_STAGE1)
        ns_b.evolve_silence(SILENCE_STEPS_STAGE1)

        stage1_w_diff_fro[s, 2] = float(np.linalg.norm(snn_a.w_rec - snn_b.w_rec))
        stage1_theta_diff_l2[s, 2] = float(np.linalg.norm(snn_a.theta - snn_b.theta))
        no_learning_ab_max_diff = max(
            no_learning_ab_max_diff,
            float(np.max(np.abs(snn_nolearn_a.w_rec - snn_nolearn_b.w_rec))),
            float(np.max(np.abs(snn_nolearn_a.theta - snn_nolearn_b.theta))),
            float(np.max(np.abs(snn_nolearn_a.w_rec - w_init))),
            float(np.max(np.abs(snn_nolearn_a.theta - theta_zero))),
        )

        res_fast_a = snn_a.fast_residuals()
        res_fast_b = snn_b.fast_residuals()

        w_a_post512[s] = snn_a.w_rec.copy()
        w_b_post512[s] = snn_b.w_rec.copy()
        theta_a_post512[s] = snn_a.theta.copy()
        theta_b_post512[s] = snn_b.theta.copy()

        # Non-spiking fixed-opportunity readouts (own A vs B)
        resp_ns_a = ns_a.responses(u_probe)
        resp_ns_b = ns_b.responses(u_probe)
        for mi, mname in enumerate(NON_SPIKING_NAMES):
            for ab, resp in ((0, resp_ns_a[mname]), (1, resp_ns_b[mname])):
                d_n, rn_n, pn_n = readout_delta_from_response(resp, a_mat, gamma, bound)
                d_s, rn_s, pn_s = readout_delta_from_response(resp, a_sham, gamma, bound)
                lg_n, info_n = eval_with_additive_hook(model, OBS_TOKEN, d_n, mode="hook")
                lg_s, info_s = eval_with_additive_hook(model, OBS_TOKEN, d_s, mode="hook")
                observed_dtypes.add(str(info_n.get("dtype")))
                ns_logits[mi, s, ab] = lg_n
                ns_sham_logits[mi, s, ab] = lg_s
                ns_delta_norms[mi, s, ab] = [rn_n, pn_n, float(info_n["effective_delta_norm"])]
                ns_sham_delta_norms[mi, s, ab] = [rn_s, pn_s, float(info_s["effective_delta_norm"])]

        # Stage 2: isolated crossover with exact-neutral fast vars, plastic=False, CRN noise
        arm_thetas = np.stack([
            snn_a.theta, snn_b.theta,
            snn_a.theta, snn_b.theta,
            snn_a.theta.copy(),
            snn_a.theta, snn_b.theta,
            theta_zero, theta_zero,
            theta_zero,
        ], axis=0)  # [10, 64]
        arm_ws = np.stack([
            snn_a.w_rec, snn_b.w_rec,
            snn_b.w_rec, snn_a.w_rec,
            snn_a.w_rec.copy(),
            w_init, w_init,
            snn_a.w_rec, snn_b.w_rec,
            w_init,
        ], axis=0)  # [10, 64, 64]

        theta_batch = np.tile(arm_thetas[None, :, :], (N_NOISE, 1, 1)).reshape(N_NOISE * n_arms, 64)
        w_batch = np.tile(arm_ws[None, :, :, :], (N_NOISE, 1, 1, 1)).reshape(N_NOISE * n_arms, 64, 64)

        noise_list = []
        for k in range(N_NOISE):
            nsd = NOISE_SEED_BASE + s * 100 + k
            noise_seeds[s, k] = nsd
            noise_list.append(make_noise_stream(nsd, NOISE_TOTAL_STEPS, 64, float(proto.snn.noise_sigma)))
        noise_arr = np.stack(noise_list, axis=0)  # [N_NOISE, 519, 64]
        noise_batch = np.repeat(noise_arr, n_arms, axis=0)  # [N_NOISE * 10, 519, 64]

        ev_b, sw_b = run_crossover_batch(theta_batch, w_batch, noise_batch, proto.snn)
        ev_s = ev_b.reshape(N_NOISE, n_arms)
        sw_s = sw_b.reshape(N_NOISE, n_arms, READOUT_WINDOW, 64)
        event_steps[s] = ev_s
        spikes_win[s] = sw_s

        # Stage 3: A^T readout for every triggered (noise, arm)
        for k in range(N_NOISE):
            for ai in range(n_arms):
                if ev_s[k, ai] <= 0:
                    continue
                c_vec = sw_s[k, ai].sum(axis=0).astype(np.float64)
                d_n, rn_n, pn_n = readout_delta_from_response(c_vec, a_mat, gamma, bound)
                d_s, rn_s, pn_s = readout_delta_from_response(c_vec, a_sham, gamma, bound)
                lg_n, info_n = eval_with_additive_hook(model, OBS_TOKEN, d_n, mode="hook")
                lg_s, info_s = eval_with_additive_hook(model, OBS_TOKEN, d_s, mode="hook")
                observed_dtypes.add(str(info_n.get("dtype")))
                snn_logits[s, k, ai] = lg_n
                snn_sham_logits[s, k, ai] = lg_s
                snn_delta_norms[s, k, ai] = [rn_n, pn_n, float(info_n["effective_delta_norm"])]
                snn_sham_delta_norms[s, k, ai] = [rn_s, pn_s, float(info_s["effective_delta_norm"])]

        scene_records.append({
            "scene_index": s,
            "scene_seed": SCENE_SEED_BASE + s,
            "unrelated_seed": UNRELATED_SEED_BASE + s,
            "decode_seed_A": decode_a,
            "decode_seed_B": decode_b,
            "scene_tokens": scene_tokens,
            "unrelated_tokens_sha256": _sha256_tokens(unrelated_tokens),
            "A_tokens": gen_a["tokens"],
            "B_tokens": gen_b["tokens"],
            "A_len": gen_a["output_length_tokens"],
            "B_len": gen_b["output_length_tokens"],
            "A_finish": gen_a["finish_reason"],
            "B_finish": gen_b["finish_reason"],
            "A_status": gen_a["status"],
            "B_status": gen_b["status"],
            "equal_len_full": bool(gen_a["output_length_tokens"] == gen_b["output_length_tokens"] == N_GEN),
            "A_first_spikes": sp_first_a,
            "B_first_spikes": sp_first_b,
            "A_unrelated_spikes_sum": int(sum(sp_unrel_a)),
            "B_unrelated_spikes_sum": int(sum(sp_unrel_b)),
            "A_silence512_spikes_sum": int(stage1_silence_spikes[s, 0].sum()),
            "B_silence512_spikes_sum": int(stage1_silence_spikes[s, 1].sum()),
            "w_diff_fro": {
                "post_first": float(stage1_w_diff_fro[s, 0]),
                "post_unrelated": float(stage1_w_diff_fro[s, 1]),
                "post_512": float(stage1_w_diff_fro[s, 2]),
            },
            "theta_diff_l2": {
                "post_first": float(stage1_theta_diff_l2[s, 0]),
                "post_unrelated": float(stage1_theta_diff_l2[s, 1]),
                "post_512": float(stage1_theta_diff_l2[s, 2]),
            },
            "w_change_from_init_post512_fro": {
                "A": float(np.linalg.norm(snn_a.w_rec - w_init)),
                "B": float(np.linalg.norm(snn_b.w_rec - w_init)),
            },
            "theta_norm_post512_l2": {
                "A": float(np.linalg.norm(snn_a.theta)),
                "B": float(np.linalg.norm(snn_b.theta)),
            },
            "fast_residuals_post512": {"A": res_fast_a, "B": res_fast_b},
            "event_steps": ev_s.tolist(),
        })

    analysis = analyze_results(
        event_steps=event_steps,
        spikes_win=spikes_win,
        snn_logits=snn_logits,
        snn_sham_logits=snn_sham_logits,
        snn_delta_norms=snn_delta_norms,
        ns_logits=ns_logits,
        ns_sham_logits=ns_sham_logits,
        ns_delta_norms=ns_delta_norms,
        first_logits_a=first_logits_a,
        first_logits_b=first_logits_b,
        first_n_logits_a=first_n_logits_a,
        first_n_logits_b=first_n_logits_b,
        first_len_a=first_len_a,
        first_len_b=first_len_b,
        stage1_w_diff_fro=stage1_w_diff_fro,
        stage1_theta_diff_l2=stage1_theta_diff_l2,
        stage1_silence_spikes=stage1_silence_spikes,
        no_learning_ab_max_diff=no_learning_ab_max_diff,
    )

    # Save compact safe NPZ (no pickle)
    npz_path = out_dir / "wave18_trials.npz"
    np.savez_compressed(
        npz_path,
        arms=np.array(ARMS),
        non_spiking_names=np.array(NON_SPIKING_NAMES),
        non_spiking_storage_floats=NON_SPIKING_STORAGE,
        w_init=w_init,
        w_in=w_in,
        b_in=b_in,
        b_in_orth=b_in_orth,
        a_mat=a_mat,
        a_sham=a_sham,
        w_a_post512=w_a_post512,
        w_b_post512=w_b_post512,
        theta_a_post512=theta_a_post512,
        theta_b_post512=theta_b_post512,
        noise_seeds=noise_seeds,
        first_tokens_a=first_tokens_a,
        first_tokens_b=first_tokens_b,
        first_len_a=first_len_a,
        first_len_b=first_len_b,
        first_n_logits_a=first_n_logits_a,
        first_n_logits_b=first_n_logits_b,
        first_logits_a=first_logits_a,
        first_logits_b=first_logits_b,
        stage1_w_diff_fro=stage1_w_diff_fro,
        stage1_theta_diff_l2=stage1_theta_diff_l2,
        stage1_silence_spikes=stage1_silence_spikes,
        event_steps=event_steps,
        spikes_win=spikes_win,
        snn_logits=snn_logits,
        snn_sham_logits=snn_sham_logits,
        snn_delta_norms=snn_delta_norms,
        snn_sham_delta_norms=snn_sham_delta_norms,
        ns_logits=ns_logits,
        ns_sham_logits=ns_sham_logits,
        ns_delta_norms=ns_delta_norms,
        ns_sham_delta_norms=ns_sham_delta_norms,
        no_hook_logits=no_hook_logits,
        empty_hook_logits=empty_hook_logits,
        zero_hook_logits=zero_hook_logits,
    )

    scenes_path = out_dir / "wave18_scenes.jsonl"
    with scenes_path.open("w", encoding="utf-8") as fh:
        for rec in scene_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    wall_seconds = round(time.perf_counter() - t0, 3)
    summary = {
        "run_id": RUN_ID,
        "utc_finished": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_seconds": wall_seconds,
        "env": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_num_threads": int(torch.get_num_threads()),
            "observed_activation_dtypes": sorted(observed_dtypes),
        },
        "model": {
            "kind": "frozen_random_causal_transformer_non_semantic_wiring_diagnostic",
            "not_9b": True,
            "not_language_model": True,
            "model_seed": MODEL_SEED,
            "vocab": w17.VOCAB,
            "d_model": w17.HIDDEN,
            "n_layers": w17.N_LAYERS,
            "n_heads": 4,
            "d_ff": 128,
            "dtype": "float32",
            "capture_layer_index": w17.CAPTURE_LAYER,
            "modulation_layer_index": w17.MOD_LAYER,
        },
        "protocol_and_params": {
            "protocol_id": proto.protocol_id,
            "protocol_sha256": proto.config_sha256,
            "plan_frozen_sha256": _sha256_file(HERE / "PLAN_FROZEN.md") if (HERE / "PLAN_FROZEN.md").is_file() else None,
            "script_sha256": _sha256_file(Path(__file__)),
            "n_scenes": N_SCENES,
            "scene_len": SCENE_LEN,
            "unrelated_len": UNRELATED_LEN,
            "n_gen": N_GEN,
            "stop_id": STOP_ID,
            "obs_token": OBS_TOKEN,
            "silence_steps_stage1": SILENCE_STEPS_STAGE1,
            "n_noise": N_NOISE,
            "probe_wait_steps": PROBE_WAIT_STEPS,
            "readout_window": READOUT_WINDOW,
            "noise_sigma": float(proto.snn.noise_sigma),
            "theta_decay": THETA_DECAY,
            "eta_theta": ETA_THETA,
            "theta_max": THETA_MAX,
            "eta_w": ETA_W,
            "beta_pred": BETA_PRED,
            "pred_threshold": PRED_THRESHOLD,
            "w_max": float(proto.snn.w_max),
            "gamma": gamma,
            "readout_upper_bound": bound,
            "mem_decay": MEM_DECAY,
            "eta_outer": ETA_OUTER,
            "eta_linear": ETA_LINEAR,
            "snn_slow_storage_floats": 64 * 64 + 64,
            "snn_active_offdiag_plus_theta_floats": 64 * 63 + 64,
            "seeds": {
                "scene_seed_base": SCENE_SEED_BASE,
                "unrelated_seed_base": UNRELATED_SEED_BASE,
                "decode_a_base": DECODE_A_BASE,
                "decode_b_base": DECODE_B_BASE,
                "noise_seed_base": NOISE_SEED_BASE,
                "sham_orth_seed": SHAM_ORTH_SEED,
            },
        },
        "hook_path_controls": {
            "obs_token": OBS_TOKEN,
            "zero_hook_vs_no_hook_max_abs": float(np.max(np.abs(zero_hook_logits - no_hook_logits))),
            "empty_hook_vs_no_hook_max_abs": float(np.max(np.abs(empty_hook_logits - no_hook_logits))),
            "zero_hook_vs_empty_hook_max_abs": float(np.max(np.abs(zero_hook_logits - empty_hook_logits))),
            "zero_hook_info": zero_info,
            "empty_hook_info": empty_info,
        },
        "orthogonal_map_checks": {
            "b_in_orth_max_dot": float(np.max(np.abs(b_in @ b_in_orth.T))),
            "b_in_orth_gram_err": float(np.max(np.abs(b_in_orth @ b_in_orth.T - np.eye(16)))),
            "a_mat_vs_a_sham_max_dot": float(np.max(np.abs(a_mat @ a_sham.T))),
        },
        "artifacts": {
            "summary_json": "wave18_summary.json",
            "scenes_jsonl": "wave18_scenes.jsonl",
            "trials_npz": "wave18_trials.npz",
            "trials_npz_bytes": int(npz_path.stat().st_size),
            "trials_npz_sha256": _sha256_file(npz_path),
            "scenes_jsonl_sha256": _sha256_file(scenes_path),
        },
        "analysis": analysis,
    }
    summary_path = out_dir / "wave18_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Compact stdout digest
    print(json.dumps({
        "run_id": RUN_ID,
        "wall_seconds": wall_seconds,
        "npz_bytes": int(npz_path.stat().st_size),
        "program_bug_alert_count": analysis["program_bug_alert_count"],
        "post_512_w_diff_nonzero_scenes": analysis["stage1_divergence"]["post_512_w_diff_nonzero_scenes"],
        "post_512_theta_diff_nonzero_scenes": analysis["stage1_divergence"]["post_512_theta_diff_nonzero_scenes"],
        "silence512_restarts_A_B": [
            analysis["stage1_divergence"]["silence512_restarts_scenes_A"],
            analysis["stage1_divergence"]["silence512_restarts_scenes_B"],
        ],
        "equal_len_scenes": len(analysis["equal_len_scenes"]),
        "valid_hist_scenes": analysis["valid_hist_scenes_count"],
        "hook_zero_max_abs": summary["hook_path_controls"]["zero_hook_vs_no_hook_max_abs"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
