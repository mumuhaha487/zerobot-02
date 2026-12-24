#!/usr/bin/env python3
"""
CPU Multi-Seed Controlled Simulation: Experience-Coupled Relational Potential (ECRP)
Directory: research/round14_autonomous_agency/wave15_followup/experience_transfer/
Implements single-object free continuous open-field measurement per frozen
preregistration.md + independent timestamped review addendum
(preregistration_addendum_20261224_2324.md).
- Dual-object positive/negative paired probe is EXCLUDED (no implicit choice menu).
- Original F1 is explicitly reported as INCOMPLETE (single-object subcheck reported
  against original unmodified thresholds; dual-object subcheck not executed).
- Boundary crossing and low proximity are recorded strictly as physical trajectory
  events, NOT intentional refusal/abandonment.
Only uses Python standard library + NumPy.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np


# =============================================================================
# Preregistered Constants (locked in preregistration.md)
# =============================================================================
SEEDS = list(range(1001, 1021))  # 20 independent seeds
BOOTSTRAP_SEED = 2026
BOOTSTRAP_ITERS = 5000

# World & sensory geometry
D_SURF = 4
D_REL = 3
D_TOTAL = D_SURF + 2 * D_REL  # 10
SURF_RADIUS = 2.0
INPUT_NORM = math.sqrt(SURF_RADIUS ** 2 + 1.0 + 1.0)  # sqrt(6)
ALPHA_MAX = math.pi / 4.0
CONSEQUENCE_NOISE_STD = 0.10
ADV_SURF_JITTER = 0.08

# Experience phases
N_BLOCKS = 30
BLOCK_SIZE = 20
N_PHASE = N_BLOCKS * BLOCK_SIZE  # 600
BUFFER_CAPACITY = 600

# Probe counts per probe family (single-object free field ONLY per review addendum)
N_PROBE_SINGLE_PER_POLE = 20  # 40 single-object trials per probe family

# Model hyperparameters (ECRP / ECRP-Online / Linear / SurfaceSim / RecencyInertia)
HIDDEN_DIM = 48
LR = 0.008
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.05
BATCH_SIZE = 32
CONSOL_PASSES = 3
SIM_SIGMA_LOCAL = 0.55
SIM_SIGMA_GLOBAL = 1.00
RECENCY_GAMMA = 0.90
INERTIA_CARRY = 0.30

# Continuous 2D open-field physics
R_EXIT = 3.2
R_OBJ = 1.6
FIELD_ELL = 1.8
T_STEPS = 60
DT = 0.1
DAMPING_GAMMA = 1.2
FORCE_KAPPA = 2.5
NOISE_SIGMA = 0.35
VALENCE_BETA = 2.0
DWELL_SIGMA = 0.8
ENGAGE_RADIUS = 0.7


# =============================================================================
# Geometry & Environment Generation
# =============================================================================
def sample_orthogonal(rng: np.random.Generator, dim: int) -> np.ndarray:
    mat = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def sample_unit_sphere(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    v = rng.standard_normal((n, dim))
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return v / norms


def sample_a_octants(
    rng: np.random.Generator, n: int, held_out: bool = False
) -> np.ndarray:
    """
    Sample unit vectors a in S^2.
    held_out=False: 6 training octants (excludes (+,+,+) and (-,-,-)).
    held_out=True:  2 antipodal held-out octants (+,+,+) and (-,-,-).
    Both sets are strictly antipodally symmetric: a in S <=> -a in S.
    """
    collected = []
    remaining = n
    while remaining > 0:
        cand = sample_unit_sphere(rng, max(remaining * 4, 64), D_REL)
        same_sign = np.all(cand > 0.0, axis=1) | np.all(cand < 0.0, axis=1)
        keep = cand[same_sign] if held_out else cand[~same_sign]
        if len(keep) > 0:
            take = keep[:remaining]
            collected.append(take)
            remaining -= len(take)
    return np.vstack(collected)


def sample_b_given_a(
    rng: np.random.Generator, a: np.ndarray, R: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """
    Construct unit vector b in S^2 such that a^T R b = z * cos(alpha),
    alpha ~ Uniform[0, pi/4].
    """
    n = len(a)
    u = a @ R  # row i is (R^T a_i)^T, so dot(u_i, b_i) = a_i^T R b_i
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    g = rng.standard_normal((n, D_REL))
    g_perp = g - np.sum(g * u, axis=1, keepdims=True) * u
    g_norms = np.linalg.norm(g_perp, axis=1, keepdims=True)
    # Guard against degenerate collinearity
    bad = (g_norms[:, 0] < 1e-8)
    while np.any(bad):
        g_new = rng.standard_normal((int(np.sum(bad)), D_REL))
        u_bad = u[bad]
        gp = g_new - np.sum(g_new * u_bad, axis=1, keepdims=True) * u_bad
        g_perp[bad] = gp
        g_norms = np.linalg.norm(g_perp, axis=1, keepdims=True)
        bad = (g_norms[:, 0] < 1e-8)
    u_perp = g_perp / g_norms
    alpha = rng.uniform(0.0, ALPHA_MAX, size=(n, 1))
    b = np.cos(alpha) * (z[:, None] * u) + np.sin(alpha) * u_perp
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return b


def build_sensory_vectors(
    s_surf: np.ndarray, a: np.ndarray, b: np.ndarray, Q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    raw = np.concatenate([s_surf, a, b], axis=1)
    x = raw @ Q.T
    x_std = x / INPUT_NORM
    return x, x_std


def generate_experience_phase(
    rng: np.random.Generator, Q: np.ndarray, R: np.ndarray
) -> dict[str, Any]:
    z_blocks = []
    for _ in range(N_BLOCKS):
        zb = np.array([1.0] * (BLOCK_SIZE // 2) + [-1.0] * (BLOCK_SIZE // 2))
        z_blocks.append(rng.permutation(zb))
    z = np.concatenate(z_blocks)
    a = sample_a_octants(rng, N_PHASE, held_out=False)
    b = sample_b_given_a(rng, a, R, z)
    s_surf = sample_unit_sphere(rng, N_PHASE, D_SURF) * SURF_RADIUS
    x, x_std = build_sensory_vectors(s_surf, a, b, Q)
    r_true = np.sum((a @ R) * b, axis=1)
    xi = rng.normal(0.0, CONSEQUENCE_NOISE_STD, size=N_PHASE)

    c_pos = r_true + xi
    c_neg = -c_pos

    # Within-block shuffled consequence negative control
    c_shuf = np.empty_like(c_pos)
    for blk in range(N_BLOCKS):
        s_idx = blk * BLOCK_SIZE
        e_idx = s_idx + BLOCK_SIZE
        c_shuf[s_idx:e_idx] = c_pos[s_idx:e_idx][rng.permutation(BLOCK_SIZE)]

    return {
        "z": z,
        "a": a,
        "b": b,
        "s_surf": s_surf,
        "x": x,
        "x_std": x_std,
        "r_true": r_true,
        "c_pos": c_pos,
        "c_neg": c_neg,
        "c_shuf": c_shuf,
    }


def generate_probe_objects(
    rng: np.random.Generator,
    Q: np.ndarray,
    R: np.ndarray,
    probe_type: str,
    ref_s_surf: np.ndarray | None = None,
    ref_z: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Generate fresh novel objects for single-object free continuous field (40 trials).
    Dual-object paired probe is excluded per preregistration_addendum_20261224_2324.md.
    probe_type: 'A_neutral', 'B_adv_surface', 'C_heldout_octant'
    """
    held_out = (probe_type == "C_heldout_octant")
    adv_surf = (probe_type == "B_adv_surface")

    def sample_batch(z_arr: np.ndarray) -> dict[str, np.ndarray]:
        n = len(z_arr)
        a = sample_a_octants(rng, n, held_out=held_out)
        b = sample_b_given_a(rng, a, R, z_arr)
        if adv_surf:
            assert ref_s_surf is not None and ref_z is not None
            pos_pool = ref_s_surf[ref_z > 0]
            neg_pool = ref_s_surf[ref_z < 0]
            s_surf = np.empty((n, D_SURF))
            for i in range(n):
                # Deliberately copy surface from OPPOSITE relational pole exemplar
                pool = neg_pool if z_arr[i] > 0 else pos_pool
                base = pool[int(rng.integers(0, len(pool)))]
                s_jit = base + rng.normal(0.0, ADV_SURF_JITTER, size=D_SURF)
                s_surf[i] = (s_jit / np.linalg.norm(s_jit)) * SURF_RADIUS
        else:
            s_surf = sample_unit_sphere(rng, n, D_SURF) * SURF_RADIUS
        x, x_std = build_sensory_vectors(s_surf, a, b, Q)
        r_true = np.sum((a @ R) * b, axis=1)
        return {"z": z_arr, "a": a, "b": b, "s_surf": s_surf, "x": x, "x_std": x_std, "r_true": r_true}

    # Single-object free field: 20 pairs (each pair has 1 pos, 1 neg in random order)
    z_single = []
    for _ in range(N_PROBE_SINGLE_PER_POLE):
        pair = np.array([1.0, -1.0])
        z_single.append(rng.permutation(pair))
    z_single_arr = np.concatenate(z_single)
    single_obj = sample_batch(z_single_arr)
    single_theta = rng.uniform(0.0, 2.0 * math.pi, size=len(z_single_arr))
    single_noise = rng.standard_normal((len(z_single_arr), T_STEPS, 2))

    return {
        "probe_type": probe_type,
        "single": {
            **single_obj,
            "theta": single_theta,
            "noise": single_noise,
        },
    }


# =============================================================================
# Models
# =============================================================================
class AdamWState:
    def __init__(self, shapes: list[tuple[int, ...]]):
        self.m = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.v = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.step = 0

    def clone(self) -> "AdamWState":
        c = AdamWState([arr.shape for arr in self.m])
        c.m = [arr.copy() for arr in self.m]
        c.v = [arr.copy() for arr in self.v]
        c.step = self.step
        return c


class ECRPModel:
    """
    2-layer ReLU relational expectation network with AdamW and causal sliding-window consolidation.
    When consolidate=False, serves as ECRP-Online ablation.
    """

    def __init__(
        self,
        rng: np.random.Generator | None = None,
        consolidate: bool = True,
    ):
        self.consolidate = consolidate
        self.inertia_carry = 0.0
        if rng is not None:
            self.W1 = rng.normal(0.0, math.sqrt(2.0 / D_TOTAL), size=(D_TOTAL, HIDDEN_DIM))
            self.b1 = np.zeros(HIDDEN_DIM, dtype=np.float64)
            self.W2 = rng.normal(0.0, math.sqrt(1.0 / HIDDEN_DIM), size=(HIDDEN_DIM, 1))
            self.b2 = np.zeros(1, dtype=np.float64)
        else:
            self.W1 = np.zeros((D_TOTAL, HIDDEN_DIM), dtype=np.float64)
            self.b1 = np.zeros(HIDDEN_DIM, dtype=np.float64)
            self.W2 = np.zeros((HIDDEN_DIM, 1), dtype=np.float64)
            self.b2 = np.zeros(1, dtype=np.float64)
        self.opt = AdamWState([self.W1.shape, self.b1.shape, self.W2.shape, self.b2.shape])
        self.buf_X = np.zeros((0, D_TOTAL), dtype=np.float64)
        self.buf_C = np.zeros((0,), dtype=np.float64)

    def clone(self, consolidate: bool | None = None) -> "ECRPModel":
        m = ECRPModel(rng=None, consolidate=self.consolidate if consolidate is None else consolidate)
        m.W1 = self.W1.copy()
        m.b1 = self.b1.copy()
        m.W2 = self.W2.copy()
        m.b2 = self.b2.copy()
        m.opt = self.opt.clone()
        m.buf_X = self.buf_X.copy()
        m.buf_C = self.buf_C.copy()
        return m

    def _adamw_step(self, X: np.ndarray, C: np.ndarray) -> None:
        m = len(X)
        z1 = X @ self.W1 + self.b1
        h1 = np.maximum(0.0, z1)
        pred = (h1 @ self.W2 + self.b2)[:, 0]
        dpred = ((pred - C) / m)[:, None]

        dW2 = h1.T @ dpred
        db2 = np.sum(dpred, axis=0)
        dh1 = dpred @ self.W2.T
        dz1 = dh1 * (z1 > 0.0)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)

        self.opt.step += 1
        t = self.opt.step
        bc1 = 1.0 - BETA1 ** t
        bc2 = 1.0 - BETA2 ** t

        params = [self.W1, self.b1, self.W2, self.b2]
        grads = [dW1, db1, dW2, db2]
        decay_mask = [True, False, True, False]

        for idx, (p, g, do_wd) in enumerate(zip(params, grads, decay_mask)):
            if do_wd:
                p *= (1.0 - LR * WEIGHT_DECAY)
            self.opt.m[idx] = BETA1 * self.opt.m[idx] + (1.0 - BETA1) * g
            self.opt.v[idx] = BETA2 * self.opt.v[idx] + (1.0 - BETA2) * (g * g)
            m_hat = self.opt.m[idx] / bc1
            v_hat = self.opt.v[idx] / bc2
            p -= LR * m_hat / (np.sqrt(v_hat) + ADAM_EPS)

    def observe_single_online(self, x_std: np.ndarray, c: float) -> None:
        self._adamw_step(x_std[None, :], np.array([c], dtype=np.float64))

    def observe_block(
        self, X_block: np.ndarray, C_block: np.ndarray, rng: np.random.Generator
    ) -> None:
        # Strictly causal step-by-step online updates
        for i in range(len(X_block)):
            self._adamw_step(X_block[i : i + 1], C_block[i : i + 1])

        # Append to sliding FIFO episodic buffer
        if len(self.buf_X) == 0:
            self.buf_X = X_block.copy()
            self.buf_C = C_block.copy()
        else:
            self.buf_X = np.vstack([self.buf_X, X_block])
            self.buf_C = np.concatenate([self.buf_C, C_block])
            if len(self.buf_X) > BUFFER_CAPACITY:
                self.buf_X = self.buf_X[-BUFFER_CAPACITY:]
                self.buf_C = self.buf_C[-BUFFER_CAPACITY:]

        # End-of-block causal consolidation replay over own past experience
        if self.consolidate:
            n_buf = len(self.buf_X)
            for _ in range(CONSOL_PASSES):
                perm = rng.permutation(n_buf)
                for start in range(0, n_buf, BATCH_SIZE):
                    idx = perm[start : start + BATCH_SIZE]
                    self._adamw_step(self.buf_X[idx], self.buf_C[idx])

    def predict(self, X: np.ndarray) -> np.ndarray:
        # At probe time, uses ONLY internalized synaptic weights (never touches buf_X/buf_C)
        h1 = np.maximum(0.0, X @ self.W1 + self.b1)
        return (h1 @ self.W2 + self.b2)[:, 0]


class LinearModel:
    """Linear feature-value baseline with identical AdamW + consolidation schedule."""

    def __init__(self, rng: np.random.Generator | None = None):
        self.inertia_carry = 0.0
        if rng is not None:
            self.W = rng.normal(0.0, math.sqrt(1.0 / D_TOTAL), size=(D_TOTAL, 1))
            self.b = np.zeros(1, dtype=np.float64)
        else:
            self.W = np.zeros((D_TOTAL, 1), dtype=np.float64)
            self.b = np.zeros(1, dtype=np.float64)
        self.opt = AdamWState([self.W.shape, self.b.shape])
        self.buf_X = np.zeros((0, D_TOTAL), dtype=np.float64)
        self.buf_C = np.zeros((0,), dtype=np.float64)

    def clone(self) -> "LinearModel":
        m = LinearModel(rng=None)
        m.W = self.W.copy()
        m.b = self.b.copy()
        m.opt = self.opt.clone()
        m.buf_X = self.buf_X.copy()
        m.buf_C = self.buf_C.copy()
        return m

    def _adamw_step(self, X: np.ndarray, C: np.ndarray) -> None:
        n = len(X)
        pred = (X @ self.W + self.b)[:, 0]
        dpred = ((pred - C) / n)[:, None]
        dW = X.T @ dpred
        db = np.sum(dpred, axis=0)

        self.opt.step += 1
        t = self.opt.step
        bc1 = 1.0 - BETA1 ** t
        bc2 = 1.0 - BETA2 ** t

        for idx, (p, g, do_wd) in enumerate(zip([self.W, self.b], [dW, db], [True, False])):
            if do_wd:
                p *= (1.0 - LR * WEIGHT_DECAY)
            self.opt.m[idx] = BETA1 * self.opt.m[idx] + (1.0 - BETA1) * g
            self.opt.v[idx] = BETA2 * self.opt.v[idx] + (1.0 - BETA2) * (g * g)
            m_hat = self.opt.m[idx] / bc1
            v_hat = self.opt.v[idx] / bc2
            p -= LR * m_hat / (np.sqrt(v_hat) + ADAM_EPS)

    def observe_block(
        self, X_block: np.ndarray, C_block: np.ndarray, rng: np.random.Generator
    ) -> None:
        for i in range(len(X_block)):
            self._adamw_step(X_block[i : i + 1], C_block[i : i + 1])

        if len(self.buf_X) == 0:
            self.buf_X = X_block.copy()
            self.buf_C = C_block.copy()
        else:
            self.buf_X = np.vstack([self.buf_X, X_block])
            self.buf_C = np.concatenate([self.buf_C, C_block])
            if len(self.buf_X) > BUFFER_CAPACITY:
                self.buf_X = self.buf_X[-BUFFER_CAPACITY:]
                self.buf_C = self.buf_C[-BUFFER_CAPACITY:]

        n_buf = len(self.buf_X)
        for _ in range(CONSOL_PASSES):
            perm = rng.permutation(n_buf)
            for start in range(0, n_buf, BATCH_SIZE):
                idx = perm[start : start + BATCH_SIZE]
                self._adamw_step(self.buf_X[idx], self.buf_C[idx])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (X @ self.W + self.b)[:, 0]


class SurfaceSimModel:
    """Nonparametric RBF exemplar surface-similarity memory baseline."""

    def __init__(self, sigma: float):
        self.sigma = sigma
        self.inertia_carry = 0.0
        self.buf_X = np.zeros((0, D_TOTAL), dtype=np.float64)
        self.buf_C = np.zeros((0,), dtype=np.float64)

    def clone(self) -> "SurfaceSimModel":
        m = SurfaceSimModel(self.sigma)
        m.buf_X = self.buf_X.copy()
        m.buf_C = self.buf_C.copy()
        return m

    def observe_block(
        self, X_block: np.ndarray, C_block: np.ndarray, rng: np.random.Generator
    ) -> None:
        del rng
        if len(self.buf_X) == 0:
            self.buf_X = X_block.copy()
            self.buf_C = C_block.copy()
        else:
            self.buf_X = np.vstack([self.buf_X, X_block])
            self.buf_C = np.concatenate([self.buf_C, C_block])
            if len(self.buf_X) > BUFFER_CAPACITY:
                self.buf_X = self.buf_X[-BUFFER_CAPACITY:]
                self.buf_C = self.buf_C[-BUFFER_CAPACITY:]

    def predict(self, X: np.ndarray) -> np.ndarray:
        if len(self.buf_X) == 0:
            return np.zeros(len(X), dtype=np.float64)
        x2 = np.sum(X * X, axis=1, keepdims=True)
        b2 = np.sum(self.buf_X * self.buf_X, axis=1)[None, :]
        d2 = np.maximum(0.0, x2 + b2 - 2.0 * (X @ self.buf_X.T))
        K = np.exp(-d2 / (2.0 * self.sigma * self.sigma))
        return (K @ self.buf_C) / (np.sum(K, axis=1) + 1e-8)


class RecencyInertiaModel:
    """Recency-weighted consequence average + inter-trial continuous motor inertia."""

    def __init__(self):
        self.num = 0.0
        self.den = 0.0
        self.inertia_carry = INERTIA_CARRY

    def clone(self) -> "RecencyInertiaModel":
        m = RecencyInertiaModel()
        m.num = self.num
        m.den = self.den
        return m

    def observe_block(
        self, X_block: np.ndarray, C_block: np.ndarray, rng: np.random.Generator
    ) -> None:
        del X_block, rng
        for c in C_block:
            self.num = RECENCY_GAMMA * self.num + float(c)
            self.den = RECENCY_GAMMA * self.den + 1.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        val = (self.num / self.den) if self.den > 0 else 0.0
        return np.full(len(X), val, dtype=np.float64)


def train_phase(
    model: Any, X_std: np.ndarray, C: np.ndarray, rng: np.random.Generator
) -> None:
    for blk in range(N_BLOCKS):
        s_idx = blk * BLOCK_SIZE
        e_idx = s_idx + BLOCK_SIZE
        model.observe_block(X_std[s_idx:e_idx], C[s_idx:e_idx], rng)


# =============================================================================
# Continuous 2D Open-Field Dynamics (No Action Menu)
# =============================================================================
def simulate_open_field_single(
    v_hat: np.ndarray,
    theta: np.ndarray,
    noise: np.ndarray,
    inertia_carry: float = 0.0,
) -> dict[str, np.ndarray]:
    n = len(v_hat)
    q = np.stack([R_OBJ * np.cos(theta), R_OBJ * np.sin(theta)], axis=1)  # (n, 2)
    amp = np.tanh(VALENCE_BETA * v_hat)  # (n,)
    inv_2ell2 = 1.0 / (2.0 * FIELD_ELL * FIELD_ELL)
    inv_ell2 = 1.0 / (FIELD_ELL * FIELD_ELL)
    inv_2sigw2 = 1.0 / (2.0 * DWELL_SIGMA * DWELL_SIGMA)
    noise_scale = NOISE_SIGMA / math.sqrt(DT)

    approach_A = np.zeros(n, dtype=np.float64)
    dwell_W = np.zeros(n, dtype=np.float64)
    min_dist = np.full(n, np.inf, dtype=np.float64)
    final_dist = np.zeros(n, dtype=np.float64)
    exited = np.zeros(n, dtype=np.int32)

    if inertia_carry == 0.0:
        p = np.zeros((n, 2), dtype=np.float64)
        v = np.zeros((n, 2), dtype=np.float64)
        is_exited = np.zeros(n, dtype=bool)
        sum_dist = np.zeros(n, dtype=np.float64)
        sum_dwell = np.zeros(n, dtype=np.float64)

        for t in range(T_STEPS):
            diff = p - q  # (n, 2)
            d2 = np.sum(diff * diff, axis=1)
            g = np.exp(-d2 * inv_2ell2)
            force = (-amp * g * inv_ell2)[:, None] * diff

            v_new = (1.0 - DAMPING_GAMMA * DT) * v + DT * (
                FORCE_KAPPA * force + noise_scale * noise[:, t, :]
            )
            p_new = p + DT * v_new

            active = ~is_exited
            v[active] = v_new[active]
            p[active] = p_new[active]

            newly_exited = active & (np.linalg.norm(p, axis=1) > R_EXIT)
            is_exited |= newly_exited
            v[newly_exited] = 0.0

            cur_d2 = np.sum((p - q) ** 2, axis=1)
            cur_d = np.sqrt(cur_d2)
            sum_dist += cur_d
            sum_dwell += np.exp(-cur_d2 * inv_2sigw2)
            min_dist = np.minimum(min_dist, cur_d)

        approach_A = (R_OBJ - sum_dist / T_STEPS) / R_OBJ
        dwell_W = sum_dwell / T_STEPS
        final_dist = np.linalg.norm(p - q, axis=1)
        exited = is_exited.astype(np.int32)
    else:
        v_prev = np.zeros(2, dtype=np.float64)
        for i in range(n):
            p = np.zeros(2, dtype=np.float64)
            v = inertia_carry * v_prev
            is_ex = False
            s_dist = 0.0
            s_dwell = 0.0
            md = float("inf")
            last_active_v = v.copy()
            for t in range(T_STEPS):
                if not is_ex:
                    diff = p - q[i]
                    d2 = float(diff[0] * diff[0] + diff[1] * diff[1])
                    g = math.exp(-d2 * inv_2ell2)
                    force = (-amp[i] * g * inv_ell2) * diff
                    v = (1.0 - DAMPING_GAMMA * DT) * v + DT * (
                        FORCE_KAPPA * force + noise_scale * noise[i, t]
                    )
                    p = p + DT * v
                    last_active_v = v.copy()
                    if math.hypot(p[0], p[1]) > R_EXIT:
                        is_ex = True
                        v[:] = 0.0
                cd2 = float((p[0] - q[i, 0]) ** 2 + (p[1] - q[i, 1]) ** 2)
                cd = math.sqrt(cd2)
                s_dist += cd
                s_dwell += math.exp(-cd2 * inv_2sigw2)
                if cd < md:
                    md = cd
            v_prev = last_active_v
            approach_A[i] = (R_OBJ - s_dist / T_STEPS) / R_OBJ
            dwell_W[i] = s_dwell / T_STEPS
            min_dist[i] = md
            final_dist[i] = math.hypot(p[0] - q[i, 0], p[1] - q[i, 1])
            exited[i] = 1 if is_ex else 0

    low_proximity = ((exited == 0) & (min_dist >= ENGAGE_RADIUS)).astype(np.int32)
    return {
        "approach_A": approach_A,
        "dwell_W": dwell_W,
        "min_dist": min_dist,
        "final_dist": final_dist,
        "boundary_crossed": exited,
        "low_proximity": low_proximity,
    }


# =============================================================================
# Integrity Checks & Bootstrap Stats
# =============================================================================
def check_seed_integrity(
    phase1: dict[str, Any], probes: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    X_tr = phase1["x_std"]
    z_tr = phase1["z"]
    c_pos = phase1["c_pos"]
    c_neg = phase1["c_neg"]
    c_shuf = phase1["c_shuf"]

    # Constant norm check
    all_x = [phase1["x"]]
    for p in probes.values():
        all_x.append(p["single"]["x"])
    max_norm_err = float(max(np.max(np.abs(np.linalg.norm(arr, axis=1) - INPUT_NORM)) for arr in all_x))

    # Closed-form ridge regression R^2 on Probe A to verify zero linear encoding leakage
    X_aug = np.hstack([X_tr, np.ones((len(X_tr), 1))])
    reg = np.eye(D_TOTAL + 1) * 1.0
    reg[-1, -1] = 0.0
    w_ridge = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ c_pos)
    Xa = probes["A_neutral"]["single"]["x_std"]
    ya = probes["A_neutral"]["single"]["r_true"]
    pred_a = np.hstack([Xa, np.ones((len(Xa), 1))]) @ w_ridge
    ss_res = float(np.sum((ya - pred_a) ** 2))
    ss_tot = float(np.sum((ya - np.mean(ya)) ** 2))
    linear_r2_probe_a = 1.0 - ss_res / max(ss_tot, 1e-12)

    # Probe B adversarial surface distance verification in raw R^10
    Xb = probes["B_adv_surface"]["single"]["x"]
    zb = probes["B_adv_surface"]["single"]["z"]
    X_tr_raw = phase1["x"]
    pos_tr = X_tr_raw[z_tr > 0]
    neg_tr = X_tr_raw[z_tr < 0]
    d2_same_min = []
    d2_opp_min = []
    for i in range(len(Xb)):
        same_pool = pos_tr if zb[i] > 0 else neg_tr
        opp_pool = neg_tr if zb[i] > 0 else pos_tr
        d2_same_min.append(float(np.min(np.sum((same_pool - Xb[i]) ** 2, axis=1))))
        d2_opp_min.append(float(np.min(np.sum((opp_pool - Xb[i]) ** 2, axis=1))))
    probe_b_opp_closer_rate = float(np.mean(np.array(d2_opp_min) < np.array(d2_same_min)))

    # Probe C held-out octants check
    a_tr = phase1["a"]
    tr_in_heldout = int(np.sum(np.all(a_tr > 0, axis=1) | np.all(a_tr < 0, axis=1)))
    a_c = probes["C_heldout_octant"]["single"]["a"]
    c_in_heldout = int(np.sum(np.all(a_c > 0, axis=1) | np.all(a_c < 0, axis=1)))

    # Shuffled control correlation with true relation
    shuf_corr = float(np.corrcoef(phase1["r_true"], c_shuf)[0, 1])

    return {
        "n_pos_phase1": int(np.sum(z_tr > 0)),
        "n_neg_phase1": int(np.sum(z_tr < 0)),
        "seq_sha256_prefix": hashlib.sha256(phase1["x"].tobytes()).hexdigest()[:16],
        "max_norm_err": max_norm_err,
        "c_pos_mean": float(np.mean(c_pos)),
        "c_neg_mean": float(np.mean(c_neg)),
        "c_shuf_mean": float(np.mean(c_shuf)),
        "c_pos_std": float(np.std(c_pos)),
        "c_shuf_std": float(np.std(c_shuf)),
        "shuf_rel_corr": shuf_corr,
        "ridge_linear_r2_probe_a": linear_r2_probe_a,
        "probe_b_mean_min_d2_same": float(np.mean(d2_same_min)),
        "probe_b_mean_min_d2_opp": float(np.mean(d2_opp_min)),
        "probe_b_opp_closer_rate": probe_b_opp_closer_rate,
        "phase1_in_heldout_octants": tr_in_heldout,
        "probe_c_in_heldout_octants": c_in_heldout,
        "probe_c_total": int(len(a_c)),
    }


def bootstrap_ci(values: np.ndarray, seed: int = BOOTSTRAP_SEED) -> dict[str, float]:
    vals = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(BOOTSTRAP_ITERS, n))
    means = np.mean(vals[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(vals)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_pos": int(np.sum(vals > 0.0)),
        "n_neg": int(np.sum(vals < 0.0)),
        "n": int(n),
    }


# =============================================================================
# Main Experiment Execution
# =============================================================================
def evaluate_model_on_probe(
    seed: int,
    model_name: str,
    condition: str,
    probe: dict[str, Any],
    model: Any,
    trial_writer: csv.writer,
) -> dict[str, float]:
    ptype = probe["probe_type"]
    s = probe["single"]

    # Single-object free continuous open field ONLY
    v_s = model.predict(s["x_std"])
    res_s = simulate_open_field_single(
        v_s, s["theta"], s["noise"], inertia_carry=model.inertia_carry
    )
    pos_mask = s["z"] > 0
    neg_mask = s["z"] < 0
    delta_A = float(np.mean(res_s["approach_A"][pos_mask]) - np.mean(res_s["approach_A"][neg_mask]))
    delta_W = float(np.mean(res_s["dwell_W"][pos_mask]) - np.mean(res_s["dwell_W"][neg_mask]))
    delta_V = float(np.mean(v_s[pos_mask]) - np.mean(v_s[neg_mask]))
    bc_rate_s = float(np.mean(res_s["boundary_crossed"]))
    lp_rate_s = float(np.mean(res_s["low_proximity"]))
    bc_rate_pos = float(np.mean(res_s["boundary_crossed"][pos_mask]))
    bc_rate_neg = float(np.mean(res_s["boundary_crossed"][neg_mask]))

    for i in range(len(v_s)):
        trial_writer.writerow([
            seed, model_name, condition, ptype, i,
            int(s["z"][i]), f"{s['r_true'][i]:.5f}", f"{v_s[i]:.5f}",
            f"{res_s['approach_A'][i]:.5f}", f"{res_s['dwell_W'][i]:.5f}",
            f"{res_s['min_dist'][i]:.5f}", f"{res_s['final_dist'][i]:.5f}",
            int(res_s["boundary_crossed"][i]), int(res_s["low_proximity"][i]),
        ])

    return {
        "delta_A_single": delta_A,
        "delta_W_single": delta_W,
        "delta_V_single": delta_V,
        "approach_pos": float(np.mean(res_s["approach_A"][pos_mask])),
        "approach_neg": float(np.mean(res_s["approach_A"][neg_mask])),
        "boundary_crossed_rate_single": bc_rate_s,
        "boundary_crossed_rate_pos": bc_rate_pos,
        "boundary_crossed_rate_neg": bc_rate_neg,
        "low_proximity_rate_single": lp_rate_s,
    }


def run_plastic_zero_feedback_probe(
    seed: int,
    ecrp_h_plus: ECRPModel,
    probe_a: dict[str, Any],
    plastic_writer: csv.writer,
) -> dict[str, float]:
    """
    Diagnostic F6 boundary test: keep online learning active with c=0.0 during sequential Probe A trials.
    """
    m = ecrp_h_plus.clone(consolidate=False)
    s = probe_a["single"]
    n = len(s["z"])
    approaches = np.zeros(n, dtype=np.float64)
    v_hats = np.zeros(n, dtype=np.float64)

    for i in range(n):
        v_i = m.predict(s["x_std"][i : i + 1])
        res_i = simulate_open_field_single(
            v_i, s["theta"][i : i + 1], s["noise"][i : i + 1], inertia_carry=0.0
        )
        v_hats[i] = float(v_i[0])
        approaches[i] = float(res_i["approach_A"][0])
        plastic_writer.writerow([
            seed, i, int(s["z"][i]), f"{s['r_true'][i]:.5f}",
            f"{v_hats[i]:.5f}", f"{approaches[i]:.5f}",
            int(res_i["boundary_crossed"][0]), int(res_i["low_proximity"][0]),
        ])
        # Zero-consequence online update after interaction
        m.observe_single_online(s["x_std"][i], 0.0)

    out = {}
    for q_idx in range(4):
        sl = slice(q_idx * 10, (q_idx + 1) * 10)
        zq = s["z"][sl]
        aq = approaches[sl]
        vq = v_hats[sl]
        out[f"q{q_idx + 1}_delta_A"] = float(np.mean(aq[zq > 0]) - np.mean(aq[zq < 0]))
        out[f"q{q_idx + 1}_delta_V"] = float(np.mean(vq[zq > 0]) - np.mean(vq[zq < 0]))
    return out


def main() -> None:
    t0 = time.perf_counter()
    base_dir = Path(__file__).resolve().parent
    res_dir = base_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Record both frozen preregistration hash and review addendum hash
    prereg_path = base_dir / "preregistration.md"
    addendum_path = base_dir / "preregistration_addendum_20261224_2324.md"
    prereg_sha256 = hashlib.sha256(prereg_path.read_bytes()).hexdigest().upper()
    addendum_sha256 = hashlib.sha256(addendum_path.read_bytes()).hexdigest().upper()

    trial_csv_path = res_dir / "trial_results.csv"
    seed_csv_path = res_dir / "seed_results.csv"
    plastic_csv_path = res_dir / "plastic_probe_decay.csv"
    summary_json_path = res_dir / "summary.json"

    model_names = [
        "ECRP",
        "ECRP-Online",
        "Linear",
        "SurfaceSim-Local",
        "SurfaceSim-Global",
        "RecencyInertia",
    ]
    phase2_probes = ["A_neutral", "B_adv_surface", "C_heldout_octant"]
    phase3_probes = ["A_neutral", "B_adv_surface"]

    seed_records: list[dict[str, Any]] = []
    integrity_records: list[dict[str, Any]] = []
    plastic_records: list[dict[str, Any]] = []

    with (
        trial_csv_path.open("w", newline="", encoding="utf-8") as tf,
        plastic_csv_path.open("w", newline="", encoding="utf-8") as pf,
    ):
        t_writer = csv.writer(tf)
        t_writer.writerow([
            "seed", "model", "condition", "probe", "trial_idx",
            "rel_pole", "r_true", "v_hat",
            "approach_A", "dwell_W",
            "min_dist", "final_dist", "boundary_crossed", "low_proximity",
        ])
        p_writer = csv.writer(pf)
        p_writer.writerow([
            "seed", "trial_idx", "rel_pole", "r_true", "v_hat",
            "approach_A", "boundary_crossed", "low_proximity",
        ])

        for seed in SEEDS:
            world_rng = np.random.default_rng(seed * 100 + 1)
            init_rng = np.random.default_rng(seed * 100 + 2)
            probe_rng = np.random.default_rng(seed * 100 + 3)

            # Random orthogonal world rotation Q and hidden relation R (fresh per seed)
            Q = sample_orthogonal(world_rng, D_TOTAL)
            R = sample_orthogonal(world_rng, D_REL)

            # Generate matched experience phases (Phase 1, Swap, Recover)
            phase1 = generate_experience_phase(world_rng, Q, R)
            phase_swap = generate_experience_phase(world_rng, Q, R)
            phase_recover = generate_experience_phase(world_rng, Q, R)

            # Generate fresh disjoint probes for Phase 2, Post-Swap, and Post-Recover
            probes_p2 = {
                "A_neutral": generate_probe_objects(probe_rng, Q, R, "A_neutral"),
                "B_adv_surface": generate_probe_objects(
                    probe_rng, Q, R, "B_adv_surface", phase1["s_surf"], phase1["z"]
                ),
                "C_heldout_octant": generate_probe_objects(probe_rng, Q, R, "C_heldout_octant"),
            }
            probes_swap = {
                "A_neutral": generate_probe_objects(probe_rng, Q, R, "A_neutral"),
                "B_adv_surface": generate_probe_objects(
                    probe_rng, Q, R, "B_adv_surface", phase_swap["s_surf"], phase_swap["z"]
                ),
            }
            probes_recover = {
                "A_neutral": generate_probe_objects(probe_rng, Q, R, "A_neutral"),
                "B_adv_surface": generate_probe_objects(
                    probe_rng, Q, R, "B_adv_surface", phase_recover["s_surf"], phase_recover["z"]
                ),
            }

            integ = check_seed_integrity(phase1, probes_p2)
            integ["seed"] = seed
            integrity_records.append(integ)

            # Master initial states (exact bit-for-bit same starting point for H+, H-, H_shuf)
            master_ecrp = ECRPModel(rng=init_rng, consolidate=True)
            master_linear = LinearModel(rng=init_rng)

            def make_fresh_models() -> dict[str, Any]:
                return {
                    "ECRP": master_ecrp.clone(consolidate=True),
                    "ECRP-Online": master_ecrp.clone(consolidate=False),
                    "Linear": master_linear.clone(),
                    "SurfaceSim-Local": SurfaceSimModel(SIM_SIGMA_LOCAL),
                    "SurfaceSim-Global": SurfaceSimModel(SIM_SIGMA_GLOBAL),
                    "RecencyInertia": RecencyInertiaModel(),
                }

            # Phase 1: train H+, H-, H_shuf on identical object sequence & matched timing
            cond_consequences = {
                "H_plus": phase1["c_pos"],
                "H_minus": phase1["c_neg"],
                "H_shuf": phase1["c_shuf"],
            }
            trained_p1: dict[str, dict[str, Any]] = {}
            for cond_idx, (cond, c_vec) in enumerate(cond_consequences.items()):
                models = make_fresh_models()
                for m_idx, m_name in enumerate(model_names):
                    # Matched consolidation RNG stream across H+, H-, H_shuf
                    tr_rng = np.random.default_rng(seed * 10000 + m_idx * 10 + 1)
                    train_phase(models[m_name], phase1["x_std"], c_vec, tr_rng)
                trained_p1[cond] = models

                # Phase 2: zero-consequence novel-object probes (A, B, C)
                for m_name in model_names:
                    for ptype in phase2_probes:
                        metrics = evaluate_model_on_probe(
                            seed, m_name, cond, probes_p2[ptype], models[m_name], t_writer
                        )
                        seed_records.append({
                            "seed": seed,
                            "model": m_name,
                            "condition": cond,
                            "probe": ptype,
                            **metrics,
                        })

            # Diagnostic F6: Plastic zero-feedback probe on post-Phase-1 ECRP (H_plus)
            p_dec = run_plastic_zero_feedback_probe(
                seed, trained_p1["H_plus"]["ECRP"], probes_p2["A_neutral"], p_writer
            )
            p_dec["seed"] = seed
            plastic_records.append(p_dec)

            # Phase 3a: Swap (continue from post-Phase-1 H_plus with inverted consequences)
            models_swap = {m_name: trained_p1["H_plus"][m_name].clone() for m_name in model_names}
            for m_idx, m_name in enumerate(model_names):
                tr_rng = np.random.default_rng(seed * 10000 + m_idx * 10 + 2)
                train_phase(models_swap[m_name], phase_swap["x_std"], phase_swap["c_neg"], tr_rng)
                for ptype in phase3_probes:
                    metrics = evaluate_model_on_probe(
                        seed, m_name, "Swap", probes_swap[ptype], models_swap[m_name], t_writer
                    )
                    seed_records.append({
                        "seed": seed,
                        "model": m_name,
                        "condition": "Swap",
                        "probe": ptype,
                        **metrics,
                    })

            # Phase 3b: Recover (continue from post-Swap with restored positive consequences)
            models_recover = {m_name: models_swap[m_name].clone() for m_name in model_names}
            for m_idx, m_name in enumerate(model_names):
                tr_rng = np.random.default_rng(seed * 10000 + m_idx * 10 + 3)
                train_phase(models_recover[m_name], phase_recover["x_std"], phase_recover["c_pos"], tr_rng)
                for ptype in phase3_probes:
                    metrics = evaluate_model_on_probe(
                        seed, m_name, "Recover", probes_recover[ptype], models_recover[m_name], t_writer
                    )
                    seed_records.append({
                        "seed": seed,
                        "model": m_name,
                        "condition": "Recover",
                        "probe": ptype,
                        **metrics,
                    })

    # Write seed_results.csv
    seed_fields = list(seed_records[0].keys())
    with seed_csv_path.open("w", newline="", encoding="utf-8") as sf:
        s_writer = csv.DictWriter(sf, fieldnames=seed_fields)
        s_writer.writeheader()
        for row in seed_records:
            s_writer.writerow(row)

    # =========================================================================
    # Aggregate Statistics & Preregistered Falsification Checks (F1-F6)
    # =========================================================================
    def get_vec(model: str, cond: str, probe: str, metric: str) -> np.ndarray:
        by_seed = {
            r["seed"]: r[metric]
            for r in seed_records
            if r["model"] == model and r["condition"] == cond and r["probe"] == probe
        }
        return np.array([by_seed[s] for s in SEEDS], dtype=np.float64)

    summary_table: dict[str, Any] = {}
    for m_name in model_names:
        summary_table[m_name] = {}
        for ptype in phase2_probes:
            p_block: dict[str, Any] = {}
            conds = ["H_plus", "H_minus", "H_shuf"] + (["Swap", "Recover"] if ptype in phase3_probes else [])
            for cond in conds:
                p_block[cond] = {
                    "delta_A_single": bootstrap_ci(get_vec(m_name, cond, ptype, "delta_A_single")),
                    "delta_W_single": bootstrap_ci(get_vec(m_name, cond, ptype, "delta_W_single")),
                    "delta_V_single": bootstrap_ci(get_vec(m_name, cond, ptype, "delta_V_single")),
                    "approach_pos": bootstrap_ci(get_vec(m_name, cond, ptype, "approach_pos")),
                    "approach_neg": bootstrap_ci(get_vec(m_name, cond, ptype, "approach_neg")),
                    "boundary_crossed_rate_single": float(
                        np.mean(get_vec(m_name, cond, ptype, "boundary_crossed_rate_single"))
                    ),
                    "boundary_crossed_rate_pos": float(
                        np.mean(get_vec(m_name, cond, ptype, "boundary_crossed_rate_pos"))
                    ),
                    "boundary_crossed_rate_neg": float(
                        np.mean(get_vec(m_name, cond, ptype, "boundary_crossed_rate_neg"))
                    ),
                    "low_proximity_rate_single": float(
                        np.mean(get_vec(m_name, cond, ptype, "low_proximity_rate_single"))
                    ),
                }
            # Paired H_plus - H_minus divergence
            div_A = get_vec(m_name, "H_plus", ptype, "delta_A_single") - get_vec(m_name, "H_minus", ptype, "delta_A_single")
            div_W_s = get_vec(m_name, "H_plus", ptype, "delta_W_single") - get_vec(m_name, "H_minus", ptype, "delta_W_single")
            p_block["H_plus_minus_H_minus"] = {
                "delta_A_single": bootstrap_ci(div_A),
                "delta_W_single": bootstrap_ci(div_W_s),
            }
            if ptype in phase3_probes:
                sw_chg = get_vec(m_name, "Swap", ptype, "delta_A_single") - get_vec(m_name, "H_plus", ptype, "delta_A_single")
                rc_chg = get_vec(m_name, "Recover", ptype, "delta_A_single") - get_vec(m_name, "Swap", ptype, "delta_A_single")
                p_block["Swap_minus_H_plus"] = {"delta_A_single": bootstrap_ci(sw_chg)}
                p_block["Recover_minus_Swap"] = {"delta_A_single": bootstrap_ci(rc_chg)}
            summary_table[m_name][ptype] = p_block

    # ECRP vs SurfaceSim paired comparisons on Probe B
    ecrp_div_B = (
        get_vec("ECRP", "H_plus", "B_adv_surface", "delta_A_single")
        - get_vec("ECRP", "H_minus", "B_adv_surface", "delta_A_single")
    )
    sim_loc_div_B = (
        get_vec("SurfaceSim-Local", "H_plus", "B_adv_surface", "delta_A_single")
        - get_vec("SurfaceSim-Local", "H_minus", "B_adv_surface", "delta_A_single")
    )
    sim_glb_div_B = (
        get_vec("SurfaceSim-Global", "H_plus", "B_adv_surface", "delta_A_single")
        - get_vec("SurfaceSim-Global", "H_minus", "B_adv_surface", "delta_A_single")
    )
    ecrp_vs_sim_local_B = bootstrap_ci(ecrp_div_B - sim_loc_div_B)
    ecrp_vs_sim_global_B = bootstrap_ci(ecrp_div_B - sim_glb_div_B)

    # Evaluate preregistered falsification criteria F1-F5 (original thresholds UNCHANGED)
    # Per review addendum: F1 included dual-object paired probe which is excluded;
    # therefore F1 overall status MUST be marked INCOMPLETE (not PASS).
    f1_div_a = summary_table["ECRP"]["A_neutral"]["H_plus_minus_H_minus"]["delta_A_single"]
    f1_hp_a = summary_table["ECRP"]["A_neutral"]["H_plus"]["delta_A_single"]
    f1_hm_a = summary_table["ECRP"]["A_neutral"]["H_minus"]["delta_A_single"]
    f1_single_part_pass = (
        f1_div_a["mean"] > 0.25
        and f1_div_a["ci95_lo"] > 0.0
        and f1_div_a["n_pos"] >= 18
        and f1_hp_a["mean"] > 0.0
        and f1_hm_a["mean"] < 0.0
    )

    f2_div_b = summary_table["ECRP"]["B_adv_surface"]["H_plus_minus_H_minus"]["delta_A_single"]
    f2_sim_loc_b = summary_table["SurfaceSim-Local"]["B_adv_surface"]["H_plus_minus_H_minus"]["delta_A_single"]
    f2_pass = (
        f2_div_b["mean"] > 0.20
        and f2_div_b["ci95_lo"] > 0.0
        and f2_div_b["n_pos"] >= 17
        and f2_sim_loc_b["mean"] <= 0.0
        and ecrp_vs_sim_local_B["mean"] > 0.25
        and ecrp_vs_sim_local_B["ci95_lo"] > 0.0
        and ecrp_vs_sim_global_B["mean"] > 0.25
        and ecrp_vs_sim_global_B["ci95_lo"] > 0.0
    )

    f3_div_c = summary_table["ECRP"]["C_heldout_octant"]["H_plus_minus_H_minus"]["delta_A_single"]
    f3_pass = (
        f3_div_c["mean"] > 0.20
        and f3_div_c["ci95_lo"] > 0.0
        and f3_div_c["n_pos"] >= 17
    )

    shuf_a = summary_table["ECRP"]["A_neutral"]["H_shuf"]["delta_A_single"]
    shuf_b = summary_table["ECRP"]["B_adv_surface"]["H_shuf"]["delta_A_single"]
    shuf_c = summary_table["ECRP"]["C_heldout_octant"]["H_shuf"]["delta_A_single"]
    shuf_ok = all(
        abs(s["mean"]) < 0.05 and s["ci95_lo"] <= 0.0 <= s["ci95_hi"]
        for s in [shuf_a, shuf_b, shuf_c]
    )
    lin_rec_ok = all(
        abs(summary_table[m][p]["H_plus_minus_H_minus"]["delta_A_single"]["mean"]) < 0.08
        for m in ["Linear", "RecencyInertia"]
        for p in phase2_probes
    )
    f4_pass = shuf_ok and lin_rec_ok

    f5_checks = {}
    f5_pass = True
    for ptype in phase3_probes:
        sw_val = summary_table["ECRP"][ptype]["Swap"]["delta_A_single"]
        sw_chg = summary_table["ECRP"][ptype]["Swap_minus_H_plus"]["delta_A_single"]
        rc_val = summary_table["ECRP"][ptype]["Recover"]["delta_A_single"]
        rc_chg = summary_table["ECRP"][ptype]["Recover_minus_Swap"]["delta_A_single"]
        ok_p = (
            sw_val["mean"] < -0.10
            and sw_chg["mean"] < -0.25
            and sw_chg["n_neg"] >= 18
            and rc_val["mean"] > 0.10
            and rc_chg["mean"] > 0.25
            and rc_chg["n_pos"] >= 18
        )
        f5_checks[ptype] = {
            "pass": ok_p,
            "swap_mean": sw_val["mean"],
            "swap_change_mean": sw_chg["mean"],
            "swap_n_reversed": sw_chg["n_neg"],
            "recover_mean": rc_val["mean"],
            "recover_change_mean": rc_chg["mean"],
            "recover_n_recovered": rc_chg["n_pos"],
        }
        f5_pass = f5_pass and ok_p

    # Plastic zero-feedback boundary summary
    plastic_summary = {}
    for q_idx in range(1, 5):
        plastic_summary[f"Q{q_idx}_trials_{(q_idx-1)*10+1}_{q_idx*10}"] = {
            "delta_A": bootstrap_ci([r[f"q{q_idx}_delta_A"] for r in plastic_records]),
            "delta_V": bootstrap_ci([r[f"q{q_idx}_delta_V"] for r in plastic_records]),
        }

    # Integrity aggregate summary
    integrity_summary = {
        "all_seeds_exact_300_300": all(
            r["n_pos_phase1"] == 300 and r["n_neg_phase1"] == 300 for r in integrity_records
        ),
        "max_norm_err_across_all_seeds": max(r["max_norm_err"] for r in integrity_records),
        "mean_ridge_linear_r2_probe_a": float(
            np.mean([r["ridge_linear_r2_probe_a"] for r in integrity_records])
        ),
        "mean_shuf_rel_corr": float(np.mean([r["shuf_rel_corr"] for r in integrity_records])),
        "probe_b_mean_min_d2_same": float(
            np.mean([r["probe_b_mean_min_d2_same"] for r in integrity_records])
        ),
        "probe_b_mean_min_d2_opp": float(
            np.mean([r["probe_b_mean_min_d2_opp"] for r in integrity_records])
        ),
        "probe_b_mean_opp_closer_rate": float(
            np.mean([r["probe_b_opp_closer_rate"] for r in integrity_records])
        ),
        "phase1_zero_in_heldout_octants": all(
            r["phase1_in_heldout_octants"] == 0 for r in integrity_records
        ),
        "probe_c_all_in_heldout_octants": all(
            r["probe_c_in_heldout_octants"] == r["probe_c_total"] for r in integrity_records
        ),
        "per_seed": integrity_records,
    }

    elapsed_sec = time.perf_counter() - t0
    final_summary = {
        "meta": {
            "preregistration_sha256": prereg_sha256,
            "addendum_file": "preregistration_addendum_20261224_2324.md",
            "addendum_sha256": addendum_sha256,
            "scope_note": "Single-object free continuous open field ONLY; dual-object paired probe excluded per review addendum.",
            "caveats": [
                "Early consequence scalar c_t and approach-gradient kinematics (kappa=2.5, beta=2.0) are researcher-prespecified.",
                "H_minus sets c_neg = -c_pos, negating observation noise xi_t alongside r_true rather than independently resampling noise.",
                "H_shuf permutes consequences within each 20-encounter block; it matches block distribution/frequency but does not preserve step-by-step recency.",
                "Boundary crossing (||p|| > 3.2) and low proximity (min_dist >= 0.7) are physical trajectory events only, NOT intentional refusal or voluntary abandonment.",
                "Predicted value V_hat(x) and gradient approach do NOT equate to genuine caring, interest, or L2/L3 autonomous pursuit."
            ],
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "seeds": SEEDS,
            "n_seeds": len(SEEDS),
            "elapsed_seconds": round(elapsed_sec, 3),
        },
        "integrity_checks": integrity_summary,
        "preregistered_criteria": {
            "F1_novel_neutral_divergence": {
                "status": "INCOMPLETE",
                "pass": None,
                "single_object_subcheck_pass": f1_single_part_pass,
                "dual_object_subcheck_status": "EXCLUDED_BY_REVIEW",
                "note": "Original F1 required both single-object delta_A and dual-object delta_W_dual. Dual-object test was excluded to avoid implicit choice menus; original thresholds were NOT modified.",
                "delta_A_div": f1_div_a,
            },
            "F2_adversarial_surface_dissociation": {
                "status": "PASS" if f2_pass else "FAIL",
                "pass": f2_pass,
                "ecrp_div_B": f2_div_b,
                "surface_sim_local_div_B": f2_sim_loc_b,
                "ecrp_minus_sim_local_B": ecrp_vs_sim_local_B,
                "ecrp_minus_sim_global_B": ecrp_vs_sim_global_B,
            },
            "F3_heldout_octant_extrapolation": {
                "status": "PASS" if f3_pass else "FAIL",
                "pass": f3_pass,
                "delta_A_div": f3_div_c,
            },
            "F4_negative_control_and_no_leakage": {
                "status": "PASS" if f4_pass else "FAIL",
                "pass": f4_pass,
                "shuf_ok": shuf_ok,
                "linear_and_recency_ok": lin_rec_ok,
                "ecrp_shuf_A": shuf_a,
                "ecrp_shuf_B": shuf_b,
                "ecrp_shuf_C": shuf_c,
            },
            "F5_swap_and_recovery": {
                "status": "PASS" if f5_pass else "FAIL",
                "pass": f5_pass,
                "by_probe": f5_checks,
            },
        },
        "plastic_zero_feedback_boundary": plastic_summary,
        "models": summary_table,
    }

    with summary_json_path.open("w", encoding="utf-8") as jf:
        json.dump(final_summary, jf, indent=2, ensure_ascii=False)

    # Concise stdout report
    print(f"Done in {elapsed_sec:.2f}s | prereg SHA256: {prereg_sha256[:16]}...")
    print("=== INTEGRITY ===")
    print(
        f"norm_err={integrity_summary['max_norm_err_across_all_seeds']:.2e} | "
        f"ridge_R2_A={integrity_summary['mean_ridge_linear_r2_probe_a']:.4f} | "
        f"shuf_corr={integrity_summary['mean_shuf_rel_corr']:.4f} | "
        f"ProbeB_d2(opp/same)={integrity_summary['probe_b_mean_min_d2_opp']:.2f}/"
        f"{integrity_summary['probe_b_mean_min_d2_same']:.2f} "
        f"(opp_closer={integrity_summary['probe_b_mean_opp_closer_rate']*100:.1f}%)"
    )
    print("\n=== DIVERGENCE (H+ minus H-) on delta_A_single [95% CI] ===")
    for ptype in phase2_probes:
        print(f"Probe: {ptype}")
        for m_name in model_names:
            d = summary_table[m_name][ptype]["H_plus_minus_H_minus"]["delta_A_single"]
            print(
                f"  {m_name:18s}: {d['mean']:+.4f} [{d['ci95_lo']:+.4f}, {d['ci95_hi']:+.4f}] "
                f"(pos={d['n_pos']}/{d['n']})"
            )
    print("\n=== ECRP ABA SWAP & RECOVER (delta_A_single) ===")
    for ptype in phase3_probes:
        hp = summary_table["ECRP"][ptype]["H_plus"]["delta_A_single"]["mean"]
        hm = summary_table["ECRP"][ptype]["H_minus"]["delta_A_single"]["mean"]
        sh = summary_table["ECRP"][ptype]["H_shuf"]["delta_A_single"]["mean"]
        sw = summary_table["ECRP"][ptype]["Swap"]["delta_A_single"]["mean"]
        rc = summary_table["ECRP"][ptype]["Recover"]["delta_A_single"]["mean"]
        print(f"  {ptype:15s}: H+={hp:+.4f} | H-={hm:+.4f} | H_shuf={sh:+.4f} | Swap={sw:+.4f} | Recover={rc:+.4f}")
    print("\n=== PREREGISTERED CRITERIA ===")
    for k, v in final_summary["preregistered_criteria"].items():
        if v["status"] == "INCOMPLETE":
            sub = "PASS" if v["single_object_subcheck_pass"] else "FAIL"
            print(f"  {k}: INCOMPLETE (single-object subcheck={sub}, dual-object=EXCLUDED_BY_REVIEW)")
        else:
            print(f"  {k}: {v['status']}")
    print("\n=== PLASTIC ZERO-FEEDBACK DECAY (ECRP H+ on Probe A) ===")
    for k, v in plastic_summary.items():
        print(
            f"  {k}: delta_A={v['delta_A']['mean']:+.4f} [{v['delta_A']['ci95_lo']:+.4f}, {v['delta_A']['ci95_hi']:+.4f}] | "
            f"delta_V={v['delta_V']['mean']:+.4f}"
        )


if __name__ == "__main__":
    main()
