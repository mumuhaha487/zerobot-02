"""Fixed, content-agnostic shared maps for the minimal reentry interface.

Nothing here reads text, topics, goals, labels, or outcomes.  Every matrix is
generated once from a frozen seed and reused across phases, arms, and silence
modes.  The only neural/content state entering the branch is:
  - x: the real hidden vector at the modulation layer;
  - snn_trace: the current SNN spike/readout trace vector.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .protocol import BranchConfig, ProtocolError, SNNConfig, SeedConfig, sha256_bytes, sha256_json


def _rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(int(seed)))


def orthonormal_columns(dim: int, rank: int, rng: np.random.Generator) -> np.ndarray:
    if dim < rank:
        raise ProtocolError(f"cannot draw {rank} orthonormal columns in dimension {dim}")
    g = rng.standard_normal((dim, rank))
    q, r = np.linalg.qr(g, mode="reduced")
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return np.asarray(q * signs, dtype=np.float64)


def orthonormal_columns_outside(dim: int, rank: int, forbidden: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw an orthonormal U_out control basis orthogonal to `forbidden`."""
    if dim < 2 * rank:
        raise ProtocolError("hidden dim must be >= 2*rank to build an orthogonal control U_out")
    g = rng.standard_normal((dim, rank))
    g = g - forbidden @ (forbidden.T @ g)
    # Second projection for numerical stability.
    g = g - forbidden @ (forbidden.T @ g)
    q, r = np.linalg.qr(g, mode="reduced")
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs
    if np.linalg.norm(forbidden.T @ q) > 1e-8:
        raise ProtocolError("control U_out failed orthogonality check")
    return np.asarray(q, dtype=np.float64)


def make_input_projector(hidden_dim: int, n_features: int, seed: int) -> np.ndarray:
    if n_features > hidden_dim:
        raise ProtocolError("n_input_features cannot exceed hidden_dim")
    q = orthonormal_columns(hidden_dim, n_features, _rng(seed))
    return np.ascontiguousarray(q.T, dtype=np.float64)  # [n_features, hidden_dim]


def make_readout_map(rank: int, n_neurons: int, seed: int) -> np.ndarray:
    rng = _rng(seed)
    p = rng.standard_normal((rank, n_neurons)) / math.sqrt(max(1, n_neurons))
    return np.ascontiguousarray(p, dtype=np.float64)


@dataclass(frozen=True)
class SharedMaps:
    hidden_dim: int
    n_input_features: int
    n_neurons: int
    bn_input: np.ndarray        # [n_features, hidden_dim], orthonormal rows
    u_in: np.ndarray            # [hidden_dim, rank], orthonormal columns
    u_out: np.ndarray           # [hidden_dim, rank], orthonormal columns
    u_out_sham: np.ndarray      # [hidden_dim, rank], orthonormal columns orthogonal to u_out
    p_readout: np.ndarray       # [rank, n_neurons]
    digest: dict[str, str]

    def meta(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "n_input_features": self.n_input_features,
            "n_neurons": self.n_neurons,
            "matrix_sha256": dict(self.digest),
        }


def build_shared_maps(
    *,
    hidden_dim: int,
    seeds: SeedConfig,
    snn: SNNConfig,
    branch: BranchConfig,
) -> SharedMaps:
    bn_input = make_input_projector(hidden_dim, snn.n_input_features, seeds.input_projection)
    u_in = orthonormal_columns(hidden_dim, branch.rank, _rng(seeds.branch_u))
    u_out = orthonormal_columns(hidden_dim, branch.rank, _rng(seeds.branch_u_out))
    u_out_sham = orthonormal_columns_outside(hidden_dim, branch.rank, u_out, _rng(seeds.branch_sham))
    p_readout = make_readout_map(branch.rank, snn.n_neurons, seeds.branch_readout)
    digest = {
        "bn_input": sha256_bytes(bn_input.tobytes()),
        "u_in": sha256_bytes(u_in.tobytes()),
        "u_out": sha256_bytes(u_out.tobytes()),
        "u_out_sham": sha256_bytes(u_out_sham.tobytes()),
        "p_readout": sha256_bytes(p_readout.tobytes()),
    }
    return SharedMaps(
        hidden_dim=int(hidden_dim),
        n_input_features=int(snn.n_input_features),
        n_neurons=int(snn.n_neurons),
        bn_input=bn_input,
        u_in=u_in,
        u_out=u_out,
        u_out_sham=u_out_sham,
        p_readout=p_readout,
        digest=digest,
    )


def project_hidden(hidden: np.ndarray, maps: SharedMaps) -> np.ndarray:
    """Scale-invariant fixed linear projection of a real layer state."""
    x = np.asarray(hidden, dtype=np.float64).reshape(-1)
    if x.size != maps.hidden_dim or not np.all(np.isfinite(x)):
        raise ProtocolError("hidden state shape/value does not match shared maps")
    rms = float(np.sqrt(np.mean(x * x)))
    x_hat = x / (rms + 1e-8)
    return maps.bn_input @ x_hat


def branch_bound(gamma: float, rank: int) -> float:
    return float(gamma) * math.sqrt(int(rank))


def compute_branch_delta(
    x: np.ndarray,
    snn_trace: np.ndarray,
    maps: SharedMaps,
    branch: BranchConfig,
    *,
    sham: bool = False,
) -> np.ndarray:
    """Bounded, input-dependent, low-rank extra mapping on activations.

    delta = gamma * U_out @ ( tanh(P @ trace) * tanh(U_in^T x_hat) )
    with x_hat RMS-normalized and each factor in tanh bounded to [-1, 1].
    Therefore ||delta||_2 <= gamma * sqrt(rank).  gamma=0 returns exact zero.
    """
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    tv = np.asarray(snn_trace, dtype=np.float64).reshape(-1)
    if xv.size != maps.hidden_dim:
        raise ProtocolError("branch hidden vector dimension mismatch")
    if tv.size != maps.n_neurons:
        raise ProtocolError("branch SNN trace dimension mismatch")
    if branch.gamma <= 0.0:
        return np.zeros_like(xv)
    rms = float(np.sqrt(np.mean(xv * xv)))
    x_hat = xv / (rms + 1e-8)
    z = np.tanh(maps.u_in.T @ x_hat)
    m = np.tanh((maps.p_readout @ tv) * float(branch.readout_scale))
    u_out = maps.u_out_sham if sham else maps.u_out
    return float(branch.gamma) * (u_out @ (m * z))


def branch_metadata(proto: Protocol) -> dict[str, Any]:
    return {
        "interface": "activation_forward_hook_extra_effective_mapping",
        "weight_param_modified": False,
        "formula": "delta = gamma * U_out @ (tanh(P @ snn_trace) * tanh(U_in^T * rms_norm(x)))",
        "application_position": "last_token_position_at_modulation_layer_output",
        "theoretical_l2_bound": branch_bound(proto.branch.gamma, proto.branch.rank),
        "gamma": proto.branch.gamma,
        "rank": proto.branch.rank,
        "note": "No orthogonality on BOS or semantic alignment is assumed.",
        "protocol_sha256": sha256_json(proto.to_dict()),
    }
