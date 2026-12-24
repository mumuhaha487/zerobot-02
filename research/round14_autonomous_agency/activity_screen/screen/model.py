"""Small E/I local-plastic pathway screen for exp04_activity_screen.

Standalone CPU module; it does not import or modify exp03 or any formal project.
All stimuli are nonsemantic random unit vectors.  No model, 9B, or external
service is called.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def rng_from_seed(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(int(seed)))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))


def unit_patterns(seed: int, count: int, dim: int) -> np.ndarray:
    rng = rng_from_seed(seed)
    x = rng.normal(0.0, 1.0, size=(int(count), int(dim)))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 1e-15):
        raise ValueError("degenerate random stimulus")
    return np.asarray(x / norms, dtype=np.float64)


def neuron_groups(cfg: dict[str, Any]) -> np.ndarray:
    net = cfg["network"]
    n_exc, n_inh, n_groups = int(net["n_exc"]), int(net["n_inh"]), int(net["n_groups"])
    e_per = n_exc // n_groups
    i_per = n_inh // n_groups
    if e_per * n_groups != n_exc or i_per * n_groups != n_inh:
        raise ValueError("n_exc and n_inh must divide evenly into n_groups")
    groups = np.empty(n_exc + n_inh, dtype=np.int64)
    for i in range(n_exc):
        groups[i] = i // e_per
    for i in range(n_exc, n_exc + n_inh):
        groups[i] = (i - n_exc) // i_per
    return groups


def build_initial_params(cfg: dict[str, Any], network_seed: int) -> dict[str, Any]:
    net = cfg["network"]
    n = int(net["n_exc"]) + int(net["n_inh"])
    n_exc = int(net["n_exc"])
    n_groups = int(net["n_groups"])
    dim = int(net["n_input_features"])
    rng = rng_from_seed(network_seed)
    groups = neuron_groups(cfg)
    is_inh = np.zeros(n, dtype=bool)
    is_inh[n_exc:] = True
    mask = np.zeros((n, n), dtype=bool)
    weight_base = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        for i in range(n):
            if i == j:
                continue
            gj, gi = int(groups[j]), int(groups[i])
            dist = min((gi - gj) % n_groups, (gj - gi) % n_groups)
            if dist == 0:
                mask[i, j] = True
                base = float(net["same_group_inh_weight"] if is_inh[j] else net["same_group_exc_weight"])
            elif dist == 1:
                p = float(net["adjacent_connect_prob_inh"] if is_inh[j] else net["adjacent_connect_prob_exc"])
                if rng.random() < p:
                    mask[i, j] = True
                    base = float(net["adjacent_group_inh_weight"] if is_inh[j] else net["adjacent_group_exc_weight"])
                else:
                    continue
            else:
                continue
            sign = -1.0 if is_inh[j] else 1.0
            weight_base[i, j] = sign * base
    jitter = rng.uniform(float(net["weight_jitter_low"]), float(net["weight_jitter_high"]), size=(n, n))
    w_rec = np.where(mask, weight_base * jitter, 0.0)
    np.fill_diagonal(w_rec, 0.0)
    w_rec[:, :n_exc] = np.clip(w_rec[:, :n_exc], 0.0, float(net["w_max"]))
    w_rec[:, n_exc:] = np.clip(w_rec[:, n_exc:], -float(net["w_max"]), 0.0)
    input_weights = rng.normal(
        0.0, float(net["input_weight_scale"]) / math.sqrt(dim), size=(n, dim)
    ).astype(np.float64)
    return {
        "n": n,
        "n_exc": n_exc,
        "n_inh": int(net["n_inh"]),
        "groups": groups,
        "mask": mask,
        "w_rec_init": w_rec,
        "input_weights": input_weights,
        "network_seed": int(network_seed),
    }


class EILIFNetwork:
    """LIF E/I network with local trace STDP; sign determined by presynaptic column."""

    def __init__(self, cfg: dict[str, Any], init: dict[str, Any], *, use_recurrence: bool, plastic: bool) -> None:
        net = cfg["network"]
        self.cfg = cfg
        self.n = int(init["n"])
        self.n_exc = int(init["n_exc"])
        self.n_inh = int(init["n_inh"])
        self.mask = np.asarray(init["mask"], dtype=bool).copy()
        self.w_rec = np.asarray(init["w_rec_init"], dtype=np.float64).copy()
        self.input_weights = np.asarray(init["input_weights"], dtype=np.float64).copy()
        self.use_recurrence = bool(use_recurrence)
        self.plastic = bool(plastic)
        self.v = np.zeros(self.n, dtype=np.float64)
        self.ref = np.zeros(self.n, dtype=np.int64)
        self.last_spikes = np.zeros(self.n, dtype=bool)
        self.pre_trace = np.zeros(self.n, dtype=np.float64)
        self.post_trace = np.zeros(self.n, dtype=np.float64)

    def copy_state(self) -> "EILIFNetwork":
        other = object.__new__(EILIFNetwork)
        other.cfg = self.cfg
        other.n = self.n
        other.n_exc = self.n_exc
        other.n_inh = self.n_inh
        other.mask = self.mask.copy()
        other.w_rec = self.w_rec.copy()
        other.input_weights = self.input_weights.copy()
        other.use_recurrence = self.use_recurrence
        other.plastic = self.plastic
        other.v = self.v.copy()
        other.ref = self.ref.copy()
        other.last_spikes = self.last_spikes.copy()
        other.pre_trace = self.pre_trace.copy()
        other.post_trace = self.post_trace.copy()
        return other

    def _clip(self, w: np.ndarray) -> np.ndarray:
        out = np.asarray(w, dtype=np.float64).copy()
        wmax = float(self.cfg["network"]["w_max"])
        out[~self.mask] = 0.0
        out[:, : self.n_exc] = np.clip(out[:, : self.n_exc], 0.0, wmax)
        out[:, self.n_exc:] = np.clip(out[:, self.n_exc:], -wmax, 0.0)
        np.fill_diagonal(out, 0.0)
        return out

    def step(self, *, u: np.ndarray | None = None, noise: np.ndarray | None = None) -> tuple[np.ndarray, int]:
        net = self.cfg["network"]
        current = np.zeros(self.n, dtype=np.float64)
        if self.use_recurrence:
            current += self.w_rec @ self.last_spikes.astype(np.float64)
        if u is not None:
            uv = np.asarray(u, dtype=np.float64).reshape(-1)
            if uv.size != int(net["n_input_features"]):
                raise ValueError("input dimension mismatch")
            current += float(net["input_gain"]) * (self.input_weights @ uv)
        if noise is not None:
            nv = np.asarray(noise, dtype=np.float64).reshape(-1)
            if nv.size != self.n:
                raise ValueError("noise dimension mismatch")
            current += nv
        decay = float(net["membrane_decay"])
        active = self.ref <= 0
        v_candidate = float(net["v_rest"]) + decay * (self.v - float(net["v_rest"])) + current
        spikes = active & (v_candidate >= float(net["v_th"]))
        new_v = self.v.copy()
        new_ref = np.maximum(0, self.ref - 1)
        new_v[~active] = float(net["v_reset"])
        non_spiking_active = active & ~spikes
        new_v[non_spiking_active] = v_candidate[non_spiking_active]
        new_v[spikes] = float(net["v_reset"])
        new_ref[spikes] = int(net["refractory_steps"])
        if self.plastic and np.any(spikes):
            s = spikes.astype(np.float64)
            dw = float(net["a_plus"]) * np.outer(s, self.pre_trace) - float(net["a_minus"]) * np.outer(self.post_trace, s)
            self.w_rec = self._clip(self.w_rec + dw)
        tdecay = float(net["trace_decay"])
        self.pre_trace = tdecay * self.pre_trace + spikes.astype(np.float64)
        self.post_trace = tdecay * self.post_trace + spikes.astype(np.float64)
        self.v = new_v
        self.ref = new_ref
        self.last_spikes = spikes
        return spikes.copy(), int(spikes.sum())


class LinearDecay:
    """Non-spiking leaky integrator control: a_{t+1}=decay*a_t + input_current."""

    def __init__(self, cfg: dict[str, Any], init: dict[str, Any]) -> None:
        self.cfg = cfg
        self.n = int(init["n"])
        self.input_weights = np.asarray(init["input_weights"], dtype=np.float64).copy()
        self.state = np.zeros(self.n, dtype=np.float64)

    def copy_state(self) -> "LinearDecay":
        other = object.__new__(LinearDecay)
        other.cfg = self.cfg
        other.n = self.n
        other.input_weights = self.input_weights.copy()
        other.state = self.state.copy()
        return other

    def step(self, *, u: np.ndarray | None = None, noise: np.ndarray | None = None) -> tuple[np.ndarray, int]:
        net = self.cfg["network"]
        current = np.zeros(self.n, dtype=np.float64)
        if u is not None:
            current += float(net["input_gain"]) * (self.input_weights @ np.asarray(u, dtype=np.float64).reshape(-1))
        if noise is not None:
            current += np.asarray(noise, dtype=np.float64).reshape(-1)
        self.state = float(net["membrane_decay"]) * self.state + current
        return self.state.copy(), 0


def bitstring(spikes: np.ndarray) -> str:
    return "".join("1" if bool(x) else "0" for x in spikes)


def make_mechanism(cfg: dict[str, Any], init: dict[str, Any], mechanism: str):
    if mechanism == "plastic_ei":
        return EILIFNetwork(cfg, init, use_recurrence=True, plastic=True)
    if mechanism == "fixed_ei":
        return EILIFNetwork(cfg, init, use_recurrence=True, plastic=False)
    if mechanism == "no_recurrence":
        return EILIFNetwork(cfg, init, use_recurrence=False, plastic=False)
    if mechanism == "linear_decay":
        return LinearDecay(cfg, init)
    raise ValueError(f"unknown mechanism: {mechanism}")


def _run_phase_steps(
    model: Any,
    cfg: dict[str, Any],
    *,
    phase: str,
    n_steps: int,
    phase_offset: int,
    u: np.ndarray | None,
    noise_seq: np.ndarray | None,
    linear_rows: list[np.ndarray] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    is_linear = isinstance(model, LinearDecay)
    for k in range(int(n_steps)):
        noise = None if noise_seq is None else noise_seq[k]
        spikes, count = model.step(u=u, noise=noise)
        step_global = int(phase_offset + k)
        if is_linear:
            state = spikes  # LinearDecay returns state vector
            if linear_rows is not None:
                linear_rows.append(np.asarray(state, dtype=np.float64).copy())
            rows.append({
                "global_step": step_global,
                "phase": phase,
                "phase_step": int(k),
                "spike_bits": None,
                "spike_count": None,
                "state_l2": round(float(np.linalg.norm(state)), 8),
                "state_sum": round(float(np.sum(state)), 8),
            })
        else:
            spk = spikes
            rows.append({
                "global_step": step_global,
                "phase": phase,
                "phase_step": int(k),
                "spike_bits": bitstring(spk),
                "spike_count": int(count),
                "v_mean": round(float(np.mean(model.v)), 8),
            })
    return rows


def run_trial(
    cfg: dict[str, Any],
    init: dict[str, Any],
    *,
    mechanism: str,
    stimulus_name: str,
    scene_vec: np.ndarray,
    early_vec: np.ndarray,
    interference_vec: np.ndarray,
    noise_seq: np.ndarray,
    noise_seed: int,
    seed_index: int,
) -> dict[str, Any]:
    timing = cfg["timing"]
    model = make_mechanism(cfg, init, mechanism)
    is_linear = isinstance(model, LinearDecay)
    linear_all: list[np.ndarray] | None = [] if is_linear else None
    offset = 0

    scene_rows = _run_phase_steps(
        model, cfg, phase="scene", n_steps=int(timing["scene_steps"]), phase_offset=offset,
        u=scene_vec, noise_seq=None, linear_rows=linear_all,
    )
    offset += int(timing["scene_steps"])
    early_rows = _run_phase_steps(
        model, cfg, phase="early", n_steps=int(timing["early_steps"]), phase_offset=offset,
        u=early_vec, noise_seq=None, linear_rows=linear_all,
    )
    offset += int(timing["early_steps"])
    intf_rows = _run_phase_steps(
        model, cfg, phase="interference", n_steps=int(timing["interference_steps"]), phase_offset=offset,
        u=interference_vec, noise_seq=None, linear_rows=linear_all,
    )
    offset += int(timing["interference_steps"])
    post_interference_bits = None if is_linear else intf_rows[-1]["spike_bits"]
    post_interference_state = model.copy_state()

    quiet_steps = int(timing["quiet_steps"])
    quiet_zero_rows = _run_phase_steps(
        post_interference_state, cfg, phase="quiet_zero", n_steps=quiet_steps, phase_offset=offset,
        u=None, noise_seq=None, linear_rows=linear_all,
    )
    offset += quiet_steps
    quiet_noise_model = model.copy_state()
    noise_cut = np.asarray(noise_seq, dtype=np.float64)[:quiet_steps]
    quiet_noise_rows = _run_phase_steps(
        quiet_noise_model, cfg, phase="quiet_noise", n_steps=quiet_steps, phase_offset=offset,
        u=None, noise_seq=noise_cut, linear_rows=linear_all,
    )
    trial_id = f"s{seed_index:02d}_{mechanism}_{stimulus_name}"
    rec = {
        "trial_id": trial_id,
        "seed_index": int(seed_index),
        "network_seed": int(init["network_seed"]),
        "mechanism": mechanism,
        "stimulus": stimulus_name,
        "is_linear": bool(is_linear),
        "quiet_noise_seed": int(noise_seed),
        "post_interference_spike_bits": post_interference_bits,
        "phases": {
            "scene": scene_rows,
            "early": early_rows,
            "interference": intf_rows,
            "quiet_zero": quiet_zero_rows,
            "quiet_noise": quiet_noise_rows,
        },
    }
    return {"record": rec, "linear_rows": linear_all}


def load_stimuli(cfg: dict[str, Any]) -> dict[str, Any]:
    dim = int(cfg["network"]["n_input_features"])
    seeds = cfg["seeds"]
    early = unit_patterns(int(seeds["stimulus"]), len(cfg["stimuli"]), dim)
    scene = unit_patterns(int(seeds["scene"]), 1, dim)[0]
    interference = unit_patterns(int(seeds["interference"]), 1, dim)[0]
    stim_map = {name: early[i] for i, name in enumerate(cfg["stimuli"])}
    all_vecs = [scene, interference, *early]
    norms = [float(np.linalg.norm(v)) for v in all_vecs]
    cosines: dict[str, float] = {}
    names = ["scene", "interference", *cfg["stimuli"]]
    for i in range(len(all_vecs)):
        for j in range(i + 1, len(all_vecs)):
            cosines[f"{names[i]}:{names[j]}"] = round(float(np.dot(all_vecs[i], all_vecs[j])), 8)
    if not all(abs(n - 1.0) < 1e-10 for n in norms):
        raise ValueError("all stimulus vectors must have unit L2 norm")
    return {
        "scene": scene,
        "interference": interference,
        "stimuli": stim_map,
        "norms": {name: round(n, 12) for name, n in zip(names, norms)},
        "pairwise_cosines": cosines,
    }
