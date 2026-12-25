"""Bounded, temporary activation-level branch (extra effective mapping).

This is NOT a weight edit.  It registers a forward hook on one decoder layer,
adds a bounded input-dependent low-rank delta to the last token position, and
removes the hook in `finally`.  gamma=0, mode="off", or hook removal restores
the exact original activation path.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np

from .mapping import SharedMaps, branch_bound, branch_metadata, compute_branch_delta
from .protocol import BranchConfig, ProtocolError


@dataclass(frozen=True)
class ModulationSpec:
    mode: str                 # "normal" | "sham" | "off"
    snn_trace: np.ndarray     # snapshot at the internal event step
    maps: SharedMaps
    branch: BranchConfig

    @property
    def active(self) -> bool:
        return self.mode in ("normal", "sham") and self.branch.gamma > 0.0

    @property
    def sham(self) -> bool:
        return self.mode == "sham"


class TorchActivationBranch:
    """Single-layer forward hook implementing the bounded extra mapping.

    Torch is imported lazily so pure interface tests can run without it.
    """

    def __init__(self, layer_module: Any, spec: ModulationSpec, layer_index: int) -> None:
        self.layer_module = layer_module
        self.spec = spec
        self.layer_index = int(layer_index)
        self._handle: Any = None
        self.hook_calls = 0
        self.max_observed_delta_norm = 0.0
        self.max_effective_delta_norm = 0.0
        self.effective_changed_calls = 0
        self.effective_changed_values_total = 0
        self.theoretical_zero_calls = 0
        self.nonzero_but_rounded_to_zero_calls = 0
        self.first_call: dict[str, Any] | None = None

    def _hook(self, _module: Any, _inputs: Any, output: Any) -> Any:
        import torch

        if isinstance(output, tuple):
            hs, rest = output[0], output[1:]
        else:
            hs, rest = output, None
        if not torch.is_tensor(hs) or hs.ndim != 3:
            raise ProtocolError("modulation layer must return a [batch, seq, hidden] tensor")
        if hs.shape[0] != 1:
            raise ProtocolError("reentry modulation expects batch size 1")
        x = hs[0, -1, :].detach().to(dtype=torch.float32, device="cpu").numpy().astype(np.float64)
        delta = compute_branch_delta(
            x, self.spec.snn_trace, self.spec.maps, self.spec.branch, sham=self.spec.sham
        )
        delta_norm = float(np.linalg.norm(delta))
        bound = branch_bound(self.spec.branch.gamma, self.spec.branch.rank)
        if delta_norm > bound + 1e-7:
            raise ProtocolError(f"branch bound violated: {delta_norm} > {bound}")

        before_last = hs[0, -1, :]
        delta_t = torch.as_tensor(delta, dtype=hs.dtype, device=hs.device).view(1, 1, -1)
        new_hs = hs.clone()
        new_hs[0, -1, :] = new_hs[0, -1, :] + delta_t[0, 0, :]
        after_last = new_hs[0, -1, :]

        # Measure the actual post-add change in the original dtype: a nonzero
        # pre-add delta can vanish when cast to fp16/bf16 or rounded away when
        # added to a larger activation.
        effective_diff = after_last - before_last
        changed_mask = after_last != before_last
        changed_values = int(changed_mask.sum().item())
        effective_changed = bool(changed_values > 0)
        effective_norm = float(
            torch.linalg.norm(effective_diff.detach().to(dtype=torch.float64, device="cpu")).item()
        )
        first_call = self.hook_calls == 0
        if first_call:
            self.first_call = {
                "pre_add_delta_norm": float(delta_norm),
                "effective_delta_norm": float(effective_norm),
                "effective_changed": effective_changed,
                "changed_values": int(changed_values),
                "dtype": str(hs.dtype),
            }
        self.hook_calls += 1
        self.max_observed_delta_norm = max(self.max_observed_delta_norm, float(delta_norm))
        self.max_effective_delta_norm = max(self.max_effective_delta_norm, float(effective_norm))
        self.effective_changed_values_total += changed_values
        if delta_norm == 0.0:
            self.theoretical_zero_calls += 1
        elif not effective_changed:
            self.nonzero_but_rounded_to_zero_calls += 1
        if effective_changed:
            self.effective_changed_calls += 1

        if rest is None:
            return new_hs
        return (new_hs,) + rest

    def attach(self) -> "TorchActivationBranch":
        if self._handle is not None:
            raise ProtocolError("branch hook already attached")
        if self.spec.mode == "off" or self.spec.branch.gamma <= 0.0:
            return self
        self._handle = self.layer_module.register_forward_hook(self._hook)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "TorchActivationBranch":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()

    def stats(self) -> dict[str, Any]:
        if self.spec.mode == "off" or self.spec.branch.gamma <= 0.0:
            status, reason = "off", "mode_off_or_gamma_zero"
        elif self.hook_calls == 0:
            status, reason = "not_executed", "hook_not_called"
        elif self.effective_changed_calls > 0:
            status, reason = "effective_change", "post_add_diff_nonzero"
        elif self.theoretical_zero_calls == self.hook_calls:
            status, reason = "theoretical_zero", "pre_add_delta_zero"
        else:
            status, reason = "nonzero_but_rounded_to_zero", "pre_add_nonzero_effective_diff_zero"
        measured = status not in ("off", "not_executed")
        return {
            "layer_index": self.layer_index,
            "mode": self.spec.mode,
            "sham": self.spec.sham,
            "hook_calls": self.hook_calls,
            "max_observed_delta_norm": float(self.max_observed_delta_norm),
            "max_effective_delta_norm": float(self.max_effective_delta_norm) if measured else None,
            "effective_changed_calls": self.effective_changed_calls if measured else None,
            "effective_changed_values_total": self.effective_changed_values_total if measured else None,
            "theoretical_zero_calls": self.theoretical_zero_calls if measured else None,
            "nonzero_but_rounded_to_zero_calls": self.nonzero_but_rounded_to_zero_calls if measured else None,
            "first_call": dict(self.first_call) if (measured and self.first_call is not None) else None,
            "intervention_status": status,
            "intervention_reason": reason,
            "measurement_available": measured,
            "theoretical_l2_bound": branch_bound(self.spec.branch.gamma, self.spec.branch.rank),
        }


def modulation_meta(
    spec: ModulationSpec,
    *,
    protocol: Any,
    layer_index: int,
    active: bool,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta = branch_metadata(protocol)
    stats = dict(stats or {})
    if "intervention_status" not in stats:
        if not active:
            stats.update({
                "intervention_status": "off",
                "intervention_reason": "branch_not_active",
                "measurement_available": False,
                "hook_calls": int(stats.get("hook_calls", 0)),
                "effective_changed_calls": None,
                "effective_changed_values_total": None,
                "theoretical_zero_calls": None,
                "nonzero_but_rounded_to_zero_calls": None,
                "first_call": None,
                "max_effective_delta_norm": None,
            })
        else:
            # A fixture or a failed backend may not report hook measurements.
            # Keep that as explicitly unmeasured rather than implying zero effect.
            stats.update({
                "intervention_status": "unmeasured",
                "intervention_reason": "backend_did_not_report_hook_measurement",
                "measurement_available": False,
                "hook_calls": int(stats.get("hook_calls", 0)),
                "effective_changed_calls": None,
                "effective_changed_values_total": None,
                "theoretical_zero_calls": None,
                "nonzero_but_rounded_to_zero_calls": None,
                "first_call": None,
                "max_effective_delta_norm": None,
            })
    meta.update(
        {
            "active": bool(active),
            "mode": spec.mode if active else "off",
            "layer_index": int(layer_index),
            "u_in_sha256": spec.maps.digest["u_in"],
            "u_out_sha256": spec.maps.digest["u_out_sham"] if (active and spec.sham) else spec.maps.digest["u_out"],
            "snn_trace_sha256": hashlib.sha256(
                np.ascontiguousarray(spec.snn_trace, dtype=np.float64).tobytes()
            ).hexdigest(),
            "stats": stats,
        }
    )
    return meta
