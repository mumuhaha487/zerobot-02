"""Frozen protocol loading and shared validation for exp03_reentry.

This module contains no model fallback and no scoring.  The active numeric
protocol is config/frozen_protocol_v2.json; the v1 config remains archived and
loadable for reference, with identical numeric values plus revised v2
identifiability semantics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "config" / "frozen_protocol_v2.json"

PROTOCOL_ID_V1 = "ZeroBot02_SelfGeneratedReentry_Minimal_v1"
PROTOCOL_ID_V2 = "ZeroBot02_SelfGeneratedReentry_Minimal_v2"
RUNTIME_VERSION = "reentry-interface-v2"
ARMS_V1 = ("normal", "cut_reentry", "call_no_branch", "matched_random_branch")
ARMS_V2 = (
    "normal",
    "cut_first_feedback",
    "scrambled_first_feedback",
    "call_no_branch",
    "matched_random_branch",
)
ARMS = ARMS_V2
SILENCE_MODES = ("silent_exact", "background_noise")
PHASES = ("first_generation", "unrelated", "silence", "reentry")
OUTPUT_STATUSES = (
    "called_nonempty",
    "called_direct_end",
    "called_empty_text",
    "failed",
)


class ProtocolError(RuntimeError):
    """The frozen protocol or an input contract was violated."""


class FormalAssetError(RuntimeError):
    """Explicit formal assets are absent or incomplete. Never falls back."""


class MissingDependencyError(RuntimeError):
    """A dependency needed by the real-model entry is not installed."""


class EmptyStartInputError(ProtocolError):
    """An explicit starting text encoded to zero tokens; nothing is inserted."""


class BOSUnavailableError(RuntimeError):
    """The tokenizer did not confirm a usable BOS token id; no substitution."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(raw)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ModelConfig:
    expected_base: str
    expected_adapter_name: str
    expected_adapter_slot: str
    load_4bit_nf4: bool
    bnb_4bit_use_double_quant: bool
    bnb_compute_dtype: str
    device: str
    trust_remote_code: bool
    capture_layer_index: int
    modulation_layer_index: int


@dataclass(frozen=True)
class GenerationConfig:
    first_max_new_tokens: int
    unrelated_max_new_tokens: int
    reentry_max_new_tokens: int
    temperature: float
    top_p: float
    repetition_penalty: float
    stop_token_ids: tuple[int, ...]


@dataclass(frozen=True)
class SeedConfig:
    first_decode: int
    unrelated_decode_base: int
    later_decode: int
    snn_init: int
    snn_noise: int
    input_projection: int
    branch_u: int
    branch_u_out: int
    branch_readout: int
    branch_sham: int
    first_feedback_scramble: int = 0


@dataclass(frozen=True)
class SNNConfig:
    n_exc: int
    n_inh: int
    n_input_features: int
    input_gain: float
    v_rest: float
    v_reset: float
    v_th: float
    membrane_decay: float
    refractory_steps: int
    input_weight_scale: float
    w_init_scale: float
    w_max: float
    a_plus: float
    a_minus: float
    trace_decay: float
    r_trace_decay: float
    event_min_spikes: int
    max_silence_steps: int
    noise_sigma: float

    @property
    def n_neurons(self) -> int:
        return self.n_exc + self.n_inh


@dataclass(frozen=True)
class BranchConfig:
    rank: int
    gamma: float
    readout_scale: float


@dataclass(frozen=True)
class Protocol:
    protocol_id: str
    version: str
    status: str
    model: ModelConfig
    generation: GenerationConfig
    seeds: SeedConfig
    snn: SNNConfig
    branch: BranchConfig
    arms: tuple[str, ...]
    silence_modes: tuple[str, ...]
    config_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProtocolError(message)


def _validate(proto: Protocol) -> None:
    _require(proto.protocol_id in (PROTOCOL_ID_V1, PROTOCOL_ID_V2), "unexpected protocol_id")
    expected_arms = ARMS_V2 if proto.protocol_id == PROTOCOL_ID_V2 else ARMS_V1
    _require(proto.model.expected_base == "01-ai/Yi-1.5-9B", "formal base must be Yi-1.5-9B Base")
    _require(proto.model.expected_adapter_name == "v18", "formal adapter must be v18")
    _require(proto.model.expected_adapter_slot == "soul", "formal adapter slot must be soul")
    _require(bool(proto.model.load_4bit_nf4), "formal entry is frozen NF4 only")
    _require(proto.model.capture_layer_index >= 0, "capture layer index must be non-negative")
    _require(proto.model.modulation_layer_index >= 0, "modulation layer index must be non-negative")
    _require(proto.generation.first_max_new_tokens > 0, "first_max_new_tokens must be > 0")
    _require(proto.generation.unrelated_max_new_tokens > 0, "unrelated_max_new_tokens must be > 0")
    _require(proto.generation.reentry_max_new_tokens > 0, "reentry_max_new_tokens must be > 0")
    _require(0.0 <= proto.generation.top_p <= 1.0, "top_p out of range")
    _require(proto.generation.temperature >= 0.0, "temperature must be >= 0")
    _require(proto.generation.repetition_penalty > 0.0, "repetition_penalty must be > 0")
    _require(all(a in expected_arms for a in proto.arms) and len(set(proto.arms)) == len(proto.arms),
             "invalid or duplicate arm")
    _require(all(m in SILENCE_MODES for m in proto.silence_modes), "invalid silence mode")
    _require(proto.snn.n_exc > 0 and proto.snn.n_inh > 0, "SNN must have excitatory and inhibitory neurons")
    _require(proto.snn.n_input_features > 0, "n_input_features must be > 0")
    _require(proto.snn.event_min_spikes >= 1, "event_min_spikes must be >= 1")
    _require(proto.snn.max_silence_steps >= 1, "max_silence_steps must be >= 1")
    _require(proto.snn.noise_sigma >= 0.0, "noise_sigma must be >= 0")
    _require(0.0 < proto.snn.membrane_decay < 1.0, "membrane_decay must be in (0, 1)")
    _require(0.0 < proto.snn.trace_decay < 1.0, "trace_decay must be in (0, 1)")
    _require(0.0 < proto.snn.r_trace_decay < 1.0, "r_trace_decay must be in (0, 1)")
    _require(proto.branch.rank >= 1, "branch rank must be >= 1")
    _require(proto.branch.gamma >= 0.0, "branch gamma must be >= 0")
    # Same base length / wake time must not change phase seeds; all named seeds are distinct.
    if proto.protocol_id == PROTOCOL_ID_V2:
        seed_values = list(vars(proto.seeds).values())
        _require(len(seed_values) == 11 and len(set(seed_values)) == 11,
                 "v2 phase seeds must be 11 distinct fixed values")
        _require(proto.seeds.first_feedback_scramble > 0,
                 "v2 requires a fixed first_feedback_scramble seed")
    else:
        seed_values = list(vars(proto.seeds).values())[:-1]
        _require(len(seed_values) == 10 and len(set(seed_values)) == 10,
                 "v1 phase seeds must be 10 distinct fixed values")
        _require(proto.seeds.first_feedback_scramble == 0,
                 "v1 archived config must not define a v2 scramble seed")


def load_protocol(path: str | Path | None = None) -> Protocol:
    p = Path(path) if path is not None else DEFAULT_PROTOCOL_PATH
    if not p.is_file():
        raise ProtocolError(f"protocol file missing: {p}")
    raw = p.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    proto = Protocol(
        protocol_id=str(data["protocol_id"]),
        version=str(data["version"]),
        status=str(data["status"]),
        model=ModelConfig(**data["model"]),
        generation=GenerationConfig(
            **{**data["generation"], "stop_token_ids": tuple(int(x) for x in data["generation"].get("stop_token_ids", []))}
        ),
        seeds=SeedConfig(**data["seeds"]),
        snn=SNNConfig(**data["snn"]),
        branch=BranchConfig(**data["branch"]),
        arms=tuple(data["arms"]),
        silence_modes=tuple(data["silence_modes"]),
        config_sha256=sha256_bytes(raw),
    )
    _validate(proto)
    return proto


def with_overrides(proto: Protocol, **updates: Any) -> Protocol:
    """Test-only helper: frozen-run code uses load_protocol without numeric overrides."""
    out = proto
    for key, value in updates.items():
        if key not in {"snn", "branch", "generation", "seeds", "arms", "silence_modes"}:
            raise ProtocolError(f"unsupported override: {key}")
        if key in {"snn", "branch", "generation", "seeds"}:
            value = replace(getattr(out, key), **value)
        else:
            value = tuple(value)
        out = replace(out, **{key: value})
    _validate(out)
    return out
