"""Wave17 offline wiring diagnostic: frozen random causal Transformer + original SNN/projection/branch.

Not a language model and not Yi-1.5-9B/v18; no semantics, no tuning, no network/GPU.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
R14 = HERE.parents[1] if HERE.parent.name == "wave17_feedback_transfer" else HERE.parent
# HERE = .../round14_autonomous_agency/wave17_feedback_transfer
R14 = HERE.parent
SNN_ROOT = R14 / "snn_reentry"
for _p in (str(SNN_ROOT), str(R14)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from reentry.branch import ModulationSpec, TorchActivationBranch  # type: ignore
from reentry.mapping import build_shared_maps, compute_branch_delta, project_hidden  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.sampling import make_rng, sample_next_token  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore

RUN_ID = "wave17_feedback_20261225T022057Z"
VOCAB = 128
HIDDEN = 64
N_LAYERS = 2
CAPTURE_LAYER = 1
MOD_LAYER = 1
N_GEN = 12
SCENE_LEN = 8
EVAL_LEN = 8
KS = (4, 16, 48)
FIXED_SILENCE = 8
MAX_SILENCE = 512
MAIN_ARMS = ("normal", "cut_first_feedback", "scrambled_first_feedback", "no_learning", "zero_history")
ALT_ARMS = ("reoffer_old", "reoffer_matched_new")
STOP_ID = 1
BOS_ID = 0


def _digest_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def _sha_tokens(toks: list[int]) -> str:
    return hashlib.sha256(json.dumps(list(map(int, toks))).encode("ascii")).hexdigest()


class ToyCausalLM(nn.Module):
    """Frozen random causal Transformer; real forward computation, no semantic training."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.emb = nn.Embedding(VOCAB, HIDDEN)
        self.pos = nn.Embedding(160, HIDDEN)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=HIDDEN, nhead=4, dim_feedforward=128, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(N_LAYERS)
        ])
        self.norm = nn.LayerNorm(HIDDEN)
        self.head = nn.Linear(HIDDEN, VOCAB, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def forward(self, input_ids: torch.Tensor, capture_layer_index: int = CAPTURE_LAYER) -> tuple[np.ndarray, np.ndarray]:
        b, t = input_ids.shape
        x = self.emb(input_ids) + self.pos(torch.arange(t, dtype=torch.long))[None, :, :]
        mask = torch.triu(torch.full((t, t), float("-inf"), dtype=x.dtype), diagonal=1)
        captured = None
        for idx, layer in enumerate(self.layers):
            x = layer(x, src_mask=mask)
            if idx == capture_layer_index:
                captured = x[0, -1, :].detach().cpu().numpy().astype(np.float64).copy()
        logits = self.head(self.norm(x)[:, -1, :])[0].detach().cpu().numpy().astype(np.float64)
        assert captured is not None
        return logits, captured


def make_neutral_tokens(seed: int, length: int) -> list[int]:
    rng = make_rng(seed)
    return [int(x) for x in rng.integers(2, VOCAB, size=length)]


def forward_tokens(model: ToyCausalLM, tokens: list[int]) -> tuple[np.ndarray, np.ndarray]:
    with torch.inference_mode():
        return model(torch.tensor([tokens], dtype=torch.long))


def generate_first(model: ToyCausalLM, scene: list[int], decode_seed: int, proto) -> dict[str, Any]:
    prefix = list(scene)
    tokens: list[int] = []
    hidden_steps: list[np.ndarray] = []
    top1: list[int] = []
    rng = make_rng(decode_seed)
    finish = "length"
    for step in range(N_GEN):
        logits, hidden = forward_tokens(model, prefix)
        hidden_steps.append(hidden)
        top1.append(int(np.argmax(logits)))
        tok = int(sample_next_token(
            logits, temperature=proto.generation.temperature, top_p=proto.generation.top_p,
            repetition_penalty=proto.generation.repetition_penalty, rng=rng,
            previous_token_ids=tokens,
        ))
        if tok == STOP_ID:
            finish = "stop"
            break
        tokens.append(tok)
        prefix.append(tok)
    status = "called_direct_end" if not tokens else "called_nonempty"
    self_steps = len(hidden_steps) - 1 if tokens else 0
    return {
        "tokens": tokens, "hidden_steps": hidden_steps,
        "hidden_step_digests": [_digest_arr(h) for h in hidden_steps],
        "hidden_step_l2": [float(np.linalg.norm(h)) for h in hidden_steps],
        "top1_logits": top1, "finish_reason": finish, "status": status,
        "output_length_tokens": len(tokens), "self_feedback_steps": self_steps,
        "tokens_sha256_recomputed": _sha_tokens(tokens),
    }


def scramble_matched_norm(u: np.ndarray, step: int, seed: int) -> np.ndarray:
    vec = np.asarray(u, dtype=np.float64).reshape(-1)
    rng = make_rng(int(seed) + int(step))
    g = rng.normal(0.0, 1.0, size=vec.shape)
    gn = float(np.linalg.norm(g)); un = float(np.linalg.norm(vec))
    if gn <= 1e-15 or un <= 1e-15:
        return np.zeros_like(vec)
    return g * (un / gn)


def first_feedback_policy(arm: str) -> str:
    if arm in ("normal", "no_learning"):
        return "real"
    if arm == "scrambled_first_feedback":
        return "scrambled"
    if arm == "zero_history":
        return "zero_all"
    return "cut"  # cut_first_feedback and alt arms start with cut self feedback


def replay_first_snn(proto, maps, hidden_steps: list[np.ndarray], arm: str, ti: int) -> tuple[PlasticSNN, list[int]]:
    snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
    policy = first_feedback_policy(arm)
    spikes: list[int] = []
    for step, h in enumerate(hidden_steps):
        u = project_hidden(h, maps)
        if step == 0:
            u_in = None if policy == "zero_all" else u
        else:
            if policy == "real":
                u_in = u
            elif policy == "scrambled":
                u_in = scramble_matched_norm(u, step, proto.seeds.first_feedback_scramble + ti)
            else:
                u_in = None
        plastic = arm != "no_learning"
        res = snn.step(u=u_in, noise=None, plastic=plastic)
        spikes.append(int(res.spike_count))
    return snn, spikes


def compute_unrelated(model: ToyCausalLM, tokens: list[int]) -> list[np.ndarray]:
    # External fixed token observations: growing causal prefix, no sampling, fresh context.
    h: list[np.ndarray] = []
    for k in range(1, len(tokens) + 1):
        _, hidden = forward_tokens(model, tokens[:k])
        h.append(hidden)
    return h


def replay_unrelated(snn_in: PlasticSNN, proto, maps, unrelated_hiddens: list[np.ndarray],
                     arm: str, ti: int, scene_hidden0: np.ndarray,
                     matched_new_hidden: np.ndarray) -> tuple[PlasticSNN, list[int]]:
    snn = snn_in.copy()
    spikes: list[int] = []
    for idx, hidden in enumerate(unrelated_hiddens):
        u = project_hidden(hidden, maps)
        if arm == "reoffer_old" and idx == 0:
            u = project_hidden(scene_hidden0, maps)
        elif arm == "reoffer_matched_new" and idx == 0:
            u = project_hidden(matched_new_hidden, maps)
        plastic = arm != "no_learning"
        res = snn.step(u=u, noise=None, plastic=plastic)
        spikes.append(int(res.spike_count))
    return snn, spikes


def noise_sequence(proto, ti: int, mode: str) -> np.ndarray | None:
    if mode == "silent_exact":
        return None
    rng = make_rng(proto.seeds.snn_noise + ti)
    return rng.normal(0.0, float(proto.snn.noise_sigma), size=(MAX_SILENCE, proto.snn.n_neurons))


def run_timing(snn_in: PlasticSNN, noise: np.ndarray | None, arm: str, max_steps: int = MAX_SILENCE) -> dict[str, Any]:
    snn = snn_in.copy()
    plastic = arm != "no_learning"
    event_step = None
    spike_counts: list[int] = []
    for step in range(1, max_steps + 1):
        res = snn.step(u=None, noise=None if noise is None else noise[step - 1], plastic=plastic)
        spike_counts.append(int(res.spike_count))
        if res.event:
            event_step = step
            break
    return {
        "steps_run": len(spike_counts),
        "event": event_step is not None,
        "event_step": event_step,
        "total_spikes_to_event_or_end": int(sum(spike_counts)),
        "end_trace_sha256": _digest_arr(snn.r_trace),
        "end_digest": snn.digest(),
    }


def run_fixed_snn(snn_in: PlasticSNN, noise: np.ndarray | None, arm: str, horizon: int, *, plastic_override: bool | None = None) -> PlasticSNN:
    snn = snn_in.copy()
    plastic = (arm != "no_learning") if plastic_override is None else bool(plastic_override)
    for step in range(1, horizon + 1):
        snn.step(u=None, noise=None if noise is None else noise[step - 1], plastic=plastic)
    return snn


def eval_branch(model: ToyCausalLM, proto, maps, eval_tokens: list[int], trace: np.ndarray, mode: str) -> dict[str, Any]:
    ids = torch.tensor([eval_tokens], dtype=torch.long)
    with torch.inference_mode():
        off_logits, off_hidden = model(ids)
        if mode == "off":
            return {"mode": "off", "stats": {"intervention_status": "off", "measurement_available": False},
                    "logits_l2_diff_vs_off": 0.0, "logits_max_abs_diff_vs_off": 0.0,
                    "hidden_l2_diff_vs_off": 0.0, "top1_changed_vs_off": False,
                    "top1_token": int(np.argmax(off_logits))}
        spec = ModulationSpec(mode=mode, snn_trace=np.asarray(trace, dtype=np.float64), maps=maps, branch=proto.branch)
        layer = model.layers[MOD_LAYER]
        branch = TorchActivationBranch(layer, spec, MOD_LAYER)
        with branch:
            logits, hidden = model(ids)
        stats = branch.stats()
        diff_logits = logits - off_logits
        diff_hidden = hidden - off_hidden
        return {
            "mode": mode,
            "stats": stats,
            "pre_add_delta_norm": stats.get("first_call", {}).get("pre_add_delta_norm") if stats.get("first_call") else None,
            "effective_delta_norm": stats.get("first_call", {}).get("effective_delta_norm") if stats.get("first_call") else None,
            "effective_changed": stats.get("first_call", {}).get("effective_changed") if stats.get("first_call") else None,
            "changed_values": stats.get("first_call", {}).get("changed_values") if stats.get("first_call") else None,
            "logits_l2_diff_vs_off": float(np.linalg.norm(diff_logits)),
            "logits_max_abs_diff_vs_off": float(np.max(np.abs(diff_logits))),
            "hidden_l2_diff_vs_off": float(np.linalg.norm(diff_hidden)),
            "top1_changed_vs_off": bool(int(np.argmax(logits)) != int(np.argmax(off_logits))),
            "top1_token": int(np.argmax(logits)),
            "off_top1_token": int(np.argmax(off_logits)),
        }


def first_token_pair(model: ToyCausalLM, proto, maps, scene: list[int], first_token: int) -> dict[str, Any]:
    alt = (int(first_token) + 37) % VOCAB
    if alt in (STOP_ID, int(first_token)):
        alt = (alt + 1) % VOCAB
    logits_a, h_a = forward_tokens(model, scene + [int(first_token)])
    logits_b, h_b = forward_tokens(model, scene + [alt])
    snn_a = PlasticSNN(proto.snn, proto.seeds.snn_init)
    snn_b = PlasticSNN(proto.snn, proto.seeds.snn_init)
    u_a = project_hidden(h_a, maps)
    u_b = project_hidden(h_b, maps)
    ra = snn_a.step(u=u_a, noise=None, plastic=True)
    rb = snn_b.step(u=u_b, noise=None, plastic=True)
    return {
        "token_a": int(first_token), "token_b": int(alt),
        "same_scene_context": True,
        "next_hidden_l2_diff": float(np.linalg.norm(h_a - h_b)),
        "next_hidden_max_abs_diff": float(np.max(np.abs(h_a - h_b))),
        "next_hidden_digests_differ": _digest_arr(h_a) != _digest_arr(h_b),
        "next_logits_l2_diff": float(np.linalg.norm(logits_a - logits_b)),
        "next_logits_max_abs_diff": float(np.max(np.abs(logits_a - logits_b))),
        "next_top1_changed": bool(int(np.argmax(logits_a)) != int(np.argmax(logits_b))),
        "projected_input_l2_diff": float(np.linalg.norm(u_a - u_b)),
        "snn_step_spikes_a": int(ra.spike_count), "snn_step_spikes_b": int(rb.spike_count),
        "snn_v_mem_l2_diff": float(np.linalg.norm(snn_a.v_mem - snn_b.v_mem)),
        "snn_trace_l2_diff": float(np.linalg.norm(snn_a.r_trace - snn_b.r_trace)),
    }


def recompute_consistency(model: ToyCausalLM, proto, scene: list[int], decode_seed: int, rec: dict[str, Any]) -> dict[str, Any]:
    again = generate_first(model, scene, decode_seed, proto)
    baseline_ok = bool(
        again["tokens"] == rec["tokens"]
        and again["hidden_step_digests"] == rec["hidden_step_digests"]
        and again["tokens_sha256_recomputed"] == rec["tokens_sha256_recomputed"]
    )
    tampered_tokens = list(rec["tokens"])
    if tampered_tokens:
        tampered_tokens[0] = (int(tampered_tokens[0]) + 1) % VOCAB
        if tampered_tokens[0] == STOP_ID:
            tampered_tokens[0] = (tampered_tokens[0] + 1) % VOCAB
    # Recompute hidden digests from tampered raw tokens while pretending old digests/summary unchanged.
    prefix = list(scene)
    recomputed_hidden = []
    for tok in tampered_tokens:
        _, h = forward_tokens(model, prefix)
        recomputed_hidden.append(_digest_arr(h))
        prefix.append(int(tok))
    old_hidden = rec["hidden_step_digests"]
    tamper_rejected = bool(
        tampered_tokens != rec["tokens"]
        and (recomputed_hidden != old_hidden[: len(recomputed_hidden)]
             or _sha_tokens(tampered_tokens) != rec["tokens_sha256_recomputed"])
    )
    return {
        "baseline_recompute_ok": baseline_ok,
        "baseline_tokens_match": again["tokens"] == rec["tokens"],
        "baseline_hidden_digests_match": again["hidden_step_digests"] == rec["hidden_step_digests"],
        "tamper_tokens_changed": tampered_tokens != rec["tokens"],
        "tampered_token_with_old_digest_rejected": tamper_rejected,
        "recomputed_hidden_digests_differ_count": sum(
            1 for a, b in zip(recomputed_hidden, old_hidden) if a != b
        ),
    }


class SimpleLeakyMemory:
    """Same input weights/decay/time steps, non-spiking, no W_rec, no STDP, no threshold."""

    def __init__(self, proto) -> None:
        rng = make_rng(proto.seeds.snn_init)
        n = proto.snn.n_neurons
        f = proto.snn.n_input_features
        self.W = rng.normal(0.0, float(proto.snn.input_weight_scale) / math.sqrt(max(1, f)), size=(n, f)).astype(np.float64)
        self.mem = np.zeros(n, dtype=np.float64)
        self.decay = float(proto.snn.r_trace_decay)

    def step(self, u: np.ndarray | None) -> None:
        cur = np.zeros_like(self.mem) if u is None else (self.W @ np.asarray(u, dtype=np.float64).reshape(-1))
        self.mem = self.decay * self.mem + cur


def _make_w_variants(base_w: np.ndarray, partner_w: np.ndarray, cfg) -> dict[str, np.ndarray]:
    # valid sign-preserving fake swap: partner W already valid; permutation keeps column sign groups
    rng = make_rng(424242)
    n_exc = int(cfg.n_exc)
    row_perm = rng.permutation(base_w.shape[0])
    exc_perm = n_exc + 0  # keep groups unchanged; permute rows only and columns within exc/inh groups
    col_perm = np.concatenate([
        int(cfg.n_exc) - 1 - np.arange(int(cfg.n_exc)) if False else np.arange(int(cfg.n_exc)),
        int(cfg.n_exc) + np.arange(int(cfg.n_inh)),
    ])
    # deterministic row permutation only: preserves every column's allowed sign
    perm = base_w[row_perm, :].copy()
    np.fill_diagonal(perm, 0.0)
    # clip via same rules
    perm[:, :int(cfg.n_exc)] = np.clip(perm[:, :int(cfg.n_exc)], 0.0, float(cfg.w_max))
    perm[:, int(cfg.n_exc):] = np.clip(perm[:, int(cfg.n_exc):], -float(cfg.w_max), 0.0)
    return {
        "as_is": base_w.copy(),
        "partner_swap": partner_w.copy(),
        "ablate_zero": np.zeros_like(base_w),
        "fake_row_permuted": perm,
    }


def run_w_swap_case(case_name: str, fast_snn: PlasticSNN, w_variants: dict[str, np.ndarray],
                    noise_by_mode: dict[str, np.ndarray | None], horizon: int = 64) -> dict[str, Any]:
    out: dict[str, Any] = {"case": case_name, "checkpoint_last_spikes": int(fast_snn.last_spikes.sum()),
                           "variants": {}, "timing_by_mode": {}}
    for mode, noise in noise_by_mode.items():
        timing = {}
        for name, w in w_variants.items():
            s = fast_snn.copy()
            s.w_rec = w.copy()
            timing[name] = run_timing(s, noise, "normal", max_steps=MAX_SILENCE)
        steps = [v["event_step"] for v in timing.values()]
        triggered = [x for x in steps if x is not None]
        untriggered = sum(1 for x in steps if x is None)
        same_tick = (len(set(steps)) == 1) if (triggered or untriggered == len(steps)) else False
        true_diff = (len(set(triggered)) > 1) if triggered else False
        # fixed horizon without early stop: keeps W fixed, plastic=False
        fixed_states = {}
        for name, w in w_variants.items():
            s = fast_snn.copy(); s.w_rec = w.copy()
            s2 = run_fixed_snn(s, noise, "normal", horizon, plastic_override=False)
            fixed_states[name] = {"digest": s2.digest(), "trace_l2": float(np.linalg.norm(s2.r_trace)),
                                  "v_mem_l2": float(np.linalg.norm(s2.v_mem)), "trace_sha": _digest_arr(s2.r_trace)}
        out["timing_by_mode"][mode] = {
            "per_variant": {k: {kk: vv[kk] for kk in ("event", "event_step", "steps_run", "total_spikes_to_event_or_end")}
                            for k, vv in timing.items()},
            "untriggered_count": untriggered,
            "same_tick_all": bool(same_tick),
            "true_timing_difference": bool(true_diff),
            "fixed_horizon": fixed_states,
            "fixed_horizon_all_digests_equal": len({v["digest"] for v in fixed_states.values()}) == 1,
            "fixed_horizon_trace_l2_min_max": [min(v["trace_l2"] for v in fixed_states.values()),
                                               max(v["trace_l2"] for v in fixed_states.values())],
        }
    return out


class PersistentResource:
    """No action menu/trigger; experimenter mechanism check only."""

    def __init__(self, credits: int = 1) -> None:
        self.credits = int(credits)
        self.audit_log: list[str] = []

    def observe_token(self) -> int:
        return 4 if self.credits > 0 else 5

    def mechanism_spend(self) -> bool:
        # experimenter-applied mechanism verification only, not model action
        if self.credits > 0:
            self.credits -= 1
            self.audit_log.append("experimenter_mechanism_spend")
            return True
        self.audit_log.append("experimenter_mechanism_spend_noop")
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "diagnostics" / "wave17_feedback.json"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    proto = load_protocol()
    maps = build_shared_maps(hidden_dim=HIDDEN, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    out: dict[str, Any] = {
        "run_id": RUN_ID,
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {
            "kind": "frozen_random_causal_transformer_non_semantic_wiring_diagnostic",
            "not_9b": True, "not_language_model": True, "vocab": VOCAB, "d_model": HIDDEN,
            "n_layers": N_LAYERS, "n_heads": 4, "d_ff": 128, "dtype": "float32",
            "capture_layer_index": CAPTURE_LAYER, "modulation_layer_index": MOD_LAYER,
            "frozen_parameters": True, "source": "wave17/run_wave17.py: ToyCausalLM",
        },
        "protocol": {"protocol_id": proto.protocol_id, "config_sha256": proto.config_sha256,
                     "branch_bound": float(proto.branch.gamma * math.sqrt(proto.branch.rank)),
                     "snn_n": proto.snn.n_neurons, "max_silence_steps": MAX_SILENCE, "noise_sigma": proto.snn.noise_sigma},
        "design": {"trajectories": 4, "N_gen": N_GEN, "scene_len": SCENE_LEN, "eval_len": EVAL_LEN,
                   "interference_lengths": list(KS), "main_arms": list(MAIN_ARMS), "alt_arms": list(ALT_ARMS),
                   "fixed_silence_steps": FIXED_SILENCE, "noise_modes": ["silent_exact", "background_noise"],
                   "main_conditions_denominator": 4 * len(KS) * len(MAIN_ARMS) * 2},
        "trajectories": [],
        "first_token_pairs": [],
        "condition_rows": [],
        "alternative_rows": [],
        "summary": {},
        "w_rec_causal": {},
        "simple_leaky_baseline": [],
        "reoffer_counterexample": {},
        "persistent_resource": {},
    }
    # store first-gen state per trajectory/arm and per-K checkpoint states for W tests
    gen_info: list[dict[str, Any]] = []
    first_states: dict[tuple[int, str], PlasticSNN] = {}
    first_info_by_traj: dict[int, dict[str, Any]] = {}

    for ti in range(4):
        model_seed = 910000 + ti
        model = ToyCausalLM(model_seed)
        scene = make_neutral_tokens(920000 + ti, SCENE_LEN)
        unrelated_tokens = make_neutral_tokens(930000 + ti, max(KS))
        eval_tokens = make_neutral_tokens(940000 + ti, EVAL_LEN)
        matched_scene = make_neutral_tokens(929000 + ti, SCENE_LEN)
        decode_seed = proto.seeds.first_decode + ti
        gen = generate_first(model, scene, decode_seed, proto)
        consistency = recompute_consistency(model, proto, scene, decode_seed, gen)
        # first-token pair uses actual first sampled token if any
        if gen["tokens"]:
            ftp = first_token_pair(model, proto, maps, scene, gen["tokens"][0])
        else:
            # direct end on first sample: conditional pair using token 7 vs 44, labelled
            ftp = first_token_pair(model, proto, maps, scene, 7)
            ftp["note"] = "trajectory_ended_before_self_token; illustrative_fixed_tokens"
        out["first_token_pairs"].append({"trajectory_index": ti, **ftp})
        # hidden for matched new external scene
        _, matched_new_hidden = forward_tokens(model, matched_scene)
        unrelated_hiddens_all = compute_unrelated(model, unrelated_tokens)
        # Also eval scene hidden0: scene forward
        _, scene_hidden0 = forward_tokens(model, scene)
        # Save generation record (tokens and digests, not full hidden arrays)
        out["trajectories"].append({
            "trajectory_index": ti, "model_seed": model_seed, "scene_seed": 920000 + ti,
            "unrelated_seed": 930000 + ti, "eval_seed": 940000 + ti, "decode_seed": decode_seed,
            "scene_tokens_sha256": _sha_tokens(scene), "unrelated_tokens_sha256": _sha_tokens(unrelated_tokens),
            "eval_tokens_sha256": _sha_tokens(eval_tokens),
            "output_tokens": gen["tokens"], "output_tokens_sha256": gen["tokens_sha256_recomputed"],
            "status": gen["status"], "finish_reason": gen["finish_reason"],
            "output_length_tokens": gen["output_length_tokens"],
            "self_feedback_steps": gen["self_feedback_steps"],
            "hidden_step_digests": gen["hidden_step_digests"],
            "hidden_step_l2": gen["hidden_step_l2"], "top1_logits": gen["top1_logits"],
            "consistency": consistency,
        })
        traj_first_states: dict[str, PlasticSNN] = {}
        traj_first_spikes: dict[str, list[int]] = {}
        for arm in MAIN_ARMS + ALT_ARMS:
            snn, spikes = replay_first_snn(proto, maps, gen["hidden_steps"], arm, ti)
            traj_first_states[arm] = snn
            traj_first_spikes[arm] = spikes
            first_states[(ti, arm)] = snn
        gen_info.append({"ti": ti, "model": model, "scene": scene, "unrelated_tokens": unrelated_tokens,
                         "eval_tokens": eval_tokens, "unrelated_hiddens_all": unrelated_hiddens_all,
                         "scene_hidden0": scene_hidden0, "matched_new_hidden": matched_new_hidden,
                         "gen": gen, "first_states": traj_first_states, "first_spikes": traj_first_spikes})
        for arm in MAIN_ARMS:
            first_info_by_traj.setdefault(ti, {})[arm] = {
                "first_snn_spikes": traj_first_spikes[arm],
                "first_snn_last_spikes": int(traj_first_states[arm].last_spikes.sum()),
                "first_snn_trace_l2": float(np.linalg.norm(traj_first_states[arm].r_trace)),
                "first_snn_digest": traj_first_states[arm].digest(),
                "first_w_change_l2": float(np.linalg.norm(traj_first_states[arm].w_rec - PlasticSNN(proto.snn, proto.seeds.snn_init).w_rec)),
            }
        # main/alt condition rows for this trajectory
        for arm in MAIN_ARMS + ALT_ARMS:
            for K in KS:
                uh = unrelated_hiddens_all[:K]
                s_after_k, spikes_k = replay_unrelated(
                    traj_first_states[arm], proto, maps, uh, arm, ti, scene_hidden0, matched_new_hidden,
                )
                for mode in ("silent_exact", "background_noise"):
                    noise = noise_sequence(proto, ti, mode)
                    timing = run_timing(s_after_k, noise, arm)
                    fixed_snn = run_fixed_snn(s_after_k, noise, arm, FIXED_SILENCE)
                    trace = fixed_snn.r_trace.copy()
                    br_norm = eval_branch(model, proto, maps, eval_tokens, trace, "normal")
                    br_sham = eval_branch(model, proto, maps, eval_tokens, trace, "sham")
                    br_off = eval_branch(model, proto, maps, eval_tokens, trace, "off")
                    row = {
                        "trajectory_index": ti, "interference_length": K, "arm": arm, "noise_mode": mode,
                        "first_generation": {
                            "tokens_sha256": gen["tokens_sha256_recomputed"],
                            "output_length_tokens": gen["output_length_tokens"],
                            "self_feedback_steps": gen["self_feedback_steps"],
                            "status": gen["status"],
                        },
                        "first_snn_spikes": traj_first_spikes[arm],
                        "after_first_snn": {
                            "last_spikes_count": int(traj_first_states[arm].last_spikes.sum()),
                            "trace_l2": float(np.linalg.norm(traj_first_states[arm].r_trace)),
                            "v_mem_l2": float(np.linalg.norm(traj_first_states[arm].v_mem)),
                            "w_change_l2": float(np.linalg.norm(traj_first_states[arm].w_rec - PlasticSNN(proto.snn, proto.seeds.snn_init).w_rec)),
                        },
                        "unrelated_spikes": spikes_k,
                        "after_unrelated": {
                            "last_spikes_count": int(s_after_k.last_spikes.sum()),
                            "trace_l2": float(np.linalg.norm(s_after_k.r_trace)),
                            "v_mem_l2": float(np.linalg.norm(s_after_k.v_mem)),
                            "trace_sha256": _digest_arr(s_after_k.r_trace),
                            "w_change_l2": float(np.linalg.norm(s_after_k.w_rec - PlasticSNN(proto.snn, proto.seeds.snn_init).w_rec)),
                        },
                        "silence_timing": timing,
                        "fixed_point": {
                            "silence_steps": FIXED_SILENCE,
                            "trace_l2": float(np.linalg.norm(trace)),
                            "trace_sha256": _digest_arr(trace),
                            "spikes_in_fixed_silence": int(0),  # filled below if needed
                            "last_spikes_count": int(fixed_snn.last_spikes.sum()),
                            "v_mem_l2": float(np.linalg.norm(fixed_snn.v_mem)),
                            "branch_normal": br_norm,
                            "branch_sham": br_sham,
                            "branch_off": br_off,
                        },
                    }
                    # count spikes during fixed horizon cleanly (no early stop)
                    s_fixed_check = s_after_k.copy()
                    fixed_spikes = 0
                    for step in range(1, FIXED_SILENCE + 1):
                        rr = s_fixed_check.step(u=None, noise=None if noise is None else noise[step - 1],
                                                plastic=(arm != "no_learning"))
                        fixed_spikes += int(rr.spike_count)
                    row["fixed_point"]["spikes_in_fixed_silence"] = fixed_spikes
                    if arm in MAIN_ARMS:
                        out["condition_rows"].append(row)
                    else:
                        out["alternative_rows"].append(row)

    # Dtype/post-add/logits summary over main conditions
    main_rows = out["condition_rows"]
    out["summary"]["main_conditions"] = len(main_rows)
    out["summary"]["by_arm_noise"] = {}
    for arm in MAIN_ARMS:
        for mode in ("silent_exact", "background_noise"):
            rr = [r for r in main_rows if r["arm"] == arm and r["noise_mode"] == mode]
            out["summary"]["by_arm_noise"][f"{arm}/{mode}"] = {
                "n": len(rr),
                "event_triggered": sum(1 for r in rr if r["silence_timing"]["event"]),
                "event_untriggered": sum(1 for r in rr if not r["silence_timing"]["event"]),
                "event_steps": sorted({r["silence_timing"]["event_step"] for r in rr if r["silence_timing"]["event"] is not None}),
                "fixed_silence_spikes_sum": sum(r["fixed_point"]["spikes_in_fixed_silence"] for r in rr),
                "trace_l2_values": sorted({round(r["fixed_point"]["trace_l2"], 8) for r in rr}),
                "branch_normal_effective_changed": sum(1 for r in rr if r["fixed_point"]["branch_normal"].get("effective_changed") is True),
                "branch_normal_effective_zero": sum(1 for r in rr if r["fixed_point"]["branch_normal"].get("effective_changed") is False),
                "branch_normal_logits_l2_max": max(r["fixed_point"]["branch_normal"]["logits_l2_diff_vs_off"] for r in rr),
                "branch_normal_logits_l2_min": min(r["fixed_point"]["branch_normal"]["logits_l2_diff_vs_off"] for r in rr),
                "branch_normal_top1_changed_count": sum(1 for r in rr if r["fixed_point"]["branch_normal"]["top1_changed_vs_off"]),
                "branch_sham_effective_changed": sum(1 for r in rr if r["fixed_point"]["branch_sham"].get("effective_changed") is True),
            }
    # distinguishability by arm pairs at same trajectory/K/mode (fixed trace & logits)
    out["summary"]["pairwise_fixed_distinguishability"] = {}
    for a in MAIN_ARMS:
        for b in MAIN_ARMS:
            if a >= b:
                continue
            pairs = []
            for ti in range(4):
                for K in KS:
                    for mode in ("silent_exact", "background_noise"):
                        ra = next(r for r in main_rows if r["trajectory_index"] == ti and r["interference_length"] == K and r["arm"] == a and r["noise_mode"] == mode)
                        rb = next(r for r in main_rows if r["trajectory_index"] == ti and r["interference_length"] == K and r["arm"] == b and r["noise_mode"] == mode)
                        trace_same = ra["fixed_point"]["trace_sha256"] == rb["fixed_point"]["trace_sha256"]
                        logits_same = ra["fixed_point"]["branch_normal"]["logits_l2_diff_vs_off"] == rb["fixed_point"]["branch_normal"]["logits_l2_diff_vs_off"] and ra["fixed_point"]["branch_normal"]["top1_token"] == rb["fixed_point"]["branch_normal"]["top1_token"]
                        pairs.append((trace_same, logits_same))
            out["summary"]["pairwise_fixed_distinguishability"][f"{a}_vs_{b}"] = {
                "pairs": len(pairs),
                "trace_identical_count": sum(1 for t, l in pairs if t),
                "trace_distinguishable_count": sum(1 for t, l in pairs if not t),
                "logits_identical_metric_count": sum(1 for t, l in pairs if l),
            }
    # first token pairs summary
    ftp = out["first_token_pairs"]
    out["summary"]["first_token_pairs"] = {
        "n": len(ftp),
        "all_next_hidden_digests_differ": all(x["next_hidden_digests_differ"] for x in ftp),
        "next_hidden_l2_diff_min_max": [min(x["next_hidden_l2_diff"] for x in ftp), max(x["next_hidden_l2_diff"] for x in ftp)],
        "next_logits_l2_diff_min_max": [min(x["next_logits_l2_diff"] for x in ftp), max(x["next_logits_l2_diff"] for x in ftp)],
        "next_top1_changed_count": sum(1 for x in ftp if x["next_top1_changed"]),
        "snn_trace_l2_diff_min_max": [min(x["snn_trace_l2_diff"] for x in ftp), max(x["snn_trace_l2_diff"] for x in ftp)],
    }
    # Consistency summary
    cons = [t["consistency"] for t in out["trajectories"]]
    out["summary"]["trajectory_consistency"] = {
        "n": len(cons),
        "baseline_recompute_ok_count": sum(1 for c in cons if c["baseline_recompute_ok"]),
        "tampered_token_with_old_digest_rejected_count": sum(1 for c in cons if c["tampered_token_with_old_digest_rejected"]),
        "all_tokens_and_hidden_digests_recomputed": all(c["baseline_recompute_ok"] for c in cons),
    }
    # W_rec causal experiment
    w_out: dict[str, Any] = {"cases": [], "condition_summary": {}}
    zero_cases = []
    nonzero_cases = []
    for ti in range(4):
        for arm in MAIN_ARMS:
            s = first_states[(ti, arm)]
            if int(s.last_spikes.sum()) == 0:
                zero_cases.append((ti, arm, s))
            else:
                nonzero_cases.append((ti, arm, s))
    def build_case(case_name, ti, fast_snn, partner_ti):
        base_w = fast_snn.w_rec.copy()
        no_w = first_states[(ti, "no_learning")].w_rec.copy()
        partner_w = first_states[(partner_ti, "normal")].w_rec.copy()
        if np.allclose(no_w, base_w):
            # still distinct partner/zero/permuted; keep record
            pass
        variants = _make_w_variants(base_w, partner_w, proto.snn)
        variants["no_learning_swap"] = no_w
        noise_modes = {
            "silent_exact": None,
            "background_noise": noise_sequence(proto, ti, "background_noise"),
        }
        return run_w_swap_case(case_name, fast_snn, variants, noise_modes)
    for idx, (ti, arm, s) in enumerate(zero_cases[:8]):
        w_out["cases"].append(build_case(f"zero_last_spike_ti{ti}_{arm}", ti, s, (ti + 1) % 4))
    for idx, (ti, arm, s) in enumerate(nonzero_cases[:8]):
        w_out["cases"].append(build_case(f"nonzero_last_spike_ti{ti}_{arm}", ti, s, (ti + 1) % 4))
    # reverse/cross swap pairing for first two zero cases if available
    cross = []
    if len(zero_cases) >= 2:
        (t1, a1, s1), (t2, a2, s2) = zero_cases[0], zero_cases[1]
        w1, w2 = s1.w_rec.copy(), s2.w_rec.copy()
        n1 = {"silent_exact": None, "background_noise": noise_sequence(proto, t1, "background_noise")}
        n2 = {"silent_exact": None, "background_noise": noise_sequence(proto, t2, "background_noise")}
        cross.append(run_w_swap_case(f"cross_forward_ti{t1}_{a1}_with_ti{t2}_W", s1, {"own": w1, "partner": w2}, n1))
        cross.append(run_w_swap_case(f"cross_reverse_ti{t2}_{a2}_with_ti{t1}_W", s2, {"own": w2, "partner": w1}, n2))
    # artificial nonzero-last-spike condition check using one zero-fast state
    artificial = None
    if zero_cases:
        z_ti, z_arm, z_s0 = zero_cases[0]
        s_force = z_s0.copy()
        s_force.last_spikes = np.zeros_like(s_force.last_spikes)
        s_force.last_spikes[0] = True
        variants = {
            "as_is": z_s0.w_rec.copy(),
            "ablate_zero": np.zeros_like(z_s0.w_rec),
            "fake_row_permuted": _make_w_variants(z_s0.w_rec, first_states[((z_ti + 1) % 4, "normal")].w_rec, proto.snn)["fake_row_permuted"],
        }
        artificial = run_w_swap_case(f"artificial_forced_last_spike_ti{z_ti}_{z_arm}", s_force, variants,
                                    {"silent_exact": None, "background_noise": noise_sequence(proto, z_ti, "background_noise")})
    w_out["zero_last_spike_case_count"] = len(zero_cases)
    w_out["nonzero_last_spike_case_count"] = len(nonzero_cases)
    w_out["cross_swap"] = cross
    w_out["artificial_forced_last_spike_check"] = artificial
    w_out["equation_condition"] = {
        "statement": "If last_spikes==0 at a silence checkpoint, current recurrence W_rec @ last_spikes is zero regardless of W_rec; with identical fast state, external input, and aligned noise, W_rec cannot change the first re-spike time. W_rec can only enter after a spike occurs.",
        "verified_case_count": len(zero_cases[:8]),
        "verified_timing_all_equal_exact": all(c["timing_by_mode"]["silent_exact"]["same_tick_all"] for c in w_out["cases"] if c["case"].startswith("zero_last_spike")),
        "verified_timing_all_equal_noise": all(c["timing_by_mode"]["background_noise"]["same_tick_all"] for c in w_out["cases"] if c["case"].startswith("zero_last_spike")),
        "fixed_horizon_any_digest_diff_zero_cases": any(
            not c["timing_by_mode"][m]["fixed_horizon_all_digests_equal"]
            for c in w_out["cases"] if c["case"].startswith("zero_last_spike") for m in ("silent_exact", "background_noise")
        ),
    }
    out["w_rec_causal"] = w_out
    # Simple leaky baseline compare at K=16 fixed point, ti=0..3, normal arm
    leaky_rows = []
    for info in gen_info:
        ti = info["ti"]; model = info["model"]; K = 16
        # run leaky memory over first gen hidden steps then unrelated K then fixed silence decay 8
        lm = SimpleLeakyMemory(proto)
        for h in info["gen"]["hidden_steps"]:
            lm.step(project_hidden(h, maps))
        for hidden in info["unrelated_hiddens_all"][:K]:
            lm.step(project_hidden(hidden, maps))
        for _ in range(FIXED_SILENCE):
            lm.step(None)
        trace_leaky = lm.mem.copy()
        br_leaky = eval_branch(model, proto, maps, info["eval_tokens"], trace_leaky, "normal")
        s_norm, _ = replay_unrelated(info["first_states"]["normal"], proto, maps, info["unrelated_hiddens_all"][:K],
                                      "normal", ti, info["scene_hidden0"], info["matched_new_hidden"])
        s_norm_fixed = run_fixed_snn(s_norm, None, "normal", FIXED_SILENCE)
        trace_norm = s_norm_fixed.r_trace
        row_normal = next(r for r in main_rows if r["trajectory_index"] == ti and r["interference_length"] == K and r["arm"] == "normal" and r["noise_mode"] == "silent_exact")
        leaky_rows.append({
            "trajectory_index": ti, "trace_l2": float(np.linalg.norm(trace_leaky)),
            "event_capability": "none_no_spike_threshold",
            "branch_normal": br_leaky,
            "normal_snn_trace_l2": row_normal["fixed_point"]["trace_l2"],
            "normal_snn_branch_logits_l2_diff": row_normal["fixed_point"]["branch_normal"]["logits_l2_diff_vs_off"],
            "trace_l2_diff_leaky_vs_normal_snn": float(np.linalg.norm(trace_leaky - trace_norm)),
        })
    out["simple_leaky_baseline"] = leaky_rows
    # Reoffer alternative summary relative to normal/cut at fixed point
    alt_rows = out["alternative_rows"]
    def trace_dist(a, b):
        return 0.0 if a["fixed_point"]["trace_sha256"] == b["fixed_point"]["trace_sha256"] else round(abs(a["fixed_point"]["trace_l2"] - b["fixed_point"]["trace_l2"]), 12)
    reoffer = {"rows": len(alt_rows), "by_arm": {}}
    for alt in ALT_ARMS:
        rr = [r for r in alt_rows if r["arm"] == alt]
        diffs = []
        for r in rr:
            base_cut = next(x for x in main_rows if x["trajectory_index"] == r["trajectory_index"] and x["interference_length"] == r["interference_length"] and x["noise_mode"] == r["noise_mode"] and x["arm"] == "cut_first_feedback")
            base_norm = next(x for x in main_rows if x["trajectory_index"] == r["trajectory_index"] and x["interference_length"] == r["interference_length"] and x["noise_mode"] == r["noise_mode"] and x["arm"] == "normal")
            diffs.append({
                "n": 1,
                "trace_equal_cut": r["fixed_point"]["trace_sha256"] == base_cut["fixed_point"]["trace_sha256"],
                "trace_equal_normal": r["fixed_point"]["trace_sha256"] == base_norm["fixed_point"]["trace_sha256"],
                "logits_l2_alt": r["fixed_point"]["branch_normal"]["logits_l2_diff_vs_off"],
                "logits_l2_cut": base_cut["fixed_point"]["branch_normal"]["logits_l2_diff_vs_off"],
                "logits_l2_normal": base_norm["fixed_point"]["branch_normal"]["logits_l2_diff_vs_off"],
            })
        reoffer["by_arm"][alt] = {
            "n": len(diffs),
            "trace_equal_cut_count": sum(1 for d in diffs if d["trace_equal_cut"]),
            "trace_equal_normal_count": sum(1 for d in diffs if d["trace_equal_normal"]),
            "alt_trace_l2_values": sorted({round(r["fixed_point"]["trace_l2"], 8) for r in rr}),
            "alt_branch_effective_changed_count": sum(1 for r in rr if r["fixed_point"]["branch_normal"].get("effective_changed") is True),
            "alt_logits_l2_max": max(r["fixed_point"]["branch_normal"]["logits_l2_diff_vs_off"] for r in rr),
        }
    out["reoffer_counterexample"] = reoffer
    # Persistent resource isolated mechanism test
    res = PersistentResource(credits=1)
    obs_before = res.observe_token()
    spend1 = res.mechanism_spend()
    obs_after = res.observe_token()
    spend2 = res.mechanism_spend()
    obs_after_again = res.observe_token()
    model0 = gen_info[0]["model"]; eval0 = gen_info[0]["eval_tokens"]
    logits_b, h_b = forward_tokens(model0, eval0 + [obs_before])
    logits_a, h_a = forward_tokens(model0, eval0 + [obs_after])
    out["persistent_resource"] = {
        "label": "isolated_experimenter_mechanism_check_not_model_action",
        "has_action_menu_or_trigger": False,
        "credits_initial": 1, "observation_token_before": obs_before, "spend1_by_experimenter": spend1,
        "credits_after_spend": res.credits, "observation_token_after": obs_after,
        "spend2_when_zero": spend2, "credits_after_second": res.credits,
        "observation_token_after_again": obs_after_again,
        "persistent_across_calls": bool(spend1 and not spend2 and obs_before != obs_after),
        "audit_log": res.audit_log,
        "observation_enters_real_model_hidden_l2_diff": float(np.linalg.norm(h_b - h_a)),
        "observation_enters_real_model_logits_l2_diff": float(np.linalg.norm(logits_b - logits_a)),
        "observation_enters_real_model_top1_changed": bool(int(np.argmax(logits_b)) != int(np.argmax(logits_a))),
        "minimal_gap": "Toy frozen model has no action interface to initiate spend; spend is experimenter-applied mechanism verification only, not 9B/model action. Persistent resource consequence is observable only via experimenter-changed input token.",
    }
    out["wall_seconds"] = round(time.perf_counter() - t0, 3)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": args.out, "wall_seconds": out["wall_seconds"],
        "summary": out["summary"],
        "w_rec_condition": out["w_rec_causal"]["equation_condition"],
        "w_cases": [c["case"] for c in out["w_rec_causal"]["cases"]],
        "reoffer": out["reoffer_counterexample"]["by_arm"],
        "resource": {k: out["persistent_resource"][k] for k in ("persistent_across_calls", "observation_enters_real_model_logits_l2_diff", "observation_enters_real_model_top1_changed")},
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
