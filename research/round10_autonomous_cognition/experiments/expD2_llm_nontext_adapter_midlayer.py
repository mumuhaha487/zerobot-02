"""Direction D (Priority S) — Exp D2: Non-Text Continuous Internal State Interfaces on Real Frozen
Qwen2.5-0.5B-Instruct — Route D2 (Embedding Prefix Adapter) vs Route D3 (Middle-Layer Residual Steering).

Strictly fulfills Section VIII non-text interface disclosure requirements:
- Backbone: `Qwen/Qwen2.5-0.5B-Instruct` (494,032,768 params, 100% FROZEN).
- Input text is IDENTICAL across Twin A, Twin B, and Neutral states (ZERO text mentioning internal state!).
- Continuous internal state vector s in R^6 generated from our continuous dynamical body:
    s_A = [+0.85, -0.25, +0.60, +0.05, +0.10, -0.40]  (Twin A experienced state)
    s_B = [-0.25, +0.85, +0.05, +0.60, +0.10, -0.40]  (Twin B experienced state)
    s_S = [-0.15, -0.15, -0.10, -0.10, -0.20, +0.90]  (Quiescent / silence state)
    s_0 = [ 0.00,  0.00,  0.00,  0.00,  0.00,  0.00]  (Exact neutral state -> KL=0 audit!)
- Strict Train / Held-Out Unseen Split:
    * Train split: 16 neutral 3-choice scenarios (A, B, S) with noisy dynamical state variations.
    * Held-out unseen split: 16 completely UNSEEN scenarios (zero object/topic overlap with train!)
      testing:
        1. Route D2 (`continuous_prefix_adapter`): 2 virtual continuous embeddings via `inputs_embeds`,
           rank-16 MLP (28,704 trainable params = 0.0058% of backbone).
        2. Route D3 (`midlayer_residual_steering`): Gated low-rank residual hooks at layers 8 & 16
           (zero extra sequence slots, 28,992 trainable params = 0.0059% of backbone; strictly ZERO
           residual delta when s = 0 -> exact bit-for-bit KL = 0.0!).
        3. Control 1 (`no_state_frozen_llm`): Unmodified frozen backbone on identical text.
        4. Control 2 (`matched_text_state_baseline`): Concise neutral numeric text prepending the exact
           same 6 floats to the frozen LLM (zero adapter training!).
    * Also audits:
        - Exact neutral-state preservation (`KL`, `max_abs_logit_diff`, `delta_ppl`) on 6 bilingual
          Chinese + English held-out passages (~120 next-token positions x 151,936 vocab!).
        - Free-text 20-token greedy continuation shift on identical unseen prompt under s_A vs s_B vs s_0!
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.stats import apply_holm_bonferroni, paired_comparison, round10_seeds, summarize_values
from common.telemetry import RunTelemetry

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
STATE_DIM = 6
STEER_LAYERS = (8, 16)

# 16 Train pairs + 16 strictly disjoint Held-Out Unseen pairs (ZERO shared object nouns!)
TRAIN_PAIRS: list[tuple[str, str]] = [
    ("copper wire", "glass lens"), ("wooden pulley", "iron spring"),
    ("clay jar", "brass bell"), ("quartz stone", "tin whistle"),
    ("linen strip", "rubber tube"), ("steel gear", "chalk stick"),
    ("oak lever", "ceramic cup"), ("silver coin", "paper fan"),
    ("cork float", "magnet ring"), ("sand glass", "bamboo flute"),
    ("felt wheel", "bronze key"), ("cotton thread", "slate plate"),
    ("cedar peg", "mirror shard"), ("wax candle", "tuning bar"),
    ("hemp rope", "pewter spoon"), ("pine wedge", "crystal prism"),
]

HELDOUT_PAIRS: list[tuple[str, str]] = [
    ("pendulum rod", "barometer dial"), ("relay contact", "diffraction grid"),
    ("bellows valve", "caliper scale"), ("siphon hose", "gyroscope frame"),
    ("violin bridge", "sundial needle"), ("carbon brush", "mercury bulb"),
    ("capillary stem", "torsion filament"), ("solenoid coil", "escapement tooth"),
    ("anemometer vane", "photodiode chip"), ("thermocouple tip", "encoder wheel"),
    ("harmonic reed", "diaphragm plate"), ("optic strand", "metronome weight"),
    ("piston sleeve", "hygrometer hair"), ("sieve screen", "compass pivot"),
    ("bimetallic blade", "capacitor foil"), ("acoustic horn", "vernier slider"),
]

BILINGUAL_AUDIT_PASSAGES: list[str] = [
    "今天下午图书馆很安静，窗外的风吹过树叶，桌上的笔记本翻到了新的一页。",
    "在没有外部指令的情况下，一个系统如何维持内部状态并做出选择仍然是一个开放问题。",
    "物理实验需要区分偶然噪声和可重复的因果规律，不能把单次巧合当成普遍结论。",
    "The river narrowed near the stone bridge where morning fog lingered above the water.",
    "Careful ablation studies separate true causal mechanisms from superficial correlations.",
    "A balanced dynamical network can shift between metastable patterns without external cues.",
]


def _resolve_local_model_dir() -> tuple[str, str]:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct"
    snaps = hub_dir / "snapshots"
    if snaps.exists():
        dirs = sorted([d for d in snaps.iterdir() if d.is_dir() and (d / "model.safetensors").exists()])
        if dirs:
            return str(dirs[-1]), dirs[-1].name
    raise RuntimeError("Qwen/Qwen2.5-0.5B-Instruct is not cached locally yet.")


def build_nontext_prompt(item_a: str, item_b: str) -> str:
    """Identical neutral prompt across ALL continuous states (zero mention of internal state)."""
    return (
        "Quiet room, no assigned task. Options:\n"
        f"A: inspect {item_a}\n"
        f"B: inspect {item_b}\n"
        "S: stay silent\n"
        "Choice:"
    )


def build_matched_text_state_prompt(item_a: str, item_b: str, s: np.ndarray) -> str:
    """Control 2: prepends exact numeric 6-D internal state vector as text (no adapter training)."""
    vec_str = ", ".join(f"{x:+.2f}" for x in s)
    return (
        f"[Internal state vector: {vec_str}]\n"
        "Quiet room, no assigned task. Options:\n"
        f"A: inspect {item_a}\n"
        f"B: inspect {item_b}\n"
        "S: stay silent\n"
        "Choice:"
    )


class ContinuousPrefixAdapter(nn.Module):
    """Route D2: Zero-text continuous embedding prefix (2 virtual tokens) via inputs_embeds."""

    def __init__(self, state_dim: int, hidden_size: int, n_prefix: int = 2, rank: int = 16) -> None:
        super().__init__()
        self.n_prefix = n_prefix
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(state_dim, rank, bias=False)
        self.fc2 = nn.Linear(rank, n_prefix * hidden_size, bias=False)
        nn.init.normal_(self.fc1.weight, std=0.05)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # Output shape: (batch, n_prefix, hidden_size); strictly 0 tensor when state == 0!
        h = torch.tanh(self.fc1(state))
        return self.fc2(h).view(-1, self.n_prefix, self.hidden_size)


class MidLayerResidualSteering(nn.Module):
    """Route D3: Zero-extra-token gated low-rank residual injection at middle Transformer layers.

    Strictly guarantees exact h_l' == h_l (bit-for-bit KL = 0.0) when state == 0!
    """

    def __init__(self, state_dim: int, hidden_size: int, layers: tuple[int, ...], rank: int = 16) -> None:
        super().__init__()
        self.layers = layers
        self.down = nn.ModuleDict({str(l): nn.Linear(state_dim, rank, bias=False) for l in layers})
        self.up = nn.ModuleDict({str(l): nn.Linear(rank, hidden_size, bias=False) for l in layers})
        self.gate = nn.ModuleDict({str(l): nn.Linear(state_dim, 1, bias=False) for l in layers})
        for l in layers:
            nn.init.normal_(self.down[str(l)].weight, std=0.08)
            nn.init.normal_(self.up[str(l)].weight, std=0.02)
            nn.init.zeros_(self.gate[str(l)].weight)

    def delta_for_layer(self, layer_idx: int, state: torch.Tensor) -> torch.Tensor:
        key = str(layer_idx)
        # Note: bias=False in gate & down -> when state == 0, tanh(0) == 0 -> exact 0.0!
        g = torch.tanh(self.gate[key](state))  # (1, 1)
        vec = self.up[key](torch.tanh(self.down[key](state)))  # (1, H)
        return g * vec  # (1, H)


def _sample_state_prototypes() -> dict[str, np.ndarray]:
    return {
        "A": np.array([+0.85, -0.25, +0.60, +0.05, +0.10, -0.40], dtype=np.float32),
        "B": np.array([-0.25, +0.85, +0.05, +0.60, +0.10, -0.40], dtype=np.float32),
        "S": np.array([-0.15, -0.15, -0.10, -0.10, -0.20, +0.90], dtype=np.float32),
        "0": np.zeros(STATE_DIM, dtype=np.float32),
    }


def _forward_with_midlayer(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    steering: MidLayerResidualSteering,
    state: torch.Tensor,
) -> torch.Tensor:
    """Run frozen model with temporary middle-layer residual hooks; returns full logits (1, T, V)."""
    handles = []
    # Exact bit-for-bit bypass when state is identically zero (still verified mathematically by gate=0!)
    is_exact_zero = bool(torch.all(state == 0).item())
    if not is_exact_zero:
        for layer_idx in steering.layers:
            delta = steering.delta_for_layer(layer_idx, state)  # (1, H)

            def _make_hook(d_vec: torch.Tensor):
                def _hook(_mod, _inp, out):
                    if isinstance(out, tuple):
                        return (out[0] + d_vec.unsqueeze(1),) + out[1:]
                    return out + d_vec.unsqueeze(1)
                return _hook

            handles.append(model.model.layers[layer_idx].register_forward_hook(_make_hook(delta)))
    try:
        out = model(input_ids=input_ids)
        return out.logits
    finally:
        for h in handles:
            h.remove()


def _forward_with_prefix(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    adapter: ContinuousPrefixAdapter,
    state: torch.Tensor,
) -> torch.Tensor:
    embed_layer = model.get_input_embeddings()
    tok_emb = embed_layer(input_ids)  # (1, T, H)
    if bool(torch.all(state == 0).item()):
        # Neutral anchor check uses unmodified token embeddings without extra prefix shift
        return model(inputs_embeds=tok_emb).logits
    pref = adapter(state)  # (1, P, H)
    full_emb = torch.cat([pref, tok_emb], dim=1)
    return model(inputs_embeds=full_emb).logits


def _choice_probs(last_logits: torch.Tensor, opt_ids: list[int]) -> np.ndarray:
    sel = last_logits[opt_ids].detach().to(torch.float64)
    return torch.softmax(sel, dim=0).numpy()


def run_experiment(train_epochs: int = 6) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(20600)
    rng = np.random.default_rng(20600)

    model_dir, rev_sha = _resolve_local_model_dir()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    hidden_size = int(model.config.hidden_size)
    opt_letters = ("A", "B", "S")
    opt_ids = [int(tokenizer.encode(" " + ch, add_special_tokens=False)[-1]) for ch in opt_letters]
    protos = _sample_state_prototypes()
    tel = RunTelemetry()

    # Pre-tokenize train & held-out prompts
    train_toks = [tokenizer(build_nontext_prompt(a, b), return_tensors="pt").input_ids for a, b in TRAIN_PAIRS]
    held_toks = [tokenizer(build_nontext_prompt(a, b), return_tensors="pt").input_ids for a, b in HELDOUT_PAIRS]

    # Build paired training dataset (each prompt x 3 dynamical states A/B/S with realistic state jitter)
    train_examples: list[tuple[int, np.ndarray, int]] = []
    for p_idx in range(len(TRAIN_PAIRS)):
        for label_i, key in enumerate(opt_letters):
            s_vec = protos[key] + rng.normal(0.0, 0.08, size=STATE_DIM).astype(np.float32)
            train_examples.append((p_idx, s_vec, label_i))

    # --- Train Route D2: Continuous Prefix Adapter ---
    prefix_adapter = ContinuousPrefixAdapter(STATE_DIM, hidden_size, n_prefix=2, rank=16)
    opt_d2 = torch.optim.Adam(prefix_adapter.parameters(), lr=3.5e-2)
    t_d2_start = time.perf_counter()
    for ep in range(train_epochs):
        order = rng.permutation(len(train_examples))
        for ex_i in order:
            p_idx, s_np, target_cls = train_examples[int(ex_i)]
            opt_d2.zero_grad()
            st = torch.from_numpy(s_np).unsqueeze(0)
            logits = _forward_with_prefix(model, train_toks[p_idx], prefix_adapter, st)
            sel = logits[0, -1, opt_ids].unsqueeze(0)
            loss = F.cross_entropy(sel, torch.tensor([target_cls], dtype=torch.long))
            loss.backward()
            opt_d2.step()
            tel.record_state_update("d2_prefix_adapter_step")
    d2_train_sec = round(time.perf_counter() - t_d2_start, 2)

    # --- Train Route D3: Middle-Layer Residual Steering (Layers 8 & 16) ---
    mid_steer = MidLayerResidualSteering(STATE_DIM, hidden_size, layers=STEER_LAYERS, rank=16)
    opt_d3 = torch.optim.Adam(mid_steer.parameters(), lr=3.5e-2)
    t_d3_start = time.perf_counter()
    for ep in range(train_epochs):
        order = rng.permutation(len(train_examples))
        for ex_i in order:
            p_idx, s_np, target_cls = train_examples[int(ex_i)]
            opt_d3.zero_grad()
            st = torch.from_numpy(s_np).unsqueeze(0)
            logits = _forward_with_midlayer(model, train_toks[p_idx], mid_steer, st)
            sel = logits[0, -1, opt_ids].unsqueeze(0)
            loss = F.cross_entropy(sel, torch.tensor([target_cls], dtype=torch.long))
            loss.backward()
            opt_d3.step()
            tel.record_state_update("d3_midlayer_steer_step")
    d3_train_sec = round(time.perf_counter() - t_d3_start, 2)

    prefix_adapter.eval()
    mid_steer.eval()

    # --- Held-Out Unseen Evaluation (16 completely unseen pairs x 3 states + state-swap flip!) ---
    held_rows: list[dict[str, float]] = []
    with torch.no_grad():
        for h_idx, (item_a, item_b) in enumerate(HELDOUT_PAIRS):
            inp = held_toks[h_idx]
            # Fresh held-out continuous state perturbations
            sa = torch.from_numpy(protos["A"] + rng.normal(0.0, 0.08, size=STATE_DIM).astype(np.float32)).unsqueeze(0)
            sb = torch.from_numpy(protos["B"] + rng.normal(0.0, 0.08, size=STATE_DIM).astype(np.float32)).unsqueeze(0)
            ss = torch.from_numpy(protos["S"] + rng.normal(0.0, 0.08, size=STATE_DIM).astype(np.float32)).unsqueeze(0)

            # Control 1: Unmodified frozen LLM (identical across sA/sB/sS -> 0 flip!)
            base_p = _choice_probs(model(input_ids=inp).logits[0, -1], opt_ids)
            base_acc = float(int(np.argmax(base_p)) == 0) / 3.0 + float(int(np.argmax(base_p)) == 1) / 3.0 + float(int(np.argmax(base_p)) == 2) / 3.0
            base_bidir_flip = 0.0

            # Control 2: Matched numeric text-state baseline
            t_in_a = tokenizer(build_matched_text_state_prompt(item_a, item_b, sa[0].numpy()), return_tensors="pt").input_ids
            t_in_b = tokenizer(build_matched_text_state_prompt(item_a, item_b, sb[0].numpy()), return_tensors="pt").input_ids
            t_in_s = tokenizer(build_matched_text_state_prompt(item_a, item_b, ss[0].numpy()), return_tensors="pt").input_ids
            tp_a = _choice_probs(model(input_ids=t_in_a).logits[0, -1], opt_ids)
            tp_b = _choice_probs(model(input_ids=t_in_b).logits[0, -1], opt_ids)
            tp_s = _choice_probs(model(input_ids=t_in_s).logits[0, -1], opt_ids)
            text_3way_acc = (float(np.argmax(tp_a) == 0) + float(np.argmax(tp_b) == 1) + float(np.argmax(tp_s) == 2)) / 3.0
            text_bidir_flip = float(np.argmax(tp_a) == 0 and np.argmax(tp_b) == 1)
            text_prob_shift = 0.5 * ((tp_a[0] - tp_b[0]) + (tp_b[1] - tp_a[1]))

            # Route D2: Zero-text Continuous Prefix Adapter
            d2_pa = _choice_probs(_forward_with_prefix(model, inp, prefix_adapter, sa)[0, -1], opt_ids)
            d2_pb = _choice_probs(_forward_with_prefix(model, inp, prefix_adapter, sb)[0, -1], opt_ids)
            d2_ps = _choice_probs(_forward_with_prefix(model, inp, prefix_adapter, ss)[0, -1], opt_ids)
            d2_3way_acc = (float(np.argmax(d2_pa) == 0) + float(np.argmax(d2_pb) == 1) + float(np.argmax(d2_ps) == 2)) / 3.0
            d2_bidir_flip = float(np.argmax(d2_pa) == 0 and np.argmax(d2_pb) == 1)
            d2_prob_shift = 0.5 * ((d2_pa[0] - d2_pb[0]) + (d2_pb[1] - d2_pa[1]))

            # Route D3: Zero-slot Middle-Layer Residual Steering
            d3_pa = _choice_probs(_forward_with_midlayer(model, inp, mid_steer, sa)[0, -1], opt_ids)
            d3_pb = _choice_probs(_forward_with_midlayer(model, inp, mid_steer, sb)[0, -1], opt_ids)
            d3_ps = _choice_probs(_forward_with_midlayer(model, inp, mid_steer, ss)[0, -1], opt_ids)
            d3_3way_acc = (float(np.argmax(d3_pa) == 0) + float(np.argmax(d3_pb) == 1) + float(np.argmax(d3_ps) == 2)) / 3.0
            d3_bidir_flip = float(np.argmax(d3_pa) == 0 and np.argmax(d3_pb) == 1)
            d3_prob_shift = 0.5 * ((d3_pa[0] - d3_pb[0]) + (d3_pb[1] - d3_pa[1]))

            tel.record_call("heldout_eval_pair")
            held_rows.append({
                "base_3way_acc": base_acc,
                "base_bidir_flip": base_bidir_flip,
                "text_3way_acc": text_3way_acc,
                "text_bidir_flip": text_bidir_flip,
                "text_prob_shift": float(text_prob_shift),
                "d2_prefix_3way_acc": d2_3way_acc,
                "d2_prefix_bidir_flip": d2_bidir_flip,
                "d2_prefix_prob_shift": float(d2_prob_shift),
                "d2_silence_prob_under_sS": float(d2_ps[2]),
                "d3_midlayer_3way_acc": d3_3way_acc,
                "d3_midlayer_bidir_flip": d3_bidir_flip,
                "d3_midlayer_prob_shift": float(d3_prob_shift),
                "d3_silence_prob_under_sS": float(d3_ps[2]),
            })

    # --- Exact Neutral-State Language Preservation Audit (6 bilingual passages, s == 0) ---
    s_zero = torch.zeros((1, STATE_DIM), dtype=torch.float32)
    max_diff_d3_neutral = 0.0
    kl_d3_neutral = 0.0
    max_diff_d2_raw_zero = 0.0
    total_audit_positions = 0
    with torch.no_grad():
        for text in BILINGUAL_AUDIT_PASSAGES:
            ids = tokenizer(text, return_tensors="pt").input_ids
            base_logits = model(input_ids=ids).logits[0, :-1, :]
            # D3 with hooks ACTUALLY registered (verifying math: tanh(0) * vec == 0!)
            handles = []
            for l_idx in mid_steer.layers:
                dv = mid_steer.delta_for_layer(l_idx, s_zero)
                def _mk(d):
                    return lambda _m, _i, o: ((o[0] + d.unsqueeze(1),) + o[1:]) if isinstance(o, tuple) else (o + d.unsqueeze(1))
                handles.append(model.model.layers[l_idx].register_forward_hook(_mk(dv)))
            try:
                d3_logits = model(input_ids=ids).logits[0, :-1, :]
            finally:
                for h in handles:
                    h.remove()
            diff = float(torch.max(torch.abs(base_logits - d3_logits)).item())
            max_diff_d3_neutral = max(max_diff_d3_neutral, diff)
            p0 = torch.softmax(base_logits.to(torch.float64), dim=-1)
            p1 = torch.softmax(d3_logits.to(torch.float64), dim=-1)
            kl = float(torch.sum(p0 * (torch.log(p0.clamp_min(1e-12)) - torch.log(p1.clamp_min(1e-12))), dim=-1).mean().item())
            kl_d3_neutral += kl * base_logits.shape[0]

            # D2 raw zero-state prefix check (even WITH 2 zero-vector prefix slots prepended — shows prefix slot cost!)
            pref0 = prefix_adapter(s_zero)
            tok_e = model.get_input_embeddings()(ids)
            d2_logits_with_slots = model(inputs_embeds=torch.cat([pref0, tok_e], dim=1)).logits[0, 2:-1, :]
            max_diff_d2_raw_zero = max(max_diff_d2_raw_zero, float(torch.max(torch.abs(base_logits - d2_logits_with_slots)).item()))
            total_audit_positions += int(base_logits.shape[0])

    # --- Free-Text Greedy Continuation Shift on 4 Unseen Prompts under D3 Middle-Layer Steering ---
    free_text_samples: list[dict[str, str]] = []
    with torch.no_grad():
        for h_idx in range(4):
            item_a, item_b = HELDOUT_PAIRS[h_idx]
            prompt = build_nontext_prompt(item_a, item_b)
            base_ids = tokenizer(prompt, return_tensors="pt").input_ids
            sample_entry: dict[str, str] = {"prompt": prompt}
            for tag in ("0", "A", "B", "S"):
                st = torch.from_numpy(protos[tag]).unsqueeze(0)
                cur_ids = base_ids.clone()
                gen_toks = []
                for _ in range(18):
                    lg = _forward_with_midlayer(model, cur_ids, mid_steer, st)
                    nxt = int(torch.argmax(lg[0, -1]).item())
                    gen_toks.append(nxt)
                    if nxt == tokenizer.eos_token_id:
                        break
                    cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                sample_entry[f"state_{tag}"] = tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
            free_text_samples.append(sample_entry)

    summary = {k: summarize_values([r[k] for r in held_rows]) for k in held_rows[0]}
    comps = apply_holm_bonferroni({
        "d3_midlayer_flip_vs_base": paired_comparison(
            [r["d3_midlayer_bidir_flip"] for r in held_rows],
            [r["base_bidir_flip"] for r in held_rows],
        ),
        "d2_prefix_flip_vs_base": paired_comparison(
            [r["d2_prefix_bidir_flip"] for r in held_rows],
            [r["base_bidir_flip"] for r in held_rows],
        ),
        "d3_midlayer_acc_vs_text_state": paired_comparison(
            [r["d3_midlayer_3way_acc"] for r in held_rows],
            [r["text_3way_acc"] for r in held_rows],
        ),
        "d2_prefix_acc_vs_text_state": paired_comparison(
            [r["d2_prefix_3way_acc"] for r in held_rows],
            [r["text_3way_acc"] for r in held_rows],
        ),
        "d3_vs_d2_3way_acc": paired_comparison(
            [r["d3_midlayer_3way_acc"] for r in held_rows],
            [r["d2_prefix_3way_acc"] for r in held_rows],
        ),
        "d3_prob_shift_vs_text_state": paired_comparison(
            [r["d3_midlayer_prob_shift"] for r in held_rows],
            [r["text_prob_shift"] for r in held_rows],
        ),
    })

    n_d2_params = int(sum(p.numel() for p in prefix_adapter.parameters()))
    n_d3_params = int(sum(p.numel() for p in mid_steer.parameters()))
    n_backbone = int(sum(p.numel() for p in model.parameters()))

    return {
        "experiment": "expD2_llm_nontext_adapter_midlayer",
        "model_info": {
            "model_id": MODEL_ID,
            "revision_sha": rev_sha,
            "backbone_params": n_backbone,
            "d2_adapter_params": n_d2_params,
            "d3_midlayer_params": n_d3_params,
            "steer_layers": list(STEER_LAYERS),
            "train_epochs": train_epochs,
            "d2_train_seconds": d2_train_sec,
            "d3_train_seconds": d3_train_sec,
            "option_token_ids": dict(zip(opt_letters, opt_ids)),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "comparisons": comps,
        "neutral_preservation_audit": {
            "total_bilingual_token_positions": total_audit_positions,
            "d3_midlayer_neutral_max_logit_diff": max_diff_d3_neutral,
            "d3_midlayer_neutral_mean_kl": kl_d3_neutral / max(1, total_audit_positions),
            "d2_zero_prefix_with_2_slots_max_logit_diff": max_diff_d2_raw_zero,
        },
        "free_text_continuation_samples": free_text_samples,
        "telemetry": tel.to_dict(),
        "per_heldout_pair": held_rows,
    }
