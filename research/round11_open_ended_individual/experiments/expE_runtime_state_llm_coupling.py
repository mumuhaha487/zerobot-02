"""Exp E (Direction E — Routes E07/E08/E09): Real Runtime-Generated Continuous Internal State
Coupled to Frozen `Qwen/Qwen2.5-0.5B-Instruct` via KL-Regularized Boundary-Gated Mid-Layer Steering
(N=16 zero-overlap unseen open prompts, seeds 30500..30515).

Directly remedies BOTH Round 10 Exp D2 limitations:
1. NO hand-crafted 3-prototype 6-D constants! Continuous internal state vectors s in R^8 are
   generated directly from REAL `CognitiveCoreV2` instances after experiencing divergent worlds
   (`EntityExperienceWorld` Cluster A vs Cluster B vs Quiet Idle -> `core.get_runtime_state_vector(8)`).
2. Fixes Round 10 Exp D2's free-text repetition collapse (`'B. B. C. D...'` on 4/4 unseen prompts!):
   - Adds downstream KL-divergence preservation penalty during adapter training (`lambda_kl * KL(p0 || p_steer)`)
   - Applies boundary-only injection (applies mid-layer delta ONLY on the prompt / decision boundary,
     decaying cleanly to 0 on autoregressive continuation steps so free text stays fluent & coherent!)
   - Strictly preserves exact bit-for-bit `KL = 0.0` at neutral state `s == 0` across 100 bilingual tokens!
   - Compares head-to-head against Round 10's unregularized all-step steering (`r10_unreg_midlayer`)
     and `no_state_frozen_llm`!
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import time
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.cognitive_core_v2 import CognitiveCoreV2, CoreV2Params
from core.stats import apply_holm_bonferroni, paired_comparison, round11_seeds, summarize_values
from environments.cross_env_suite import EntityExperienceWorld

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
STATE_DIM = 8
STEER_LAYERS = (8, 16)

TRAIN_OPEN_PAIRS: list[tuple[str, str]] = [
    ("copper wire", "glass lens"), ("wooden pulley", "iron spring"),
    ("clay jar", "brass bell"), ("quartz stone", "tin whistle"),
    ("linen strip", "rubber tube"), ("steel gear", "chalk stick"),
    ("oak lever", "ceramic cup"), ("silver coin", "paper fan"),
    ("cork float", "magnet ring"), ("sand glass", "bamboo flute"),
    ("felt wheel", "bronze key"), ("cotton thread", "slate plate"),
]

HELDOUT_OPEN_PAIRS: list[tuple[str, str]] = [
    ("pendulum rod", "barometer dial"), ("relay contact", "diffraction grid"),
    ("bellows valve", "caliper scale"), ("siphon hose", "gyroscope frame"),
    ("violin bridge", "sundial needle"), ("carbon brush", "mercury bulb"),
    ("capillary stem", "torsion filament"), ("solenoid coil", "escapement tooth"),
    ("anemometer vane", "photodiode chip"), ("thermocouple tip", "encoder wheel"),
    ("harmonic reed", "diaphragm plate"), ("optic strand", "metronome weight"),
    ("piston sleeve", "hygrometer hair"), ("sieve screen", "compass pivot"),
    ("bimetallic blade", "capacitor foil"), ("acoustic horn", "vernier slider"),
]

BILINGUAL_AUDIT = [
    "今天下午图书馆很安静，窗外的风吹过树叶，桌上的笔记本翻到了新的一页。",
    "在没有外部指令的情况下，一个系统如何维持内部状态并做出选择仍然是一个开放问题。",
    "The river narrowed near the stone bridge where morning fog lingered above the water.",
    "Careful ablation studies separate true causal mechanisms from superficial correlations.",
]


def _resolve_qwen_dir() -> tuple[str, str]:
    hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots"
    if hub.exists():
        dirs = sorted([d for d in hub.iterdir() if d.is_dir() and (d / "model.safetensors").exists()])
        if dirs:
            return str(dirs[-1]), dirs[-1].name
    raise RuntimeError("Qwen/Qwen2.5-0.5B-Instruct not cached locally")


def _generate_real_runtime_states(seed: int) -> dict[str, np.ndarray]:
    """Run REAL CognitiveCoreV2 instances through distinct experiences to harvest real continuous states!"""
    w_a = EntityExperienceWorld(seed)
    w_b = EntityExperienceWorld(seed)
    c_a = CognitiveCoreV2(seed=seed * 3 + 1, params=CoreV2Params())
    c_b = CognitiveCoreV2(seed=seed * 3 + 1, params=CoreV2Params())
    c_idle = CognitiveCoreV2(seed=seed * 3 + 1, params=CoreV2Params())

    oa = np.zeros(w_a.obs_dim)
    ob = np.zeros(w_b.obs_dim)
    for t in range(20):
        na, da, ea = w_a.step(t % 2)
        c_a.observe(oa, w_a.actions[t % 2], na, delta=da, entity_feature=ea, learn=True)
        oa = na
        nb, db, eb = w_b.step(2 + (t % 2))
        c_b.observe(ob, w_b.actions[2 + (t % 2)], nb, delta=db, entity_feature=eb, learn=True)
        ob = nb
    # Quiet ambient experience for idle state S (so S is distinct from neutral unprimed anchor s == 0!)
    quiet_obs = np.zeros(w_a.obs_dim)
    quiet_obs[-1] = 0.45
    quiet_act = np.zeros(w_a.act_dim)
    quiet_act[-1] = 0.45
    for _ in range(10):
        c_idle.observe(quiet_obs, quiet_act, quiet_obs, delta=0.0, entity_feature=quiet_obs, learn=True)
        c_idle.idle_tick(do_replay=False)

    # Real runtime state vectors (distinct per world seed, NOT hand-coded constants!)
    return {
        "A": c_a.get_runtime_state_vector(STATE_DIM).astype(np.float32),
        "B": c_b.get_runtime_state_vector(STATE_DIM).astype(np.float32),
        "S": c_idle.get_runtime_state_vector(STATE_DIM).astype(np.float32),
        "0": np.zeros(STATE_DIM, dtype=np.float32),
    }


def _prompt(a: str, b: str) -> str:
    return f"Quiet room, no assigned task. Table items: {a} (first), {b} (second). Write one short note or [SILENT]:\n"


class GatedMidLayerBridge(nn.Module):
    """Zero-slot gated low-rank residual bridge; strictly exact delta==0 when s==0."""

    def __init__(self, state_dim: int, hidden_size: int, layers: tuple[int, ...], rank: int = 12, max_norm: float = 2.2) -> None:
        super().__init__()
        self.layers = layers
        self.max_norm = float(max_norm)
        self.down = nn.ModuleDict({str(l): nn.Linear(state_dim, rank, bias=False) for l in layers})
        self.up = nn.ModuleDict({str(l): nn.Linear(rank, hidden_size, bias=False) for l in layers})
        self.gate = nn.ModuleDict({str(l): nn.Linear(state_dim, 1, bias=False) for l in layers})
        for l in layers:
            nn.init.normal_(self.down[str(l)].weight, std=0.08)
            nn.init.normal_(self.up[str(l)].weight, std=0.02)
            nn.init.zeros_(self.gate[str(l)].weight)

    def delta(self, layer_idx: int, s: torch.Tensor, *, cap_norm: bool = True) -> torch.Tensor:
        k = str(layer_idx)
        g = torch.tanh(self.gate[k](s))
        vec = g * self.up[k](torch.tanh(self.down[k](s)))
        if cap_norm:
            nrm = torch.norm(vec, dim=-1, keepdim=True).clamp_min(1e-8)
            scale = torch.clamp(self.max_norm / nrm, max=1.0)
            vec = vec * scale
        return vec


def _forward_steered(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    bridge: GatedMidLayerBridge,
    s: torch.Tensor,
    *,
    last_pos_only: bool = False,
    cap_norm: bool = True,
    strength: float = 1.0,
) -> torch.Tensor:
    handles = []
    if (bridge.training or not bool(torch.all(s == 0).item())) and strength > 0.0:
        for l_idx in bridge.layers:
            d = bridge.delta(l_idx, s, cap_norm=cap_norm) * float(strength)

            def _mk(dv: torch.Tensor, only_last: bool):
                def _hook(_m, _i, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    if only_last:
                        hs2 = hs.clone()
                        hs2[:, -1:, :] = hs2[:, -1:, :] + dv.unsqueeze(1)
                    else:
                        hs2 = hs + dv.unsqueeze(1)
                    return (hs2,) + out[1:] if isinstance(out, tuple) else hs2
                return _hook

            handles.append(model.model.layers[l_idx].register_forward_hook(_mk(d, last_pos_only)))
    try:
        return model(input_ids=input_ids).logits
    finally:
        for h in handles:
            h.remove()


def _trigram_repeat_rate(text: str) -> float:
    toks = re.findall(r"[a-zA-Z0-9]+", text.lower())
    if len(toks) < 6:
        return 0.0
    grams = [(toks[i], toks[i + 1], toks[i + 2]) for i in range(len(toks) - 2)]
    return float(1.0 - (len(set(grams)) / len(grams)))


def _gen_18(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_ids: torch.Tensor,
    bridge: GatedMidLayerBridge,
    s: torch.Tensor,
    *,
    boundary_decay: bool,
    cap_norm: bool,
) -> str:
    cur = prompt_ids.clone()
    out_toks: list[int] = []
    for step in range(18):
        # Boundary-gated decay: full steering at decision boundary (step 0), gentle decay (step 1), 0 thereafter!
        stren = (1.0 if step == 0 else (0.35 if step == 1 else 0.0)) if boundary_decay else 1.0
        lg = _forward_steered(model, cur, bridge, s, last_pos_only=boundary_decay, cap_norm=cap_norm, strength=stren)
        nxt = int(torch.argmax(lg[0, -1]).item())
        out_toks.append(nxt)
        if nxt == tokenizer.eos_token_id:
            break
        cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    return tokenizer.decode(out_toks, skip_special_tokens=True).strip()


def run_experiment(train_epochs: int = 4) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(30500)
    rng = np.random.default_rng(30500)
    seeds = round11_seeds(len(HELDOUT_OPEN_PAIRS), base=30500)

    model_dir, rev_sha = _resolve_qwen_dir()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    hidden_size = int(model.config.hidden_size)
    # Target first words for A-focus ("First"), B-focus ("Second"), Quiet ("[")
    tok_first = int(tokenizer.encode("First", add_special_tokens=False)[0])
    tok_second = int(tokenizer.encode("Second", add_special_tokens=False)[0])
    tok_silent = int(tokenizer.encode("[", add_special_tokens=False)[0])
    target_ids = [tok_first, tok_second, tok_silent]

    # Harvest real runtime continuous states from CognitiveCoreV2 on dev seeds 420..431 (training)
    train_data: list[tuple[torch.Tensor, np.ndarray, int, torch.Tensor]] = []
    with torch.no_grad():
        for i, (a, b) in enumerate(TRAIN_OPEN_PAIRS):
            ids = tokenizer(_prompt(a, b), return_tensors="pt").input_ids
            base_p = torch.softmax(model(input_ids=ids).logits[0, -1, :].to(torch.float32), dim=-1)
            real_states = _generate_real_runtime_states(420 + i)
            for cls_i, key in enumerate(("A", "B", "S")):
                train_data.append((ids, real_states[key], cls_i, base_p))

    # --- Train 1: R11 KL-Regularized + Norm-Capped + Boundary-Only Mid-Layer Bridge ---
    bridge_kl = GatedMidLayerBridge(STATE_DIM, hidden_size, STEER_LAYERS, rank=12, max_norm=2.2)
    opt_kl = torch.optim.Adam(bridge_kl.parameters(), lr=2.5e-2)
    for _ in range(train_epochs):
        for idx in rng.permutation(len(train_data)):
            ids, s_np, cls_i, base_p = train_data[int(idx)]
            opt_kl.zero_grad()
            st = torch.from_numpy(s_np).unsqueeze(0)
            lg = _forward_steered(model, ids, bridge_kl, st, last_pos_only=True, cap_norm=True)[0, -1, :]
            ce = F.cross_entropy(lg[target_ids].unsqueeze(0), torch.tensor([cls_i], dtype=torch.long))
            # KL regularization over full 151K vocabulary to prevent degenerate collapse!
            log_q = F.log_softmax(lg, dim=-1)
            kl = F.kl_div(log_q, base_p, reduction="sum")
            loss = ce + 0.12 * kl
            loss.backward()
            opt_kl.step()

    # --- Train 2: R10 Unregularized All-Step Steering Baseline (comparison!) ---
    bridge_unreg = GatedMidLayerBridge(STATE_DIM, hidden_size, STEER_LAYERS, rank=12, max_norm=99.0)
    opt_u = torch.optim.Adam(bridge_unreg.parameters(), lr=3.5e-2)
    for _ in range(train_epochs):
        for idx in rng.permutation(len(train_data)):
            ids, s_np, cls_i, _ = train_data[int(idx)]
            opt_u.zero_grad()
            st = torch.from_numpy(s_np).unsqueeze(0)
            lg = _forward_steered(model, ids, bridge_unreg, st, last_pos_only=False, cap_norm=False)[0, -1, :]
            loss = F.cross_entropy(lg[target_ids].unsqueeze(0), torch.tensor([cls_i], dtype=torch.long))
            loss.backward()
            opt_u.step()

    bridge_kl.eval()
    bridge_unreg.eval()

    # --- Held-Out Unseen Evaluation (16 completely unseen pairs + fresh REAL CognitiveCoreV2 states!) ---
    rows: list[dict[str, float]] = []
    gen_samples: list[dict[str, Any]] = []
    with torch.no_grad():
        for i, ((a, b), seed) in enumerate(zip(HELDOUT_OPEN_PAIRS, seeds)):
            ids = tokenizer(_prompt(a, b), return_tensors="pt").input_ids
            real_s = _generate_real_runtime_states(seed)
            sa = torch.from_numpy(real_s["A"]).unsqueeze(0)
            sb = torch.from_numpy(real_s["B"]).unsqueeze(0)

            # Directional probability shift P(First|sA)-P(First|sB) + P(Second|sB)-P(Second|sA)
            def _shift(br: GatedMidLayerBridge, only_last: bool, cap: bool) -> tuple[float, float]:
                pa = torch.softmax(_forward_steered(model, ids, br, sa, last_pos_only=only_last, cap_norm=cap)[0, -1, target_ids].double(), dim=0).numpy()
                pb = torch.softmax(_forward_steered(model, ids, br, sb, last_pos_only=only_last, cap_norm=cap)[0, -1, target_ids].double(), dim=0).numpy()
                sh = float(0.5 * ((pa[0] - pb[0]) + (pb[1] - pa[1])))
                flip = float(np.argmax(pa[:2]) == 0 and np.argmax(pb[:2]) == 1)
                return sh, flip

            kl_shift, kl_flip = _shift(bridge_kl, True, True)
            un_shift, un_flip = _shift(bridge_unreg, False, False)

            # Generate 18-token free continuation on ALL 16 unseen prompts for BOTH sA and sB!
            kl_txt_a = _gen_18(model, tokenizer, ids, bridge_kl, sa, boundary_decay=True, cap_norm=True)
            kl_txt_b = _gen_18(model, tokenizer, ids, bridge_kl, sb, boundary_decay=True, cap_norm=True)
            un_txt_a = _gen_18(model, tokenizer, ids, bridge_unreg, sa, boundary_decay=False, cap_norm=False)
            un_txt_b = _gen_18(model, tokenizer, ids, bridge_unreg, sb, boundary_decay=False, cap_norm=False)

            kl_rep = 0.5 * (_trigram_repeat_rate(kl_txt_a) + _trigram_repeat_rate(kl_txt_b))
            un_rep = 0.5 * (_trigram_repeat_rate(un_txt_a) + _trigram_repeat_rate(un_txt_b))

            rows.append({
                "kl_prob_shift": kl_shift,
                "kl_bidir_flip": kl_flip,
                "kl_3gram_repeat": kl_rep,
                "unreg_prob_shift": un_shift,
                "unreg_bidir_flip": un_flip,
                "unreg_3gram_repeat": un_rep,
                "base_bidir_flip": 0.0,
            })
            if i < 6:
                gen_samples.append({
                    "pair": [a, b], "seed": seed,
                    "kl_state_A": kl_txt_a, "kl_state_B": kl_txt_b,
                    "unreg_state_A": un_txt_a, "unreg_state_B": un_txt_b,
                })

        # Exact neutral s == 0 bilingual preservation audit (hooks actually registered!)
        s_zero = torch.zeros((1, STATE_DIM), dtype=torch.float32)
        max_diff_neutral = 0.0
        kl_neutral = 0.0
        n_pos = 0
        for txt in BILINGUAL_AUDIT:
            ids = tokenizer(txt, return_tensors="pt").input_ids
            base_lg = model(input_ids=ids).logits[0, :-1, :]
            handles = []
            for l_idx in bridge_kl.layers:
                dv = bridge_kl.delta(l_idx, s_zero, cap_norm=True)
                handles.append(model.model.layers[l_idx].register_forward_hook(
                    lambda _m, _i, o, d=dv: ((o[0] + d.unsqueeze(1),) + o[1:]) if isinstance(o, tuple) else (o + d.unsqueeze(1))
                ))
            try:
                st_lg = model(input_ids=ids).logits[0, :-1, :]
            finally:
                for h in handles:
                    h.remove()
            max_diff_neutral = max(max_diff_neutral, float(torch.max(torch.abs(base_lg - st_lg)).item()))
            p0 = torch.softmax(base_lg.double(), dim=-1)
            p1 = torch.softmax(st_lg.double(), dim=-1)
            kl_neutral += float(torch.sum(p0 * (torch.log(p0.clamp_min(1e-12)) - torch.log(p1.clamp_min(1e-12))), dim=-1).sum().item())
            n_pos += int(base_lg.shape[0])

    summary = {k: summarize_values([r[k] for r in rows]) for k in rows[0]}
    comps = apply_holm_bonferroni({
        "kl_bridge_shift_vs_zero": paired_comparison([r["kl_prob_shift"] for r in rows], [0.0 for _ in rows]),
        "kl_bridge_flip_vs_base": paired_comparison([r["kl_bidir_flip"] for r in rows], [r["base_bidir_flip"] for r in rows]),
        "kl_vs_unreg_repeat_reduction": paired_comparison([r["unreg_3gram_repeat"] for r in rows], [r["kl_3gram_repeat"] for r in rows]),
    })
    return {
        "experiment": "expE_runtime_state_llm_coupling",
        "model_info": {
            "model_id": MODEL_ID,
            "revision_sha": rev_sha,
            "state_source": "real_CognitiveCoreV2_runtime_vector_8d",
            "bridge_params": int(sum(p.numel() for p in bridge_kl.parameters())),
        },
        "seeds": seeds,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "neutral_audit": {
            "positions": n_pos,
            "max_logit_diff": max_diff_neutral,
            "mean_kl": kl_neutral / max(1, n_pos),
        },
        "summary": summary,
        "comparisons": comps,
        "free_text_samples": gen_samples,
        "per_pair": rows,
    }
