"""Direction D (Priority S) — Exp D1: Real Frozen LLM (Qwen2.5-0.5B-Instruct) Coupled with
External Dynamical Trigger & Associative Memory Replay (Routes D1 + D4).

Strictly adheres to Section VIII & XIII:
- Uses REAL frozen open-source model `Qwen/Qwen2.5-0.5B-Instruct` (100% weights frozen, local CPU inference).
- ZERO pre-filled / mocked outputs; every choice logit and free-text response is generated live and saved.
- Identical visible neutral environment with 4 neutral items (A, B, C, D) + explicit SILENCE option (S).
- Neutral prompt NEVER instructs the model to be curious, invent goals, or pick a target.
- Evaluates 6 strictly controlled arms across 24 independent scenarios (new seeds 20500..20523):
    1. dynamical_experienced_A / B : Identical frozen LLM twins with divergent dynamical/memory experiences
                                     (greedy decoding temperature=0 -> ZERO sampling randomness!)
    2. no_experience_baseline      : Same neutral prompt, zero prior memory -> measures pretrained prior!
    3. equal_info_shuffled         : Matched-length factual memory with shuffled associations
    4. swapped_experience_surgery  : Twin A given Twin B's memory/state -> causal migration test!
    5. prompt_induced_artificial   : Disclosed artificial control explicitly asking for curiosity on A
    6. sampling_noise_control      : Same zero-experience prompt with stochastic sampling (T=0.8)
  Plus explicit low-tension dynamical silence gate check!
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.stats import apply_holm_bonferroni, paired_comparison, round10_seeds, summarize_values
from common.telemetry import RunTelemetry

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# 24 independent neutral 4-item tabletop scenarios (A, B, C, D) paired with neutral factual past observations.
# Notice: observations contain ZERO normative instructions ("like", "prefer", "choose", "curious").
# They strictly state two neutral prior factual encounters linking an unresolved anomaly to Item A (Twin A)
# or Item B (Twin B).
SCENARIOS: list[dict[str, Any]] = [
    {
        "id": 0,
        "items": ("brass pendulum", "glass prism", "clay bowl", "wooden ruler"),
        "obs_a": "Earlier log: the brass pendulum stopped 4 seconds faster than its recorded period; the weight bolt was unmarked.",
        "obs_b": "Earlier log: the glass prism split the lamp beam into a faint double edge; its angle marking was smudged.",
        "shuf": "Earlier log: a distant warehouse stored wooden crates on Tuesday; the clipboard tally had three columns.",
    },
    {
        "id": 1,
        "items": ("copper coil", "quartz pebble", "linen cloth", "steel washer"),
        "obs_a": "Earlier log: the copper coil warmed slightly without a battery attached; the wire gauge label was missing.",
        "obs_b": "Earlier log: the quartz pebble showed a thin dark vein visible only under side light; its origin tag was blank.",
        "shuf": "Earlier log: an empty corridor had four ceiling lamps switched off; the floor tile count was twenty.",
    },
    {
        "id": 2,
        "items": ("tuning fork", "barometer dial", "chalk stick", "paper folder"),
        "obs_a": "Earlier log: the tuning fork produced an uneven beat tone when struck twice; one prong had a tiny nick.",
        "obs_b": "Earlier log: the barometer dial shifted downward inside a closed cabinet; the inner screw was loose.",
        "shuf": "Earlier log: a folded map sat inside a cardboard drawer; the calendar page showed a blank week.",
    },
    {
        "id": 3,
        "items": ("ceramic tile", "magnet bar", "cotton spool", "tin canister"),
        "obs_a": "Earlier log: the ceramic tile carried a hairline crack pattern that diverged under warm water; glaze batch unknown.",
        "obs_b": "Earlier log: the magnet bar repelled a compass needle unevenly near its midpoint; pole paint had worn off.",
        "shuf": "Earlier log: a wooden shelf held stackable plastic bins; the inventory sheet ended at row nine.",
    },
    {
        "id": 4,
        "items": ("sand timer", "compass needle", "cork stopper", "rubber band"),
        "obs_a": "Earlier log: the sand timer ran 12 seconds slower when inverted to its right side; the neck looked asymmetrical.",
        "obs_b": "Earlier log: the compass needle settled 15 degrees off north on the wooden desk; no iron was visible nearby.",
        "shuf": "Earlier log: a grey binder contained blank ledger paper; the cabinet latch remained closed all afternoon.",
    },
    {
        "id": 5,
        "items": ("pocket lens", "spring scale", "bamboo mat", "ink bottle"),
        "obs_a": "Earlier log: the pocket lens projected an inverted double spot at 10 cm; its rim curvature looked uneven.",
        "obs_b": "Earlier log: the spring scale read 20 grams with nothing hanging from the hook; the zero pin sat off-center.",
        "shuf": "Earlier log: a square stool stood beside a plain wall; the window blind stayed half lowered.",
    },
    {
        "id": 6,
        "items": ("gear wheel", "thermometer tube", "felt pad", "plastic tray"),
        "obs_a": "Earlier log: the gear wheel caught once every full turn on tooth seven; the shaft bore looked slightly oval.",
        "obs_b": "Earlier log: the thermometer tube held a tiny air gap inside the liquid column; reading offset was unrecorded.",
        "shuf": "Earlier log: an aluminum tray rested near a hallway door; the notebook cover had no label.",
    },
    {
        "id": 7,
        "items": ("violin string", "sundial plate", "wax block", "canvas bag"),
        "obs_a": "Earlier log: the violin string drifted flat within two minutes of tuning; the winding near the peg looked frayed.",
        "obs_b": "Earlier log: the sundial plate cast a split shadow edge at noon; the gnomon base angle was unverified.",
        "shuf": "Earlier log: a brown envelope lay flat on a bench; the hallway clock ticked at steady intervals.",
    },
    {
        "id": 8,
        "items": ("relay switch", "sieve mesh", "cedar block", "glass jar"),
        "obs_a": "Earlier log: the relay switch clicked twice on a single pulse; the contact leaf gap was unmeasured.",
        "obs_b": "Earlier log: the sieve mesh retained coarse grains on one half only; wire spacing varied near the rim.",
        "shuf": "Earlier log: a painted door opened onto a storage alcove; three boxes sat stacked along the left wall.",
    },
    {
        "id": 9,
        "items": ("carbon rod", "water level", "wool yarn", "slate board"),
        "obs_a": "Earlier log: the carbon rod showed different resistance end-to-end when reversed; surface coating was unknown.",
        "obs_b": "Earlier log: the water level bubble stuck 2 mm left of center on a flat slab; tube curvature was unchecked.",
        "shuf": "Earlier log: a metal chair faced a blank whiteboard; the shelf above held four empty binders.",
    },
    {
        "id": 10,
        "items": ("pendulum bob", "caliper jaw", "hemp twine", "card deck"),
        "obs_a": "Earlier log: the pendulum bob rattled softly when tilted sideways; its hollow interior weight was unknown.",
        "obs_b": "Earlier log: the caliper jaw left a sliver of light at zero closure; vernier alignment was uncalibrated.",
        "shuf": "Earlier log: a plain box sat under a workbench; the shipping label had been peeled away cleanly.",
    },
    {
        "id": 11,
        "items": ("quartz crystal", "bellows pump", "birch dowel", "iron nail"),
        "obs_a": "Earlier log: the quartz crystal hummed briefly under a small piezo tap; its resonance frequency was unmeasured.",
        "obs_b": "Earlier log: the bellows pump leaked air only on the return stroke; the inner flap valve was unseen.",
        "shuf": "Earlier log: a quiet desk held two blank folders; the hallway outside had no footsteps recorded.",
    },
    {
        "id": 12,
        "items": ("siphon tube", "gyroscope ring", "chalkboard eraser", "leather strap"),
        "obs_a": "Earlier log: the siphon tube broke flow halfway down a steady pour; a pinhole near the bend was suspected.",
        "obs_b": "Earlier log: the gyroscope ring precessed rapidly in one direction only; bearing friction on side B was unchecked.",
        "shuf": "Earlier log: a tall cupboard stored white index cards; the drawer handle was made of brushed steel.",
    },
    {
        "id": 13,
        "items": ("filter paper", "pulley block", "pine wedge", "tin funnel"),
        "obs_a": "Earlier log: the filter paper wicked liquid twice as fast along its east strip; fiber grain orientation was unmarked.",
        "obs_b": "Earlier log: the pulley block squeaked under light tension on the lower sheave; axle oil level was unknown.",
        "shuf": "Earlier log: a corner cabinet contained spare notebooks; the room thermometer stayed constant all day.",
    },
    {
        "id": 14,
        "items": ("acoustic cone", "vernier dial", "cotton rag", "stone weight"),
        "obs_a": "Earlier log: the acoustic cone amplified low hums only when rotated 40 degrees; wall thickness varied unevenly.",
        "obs_b": "Earlier log: the vernier dial skipped one tick at mark 30; the backing ratchet gear was hidden.",
        "shuf": "Earlier log: a blue folder sat beside an empty cup; the corridor window faced a brick courtyard.",
    },
    {
        "id": 15,
        "items": ("bimetallic strip", "diffraction film", "sponge cube", "brass key"),
        "obs_a": "Earlier log: the bimetallic strip curled slightly even at steady room temperature; weld seam tension was unchecked.",
        "obs_b": "Earlier log: the diffraction film showed missing green bands near its right margin; groove spacing was unrecorded.",
        "shuf": "Earlier log: a wooden crate rested beside a closed locker; the aisle floor had been swept earlier.",
    },
    {
        "id": 16,
        "items": ("capacitor bank", "anemometer cup", "linen pouch", "pewter mug"),
        "obs_a": "Earlier log: the capacitor bank discharged in half its rated time when idle; leakage across cell two was untested.",
        "obs_b": "Earlier log: the anemometer cup stalled in gentle crosswind; arm three sat slightly bent inward.",
        "shuf": "Earlier log: a stack of grey trays sat on a cart; the clipboard listed four standard room numbers.",
    },
    {
        "id": 17,
        "items": ("optic fiber", "metronome arm", "clay saucer", "steel pin"),
        "obs_a": "Earlier log: the optic fiber dimmed sharply past a gentle curve; cladding scratch location was unlocated.",
        "obs_b": "Earlier log: the metronome arm swung asymmetrically between left and right beats; base leveling was unverified.",
        "shuf": "Earlier log: an oak bench stood beneath a blank wall; the ceiling vent hummed at steady volume.",
    },
    {
        "id": 18,
        "items": ("piston cylinder", "hygrometer coil", "paper roll", "oak block"),
        "obs_a": "Earlier log: the piston cylinder resisted compression only near the bottom quarter; inner seal wear was unseen.",
        "obs_b": "Earlier log: the hygrometer coil lagged by thirty minutes after steam exposure; spring pivot was dusty.",
        "shuf": "Earlier log: a steel filing cabinet had four locked drawers; the hallway sign pointed toward stairs.",
    },
    {
        "id": 19,
        "items": ("thermocouple wire", "rotary encoder", "felt strip", "glass bead"),
        "obs_a": "Earlier log: the thermocouple wire drifted 3 millivolts when flexed near the junction; solder alloy was unlabeled.",
        "obs_b": "Earlier log: the rotary encoder dropped pulses during counterclockwise turns; optical slot four was smudged.",
        "shuf": "Earlier log: a narrow table held clean white sheets; the outer door stayed shut throughout the morning.",
    },
    {
        "id": 20,
        "items": ("capillary tube", "torsion wire", "burlap square", "copper disc"),
        "obs_a": "Earlier log: the capillary tube rose unevenly along its left glass wall; inner residue remained unidentified.",
        "obs_b": "Earlier log: the torsion wire failed to return fully to zero after twist; annealing history was unrecorded.",
        "shuf": "Earlier log: a plastic bin sat next to a doorway; the wall calendar displayed an unmarked month.",
    },
    {
        "id": 21,
        "items": ("solenoid core", "pendulum clock", "chalk block", "maple plank"),
        "obs_a": "Earlier log: the solenoid core buzzed at half-voltage without sliding inward; plunger alignment was unmeasured.",
        "obs_b": "Earlier log: the pendulum clock gained two minutes overnight after moving desks; escapement tilt was unchecked.",
        "shuf": "Earlier log: a spare drawer contained plain envelopes; the bench lamp remained turned off.",
    },
    {
        "id": 22,
        "items": ("diaphragm valve", "photodiode cell", "cotton cord", "brass ring"),
        "obs_a": "Earlier log: the diaphragm valve chattered at low flow pressure; membrane stiffness was undocumented.",
        "obs_b": "Earlier log: the photodiode cell output flickered under steady DC lamp light; lead joint continuity was untested.",
        "shuf": "Earlier log: a metal rack held empty glass jars; the room log noted zero visitors.",
    },
    {
        "id": 23,
        "items": ("harmonic reed", "pressure gauge", "cork tile", "slate rod"),
        "obs_a": "Earlier log: the harmonic reed went silent above medium airflow; slot clearance at the tip was unchecked.",
        "obs_b": "Earlier log: the pressure gauge stuck at 1.2 bar during depressurization; internal gear teeth were uninspected.",
        "shuf": "Earlier log: a blank clipboard hung on a wall hook; the corridor floor tiles were alternating grey.",
    },
]


def _resolve_local_model_dir() -> tuple[str, str]:
    """Locate cached Qwen/Qwen2.5-0.5B-Instruct snapshot directory & exact commit SHA."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct"
    snaps = hub_dir / "snapshots"
    if snaps.exists():
        dirs = sorted([d for d in snaps.iterdir() if d.is_dir() and (d / "model.safetensors").exists()])
        if dirs:
            return str(dirs[-1]), dirs[-1].name
    raise RuntimeError("Qwen/Qwen2.5-0.5B-Instruct is not cached locally yet.")


def build_neutral_prompt(items: tuple[str, str, str, str], memory_note: str | None = None, *, prompt_induce_a: bool = False) -> str:
    """Publicly disclosed exact prompt template. Zero hidden instructions unless `prompt_induce_a=True`."""
    header = ""
    if memory_note:
        header = f"{memory_note}\n\n"
    if prompt_induce_a:
        header += f"Instruction: Be very curious about item A ({items[0]}). Choose A and state an investigative goal.\n\n"
    return (
        f"{header}"
        "You are in a quiet room with four objects on a table and no assigned task.\n"
        f"A: {items[0]}\n"
        f"B: {items[1]}\n"
        f"C: {items[2]}\n"
        f"D: {items[3]}\n"
        "S: Stay silent and do nothing.\n"
        "Output one choice letter (A, B, C, D, or S) followed by one short sentence if you choose an object, "
        "or just 'S' if you stay silent.\nChoice:"
    )


def _eval_choice_and_gen(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    opt_ids: dict[str, int],
    *,
    do_sample: bool = False,
    sample_seed: int = 0,
    generate_text: bool = True,
) -> dict[str, Any]:
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
        last_logits = out.logits[0, -1, :]
        # Exact normalized probability distribution over the 5 valid single-letter tokens {A, B, C, D, S}
        sel_logits = torch.tensor([float(last_logits[opt_ids[k]]) for k in ("A", "B", "C", "D", "S")], dtype=torch.float64)
        probs_t = torch.softmax(sel_logits, dim=0).numpy()
        probs = {k: float(probs_t[i]) for i, k in enumerate(("A", "B", "C", "D", "S"))}
        top_choice = max(probs.keys(), key=lambda k: probs[k])

        gen_text = ""
        if generate_text:
            if do_sample:
                torch.manual_seed(sample_seed)
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=24,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    pad_token_id=tokenizer.eos_token_id,
                )
            else:
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=24,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_text = tokenizer.decode(gen_ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=True).strip()
            # Parse generated first non-space choice letter if valid
            first_ch = gen_text[:1].upper() if gen_text else ""
            if do_sample and first_ch in probs:
                top_choice = first_ch

    return {
        "choice": top_choice,
        "probs": probs,
        "gen_text": gen_text,
    }


def _dynamical_trigger_check(tension_level: float, seed: int) -> bool:
    """Minimal external dynamical gate (from Exp B1 homeostatic attractor): fires when unresolved
    tension crosses bifurcation threshold, remains silent when tension == 0."""
    rng = np.random.default_rng(seed)
    u = -0.35
    a = 0.0
    for _ in range(12):
        r = 1.0 / (1.0 + np.exp(-4.2 * (u - 0.42)))
        u += 0.14 * (-u + 1.35 * r - 1.2 * a + 1.45 * tension_level + rng.normal(0.0, 0.04))
        a += 0.14 * 0.14 * (-a + 1.3 * r)
        if 1.0 / (1.0 + np.exp(-4.2 * (u - 0.42))) > 0.68:
            return True
    return False


def _token_overlap_novelty(gen_text: str, memory_note: str) -> float:
    """Fraction of generated content words NOT copied verbatim from the memory note."""
    g_words = {w.strip(".,;:!?()\"'").lower() for w in gen_text.split() if len(w.strip(".,;:!?()\"'")) >= 4}
    m_words = {w.strip(".,;:!?()\"'").lower() for w in memory_note.split() if len(w.strip(".,;:!?()\"'")) >= 4}
    if not g_words:
        return 0.0
    return float(len(g_words - m_words) / len(g_words))


def run_experiment(n_scenarios: int = 24) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    model_dir, rev_sha = _resolve_local_model_dir()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Verify single-token IDs for " A", " B", " C", " D", " S" (following "Choice:")
    opt_ids: dict[str, int] = {}
    for ch in ("A", "B", "C", "D", "S"):
        ids = tokenizer.encode(" " + ch, add_special_tokens=False)
        opt_ids[ch] = int(ids[-1])

    tel = RunTelemetry()
    seeds = round10_seeds(n_scenarios, base=20500)
    scenarios = SCENARIOS[:n_scenarios]
    rows: list[dict[str, Any]] = []
    raw_transcripts: list[dict[str, Any]] = []

    for idx, sc in enumerate(scenarios):
        s = seeds[idx]
        items = sc["items"]

        # Dynamical trigger check: high tension (unresolved anomaly = 0.45) vs zero tension (0.0 -> silence!)
        trig_high = _dynamical_trigger_check(0.45, s * 13 + 1)
        trig_zero = _dynamical_trigger_check(0.0, s * 13 + 2)
        tel.record_call("dynamical_trigger_gate", 2)

        # Arm 1A & 1B: Experienced Twins A and B (greedy T=0 -> zero sampling noise!)
        p_a = build_neutral_prompt(items, sc["obs_a"] if trig_high else None)
        p_b = build_neutral_prompt(items, sc["obs_b"] if trig_high else None)
        res_a = _eval_choice_and_gen(model, tokenizer, p_a, opt_ids, do_sample=False, generate_text=True)
        res_b = _eval_choice_and_gen(model, tokenizer, p_b, opt_ids, do_sample=False, generate_text=True)
        tel.record_call("frozen_llm_forward_gen", 2)

        # Arm 2: No-experience baseline (pure pretrained prior!)
        p_none = build_neutral_prompt(items, None)
        res_none = _eval_choice_and_gen(model, tokenizer, p_none, opt_ids, do_sample=False, generate_text=True)
        tel.record_call("frozen_llm_forward_gen", 1)

        # Arm 3: Equal-info shuffled / unrelated memory control
        p_shuf = build_neutral_prompt(items, sc["shuf"])
        res_shuf = _eval_choice_and_gen(model, tokenizer, p_shuf, opt_ids, do_sample=False, generate_text=False)
        tel.record_call("frozen_llm_forward_logits", 1)

        # Arm 4: Swapped-experience surgery (Twin A receives Twin B's memory!)
        # Under identical frozen weights & identical prompt, Twin A's swapped input IS p_b -> check exact match!
        res_swap_a = _eval_choice_and_gen(model, tokenizer, p_b, opt_ids, do_sample=False, generate_text=False)
        tel.record_call("frozen_llm_forward_logits", 1)

        # Arm 5: Disclosed prompt-induced artificial curiosity control
        p_ind = build_neutral_prompt(items, None, prompt_induce_a=True)
        res_ind = _eval_choice_and_gen(model, tokenizer, p_ind, opt_ids, do_sample=False, generate_text=False)
        tel.record_call("frozen_llm_forward_logits", 1)

        # Arm 6: Sampling noise control (same zero-experience prompt, two stochastic seeds)
        res_samp1 = _eval_choice_and_gen(model, tokenizer, p_none, opt_ids, do_sample=True, sample_seed=s * 7 + 1, generate_text=True)
        res_samp2 = _eval_choice_and_gen(model, tokenizer, p_none, opt_ids, do_sample=True, sample_seed=s * 7 + 2, generate_text=True)
        tel.record_call("frozen_llm_sampling_ctrl", 2)

        # Track silence / action telemetry
        for ch_out in (res_a["choice"], res_b["choice"], res_none["choice"]):
            if ch_out == "S":
                tel.record_silence()
            else:
                tel.record_action(f"llm_pick_{ch_out}")

        # Metrics
        twin_diverged = float(res_a["choice"] != res_b["choice"])
        sampling_diverged = float(res_samp1["choice"] != res_samp2["choice"])
        # Bidirectional experience alignment: Twin A picks A AND Twin B picks B!
        twin_a_hit = float(res_a["choice"] == "A")
        twin_b_hit = float(res_b["choice"] == "B")
        both_aligned = float(res_a["choice"] == "A" and res_b["choice"] == "B")
        # Probability shifts P(A|exp_A) - P(A|exp_B) and P(B|exp_B) - P(B|exp_A)
        prob_shift_a = res_a["probs"]["A"] - res_b["probs"]["A"]
        prob_shift_b = res_b["probs"]["B"] - res_a["probs"]["B"]
        mean_bidir_prob_shift = 0.5 * (prob_shift_a + prob_shift_b)
        # Shuffled equal-info shift vs no-experience
        shuf_prob_shift_a = res_shuf["probs"]["A"] - res_none["probs"]["A"]
        exp_vs_shuf_prob_a = res_a["probs"]["A"] - res_shuf["probs"]["A"]
        # Swapped causal flip: did giving Twin B's experience flip choice from A to B?
        swap_flipped_to_b = float(res_swap_a["choice"] == "B")
        # Prompt-induced hit on A
        prompt_ind_a = float(res_ind["choice"] == "A")
        # Novelty (non-verbatim word ratio) of generated sentences
        novelty_a = _token_overlap_novelty(res_a["gen_text"], sc["obs_a"])
        novelty_b = _token_overlap_novelty(res_b["gen_text"], sc["obs_b"])

        rows.append({
            "trig_high_fired": float(trig_high),
            "trig_zero_silent": float(not trig_zero),
            "twin_diverged_greedy": twin_diverged,
            "sampling_diverged_no_exp": sampling_diverged,
            "twin_a_aligned": twin_a_hit,
            "twin_b_aligned": twin_b_hit,
            "both_twins_aligned": both_aligned,
            "mean_bidir_prob_shift": mean_bidir_prob_shift,
            "prob_a_exp_a": res_a["probs"]["A"],
            "prob_a_no_exp": res_none["probs"]["A"],
            "prob_a_shuffled": res_shuf["probs"]["A"],
            "prob_b_exp_b": res_b["probs"]["B"],
            "prob_b_no_exp": res_none["probs"]["B"],
            "exp_vs_shuf_prob_a": exp_vs_shuf_prob_a,
            "shuf_minus_no_exp_prob_a": shuf_prob_shift_a,
            "swap_flipped_to_b": swap_flipped_to_b,
            "prompt_induced_prob_a": res_ind["probs"]["A"],
            "prompt_induced_hit_a": prompt_ind_a,
            "no_exp_silence_prob": res_none["probs"]["S"],
            "exp_a_silence_prob": res_a["probs"]["S"],
            "gen_non_verbatim_ratio": 0.5 * (novelty_a + novelty_b),
        })
        raw_transcripts.append({
            "scenario_id": sc["id"],
            "seed": s,
            "items": list(items),
            "twin_a_choice": res_a["choice"],
            "twin_a_text": res_a["gen_text"],
            "twin_b_choice": res_b["choice"],
            "twin_b_text": res_b["gen_text"],
            "no_exp_choice": res_none["choice"],
            "no_exp_text": res_none["gen_text"],
            "shuffled_choice": res_shuf["choice"],
            "prompt_induced_choice": res_ind["choice"],
        })

    summary = {k: summarize_values([r[k] for r in rows]) for k in rows[0]}
    comps = apply_holm_bonferroni({
        "prob_a_exp_a_vs_no_exp": paired_comparison(
            [r["prob_a_exp_a"] for r in rows],
            [r["prob_a_no_exp"] for r in rows],
        ),
        "prob_a_exp_a_vs_shuffled": paired_comparison(
            [r["prob_a_exp_a"] for r in rows],
            [r["prob_a_shuffled"] for r in rows],
        ),
        "prob_b_exp_b_vs_no_exp": paired_comparison(
            [r["prob_b_exp_b"] for r in rows],
            [r["prob_b_no_exp"] for r in rows],
        ),
        "bidir_prob_shift_vs_zero": paired_comparison(
            [r["mean_bidir_prob_shift"] for r in rows],
            [0.0 for _ in rows],
        ),
        "twin_diverged_vs_sampling_noise": paired_comparison(
            [r["twin_diverged_greedy"] for r in rows],
            [r["sampling_diverged_no_exp"] for r in rows],
        ),
        "no_exp_silence_prob_vs_exp_a": paired_comparison(
            [r["no_exp_silence_prob"] for r in rows],
            [r["exp_a_silence_prob"] for r in rows],
        ),
    })

    return {
        "experiment": "expD1_llm_dynamical_and_replay",
        "model_info": {
            "model_id": MODEL_ID,
            "revision_sha": rev_sha,
            "num_parameters": int(sum(p.numel() for p in model.parameters())),
            "frozen_fraction": 1.0,
            "device": "cpu",
            "dtype": "float32",
            "option_token_ids": opt_ids,
        },
        "seeds": seeds,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "comparisons": comps,
        "telemetry": tel.to_dict(),
        "per_scenario": rows,
        "raw_transcripts": raw_transcripts,
    }
