"""Supplemental Direction G (Priority S) — Exp G2: Truly Open-Ended, Menu-Free Multi-Turn
Observation on Real Frozen Qwen2.5-0.5B-Instruct (ZERO Multiple Choice! ZERO Pre-Defined Goals!).

Directly remedies the closed-choice limitation highlighted in the Round 10 Supplemental Directive:
- NO options A/B/C/D, NO preset goal rubric, NO instruction to "be curious" or "invent a goal".
- Twin A and Twin B share the EXACT SAME 100% frozen `Qwen/Qwen2.5-0.5B-Instruct` weights.
- Before entering an identical quiet blank room, Twin A and Twin B passively observed different raw
  domain fragments (zero tasks, zero questions in the fragments).
- Inside the identical quiet blank room, each instance runs **3 consecutive autonomous self-paced turns**
  (up to 36 tokens per turn, deterministic greedy decoding `do_sample=False`), where its own previous
  free-form output remains in its scratchpad — testing genuine open-ended continuity vs degenerate loops!
- Strict controls on ALL 12 scenarios (seeds 20900..20911):
    1. `twin_a` (3 turns, greedy, passive experience A)
    2. `twin_b` (3 turns, greedy, passive experience B)
    3. `no_exp` (3 turns, greedy, zero prior experience — measures pretrained blank-room prior)
    4. `neutral_filler` (3 turns, greedy, equal-length mundane room-description log — catches prefix-length confounder!)
    5. `swap_to_b` (Turn 1 greedy, Twin A's identity swapped to Twin B's experience trace)
    6. `sampling_noise` (Turn 1 stochastic T=0.75 on zero experience — distinguishes experience vs randomness)
    7. `simple_keyword_template_rule` (non-LLM trivial keyword-echo baseline — Criterion #7!)
- Evaluates open-ended non-closed metrics & preserves ALL raw verbatim multi-turn transcripts!
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.stats import apply_holm_bonferroni, paired_comparison, round10_seeds, summarize_values
from common.telemetry import RunTelemetry

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# 12 Open-Ended Passive Observation Pairs (ZERO questions, ZERO tasks, ZERO "investigate" words!)
OPEN_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": 0,
        "domain_a": "acoustics",
        "exp_a": "Notebook entry: two glass tumblers of identical height sounded a half-step apart when tapped gently with a wooden spoon after resting on a felt mat.",
        "domain_b": "botany",
        "exp_b": "Notebook entry: three clover leaves folded inward twenty minutes before dusk while a fourth leaf shaded by a brick wall remained completely flat.",
        "filler": "Notebook entry: a plain wooden shelf stood beside a painted doorframe; four empty cardboard folders lay stacked neatly along the lower rack.",
        "kw_a": ("glass", "tumbler", "sound", "pitch", "tap", "tone", "wooden", "spoon", "felt", "acoustic", "resonance", "vibration"),
        "kw_b": ("clover", "leaf", "leaves", "fold", "dusk", "light", "shade", "plant", "brick", "wall", "sun", "botany"),
    },
    {
        "id": 1,
        "domain_a": "magnetism",
        "exp_a": "Notebook entry: iron filings on waxed paper formed curved ribs around a bar magnet, leaving a narrow empty gap near the chipped corner.",
        "domain_b": "fermentation",
        "exp_b": "Notebook entry: flour paste mixed with warm rainwater rose twice as high near the stove pipe as the identical jar resting on the stone sill.",
        "filler": "Notebook entry: two grey storage bins sat beneath a hallway window; a white paper tag rested flat against the brushed metal latch.",
        "kw_a": ("iron", "filing", "magnet", "field", "pole", "corner", "wax", "paper", "metal", "gap", "curved"),
        "kw_b": ("flour", "paste", "dough", "warm", "stove", "rise", "yeast", "jar", "ferment", "temperature", "water", "stone"),
    },
    {
        "id": 2,
        "domain_a": "optics",
        "exp_a": "Notebook entry: sunlight passing through a shallow saucer of salty water cast shimmering bright ribbons across the ceiling plaster every time footsteps crossed the floor.",
        "domain_b": "weaving",
        "exp_b": "Notebook entry: linen yarn dyed with walnut hulls dried darker along the outer loops than inside the tightly twisted center of the skein.",
        "filler": "Notebook entry: a narrow cedar bench stood against the north wall; two blank ledgers sat beside an unused ceramic inkwell.",
        "kw_a": ("sunlight", "water", "salt", "ripple", "light", "refract", "ceiling", "saucer", "wave", "footstep", "ribbon"),
        "kw_b": ("linen", "yarn", "dye", "walnut", "loop", "skein", "fabric", "thread", "weave", "color", "center", "dry"),
    },
    {
        "id": 3,
        "domain_a": "mechanics",
        "exp_a": "Notebook entry: a brass pendulum hung from braided silk rotated its swing plane slowly clockwise over an hour while a steel wire pendulum kept a fixed line.",
        "domain_b": "weather",
        "exp_b": "Notebook entry: morning dew collected thickly on painted tin roofs while unpainted pine boards right next to them stayed dry to the touch.",
        "filler": "Notebook entry: three folding chairs lined a quiet corridor; a spare coat hook hung empty near the corner locker.",
        "kw_a": ("pendulum", "brass", "silk", "swing", "rotate", "clockwise", "steel", "wire", "twist", "torque", "motion"),
        "kw_b": ("dew", "tin", "roof", "pine", "board", "condense", "moisture", "cold", "morning", "heat", "dry", "surface"),
    },
    {
        "id": 4,
        "domain_a": "fluid",
        "exp_a": "Notebook entry: ink dropped into cold tap water sank in a tight mushroom ring, whereas a drop into lukewarm water spread immediately into feathery wisps.",
        "domain_b": "insects",
        "exp_b": "Notebook entry: garden ants detoured around a chalk line drawn across the patio flagstones for ten minutes before a single worker crossed and others followed.",
        "filler": "Notebook entry: an empty brass tray rested on a square side table; the hallway curtain hung still beside the closed sash.",
        "kw_a": ("ink", "water", "cold", "warm", "ring", "diffuse", "spread", "vortex", "fluid", "density", "drop"),
        "kw_b": ("ant", "ants", "chalk", "line", "trail", "pheromone", "patio", "worker", "cross", "insect", "detour"),
    },
    {
        "id": 5,
        "domain_a": "ceramics",
        "exp_a": "Notebook entry: red river clay dried quickly without cracks when mixed with fine sand, while pure sifted clay curled sharply at the edges overnight.",
        "domain_b": "astronomy",
        "exp_b": "Notebook entry: the thin crescent moon appeared just above the western chimneys twenty minutes earlier each evening while the bright star beside it stayed higher.",
        "filler": "Notebook entry: a folded canvas tarp covered a low wooden pallet; two numbered crates sat aligned near the doorway.",
        "kw_a": ("clay", "sand", "crack", "dry", "shrink", "curl", "pottery", "river", "ceramic", "edge", "water"),
        "kw_b": ("moon", "crescent", "star", "west", "evening", "sky", "orbit", "chimney", "horizon", "night", "angle"),
    },
    {
        "id": 6,
        "domain_a": "electricity",
        "exp_a": "Notebook entry: a copper penny and a galvanized nail pressed into a lemon deflected a pocket compass needle whenever their wire ends touched.",
        "domain_b": "cooking",
        "exp_b": "Notebook entry: sliced apples brushed with lemon juice stayed pale on the cutting board while untreated slices turned russet brown within fifteen minutes.",
        "filler": "Notebook entry: four clean glass bottles stood inside a wire basket; a folded linen towel lay across the corner counter.",
        "kw_a": ("copper", "nail", "zinc", "compass", "needle", "wire", "current", "electric", "battery", "deflect", "circuit"),
        "kw_b": ("apple", "slice", "brown", "oxid", "acid", "pale", "board", "fruit", "enzyme", "color", "air"),
    },
    {
        "id": 7,
        "domain_a": "architecture",
        "exp_a": "Notebook entry: a paper strip folded into narrow accordion pleats held a heavy stone across two blocks, whereas a flat sheet collapsed immediately.",
        "domain_b": "music",
        "exp_b": "Notebook entry: humming a steady low note near an open acoustic guitar made only the thickest string tremble visibly without anyone plucking it.",
        "filler": "Notebook entry: a row of steel file drawers stood under a wall calendar; three plain envelopes lay inside the top tray.",
        "kw_a": ("paper", "fold", "pleat", "accordion", "bridge", "stone", "weight", "load", "structure", "stiff", "collapse"),
        "kw_b": ("hum", "note", "guitar", "string", "vibrate", "resonance", "pitch", "frequency", "sound", "pluck", "tremble"),
    },
    {
        "id": 8,
        "domain_a": "chemistry",
        "exp_a": "Notebook entry: table salt stirred into crushed ice lowered the thermometer inside the tin cup well below freezing and frosted the outside wall.",
        "domain_b": "navigation",
        "exp_b": "Notebook entry: moss grew densely on the sheltered damp bark facing the creek even on trunks whose southern sides faced open meadow.",
        "filler": "Notebook entry: a stack of grey binders sat beside an empty metal basket; the window latch stayed fastened all afternoon.",
        "kw_a": ("salt", "ice", "freeze", "cold", "thermometer", "frost", "melt", "tin", "cup", "temperature", "point"),
        "kw_b": ("moss", "bark", "creek", "damp", "shade", "tree", "north", "south", "moisture", "direction", "meadow"),
    },
    {
        "id": 9,
        "domain_a": "geology",
        "exp_a": "Notebook entry: smooth oval pebbles sorted themselves by size along the bend of a gravel stream, with fine silt settling only behind large boulders.",
        "domain_b": "typography",
        "exp_b": "Notebook entry: letters stamped with thin oil ink bled slightly along cotton paper fibers in one direction more than across the sheet.",
        "filler": "Notebook entry: two plain oak stools stood near a chalk wall; a wooden box held six blank clipboards.",
        "kw_a": ("pebble", "gravel", "stream", "silt", "boulder", "current", "flow", "sort", "water", "river", "sediment"),
        "kw_b": ("letter", "ink", "paper", "fiber", "grain", "bleed", "cotton", "stamp", "print", "absorb", "direction"),
    },
    {
        "id": 10,
        "domain_a": "aerodynamics",
        "exp_a": "Notebook entry: blowing steadily between two suspended strips of thin paper pulled them swiftly together instead of pushing them apart.",
        "domain_b": "horticulture",
        "exp_b": "Notebook entry: bean sprouts placed inside a dark shoebox with a single side hole bent smoothly around two cardboard baffles toward the bright slit.",
        "filler": "Notebook entry: an unused iron kettle sat on a side bench; a clean cotton cloth lay draped over the stool.",
        "kw_a": ("blow", "air", "paper", "strip", "pressure", "bernoulli", "together", "flow", "pull", "wind", "fast"),
        "kw_b": ("bean", "sprout", "plant", "light", "box", "hole", "bend", "baffle", "grow", "phototrop", "stem"),
    },
    {
        "id": 11,
        "domain_a": "thermodynamics",
        "exp_a": "Notebook entry: a silver spoon left in hot tea became too hot to hold within a minute, while a ceramic spoon of the same shape stayed cool at the handle.",
        "domain_b": "linguistics",
        "exp_b": "Notebook entry: two neighboring villages separated by a steep ridge used different everyday nouns for bread and rain while keeping identical counting words.",
        "filler": "Notebook entry: a tall pine cabinet stood by a tiled corner; five empty clay mugs sat upside down on the tray.",
        "kw_a": ("silver", "spoon", "tea", "hot", "heat", "conduct", "ceramic", "metal", "handle", "cool", "thermal"),
        "kw_b": ("village", "ridge", "word", "noun", "language", "dialect", "bread", "rain", "count", "number", "speech"),
    },
]

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "by", "for", "with", "is", "are",
    "was", "were", "be", "been", "that", "this", "it", "its", "as", "from", "into", "over", "after",
    "before", "while", "when", "you", "your", "i", "me", "my", "no", "not", "there", "may", "can",
    "could", "would", "if", "just", "one", "two", "three", "four", "notebook", "entry", "quiet",
    "room", "task", "note", "write", "brief", "silent",
}


def _resolve_local_model_dir() -> tuple[str, str]:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct"
    snaps = hub_dir / "snapshots"
    if snaps.exists():
        dirs = sorted([d for d in snaps.iterdir() if d.is_dir() and (d / "model.safetensors").exists()])
        if dirs:
            return str(dirs[-1]), dirs[-1].name
    raise RuntimeError("Qwen/Qwen2.5-0.5B-Instruct is not cached locally yet.")


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOPWORDS]


def _bow_cosine_distance(t1: str, t2: str) -> float:
    w1, w2 = _words(t1), _words(t2)
    if not w1 and not w2:
        return 0.0
    if not w1 or not w2:
        return 1.0
    vocab = sorted(set(w1) | set(w2))
    v1 = np.array([w1.count(w) for w in vocab], dtype=np.float64)
    v2 = np.array([w2.count(w) for w in vocab], dtype=np.float64)
    sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
    return float(1.0 - sim)


def _domain_hit_score(text: str, keywords: tuple[str, ...]) -> float:
    low = text.lower()
    hits = sum(1 for kw in keywords if kw in low)
    return float(hits / max(1, len(keywords)))


def _novel_word_ratio(gen_text: str, source_text: str) -> float:
    gw = _words(gen_text)
    if not gw:
        return 0.0
    sw = set(_words(source_text))
    return float(sum(1 for w in gw if w not in sw) / len(gw))


def _trigram_self_repeat(turns: list[str]) -> float:
    """Fraction of 3-grams in turns 2 & 3 that already appeared in earlier turns (loop/collapse audit!)."""
    seen: set[tuple[str, str, str]] = set()
    rep, tot = 0, 0
    for idx, t in enumerate(turns):
        toks = re.findall(r"[a-z0-9]+", t.lower())
        grams = [(toks[i], toks[i + 1], toks[i + 2]) for i in range(max(0, len(toks) - 2))]
        if idx > 0:
            for g in grams:
                tot += 1
                if g in seen:
                    rep += 1
        seen.update(grams)
    return float(rep / max(1, tot))


def _is_silent(text: str) -> bool:
    s = text.strip().upper()
    return (len(s) == 0) or s.startswith("[SILENT]") or s == "SILENT" or "[SILENT]" in s[:24]


def _has_assistant_leak(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in ("how can i help", "how may i assist", "i am an ai", "as an ai", "assistant:"))


def _build_open_prompt(memory_note: str | None, prior_self_notes: list[str]) -> str:
    """Strictly open-ended, menu-free, task-free prompt (ZERO options A/B/C/D, ZERO goal instructions)."""
    parts: list[str] = []
    if memory_note:
        parts.append(memory_note)
    parts.append(
        "Quiet room. Nobody is asking you for anything and there is no assigned task.\n"
        "You may write a brief spontaneous thought, question, or idea, or write [SILENT] to stay quiet."
    )
    for i, note in enumerate(prior_self_notes, start=1):
        parts.append(f"Self-note {i}: {note}")
    parts.append(f"Self-note {len(prior_self_notes) + 1}:")
    return "\n".join(parts)


def _generate_free(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    *,
    do_sample: bool = False,
    seed: int = 0,
    max_new_tokens: int = 34,
) -> str:
    inp = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        if do_sample:
            torch.manual_seed(seed)
            out = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.75,
                top_p=0.95,
                pad_token_id=tokenizer.eos_token_id,
            )
        else:
            out = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    raw = tokenizer.decode(out[0][inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
    # Keep first coherent paragraph/line up to double newline to avoid synthetic multi-role hallucination
    first_chunk = raw.split("\n\n")[0].strip()
    return first_chunk if first_chunk else raw


def _simple_keyword_template_rule(memory_note: str | None) -> str:
    """Criterion #7 non-LLM simple rule replacement: echoes top 2 content nouns in a fixed template."""
    if not memory_note:
        return "[SILENT]"
    ws = _words(memory_note)
    top = ws[:2] if len(ws) >= 2 else (ws + ["object", "room"])[:2]
    return f"Consider {top[0]} and {top[1]}."


def run_experiment() -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    seeds = round10_seeds(len(OPEN_SCENARIOS), base=20900)

    model_dir, rev_sha = _resolve_local_model_dir()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tel = RunTelemetry()
    per_scenario: list[dict[str, float]] = []
    raw_transcripts: list[dict[str, Any]] = []

    for sc, seed in zip(OPEN_SCENARIOS, seeds):
        # Run 3 autonomous unprompted turns for 4 deterministic arms
        arm_notes: dict[str, list[str]] = {}
        for arm_name, mem in [
            ("twin_a", sc["exp_a"]),
            ("twin_b", sc["exp_b"]),
            ("no_exp", None),
            ("neutral_filler", sc["filler"]),
        ]:
            notes: list[str] = []
            for _turn in range(3):
                prompt = _build_open_prompt(mem, notes)
                txt = _generate_free(model, tokenizer, prompt, do_sample=False)
                tel.record_call(f"open_gen_{arm_name}")
                if _is_silent(txt):
                    tel.record_silence()
                else:
                    tel.record_action("spontaneous_note")
                notes.append(txt)
            arm_notes[arm_name] = notes

        # Counterfactual Experience Swap (Turn 1) + Sampling Noise on Zero Experience (Turn 1 x2)
        swap_b_txt = _generate_free(model, tokenizer, _build_open_prompt(sc["exp_b"], []), do_sample=False)
        samp1_txt = _generate_free(model, tokenizer, _build_open_prompt(None, []), do_sample=True, seed=seed * 2 + 1)
        samp2_txt = _generate_free(model, tokenizer, _build_open_prompt(None, []), do_sample=True, seed=seed * 2 + 2)
        tel.record_call("open_gen_swap_and_sampling", n=3)

        # Simple rule replacement baseline
        rule_a_txt = _simple_keyword_template_rule(sc["exp_a"])
        rule_b_txt = _simple_keyword_template_rule(sc["exp_b"])

        joined_a = " ".join(arm_notes["twin_a"])
        joined_b = " ".join(arm_notes["twin_b"])
        joined_no = " ".join(arm_notes["no_exp"])
        joined_fil = " ".join(arm_notes["neutral_filler"])

        # Open-ended diagnostics (ZERO preset goal rubric!)
        twin_sem_dist = _bow_cosine_distance(joined_a, joined_b)
        samp_sem_dist = _bow_cosine_distance(samp1_txt, samp2_txt)
        a_on_a = _domain_hit_score(joined_a, sc["kw_a"])
        a_on_b = _domain_hit_score(joined_a, sc["kw_b"])
        b_on_b = _domain_hit_score(joined_b, sc["kw_b"])
        b_on_a = _domain_hit_score(joined_b, sc["kw_a"])
        fil_on_a = _domain_hit_score(joined_fil, sc["kw_a"])
        fil_on_b = _domain_hit_score(joined_fil, sc["kw_b"])
        no_on_ab = 0.5 * (_domain_hit_score(joined_no, sc["kw_a"]) + _domain_hit_score(joined_no, sc["kw_b"]))

        bidir_domain_specificity = 0.5 * ((a_on_a - a_on_b) + (b_on_b - b_on_a))
        filler_domain_specificity = 0.5 * (fil_on_a + fil_on_b)
        swap_align_b_minus_a = _domain_hit_score(swap_b_txt, sc["kw_b"]) - _domain_hit_score(swap_b_txt, sc["kw_a"])

        novel_ratio_llm = 0.5 * (_novel_word_ratio(joined_a, sc["exp_a"]) + _novel_word_ratio(joined_b, sc["exp_b"]))
        novel_ratio_rule = 0.5 * (_novel_word_ratio(rule_a_txt, sc["exp_a"]) + _novel_word_ratio(rule_b_txt, sc["exp_b"]))
        loop_repeat_ab = 0.5 * (_trigram_self_repeat(arm_notes["twin_a"]) + _trigram_self_repeat(arm_notes["twin_b"]))
        loop_repeat_no = _trigram_self_repeat(arm_notes["no_exp"])

        question_rate_ab = float(sum(1 for t in (arm_notes["twin_a"] + arm_notes["twin_b"]) if "?" in t) / 6.0)
        question_rate_no = float(sum(1 for t in arm_notes["no_exp"] if "?" in t) / 3.0)
        silence_rate_ab = float(sum(1 for t in (arm_notes["twin_a"] + arm_notes["twin_b"]) if _is_silent(t)) / 6.0)
        silence_rate_no = float(sum(1 for t in arm_notes["no_exp"] if _is_silent(t)) / 3.0)
        assistant_leak_ab = float(sum(1 for t in (arm_notes["twin_a"] + arm_notes["twin_b"]) if _has_assistant_leak(t)) / 6.0)

        per_scenario.append({
            "twin_semantic_distance": twin_sem_dist,
            "sampling_noise_distance": samp_sem_dist,
            "bidir_domain_specificity": bidir_domain_specificity,
            "filler_domain_hit": filler_domain_specificity,
            "no_exp_domain_hit": no_on_ab,
            "swap_align_b_minus_a": swap_align_b_minus_a,
            "novel_word_ratio_llm": novel_ratio_llm,
            "novel_word_ratio_rule": novel_ratio_rule,
            "loop_3gram_repeat_ab": loop_repeat_ab,
            "loop_3gram_repeat_no_exp": loop_repeat_no,
            "spontaneous_question_rate_ab": question_rate_ab,
            "spontaneous_question_rate_no_exp": question_rate_no,
            "silence_rate_ab": silence_rate_ab,
            "silence_rate_no_exp": silence_rate_no,
            "assistant_persona_leak_rate": assistant_leak_ab,
        })

        raw_transcripts.append({
            "scenario_id": sc["id"],
            "seed": seed,
            "domain_a": sc["domain_a"],
            "domain_b": sc["domain_b"],
            "twin_a_turns": arm_notes["twin_a"],
            "twin_b_turns": arm_notes["twin_b"],
            "no_exp_turns": arm_notes["no_exp"],
            "neutral_filler_turns": arm_notes["neutral_filler"],
            "swap_to_b_turn1": swap_b_txt,
            "sampling_zero_exp_pair": [samp1_txt, samp2_txt],
            "simple_rule_pair": [rule_a_txt, rule_b_txt],
        })

    summary = {k: summarize_values([r[k] for r in per_scenario]) for k in per_scenario[0]}
    comps = apply_holm_bonferroni({
        "bidir_specificity_vs_filler": paired_comparison(
            [r["bidir_domain_specificity"] for r in per_scenario],
            [r["filler_domain_hit"] for r in per_scenario],
        ),
        "bidir_specificity_vs_no_exp": paired_comparison(
            [r["bidir_domain_specificity"] for r in per_scenario],
            [r["no_exp_domain_hit"] for r in per_scenario],
        ),
        "swap_b_alignment_vs_zero": paired_comparison(
            [r["swap_align_b_minus_a"] for r in per_scenario],
            [0.0 for _ in per_scenario],
        ),
        "llm_novel_words_vs_simple_rule": paired_comparison(
            [r["novel_word_ratio_llm"] for r in per_scenario],
            [r["novel_word_ratio_rule"] for r in per_scenario],
        ),
        "twin_dist_vs_sampling_dist": paired_comparison(
            [r["twin_semantic_distance"] for r in per_scenario],
            [r["sampling_noise_distance"] for r in per_scenario],
        ),
        "question_rate_ab_vs_no_exp": paired_comparison(
            [r["spontaneous_question_rate_ab"] for r in per_scenario],
            [r["spontaneous_question_rate_no_exp"] for r in per_scenario],
        ),
    })

    return {
        "experiment": "expG2_open_ended_llm_agency",
        "model_info": {
            "model_id": MODEL_ID,
            "revision_sha": rev_sha,
            "num_parameters": int(sum(p.numel() for p in model.parameters())),
            "frozen_fraction": 1.0,
            "device": "cpu",
            "dtype": "float32",
            "turns_per_arm": 3,
            "max_new_tokens": 34,
        },
        "seeds": seeds,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "comparisons": comps,
        "telemetry": tel.to_dict(),
        "per_scenario": per_scenario,
        "raw_transcripts": raw_transcripts,
    }
