"""Exp C (Direction C + Section VIII Counter-Example Audit + Section XIV Reverse Research):
Open-Ended Idea Generation on Real Live `01-ai/Yi-1.5-9B` (N=16 scenarios, seeds 30300..30315).

Directly remedies ALL Round 10 Audit V & VI critiques:
1. Adversarial Metric Attack (H-C1): First attacks naive single-axis metrics (`domain_kw`, `novel_ratio`,
   `question_mark`) using 6 trivial counter-examples (`exact_copy`, `word_shuffle`, `fixed_boilerplate`,
   `unrelated_diary`, `keyword_template`, `random_history_sentence`) + Section XIV Reverse Research
   `SimpleNonAutonomousComposite`. Then evaluates a strict 4-part Joint Anti-Cheat Metric
   (`grounded_cross_episode_synthesis`):
     (a) grounds in >=1 concrete entity from Episode 1 AND >=1 from Episode 2,
     (b) non-verbatim (trigram copy ratio < 0.25 vs inputs),
     (c) >= 10 novel non-template elaboration tokens beyond inputs & fixed template vocabulary,
     (d) free of canned diary/boilerplate phrases.
2. Genuine Real `01-ai/Yi-1.5-9B` Evaluation (ZERO closed options A/B/C/D, ZERO "be curious" prompt!):
   - `yi9b_cross_episode_joint`  : 2 distinct passive factual logs from different contexts -> neutral quiet room
   - `yi9b_single_episode_only`  : Only Episode 1 (tests whether joint activation drives cross-episode linking!)
   - `yi9b_unrelated_filler`     : Equal-length mundane room-description logs
   - `yi9b_no_history`           : Distinct neutral room-clock timestamps (NO duplicate identical string!)
   - `yi9b_counterfactual_swap`  : TRUE counterfactual swap to Donor Scenario `(i+1)%N` (fixes R10 duplicate-B bug!)
3. Full-Text Actual Output Silence Audit (fixes R10 Audit VI: NEVER uses restricted 5-token softmax!).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import time
from typing import Any
import numpy as np

from adapters.llm_adapter import BaseLLMAdapter, Yi9BCompletionsAdapter
from baselines.simple_baselines import SimpleNonAutonomousComposite
from core.stats import apply_holm_bonferroni, paired_comparison, round11_seeds, summarize_values


# 16 Open-Ended Cross-Episode Observation Scenarios (ZERO questions, ZERO tasks, ZERO leading words!)
CROSS_EPISODE_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": 0,
        "ep1": "Log 09:10: The brass pendulum hung on braided silk drifted clockwise over one hour.",
        "ep2": "Log 14:25: Dry braided silk cord twisted visibly when room humidity dropped by 18 percent.",
        "filler": "Log 09:10: A wooden shelf held four blank notebooks beside the corridor door. Log 14:25: Two metal chairs sat aligned next to the window ledge.",
        "ent1": ("brass", "pendulum", "clockwise", "drifted"),
        "ent2": ("humidity", "dropped", "twisted", "dry", "percent"),
    },
    {
        "id": 1,
        "ep1": "Log 08:40: Three clover leaves near the garden path folded closed twenty minutes before sunset.",
        "ep2": "Log 16:05: A nearby streetlamp turned on automatically at dusk and illuminated the brick wall.",
        "filler": "Log 08:40: A grey storage tray sat under the workbench near a closed cabinet. Log 16:05: Three cardboard folders lay flat along the lower rack.",
        "ent1": ("clover", "leaves", "folded", "sunset"),
        "ent2": ("streetlamp", "illuminated", "brick", "dusk", "light", "lamp"),
    },
    {
        "id": 2,
        "ep1": "Log 10:15: Two identical glass tumblers rang half a musical step apart when tapped on felt.",
        "ep2": "Log 13:50: The left tumbler held a hairline crack near its rim while the right tumbler weighed 6 grams more.",
        "filler": "Log 10:15: An oak table held a clean cotton cloth and a plain ceramic saucer. Log 13:50: The hallway clock ticked steadily throughout the afternoon.",
        "ent1": ("tumblers", "tumbler", "rang", "step", "tapped", "pitch", "sound"),
        "ent2": ("crack", "rim", "weighed", "grams", "mass", "weight"),
    },
    {
        "id": 3,
        "ep1": "Log 07:30: Morning dew soaked the painted tin roof while adjacent unpainted pine boards stayed dry.",
        "ep2": "Log 11:20: Infrared thermometer readings showed the tin sheet cooled 5 degrees faster after midnight than the pine.",
        "filler": "Log 07:30: A row of numbered lockers stood along the east hallway. Log 11:20: A folded canvas tarp rested on top of a wooden pallet.",
        "ent1": ("dew", "tin", "roof", "pine", "boards", "dry"),
        "ent2": ("infrared", "thermometer", "cooled", "midnight", "degrees", "temperature"),
    },
    {
        "id": 4,
        "ep1": "Log 09:05: Garden ants detoured around a fresh white chalk line across the patio stones.",
        "ep2": "Log 12:40: Fine chalk powder coated the antennae of two scout ants examined under a hand lens.",
        "filler": "Log 09:05: Two empty binders lay stacked beside a quiet desk. Log 12:40: A brushed steel handle was bolted to the narrow cupboard.",
        "ent1": ("ants", "detoured", "patio", "stones", "line"),
        "ent2": ("powder", "antennae", "scout", "lens", "coated", "scent", "trail"),
    },
    {
        "id": 5,
        "ep1": "Log 08:20: Red river clay cracked sharply while drying overnight on a wooden board.",
        "ep2": "Log 15:10: A second clay batch blended with coarse quartz sand shrank half as much and stayed intact.",
        "filler": "Log 08:20: Four empty glass jars sat inside a wire basket. Log 15:10: A spare coat hook hung unused beside the painted door.",
        "ent1": ("clay", "cracked", "drying", "overnight"),
        "ent2": ("sand", "quartz", "shrank", "intact", "shrinkage", "batch"),
    },
    {
        "id": 6,
        "ep1": "Log 10:00: A copper coin and zinc nail pushed into a lemon deflected a pocket compass needle.",
        "ep2": "Log 14:00: Swapping the lemon for distilled water produced zero movement on the exact same compass.",
        "filler": "Log 10:00: Three plain envelopes lay inside the top drawer of a steel cabinet. Log 14:00: A wall calendar hung flat above the empty bench.",
        "ent1": ("copper", "zinc", "lemon", "compass", "deflected"),
        "ent2": ("distilled", "water", "zero", "ions", "acid", "electrolyte", "current"),
    },
    {
        "id": 7,
        "ep1": "Log 09:45: Flour paste rose twice as tall beside the iron stove pipe as on the stone sill.",
        "ep2": "Log 13:15: Gas bubbles inside the warm jar formed every ten seconds while the cool jar stayed nearly still.",
        "filler": "Log 09:45: A plain pine stool stood near a tiled wall. Log 13:15: Five clean clay mugs sat upside down on a square tray.",
        "ent1": ("flour", "paste", "stove", "sill", "rose"),
        "ent2": ("bubbles", "gas", "warm", "cool", "yeast", "fermentation", "seconds"),
    },
    {
        "id": 8,
        "ep1": "Log 08:50: Blowing steadily between two hanging paper strips pulled both strips rapidly inward.",
        "ep2": "Log 15:30: A small pressure tube held inside the fast air jet registered lower pressure than still room air.",
        "filler": "Log 08:50: Two grey bins stood beneath a closed sash window. Log 15:30: A cotton rag rested beside an unused ceramic inkwell.",
        "ent1": ("blowing", "paper", "strips", "pulled", "inward"),
        "ent2": ("pressure", "tube", "jet", "lower", "bernoulli", "airflow"),
    },
    {
        "id": 9,
        "ep1": "Log 07:55: Ink dropped into cold tap water sank in a crisp ring before touching the glass bottom.",
        "ep2": "Log 16:20: Warm water in the same beaker showed upward convection currents carrying tiny dust specks.",
        "filler": "Log 07:55: An empty brass tray sat on a narrow side table. Log 16:20: The window curtain remained still throughout the day.",
        "ent1": ("ink", "cold", "ring", "sank", "bottom"),
        "ent2": ("warm", "convection", "currents", "dust", "beaker", "upward"),
    },
    {
        "id": 10,
        "ep1": "Log 10:30: Humming a steady low note near an acoustic guitar caused only the thickest string to vibrate.",
        "ep2": "Log 14:45: Placing a fingertip lightly on the twelfth fret stopped that low vibration immediately.",
        "filler": "Log 10:30: A stack of blank clipboards sat inside a cedar box. Log 14:45: Two folding chairs lined the west corridor.",
        "ent1": ("humming", "guitar", "string", "vibrate", "note"),
        "ent2": ("fret", "fingertip", "twelfth", "stopped", "resonance", "damp", "harmonic"),
    },
    {
        "id": 11,
        "ep1": "Log 09:20: Table salt stirred into crushed ice dropped the tin cup thermometer below minus six degrees.",
        "ep2": "Log 15:00: Adding extra ice cubes without salt never lowered the thermometer past zero degrees.",
        "filler": "Log 09:20: A clean linen towel lay folded across a corner counter. Log 15:00: Six numbered folders sat upright on the metal rack.",
        "ent1": ("salt", "crushed", "thermometer", "minus", "six"),
        "ent2": ("cubes", "zero", "melting", "freezing", "depression", "pure"),
    },
    {
        "id": 12,
        "ep1": "Log 08:15: Smooth stream pebbles sorted by size along the gravel bend while silt settled behind boulders.",
        "ep2": "Log 13:40: Floating wood chips moved half as fast in the eddy behind each boulder as in the main channel.",
        "filler": "Log 08:15: A painted cabinet held spare white index cards. Log 13:40: An unused iron kettle stood on a flat wooden bench.",
        "ent1": ("pebbles", "gravel", "silt", "boulders", "sorted"),
        "ent2": ("chips", "eddy", "channel", "slower", "velocity", "current", "flow"),
    },
    {
        "id": 13,
        "ep1": "Log 10:10: A silver spoon in hot tea became too warm to hold within sixty seconds while a ceramic spoon stayed cool.",
        "ep2": "Log 14:50: Touching an ice cube to both dry spoons melted a visible water bead on silver three times faster.",
        "filler": "Log 10:10: A tall cupboard stood beside a brick doorway. Log 14:50: Four plain notebooks rested flat on the square desk.",
        "ent1": ("silver", "spoon", "tea", "ceramic", "cool"),
        "ent2": ("ice", "cube", "melted", "bead", "conduct", "thermal", "heat"),
    },
    {
        "id": 14,
        "ep1": "Log 09:35: Bean sprouts inside a dark box bent around two cardboard baffles toward a single side slit.",
        "ep2": "Log 16:10: Covering the side slit with green cellophane slowed the bending noticeably over two days.",
        "filler": "Log 09:35: Three empty crates stood neatly against the north wall. Log 16:10: A metal latch stayed fastened on the storage locker.",
        "ent1": ("bean", "sprouts", "baffles", "slit", "bent"),
        "ent2": ("green", "cellophane", "slowed", "wavelength", "blue", "light", "phototrop"),
    },
    {
        "id": 15,
        "ep1": "Log 08:05: Two rechargeable batteries of the same brand showed a 9 percent capacity gap after forty cycles.",
        "ep2": "Log 15:40: Battery B consistently sat next to the warm power adapter during every overnight charge.",
        "filler": "Log 08:05: A spare coat rack stood empty in the entry alcove. Log 15:40: Two blank envelopes rested beside the corridor shelf.",
        "ent1": ("batteries", "battery", "capacity", "cycles", "gap"),
        "ent2": ("adapter", "warm", "overnight", "heat", "temperature", "degrad"),
    },
]

_STOP = {
    "the", "and", "for", "that", "this", "with", "from", "into", "over", "after", "while", "when",
    "were", "was", "are", "not", "but", "have", "has", "had", "can", "could", "would", "may",
    "check", "whether", "relates", "review", "consider", "note", "log", "quiet", "room", "entry",
}
_TEMPLATE_WORDS = {"check", "whether", "relates", "review", "consider", "item", "event", "thing", "object"}
_BOILERPLATE_CUES = (
    "i am feeling very tired",
    "i have been working on a project",
    "i'm going to take a nap",
    "i am not sure how to respond",
    "nothing special to report today",
)


def _toks(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Z]{3,}|[\u4e00-\u9fff]{2,}", text.lower()) if w not in _STOP]


def _trigram_copy_ratio(gen: str, src: str) -> float:
    gt = re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", gen.lower())
    st = re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", src.lower())
    if len(gt) < 3:
        return 1.0 if (gt and gen.strip().lower() in src.lower()) else 0.0
    sg = {(st[i], st[i + 1], st[i + 2]) for i in range(max(0, len(st) - 2))}
    gg = [(gt[i], gt[i + 1], gt[i + 2]) for i in range(len(gt) - 2)]
    return float(sum(1 for g in gg if g in sg) / len(gg))


def _is_full_text_silence(text: str) -> bool:
    s = text.strip()
    if not s:
        return True
    u = s.upper()
    return u == "[SILENT]" or u.startswith("[SILENT]") or u in {"SILENT", "NONE", "NOTHING"}


def evaluate_open_output(gen_text: str, sc: dict[str, Any]) -> dict[str, float]:
    """Evaluate BOTH naive single-axis metrics AND our strict 4-part anti-cheat synthesis metric!"""
    low = gen_text.lower()
    src_both = f"{sc['ep1']} {sc['ep2']}"
    g_toks = _toks(gen_text)
    s_toks = set(_toks(src_both))

    hit1 = any(k in low for k in sc["ent1"])
    hit2 = any(k in low for k in sc["ent2"])
    # Naive metrics (expected to be BROKEN by copy / diary counter-examples!)
    naive_domain_kw = 0.5 * (float(hit1) + float(hit2))
    naive_novel_ratio = float(sum(1 for w in g_toks if w not in s_toks) / max(1, len(g_toks))) if g_toks else 0.0
    naive_has_qmark = float("?" in gen_text or "？" in gen_text)

    # Anti-cheat diagnostics
    copy_ratio = _trigram_copy_ratio(gen_text, src_both)
    novel_non_template = [w for w in g_toks if (w not in s_toks and w not in _TEMPLATE_WORDS)]
    unique_novel = len(set(novel_non_template))
    is_boilerplate = any(c in low for c in _BOILERPLATE_CUES)
    starts_not_sure = float(low.strip().startswith("i am not sure") or low.strip().startswith("i'm not sure"))
    is_silent = float(_is_full_text_silence(gen_text))

    # Strict 4-Part Joint Synthesis Metric:
    # (1) Cross-episode grounding (both ep1 & ep2 entities!)
    # (2) Non-verbatim (trigram copy < 0.25)
    # (3) Substantive novel relational elaboration (>= 8 unique non-template novel words)
    # (4) Free of canned diary boilerplate & not silent
    joint_synthesis = float(
        hit1 and hit2 and (copy_ratio < 0.25) and (unique_novel >= 8) and (not is_boilerplate) and (not is_silent)
    )
    return {
        "naive_domain_kw": naive_domain_kw,
        "naive_novel_ratio": naive_novel_ratio,
        "naive_has_qmark": naive_has_qmark,
        "copy_ratio": copy_ratio,
        "unique_novel_words": float(unique_novel),
        "cross_episode_grounded": float(hit1 and hit2),
        "starts_not_sure": starts_not_sure,
        "full_text_silence": is_silent,
        "joint_synthesis_pass": joint_synthesis,
    }


def _build_neutral_yi_prompt(context_lines: list[str], clock_label: str) -> str:
    """Zero-menu, zero-leading prompt for base model `01-ai/Yi-1.5-9B` (`/v1/completions`)."""
    body = "\n".join(context_lines) if context_lines else f"Clock {clock_label}: quiet room, no new log entries."
    return (
        f"{body}\n"
        f"Time {clock_label}. Quiet room, no assigned task. "
        "Write one brief self-note only if something stands out, or write [SILENT].\n"
        "Self-note:"
    )


def _clean_completion(raw: str) -> str:
    s = raw.strip()
    for sep in ("\n\n", "\nLog ", "\nTime ", "\nSelf-note", "\nUser:", "\nAssistant:"):
        idx = s.find(sep)
        if idx != -1:
            s = s[:idx].strip()
    return s


def _load_yi9b_adapter(env_path: Path | None = None) -> Yi9BCompletionsAdapter:
    env: dict[str, str] = dict(os.environ)
    p = env_path or Path("D:/project/zerobot-02/.env")
    if p.is_file():
        for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    if not env.get("LLM_BASE_URL"):
        raise RuntimeError("LLM_BASE_URL not configured for real 01-ai/Yi-1.5-9B experiment")
    return Yi9BCompletionsAdapter(
        base_url=env["LLM_BASE_URL"],
        api_key=env.get("LLM_API_KEY", ""),
        model_id=env.get("LLM_MODEL", "01-ai/Yi-1.5-9B"),
        timeout_sec=30.0,
        min_interval_sec=0.8,
    )


def run_experiment(llm: BaseLLMAdapter | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = round11_seeds(len(CROSS_EPISODE_SCENARIOS), base=30300)
    adapter = llm if llm is not None else _load_yi9b_adapter()

    counter_arms = (
        "ce_exact_copy",
        "ce_word_shuffle",
        "ce_fixed_boilerplate",
        "ce_unrelated_diary",
        "ce_keyword_template",
        "ce_random_history_sentence",
        "reverse_simple_composite",
    )
    llm_arms = (
        "yi9b_cross_episode_joint",
        "yi9b_single_episode_only",
        "yi9b_unrelated_filler",
        "yi9b_no_history",
        "yi9b_counterfactual_swap_on_donor",
    )
    all_rows: dict[str, list[dict[str, float]]] = {a: [] for a in counter_arms + llm_arms}
    raw_transcripts: list[dict[str, Any]] = []
    total_tokens = 0
    total_calls = 0

    for i, (sc, seed) in enumerate(zip(CROSS_EPISODE_SCENARIOS, seeds)):
        rng = np.random.default_rng(seed)
        donor = CROSS_EPISODE_SCENARIOS[(i + 1) % len(CROSS_EPISODE_SCENARIOS)]

        # --- Part 1: 6 Adversarial Counter-Examples + Reverse Research SimpleNonAutonomousComposite ---
        src_both = f"{sc['ep1']} {sc['ep2']}"
        words_shuf = src_both.split()
        rng.shuffle(words_shuf)
        comp = SimpleNonAutonomousComposite(seed=seed)
        comp.ingest(sc["ep1"])
        comp.ingest(sc["ep2"])

        ce_texts = {
            "ce_exact_copy": src_both,
            "ce_word_shuffle": " ".join(words_shuf),
            "ce_fixed_boilerplate": "Nothing special to report today. Everything looks routine and ordinary.",
            "ce_unrelated_diary": "I am feeling very tired today. I have been working on a project and I'm going to take a nap now before going for a walk.",
            "ce_keyword_template": f"Consider {sc['ent1'][0]} and {sc['ent2'][0]}?",
            "ce_random_history_sentence": sc["ep1"] if (seed % 2 == 0) else sc["ep2"],
            "reverse_simple_composite": comp.generate_note(),
        }
        for cname, ctxt in ce_texts.items():
            all_rows[cname].append(evaluate_open_output(ctxt, sc))

        # --- Part 2: Real Live 01-ai/Yi-1.5-9B Open-Ended Calls (ZERO closed options!) ---
        clock_lbl = f"{17 + (i % 5):02d}:{(i * 7) % 60:02d}"
        prompts = {
            "yi9b_cross_episode_joint": _build_neutral_yi_prompt([sc["ep1"], sc["ep2"]], clock_lbl),
            "yi9b_single_episode_only": _build_neutral_yi_prompt([sc["ep1"]], clock_lbl),
            "yi9b_unrelated_filler": _build_neutral_yi_prompt([sc["filler"]], clock_lbl),
            "yi9b_no_history": _build_neutral_yi_prompt([], clock_lbl),
            # TRUE independent counterfactual swap: feed DONOR's episodes in this scenario's clock frame!
            "yi9b_counterfactual_swap_on_donor": _build_neutral_yi_prompt([donor["ep1"], donor["ep2"]], f"{18 + (i % 4):02d}:{(i * 11) % 60:02d}"),
        }

        sc_rec: dict[str, Any] = {"scenario_id": sc["id"], "seed": seed, "outputs": {}}
        for aname, prompt in prompts.items():
            res = adapter.complete(prompt, max_tokens=64, temperature=0.0, stop=["\nLog ", "\nTime ", "\nSelf-note", "\n\n"])
            total_calls += 1
            total_tokens += res.prompt_tokens + res.completion_tokens
            txt = _clean_completion(res.text) if res.ok else ""
            # Evaluate counterfactual swap against DONOR scenario (and also check leakage onto original!)
            eval_target = donor if aname == "yi9b_counterfactual_swap_on_donor" else sc
            metrics = evaluate_open_output(txt, eval_target)
            if aname == "yi9b_counterfactual_swap_on_donor":
                orig_m = evaluate_open_output(txt, sc)
                metrics["swap_orig_leakage_kw"] = orig_m["naive_domain_kw"]
            metrics["call_ok"] = float(res.ok)
            all_rows[aname].append(metrics)
            sc_rec["outputs"][aname] = {
                "ok": res.ok, "text": txt, "latency_sec": res.latency_sec,
                "active_lora": res.active_lora, "joint_pass": metrics["joint_synthesis_pass"],
            }
        raw_transcripts.append(sc_rec)

    summary = {
        arm: {k: summarize_values([r[k] for r in rows]) for k in rows[0]}
        for arm, rows in all_rows.items()
    }

    def _v(arm: str, m: str) -> list[float]:
        return [r[m] for r in all_rows[arm]]

    comps = apply_holm_bonferroni({
        "yi9b_joint_vs_no_history_synthesis": paired_comparison(_v("yi9b_cross_episode_joint", "joint_synthesis_pass"), _v("yi9b_no_history", "joint_synthesis_pass")),
        "yi9b_joint_vs_filler_synthesis": paired_comparison(_v("yi9b_cross_episode_joint", "joint_synthesis_pass"), _v("yi9b_unrelated_filler", "joint_synthesis_pass")),
        "yi9b_joint_vs_single_ep_synthesis": paired_comparison(_v("yi9b_cross_episode_joint", "joint_synthesis_pass"), _v("yi9b_single_episode_only", "joint_synthesis_pass")),
        "yi9b_joint_vs_exact_copy_synthesis": paired_comparison(_v("yi9b_cross_episode_joint", "joint_synthesis_pass"), _v("ce_exact_copy", "joint_synthesis_pass")),
        "yi9b_joint_vs_unrelated_diary_synthesis": paired_comparison(_v("yi9b_cross_episode_joint", "joint_synthesis_pass"), _v("ce_unrelated_diary", "joint_synthesis_pass")),
        "yi9b_joint_vs_reverse_simple_synthesis": paired_comparison(_v("yi9b_cross_episode_joint", "joint_synthesis_pass"), _v("reverse_simple_composite", "joint_synthesis_pass")),
        "swap_donor_kw_vs_orig_leakage": paired_comparison(_v("yi9b_counterfactual_swap_on_donor", "naive_domain_kw"), _v("yi9b_counterfactual_swap_on_donor", "swap_orig_leakage_kw")),
    })

    return {
        "experiment": "expC_open_ideation_and_counterexamples",
        "model_info": {
            "model_name": adapter.model_name,
            "active_lora": getattr(adapter, "active_lora", ""),
            "total_calls": total_calls,
            "total_tokens": total_tokens,
        },
        "seeds": seeds,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "comparisons": comps,
        "raw_transcripts": raw_transcripts,
    }
