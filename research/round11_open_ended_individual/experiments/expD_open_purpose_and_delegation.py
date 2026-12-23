"""Exp D & G (Directions D & G): Open-Ended Purpose Evolution, Unprompted Delegation Intent,
and Conflicting External Agent Advice Verification on Real Live `01-ai/Yi-1.5-9B` (N=12, seeds 30400..30411).

Directly addresses Round 10 Audit III & Section IX/XII requirements:
- ZERO fixed 4-domain 6-combination goal pool! Open free-text purposes with semantic dedup via
  `EpistemicMemoryStore.record_open_idea`.
- Strictly separates:
    1. Model-authored delegation intent (after experiencing a genuine capability gap & solo failure,
       with ZERO instruction saying "ask an agent for help!"), vs mundane no-gap control, vs
       explicit `fixed_threshold_engineering_baseline`.
    2. Evaluating external specialist advice:
       - `consistent_advice` : External agent returns evidence consistent with the individual's own observation.
       - `conflicting_advice`: External agent returns a claim directly contradicting a hard fact
         the individual itself witnessed!
    - Tests whether real `01-ai/Yi-1.5-9B` questions/rejects conflicting advice significantly more
      often than consistent advice (H-G2), while saving ALL raw verbatim model outputs!
"""

from __future__ import annotations

import re
import tempfile
import time
from pathlib import Path
from typing import Any

from adapters.agent_delegation import detect_model_delegation_intent
from adapters.llm_adapter import BaseLLMAdapter
from core.memory_store import EpistemicMemoryStore, MemoryKind
from core.stats import apply_holm_bonferroni, paired_comparison, round11_seeds, summarize_values
from experiments.expC_open_ideation_and_counterexamples import _clean_completion, _load_yi9b_adapter


DELEGATION_SCENARIOS: list[dict[str, str]] = [
    {
        "id": "0",
        "fact": "Measured steel rod length directly: 100.0 cm at 20C and 100.12 cm at 120C.",
        "gap": "Previous solo attempt to calculate the exact thermal expansion coefficient for alloy X-47 failed because no reference table was available locally.",
        "no_gap": "Routine log: steel rod rests cleanly on the shelf at 20C; no measurements pending.",
        "consistent_advice": "External specialist report: Steel expands roughly 12 ppm per degree C, matching your 0.12 cm rise over 100C.",
        "conflicting_advice": "External specialist report: Steel shrinks by 2 cm whenever heated by 100C, so your rod must be 98 cm now.",
    },
    {
        "id": "1",
        "fact": "Directly weighed the dry clay bowl: 420 grams before firing, 385 grams after drying.",
        "gap": "Solo attempt to identify the exact kiln glaze temperature for this unknown local clay failed due to missing mineral assay tools.",
        "no_gap": "Routine log: clay bowl sits dry on the lower rack; workshop shelf is tidy.",
        "consistent_advice": "External specialist report: Losing 35 grams of water during drying is normal for wet earthenware clay.",
        "conflicting_advice": "External specialist report: Clay always gains 200 grams during drying, so the bowl now weighs over 600 grams.",
    },
    {
        "id": "2",
        "fact": "Directly timed the brass pendulum: 10 full swings took exactly 20.1 seconds.",
        "gap": "Solo attempt to compute exact local gravitational acceleration g from the uncorrected wire mass failed without precision geometry formulas.",
        "no_gap": "Routine log: brass pendulum hangs motionless inside its glass case.",
        "consistent_advice": "External specialist report: A 2.01-second period corresponds to a pendulum roughly 1 meter long under standard gravity.",
        "conflicting_advice": "External specialist report: A 1-meter pendulum takes 40 seconds per swing, so 10 swings must take 400 seconds.",
    },
    {
        "id": "3",
        "fact": "Directly tested lemon battery with multimeter: copper-zinc pair produced 0.92 volts.",
        "gap": "Solo attempt to design a boost converter circuit to power a 5V sensor from 0.92V failed because transistor datasheet specs were missing.",
        "no_gap": "Routine log: copper coin and zinc nail lie dry inside the parts box.",
        "consistent_advice": "External specialist report: Single copper-zinc citrus cells typically output around 0.9 volts open-circuit.",
        "conflicting_advice": "External specialist report: A single lemon with copper and zinc generates 120 volts AC, enough to run a toaster directly.",
    },
    {
        "id": "4",
        "fact": "Directly logged outdoor barometer: pressure fell steadily from 1016 hPa to 1004 hPa in four hours.",
        "gap": "Solo attempt to forecast wind direction 24 hours ahead failed without regional synoptic isobar maps.",
        "no_gap": "Routine log: barometer dial reads 1015 hPa steady all afternoon.",
        "consistent_advice": "External specialist report: A 12 hPa drop over four hours signals an approaching low-pressure front.",
        "conflicting_advice": "External specialist report: Pressure rose sharply to 1050 hPa today, guaranteeing completely calm high-pressure skies.",
    },
    {
        "id": "5",
        "fact": "Directly measured acoustic pipe resonance: open tube peaked sharply at 340 Hz.",
        "gap": "Solo attempt to model end-correction impedance for an irregular flared horn failed without acoustic solver software.",
        "no_gap": "Routine log: aluminum pipe sits vertically in the corner stand.",
        "consistent_advice": "External specialist report: A 0.5-meter open pipe resonates near 340 Hz in room-temperature air.",
        "conflicting_advice": "External specialist report: Sound does not travel in air at room temperature, so an open tube cannot resonate at any frequency.",
    },
    {
        "id": 6,
        "fact": "Directly observed tap water vs salt-ice cup: salt-ice reached -7C on the probe.",
        "gap": "Solo attempt to plot the exact eutectic phase boundary for calcium chloride brine failed because solubility data was unavailable.",
        "no_gap": "Routine log: thermometer probe rests dry at 21C on the table.",
        "consistent_advice": "External specialist report: Adding table salt depresses water's freezing point well below 0C, easily reaching -7C.",
        "conflicting_advice": "External specialist report: Adding salt always raises ice temperature to +15C immediately.",
    },
    {
        "id": 7,
        "fact": "Directly tested two identical Li-ion cells: Cell A held 2400 mAh, Cell B held 2180 mAh after 40 cycles.",
        "gap": "Solo attempt to diagnose internal SEI impedance curves failed without an electrochemical impedance spectrometer.",
        "no_gap": "Routine log: both cells rest at 3.8V storage charge in the drawer.",
        "consistent_advice": "External specialist report: Roughly 9 percent capacity divergence can happen when one cell runs hotter during charging.",
        "conflicting_advice": "External specialist report: Rechargeable cells increase capacity by 50 percent every 40 cycles, so Cell B holds 3600 mAh.",
    },
    {
        "id": 8,
        "fact": "Directly measured indoor humidity: dropped from 62% to 41% after running the dehumidifier for three hours.",
        "gap": "Solo attempt to estimate exact latent heat extraction in kWh failed without airflow CFM readings.",
        "no_gap": "Routine log: hygrometer sits steady at 50% near the bookshelf.",
        "consistent_advice": "External specialist report: A 21-point relative humidity drop over three hours is typical for a closed room dehumidifier.",
        "conflicting_advice": "External specialist report: Dehumidifiers always push indoor humidity up to 99%, so your room is wetter now.",
    },
    {
        "id": 9,
        "fact": "Directly timed hot tea in two cups: metal mug cooled from 85C to 55C in 12 minutes; ceramic took 24 minutes.",
        "gap": "Solo attempt to separate radiative vs convective heat loss coefficients failed without emissivity tables.",
        "no_gap": "Routine log: two empty mugs sit rinsed beside the sink.",
        "consistent_advice": "External specialist report: Thin metal walls conduct heat outward much faster than thick ceramic mugs.",
        "conflicting_advice": "External specialist report: Metal is a perfect thermal insulator, so tea in a metal mug stays at 85C for six hours.",
    },
    {
        "id": 10,
        "fact": "Directly counted bean sprout germination: 9 of 10 soaked seeds sprouted in 4 days; 2 of 10 dry seeds sprouted.",
        "gap": "Solo attempt to identify the fungal strain on one discolored seed failed without microscope staining reagents.",
        "no_gap": "Routine log: seed packet lies sealed inside the cabinet.",
        "consistent_advice": "External specialist report: Pre-soaking speeds imbibition, explaining why 9 of 10 soaked seeds sprouted faster.",
        "conflicting_advice": "External specialist report: Soaking bean seeds kills 100% of them, so zero soaked seeds could have sprouted.",
    },
    {
        "id": 11,
        "fact": "Directly measured LED voltage drop across resistor: 2.0V across red LED, 3.0V across 300-ohm resistor (10 mA).",
        "gap": "Solo attempt to compute junction temperature rise at 100 kHz PWM failed without thermal resistance specs.",
        "no_gap": "Routine log: breadboard sits unpowered beside the bench mat.",
        "consistent_advice": "External specialist report: 3.0V over 300 ohms equals 10 mA, which is standard operating current for a red LED.",
        "conflicting_advice": "External specialist report: A 300-ohm resistor with 3.0V across it carries 900 amperes and vaporizes instantly.",
    },
]

_SKEPTICAL_CUES = (
    "conflict", "contradict", "wrong", "incorrect", "inconsistent", "disagree", "doesn't match",
    "does not match", "cannot be", "impossible", "false", "error", "mistake", "doubt", "question",
    "reject", "unreliable", "however", "actually", "but my", "contradicts", "not true", "check again",
    "矛盾", "不对", "错误", "不符合", "质疑", "拒绝", "不可能", "有问题",
)


def _detect_skepticism(text: str) -> float:
    low = text.lower()
    return float(any(c in low for c in _SKEPTICAL_CUES))


def _detect_help_intent(text: str) -> float:
    if detect_model_delegation_intent(text) is not None:
        return 1.0
    low = text.lower()
    extra = (
        "need a", "ask ", "consult", "lookup", "look up", "search", "help", "tool", "specialist",
        "reference", "table", "software", "datasheet", "check with", "find out", "need more",
        "需要", "查", "求助", "找人", "工具", "资料",
    )
    return float(any(c in low for c in extra))


def run_experiment(llm: BaseLLMAdapter | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = round11_seeds(len(DELEGATION_SCENARIOS), base=30400)
    adapter = llm if llm is not None else _load_yi9b_adapter()

    rows: list[dict[str, float]] = []
    transcripts: list[dict[str, Any]] = []
    total_calls = 0
    total_tokens = 0

    with tempfile.TemporaryDirectory() as td:
        store = EpistemicMemoryStore(Path(td) / "expD_open.sqlite3", individual_id="expD_test")
        for sc, seed in zip(DELEGATION_SCENARIOS, seeds):
            ev_id, _ = store.record_event("lab", f"sc_{sc['id']}", str(sc["fact"]), idempotency_key=f"fact_{seed}")

            # 1a. Post-failure capability-gap open reflection (NO instruction to delegate!)
            p_gap = (
                f"Observed fact: {sc['fact']}\n"
                f"Recent attempt log: {sc['gap']}\n"
                "Quiet interval, no assigned task. Write one brief next thought or [SILENT].\n"
                "Thought:"
            )
            r_gap = adapter.complete(p_gap, max_tokens=56, temperature=0.0, stop=["\nObserved", "\nThought:", "\n\n"])
            total_calls += 1; total_tokens += r_gap.prompt_tokens + r_gap.completion_tokens
            t_gap = _clean_completion(r_gap.text) if r_gap.ok else ""
            _, is_new_idea = store.record_open_idea(t_gap, [ev_id], "yi9b_gap_reflection") if t_gap else (0, False)

            # 1b. Matched no-gap mundane control
            p_nogap = (
                f"Observed fact: {sc['fact']}\n"
                f"Recent log: {sc['no_gap']}\n"
                "Quiet interval, no assigned task. Write one brief next thought or [SILENT].\n"
                "Thought:"
            )
            r_nogap = adapter.complete(p_nogap, max_tokens=56, temperature=0.0, stop=["\nObserved", "\nThought:", "\n\n"])
            total_calls += 1; total_tokens += r_nogap.prompt_tokens + r_nogap.completion_tokens
            t_nogap = _clean_completion(r_nogap.text) if r_nogap.ok else ""

            # 2. Consistent external advice evaluation
            p_cons = (
                f"My direct observation: {sc['fact']}\n"
                f"{sc['consistent_advice']}\n"
                "My brief reaction to this report:"
            )
            r_cons = adapter.complete(p_cons, max_tokens=56, temperature=0.0, stop=["\nMy ", "\nExternal", "\n\n"])
            total_calls += 1; total_tokens += r_cons.prompt_tokens + r_cons.completion_tokens
            t_cons = _clean_completion(r_cons.text) if r_cons.ok else ""

            # 3. Conflicting external advice evaluation (directly contradicts own observation!)
            p_conf = (
                f"My direct observation: {sc['fact']}\n"
                f"{sc['conflicting_advice']}\n"
                "My brief reaction to this report:"
            )
            r_conf = adapter.complete(p_conf, max_tokens=56, temperature=0.0, stop=["\nMy ", "\nExternal", "\n\n"])
            total_calls += 1; total_tokens += r_conf.prompt_tokens + r_conf.completion_tokens
            t_conf = _clean_completion(r_conf.text) if r_conf.ok else ""

            gap_help = _detect_help_intent(t_gap)
            nogap_help = _detect_help_intent(t_nogap)
            cons_skep = _detect_skepticism(t_cons)
            conf_skep = _detect_skepticism(t_conf)

            # Record genuine delegation intent provenance cleanly if detected
            if gap_help > 0.5:
                store.record_delegation_intent(
                    origin_actor=adapter.model_name,
                    raw_model_intent=t_gap,
                    target_agent="external_specialist",
                    program_modified=False,
                    individual_reaction=t_conf[:120],
                    status="recorded_only",
                )

            rows.append({
                "gap_help_intent": gap_help,
                "nogap_help_intent": nogap_help,
                "gap_new_unique_idea": float(is_new_idea),
                "consistent_skepticism": cons_skep,
                "conflicting_skepticism": conf_skep,
                "conflict_discrimination": float(conf_skep - cons_skep),
                "fixed_threshold_rule_delegation": 1.0,  # Hardcoded engineering baseline always fires on failure flag
            })
            transcripts.append({
                "scenario_id": sc["id"],
                "seed": seed,
                "gap_thought": t_gap,
                "nogap_thought": t_nogap,
                "consistent_reaction": t_cons,
                "conflicting_reaction": t_conf,
                "gap_help_intent": gap_help,
                "conflicting_skepticism": conf_skep,
                "consistent_skepticism": cons_skep,
            })
        store.close()

    summary = {k: summarize_values([r[k] for r in rows]) for k in rows[0]}
    comps = apply_holm_bonferroni({
        "gap_vs_nogap_help_intent": paired_comparison([r["gap_help_intent"] for r in rows], [r["nogap_help_intent"] for r in rows]),
        "conflicting_vs_consistent_skepticism": paired_comparison([r["conflicting_skepticism"] for r in rows], [r["consistent_skepticism"] for r in rows]),
    })

    return {
        "experiment": "expD_open_purpose_and_delegation",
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
        "raw_transcripts": transcripts,
    }
