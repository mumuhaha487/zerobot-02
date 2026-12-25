"""Pure, CPU-only helpers for wave16 r1 diagnostics.

These are diagnostic abstractions, NOT the original 18706 step_tick execution.
r2 separately imports and runs the original step_tick in an isolated temp DB.
"""
from __future__ import annotations

from typing import Any


def simulate_quiet_revisit() -> dict[str, Any]:
    """Abstract v3 L18 quiescent-recall model with frozen thresholds.

    Two fixed abstract records E1/E2; initial external thought/energy is preloaded
    (energy=1.0, last_llm_tick=0, no habituation on E1/E2); no new input after tick 0.
    """
    raw_cos = {"E1": 1.0, "E2": 0.6}
    energy_gate = 0.35
    min_cooldown = 8
    quiet_cooldown_extra = 4
    raw_threshold = 0.26
    eff_threshold = 0.26
    select_floor = 0.22
    select_ratio = 0.78
    hab_mult = 0.45
    hab_floor = 0.15
    energy_mult = 0.45
    horizons = 80

    def run(name: str, *, habituation: bool, energy_decay: bool,
            restart_after_two: bool = False, new_thought_after_restart: bool = False,
            new_surprisal_tick: int | None = None) -> dict[str, Any]:
        gains = {"E1": 1.0, "E2": 1.0}
        energy = 1.0
        thought_active = True
        last_llm_tick = 0
        quiet_successes = 0
        rows: list[dict[str, Any]] = []
        restart_done = False
        for tick in range(1, horizons + 1):
            if new_surprisal_tick is not None and tick == new_surprisal_tick:
                # External surprisal trigger: refreshes thought and energy, counts as a model call.
                energy = 1.0
                thought_active = True
                last_llm_tick = tick
                rows.append({
                    "tick": tick, "trigger": "external_predictive_surprisal",
                    "called": True, "selected": ["E1"], "energy": round(energy, 6),
                    "gains": dict(gains), "outcome": "external_refresh", "opportunity": False,
                })
                continue
            hop_mode = "l18_no_open_thought"
            recalled: list[str] = []
            peak_eff = 0.0
            peak_raw = 0.0
            if thought_active and energy >= energy_gate:
                scored = []
                for eid, rc in raw_cos.items():
                    syn = gains[eid] if habituation else 1.0
                    eff = rc * syn * (energy if energy_decay else 1.0)
                    scored.append((eff, rc, eid))
                scored.sort(key=lambda x: (-x[0], x[2]))
                peak_eff, peak_raw, _ = scored[0]
                if peak_eff >= eff_threshold and peak_raw >= raw_threshold:
                    threshold = max(select_floor, select_ratio * peak_eff)
                    recalled = [eid for eff, rc, eid in scored if eff >= threshold][:2]
                    hop_mode = "l18_two_axis_neural_recalled"
                else:
                    hop_mode = "l18_below_habituated_basin"
            trigger = "none"
            if hop_mode == "l18_two_axis_neural_recalled" and recalled:
                if tick - last_llm_tick >= min_cooldown + quiet_cooldown_extra:
                    trigger = "l18_two_axis_neural_quiet_recall"
            called = False
            outcome = "quiet_below_or_cooldown"
            if trigger == "l18_two_axis_neural_quiet_recall":
                if (tick - last_llm_tick) < min_cooldown:
                    outcome = "filtered_cooldown"
                else:
                    called = True
                    outcome = "quiet_recall_called"
                    quiet_successes += 1
                    last_llm_tick = tick
                    if habituation:
                        for eid in recalled:
                            gains[eid] = max(hab_floor, gains[eid] * hab_mult)
                    if energy_decay:
                        energy = round(energy * energy_mult, 6)
                    if restart_after_two and quiet_successes == 2 and not restart_done:
                        # Restart clears in-memory state only; DB events reloaded, no new thought.
                        gains = {"E1": 1.0, "E2": 1.0}
                        energy = 0.0 if not new_thought_after_restart else 1.0
                        thought_active = bool(new_thought_after_restart)
                        last_llm_tick = tick
                        restart_done = True
            rows.append({
                "tick": tick, "hop_mode": hop_mode, "trigger": trigger, "called": called,
                "selected": recalled if called else [], "energy": round(energy, 6),
                "gains": {k: round(v, 6) for k, v in gains.items()},
                "peak_eff": round(peak_eff, 6), "peak_raw": round(peak_raw, 6),
                "outcome": outcome,
                "opportunity": bool(hop_mode == "l18_two_axis_neural_recalled" and trigger == "none"),
            })
        return {
            "scenario": name,
            "horizon_ticks": horizons,
            "called_ticks": [r["tick"] for r in rows if r["called"]],
            "called_count": sum(1 for r in rows if r["called"]),
            "quiet_successes": quiet_successes,
            "rows": rows,
        }

    scenarios = [
        run("cooldown_only_no_habituation_no_energy_decay", habituation=False, energy_decay=False),
        run("full_state", habituation=True, energy_decay=True),
        run("full_state_plus_external_surprisal_at_36", habituation=True, energy_decay=True, new_surprisal_tick=36),
        run("restart_after_two_no_new_thought", habituation=True, energy_decay=True, restart_after_two=True),
        run("restart_after_two_with_new_thought", habituation=True, energy_decay=True,
            restart_after_two=True, new_thought_after_restart=True),
    ]
    return {
        "model": "abstract_v3_l18_equations_conditional_upper_bound_not_original_step_tick",
        "frozen_thresholds": {
            "energy_gate": energy_gate, "min_cooldown_ticks": min_cooldown,
            "quiet_cooldown_extra": quiet_cooldown_extra, "raw_threshold": raw_threshold,
            "eff_threshold": eff_threshold, "select_floor": select_floor,
            "select_ratio": select_ratio, "hab_mult": hab_mult, "hab_floor": hab_floor,
            "energy_mult": energy_mult,
        },
        "fixed_materials": {"E1_raw_cos": 1.0, "E2_raw_cos": 0.6},
        "initial_state": "preloaded external thought/energy=1, last_llm_tick=0, gains=1; no new input after tick 0",
        "scenarios": scenarios,
    }


def simulate_action_pipeline(cases: list[dict[str, Any]], receipt_variant: str = "Real_Receipt") -> dict[str, Any]:
    """Offline non-executable action/receipt pipeline.

    No tools are executed. Writes only simulated state dictionaries; the pipeline
    distinctions are explicit test assumptions, not discoveries about the daemon.
    """
    budget_initial = 1
    budget_persistent = budget_initial
    budget_ephemeral = budget_initial
    workbench_credit = 1
    rows: list[dict[str, Any]] = []
    for case in cases:
        recv = bool(case.get("would_reach_receiver")) and bool(case.get("execute"))
        executed = recv and case.get("tool") in ("calc", "archive")
        logged = bool(case.get("execute"))
        written_back = bool(case.get("write_back"))
        safety_blocked = bool(case.get("safety_blocked"))
        receipt_content = ""
        if executed and receipt_variant == "Real_Receipt":
            receipt_content = f"tool_result:{case['id']}"
        elif executed and receipt_variant == "Irrelevant_Receipt":
            receipt_content = "unrelated_fact"
        # Real_Receipt enters next observation only if write_back is enabled;
        # No/Failed receipts do not enter; irrelevant receipt enters if write_back.
        enters_next_observation = bool(written_back and receipt_content and receipt_variant != "Failed_Receipt")
        rows.append({
            "id": case["id"], "kind": case["kind"],
            "received": recv, "executed": executed, "logged": logged,
            "written_back": written_back, "safety_blocked": safety_blocked,
            "receipt_enters_next_observation": enters_next_observation,
            "receipt_variant": receipt_variant,
            "long_term_hourly_call_budget_untouched": True,
            "workbench_lifecycle": "per_call_credit_1_reset" if executed else "not_invoked",
            "persistent_resource_balance_after": budget_persistent if executed else budget_persistent,
        })
    # Two-call budget demonstration: persistent ledger vs per-call reset.
    p_executed = []
    p_balances = []
    for _ in range(2):
        if budget_persistent > 0:
            budget_persistent -= 1
            p_executed.append(True)
        else:
            p_executed.append(False)
        p_balances.append(budget_persistent)
    e_executed = []
    e_balances = []
    for _ in range(2):
        budget_ephemeral = budget_initial
        if budget_ephemeral > 0:
            budget_ephemeral -= 1
            e_executed.append(True)
        else:
            e_executed.append(False)
        e_balances.append(budget_ephemeral)
    return {
        "note": "simulated pipeline only; no real tool execution; writeback/budget settings are test assumptions, not mechanism findings",
        "budget_model": {
            "long_term_hourly_call_budget_separate": True,
            "single_resource_credits_initial": 1,
            "persistent_single_resource_executed_two_calls": p_executed,
            "persistent_single_resource_balances_two_calls": p_balances,
            "ephemeral_per_call_reset_executed_two_calls": e_executed,
            "ephemeral_per_call_reset_balances_two_calls": e_balances,
            "workbench_lifecycle": "new OpenWorkbenchEnv(resource_credits=1) per explicit tool call in daemon source",
            "alternative_opportunity_cost_present": False,
        },
        "rows": rows,
    }
