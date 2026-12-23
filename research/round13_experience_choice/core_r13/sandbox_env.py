"""Isolated verifiable mini-environment for choice-consequence branching (Item 9 Line 2 & Item 11 Branch 3).

Explicitly tagged `local_sandbox_env` (strictly separated from real-world `natural_arrival` records!).
Allows an individual to choose among:
  - `keep_note`: retain a verbatim note
  - `observe_stream`: shift next local observation to a chosen stream (`stream_a` | `stream_b`)
  - `local_readonly_query`: submit an already-formed query to local read-only agent
  - `do_nothing`: explicitly decline to act
And subsequently delivers REAL choice-dependent observable consequences (resolving evidence, unrelated material,
or delayed contradicting evidence) with ZERO answer labels (`resolved`, `keep_asking`, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class SandboxBranchOutcome:
    branch_name: str  # resolving_evidence | unrelated_material | delayed_contradicting
    initial_observation: str
    choice_taken: str
    consequence_observation: str
    delay_steps: int
    realized_info_delta: float  # Observable change magnitude (NOT a ground-truth label!)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VerifiableLocalSandboxEnv:
    """Deterministic, auditable mini-environment with multiple competing streams and real choice consequences."""

    def __init__(self, scenario: dict[str, Any]) -> None:
        self.scenario = dict(scenario)
        self.step_count: int = 0
        self.active_focus: str = "stream_a"
        self.retained_notes: list[str] = []
        self.history: list[dict[str, Any]] = []

    def available_actions(self) -> list[str]:
        return ["keep_note", "observe_stream_a", "observe_stream_b", "local_readonly_query", "do_nothing"]

    def step_branch(self, choice: str, *, branch_mode: str, note_text: str = "") -> SandboxBranchOutcome:
        """Execute a choice on a specific counterfactual consequence branch (resolving / unrelated / delayed_contradicting)."""
        self.step_count += 1
        if choice == "keep_note" and note_text.strip():
            self.retained_notes.append(note_text.strip())
        elif choice == "observe_stream_a":
            self.active_focus = "stream_a"
        elif choice == "observe_stream_b":
            self.active_focus = "stream_b"

        if branch_mode == "resolving_evidence":
            obs = str(self.scenario["resolving_evidence"])
            delay = 1
            delta = -0.60  # Observation explains earlier anomaly -> cools urgency
        elif branch_mode == "unrelated_material":
            obs = str(self.scenario["unrelated_material"])
            delay = 1
            delta = -0.10  # No new evidence on earlier topic
        elif branch_mode == "delayed_contradicting":
            obs = str(self.scenario["delayed_contradicting"])
            delay = 3
            delta = +0.75  # Contradicting follow-up raises open uncertainty
        else:
            raise ValueError(f"Unknown sandbox branch_mode: {branch_mode}")

        out = SandboxBranchOutcome(
            branch_name=branch_mode,
            initial_observation=str(self.scenario["initial_observation"]),
            choice_taken=choice,
            consequence_observation=obs,
            delay_steps=delay,
            realized_info_delta=delta,
        )
        self.history.append(out.to_dict())
        return out
