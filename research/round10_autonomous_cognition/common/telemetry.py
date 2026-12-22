"""Mandatory Round 10 Section XIII execution telemetry.

Tracks every claimed module's actual call count, internal state update count, action counts,
resource expenditure, silence/inaction rates, and goal provenance so dead-code modules
(like Round 9 Exp08 skill_a/skill_b = 0 updates) are caught mechanically.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunTelemetry:
    module_calls: Counter[str] = field(default_factory=Counter)
    state_updates: Counter[str] = field(default_factory=Counter)
    actions: Counter[str] = field(default_factory=Counter)
    goal_origins: Counter[str] = field(default_factory=Counter)
    resource_spent: float = 0.0
    total_opportunities: int = 0
    silent_steps: int = 0
    failed_actions: int = 0

    def record_call(self, module_name: str, n: int = 1) -> None:
        self.module_calls[module_name] += n

    def record_state_update(self, state_name: str, n: int = 1) -> None:
        self.state_updates[state_name] += n

    def record_action(self, action_name: str, cost: float = 0.0, *, failed: bool = False) -> None:
        self.total_opportunities += 1
        self.actions[action_name] += 1
        self.resource_spent += float(cost)
        if failed:
            self.failed_actions += 1

    def record_silence(self, n: int = 1) -> None:
        self.total_opportunities += n
        self.silent_steps += n
        self.actions["silence"] += n

    def record_goal_origin(self, origin: str, n: int = 1) -> None:
        self.goal_origins[origin] += n

    def to_dict(self) -> dict[str, Any]:
        denom = max(1, self.total_opportunities)
        return {
            "module_calls": dict(sorted(self.module_calls.items())),
            "state_updates": dict(sorted(self.state_updates.items())),
            "actions": dict(sorted(self.actions.items())),
            "goal_origins": dict(sorted(self.goal_origins.items())),
            "resource_spent": round(self.resource_spent, 6),
            "total_opportunities": int(self.total_opportunities),
            "silent_steps": int(self.silent_steps),
            "silence_rate": round(self.silent_steps / denom, 6),
            "failed_actions": int(self.failed_actions),
            "failure_rate": round(self.failed_actions / denom, 6),
        }
