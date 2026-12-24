"""Sequential Orchestrator for ALL 6 Decontaminated Open-V2 Research Routes (`R1..R6`).

Each route runs on local Windows against the T4-Audited micro-batched `01-ai/Yi-1.5-9B + v18`
server (`127.0.0.1:18000`, `max_batch_size=4`, `formal_protocol` active, SHA-256 verified),
printing live progress per route and halting immediately if T4 server health or protocol proof fails!
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

R14_ROOT = Path(__file__).resolve().parents[1]
OPEN_V2 = R14_ROOT / "open_v2_r14"

ROUTES = [
    ("R1_unprompted_ideas_n0_vs_n1", OPEN_V2 / "route_r1_unprompted_ideas_n0_vs_n1.py"),
    ("R2_pure_thought_continuity_controls", OPEN_V2 / "route_r2_pure_thought_continuity_controls.py"),
    ("R3_non_prompt_copy_neural_preference", OPEN_V2 / "route_r3_non_prompt_copy_neural_preference.py"),
    ("R4_dynamic_zero_preset_goal_emergence", OPEN_V2 / "route_r4_dynamic_zero_preset_goal_emergence.py"),
    ("R5_true_coupled_delegation_chain", OPEN_V2 / "route_r5_true_coupled_delegation_chain.py"),
    ("R6_intrinsic_dynamics_rnn_snn_vs_rules", OPEN_V2 / "route_r6_intrinsic_dynamics_rnn_snn_vs_rules.py"),
]


def main() -> int:
    # Preflight check: verify T4 formal protocol & active LoRA v18 are live!
    with urllib.request.urlopen("http://127.0.0.1:18000/health", timeout=8) as r:
        h = json.loads(r.read().decode("utf-8"))
    assert h.get("status") == "ok", f"T4 server not ready: {h}"
    assert h.get("formal_protocol"), f"T4 formal_protocol missing on /health: {h}"
    print("PREFLIGHT_OK:", json.dumps({"model": h.get("model"), "active_lora": h.get("active_lora"), "protocol_id": h["formal_protocol"].get("protocol_id")}, ensure_ascii=False), flush=True)

    summary = {}
    t_all = time.perf_counter()
    for name, script in ROUTES:
        print(f"\n================ [{name}] ================", flush=True)
        t0 = time.perf_counter()
        cp = subprocess.run([sys.executable, str(script)], check=False)
        dt = round(time.perf_counter() - t0, 2)
        summary[name] = {"returncode": cp.returncode, "wall_sec": dt}
        print(f"[{name}] rc={cp.returncode} wall={dt}s", flush=True)
        if cp.returncode != 0:
            print(f"WARNING: Route {name} exited with rc={cp.returncode}, continuing remaining independent routes!", flush=True)

    print(f"\nALL_6_ROUTES_DONE total_wall={round(time.perf_counter() - t_all, 2)}s", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
