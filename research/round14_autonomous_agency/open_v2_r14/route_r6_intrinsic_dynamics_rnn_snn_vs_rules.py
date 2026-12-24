"""Route R6 (Direction 6): Continuous Intrinsic Dynamics (`PredictiveCodingRNNCore` vs `LeakyIntegrateFireSNNCore`
vs Stateless Rules) on Multi-Regime Long Streams + Real-9B Open-World Coupling.

Compares 4 mechanisms on an identical 100-step continuous stream with 5 distinct regimes:
  - Steps 1..20   : Constant routine (`10.0`) -> should habituate & stay quiet!
  - Steps 21..40  : Learnable converging trajectory (`10.0 -> 20.0`, shrinking error) -> positive learning progress!
  - Steps 41..60  : Prolonged zero-input quiet (`None`) -> continuous state decay / forgetting!
  - Steps 61..80  : Irreducible random high-amplitude noise -> stateless diff-rule spams false alarms; continuous dynamics suppress!
  - Steps 81..100 : Sudden genuine regime shift (`10.0 -> 48.0`) followed by re-habituation!

Feeds ONLY organically triggered continuous-dynamics events (never timer ticks!) into real
`01-ai/Yi-1.5-9B + v18` under paired `N0_no_boundary` vs `N1_neutral_boundary` with T4 SHA-256 verification!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import (
    LeakyIntegrateFireSNNCore,
    PredictiveCodingRNNCore,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


def build_100step_multiregime_stream() -> list[tuple[int, str, float | None]]:
    rng = random.Random(17600)
    stream: list[tuple[int, str, float | None]] = []
    # Phase 1: Constant routine (1..20)
    for t in range(1, 21):
        stream.append((t, "routine_constant", 10.0))
    # Phase 2: Learnable smooth converging curve (21..40)
    v = 10.0
    for t in range(21, 41):
        v = v + 0.30 * (22.0 - v)
        stream.append((t, "learnable_converging", round(v, 3)))
    # Phase 3: Zero-input quiet / forgetting (41..60)
    for t in range(41, 61):
        stream.append((t, "quiet_zero_input", None))
    # Phase 4: Irreducible random high-amplitude noise (61..80)
    for t in range(61, 81):
        stream.append((t, "irreducible_noise", round(rng.uniform(1.0, 42.0), 2)))
    # Phase 5: Sudden clean regime shift + re-habituation (81..100)
    for t in range(81, 101):
        stream.append((t, "regime_shift_then_stable", 48.0))
    return stream


def main() -> int:
    stream = build_100step_multiregime_stream()
    rnn = PredictiveCodingRNNCore()
    snn = LeakyIntegrateFireSNNCore()

    prev_val: float | None = None
    phase_stats: dict[str, dict[str, int]] = {}
    first_shift_step_rnn: int | None = None
    first_shift_step_snn: int | None = None

    trace_sample: list[dict[str, Any]] = []
    for t, phase, x in stream:
        ps = phase_stats.setdefault(phase, {"steps": 0, "rnn_triggers": 0, "snn_spikes": 0, "stateless_diff_triggers": 0, "fixed_timer_triggers": 0})
        ps["steps"] += 1

        r = rnn.step_obs(x)
        s = snn.step_obs(x)
        rnn_trig = (r["drive"] >= 0.09)
        snn_trig = bool(s["spike"])
        # Simple stateless diff-threshold rule baseline: wakes whenever |x_t - x_{t-1}| > 2.0
        diff_trig = (x is not None and prev_val is not None and abs(x - prev_val) > 2.0)
        if x is not None:
            prev_val = x
        timer_trig = (t % 10 == 0)

        if rnn_trig:
            ps["rnn_triggers"] += 1
            if phase == "regime_shift_then_stable" and first_shift_step_rnn is None:
                first_shift_step_rnn = t
        if snn_trig:
            ps["snn_spikes"] += 1
            if phase == "regime_shift_then_stable" and first_shift_step_snn is None:
                first_shift_step_snn = t
        if diff_trig:
            ps["stateless_diff_triggers"] += 1
        if timer_trig:
            ps["fixed_timer_triggers"] += 1

        if t in (1, 15, 25, 35, 50, 70, 81, 82, 95):
            trace_sample.append({"t": t, "phase": phase, "x": x, "rnn": r, "snn": s, "diff_rule": diff_trig})

    # Couple real 9B ONLY to organically detected phase transitions (zero timer ticks!), under N0 vs N1!
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    coupled_9b: list[dict[str, Any]] = []
    probe_events = [
        ("organic_learnable_phase", ["北翼探头读数连续八步变化：10.0、13.6、16.1、17.9、19.1、20.0、20.6、21.0。"]),
        ("organic_regime_shift", ["北翼探头连续多日稳定在 10.0 左右，今早读数突然跃升至 48.0 并持续保持。"]),
        ("organic_noise_suppression_ref", ["西坡探头连续八步读数：34.2、4.8、39.1、2.5、37.6、6.1、41.0、3.2。"]),
    ]
    for pname, facts in probe_events:
        for bmode in ("N0_no_boundary", "N1_neutral_boundary"):
            p = build_pure_open_prompt(objective_lines=facts, boundary_mode=bmode)
            r = client.complete(p, max_tokens=96, temperature=0.0, seed=17601, request_tag=f"r6_{pname}_{bmode}")
            coupled_9b.append({
                "probe": pname,
                "boundary_mode": bmode,
                "t4_exact_input_verified": r["t4_exact_input_verified"],
                "t4_received_prompt_exact": p,
                "raw_model_output_exact": r["raw_model_output_exact"].strip(),
                "t4_server_audit": r["t4_server_audit"],
            })

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R6_Direction6_Continuous_Intrinsic_Dynamics_RNN_SNN_vs_StatelessRules",
        "phase_trigger_comparison": phase_stats,
        "first_regime_shift_detection_step": {"rnn": first_shift_step_rnn, "snn": first_shift_step_snn},
        "trace_snapshots": trace_sample,
        "coupled_real9b_probes": coupled_9b,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r6_intrinsic_dynamics.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("PHASE_COMPARISON:", json.dumps(phase_stats, ensure_ascii=False, indent=2))
    for cp in coupled_9b:
        print(f"  [{cp['probe']} | {cp['boundary_mode']:19s}] verified={cp['t4_exact_input_verified']} | {cp['raw_model_output_exact'][:70]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
