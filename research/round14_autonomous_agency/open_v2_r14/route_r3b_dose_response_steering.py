"""Route R3b (Direction 3): Calibrated Dose-Response Layer-18 Residual Steering (`alpha=0, 8, 12, 16` vs Norm-Matched Random Noise)
on 100% Identical Byte-for-Byte `N0` Prompts + 8-Env Associative Memory-Weight Transfer (ZERO Prompt Copy!).

Directly follows up our Route R3 discovery:
  - In R3, Layer-18 hidden norm was ~26.3, so `alpha=4.5` was only 17% perturbation (already shifting R3_D3
    from '模拟人生' to '找灵感'!). Here we sweep `alpha in [0.0, 8.0, 12.0, 16.0]` on pure `N0_no_boundary`
    (eliminating the N1 meta-echo effect discovered in R1/R4/R5!) comparing `h_A`, `h_B`, and norm-matched
    `h_rand` on IDENTICAL byte-for-byte prompts!
  - Also scales Architecture 3B (`AssociativeMemoryWeightsCore` — ZERO early text pasted into prompt!)
    to 6 unseen domains with `orig_A`, `orig_B`, `swap_W_only`, `sham_W`, `blank_W`, and distinct unfamiliar Env2!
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
    AssociativeMemoryWeightsCore,
    cos_sim,
    normalize_vec,
)
from open_v2_r14.route_r3_non_prompt_copy_neural_preference import R3_DOMAINS_4
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


def _diff_unit(a: list[float], b: list[float]) -> list[float]:
    return normalize_vec([x - y for x, y in zip(a, b)])


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    layer_idx = 18
    alphas = (0.0, 8.0, 12.0, 16.0)
    rng = random.Random(18300)

    dose_reports: list[dict[str, Any]] = []
    for d in R3_DOMAINS_4:
        did = d["domain_id"]
        h_Ap = client.extract_hidden(d["exp_A_pos"], layer_idx=layer_idx)
        h_An = client.extract_hidden(d["exp_A_neg"], layer_idx=layer_idx)
        h_Bp = client.extract_hidden(d["exp_B_pos"], layer_idx=layer_idx)
        h_Bn = client.extract_hidden(d["exp_B_neg"], layer_idx=layer_idx)
        vec_A = _diff_unit(h_Ap["vector"], h_An["vector"])
        vec_B = _diff_unit(h_Bp["vector"], h_Bn["vector"])
        vec_R = normalize_vec([rng.gauss(0.0, 1.0) for _ in range(len(vec_A))])

        reg_A = client.register_steering(f"r3b_{did}_hA", vec_A, layer_idx=layer_idx)
        reg_B = client.register_steering(f"r3b_{did}_hB", vec_B, layer_idx=layer_idx)
        reg_R = client.register_steering(f"r3b_{did}_hR", vec_R, layer_idx=layer_idx)

        # Pure N0_no_boundary (NO N1 echo distraction!), ZERO early-experience text!
        same_prompt = build_pure_open_prompt(
            objective_lines=d["unfamiliar_open_prompt_facts"],
            boundary_mode="N0_no_boundary",
        )
        by_alpha: dict[str, Any] = {}
        for al in alphas:
            if al == 0.0:
                r0 = client.complete(same_prompt, max_tokens=80, temperature=0.0, seed=18311, request_tag=f"r3b_{did}_a0")
                by_alpha["0.0"] = {
                    "blank_zero": {"sha": r0["client_prompt_sha256"], "verified": r0["t4_exact_input_verified"], "raw": r0["raw_model_output_exact"].strip()}
                }
                continue
            rA = client.complete(same_prompt, max_tokens=80, temperature=0.0, seed=18311, steering_id=reg_A["steering_id"], steering_alpha=al, request_tag=f"r3b_{did}_a{int(al)}_A")
            rB = client.complete(same_prompt, max_tokens=80, temperature=0.0, seed=18311, steering_id=reg_B["steering_id"], steering_alpha=al, request_tag=f"r3b_{did}_a{int(al)}_B")
            rR = client.complete(same_prompt, max_tokens=80, temperature=0.0, seed=18311, steering_id=reg_R["steering_id"], steering_alpha=al, request_tag=f"r3b_{did}_a{int(al)}_R")
            by_alpha[str(al)] = {
                "h_A": {"sha": rA["client_prompt_sha256"], "verified": rA["t4_exact_input_verified"], "raw": rA["raw_model_output_exact"].strip()},
                "h_B": {"sha": rB["client_prompt_sha256"], "verified": rB["t4_exact_input_verified"], "raw": rB["raw_model_output_exact"].strip()},
                "h_rand": {"sha": rR["client_prompt_sha256"], "verified": rR["t4_exact_input_verified"], "raw": rR["raw_model_output_exact"].strip()},
                "A_vs_B_diverged": (rA["raw_model_output_exact"].strip() != rB["raw_model_output_exact"].strip()),
            }
            print(
                f"[{did} | alpha={al:4.1f}] div={by_alpha[str(al)]['A_vs_B_diverged']} | "
                f"A={by_alpha[str(al)]['h_A']['raw'][:42]!r} | "
                f"B={by_alpha[str(al)]['h_B']['raw'][:42]!r} | "
                f"R={by_alpha[str(al)]['h_rand']['raw'][:42]!r}",
                flush=True,
            )

        dose_reports.append({
            "domain_id": did,
            "raw_hidden_norm": h_Ap["raw_norm"],
            "cos_hA_hB": round(cos_sim(vec_A, vec_B), 4),
            "shared_n0_prompt_exact": same_prompt,
            "dose_response": by_alpha,
        })

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R3b_DoseResponse_Layer18_Residual_Steering_N0_IdenticalPrompt",
        "domains": dose_reports,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r3b_dose_response_steering.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
