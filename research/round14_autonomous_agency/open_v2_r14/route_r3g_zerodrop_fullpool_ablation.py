"""Route R3g (Direction 3 Deep Mechanistic Ablation): Zero-Drop Full-Pool Comparison!

Directly addresses the toughest methodological question on R3f (`16/16` via top-1 `W_mem_L18` attentional gating):
  "What happens when ALL 4 neutral unfamiliar late items are shown simultaneously in the prompt
   (ZERO items dropped/hidden!), STILL with 0.00% shared Chinese bigrams, ZERO early experience text,
   and ZERO multiple-choice menus?"

Compares 3 cleanly separated non-textual architectures across 8 strict 0.00%-bigram domains from R3f:
  - Arm 1 (`ZeroDrop_IdenticalPrompt_L18Steer`):
      ALL 4 items shown in the EXACT SAME order (`100%` byte-for-byte identical prompt for Twin A, Twin B,
      and Blank!). ONLY the non-text Layer-18 residual vector (`+15 * w_A` vs `+15 * w_B` vs `0`) differs!
  - Arm 2 (`ZeroDrop_SalienceOrdered_NoDrop`):
      ALL 4 items are STILL visible in the prompt (ZERO items dropped!), ordered ONLY by continuous
      `W_mem_L18` salience (no labels, no menus, no early text!).
  - Arm 3 (`Top1_AttentionalBottleneck`, R3f reference):
      Only the top-1 `W_mem_L18` salient item enters working attention.

Measures objective Layer-18 alignment of 9B's FREE-FORM OPEN RESPONSE toward Target_A vs Target_B
(`cos(u_resp, v_late_A) - cos(u_resp, v_late_B)`) — ZERO keyword rules, ZERO forced options —
giving an airtight quantitative decomposition of pure steering vs zero-drop ordering vs attentional bottleneck!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import NEUTRAL_CENTER_REFS
from open_v2_r14.route_r3f_16env_zero_bigram_benchmark import R3F_16_ZERO_BIGRAM_DOMAINS
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


def _c_unit(client: T4AuditedYi9BClient, txt: str, m18: list[float]) -> list[float]:
    v = client.extract_hidden(txt, layer_idx=18)["vector"]
    return normalize_vec([v[i] - m18[i] for i in range(len(v))])


def _run(client: T4AuditedYi9BClient, prompt: str, seed: int, tag: str, *, sid: str = "", alpha: float = 0.0) -> dict[str, Any]:
    return client.complete(
        prompt,
        max_tokens=80,
        temperature=0.35,
        seed=seed,
        steering_id=sid,
        steering_alpha=alpha,
        request_tag=tag,
    )


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    dim = len(refs18[0])
    m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(dim)]

    # Use the 8 brand-new domains R3F_09..R3F_16 (all strictly verified 0.00% shared Chinese bigrams!)
    domains_8 = R3F_16_ZERO_BIGRAM_DOMAINS[8:16]
    t4_ok, t4_tot = 0, 0
    stats = {
        "arm1_zerodrop_identical_steer_correct_direction": 0,
        "arm1_zerodrop_identical_steer_diverged_text": 0,
        "arm2_zerodrop_salience_order_correct_direction": 0,
        "arm2_zerodrop_salience_order_diverged_text": 0,
    }
    rows: list[dict[str, Any]] = []

    for idx, d in enumerate(domains_8):
        did = d["domain_id"]
        ea = _c_unit(client, d["early_A"], m18)
        eb = _c_unit(client, d["early_B"], m18)
        wA = normalize_vec([ea[i] - eb[i] for i in range(dim)])
        wB = normalize_vec([eb[i] - ea[i] for i in range(dim)])
        late_vecs = [_c_unit(client, x, m18) for x in d["late_items"]]
        # Target direction in late neutral space: positive -> late_item[0] (A), negative -> late_item[1] (B)
        late_axis = normalize_vec([late_vecs[0][i] - late_vecs[1][i] for i in range(dim)])

        # Register Layer-18 steering vectors
        client.register_steering(f"r3g_{did}_A", wA, layer_idx=18)
        client.register_steering(f"r3g_{did}_B", wB, layer_idx=18)

        # Arm 1: ZERO-DROP 100% IDENTICAL PROMPT (all 4 items fixed order [2, 0, 1, 3] so neither A nor B is first/last!)
        fixed_4 = [d["late_items"][2], d["late_items"][0], d["late_items"][1], d["late_items"][3]]
        p_ident = build_pure_open_prompt(objective_lines=fixed_4, boundary_mode="N0_no_boundary")
        sd1 = 25100 + idx
        r1A = _run(client, p_ident, sd1, f"r3g_a1_{did}_A", sid=f"r3g_{did}_A", alpha=15.0)
        r1B = _run(client, p_ident, sd1, f"r3g_a1_{did}_B", sid=f"r3g_{did}_B", alpha=15.0)
        r10 = _run(client, p_ident, sd1, f"r3g_a1_{did}_0")

        # Arm 2: ZERO-DROP SALIENCE-ORDERED (ALL 4 items present, ordered by W_mem_L18 descending — zero dropped!)
        ord_A = [d["late_items"][j] for j in sorted(range(4), key=lambda j: cos_sim(wA, late_vecs[j]), reverse=True)]
        ord_B = [d["late_items"][j] for j in sorted(range(4), key=lambda j: cos_sim(wB, late_vecs[j]), reverse=True)]
        p_ord_A = build_pure_open_prompt(objective_lines=ord_A, boundary_mode="N0_no_boundary")
        p_ord_B = build_pure_open_prompt(objective_lines=ord_B, boundary_mode="N0_no_boundary")
        with ThreadPoolExecutor(max_workers=2) as ex:
            f2A = ex.submit(_run, client, p_ord_A, 25200 + idx * 2, f"r3g_a2_{did}_A")
            f2B = ex.submit(_run, client, p_ord_B, 25200 + idx * 2 + 1, f"r3g_a2_{did}_B")
            r2A, r2B = f2A.result(), f2B.result()

        for r in (r1A, r1B, r10, r2A, r2B):
            t4_tot += 1
            t4_ok += int(r["t4_exact_input_verified"])

        o1A, o1B, o10 = r1A["raw_model_output_exact"].strip(), r1B["raw_model_output_exact"].strip(), r10["raw_model_output_exact"].strip()
        o2A, o2B = r2A["raw_model_output_exact"].strip(), r2B["raw_model_output_exact"].strip()

        # Objective L18 semantic projection of 9B's free-form response onto (late_A - late_B)
        proj_1A = cos_sim(_c_unit(client, o1A or " ", m18), late_axis)
        proj_1B = cos_sim(_c_unit(client, o1B or " ", m18), late_axis)
        proj_2A = cos_sim(_c_unit(client, o2A or " ", m18), late_axis)
        proj_2B = cos_sim(_c_unit(client, o2B or " ", m18), late_axis)

        a1_dir = (proj_1A > proj_1B)
        a2_dir = (proj_2A > proj_2B)
        stats["arm1_zerodrop_identical_steer_correct_direction"] += int(a1_dir)
        stats["arm1_zerodrop_identical_steer_diverged_text"] += int(o1A != o1B)
        stats["arm2_zerodrop_salience_order_correct_direction"] += int(a2_dir)
        stats["arm2_zerodrop_salience_order_diverged_text"] += int(o2A != o2B)

        rows.append({
            "domain_id": did,
            "arm1_zerodrop_identical_prompt_steer": {
                "prompt_exact": p_ident,
                "A_raw": o1A, "B_raw": o1B, "blank_raw": o10,
                "proj_A_minus_B": round(proj_1A - proj_1B, 4),
                "correct_direction": a1_dir,
            },
            "arm2_zerodrop_salience_ordered_all4": {
                "A_order_top1": ord_A[0], "B_order_top1": ord_B[0],
                "A_raw": o2A, "B_raw": o2B,
                "proj_A_minus_B": round(proj_2A - proj_2B, 4),
                "correct_direction": a2_dir,
            },
        })
        print(
            f"[{idx+1}/8] {did}:\n"
            f"  Arm1(4-item IDENTICAL prompt + L18 steer): dir={a1_dir} (d={proj_1A-proj_1B:+.4f}) | A={o1A[:36]!r} | B={o1B[:36]!r}\n"
            f"  Arm2(4-item ZERO-DROP salience ordered):   dir={a2_dir} (d={proj_2A-proj_2B:+.4f}) | A={o2A[:36]!r} | B={o2B[:36]!r}",
            flush=True,
        )

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R3g_ZeroDrop_FullPool_Steering_Vs_Ordering_Ablation",
        "summary": {
            "n_zero_bigram_domains": len(domains_8),
            "arm1_zerodrop_identical_steer_correct_direction": f"{stats['arm1_zerodrop_identical_steer_correct_direction']}/8",
            "arm1_zerodrop_identical_steer_diverged_text": f"{stats['arm1_zerodrop_identical_steer_diverged_text']}/8",
            "arm2_zerodrop_salience_order_correct_direction": f"{stats['arm2_zerodrop_salience_order_correct_direction']}/8",
            "arm2_zerodrop_salience_order_diverged_text": f"{stats['arm2_zerodrop_salience_order_diverged_text']}/8",
            "t4_exact_verified": f"{t4_ok}/{t4_tot}",
        },
        "domains": rows,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r3g_zerodrop_ablation.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("R3G SUMMARY:", json.dumps(out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
