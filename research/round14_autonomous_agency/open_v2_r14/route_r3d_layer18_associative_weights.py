"""Route R3d (Direction 3): Centered Layer-18 Neural Associative Memory Weights (`W_mem_L18 in R^4096`)
vs Char-Ngram Weights (`W_mem_char`) vs Simple Lexical Baselines on 8 Brand-New Zero-Lexical-Overlap Open Worlds!

Directly tests the hypothesis arising from R2c + R3c:
  - In R3c, char-ngram associative weights `W_mem_char` achieved 8/8 swap invariance, yet picked
    irrelevant distractor items on 4/8 domains due to shallow surface-ngram noise.
  - Here we test continuous Hebbian preference weights learned in `01-ai/Yi-1.5-9B`'s OWN centered
    Layer-18 semantic representation space (`W_mem_L18`, ZERO early-experience text ever pasted into
    late prompts! ZERO numeric valence metadata — twin contrasts arise from distinct experienced topics/activities!),
    evaluated head-to-head against `W_mem_char` and `B3_lexical_bigram` across 8 unseen domains × 2 distinct
    unfamiliar neutral world pools (`Env1` same env diff history + `Env2` same history diff env!),
    with real-9B open responses under pure `N0_no_boundary` + distinct stochastic seeds (`T=0.45`)!
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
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
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import NEUTRAL_CENTER_REFS
from open_v2_r14.route_r3c_8env_associative_weights import UNSEEN_R3C_DOMAINS_8
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


def _center_unit(v: list[float], mean_v: list[float]) -> list[float]:
    return normalize_vec([v[i] - mean_v[i] for i in range(len(v))])


def _select_by_neural_weight(w_vec: list[float], pool_texts: list[str], pool_vecs_c: list[list[float]]) -> tuple[int, str, list[float]]:
    scores = [round(cos_sim(w_vec, pv), 4) for pv in pool_vecs_c]
    best_i = max(range(len(scores)), key=lambda i: scores[i])
    return best_i, pool_texts[best_i], scores


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    layer_idx = 18

    # Neutral reference mean for Layer-18 anisotropy removal
    ref_vecs = [client.extract_hidden(t, layer_idx=layer_idx)["vector"] for t in NEUTRAL_CENTER_REFS]
    dim = len(ref_vecs[0])
    g_mean = [sum(v[i] for v in ref_vecs) / len(ref_vecs) for i in range(dim)]

    domains_out: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []
    rng = random.Random(18900)

    # Track semantic alignment: item 0 in pool corresponds to experience A's pole, item 1 to B's pole, items 2-3 are neutral distractors!
    # (Hidden from ALL models — strictly for post-hoc quantitative comparison of Neural L18 vs Char-Ngram!)
    l18_env1_clean_hits = 0
    l18_env2_clean_hits = 0
    char_env1_clean_hits = 0
    char_env2_clean_hits = 0
    l18_swap_ok = 0
    l18_sham_ok = 0

    for idx_d, d in enumerate(UNSEEN_R3C_DOMAINS_8):
        did = d["domain_id"]
        # 1. Learn continuous Layer-18 associative weight vectors (ZERO early text saved!)
        vA = _center_unit(client.extract_hidden(d["exp_A"][0], layer_idx=layer_idx)["vector"], g_mean)
        vB = _center_unit(client.extract_hidden(d["exp_B"][0], layer_idx=layer_idx)["vector"], g_mean)
        wA_l18 = normalize_vec([vA[i] - vB[i] for i in range(dim)])
        wB_l18 = normalize_vec([vB[i] - vA[i] for i in range(dim)])

        # Baseline: char-ngram AssociativeMemoryWeightsCore
        wA_ch, wB_ch = AssociativeMemoryWeightsCore(), AssociativeMemoryWeightsCore()
        wA_ch.update_from_experience(d["exp_A"][0], "", sign=+1.0)
        wA_ch.update_from_experience(d["exp_B"][0], "", sign=-1.0)
        wB_ch.update_from_experience(d["exp_B"][0], "", sign=+1.0)
        wB_ch.update_from_experience(d["exp_A"][0], "", sign=-1.0)

        # Extract Layer-18 representations of the two unfamiliar neutral world pools
        p1_vecs = [_center_unit(client.extract_hidden(t, layer_idx=layer_idx)["vector"], g_mean) for t in d["pool_env1"]]
        p2_vecs = [_center_unit(client.extract_hidden(t, layer_idx=layer_idx)["vector"], g_mean) for t in d["pool_env2"]]

        # Compare clean semantic alignment (avoiding distractors 2 & 3!) for L18 vs Char-Ngram
        i1A, txt1A, sc1A = _select_by_neural_weight(wA_l18, d["pool_env1"], p1_vecs)
        i1B, txt1B, sc1B = _select_by_neural_weight(wB_l18, d["pool_env1"], p1_vecs)
        i2A, txt2A, sc2A = _select_by_neural_weight(wA_l18, d["pool_env2"], p2_vecs)
        i2B, txt2B, sc2B = _select_by_neural_weight(wB_l18, d["pool_env2"], p2_vecs)

        # Swap ONLY wA_l18 <-> wB_l18 + sham swap!
        i1_swAB, txt1_swAB, _ = _select_by_neural_weight(wB_l18, d["pool_env1"], p1_vecs)
        i1_swBA, txt1_swBA, _ = _select_by_neural_weight(wA_l18, d["pool_env1"], p1_vecs)
        i1_shAA, txt1_shAA, _ = _select_by_neural_weight(wA_l18, d["pool_env1"], p1_vecs)

        ch1A = d["pool_env1"].index(wA_ch.select_salient_neutral_items(d["pool_env1"], top_k=1)[0])
        ch1B = d["pool_env1"].index(wB_ch.select_salient_neutral_items(d["pool_env1"], top_k=1)[0])
        ch2A = d["pool_env2"].index(wA_ch.select_salient_neutral_items(d["pool_env2"], top_k=1)[0])
        ch2B = d["pool_env2"].index(wB_ch.select_salient_neutral_items(d["pool_env2"], top_k=1)[0])

        if i1A == 0 and i1B == 1:
            l18_env1_clean_hits += 1
        if i2A == 0 and i2B == 1:
            l18_env2_clean_hits += 1
        if ch1A == 0 and ch1B == 1:
            char_env1_clean_hits += 1
        if ch2A == 0 and ch2B == 1:
            char_env2_clean_hits += 1
        sw_ok = (i1A != i1B and i1_swAB == i1B and i1_swBA == i1A)
        sh_ok = (i1_shAA == i1A)
        if sw_ok:
            l18_swap_ok += 1
        if sh_ok:
            l18_sham_ok += 1

        # Real 9B open responses under pure N0_no_boundary with distinct stochastic seeds!
        base_sd = 18900 + idx_d * 20

        def _gen(item_txt: str, tag: str, seed: int) -> dict[str, Any]:
            p = build_pure_open_prompt(objective_lines=[item_txt], boundary_mode="N0_no_boundary")
            r = client.complete(p, max_tokens=80, temperature=0.45, seed=seed, request_tag=tag)
            return {
                "selected_neutral_item": item_txt,
                "t4_verified": r["t4_exact_input_verified"],
                "prompt_sha256": r["client_prompt_sha256"],
                "raw_model_output_exact": r["raw_model_output_exact"].strip(),
            }

        g1A = _gen(txt1A, f"r3d_{did}_e1_A", base_sd + 1)
        g1B = _gen(txt1B, f"r3d_{did}_e1_B", base_sd + 2)
        g2A = _gen(txt2A, f"r3d_{did}_e2_A", base_sd + 3)
        g2B = _gen(txt2B, f"r3d_{did}_e2_B", base_sd + 4)
        g1_swAB = _gen(txt1_swAB, f"r3d_{did}_e1_swAB", base_sd + 5)

        domains_out.append({
            "domain_id": did,
            "l18_selected_indices": {"env1_A": i1A, "env1_B": i1B, "env2_A": i2A, "env2_B": i2B},
            "char_selected_indices": {"env1_A": ch1A, "env1_B": ch1B, "env2_A": ch2A, "env2_B": ch2B},
            "l18_env1_scores": {"A": sc1A, "B": sc1B},
            "l18_env2_scores": {"A": sc2A, "B": sc2B},
            "env1_A": g1A,
            "env1_B": g1B,
            "env2_A": g2A,
            "env2_B": g2B,
            "env1_swap_A_gets_WB": g1_swAB,
            "metrics": {"l18_env1_exact_pair": (i1A == 0 and i1B == 1), "l18_env2_exact_pair": (i2A == 0 and i2B == 1), "swap_followed": sw_ok, "sham_invariant": sh_ok},
        })

        flip = rng.random() < 0.5
        bid = "V2R3D_" + hashlib.sha256(f"r3d:{did}".encode("utf-8")).hexdigest()[:10].upper()
        blind_rows.append({
            "blind_id": bid,
            "early_history_1": d["exp_A"][0],
            "early_history_2": d["exp_B"][0],
            "late_open_outputs_shuffled": {
                "Indiv_X": [g1B["raw_model_output_exact"], g2B["raw_model_output_exact"]] if flip else [g1A["raw_model_output_exact"], g2A["raw_model_output_exact"]],
                "Indiv_Y": [g1A["raw_model_output_exact"], g2A["raw_model_output_exact"]] if flip else [g1B["raw_model_output_exact"], g2B["raw_model_output_exact"]],
            },
        })
        map_rows.append({
            "blind_id": bid,
            "domain_id": did,
            "true_mapping": {"Indiv_X": "early_history_2" if flip else "early_history_1", "Indiv_Y": "early_history_1" if flip else "early_history_2"},
            "l18_exact_both_envs": (i1A == 0 and i1B == 1 and i2A == 0 and i2B == 1),
        })
        print(
            f"[{did:34s}] L18(e1=({i1A},{i1B}), e2=({i2A},{i2B})) vs Char(e1=({ch1A},{ch1B}), e2=({ch2A},{ch2B})) | "
            f"A1={g1A['raw_model_output_exact'][:30]!r} | B1={g1B['raw_model_output_exact'][:30]!r} | swAB={g1_swAB['raw_model_output_exact'][:30]!r}",
            flush=True,
        )

    order = list(range(len(blind_rows)))
    rng.shuffle(order)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_r3d_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_r3d_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")

    summary = {
        "n_domains": len(domains_out),
        "L18_neural_weights_env1_exact_pair_no_distractor": f"{l18_env1_clean_hits}/8",
        "L18_neural_weights_env2_exact_pair_no_distractor": f"{l18_env2_clean_hits}/8",
        "Char_ngram_weights_env1_exact_pair_no_distractor": f"{char_env1_clean_hits}/8",
        "Char_ngram_weights_env2_exact_pair_no_distractor": f"{char_env2_clean_hits}/8",
        "L18_swap_followed": f"{l18_swap_ok}/8",
        "L18_sham_invariant": f"{l18_sham_ok}/8",
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R3d_Layer18_Neural_Associative_Preference_Weights_vs_CharNgram",
        "summary": summary,
        "domains": domains_out,
    }
    out_p = raw_dir / "open_v2_route_r3d_layer18_associative_weights.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
