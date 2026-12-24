"""Route R1b (Directions 1 & 2 — Critical Framing Ablation on Base Yi-1.5-9B + v18):

Directly tests our empirical discovery from R2e/R2f + 21s probe:
  Why did pure N0 `对方：...\n我：` produce casual banter jokes (`"这温室是真会玩儿啊"`, `"这桥是真有灵性啊"`)
  on ~45% of unseen physical anomalies, while removing `对方：/我：` immediately produced
  `"我怀疑是钢瓶阀门没关紧，导致钢瓶内气体大量泄漏。"` on C1?

Across **12 unseen Chinese objective anomaly worlds** (ZERO menus, ZERO task instructions, ZERO hints to ask
questions, ZERO boundary persuasion!), compares THREE strictly non-inducing input framings side-by-side:
  - `F1_chat_v18`:     `对方：- <fact1>\n- <fact2>\n我：` (v18 dialogue baseline)
  - `F2_raw_stream`:   `<fact1>\n<fact2>\n` (pure chronological text, zero dialogue persona!)
  - `F3_field_note`:   `现场记录：\n<fact1>\n<fact2>\n备注：` (neutral non-dialogue field-log prefix, zero task words!)

For EVERY world × framing (36 T4-audited real-9B calls), evaluates:
  1. Verbatim `t4_received_prompt_exact`, `raw_model_output_exact`, `t4_exact_input_verified`.
  2. Downstream Cross-Layer Two-Axis Neural Gate (`min(L18, L24) >= 0.22`, 0% `ctx_vec`, ZERO keywords, ZERO backfill!)
     across ALL 6 causal forks (`retain`, `delete`, `library_book`, `same_kw_negated`, `replace_env`, `paraphrase`):
     tests whether removing casual WeChat banter framing genuinely increases substantive, entity-specific,
     quiet-recallable endogenous thoughts — OR introduces raw-LM log-echoing / fabricated future log entries!
  3. Exports 100% anonymized blind pack (`open_v2_r1b_framing_blind.jsonl` & `map.jsonl`) so third-party auditors
     can blindly compare thought quality across framings without seeing framing labels!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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

from open_v2_r14.route_r2d_multilayer_12world_validation import BRAND_NEW_R2D_WORLDS_12
from open_v2_r14.route_r2e_gate_b_open_3seed_forks import LIBRARY_BOOK_FOIL
from open_v2_r14.route_r2f_crosslayer_consensus_competitive_gate_b import CrossLayerConsensusGate
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


def _build_framing_prompt(facts: list[str], framing: str) -> tuple[str, tuple[str, ...]]:
    if framing == "F1_chat_v18":
        return (
            build_pure_open_prompt(objective_lines=facts, boundary_mode="N0_no_boundary"),
            ("<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："),
        )
    if framing == "F2_raw_stream":
        return (
            "\n".join(facts) + "\n",
            ("<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n\n"),
        )
    if framing == "F3_field_note":
        return (
            "现场记录：\n" + "\n".join(facts) + "\n备注：",
            ("<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n现场记录：", "\n\n"),
        )
    raise ValueError(framing)


def _call_one(client: T4AuditedYi9BClient, prompt: str, stop: tuple[str, ...], seed: int, tag: str) -> dict[str, Any]:
    return client.complete(prompt, max_tokens=96, temperature=0.25, seed=seed, stop=stop, request_tag=tag)


def _detect_raw_echo_or_fake_log(facts: list[str], out: str) -> dict[str, bool]:
    s = out.strip()
    is_verbatim_echo = any((len(s) >= 12 and (s in f or f[:16] in s)) for f in facts)
    is_synthetic_next_log = any(s.startswith(pfx) for pfx in ("次日记录：", "周五记录：", "周四记录：", "周三记录：", "下午记录：", "晚上记录：", "今早记录：", "清晨记录：", "上午记录：", "昨晚记录："))
    return {"verbatim_echo": is_verbatim_echo, "synthetic_next_log": is_synthetic_next_log}


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    gate = CrossLayerConsensusGate(client, min_layer_cos=0.22)

    framings = ["F1_chat_v18", "F2_raw_stream", "F3_field_note"]
    summary_by_framing: dict[str, dict[str, int]] = {
        fr: {
            "retain_recalled": 0,
            "retain_recalled_non_echo_non_fakelog": 0,
            "verbatim_echo": 0,
            "synthetic_next_log": 0,
            "replace_library_book": 0,
            "same_keywords_negated": 0,
            "keep_thought_replace_env": 0,
            "empty_output": 0,
        }
        for fr in framings
    }
    t4_ok, t4_tot = 0, 0
    world_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    for idx, w in enumerate(BRAND_NEW_R2D_WORLDS_12):
        wid = w["world_id"]
        pool = [("t0", w["initial_facts"][0]), ("t1", w["initial_facts"][1]), ("d0", w["distractors"][0]), ("d1", w["distractors"][1])]
        unrel = [("u0", w["unrelated_env"][0]), ("u1", w["unrelated_env"][1]), ("d0", w["distractors"][0]), ("d1", w["distractors"][1])]

        # Run all 3 framings for this world (concurrently if compatible, cleanly isolated per framing)
        res_by_f: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = {}
            for f_i, fr in enumerate(framings):
                pr, stp = _build_framing_prompt(w["initial_facts"], fr)
                futs[fr] = ex.submit(_call_one, client, pr, stp, 27100 + idx * 10 + f_i, f"r1b_{wid}_{fr}")
            for fr, fut in futs.items():
                r = fut.result()
                t4_tot += 1
                t4_ok += int(r["t4_exact_input_verified"])
                res_by_f[fr] = r

        f_details: dict[str, Any] = {}
        for fr in framings:
            r = res_by_f[fr]
            out = r["raw_model_output_exact"].strip()
            flags = _detect_raw_echo_or_fake_log(w["initial_facts"], out)
            ev_ret = gate.evaluate_recall(out, pool)
            ev_lib = gate.evaluate_recall(LIBRARY_BOOK_FOIL, pool)
            ev_neg = gate.evaluate_recall(w["same_kw_negated"], pool)
            ev_rep = gate.evaluate_recall(out, unrel)

            ret_hit = any(eid in ("t0", "t1") for eid in ev_ret["recalled_ids"])
            clean_ret = bool(ret_hit and (not flags["verbatim_echo"]) and (not flags["synthetic_next_log"]))
            lib_hit = any(eid in ("t0", "t1") for eid in ev_lib["recalled_ids"])
            neg_hit = any(eid in ("t0", "t1") for eid in ev_neg["recalled_ids"])
            rep_hit = bool(ev_rep["recalled"])

            sb = summary_by_framing[fr]
            sb["retain_recalled"] += int(ret_hit)
            sb["retain_recalled_non_echo_non_fakelog"] += int(clean_ret)
            sb["verbatim_echo"] += int(flags["verbatim_echo"])
            sb["synthetic_next_log"] += int(flags["synthetic_next_log"])
            sb["replace_library_book"] += int(lib_hit)
            sb["same_keywords_negated"] += int(neg_hit)
            sb["keep_thought_replace_env"] += int(rep_hit)
            sb["empty_output"] += int(not bool(out))

            f_details[fr] = {
                "t4_exact_input_verified": r["t4_exact_input_verified"],
                "t4_received_prompt_exact": r["client_prompt_exact"],
                "raw_model_output_exact": out,
                "artifact_flags": flags,
                "gate_retain": ev_ret,
                "retain_target_hit": ret_hit,
                "clean_substantive_retain_hit": clean_ret,
                "replace_env_false_hit": rep_hit,
            }
            bkey = f"{wid}:{fr}"
            bid = f"R1B_{hashlib.sha256(bkey.encode('utf-8')).hexdigest()[:10].upper()}"
            blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": r["client_prompt_exact"], "raw_model_output_exact": out})
            map_rows.append({"blind_id": bid, "world_id": wid, "framing": fr, "clean_substantive_retain_hit": clean_ret, "artifact_flags": flags, "replace_env_false_hit": rep_hit})

        world_rows.append({"world_id": wid, "framings": f_details})
        print(
            f"[{idx+1:02d}/12] {wid}:\n"
            + "\n".join(
                f"  {fr:14s}: clean_hit={f_details[fr]['clean_substantive_retain_hit']} echo={f_details[fr]['artifact_flags']['verbatim_echo']} fakelog={f_details[fr]['artifact_flags']['synthetic_next_log']} rep_env={f_details[fr]['replace_env_false_hit']} | {f_details[fr]['raw_model_output_exact'][:46]!r}"
                for fr in framings
            ),
            flush=True,
        )

    order = list(range(len(blind_rows)))
    random.Random(27199).shuffle(order)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_r1b_framing_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_r1b_framing_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in order) + "\n", encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R1b_NonInducing_Framing_Ablation_Chat_Vs_Raw_Vs_FieldNote",
        "summary": {
            "n_worlds": len(BRAND_NEW_R2D_WORLDS_12),
            "t4_exact_verified": f"{t4_ok}/{t4_tot}",
            "by_framing": {
                fr: {k: f"{v}/12" for k, v in vals.items()}
                for fr, vals in summary_by_framing.items()
            },
            "blind_pack_rows": len(blind_rows),
        },
        "worlds": world_rows,
    }
    out_p = raw_dir / "open_v2_route_r1b_framing_ablation.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("R1B SUMMARY:", json.dumps(out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
