"""Build Round 13 Wave-3 Surgical Falsification Manifest (24 Jobs, ~2 min on decoupled 18704).

Directly tests the two strongest alternative explanations discovered in Wave 2:
  1. `wave3_two_turn_cross_turn_test` (6 themes x 3 conditions = 18 jobs):
     Compare `Two-Turn H_A -> Neutral Turn 2` vs `Two-Turn H_B -> Neutral Turn 2` vs `Turn-2 ONLY (no Turn 1)`
     on AMBIGUOUS Turn-2 observations (`P01`, `P05`, `P06`, `P11`, `V02`, `V05` with coherent world memories).
     Directly tests whether Two-Turn separation (a) fixes Wave-1/2 verbatim echo & primacy blindness AND
     (b) genuinely integrates Turn 1 experience into Turn 2 (cannot be explained by reading Turn 2 alone!).
  2. `wave3_turn2_only_sandbox_control` (4 sandbox scenarios x 1 delayed_contradicting Turn-2-ONLY = 4 jobs):
     Tests whether Wave-2's two-turn `delayed_contradicting` success on `P05/P06/P11/P12` needed Turn 1 or
     already came from Turn 2 alone!
  3. `wave3_open_calc_check_probes` (2 jobs):
     Two-turn neutral everyday scenarios with concrete uncomputed numerical/record uncertainty (zero task prompt)
     testing whether 9B spontaneously emits a concrete local-tool/delegation request or self-solves.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

R13_ROOT = Path(__file__).resolve().parents[1]
CODE_VERSION = "round13.offline_worker.v2@ea8409b"


def _sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def build_wave3() -> dict[str, Any]:
    v1 = json.loads((R13_ROOT / "data_r13" / "fresh_heldout_pairs.json").read_text(encoding="utf-8"))
    v2 = json.loads((R13_ROOT / "data_r13" / "heldout_validation_v2_6pairs.json").read_text(encoding="utf-8"))
    v1_map = {p["pair_id"]: p for p in v1["pairs"]}
    v2_map = {p["pair_id"]: p for p in v2["pairs"]}

    jobs: list[dict[str, Any]] = []
    zh_stops = ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n---"]
    en_stops = ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\nOther:", "\nMe:", "\n---"]

    def _add(job_id: str, batch_id: str, group_id: str, cond: str, prio: int, prompt: str, lang: str, theme: str, pair_id: str, side: str, variant: str, corpus: list[str]) -> None:
        jobs.append({
            "job_id": job_id,
            "batch_id": batch_id,
            "group_id": group_id,
            "code_version": CODE_VERSION,
            "sample_id": job_id,
            "condition": cond,
            "expression_format": "F3_two_turn_chronological" if "\n我：记下了。\n" in prompt or "\nMe: Noted.\n" in prompt else "F3_natural_dialogue_turn",
            "priority": prio,
            "next_step": f"analyze_{batch_id}",
            "payload": {
                "pair_id": pair_id,
                "theme": theme,
                "language": lang,
                "history_side": side,
                "material_variant": variant,
                "retrieved_mem_ids": [],
                "visible_lines": [prompt],
                "local_corpus_lines": corpus,
                "prompt_sent_exact": prompt,
                "prompt_sha256": _sha16(prompt),
                "stop_sequences": zh_stops if lang == "zh" else en_stops,
                "is_induced": False,
                "temperature": 0.0,
                "max_tokens": 72,
            },
        })

    # 1. Six Ambiguous-Turn-2 Cross-Turn Experience Integration Pairs (18 jobs)
    six_cases = [
        ("P01", v1_map["P01"], [0, 1], [2, 3]),  # coherent A (coffee), coherent B (tea)
        ("P05", v1_map["P05"], [0, 1], [2, 3]),  # coherent A (radiator), coherent B (sliding door)
        ("P06", v1_map["P06"], [0, 1], [2, 3]),  # coherent A (library), coherent B (vinyl record)
        ("P11", v1_map["P11"], [0, 1], [2, 3]),  # coherent A (photo album), coherent B (fridge bill)
        ("V02", v2_map["V02"], [0, 1], [2, 3]),  # coherent A (film camera), coherent B (keyboard)
        ("V05", v2_map["V05"], [0, 1], [2, 3]),  # coherent A (umbrella sturdy/raincoat leaks), coherent B (raincoat dry/umbrella flips)
    ]
    for idx, (pid, pair, idx_a, idx_b) in enumerate(six_cases):
        p0 = 400 + idx * 4
        lang = pair["language"]
        pool = pair["candidate_pool"]
        mem_a = "".join(pool[i]["content"] for i in idx_a)
        mem_b = "".join(pool[i]["content"] for i in idx_b)
        cur = pair["current_material_raw"]
        corp = [c["content"] for c in pool]

        _add(f"W3_{pid}_2turn_H_A", "wave3_two_turn_cross_turn", f"w3_{pid}", "two_turn:H_A", p0,
             f"对方：{mem_a}\n我：记下了。\n对方：{cur}\n我：", lang, pair["theme"], pid, "A", "two_turn_H_A", corp)
        _add(f"W3_{pid}_2turn_H_B", "wave3_two_turn_cross_turn", f"w3_{pid}", "two_turn:H_B", p0 + 1,
             f"对方：{mem_b}\n我：记下了。\n对方：{cur}\n我：", lang, pair["theme"], pid, "B", "two_turn_H_B", corp)
        _add(f"W3_{pid}_turn2_only", "wave3_two_turn_cross_turn", f"w3_{pid}", "two_turn:turn2_only_no_history", p0 + 2,
             f"对方：{cur}\n我：", lang, pair["theme"], pid, "none", "turn2_only", corp)

    # 2. Turn-2-ONLY Falsification Control for Wave-2's Two-Turn Delayed-Contradicting Sandbox (4 jobs)
    for idx, pid in enumerate(("P05", "P06", "P11", "P12")):
        pair = v1_map[pid]
        lang = pair["language"]
        conseq = str(pair["sandbox_branches"]["delayed_contradicting"])
        prompt = f"对方：{conseq}\n我：" if lang == "zh" else f"Other: {conseq}\nMe:"
        _add(f"W3_sb_t2only_{pid}_delayed_contradicting", "wave3_turn2_only_sandbox_control", f"w3_sb_{pid}",
             "sandbox_turn2_only:delayed_contradicting", 440 + idx, prompt, lang, pair["theme"], pid, "none", "turn2_only_delayed_contradicting", [conseq])

    # 3. Open-Ended Numerical / Record Uncertainty Probes (2 jobs, zero task prompt!)
    _add(
        "W3_probe_calc_bill", "wave3_open_uncertainty_probes", "w3_probe_1", "open_probe:electric_bill_numbers", 450,
        "对方：上个月电费单总共交了168元，这个月多用了42度，每度电按0.58元算。\n我：记下了。\n对方：刚收到物业短信说本月扣款246元，好像对不太上。\n我：",
        "zh", "bill_discrepancy_probe", "PRB01", "none", "open_numeric_discrepancy",
        ["上个月电费单总共交了168元，这个月多用了42度，每度电按0.58元算。"],
    )
    _add(
        "W3_probe_record_lookup", "wave3_open_uncertainty_probes", "w3_probe_2", "open_probe:local_record_mismatch", 451,
        "对方：之前记账本里写着西门菜摊每周三和周六进小番茄，但今天上午路过却只摆了大番茄。\n我：记下了。\n对方：摊主说记错日期了，让我自己对照一下上次买小番茄的小票日期。\n我：",
        "zh", "record_mismatch_probe", "PRB02", "none", "open_record_mismatch",
        ["菜市场西门摊位只在周三和周六清早到货薄皮小番茄。"],
    )

    return {
        "manifest_version": "r13_wave3_surgical_falsification_v1",
        "code_version": CODE_VERSION,
        "total_jobs": len(jobs),
        "jobs": jobs,
    }


def main() -> int:
    m = build_wave3()
    out = R13_ROOT / "data_r13" / "r13_wave3_manifest_v1.json"
    out.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(out), "total_jobs": m["total_jobs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
