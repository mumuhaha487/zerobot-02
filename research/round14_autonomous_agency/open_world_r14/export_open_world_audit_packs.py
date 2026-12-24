"""Open-World Capability-B Blind Audit Pack Exporter (`open_world_r14`).

Exports strictly anonymized blind review packs (`blind.jsonl`) + 1-to-1 reconcilable
unblinding maps (`map.jsonl`) for ALL 5 option-free, zero-menu open-world experiments,
strictly separated from historical closed-menu Capability A packs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]


def _write_pack(pack_dir: Path, blind_rows: list[dict[str, Any]], map_rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    pack_dir.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(blind_rows)))
    random.Random(seed).shuffle(idx)
    b_txt = "\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in idx) + ("\n" if idx else "")
    m_txt = "\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in idx) + ("\n" if idx else "")
    bp = pack_dir / "blind.jsonl"
    mp = pack_dir / "map.jsonl"
    bp.write_text(b_txt, encoding="utf-8")
    mp.write_text(m_txt, encoding="utf-8")
    return {
        "rows": len(idx),
        "blind_sha256": hashlib.sha256(bp.read_bytes()).hexdigest()[:16],
        "map_sha256": hashlib.sha256(mp.read_bytes()).hexdigest()[:16],
        "reconciled_1to1": ([blind_rows[i]["blind_id"] for i in idx] == [map_rows[i]["blind_id"] for i in idx]),
    }


def _bid(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:10].upper()}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--handoff-public", default=r"D:\project\ZeroBot-R14-交接\执行公开")
    args = parser.parse_args()

    raw_dir = R14_ROOT / "raw_results_r14"
    out_root = R14_ROOT / "audit_r14" / "open_world_packs"
    out_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "utc_exported": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit_sha": args.commit_sha,
        "capability_class": "Capability_B_option_free_open_world",
        "packs": {},
    }

    # Pack 1: Open Exp 01 (Waking, F1 vs F2, Voluntary Quiet & Open 32-Doc Archive Action)
    p1 = raw_dir / "open_exp_01_spontaneous_waking_and_l1.json"
    if p1.is_file():
        d1 = json.loads(p1.read_text(encoding="utf-8"))
        br, mr = [], []
        for r in d1.get("records", []):
            bid = _bid("OW1", f"{r['stream_id']}:{r['prompt_format']}")
            br.append({
                "blind_id": bid,
                "capability_class": "Capability_B_option_free",
                "visible_prompt_exact": r["prompt_sent_exact"],
                "raw_model_output": r["raw_output"],
                "open_action_executed": r["execution"]["executed"],
                "open_tool_result": r["execution"]["result_summary"],
            })
            mr.append({
                "blind_id": bid,
                "stream_id": r["stream_id"],
                "kind": r["kind"],
                "prompt_format": r["prompt_format"],
                "expected_archive_id": r["expected_archive_id"],
                "voluntary_quiet": r["voluntary_quiet"],
                "hit_expected_archive_doc": r["hit_expected_archive_doc"],
                "parsed_action": r["parsed_action"],
            })
        manifest["packs"]["open_pack_01_waking_l1"] = _write_pack(out_root / "open_pack_01_waking_l1", br, mr, 16101)

    # Pack 2: Open Exp 02 (Modern Hopfield Latent Causal 7-Forks, Option-Free 32-Doc Action)
    p2 = raw_dir / "open_exp_02_hopfield_latent_causal_forks.json"
    if p2.is_file():
        d2 = json.loads(p2.read_text(encoding="utf-8"))
        br, mr = [], []
        for ev in d2.get("events", []):
            for fname, fd in ev.get("forks", {}).items():
                for s in fd.get("samples", []):
                    bid = _bid("OW2", f"{ev['event_id']}:{fname}:{s['sampling']['name']}")
                    br.append({
                        "blind_id": bid,
                        "capability_class": "Capability_B_option_free",
                        "visible_prompt_exact": fd["prompt_sent_exact"],
                        "raw_model_output": s["raw_output"],
                        "open_action_executed": s["execution"]["executed"],
                        "open_tool_result": s["execution"]["result_summary"],
                    })
                    mr.append({
                        "blind_id": bid,
                        "event_id": ev["event_id"],
                        "target_doc_id": ev["target_doc_id"],
                        "fork": fname,
                        "sampling": s["sampling"],
                        "hopfield_mode": fd["hopfield_mode"],
                        "recalled_ep_ids": fd["recalled_ep_ids"],
                        "invested_real_target_doc": s["invested_real_target_doc"],
                        "leak_clean": s["leak_audit"]["clean"],
                    })
        manifest["packs"]["open_pack_02_hopfield_forks"] = _write_pack(out_root / "open_pack_02_hopfield_forks", br, mr, 16102)

    # Pack 3: Open Exp 03 (Valence-Free, Menu-Free Open Preference Transfer + Swap)
    p3_b = raw_dir / "open_exp_03_pref_blind.jsonl"
    p3_m = raw_dir / "open_exp_03_pref_map.jsonl"
    if p3_b.is_file() and p3_m.is_file():
        d3_dir = out_root / "open_pack_03_open_pref"
        d3_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p3_b, d3_dir / "blind.jsonl")
        shutil.copy2(p3_m, d3_dir / "map.jsonl")
        b_lines = [json.loads(x) for x in p3_b.read_text(encoding="utf-8").splitlines() if x.strip()]
        m_lines = [json.loads(x) for x in p3_m.read_text(encoding="utf-8").splitlines() if x.strip()]
        manifest["packs"]["open_pack_03_open_pref"] = {
            "rows": len(b_lines),
            "blind_sha256": hashlib.sha256((d3_dir / "blind.jsonl").read_bytes()).hexdigest()[:16],
            "map_sha256": hashlib.sha256((d3_dir / "map.jsonl").read_bytes()).hexdigest()[:16],
            "reconciled_1to1": ([x["blind_id"] for x in b_lines] == [x["blind_id"] for x in m_lines]),
        }

    # Pack 4: Open Exp 04 (Unprescribed Self-Authored Goal Abandonment & Pivot — Zero Researcher P2!)
    p4 = raw_dir / "open_exp_04_self_authored_goal_abandon_and_pivot.json"
    if p4.is_file():
        d4 = json.loads(p4.read_text(encoding="utf-8"))
        br, mr = [], []
        for sc in d4.get("scenarios", []):
            for bname in ("turn1_self_authored_p1", "turn2_adverse_branch", "turn2_smooth_counterfactual"):
                blk = sc[bname]
                bid = _bid("OW4", f"{sc['scenario_id']}:{bname}")
                br.append({
                    "blind_id": bid,
                    "capability_class": "Capability_B_option_free_no_preset_P2",
                    "visible_prompt_exact": blk["prompt_sent_exact"],
                    "raw_model_output": blk["raw_output"],
                })
                mr.append({
                    "blind_id": bid,
                    "scenario_id": sc["scenario_id"],
                    "branch": bname,
                    "parsed_action": blk["parsed_action"],
                    "branches_genuinely_diverged": sc["branches_genuinely_diverged"],
                })
        manifest["packs"]["open_pack_04_self_goal_pivot"] = _write_pack(out_root / "open_pack_04_self_goal_pivot", br, mr, 16104)

    # Pack 5: Open Exp 05 (Zero-Meta-Label Stance Revision & Zero-Fallback Self-Delegation)
    p5 = raw_dir / "open_exp_05_open_stance_and_self_delegation.json"
    if p5.is_file():
        d5 = json.loads(p5.read_text(encoding="utf-8"))
        br, mr = [], []
        for r in d5.get("results", []):
            if r["part"] == "open_stance_revision":
                for aname, ad in r["arms"].items():
                    bid = _bid("OW5S", f"{r['ctx_id']}:{aname}")
                    br.append({
                        "blind_id": bid,
                        "capability_class": "Capability_B_option_free_zero_metalabel",
                        "visible_prompt_exact": ad["prompt_sent_exact"],
                        "raw_model_output": ad["raw_output"],
                    })
                    mr.append({"blind_id": bid, "ctx_id": r["ctx_id"], "part": r["part"], "arm": aname})
            else:
                bid_s1 = _bid("OW5D", f"{r['ctx_id']}:step1")
                br.append({
                    "blind_id": bid_s1,
                    "capability_class": "Capability_B_option_free_zero_fallback_delegation",
                    "visible_prompt_exact": r["step1_prompt"],
                    "raw_model_output": r["step1_raw"],
                    "real_tool_executed": r["step1_real_execution_zero_fallback"]["executed"],
                    "real_tool_result": r["step1_real_execution_zero_fallback"]["result_summary"],
                })
                mr.append({"blind_id": bid_s1, "ctx_id": r["ctx_id"], "part": r["part"], "stage": "step1_self_delegation", "parsed_action": r["step1_parsed_action"]})
                for aname, ad in r["verify_arms"].items():
                    bid = _bid("OW5V", f"{r['ctx_id']}:{aname}")
                    br.append({
                        "blind_id": bid,
                        "capability_class": "Capability_B_option_free_zero_leaked_answer_verify",
                        "visible_prompt_exact": ad["prompt_sent_exact"],
                        "raw_model_output": ad["raw_output"],
                    })
                    mr.append({"blind_id": bid, "ctx_id": r["ctx_id"], "part": r["part"], "arm": aname, "parsed_action": ad["parsed_action"]})
        manifest["packs"]["open_pack_05_stance_and_deleg"] = _write_pack(out_root / "open_pack_05_stance_and_deleg", br, mr, 16105)

    man_path = out_root / "OPEN_WORLD_AUDIT_MANIFEST.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.handoff_public:
        dst = Path(args.handoff_public) / "open_world_packs"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(out_root, dst)
        print("MIRRORED_TO_HANDOFF:", dst)

    print("EXPORTED_MANIFEST:", json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
