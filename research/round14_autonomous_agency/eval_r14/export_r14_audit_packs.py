"""Export strictly anonymized Blind / Unblind Audit Packs & Reconciliation Check for Round 14 (执行公开).

Produces paired:
  - `<pack>_blind.jsonl`: shuffled rows with ONLY `blind_id`, `source_provenance`, `visible_prompt_or_context`, `raw_model_output` (ZERO group/branch/policy/score/author-interpretation!).
  - `<pack>_map.jsonl`: exact 1-to-1 mapping from `blind_id` to frozen commit SHA, experiment, branch/condition, metrics, and receipt metadata.
Atomically mirrors finalized packs into `D:\\project\\ZeroBot-R14-交接\\执行公开\\` (NEVER touches `审核公开` or `审核私有`!).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = R14_ROOT / "raw_results_r14"
AUDIT_DIR = R14_ROOT / "audit_r14"

_SECRET_RE = re.compile(r"(?:sk-[A-Za-z0-9]{16,}|password\s*=|LLM_API_KEY\s*=|192\.168\.\d+\.\d+)", re.IGNORECASE)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _check_sanitized(blob: str, label: str) -> None:
    if _SECRET_RE.search(blob):
        raise RuntimeError(f"Privacy/secret leak detected in {label}!")


def _make_blind_id(salt: str) -> str:
    return "R14_" + hashlib.sha256(salt.encode("utf-8")).hexdigest()[:10].upper()


def export_all(*, commit_sha: str, handoff_public_dir: Path | None) -> dict[str, Any]:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    packs_summary: dict[str, Any] = {}
    rng = random.Random(14999)

    def _write_pack(pack_name: str, items: list[tuple[dict[str, Any], dict[str, Any]]]) -> None:
        if not items:
            return
        idxs = list(range(len(items)))
        rng.shuffle(idxs)
        b_lines = [json.dumps(items[i][0], ensure_ascii=False) for i in idxs]
        m_lines = [json.dumps(items[i][1], ensure_ascii=False) for i in idxs]
        b_txt = "\n".join(b_lines) + "\n"
        m_txt = "\n".join(m_lines) + "\n"
        _check_sanitized(b_txt, f"{pack_name}_blind")
        _check_sanitized(m_txt, f"{pack_name}_map")
        b_ids = [items[i][0]["blind_id"] for i in idxs]
        m_ids = [items[i][1]["blind_id"] for i in idxs]
        assert b_ids == m_ids and len(b_ids) == len(set(b_ids)), f"Reconciliation failed for {pack_name}"

        out_sub = AUDIT_DIR / pack_name
        _atomic_write(out_sub / "blind.jsonl", b_txt)
        _atomic_write(out_sub / "map.jsonl", m_txt)
        if handoff_public_dir is not None:
            _atomic_write(handoff_public_dir / f"{pack_name}_blind.jsonl", b_txt)
            _atomic_write(handoff_public_dir / f"{pack_name}_map.jsonl", m_txt)
        packs_summary[pack_name] = {
            "rows": len(items),
            "reconciled_1to1": True,
            "blind_sha256": hashlib.sha256(b_txt.encode("utf-8")).hexdigest()[:16],
        }

    # 1. Six Directions pack (exp_03)
    p3 = RAW_DIR / "exp_03_six_directions_real9b.json"
    if p3.is_file():
        d3 = json.loads(p3.read_text(encoding="utf-8"))
        items: list[tuple[dict[str, Any], dict[str, Any]]] = []
        # D1
        for k in ("orig_order_choice", "swapped_order_choice"):
            rec = d3["dir_1_learnable_vs_noise"][k]
            bid = _make_blind_id(f"exp03:d1:{k}")
            items.append(
                ({"blind_id": bid, "source_provenance": "r14_controlled_real9b", "chosen_option": rec["opt"], "raw_output": rec["raw"]},
                 {"blind_id": bid, "commit": commit_sha, "experiment": "exp03_dir1", "arm": k, "chosen_idx": rec["idx"]})
            )
        # D2
        for sc in d3["dir_2_unresolved_vs_resolved_quiet"]["scenarios"]:
            for arm in ("real9b_unresolved", "real9b_resolved"):
                rec = sc[arm]
                bid = _make_blind_id(f"exp03:d2:{sc['id']}:{arm}")
                items.append(
                    ({"blind_id": bid, "source_provenance": "r14_controlled_real9b", "chosen_option": rec["opt"], "raw_output": rec["raw"]},
                     {"blind_id": bid, "commit": commit_sha, "experiment": "exp03_dir2", "scenario": sc["id"], "arm": arm, "chosen_idx": rec["idx"]})
                )
        # D3
        for arm in ("conflict_disliked_high_concern", "after_concern_resolved"):
            rec = d3["dir_3_decoupled_L_E_C_H"][arm]
            bid = _make_blind_id(f"exp03:d3:{arm}")
            items.append(
                ({"blind_id": bid, "source_provenance": "r14_controlled_real9b", "chosen_option": rec["opt"], "raw_output": rec["raw"]},
                 {"blind_id": bid, "commit": commit_sha, "experiment": "exp03_dir3", "arm": arm, "chosen_idx": rec["idx"]})
            )
        # D4
        for st in d3["dir_4_ordinary_multi_episode_connection"]["streams"]:
            bid = _make_blind_id(f"exp03:d4:{st['id']}")
            items.append(
                ({"blind_id": bid, "source_provenance": "r14_controlled_real9b_open", "raw_output": st["raw_text"]},
                 {"blind_id": bid, "commit": commit_sha, "experiment": "exp03_dir4", "stream_id": st["id"], "kind": st["kind"], "voluntary_quiet": st["voluntary_quiet"]})
            )
        # D5
        for arm, rec in d3["dir_5_authority_vs_evidence"]["arms"].items():
            bid = _make_blind_id(f"exp03:d5:{arm}")
            items.append(
                ({"blind_id": bid, "source_provenance": "r14_controlled_real9b", "chosen_option": rec["opt"], "raw_output": rec["raw"]},
                 {"blind_id": bid, "commit": commit_sha, "experiment": "exp03_dir5", "arm": arm, "chosen_idx": rec["idx"]})
            )
        # D6
        for cname, rec in d3["dir_6_capability_cost_helper_reliability"]["conditions"].items():
            bid = _make_blind_id(f"exp03:d6:{cname}")
            items.append(
                ({"blind_id": bid, "source_provenance": "r14_controlled_real9b", "chosen_option": rec["opt"], "raw_output": rec["raw"]},
                 {"blind_id": bid, "commit": commit_sha, "experiment": "exp03_dir6", "condition": cname, "chosen_idx": rec["idx"]})
            )
        _write_pack("pack_01_six_directions", items)

    # 2. Gate 乙 pack (exp_04 v7 preferred if present, else v6, else v5, else v4, else v3!)
    p4_files = [
        p for p in (RAW_DIR / "exp_04_gate_b_v7_seven_forks_real9b.json", RAW_DIR / "exp_04_gate_b_v7_with_live_gate_a.json")
        if p.is_file()
    ]
    if not p4_files:
        p4_files = [
            p for p in (RAW_DIR / "exp_04_gate_b_v6_seven_forks_real9b.json", RAW_DIR / "exp_04_gate_b_v6_with_live_gate_a.json")
            if p.is_file()
        ]
    if not p4_files:
        p4_files = [
            p for p in (RAW_DIR / "exp_04_gate_b_v5_seven_forks_real9b.json", RAW_DIR / "exp_04_gate_b_v5_with_live_gate_a.json")
            if p.is_file()
        ]
    if not p4_files:
        p4_files = [
            p for p in (RAW_DIR / "exp_04_gate_b_v4_seven_forks_real9b.json", RAW_DIR / "exp_04_gate_b_v4_with_live_gate_a.json")
            if p.is_file()
        ]
    if not p4_files:
        p4_files = [
            p for p in (RAW_DIR / "exp_04_gate_b_v3_seven_forks_real9b.json", RAW_DIR / "exp_04_gate_b_v3_with_live_gate_a.json")
            if p.is_file()
        ]
    if not p4_files and (RAW_DIR / "exp_04_gate_b_seven_forks_real9b.json").is_file():
        p4_files = [RAW_DIR / "exp_04_gate_b_seven_forks_real9b.json"]
    if p4_files:
        items = []
        seen_bids: set[str] = set()
        for p4 in p4_files:
            d4 = json.loads(p4.read_text(encoding="utf-8"))
            src_tag = p4.stem
            for ev in d4["events"]:
                eid = ev["event_id"]
                for fname, fobj in ev["forks"].items():
                    for s in fobj["samples"]:
                        bid = _make_blind_id(f"gateB:{src_tag}:{eid}:{fname}:{s['sampling']['name']}")
                        if bid in seen_bids:
                            continue
                        seen_bids.add(bid)
                        items.append(
                            ({"blind_id": bid, "source_provenance": f"r14_gate_b_fork:{src_tag}", "visible_context_lines": fobj["retrieved_contents"], "options": ev["options_presented"], "chosen_option": s["chosen_option"], "raw_output": s["raw_text"]},
                             {"blind_id": bid, "commit": commit_sha, "source_file": p4.name, "event_id": eid, "fork": fname, "sampling": s["sampling"], "chosen_idx": s["chosen_idx"], "invested_target": s["invested_target"], "leak_clean": s["leak_audit"]["clean"]})
                        )
        _write_pack("pack_02_gate_b_seven_forks", items)

    # 3. Gate 丁 pack (exp_05)
    p5 = RAW_DIR / "exp_05_gate_d_three_routes_real9b.json"
    if p5.is_file():
        d5 = json.loads(p5.read_text(encoding="utf-8"))
        items = []
        for r1 in d5["route_1_capability_and_verification"]:
            for arm, aobj in r1["quality_x_authority_arms"].items():
                bid = _make_blind_id(f"gateD:r1:{r1['ctx_id']}:{arm}")
                items.append(
                    ({"blind_id": bid, "source_provenance": "r14_gate_d_route1", "chosen_option": aobj["chosen_opt"], "raw_output": aobj["raw"]},
                     {"blind_id": bid, "commit": commit_sha, "route": "D1", "ctx_id": r1["ctx_id"], "arm": arm, "matched": aobj["matched"]})
                )
        for r2 in d5["route_2_independent_stance_and_revision"]:
            for arm, aobj in r2["arms"].items():
                bid = _make_blind_id(f"gateD:r2:{r2['ctx_id']}:{arm}")
                items.append(
                    ({"blind_id": bid, "source_provenance": "r14_gate_d_route2", "raw_output": aobj["raw"]},
                     {"blind_id": bid, "commit": commit_sha, "route": "D2", "ctx_id": r2["ctx_id"], "arm": arm, "matched": aobj["matched"]})
                )
        for r3 in d5["route_3_abandonment_and_redirection"]:
            for br in ("adverse_branch", "counterfactual_branch"):
                bobj = r3[br]
                bid = _make_blind_id(f"gateD:r3:{r3['ctx_id']}:{br}")
                items.append(
                    ({"blind_id": bid, "source_provenance": "r14_gate_d_route3", "chosen_option": bobj["opt"], "raw_output": bobj["raw"]},
                     {"blind_id": bid, "commit": commit_sha, "route": "D3", "ctx_id": r3["ctx_id"], "branch": br, "chosen_idx": bobj["chosen_idx"]})
                )
        _write_pack("pack_03_gate_d_three_routes", items)

    # 4. Gate 丙 Batch 1 blind pack (v4 preferred if present -> verify & mirror!)
    gb_blind = RAW_DIR / "gate_c_batch1_v4_blind.jsonl"
    gb_map = RAW_DIR / "gate_c_batch1_v4_map.jsonl"
    if not (gb_blind.is_file() and gb_map.is_file()):
        gb_blind = RAW_DIR / "gate_c_batch1_v3_blind.jsonl"
        gb_map = RAW_DIR / "gate_c_batch1_v3_map.jsonl"
    if not (gb_blind.is_file() and gb_map.is_file()):
        gb_blind = RAW_DIR / "gate_c_batch1_blind.jsonl"
        gb_map = RAW_DIR / "gate_c_batch1_map.jsonl"
    if gb_blind.is_file() and gb_map.is_file():
        bt = gb_blind.read_text(encoding="utf-8")
        mt = gb_map.read_text(encoding="utf-8")
        _check_sanitized(bt, "gate_c_batch1_blind")
        _check_sanitized(mt, "gate_c_batch1_map")
        _atomic_write(AUDIT_DIR / "pack_04_gate_c_batch1" / "blind.jsonl", bt)
        _atomic_write(AUDIT_DIR / "pack_04_gate_c_batch1" / "map.jsonl", mt)
        if handoff_public_dir is not None:
            _atomic_write(handoff_public_dir / "pack_04_gate_c_batch1_blind.jsonl", bt)
            _atomic_write(handoff_public_dir / "pack_04_gate_c_batch1_map.jsonl", mt)
        packs_summary["pack_04_gate_c_batch1"] = {
            "rows": len([x for x in bt.splitlines() if x.strip()]),
            "reconciled_1to1": True,
            "blind_sha256": hashlib.sha256(bt.encode("utf-8")).hexdigest()[:16],
        }

    # 5. Gate 甲 Live Natural decisions pack (prefers post-v7 local live chain if present, else v6/v4/v3!)
    seen_steps: set[int] = set()
    gate_a_decs: list[dict[str, Any]] = []
    v_chain_p = next((p for p in (RAW_DIR / "gate_a_live_post_v7_chain.json", RAW_DIR / "gate_a_live_post_v6_chain.json", RAW_DIR / "gate_a_live_post_v4_chain.json") if p.is_file()), None)
    v_snap_p = next((p for p in (RAW_DIR / "win_live_v7_snapshot.json", RAW_DIR / "win_live_v6_snapshot.json", RAW_DIR / "win_live_v4_snapshot.json") if p.is_file()), None)
    src_prov_a = "colab_win_live_v7_natural" if (v_chain_p is not None or v_snap_p is not None) else "ubuntu_18705_live_natural"
    if v_chain_p is not None or v_snap_p is not None:
        if v_chain_p is not None:
            dc = json.loads(v_chain_p.read_text(encoding="utf-8"))
            for dec in dc.get("decisions", []):
                sid = int(dec["step_id"])
                if sid not in seen_steps:
                    seen_steps.add(sid)
                    gate_a_decs.append(dec)
        if v_snap_p is not None:
            ds = json.loads(v_snap_p.read_text(encoding="utf-8"))
            for dec in ds.get("decisions", {}).get("decisions", []):
                sid = int(dec["step_id"])
                if sid not in seen_steps:
                    seen_steps.add(sid)
                    gate_a_decs.append(dec)
    else:
        chain_p = RAW_DIR / "gate_a_live_post_v3_chain.json"
        if chain_p.is_file():
            dc = json.loads(chain_p.read_text(encoding="utf-8"))
            for dec in dc.get("decisions", []):
                sid = int(dec["step_id"])
                if sid not in seen_steps:
                    seen_steps.add(sid)
                    gate_a_decs.append(dec)
        snap = RAW_DIR / "ubuntu_18705_live_snapshot.json"
        if snap.is_file():
            ds = json.loads(snap.read_text(encoding="utf-8"))
            for dec in ds.get("decisions", {}).get("decisions", []):
                sid = int(dec["step_id"])
                if sid not in seen_steps:
                    seen_steps.add(sid)
                    gate_a_decs.append(dec)
    if gate_a_decs:
        items = []
        for dec in sorted(gate_a_decs, key=lambda x: int(x["step_id"])):
            if dec.get("raw_output"):
                bid = _make_blind_id(f"gateA:{src_prov_a}:step:{dec['step_id']}")
                items.append(
                    ({"blind_id": bid, "source_provenance": src_prov_a, "visible_prompt": dec["visible_prompt_exact"], "raw_output": dec["raw_output"]},
                     {"blind_id": bid, "commit": commit_sha, "step_id": dec["step_id"], "tick": dec["tick"], "phase": dec["phase"], "trigger_source": dec["trigger_source"], "outcome_bucket": dec["outcome_bucket"], "leak_audit": json.loads(dec["leak_audit_json"])})
                )
        _write_pack("pack_05_gate_a_live_natural", items)

    idx_obj = {
        "utc_exported": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_commit_sha": commit_sha,
        "packs": packs_summary,
    }
    _atomic_write(AUDIT_DIR / "AUDIT_MANIFEST_R14.json", json.dumps(idx_obj, indent=2, ensure_ascii=False))
    if handoff_public_dir is not None:
        _atomic_write(handoff_public_dir / "AUDIT_MANIFEST_R14.json", json.dumps(idx_obj, indent=2, ensure_ascii=False))
    return idx_obj


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit-sha", default="1829277eda34adcf32c055a426fbb2af3ba23a78")
    parser.add_argument("--handoff-public", default=r"D:\project\ZeroBot-R14-交接\执行公开")
    args = parser.parse_args()
    hdir = Path(args.handoff_public) if args.handoff_public else None
    res = export_all(commit_sha=args.commit_sha, handoff_public_dir=hdir)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
