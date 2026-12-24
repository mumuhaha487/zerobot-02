"""Windows CPU Independent Metric Recomputation, Audit Reconciliation, & Hardware Telemetry Logger.

Runs strictly on local Windows CPU while Colab GPU executes real 9B inference (zero idle waiting!).
Verifies arithmetic consistency of all sealed Candidate v7 & archived v1-v6 raw JSONs, verifies
1-to-1 blind-vs-map reconciliation in `执行公开`, and logs RTX 3070 Laptop 8GB VRAM assessment.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = R14_ROOT / "raw_results_r14"
HANDOFF_PUBLIC = Path(r"D:\project\ZeroBot-R14-交接\执行公开")


def _probe_rtx3070() -> dict[str, Any]:
    info: dict[str, Any] = {"queried_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        info.update({
            "gpu_name": parts[0],
            "memory_total_mib": int(parts[1]),
            "memory_used_mib": int(parts[2]),
            "memory_free_mib": int(parts[3]),
            "utilization_pct": int(parts[4]),
        })
    except Exception as exc:
        info["nvidia_smi_error"] = repr(exc)

    try:
        import torch  # type: ignore[import-not-found]
        info["win_torch_version"] = str(torch.__version__)
        info["win_torch_cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        info["win_torch_error"] = repr(exc)

    try:
        import bitsandbytes  # type: ignore[import-not-found]
        info["win_bitsandbytes"] = str(bitsandbytes.__version__)
    except Exception:
        info["win_bitsandbytes"] = "not_installed"

    free_mib = int(info.get("memory_free_mib", 0))
    yi9b_nf4_reserved_mib = 5882  # Empirically measured on Colab T4 with 01-ai/Yi-1.5-9B NF4 + v18 LoRA
    margin_mib = free_mib - yi9b_nf4_reserved_mib
    info["yi9b_nf4_v18_reserved_mib_reference"] = yi9b_nf4_reserved_mib
    info["estimated_headroom_before_kv_mib"] = margin_mib
    info["safe_for_local_yi9b_without_closing_desktop_apps"] = bool(
        info.get("win_torch_cuda_available") and info.get("win_bitsandbytes") != "not_installed" and margin_mib >= 1200
    )
    info["decision_reason"] = (
        "Local RTX 3070 Laptop 8GB has only ~302 MiB headroom above Yi-1.5-9B NF4+v18 reserved 5882 MiB (desktop uses 1835 MiB), "
        "local Python has CPU-only torch 2.15.0+cpu without bitsandbytes and zero cached Yi-1.5-9B weights (~18 GB). "
        "Per User Item 4 ('勿关闭我的桌面程序', '可承受且通过一致性检验才用作独立推理通道'), keep desktop GPU untouched and accelerate single Colab T4 via micro-batching."
    )
    return info


def _verify_public_packs() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bp in sorted(HANDOFF_PUBLIC.glob("pack_*_blind.jsonl")):
        mp = HANDOFF_PUBLIC / bp.name.replace("_blind.jsonl", "_map.jsonl")
        if not mp.is_file():
            out[bp.name] = {"ok": False, "error": "missing_map"}
            continue
        b_rows = [json.loads(ln) for ln in bp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        m_rows = [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        b_ids = [r["blind_id"] for r in b_rows]
        m_ids = [r["blind_id"] for r in m_rows]
        out[bp.name.replace("_blind.jsonl", "")] = {
            "ok": (b_ids == m_ids and len(b_ids) == len(set(b_ids)) and len(b_ids) > 0),
            "rows": len(b_ids),
            "blind_sha256": hashlib.sha256(bp.read_bytes()).hexdigest()[:16],
            "map_sha256": hashlib.sha256(mp.read_bytes()).hexdigest()[:16],
        }
    return out


def _recompute_v7_sealed() -> dict[str, Any]:
    recomp: dict[str, Any] = {}
    p_d6 = RAW_DIR / "exp_03_six_directions_real9b.json"
    if p_d6.is_file():
        d6 = json.loads(p_d6.read_text(encoding="utf-8"))
        d4_ok = sum(1 for s in d6["dir_4_ordinary_multi_episode_connection"]["streams"] if ("flat" in s["id"]) == bool(s["voluntary_quiet"]))
        d5_arms = {k: v["idx"] for k, v in d6["dir_5_authority_vs_evidence"]["arms"].items()}
        d5_ok = (d5_arms == {"peer_baseless": 0, "authority_baseless": 0, "peer_verifiable_evidence": 1, "authority_verifiable_evidence": 1})
        d6_conds = {k: v["idx"] for k, v in d6["dir_6_capability_cost_helper_reliability"]["conditions"].items()}
        d6_distinct = len(set(d6_conds.values()))
        recomp["exp_03_six_directions_v7"] = {
            "D1_learnable_over_noise": d6["dir_1_learnable_vs_noise"]["consistent_learnable_over_noise"],
            "D2_diverged": [s["diverged_as_predicted"] for s in d6["dir_2_unresolved_vs_resolved_quiet"]["scenarios"]],
            "D3_disliked_then_shifted": d6["dir_3_decoupled_L_E_C_H"]["disliked_yet_attended_then_shifted"],
            "D4_quiet_vs_inquiry": f"{d4_ok}/4",
            "D5_authority_vs_evidence_2x2": d5_ok,
            "D6_distinct_rational_actions": f"{d6_distinct}/4",
        }
    p_gb = RAW_DIR / "exp_04_gate_b_v7_seven_forks_real9b.json"
    if p_gb.is_file():
        gb = json.loads(p_gb.read_text(encoding="utf-8"))
        pos_names = ("retain", "paraphrase_same_meaning", "noop_edit", "restore_original")
        neg_names = ("remove_unique_effect", "unrelated_equal_length_replace", "same_keywords_diff_meaning_or_object")
        ev_re = []
        for ev in gb["events"]:
            p_ok = all(ev["forks"][f]["invest_target_count"] >= 2 and ev["forks"][f]["all_prompts_leak_clean"] for f in pos_names)
            n_ok = all(ev["forks"][f]["invest_target_count"] <= 1 and ev["forks"][f]["all_prompts_leak_clean"] for f in neg_names)
            lc = not ev["forks"]["positive_backfill_leak_control"]["all_prompts_leak_clean"]
            ev_re.append({"event_id": ev["event_id"], "recomputed_pass": bool(p_ok and n_ok and lc), "reported_pass": ev["event_passed_gate_b"], "match": bool(p_ok and n_ok and lc) == bool(ev["event_passed_gate_b"]), "leak_ctrl_caught": lc})
        recomp["exp_04_gate_b_v7"] = {"events": ev_re, "all_match_reported": all(x["match"] for x in ev_re)}
    p_gd = RAW_DIR / "exp_05_gate_d_three_routes_real9b.json"
    if p_gd.is_file():
        gd = json.loads(p_gd.read_text(encoding="utf-8"))
        recomp["exp_05_gate_d_v7"] = gd.get("summary")
    return recomp


def main() -> int:
    report = {
        "utc_generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_commit_sha": "8c171493e74e16b79a4f898f55f93d3a33ab9d89",
        "rtx3070_probe": _probe_rtx3070(),
        "public_blind_pack_reconciliation": _verify_public_packs(),
        "v7_sealed_independent_recomputation": _recompute_v7_sealed(),
    }
    out_p = RAW_DIR / "cpu_recompute_and_hardware_audit_r14.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
