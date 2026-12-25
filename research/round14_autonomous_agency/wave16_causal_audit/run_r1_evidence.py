"""r1 evidence status audit: H3, snn_reentry, Colab, 18706. Read-only; no model calls."""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path
import subprocess
import urllib.request
from typing import Any

HERE = Path(__file__).resolve().parent
R14 = HERE.parents[0]
RESEARCH = HERE.parents[1]
WORKTREE = HERE.parents[2]


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-runtime", required=True)
    ap.add_argument("--snapshot-summary", required=True)
    ap.add_argument("--out", default=str(HERE / "diagnostics" / "r1_evidence_status.json"))
    args = ap.parse_args()
    priv = Path(args.private_runtime)
    out: dict[str, Any] = {"run_id": "wave16_causal_audit_20261225T0115Z", "utc": _utc()}

    # 1. 18706 read-only status
    try:
        with urllib.request.urlopen("http://127.0.0.1:18706/api/status", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
        out["local_18706_status"] = {
            "reachable": True,
            "software_version": st.get("software_version"),
            "individual_id": st.get("individual_id"),
            "monotonic_tick": st.get("monotonic_tick"),
            "events_count": st.get("events_count"),
            "dedicated_natural_calls_1h": st.get("dedicated_natural_calls_1h"),
            "dedicated_natural_hourly_cap": st.get("dedicated_natural_hourly_cap"),
            "t4_verified_calls_total": st.get("t4_verified_calls_total"),
            "l18_axes_calibrated": st.get("l18_axes_calibrated"),
            "l18_thought_active": st.get("l18_thought_active"),
            "l18_thought_open_proj": st.get("l18_thought_open_proj"),
            "outcome_buckets": st.get("outcome_buckets"),
        }
    except Exception as exc:
        out["local_18706_status"] = {"reachable": False, "error_type": type(exc).__name__}

    snap = json.loads(Path(args.snapshot_summary).read_text(encoding="utf-8"))
    out["private_snapshot_summary"] = {
        "backup_utc": snap.get("backup_utc"), "size": snap.get("size"),
        "tables": {k: snap.get(k) for k in ("meta_v2", "events_v2", "decisions_v2", "dedicated_natural_budget_v2")},
        "outcomes": snap.get("outcomes"), "triggers": snap.get("triggers"),
        "max_tick": snap.get("max_tick"), "verified": snap.get("verified"),
    }

    # 2. H3 partial state
    h3a = json.loads((priv / "verify_h3_partial_h3a_done.json").read_text(encoding="utf-8"))
    counts = {k: len(h3a.get(k) or {}) for k in ("h3a", "h3b", "h3c_initial", "h3c_receipt_controls")}
    mi = h3a.get("model_identity") or {}
    raw_h3 = list((R14 / "raw_results_r14").glob("*h3*"))
    out["h3"] = {
        "historical_run_id": h3a.get("run_id"),
        "utc_started": h3a.get("utc_started"),
        "script_sha256": h3a.get("script_sha256"),
        "partial_counts": counts,
        "expected_counts_min": {"h3a": 140, "h3b": 42, "h3c_initial": 24, "h3c_receipt_controls_max": 32},
        "complete": bool(counts["h3a"] >= 140 and counts["h3b"] >= 42 and counts["h3c_initial"] >= 24),
        "model_identity": {
            "requested": mi.get("requested"), "config_name_or_path": mi.get("config_name_or_path"),
            "config_commit_hash": mi.get("config_commit_hash"), "adapter": mi.get("adapter"),
            "quantization": mi.get("quantization"),
            "note": "H3 uses independent Chat 9B without v18; diagnostic only, not formal individual.",
        },
        "raw_results_h3_files": [p.name for p in raw_h3],
        "status": "incomplete_partial_only" if not (counts["h3a"] >= 140 and counts["h3b"] >= 42 and counts["h3c_initial"] >= 24) else "complete",
    }

    # 3. snn_reentry real-run artifacts and dependencies
    snn = R14 / "snn_reentry"
    formal_names = {"manifest.json", "index.json", "trajectory.jsonl", "probe.jsonl", "failure.json"}
    artifacts = sorted(str(p.relative_to(snn)) for p in snn.rglob("*") if p.is_file() and p.name in formal_names)
    deps = {n: importlib.util.find_spec(n) is not None for n in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")}
    out["snn_reentry"] = {
        "formal_run_artifacts": artifacts,
        "real_model_executed_artifact_found": bool(artifacts),
        "local_deps": deps,
        "real_9b_loaded": False,
        "note": "No formal run artifacts under snn_reentry; missing peft/bitsandbytes/accelerate locally; CPU tests only.",
    }

    # 4. Colab sessions list (read-only; omit session ids)
    colab_info: dict[str, Any] = {"tool": "colab CLI", "target_session": "zerobot-r14-v4-t4"}
    try:
        p = subprocess.run(["colab", "sessions"], capture_output=True, text=True, timeout=45, encoding="utf-8", errors="replace")
        text = p.stdout + "\n" + p.stderr
        colab_info["returncode"] = p.returncode
        colab_info["listed_session_count"] = sum(1 for ln in text.splitlines() if "Hardware:" in ln)
        colab_info["target_session_listed"] = "zerobot-r14-v4-t4" in text
        colab_info["other_session_present"] = bool(colab_info["listed_session_count"])
        colab_info["remote_health_checked"] = False
        colab_info["remote_reason"] = "target session not listed; did not create/resume/reuse other sessions; offline does not imply stopped"
    except Exception as exc:
        colab_info["error_type"] = type(exc).__name__
    out["colab"] = colab_info

    # 5. Git/branch version (read-only)
    try:
        head = subprocess.run(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=15).stdout.strip()
        branch = subprocess.run(["git", "-C", str(WORKTREE), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, timeout=15).stdout.strip()
        out["git"] = {"branch": branch, "head": head}
    except Exception as exc:
        out["git"] = {"error_type": type(exc).__name__}

    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": args.out, "h3": out["h3"]["partial_counts"], "h3_complete": out["h3"]["complete"],
                      "snn_artifacts": artifacts, "colab_target": colab_info.get("target_session_listed"),
                      "18706_reachable": out["local_18706_status"].get("reachable")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
