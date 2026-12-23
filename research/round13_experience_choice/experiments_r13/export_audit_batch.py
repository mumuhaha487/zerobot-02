"""Export frozen sanitized Round 13 audit packs (`audit/<batch>/blind.jsonl` & `map.jsonl`) and mirror to ZeroBot-R13-audit.

Strict Audit-Handoff Guarantees (Item 23):
- `blind.jsonl`: ONLY randomized sample IDs (`R13-<batch>-<hex>`), sanitized complete visible inputs,
  exact raw visible outputs, missing/not-invoked markers, and necessary material source tags.
  STRICTLY hides: condition name, policy name, expression format label, history side, author interpretation, scores.
- `map.jsonl`: Full 1-to-1 unblinding mapping linking every random ID to code version, git commit, source,
  trigger, strategy, candidate memories, exact prompt hash, tool/delegation execution, budget slot, timestamps,
  model/LoRA returned, failure/exclusion reasons.
- Mirrors safe sanitized copies into `D:\\project\\ZeroBot-R13-audit\\<batch>\\` and checks for any auditor
  `findings-*.json` (reading findings strictly as data!).
- NEVER writes secrets, API keys, private host IPs, full home paths, or SQLite DBs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import shlex
import sys
from typing import Any
import paramiko

R13_ROOT = Path(__file__).resolve().parents[1]
R11_ROOT = R13_ROOT.parent / "round11_open_ended_individual"
if str(R11_ROOT) not in sys.path:
    sys.path.insert(0, str(R11_ROOT))

from deployment.deploy_ubuntu import _load_ssh_creds, _exec

LOCAL_AUDIT_MIRROR = Path(r"D:\project\ZeroBot-R13-audit")


def _sanitize_str(s: str) -> str:
    s = re.sub(r"/home/[A-Za-z0-9_.-]+", "<HOME>", s)
    s = re.sub(r"[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+", "<USER_HOME>", s)
    s = re.sub(r"\b192\.168\.\d+\.\d+\b", "<PRIVATE_HOST>", s)
    s = re.sub(r"(r13_offline:)[^:\s\"]+(:\d+:[0-9a-f]+)", r"\1<HOST>\2", s)
    return s


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_str(obj)
    if isinstance(obj, list):
        return [_sanitize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_obj(v) for k, v in obj.items()}
    return obj


def fetch_ubuntu_readonly_snapshot(env_txt: Path) -> dict[str, Any]:
    host, user, pw = _load_ssh_creds(env_txt)
    cl = paramiko.SSHClient()
    cl.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cl.connect(hostname=host, port=22, username=user, password=pw, timeout=15)
    try:
        out: dict[str, Any] = {"captured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        endpoints = {
            "r13_status": "http://127.0.0.1:18703/api/status",
            "r13_budget": "http://127.0.0.1:18703/api/budget",
            "r13_jobs": "http://127.0.0.1:18704/api/jobs",
            "r13_offline_status": "http://127.0.0.1:18704/api/status",
            "r13_offline_usage": "http://127.0.0.1:18704/api/usage",
            "r13_decisions": "http://127.0.0.1:18703/api/decisions",
            "r13_retained": "http://127.0.0.1:18703/api/retained",
            "r13_milestones": "http://127.0.0.1:18703/api/milestones",
            "orig_18701_status": "http://127.0.0.1:18701/api/status",
            "r12_18702_status": "http://127.0.0.1:18702/api/status",
        }
        for key, url in endpoints.items():
            rc, raw, _ = _exec(cl, f"curl -sS {url}", timeout=10)
            out[key] = json.loads(raw) if (rc == 0 and raw.strip().startswith("{")) else {"error": f"rc={rc}"}

        # Connectivity receipt file (if present)
        rc_c, conn_raw, _ = _exec(cl, f"cat /home/{user}/zerobot-individual-01-r13/data/connectivity_test_receipt.json 2>/dev/null || true", timeout=10)
        out["r13_connectivity_receipt"] = json.loads(conn_raw) if (rc_c == 0 and conn_raw.strip().startswith("{")) else None

        # Full read-only query of ALL non-idle natural-track decisions (so older calls like step_id=1 never scroll past LIMIT 50!)
        ro_py = (
            f"import json, sqlite3; "
            f"c=sqlite3.connect('file:/home/{user}/zerobot-individual-01-r13/data/r13_individual.sqlite3?mode=ro', uri=True); "
            f"c.row_factory=sqlite3.Row; "
            f"rows=[dict(r) for r in c.execute(\"SELECT * FROM decision_chain_log WHERE outcome_bucket != 'not_invoked_no_opportunity' ORDER BY step_id ASC\").fetchall()]; "
            f"print(json.dumps(rows, ensure_ascii=False)); c.close()"
        )
        rc_ro, ro_raw, _ = _exec(cl, f"/home/{user}/zerobot-individual-01-r13/.venv/bin/python -B -c {shlex.quote(ro_py)}", timeout=15)
        if rc_ro == 0 and ro_raw.strip().startswith("["):
            out["r13_non_idle_decisions_all"] = json.loads(ro_raw)
        else:
            out["r13_non_idle_decisions_all"] = []

        # Zero-touch service PID verification
        _, ps_raw, _ = _exec(
            cl,
            "systemctl --user show zerobot-individual-01.service zerobot-individual-01-r12-replica.service zerobot-individual-01-r13.service zerobot-r13-offline-worker.service -p Id,MainPID,ActiveState,ActiveEnterTimestamp",
            timeout=10,
        )
        out["systemd_units"] = ps_raw.strip()
        return _sanitize_obj(out)
    finally:
        cl.close()


def export_batch_audit(
    snapshot: dict[str, Any],
    *,
    batch_name: str,
    include_batch_ids: list[str],
    include_natural_decisions: bool = False,
    seed: int = 1323,
    git_commit: str = "uncommitted",
) -> dict[str, Any]:
    jobs = (snapshot.get("r13_jobs") or {}).get("jobs", [])
    selected_jobs = [j for j in jobs if j.get("batch_id") in include_batch_ids]

    records: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for j in selected_jobs:
        jid = str(j["job_id"])
        rid = f"R13-{batch_name}-{hashlib.sha256((jid + ':' + str(seed)).encode('utf-8')).hexdigest()[:8].upper()}"
        payload = j.get("payload") or {}
        rec_wrap = j.get("receipt") or {}
        rec = rec_wrap.get("receipt") or {}
        status = str(j.get("status", "pending"))

        if status == "done" and rec.get("ok"):
            call_state = "completed_9b"
            raw_out = str(rec.get("raw_text_exact", ""))
        elif status == "failed":
            call_state = f"failed:{rec.get('error', j.get('notes', 'unknown'))}"
            raw_out = ""
        else:
            call_state = f"not_yet_executed:{status}"
            raw_out = ""

        blind_row = {
            "sample_id": rid,
            "call_state": call_state,
            "material_source": str(payload.get("theme", "unknown")),
            "language": str(payload.get("language", "unknown")),
            "visible_input_exact": str(payload.get("prompt_sent_exact", "")),
            "visible_output_raw": raw_out,
        }
        map_row = {
            "sample_id": rid,
            "job_id": jid,
            "batch_id": str(j.get("batch_id", "")),
            "group_id": str(j.get("group_id", "")),
            "code_version": str(j.get("code_version", "")),
            "runner_version": str(j.get("runner_version") or rec_wrap.get("runner_version") or "pre_amendment_v1"),
            "worker_id": str(j.get("worker_id") or rec_wrap.get("worker_id") or ""),
            "attempt_id": str(j.get("attempt_id") or rec_wrap.get("attempt_id") or ""),
            "enqueued_at": j.get("created_at"),
            "claimed_at": j.get("claimed_at"),
            "sent_at": j.get("sent_at"),
            "completed_at": j.get("completed_at"),
            "flushed_at": j.get("flushed_at"),
            "queue_wait_sec": j.get("queue_wait_sec"),
            "inference_sec": j.get("inference_sec"),
            "wait_reason": str(j.get("wait_reason") or ""),
            "git_commit": git_commit,
            "condition": str(j.get("condition", "")),
            "expression_format": str(j.get("expression_format", "")),
            "is_induced_expression": bool(payload.get("is_induced", False)),
            "history_side": str(payload.get("history_side", "none")),
            "material_variant": str(payload.get("material_variant", "")),
            "retrieved_mem_ids": payload.get("retrieved_mem_ids", []),
            "filtered_out_top": payload.get("filtered_out_top", []),
            "prompt_sha256": str(payload.get("prompt_sha256", "")),
            "temperature": payload.get("temperature"),
            "max_tokens": payload.get("max_tokens"),
            "status": status,
            "budget_slot_id": j.get("budget_slot_id"),
            "completed_utc": rec_wrap.get("utc_completed"),
            "model_requested": rec.get("model_requested"),
            "model_returned": rec.get("model_returned"),
            "active_lora_returned": rec.get("active_lora_returned"),
            "http_status": rec.get("http_status"),
            "prompt_tokens": rec.get("prompt_tokens"),
            "completion_tokens": rec.get("completion_tokens"),
            "total_tokens": rec.get("total_tokens"),
            "latency_sec": rec.get("latency_sec"),
            "voluntary_no_action": rec_wrap.get("voluntary_no_action"),
            "delegation_parsed": rec_wrap.get("delegation_parsed"),
            "delegation_execution": rec_wrap.get("delegation_execution"),
            "notes": str(j.get("notes", "")),
        }
        records.append((blind_row, map_row))

    if include_natural_decisions:
        decs = snapshot.get("r13_non_idle_decisions_all") or (snapshot.get("r13_decisions") or {}).get("decisions", [])
        for d in decs:
            if d.get("outcome_bucket") not in ("visible_output_recorded", "model_voluntary_no_action", "post_filter_intercepted", "delegation_executed_local", "delegation_intent_only"):
                continue
            sid_key = f"natural_step_{d['step_id']}"
            rid = f"R13-{batch_name}-{hashlib.sha256((sid_key + ':' + str(seed)).encode('utf-8')).hexdigest()[:8].upper()}"
            vis = json.loads(d.get("visible_materials_json") or "{}")
            act = json.loads(d.get("actual_choice_json") or "{}")
            con = json.loads(d.get("consequence_json") or "{}")
            blind_row = {
                "sample_id": rid,
                "call_state": "completed_9b_natural_track",
                "material_source": "natural_observation_timeline",
                "language": "mixed",
                "visible_input_exact": str(vis.get("prompt_sent_exact", "")),
                "visible_output_raw": str(act.get("raw_output", "")),
            }
            map_row = {
                "sample_id": rid,
                "job_id": sid_key,
                "batch_id": "natural_observation",
                "group_id": "natural_track",
                "code_version": str((snapshot.get("r13_status") or {}).get("software_version", "")),
                "git_commit": git_commit,
                "condition": f"natural:{d.get('trigger_source')}",
                "mechanism": str(d.get("mechanism", "")),
                "trigger_source": str(d.get("trigger_source", "")),
                "outcome_bucket": str(d.get("outcome_bucket", "")),
                "tick": d.get("tick"),
                "retrieved_mem_ids": vis.get("selected_ids", []),
                "is_induced_expression": bool(vis.get("is_induced", False)),
                "model_returned": act.get("model_returned"),
                "active_lora_returned": act.get("active_lora"),
                "latency_sec": act.get("latency_sec"),
                "budget_slot_id": act.get("slot_id"),
                "consequence": con,
            }
            records.append((blind_row, map_row))

    # Deterministic shuffle for blind pack!
    rng = random.Random(seed)
    rng.shuffle(records)

    audit_dir = R13_ROOT / "audit" / batch_name
    audit_dir.mkdir(parents=True, exist_ok=True)
    blind_path = audit_dir / "blind.jsonl"
    map_path = audit_dir / "map.jsonl"

    blind_lines = [json.dumps(b, ensure_ascii=False) for b, _ in records]
    map_lines = [json.dumps(m, ensure_ascii=False) for _, m in records]
    blind_path.write_text("\n".join(blind_lines) + ("\n" if blind_lines else ""), encoding="utf-8")
    map_path.write_text("\n".join(map_lines) + ("\n" if map_lines else ""), encoding="utf-8")

    # Mirror safe sanitized copies to D:\project\ZeroBot-R13-audit\<batch_name>\
    mirror_dir = LOCAL_AUDIT_MIRROR / batch_name
    mirror_dir.mkdir(parents=True, exist_ok=True)
    (mirror_dir / "blind.jsonl").write_text(blind_path.read_text(encoding="utf-8"), encoding="utf-8")
    (mirror_dir / "map.jsonl").write_text(map_path.read_text(encoding="utf-8"), encoding="utf-8")

    # Check if auditor has deposited any findings-<batch>.json (read strictly as data)
    findings_files = sorted(str(p.name) for p in LOCAL_AUDIT_MIRROR.glob("findings-*.json")) if LOCAL_AUDIT_MIRROR.is_dir() else []

    return {
        "batch_name": batch_name,
        "total_records": len(records),
        "completed_records": sum(1 for b, _ in records if b["call_state"].startswith("completed_9b")),
        "pending_records": sum(1 for b, _ in records if b["call_state"].startswith("not_yet_executed")),
        "blind_path": str(blind_path),
        "map_path": str(map_path),
        "mirror_dir": str(mirror_dir),
        "auditor_findings_detected": findings_files,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-txt", default=r"D:\project\zerobot-02\env.txt")
    parser.add_argument("--batch-name", default="batch_01")
    parser.add_argument("--batch-ids", nargs="+", default=["batch_01_format_audit"])
    parser.add_argument("--include-natural", action="store_true")
    parser.add_argument("--git-commit", default="e4b237bd9add6e272cbb50caeb0e6eb037758cda")
    args = parser.parse_args()

    snap = fetch_ubuntu_readonly_snapshot(Path(args.env_txt))
    snap_path = R13_ROOT / "raw_results_r13" / f"ubuntu_live_snapshot_{args.batch_name}.json"
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    snap_path.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")

    res = export_batch_audit(
        snap,
        batch_name=args.batch_name,
        include_batch_ids=list(args.batch_ids),
        include_natural_decisions=bool(args.include_natural),
        git_commit=args.git_commit,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
