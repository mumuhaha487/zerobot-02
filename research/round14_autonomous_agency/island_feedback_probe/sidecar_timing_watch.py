"""Read-only prospective timing sidecar observer for a running isolated_life_v1 individual.

Strictly read-only on the live archive (SQLite URI ?mode=ro online backup to --out-dir/backups
and tailing the log file). Zero model inference, zero GPU usage, zero writes to the live dir,
zero hardcoded private paths or run IDs.

For each completed generation event snapshot, predicts the next first spike across 4 isolated
branches (orig_writeback, no_writeback with trigger already consumed, only_w_rec, only_fast_vars)
using exact archived PlasticSNN + PCG64 RNG. Never guesses missing intermediate writebacks.
"""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import argparse
import ctypes
import datetime as dt
import io
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ISOLATED_DIR = R14_ROOT / "isolated_life_v1"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(ISOLATED_DIR), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from engine import ASSOC_STEP_DECAY, load_snn_from_arrays, read_episode_memory  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore

_EVENT_LOG_MARKERS = ("| 发言 |", "| 唤醒后直接结束 |", "| 调用失败 |", "| 调用异常 |", "预算已耗尽", "已封存退出", "运行异常")
_UNIFORM_UNIT_64 = np.ones(64, dtype=np.float64) / 8.0


def _utc_now_ms() -> tuple[str, float]:
    now = time.time()
    s = dt.datetime.fromtimestamp(now, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    return s, now


def _parse_utc_epoch_sec(utc_str: str) -> int:
    return int(dt.datetime.fromisoformat(str(utc_str).replace("Z", "+00:00")).timestamp())


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl_fsync(path: Path, obj: dict[str, Any]) -> None:
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _pid_alive(pid: int | None) -> bool | None:
    if pid is None or pid <= 0:
        return None
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        try:
            code = ctypes.c_ulong(0)
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok and code.value == STILL_ACTIVE)
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def online_backup_readonly(src_db: Path, dst_db: Path) -> None:
    """Strictly read-only SQLite URI ?mode=ro online backup to a new destination file."""
    if dst_db.exists():
        raise FileExistsError(f"拒绝覆盖既有备份：{dst_db}")
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    src_con = sqlite3.connect(src_db.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)
    dst_con = sqlite3.connect(str(dst_db))
    try:
        src_con.backup(dst_con)
    finally:
        dst_con.close()
        src_con.close()


def load_snapshot_readonly(db_path: Path) -> dict[str, Any]:
    con = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)
    try:
        meta = dict(con.execute("SELECT key, value_text FROM meta WHERE value_text IS NOT NULL").fetchall())
        snn_blob = con.execute("SELECT value_blob FROM meta WHERE key='snn_arrays_blob'").fetchone()[0]
        m_blob = con.execute("SELECT value_blob FROM meta WHERE key='assoc_matrix_blob'").fetchone()[0]
        npz = np.load(io.BytesIO(snn_blob), allow_pickle=False)
        snn_arrays = {k: np.array(npz[k], copy=True) for k in npz.files}
        m_mat = np.frombuffer(m_blob, dtype=np.float64).reshape(
            int(meta["assoc_rows"]), int(meta["assoc_cols"])
        ).copy()
        rows = con.execute(
            "SELECT seq, utc, step_at, kind, status, wake_reason, pre_add_norm, effective_delta_norm, "
            "changed_values, writeback_count, budget_before, budget_after, meta_json, error "
            "FROM events ORDER BY seq"
        ).fetchall()
        events = [
            {
                "seq": int(r[0]),
                "utc": str(r[1]) if r[1] is not None else None,
                "step_at": int(r[2]) if r[2] is not None else None,
                "kind": str(r[3]) if r[3] is not None else "",
                "status": str(r[4]) if r[4] is not None else "",
                "wake_reason": str(r[5]) if r[5] is not None else "",
                "v_norm": float(r[6]) if r[6] is not None else None,
                "effective_delta_norm": float(r[7]) if r[7] is not None else None,
                "changed_values": int(r[8]) if r[8] is not None else None,
                "writeback_count": int(r[9]) if r[9] is not None else None,
                "budget_before": int(r[10]) if r[10] is not None else None,
                "budget_after": int(r[11]) if r[11] is not None else None,
                "meta": json.loads(r[12]) if r[12] else {},
                "error": str(r[13]) if r[13] is not None else "",
            }
            for r in rows
        ]
        pre_deduct_utc_by_step: dict[int, str] = {}
        has_ledger = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='budget_ledger'"
        ).fetchone() is not None
        if has_ledger:
            for l_utc, l_delta, l_reason in con.execute(
                "SELECT utc, delta, reason FROM budget_ledger ORDER BY seq"
            ).fetchall():
                reason_s = str(l_reason or "")
                prefix = "wake_call_pre_deduct_step_"
                if l_utc is not None and l_delta is not None and int(l_delta) < 0 and reason_s.startswith(prefix):
                    step_part = reason_s[len(prefix):]
                    if step_part.isdigit():
                        pre_deduct_utc_by_step[int(step_part)] = str(l_utc)
    finally:
        con.close()
    return {
        "run_id": str(meta["run_id"]),
        "backend_kind": str(meta["backend_kind"]),
        "config_sha256": str(meta["config_sha256"]) if "config_sha256" in meta else None,
        "step_count": int(meta["step_count"]),
        "updated_utc": str(meta["updated_utc"]),
        "generation_calls_total": int(meta["generation_calls_total"]),
        "budget_remaining": int(meta["budget_remaining"]),
        "budget_granted_total": int(meta["budget_granted_total"]),
        "noise_enabled": bool(int(meta["noise_enabled"])),
        "failure_halted": bool(int(meta["failure_halted"])),
        "call_in_flight": bool(int(meta["call_in_flight"])),
        "assoc_matrix": m_mat,
        "assoc_mass": float(meta["assoc_mass"]),
        "assoc_nbar": float(meta["assoc_nbar"]),
        "assoc_episodes_written": int(meta["assoc_episodes_written"]),
        "rng_state": json.loads(meta["rng_state_json"]),
        "snn_arrays": snn_arrays,
        "events": events,
        "has_budget_ledger": has_ledger,
        "pre_deduct_utc_by_step": pre_deduct_utc_by_step,
    }


def validate_snapshot_compat(
    snap: dict[str, Any],
    *,
    expected_run_id: str | None = None,
    expected_config_sha256: str | None = None,
) -> None:
    if expected_run_id and snap.get("run_id") != expected_run_id:
        raise RuntimeError(f"拒绝跨运行号快照：{snap.get('run_id')} != {expected_run_id}")
    if expected_config_sha256:
        got_cfg = snap.get("config_sha256")
        if not got_cfg or str(got_cfg).lower() != str(expected_config_sha256).lower():
            raise RuntimeError(f"拒绝非同配置快照：{got_cfg} != {expected_config_sha256}")


def _clone_rng(state: dict[str, Any]) -> np.random.Generator:
    bg = np.random.PCG64()
    bg.state = json.loads(json.dumps(state))
    return np.random.Generator(bg)


def _rollout_next_spike(
    snn_start: PlasticSNN,
    rng_state: dict[str, Any],
    sigma: float,
    max_steps: int,
    m_start: np.ndarray | None = None,
    nbar: float = 0.0,
) -> dict[str, Any]:
    snn = snn_start.copy()
    rng = _clone_rng(rng_state)
    n = int(snn.cfg.n_neurons)
    m_cur = m_start.copy() if m_start is not None else None
    for rel in range(1, int(max_steps) + 1):
        if m_cur is not None:
            m_cur = m_cur * ASSOC_STEP_DECAY
        noise = rng.normal(0.0, sigma, size=n)
        res = snn.step(u=None, noise=noise, plastic=True)
        if res.event:
            out: dict[str, Any] = {
                "triggered": True,
                "rel_steps": rel,
                "first_neurons": [int(i) for i in np.flatnonzero(res.spikes)],
                "spike_count": int(res.spike_count),
                "rng_state_at_event": rng.bit_generator.state,
            }
            if m_cur is not None:
                v_full, s_full = read_episode_memory(m_cur, snn)
                v_norm = float(np.linalg.norm(v_full))
                alpha = float(0.5 * np.tanh(v_norm / (float(nbar) + 1e-8))) if (v_norm > 1e-12 and nbar > 1e-12) else 0.0
                unif_q = _UNIFORM_UNIT_64 if n == 64 else (np.ones(n, dtype=np.float64) / np.sqrt(float(n)))
                v_unif = m_cur.T @ unif_q
                out.update({
                    "v_norm": v_norm,
                    "alpha": alpha,
                    "s_norm": float(np.linalg.norm(s_full)),
                    "cos_v_full_vs_uniform": _cosine(v_full, v_unif),
                    "cos_s_vs_uniform": _cosine(s_full, unif_q),
                    "m_fro_at_event": float(np.linalg.norm(m_cur)),
                })
            return out
    return {
        "triggered": False,
        "rel_steps": None,
        "first_neurons": [],
        "spike_count": 0,
    }


def _reconstruct_pre_writeback_at_event(
    prev_snap: dict[str, Any],
    cur_ev: dict[str, Any],
    cur_snap: dict[str, Any],
    proto: Any,
    max_steps: int,
) -> dict[str, Any]:
    """Reconstruct exact trigger-consumed pre-writeback state at cur_ev from prev_snap."""
    if not prev_snap["noise_enabled"]:
        return {"ok": False, "reason": "prev_noise_disabled"}
    target_step = int(cur_ev["step_at"])
    gap = target_step - int(prev_snap["step_count"])
    if gap <= 0 or gap > max_steps:
        return {"ok": False, "reason": f"invalid_gap_{gap}"}

    snn = load_snn_from_arrays(proto.snn, int(proto.seeds.snn_init), prev_snap["snn_arrays"])
    m_cur = prev_snap["assoc_matrix"].copy()
    rng = _clone_rng(prev_snap["rng_state"])
    sigma = float(proto.snn.noise_sigma)
    n = int(proto.snn.n_neurons)
    hit_step: int | None = None
    hit_neurons: list[int] = []
    for rel in range(1, gap + 1):
        m_cur = m_cur * ASSOC_STEP_DECAY
        noise = rng.normal(0.0, sigma, size=n)
        res = snn.step(u=None, noise=noise, plastic=True)
        if res.event:
            hit_step = int(prev_snap["step_count"]) + rel
            hit_neurons = [int(i) for i in np.flatnonzero(res.spikes)]
            break

    if hit_step != target_step:
        return {"ok": False, "reason": f"step_mismatch_got_{hit_step}_expected_{target_step}"}

    rng_match = rng.bit_generator.state == cur_snap["rng_state"]
    v_full, _s = read_episode_memory(m_cur, snn)
    v_calc = float(np.linalg.norm(v_full))
    nbar_prev = float(prev_snap["assoc_nbar"])
    alpha_calc = float(0.5 * np.tanh(v_calc / (nbar_prev + 1e-8))) if (v_calc > 1e-12 and nbar_prev > 1e-12) else 0.0
    if cur_ev["v_norm"] is None or (cur_ev["meta"].get("alpha") is None and cur_ev["kind"] == "wake_call" and cur_ev["status"] != "failed"):
        return {"ok": False, "reason": "missing_event_readout_null"}
    v_db = float(cur_ev["v_norm"])
    alpha_db = float(cur_ev["meta"].get("alpha", 0.0))
    v_diff = abs(v_calc - v_db)
    a_diff = abs(alpha_calc - alpha_db)
    # Require exact RNG match AND readout match when cur_ev is a completed wake_call
    if not rng_match:
        return {"ok": False, "reason": "rng_state_mismatch", "v_diff": v_diff, "alpha_diff": a_diff}
    if cur_ev["kind"] == "wake_call" and cur_ev["status"] != "failed" and (v_diff > 1e-6 or a_diff > 1e-6):
        return {"ok": False, "reason": f"readout_mismatch_vdiff_{v_diff:.3e}_adiff_{a_diff:.3e}", "v_diff": v_diff, "alpha_diff": a_diff}

    return {
        "ok": True,
        "snn_pre_wb": snn,
        "m_pre_wb": m_cur,
        "rng_match": rng_match,
        "v_calc": v_calc,
        "v_db": v_db,
        "v_diff": v_diff,
        "alpha_calc": alpha_calc,
        "alpha_db": alpha_db,
        "alpha_diff": a_diff,
        "first_neurons": hit_neurons,
    }


def build_4branch_prediction(
    cur_snap: dict[str, Any],
    cur_ev: dict[str, Any],
    prev_snap: dict[str, Any] | None,
    proto: Any,
    max_predict_steps: int,
    origin_note: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Compute 4-branch next-spike prediction from cur_snap (zero model inference)."""
    pred_utc_ms, pred_unix = _utc_now_ms()
    ev_step = cur_ev.get("step_at")
    ev_status = str(cur_ev.get("status") or "")
    wb_count = int(cur_ev["writeback_count"]) if cur_ev.get("writeback_count") is not None else 0

    def _refuse(reason: str) -> tuple[dict[str, Any], dict[str, Any]]:
        info = {"ok": False, "reason": reason}
        return {
            "prediction_id": f"ev{cur_ev['seq']}_step{ev_step}",
            "source_event_seq": int(cur_ev["seq"]),
            "source_event_step": ev_step,
            "source_event_utc": cur_ev.get("utc"),
            "source_event_status": ev_status,
            "source_writeback_count": cur_ev.get("writeback_count"),
            "origin_note": origin_note,
            "alignment_ok": False,
            "alignment_reason": reason,
            "prediction_written_utc_ms": pred_utc_ms,
            "prediction_written_unix": pred_unix,
            "noise_enabled": cur_snap["noise_enabled"],
            "max_predict_steps": int(max_predict_steps),
            "reconstruction": info,
            "branches": {},
        }, info

    if ev_step is None or ev_status in ("in_flight_incomplete", "failed"):
        return _refuse(f"event_incomplete_or_failed_{ev_status}")
    t0 = int(ev_step)
    if int(cur_snap["step_count"]) != t0:
        return _refuse(f"snapshot_step_{cur_snap['step_count']}_ne_event_step_{t0}")
    if prev_snap is not None:
        if prev_snap.get("run_id") != cur_snap.get("run_id"):
            return _refuse("cross_run_id_prev_vs_cur")
        if prev_snap.get("config_sha256") and cur_snap.get("config_sha256"):
            if str(prev_snap["config_sha256"]).lower() != str(cur_snap["config_sha256"]).lower():
                return _refuse("config_sha256_mismatch_prev_vs_cur")

    sigma = float(proto.snn.noise_sigma)
    snn_post = load_snn_from_arrays(proto.snn, int(proto.seeds.snn_init), cur_snap["snn_arrays"])
    orig_res = _rollout_next_spike(
        snn_post,
        cur_snap["rng_state"],
        sigma,
        max_predict_steps,
        m_start=cur_snap["assoc_matrix"],
        nbar=cur_snap["assoc_nbar"],
    )
    orig_res["abs_step"] = (t0 + int(orig_res["rel_steps"])) if orig_res["triggered"] else None

    branches: dict[str, Any] = {"orig_writeback": orig_res}
    recon_info: dict[str, Any] | None = None
    if prev_snap is not None and wb_count > 0 and cur_snap["noise_enabled"]:
        recon = _reconstruct_pre_writeback_at_event(prev_snap, cur_ev, cur_snap, proto, max_predict_steps)
        recon_info = {k: v for k, v in recon.items() if k not in ("snn_pre_wb", "m_pre_wb")}
        if recon.get("ok"):
            snn_pre = recon["snn_pre_wb"]
            snn_only_w = snn_pre.copy()
            snn_only_w.w_rec = snn_post.w_rec.copy()
            snn_only_fast = snn_post.copy()
            snn_only_fast.w_rec = snn_pre.w_rec.copy()
            for bname, bsnn in (
                ("no_writeback", snn_pre),
                ("only_w_rec", snn_only_w),
                ("only_fast_vars", snn_only_fast),
            ):
                br = _rollout_next_spike(bsnn, cur_snap["rng_state"], sigma, max_predict_steps)
                br["abs_step"] = (t0 + int(br["rel_steps"])) if br["triggered"] else None
                branches[bname] = br
            recon_info["w_rec_fro_diff"] = float(np.linalg.norm(snn_post.w_rec - snn_pre.w_rec))
            recon_info["v_mem_l2_diff"] = float(np.linalg.norm(snn_post.v_mem - snn_pre.v_mem))
            recon_info["r_trace_l2_diff"] = float(np.linalg.norm(snn_post.r_trace - snn_pre.r_trace))
    else:
        recon_info = {"ok": False, "reason": "no_prior_snapshot_or_zero_writeback_or_noise_off"}

    pred_utc_ms, pred_unix = _utc_now_ms()
    pred = {
        "prediction_id": f"ev{cur_ev['seq']}_step{t0}",
        "source_event_seq": int(cur_ev["seq"]),
        "source_event_step": t0,
        "source_event_utc": cur_ev["utc"],
        "source_event_status": ev_status,
        "source_writeback_count": cur_ev.get("writeback_count"),
        "origin_note": origin_note,
        "alignment_ok": True,
        "alignment_reason": "",
        "prediction_written_utc_ms": pred_utc_ms,
        "prediction_written_unix": pred_unix,
        "noise_enabled": cur_snap["noise_enabled"],
        "max_predict_steps": int(max_predict_steps),
        "reconstruction": recon_info,
        "branches": branches,
    }
    return pred, recon_info


def _classify_confirmation(
    pred: dict[str, Any],
    actual_ev: dict[str, Any],
    missed_intermediate: bool,
    pre_deduct_utc: str | None = None,
) -> dict[str, Any]:
    actual_step = int(actual_ev["step_at"])
    actual_utc_s = actual_ev.get("utc")
    actual_utc_sec = _parse_utc_epoch_sec(actual_utc_s) if actual_utc_s else None
    pre_utc_sec = _parse_utc_epoch_sec(pre_deduct_utc) if pre_deduct_utc else None
    pred_unix = float(pred["prediction_written_unix"])

    # Use budget_ledger pre-deduct UTC as the TRUE call-start boundary (never events.utc completion receipt).
    if pred["origin_note"] == "retrospective_seed":
        timing_class = "retrospective_reconstruction"
    elif pre_utc_sec is None:
        timing_class = "ledger_missing_ambiguous"
    elif pred_unix < pre_utc_sec:
        timing_class = "prospective_prior"
    elif int(pred_unix) == pre_utc_sec:
        timing_class = "same_second_ambiguous"
    elif actual_utc_sec is not None and pred_unix < actual_utc_sec:
        timing_class = "after_prededuct_before_event_end"
    else:
        timing_class = "retrospective_late"

    orig = pred.get("branches", {}).get("orig_writeback", {})
    pred_abs = orig.get("abs_step")
    exact_step_match = (pred_abs == actual_step) if (pred.get("alignment_ok", True) and pred_abs is not None) else False
    v_pred = orig.get("v_norm")
    a_pred = orig.get("alpha")
    v_act = actual_ev.get("v_norm")
    a_act_raw = actual_ev.get("meta", {}).get("alpha") if isinstance(actual_ev.get("meta"), dict) else None
    a_act = float(a_act_raw) if a_act_raw is not None else None
    now_ms, _ = _utc_now_ms()
    return {
        "prediction_id": pred["prediction_id"],
        "confirmed_utc_ms": now_ms,
        "outcome": "confirmed" if pred.get("alignment_ok", True) else "prediction_unaligned",
        "timing_class": timing_class,
        "missed_intermediate_events": bool(missed_intermediate),
        "source_event_step": pred["source_event_step"],
        "actual_event_seq": int(actual_ev["seq"]),
        "actual_event_step": actual_step,
        "pre_deduct_utc": pre_deduct_utc,
        "pre_deduct_epoch_sec": pre_utc_sec,
        "actual_event_utc": actual_utc_s,
        "actual_utc_epoch_sec": actual_utc_sec,
        "actual_event_status": actual_ev["status"],
        "actual_rel_steps": (actual_step - int(pred["source_event_step"])) if pred["source_event_step"] is not None else None,
        "pred_written_unix": pred_unix,
        "lead_seconds_vs_prededuct_floor": (float(pre_utc_sec) - pred_unix) if pre_utc_sec is not None else None,
        "lead_seconds_vs_event_end_floor": (float(actual_utc_sec) - pred_unix) if actual_utc_sec is not None else None,
        "pred_orig_abs_step": pred_abs,
        "pred_orig_rel_steps": orig.get("rel_steps"),
        "pred_orig_first_neurons": orig.get("first_neurons"),
        "exact_step_match": exact_step_match,
        "pred_no_wb_abs_step": pred.get("branches", {}).get("no_writeback", {}).get("abs_step"),
        "pred_only_w_abs_step": pred.get("branches", {}).get("only_w_rec", {}).get("abs_step"),
        "pred_only_fast_abs_step": pred.get("branches", {}).get("only_fast_vars", {}).get("abs_step"),
        "pred_v_norm": v_pred,
        "actual_v_norm": v_act,
        "v_norm_abs_diff": (abs(float(v_pred) - float(v_act)) if (v_pred is not None and v_act is not None) else None),
        "pred_alpha": a_pred,
        "actual_alpha": a_act,
        "alpha_abs_diff": (abs(float(a_pred) - float(a_act)) if (a_pred is not None and a_act is not None) else None),
        "cos_v_full_vs_uniform": orig.get("cos_v_full_vs_uniform"),
        "cos_s_vs_uniform": orig.get("cos_s_vs_uniform"),
    }


def _last_completed_event(snap: dict[str, Any]) -> dict[str, Any] | None:
    for ev in reversed(snap["events"]):
        if ev["status"] not in ("in_flight_incomplete",):
            return ev
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only prospective timing sidecar observer")
    ap.add_argument("--live-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-log", default=None)
    ap.add_argument("--seed-earlier", default=None, help="Optional earlier sealed read-only snapshot")
    ap.add_argument("--seed-later", default=None, help="Optional later sealed read-only snapshot")
    ap.add_argument("--expected-run-id", default=None)
    ap.add_argument("--expected-config-sha256", default=None)
    ap.add_argument("--target-pid", type=int, default=None)
    ap.add_argument("--poll-seconds", type=float, default=2.0)
    ap.add_argument("--heartbeat-backup-seconds", type=float, default=90.0)
    ap.add_argument("--max-seconds", type=float, default=7500.0)
    ap.add_argument("--max-predict-steps", type=int, default=2000)
    args = ap.parse_args(argv)

    live_dir = Path(args.live_dir).resolve()
    live_db = live_dir / "island.sqlite3"
    live_wal = live_dir / "island.sqlite3-wal"
    live_summary = live_dir / "timed_summary.json"
    out_log = Path(args.out_log).resolve() if args.out_log else Path(str(live_dir) + ".out.log")

    out_dir = Path(args.out_dir).resolve()
    pred_path = out_dir / "predictions.jsonl"
    conf_path = out_dir / "confirmations.jsonl"
    status_path = out_dir / "sidecar_status.json"
    summary_path = out_dir / "sidecar_summary.json"
    for p in (pred_path, conf_path, summary_path):
        if p.exists():
            raise FileExistsError(f"拒绝覆盖既有旁路输出：{p}")
    backups_dir = out_dir / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)

    proto = load_protocol()
    t_start = time.monotonic()
    poll_s = max(0.5, float(args.poll_seconds))
    max_s = max(10.0, float(args.max_seconds))
    hb_s = max(15.0, float(args.heartbeat_backup_seconds))
    max_pred = max(64, int(args.max_predict_steps))

    predictions_written = 0
    confirmations_written = 0
    backups_taken = 0
    backup_errors = 0
    last_log_offset = 0
    last_wal_sig: tuple[int, int] | None = None
    last_backup_mono = 0.0

    # In-memory state of last completed source snapshot for exact no_writeback reconstruction
    prev_snap: dict[str, Any] | None = None
    cur_snap: dict[str, Any] | None = None
    cur_ev: dict[str, Any] | None = None
    open_pred: dict[str, Any] | None = None

    ref_run_id: str | None = args.expected_run_id
    ref_cfg_sha: str | None = args.expected_config_sha256

    def _emit_pred(snap: dict[str, Any], ev: dict[str, Any], prev: dict[str, Any] | None, origin: str) -> dict[str, Any]:
        nonlocal predictions_written
        pred, _ = build_4branch_prediction(snap, ev, prev, proto, max_pred, origin)
        _append_jsonl_fsync(pred_path, pred)
        predictions_written += 1
        br = pred.get("branches", {})
        print(
            f"[sidecar] PRED {pred['prediction_id']} ({origin}, aligned={pred.get('alignment_ok')}) "
            f"orig={br.get('orig_writeback', {}).get('abs_step')} "
            f"no_wb={br.get('no_writeback', {}).get('abs_step')} "
            f"only_w={br.get('only_w_rec', {}).get('abs_step')} "
            f"only_fast={br.get('only_fast_vars', {}).get('abs_step')} "
            f"utc={pred['prediction_written_utc_ms']}",
            flush=True,
        )
        return pred

    def _update_status(state: str, extra: dict[str, Any] | None = None) -> None:
        u_ms, _ = _utc_now_ms()
        obj: dict[str, Any] = {
            "state": state,
            "sidecar_pid": os.getpid(),
            "updated_utc_ms": u_ms,
            "elapsed_sec": round(time.monotonic() - t_start, 2),
            "target_pid": args.target_pid,
            "target_alive": _pid_alive(args.target_pid),
            "last_source_event_seq": cur_ev["seq"] if cur_ev else None,
            "last_source_event_step": cur_ev["step_at"] if cur_ev else None,
            "open_prediction_id": open_pred["prediction_id"] if open_pred else None,
            "open_pred_orig_abs_step": open_pred.get("branches", {}).get("orig_writeback", {}).get("abs_step") if open_pred else None,
            "predictions_written": predictions_written,
            "confirmations_written": confirmations_written,
            "backups_taken": backups_taken,
            "backup_errors": backup_errors,
        }
        if extra:
            obj.update(extra)
        _atomic_write_json(status_path, obj)

    # 1) Seed from optional earlier/later sealed read-only snapshots (generic, no hardcoded step numbers)
    if args.seed_earlier and args.seed_later:
        s_early = load_snapshot_readonly(Path(args.seed_earlier))
        s_late = load_snapshot_readonly(Path(args.seed_later))
        validate_snapshot_compat(s_early, expected_run_id=ref_run_id, expected_config_sha256=ref_cfg_sha)
        ref_run_id = ref_run_id or s_early["run_id"]
        ref_cfg_sha = ref_cfg_sha or s_early.get("config_sha256")
        validate_snapshot_compat(s_late, expected_run_id=ref_run_id, expected_config_sha256=ref_cfg_sha)
        ev_early = _last_completed_event(s_early)
        ev_late = _last_completed_event(s_late)
        if ev_early is not None and ev_late is not None and ev_late["seq"] == ev_early["seq"] + 1:
            pred_early = _emit_pred(s_early, ev_early, None, "retrospective_seed")
            pd_utc = s_late["pre_deduct_utc_by_step"].get(int(ev_late["step_at"])) if ev_late["step_at"] is not None else None
            conf_late = _classify_confirmation(pred_early, ev_late, missed_intermediate=False, pre_deduct_utc=pd_utc)
            _append_jsonl_fsync(conf_path, conf_late)
            confirmations_written += 1
            prev_snap, cur_snap, cur_ev = s_early, s_late, ev_late
            open_pred = _emit_pred(s_late, ev_late, s_early, "prospective_from_sealed_later")
            print(
                f"[sidecar] SEED_CONF {ev_early['step_at']}->{ev_late['step_at']} "
                f"exact={conf_late['exact_step_match']} vdiff={conf_late['v_norm_abs_diff']}",
                flush=True,
            )
    elif args.seed_later:
        s_late = load_snapshot_readonly(Path(args.seed_later))
        validate_snapshot_compat(s_late, expected_run_id=ref_run_id, expected_config_sha256=ref_cfg_sha)
        ref_run_id = ref_run_id or s_late["run_id"]
        ref_cfg_sha = ref_cfg_sha or s_late.get("config_sha256")
        ev_late = _last_completed_event(s_late)
        if ev_late is not None:
            cur_snap, cur_ev = s_late, ev_late
            open_pred = _emit_pred(s_late, ev_late, None, "prospective_from_sealed_later_no_prev")

    # Initialize log offset at EOF? No, read tail once to note existing offset without re-triggering old events
    if out_log.exists():
        last_log_offset = out_log.stat().st_size

    def _take_and_process_backup(reason: str) -> None:
        nonlocal backups_taken, backup_errors, last_backup_mono
        nonlocal prev_snap, cur_snap, cur_ev, open_pred, confirmations_written, ref_run_id, ref_cfg_sha
        if not live_db.exists():
            return
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        bpath = backups_dir / f"live_{reason}_{stamp}.sqlite3"
        try:
            online_backup_readonly(live_db, bpath)
            backups_taken += 1
            last_backup_mono = time.monotonic()
            snap = load_snapshot_readonly(bpath)
        except Exception as exc:
            backup_errors += 1
            print(f"[sidecar] backup_error ({reason}): {type(exc).__name__}: {exc}", flush=True)
            if bpath.exists():
                try:
                    bpath.unlink()
                except Exception:
                    pass
            return

        validate_snapshot_compat(snap, expected_run_id=ref_run_id, expected_config_sha256=ref_cfg_sha)
        ref_run_id = ref_run_id or snap["run_id"]
        ref_cfg_sha = ref_cfg_sha or snap.get("config_sha256")

        last_ev = _last_completed_event(snap)
        if last_ev is None:
            return
        if cur_ev is None:
            cur_snap, cur_ev = snap, last_ev
            open_pred = _emit_pred(snap, last_ev, None, f"prospective_initial_{reason}")
            return

        if int(last_ev["seq"]) <= int(cur_ev["seq"]):
            # No new completed event yet; keep backup file compact? Keep only if step jumped past prediction
            if open_pred is not None:
                p_abs = open_pred.get("branches", {}).get("orig_writeback", {}).get("abs_step")
                if p_abs is not None and snap["step_count"] > int(p_abs) and not snap["call_in_flight"]:
                    print(f"[sidecar] WARN step={snap['step_count']} passed pred={p_abs} with no new event", flush=True)
            if reason == "heartbeat":
                try:
                    bpath.unlink()
                    backups_taken -= 1
                except Exception:
                    pass
            return

        # New completed event(s) appeared!
        completed_new = [ev for ev in snap["events"] if int(ev["seq"]) > int(cur_ev["seq"]) and ev["status"] != "in_flight_incomplete"]
        missed_multi = len(completed_new) > 1
        if open_pred is not None and completed_new:
            ev_first = completed_new[0]
            pd_utc = snap["pre_deduct_utc_by_step"].get(int(ev_first["step_at"])) if ev_first["step_at"] is not None else None
            conf = _classify_confirmation(open_pred, ev_first, missed_intermediate=missed_multi, pre_deduct_utc=pd_utc)
            _append_jsonl_fsync(conf_path, conf)
            confirmations_written += 1
            print(
                f"[sidecar] CONF {conf['prediction_id']} -> step={conf['actual_event_step']} "
                f"({conf['timing_class']}, exact={conf['exact_step_match']}, missed_multi={missed_multi})",
                flush=True,
            )

        # If exactly 1 new completed event and it's after cur_ev, we have exact prior snapshot!
        # Wait: if cur_snap was saved at an intermediate silent step (e.g. +100 checkpoint), it is STILL exact pre-state!
        latest_ev = completed_new[-1]
        if missed_multi:
            prev_for_next = None
            origin_next = "prospective_after_missed_multi"
        else:
            prev_for_next = cur_snap
            origin_next = "prospective_live"

        prev_snap = prev_for_next
        cur_snap = snap
        cur_ev = latest_ev
        # Only predict forward if run is not halted/exhausted-stopped; still predict on normal wake/exhausted spike
        open_pred = _emit_pred(snap, latest_ev, prev_for_next, origin_next)

    # Initial check backup right away so we know if anything fired between seed snapshot and sidecar start
    _take_and_process_backup("startup")
    _update_status("watching")

    stop_reason = "max_seconds_reached"
    try:
        while (time.monotonic() - t_start) < max_s:
            time.sleep(poll_s)
            saw_marker = False
            if out_log.exists():
                try:
                    sz = out_log.stat().st_size
                    if sz > last_log_offset:
                        with out_log.open("rb") as f:
                            f.seek(last_log_offset)
                            chunk = f.read(sz - last_log_offset)
                        last_log_offset = sz
                        txt = chunk.decode("utf-8", errors="replace")
                        if any(mk in txt for mk in _EVENT_LOG_MARKERS):
                            saw_marker = True
                except Exception:
                    pass

            wal_changed = False
            if live_wal.exists():
                try:
                    st = live_wal.stat()
                    sig = (int(st.st_size), int(st.st_mtime_ns))
                    if sig != last_wal_sig:
                        last_wal_sig = sig
                        wal_changed = True
                except Exception:
                    pass

            if saw_marker:
                _take_and_process_backup("log_event")
                _update_status("watching")
            elif wal_changed and (time.monotonic() - last_backup_mono) >= hb_s:
                _take_and_process_backup("heartbeat")
                _update_status("watching")

            alive = _pid_alive(args.target_pid)
            if live_summary.exists() or alive is False:
                time.sleep(1.0)
                _take_and_process_backup("final")
                stop_reason = "live_summary_seen" if live_summary.exists() else "target_pid_exited"
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted_ctrl_c"

    # Censor any still-open prediction at run end
    if open_pred is not None:
        c_ms, _ = _utc_now_ms()
        _append_jsonl_fsync(conf_path, {
            "prediction_id": open_pred["prediction_id"],
            "confirmed_utc_ms": c_ms,
            "outcome": "censored_at_run_end",
            "timing_class": "censored_at_run_end",
            "stop_reason": stop_reason,
            "pred_orig_abs_step": open_pred.get("branches", {}).get("orig_writeback", {}).get("abs_step"),
            "last_seen_event_step": cur_ev["step_at"] if cur_ev else None,
            "last_seen_db_step": cur_snap["step_count"] if cur_snap else None,
        })
        confirmations_written += 1

    final_ms, _ = _utc_now_ms()
    summary = {
        "finished_utc_ms": final_ms,
        "stop_reason": stop_reason,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "predictions_written": predictions_written,
        "confirmations_written": confirmations_written,
        "backups_taken": backups_taken,
        "backup_errors": backup_errors,
        "live_summary_exists": live_summary.exists(),
        "target_alive_at_exit": _pid_alive(args.target_pid),
    }
    _atomic_write_json(summary_path, summary)
    _update_status("finished", {"stop_reason": stop_reason})
    print(f"[sidecar] DONE {stop_reason} preds={predictions_written} confs={confirmations_written} backups={backups_taken}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
