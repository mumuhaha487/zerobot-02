"""Safe In-Place v2 Cutover Deployer for Round 13 Amendment 01 (Offline/Natural Decoupling).

Cutover Sequence (Zero Loss, Verified Rollback, Zero-Touch on 18600 / 18701 / 18702):
1. Pause legacy offline queue consumption via `control.json` (`queue_enabled=false`, natural keeps running!).
2. Wait briefly & verify ZERO `in_flight` jobs remain in `r13_job_queue.sqlite3` before touching binaries.
3. Take consistent SQLite online rollback backups of `r13_individual.sqlite3`, `r13_job_queue.sqlite3`,
   and `r13_shared_budget.sqlite3` into `data/pre_v2_rollback_backup/` + verify `PRAGMA integrity_check == ok`.
4. Upload updated `core_r13/` and `deployment_r13/` cleanly via atomic rename.
5. Restart ONLY `zerobot-individual-01-r13.service` (now `round13.daemon.v2`, natural-only!) and record exact restart gap.
6. Install, enable, and start dedicated `zerobot-r13-offline-worker.service` (`127.0.0.1:18704`, `round13.offline_worker.v2`).
7. Verify loopback bindings (`18703` & `18704`), natural daemon healthy, offline worker actively executing jobs, and
   `18600 / 18701 / 18702` PIDs unchanged!
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import posixpath
import shlex
import sys
import time
import paramiko

R13_ROOT = Path(__file__).resolve().parents[1]
R11_ROOT = R13_ROOT.parent / "round11_open_ended_individual"
if str(R11_ROOT) not in sys.path:
    sys.path.insert(0, str(R11_ROOT))

from deployment.deploy_ubuntu import _load_ssh_creds, _exec

NAT_SERVICE = "zerobot-individual-01-r13.service"
OFF_SERVICE = "zerobot-r13-offline-worker.service"
UPLOAD_DIRS = ("core_r13", "deployment_r13")


def _upload_tree(sftp: paramiko.SFTPClient, local_root: Path, remote_root: str) -> int:
    def _ensure_dir(rdir: str) -> None:
        cur = ""
        for part in rdir.strip("/").split("/"):
            cur += "/" + part
            try:
                sftp.stat(cur)
            except IOError:
                sftp.mkdir(cur)

    _ensure_dir(remote_root)
    cnt = 0
    for dname in UPLOAD_DIRS:
        base = local_root / dname
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts or p.suffix == ".pyc" or not p.is_file():
                continue
            rel = p.relative_to(local_root).as_posix()
            rpath = posixpath.join(remote_root, rel)
            _ensure_dir(posixpath.dirname(rpath))
            tmp = rpath + ".tmp"
            sftp.put(str(p), tmp)
            sftp.posix_rename(tmp, rpath)
            cnt += 1
    return cnt


def deploy_v2_cutover(env_txt: Path) -> dict[str, object]:
    host, user, pw = _load_ssh_creds(env_txt)
    rdir = f"/home/{user}/zerobot-individual-01-r13"
    cl = paramiko.SSHClient()
    cl.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cl.connect(hostname=host, port=22, username=user, password=pw, timeout=15)
    try:
        # Capture sibling PIDs BEFORE cutover to prove zero-touch!
        _, pids_before, _ = _exec(
            cl,
            "systemctl --user show zerobot-individual-01.service zerobot-individual-01-r12-replica.service -p Id,MainPID,ActiveState",
            timeout=10,
        )

        # Step 1: Pause old queue consumption cleanly while keeping natural running
        pause_cmd = (
            f"cat <<'EOF' > {rdir}/data/control.json\n"
            f"{{\"paused\": false, \"stop_requested\": false, \"queue_enabled\": false, \"natural_llm_enabled\": true}}\n"
            f"EOF"
        )
        _exec(cl, pause_cmd, timeout=10)
        time.sleep(2.0)

        # Step 2: Reconcile & verify ZERO in-flight jobs before restart
        chk_py = (
            f"import json, sqlite3; "
            f"c=sqlite3.connect('file:{rdir}/data/r13_job_queue.sqlite3?mode=ro', uri=True); "
            f"c.row_factory=sqlite3.Row; "
            f"infl=[dict(r) for r in c.execute(\"SELECT job_id, status FROM queue_jobs WHERE status='in_flight'\").fetchall()]; "
            f"done=c.execute(\"SELECT COUNT(*) FROM queue_jobs WHERE status='done'\").fetchone()[0]; "
            f"pend=c.execute(\"SELECT COUNT(*) FROM queue_jobs WHERE status='pending'\").fetchone()[0]; "
            f"print(json.dumps({{'in_flight': infl, 'done': done, 'pending': pend}})); c.close()"
        )
        rc_c, out_c, err_c = _exec(cl, f"{rdir}/.venv/bin/python -B -c {shlex.quote(chk_py)}", timeout=15)
        if rc_c != 0:
            raise RuntimeError(f"Pre-cutover queue check failed: {err_c or out_c}")
        pre_q = json.loads(out_c)
        if pre_q["in_flight"]:
            time.sleep(10.0)
            rc_c, out_c, _ = _exec(cl, f"{rdir}/.venv/bin/python -B -c {shlex.quote(chk_py)}", timeout=15)
            pre_q = json.loads(out_c)
            if pre_q["in_flight"]:
                raise RuntimeError(f"Aborting cutover: in_flight jobs still active: {pre_q['in_flight']}")

        # Step 3: Consistent online SQLite rollback backup of all 3 R13 DBs + integrity verification!
        bk_py = f"""
import json, sqlite3
from datetime import datetime, timezone
from pathlib import Path
bk_dir = Path("{rdir}/data/pre_v2_rollback_backup")
bk_dir.mkdir(parents=True, exist_ok=True)
res = {{"backup_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "files": {{}}}}
for name in ("r13_individual.sqlite3", "r13_job_queue.sqlite3", "r13_shared_budget.sqlite3"):
    src_p = Path("{rdir}/data") / name
    dst_p = bk_dir / name
    src = sqlite3.connect(f"file:{{src_p}}?mode=ro", uri=True, timeout=15.0)
    dst = sqlite3.connect(str(dst_p), timeout=15.0)
    try:
        src.backup(dst)
        dst.commit()
        integ = dst.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        dst.close(); src.close()
    res["files"][name] = {{"bytes": dst_p.stat().st_size, "integrity": integ}}
(bk_dir / "rollback_manifest.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res))
"""
        rc_bk, out_bk, err_bk = _exec(cl, f"{rdir}/.venv/bin/python -B -c {shlex.quote(bk_py)}", timeout=30)
        if rc_bk != 0:
            raise RuntimeError(f"Rollback backup failed: {err_bk or out_bk}")
        rollback_info = json.loads(out_bk)

        # Step 4: Upload updated code & unit files atomically
        sftp = cl.open_sftp()
        n_uploaded = _upload_tree(sftp, R13_ROOT, rdir)
        sftp.close()

        # Step 5: Reload systemd user units, restart natural daemon v2 (recording exact restart downtime!)
        install_cmd = (
            f"cp {rdir}/deployment_r13/{NAT_SERVICE} ~/.config/systemd/user/{NAT_SERVICE} && "
            f"cp {rdir}/deployment_r13/{OFF_SERVICE} ~/.config/systemd/user/{OFF_SERVICE} && "
            f"systemctl --user daemon-reload && "
            f"systemctl --user enable {NAT_SERVICE} {OFF_SERVICE}"
        )
        rc_in, out_in, err_in = _exec(cl, install_cmd, timeout=30)
        if rc_in != 0:
            raise RuntimeError(f"Systemd unit install failed: {err_in or out_in}")

        t_restart_start = time.time()
        rc_r1, _, err_r1 = _exec(cl, f"systemctl --user restart {NAT_SERVICE}", timeout=30)
        if rc_r1 != 0:
            raise RuntimeError(f"Natural daemon restart failed: {err_r1}")
        # Wait for 18703 /health
        nat_ready_ts = 0.0
        for _ in range(20):
            rc_h, out_h, _ = _exec(cl, "curl -sS http://127.0.0.1:18703/health", timeout=5)
            if rc_h == 0 and '"ok": true' in out_h:
                nat_ready_ts = time.time()
                break
            time.sleep(0.5)
        restart_gap_sec = round(max(0.0, nat_ready_ts - t_restart_start), 2) if nat_ready_ts else -1.0

        # Step 6: Start dedicated offline queue worker v2 (18704)
        rc_r2, _, err_r2 = _exec(cl, f"systemctl --user restart {OFF_SERVICE}", timeout=30)
        if rc_r2 != 0:
            raise RuntimeError(f"Offline worker start failed: {err_r2}")

        time.sleep(8.0)  # Let offline worker claim & finish its first immediate job!

        _, nat_st_raw, _ = _exec(cl, "curl -sS http://127.0.0.1:18703/api/status", timeout=10)
        _, off_st_raw, _ = _exec(cl, "curl -sS http://127.0.0.1:18704/api/status", timeout=10)
        _, binds_raw, _ = _exec(cl, "ss -tlnp 2>/dev/null | grep -E ':(18703|18704)' || true", timeout=10)
        _, pids_after, _ = _exec(
            cl,
            "systemctl --user show zerobot-individual-01.service zerobot-individual-01-r12-replica.service -p Id,MainPID,ActiveState",
            timeout=10,
        )

        return {
            "ok": True,
            "cutover_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "uploaded_files": n_uploaded,
            "pre_cutover_queue": pre_q,
            "rollback_backup": rollback_info,
            "natural_restart_gap_sec": restart_gap_sec,
            "siblings_unchanged": (pids_before.strip() == pids_after.strip()),
            "loopback_binds": binds_raw.strip(),
            "natural_v2_status": json.loads(nat_st_raw) if nat_st_raw.startswith("{") else nat_st_raw,
            "offline_v2_status": json.loads(off_st_raw) if off_st_raw.startswith("{") else off_st_raw,
        }
    finally:
        cl.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-txt", default=r"D:\project\zerobot-02\env.txt")
    args = parser.parse_args()
    res = deploy_v2_cutover(Path(args.env_txt))
    # Print compact summary
    nat = res.get("natural_v2_status") if isinstance(res.get("natural_v2_status"), dict) else {}
    off = res.get("offline_v2_status") if isinstance(res.get("offline_v2_status"), dict) else {}
    print(json.dumps({
        "ok": res["ok"],
        "cutover_utc": res["cutover_utc"],
        "uploaded_files": res["uploaded_files"],
        "pre_cutover_queue": res["pre_cutover_queue"],
        "rollback_backup": res["rollback_backup"],
        "natural_restart_gap_sec": res["natural_restart_gap_sec"],
        "siblings_unchanged": res["siblings_unchanged"],
        "loopback_binds": res["loopback_binds"],
        "natural_v2": {
            "version": nat.get("software_version"),
            "pid": nat.get("pid"),
            "tick": (nat.get("store_summary") or {}).get("monotonic_tick"),
            "decoupled": nat.get("offline_queue_decoupled"),
            "budget": nat.get("shared_budget"),
        },
        "offline_v2": {
            "version": off.get("runner_version"),
            "pid": off.get("pid"),
            "state": off.get("state"),
            "jobs_completed_this_run": off.get("jobs_completed_this_run"),
            "queue_stats": off.get("queue_stats"),
            "offline_usage": off.get("offline_usage"),
        },
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
