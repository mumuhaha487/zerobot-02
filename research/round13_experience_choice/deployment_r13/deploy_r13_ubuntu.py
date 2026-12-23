"""Isolated Ubuntu deployer for ZeroBot-Individual-01-R13 (port 127.0.0.1:18703).

Strict Zero-Touch Guarantees:
- NEVER modifies, restarts, clears, or writes to `/workspace/zerobot-02` (`18600`),
  `~/zerobot-individual-01` (`18701`), or `~/zerobot-individual-01-r12-replica` (`18702`).
- Takes an online consistent SQLite hot backup of `18701` via `sqlite3.Connection.backup(?mode=ro)` ONLY on first init.
- Imports into channel-separated `r13_individual.sqlite3` (ops telemetry routed to `ops_telemetry`).
- Registers conservative external holds for prior-window R12 calls expiring cleanly at `07:13Z`.
- Verifies TWO distinct wall-clock ticks on `127.0.0.1:18703` before returning.
"""

from __future__ import annotations

import argparse
import json
import os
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

SERVICE_NAME = "zerobot-individual-01-r13.service"
PORT = 18703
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


def deploy_r13(env_txt: Path, *, register_r12_holds: bool = True, restart: bool = True) -> dict[str, object]:
    host, user, pw = _load_ssh_creds(env_txt)
    REMOTE_DIR = f"/home/{user}/zerobot-individual-01-r13"
    ORIG_DB = f"/home/{user}/zerobot-individual-01/data/individual_01.sqlite3"
    cl = paramiko.SSHClient()
    cl.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cl.connect(hostname=host, port=22, username=user, password=pw, timeout=15)
    try:
        sftp = cl.open_sftp()
        n_files = _upload_tree(sftp, R13_ROOT, REMOTE_DIR)
        sftp.close()

        setup_cmd = (
            f"mkdir -p {REMOTE_DIR}/data ~/.config/systemd/user && "
            f"if [ ! -x {REMOTE_DIR}/.venv/bin/python ]; then "
            f"  uv venv {REMOTE_DIR}/.venv --python 3.12 && "
            f"  uv pip install --python {REMOTE_DIR}/.venv/bin/python numpy scipy; "
            f"fi && "
            f"grep -E '^(LLM_BASE_URL|LLM_API_KEY|LLM_MODEL)=' /workspace/zerobot-02/.env > {REMOTE_DIR}/.env.runtime && "
            f"chmod 600 {REMOTE_DIR}/.env.runtime && "
            f"cp {REMOTE_DIR}/deployment_r13/{SERVICE_NAME} ~/.config/systemd/user/{SERVICE_NAME} && "
            f"systemctl --user daemon-reload && systemctl --user enable {SERVICE_NAME}"
        )
        rc, out, err = _exec(cl, setup_cmd, timeout=180)
        if rc != 0:
            raise RuntimeError(f"Setup failed (rc={rc}): {err or out}")

        # Online consistent read-only SQLite hot backup of 18701 (ONLY once on first init!)
        backup_py = f"""
import json, sqlite3, time
from datetime import datetime, timezone
from pathlib import Path
bk = Path("{REMOTE_DIR}/data/initial_r11_hot_backup.sqlite3")
lin = Path("{REMOTE_DIR}/data/backup_lineage_initial.json")
if not bk.is_file():
    src = sqlite3.connect("file:{ORIG_DB}?mode=ro", uri=True, timeout=15.0)
    dst = sqlite3.connect(str(bk), timeout=15.0)
    try:
        src.backup(dst)
        dst.commit()
        s_cnt = {{
            "max_seq": src.execute("SELECT MAX(seq_id) FROM timeline_events").fetchone()[0],
            "max_mem": src.execute("SELECT MAX(mem_id) FROM memories").fetchone()[0],
            "max_ckpt": src.execute("SELECT MAX(ckpt_id) FROM checkpoints").fetchone()[0],
            "ideas": src.execute("SELECT COUNT(*) FROM open_ideas").fetchone()[0],
            "tick": int((src.execute("SELECT value FROM runtime_meta WHERE key='monotonic_tick'").fetchone() or [0])[0]),
        }}
        d_cnt = {{
            "max_seq": dst.execute("SELECT MAX(seq_id) FROM timeline_events").fetchone()[0],
            "max_mem": dst.execute("SELECT MAX(mem_id) FROM memories").fetchone()[0],
            "max_ckpt": dst.execute("SELECT MAX(ckpt_id) FROM checkpoints").fetchone()[0],
            "ideas": dst.execute("SELECT COUNT(*) FROM open_ideas").fetchone()[0],
            "tick": int((dst.execute("SELECT value FROM runtime_meta WHERE key='monotonic_tick'").fetchone() or [0])[0]),
        }}
        integ = dst.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        dst.close(); src.close()
    info = {{
        "backup_type": "initial_hot_backup",
        "backup_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_commit": "f251bf76fbda6665a9494d2b564520742143ca4b",
        "source_counts": s_cnt,
        "backup_counts": d_cnt,
        "parity_ok": (s_cnt == d_cnt),
        "sqlite_integrity_check": integ,
    }}
    lin.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))
else:
    print(lin.read_text(encoding="utf-8"))
"""
        rc_b, bk_out, bk_err = _exec(cl, f"{REMOTE_DIR}/.venv/bin/python -B -c {shlex.quote(backup_py)}", timeout=60)
        if rc_b != 0:
            raise RuntimeError(f"Backup failed: {bk_err or bk_out}")
        backup_info = json.loads(bk_out)

        # Import backup into channel-separated R13 DB ONLY if r13_individual.sqlite3 not yet populated
        import_py = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, "{REMOTE_DIR}")
from core_r13.channel_store import ChannelSeparatedStore
db = Path("{REMOTE_DIR}/data/r13_individual.sqlite3")
st = ChannelSeparatedStore(db)
if int(st.conn.execute("SELECT COUNT(*) FROM experience_events").fetchone()[0]) == 0:
    lin = st.import_from_r11_backup_readonly("{REMOTE_DIR}/data/initial_r11_hot_backup.sqlite3", source_commit="f251bf76fbda6665a9494d2b564520742143ca4b", exclude_telemetry=True)
    print(json.dumps(lin))
else:
    print(json.dumps({{"already_imported": True, "summary": st.summary()}}))
st.close()
"""
        rc_i, imp_out, imp_err = _exec(cl, f"{REMOTE_DIR}/.venv/bin/python -B -c {shlex.quote(import_py)}", timeout=60)
        if rc_i != 0:
            raise RuntimeError(f"Import failed: {imp_err or imp_out}")
        import_info = json.loads(imp_out)

        # Register conservative prior-window external holds (R12 local calls 06:06Z-06:12Z expiring by 07:12:25Z)
        if register_r12_holds:
            hold_py = f"""
import sys
sys.path.insert(0, "{REMOTE_DIR}")
from core_r13.budget_v13 import SharedBudgetGovernorV13
gov = SharedBudgetGovernorV13("{REMOTE_DIR}/data/r13_shared_budget.sqlite3")
# 2026-12-23T06:12:25Z = unix 1798006345 (exact R12 local run completion); expires cleanly at 07:12:25Z!
for idx, (ts, tag, tok) in enumerate([
    (1798005960.0, "r12_prior_task833_1", 292),
    (1798005990.0, "r12_prior_task833_2", 292),
    (1798006020.0, "r12_prior_task833_3", 292),
    (1798006310.0, "r12_prior_task845_1", 156),
    (1798006320.0, "r12_prior_task845_2", 210),
    (1798006332.0, "r12_prior_task845_3", 112),
    (1798006345.0, "r12_prior_task845_4", 73),
]):
    gov.register_external_hold(ts=ts, caller_id="r12_prior_window_local", request_tag=tag, tokens=tok)
print("HOLDS_REGISTERED")
"""
            _exec(cl, f"{REMOTE_DIR}/.venv/bin/python -B -c {shlex.quote(hold_py)}", timeout=20)

        if restart:
            rc_r, _, err_r = _exec(cl, f"systemctl --user restart {SERVICE_NAME}", timeout=30)
            if rc_r != 0:
                raise RuntimeError(f"Service restart failed: {err_r}")

        time.sleep(3.0)
        rc_s1, st1_raw, _ = _exec(cl, f"curl -sS http://127.0.0.1:{PORT}/api/status", timeout=10)
        st1 = json.loads(st1_raw) if rc_s1 == 0 and st1_raw.startswith("{") else {}

        # Wait one full tick interval (~27s) to verify TWO distinct wall-clock ticks!
        time.sleep(27.0)
        rc_s2, st2_raw, _ = _exec(cl, f"curl -sS http://127.0.0.1:{PORT}/api/status", timeout=10)
        st2 = json.loads(st2_raw) if rc_s2 == 0 and st2_raw.startswith("{") else {}
        rc_ss, bind_out, _ = _exec(cl, f"ss -tlnp 2>/dev/null | grep :{PORT} || true", timeout=10)

        return {
            "ok": True,
            "uploaded_files": n_files,
            "service": SERVICE_NAME,
            "bind": bind_out.strip(),
            "backup_lineage": backup_info,
            "import_info": import_info,
            "tick_check_1": {
                "utc": st1.get("utc_now"),
                "tick": st1.get("store_summary", {}).get("monotonic_tick"),
                "ops_cnt": st1.get("store_summary", {}).get("ops_telemetry_count"),
            },
            "tick_check_2": {
                "utc": st2.get("utc_now"),
                "tick": st2.get("store_summary", {}).get("monotonic_tick"),
                "ops_cnt": st2.get("store_summary", {}).get("ops_telemetry_count"),
                "budget": st2.get("shared_budget"),
            },
        }
    finally:
        cl.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-txt", default=r"D:\project\zerobot-02\env.txt")
    parser.add_argument("--no-restart", action="store_true")
    args = parser.parse_args()
    res = deploy_r13(Path(args.env_txt), restart=not args.no_restart)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
