"""Deploy and start isolated Round 12 Ubuntu replica from a consistent SQLite online backup (Items 2 & 3).

Strict guarantees:
- ZERO writes to original `/home/<user>/zerobot-individual-01` or production `/workspace/zerobot-02`.
- Uses Python `sqlite3.Connection.backup()` over a read-only URI connection (`?mode=ro`) to copy the
  live SQLite database cleanly while the original individual continues running untouched.
- Records full `replica_lineage.json` (source commit, checkpoint id, cutoff seq_id, row parity check).
- Runs ONE explicit tagged `connectivity_test` against the real 9B endpoint inside the isolated replica.
- Starts independent user systemd service `zerobot-individual-01-r12-replica.service` bound ONLY to `127.0.0.1:18702`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import posixpath
import shlex
import sys
import time
import paramiko

R12_ROOT = Path(__file__).resolve().parents[1]
R11_ROOT = R12_ROOT.parent / "round11_open_ended_individual"
sys.path.insert(0, str(R11_ROOT))
from deployment.deploy_ubuntu import _load_ssh_creds, _exec  # type: ignore


REMOTE_REPLICA_DIR = "/home/mumuemhaha/zerobot-individual-01-r12-replica"
REMOTE_ORIG_DIR = "/home/mumuemhaha/zerobot-individual-01"
REPLICA_SERVICE = "zerobot-individual-01-r12-replica.service"
REPLICA_PORT = 18702


def _sftp_put_tree(sftp: paramiko.SFTPClient, local_base: Path, remote_base: str, rel_files: list[str]) -> int:
    def _mkdir_p(rdir: str) -> None:
        cur = ""
        for part in rdir.strip("/").split("/"):
            cur += "/" + part
            try:
                sftp.stat(cur)
            except IOError:
                sftp.mkdir(cur)

    count = 0
    for rel in rel_files:
        lp = local_base / rel
        if not lp.is_file():
            continue
        rp = posixpath.join(remote_base, rel.replace("\\", "/"))
        _mkdir_p(posixpath.dirname(rp))
        tmp = rp + ".tmp"
        sftp.put(str(lp), tmp)
        try:
            sftp.remove(rp)
        except IOError:
            pass
        sftp.rename(tmp, rp)
        count += 1
    return count


def deploy_replica(env_txt: Path, source_commit: str = "f251bf76fbda6665a9494d2b564520742143ca4b") -> dict:
    host, user, pw = _load_ssh_creds(env_txt)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, username=user, password=pw, timeout=20)
    try:
        sftp = client.open_sftp()
        try:
            r12_files = [
                "core_r12/__init__.py",
                "core_r12/shared_budget.py",
                "core_r12/text_representation.py",
                "core_r12/retrieval_policies.py",
                "core_r12/delegation_parser_v2.py",
                "core_r12/replica_daemon.py",
                "deployment_r12/zerobot-individual-01-r12-replica.service",
            ]
            r11_ro_files = [
                "core/__init__.py",
                "core/cognitive_core_v2.py",
                "core/memory_store.py",
                "adapters/__init__.py",
                "adapters/experience_feeds.py",
            ]
            n1 = _sftp_put_tree(sftp, R12_ROOT, REMOTE_REPLICA_DIR, r12_files)
            n2 = _sftp_put_tree(sftp, R11_ROOT, posixpath.join(REMOTE_REPLICA_DIR, "r11_readonly"), r11_ro_files)
        finally:
            sftp.close()

        # 1. Create isolated venv (using uv) + copy .env.runtime locally with chmod 600 (zero secrets over network!)
        setup_cmd = (
            f"mkdir -p {REMOTE_REPLICA_DIR}/data ~/.config/systemd/user && "
            f"if [ ! -x {REMOTE_REPLICA_DIR}/.venv/bin/python ]; then "
            f"  uv venv {REMOTE_REPLICA_DIR}/.venv --python 3.12 && "
            f"  uv pip install --python {REMOTE_REPLICA_DIR}/.venv/bin/python numpy scipy; "
            f"fi && "
            f"cp {REMOTE_ORIG_DIR}/.env.runtime {REMOTE_REPLICA_DIR}/.env.runtime && "
            f"chmod 600 {REMOTE_REPLICA_DIR}/.env.runtime && "
            f"cp {REMOTE_REPLICA_DIR}/deployment_r12/{REPLICA_SERVICE} ~/.config/systemd/user/{REPLICA_SERVICE}"
        )
        rc, out, err = _exec(client, setup_cmd, timeout=180)
        if rc != 0:
            raise RuntimeError(f"Replica venv/env setup failed (rc={rc}): {err or out}")

        # 2. Consistent SQLite online backup from original (read-only URI!) ONLY if replica DB does not yet exist
        backup_py = f"""
import json, sqlite3, time
from pathlib import Path
src_path = Path("{REMOTE_ORIG_DIR}/data/individual_01.sqlite3")
dst_path = Path("{REMOTE_REPLICA_DIR}/data/replica_01.sqlite3")
lin_path = Path("{REMOTE_REPLICA_DIR}/data/replica_lineage.json")
if not dst_path.is_file():
    src = sqlite3.connect(f"file:{{src_path}}?mode=ro", uri=True, timeout=15.0)
    dst = sqlite3.connect(str(dst_path))
    with dst:
        src.backup(dst)
    # Verify exact cutoff parity right after backup
    s_ev = src.execute("SELECT COUNT(*), COALESCE(MAX(seq_id),0) FROM timeline_events").fetchone()
    d_ev = dst.execute("SELECT COUNT(*), COALESCE(MAX(seq_id),0) FROM timeline_events").fetchone()
    s_ck = src.execute("SELECT COUNT(*), COALESCE(MAX(ckpt_id),0) FROM checkpoints").fetchone()
    d_ck = dst.execute("SELECT COUNT(*), COALESCE(MAX(ckpt_id),0) FROM checkpoints").fetchone()
    s_mem = src.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    d_mem = dst.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    d_tick = dst.execute("SELECT value FROM runtime_meta WHERE key='monotonic_tick'").fetchone()
    integ = dst.execute("PRAGMA integrity_check").fetchone()[0]
    src.close(); dst.close()
    lineage = {{
        "replica_id": "ZeroBot-Individual-01-R12-Replica",
        "source_individual_id": "ZeroBot-Individual-01",
        "source_code_commit": "{source_commit}",
        "backup_method": "sqlite3.Connection.backup(mode=ro)",
        "backup_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_ckpt_id": int(s_ck[1]),
        "replica_ckpt_id": int(d_ck[1]),
        "cutoff_seq_id": int(d_ev[1]),
        "cutoff_tick": int(d_tick[0]) if d_tick else 0,
        "source_counts": {{"events": int(s_ev[0]), "memories": int(s_mem), "checkpoints": int(s_ck[0])}},
        "replica_counts": {{"events": int(d_ev[0]), "memories": int(d_mem), "checkpoints": int(d_ck[0])}},
        "parity_ok": bool(s_ev == d_ev and s_ck == d_ck and s_mem == d_mem and integ == "ok"),
        "sqlite_integrity_check": integ,
    }}
    lin_path.write_text(json.dumps(lineage, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(lineage, ensure_ascii=False))
else:
    print(lin_path.read_text(encoding="utf-8") if lin_path.is_file() else "{{\\"already_exists\\": true}}")
"""
        rc, bk_out, bk_err = _exec(client, f"{REMOTE_REPLICA_DIR}/.venv/bin/python -B -c {shlex.quote(backup_py)}", timeout=60)
        if rc != 0:
            raise RuntimeError(f"Online SQLite backup failed (rc={rc}): {bk_err or bk_out}")
        lineage = json.loads(bk_out)

        # 3. Execute ONE explicit tagged connectivity_test to real 9B inside isolated replica (Item 3!)
        conn_cmd = (
            f"cd {REMOTE_REPLICA_DIR} && .venv/bin/python -B core_r12/replica_daemon.py "
            f"--data-dir {REMOTE_REPLICA_DIR}/data "
            f"--budget-ledger {REMOTE_REPLICA_DIR}/data/shared_budget_ledger.sqlite3 "
            f"--env-file {REMOTE_REPLICA_DIR}/.env.runtime "
            f"--connectivity-test-only"
        )
        rc_c, conn_out, conn_err = _exec(client, conn_cmd, timeout=60)
        conn_receipt = json.loads(conn_out) if conn_out.strip().startswith("{") else {"ok": False, "rc": rc_c, "err": conn_err[:200]}

        # 4. Reload user systemd, enable & start isolated replica service
        start_cmd = f"systemctl --user daemon-reload && systemctl --user enable --now {REPLICA_SERVICE} && sleep 3 && systemctl --user is-active {REPLICA_SERVICE}"
        rc_s, st_out, st_err = _exec(client, start_cmd, timeout=45)
        if rc_s != 0:
            raise RuntimeError(f"Replica service start failed (rc={rc_s}): {st_err or st_out}")

        # 5. Wait for at least 1 post-start real tick (~28s) and collect live status receipt + socket bind proof
        time.sleep(28)
        rc_h, st_json, _ = _exec(client, f"curl -sS http://127.0.0.1:{REPLICA_PORT}/api/status", timeout=15)
        rc_p, bind_out, _ = _exec(client, f"ss -tlnp 2>/dev/null | grep {REPLICA_PORT} || true", timeout=10)
        rc_o, orig_out, _ = _exec(client, "curl -sS http://127.0.0.1:18701/api/status", timeout=15)
        return {
            "uploaded_files": {"r12": n1, "r11_readonly": n2},
            "lineage": lineage,
            "connectivity_test": conn_receipt,
            "systemd_active": st_out.strip(),
            "socket_bind": bind_out.strip(),
            "replica_post_start_status": json.loads(st_json) if rc_h == 0 and st_json.strip().startswith("{") else {},
            "original_untouched_check": {
                k: json.loads(orig_out).get(k) for k in ("individual_id", "pid", "total_llm_calls", "store_summary")
            } if rc_o == 0 and orig_out.strip().startswith("{") else {},
        }
    finally:
        client.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-txt", default=r"D:\project\zerobot-02\env.txt")
    args = ap.parse_args()
    res = deploy_replica(Path(args.env_txt))
    print(json.dumps(res, indent=2, ensure_ascii=False))
