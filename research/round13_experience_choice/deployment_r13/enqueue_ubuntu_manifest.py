"""Upload a pre-approved Round 13 manifest to Ubuntu and enqueue it idempotently into r13_job_queue.sqlite3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import paramiko

R13_ROOT = Path(__file__).resolve().parents[1]
R11_ROOT = R13_ROOT.parent / "round11_open_ended_individual"
if str(R11_ROOT) not in sys.path:
    sys.path.insert(0, str(R11_ROOT))

from deployment.deploy_ubuntu import _load_ssh_creds, _exec

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-txt", default=r"D:\project\zerobot-02\env.txt")
    parser.add_argument("--manifest", default=str(R13_ROOT / "data_r13" / "r13_queue_manifest_v1.json"))
    args = parser.parse_args()

    mpath = Path(args.manifest)
    host, user, pw = _load_ssh_creds(Path(args.env_txt))
    remote_dir = f"/home/{user}/zerobot-individual-01-r13"
    remote_mpath = f"{remote_dir}/data/{mpath.name}"
    cl = paramiko.SSHClient()
    cl.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cl.connect(hostname=host, port=22, username=user, password=pw, timeout=15)
    try:
        sftp = cl.open_sftp()
        sftp.put(str(mpath), remote_mpath + ".tmp")
        sftp.posix_rename(remote_mpath + ".tmp", remote_mpath)
        sftp.close()

        cmd = (
            f"{remote_dir}/.venv/bin/python -B {remote_dir}/core_r13/r13_daemon.py "
            f"--data-dir {remote_dir}/data "
            f"--budget-ledger {remote_dir}/data/r13_shared_budget.sqlite3 "
            f"--enqueue-manifest {remote_mpath}"
        )
        rc, out, err = _exec(cl, cmd, timeout=30)
        if rc != 0:
            raise RuntimeError(f"Enqueue failed rc={rc}: {err or out}")
        print(out)
    finally:
        cl.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
