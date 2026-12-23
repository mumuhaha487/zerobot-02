"""Deploy & inspect isolated Round 14 live Ubuntu persistent individual (`ZeroBot-Individual-01-R14`, 127.0.0.1:18705).

Guarantees:
- ZERO modification to 18600 (production), 18701 (R11), 18702 (R12), 18703 (R13), or 18704 (R13 offline worker).
- Installs & starts `zerobot-individual-01-r14.service` under `systemctl --user`.
- Supports `--status` to fetch a read-only live status + decisions + checkpoints snapshot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import paramiko

R14_ROOT = Path(__file__).resolve().parents[1]
R11_ROOT = R14_ROOT.parent / "round11_open_ended_individual"
if str(R11_ROOT) not in sys.path:
    sys.path.insert(0, str(R11_ROOT))

from deployment.deploy_ubuntu import _load_ssh_creds


def _sftp_mkdir_p(sftp: paramiko.SFTPClient, remote_dir: str) -> None:
    cur = ""
    for p in remote_dir.strip("/").split("/"):
        cur = f"{cur}/{p}"
        try:
            sftp.stat(cur)
        except FileNotFoundError:
            sftp.mkdir(cur)


def _ssh_exec(cl: paramiko.SSHClient, cmd: str, timeout: int = 30) -> tuple[int, str, str]:
    stdin, stdout, stderr = cl.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    return stdout.channel.recv_exit_status(), out, err


def deploy(env_txt: Path, commit_sha: str) -> int:
    host, user, pw = _load_ssh_creds(env_txt)
    remote_dir = f"/home/{user}/zerobot-individual-01-r14-live"
    cl = paramiko.SSHClient()
    cl.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cl.connect(hostname=host, port=22, username=user, password=pw, timeout=20)
    try:
        sftp = cl.open_sftp()
        for sub in ["core_r14", "daemon_r14", "data", "data/local_inbox"]:
            _sftp_mkdir_p(sftp, f"{remote_dir}/{sub}")

        for folder in ["core_r14", "daemon_r14"]:
            for f in sorted((R14_ROOT / folder).glob("*.py")):
                rpath = f"{remote_dir}/{folder}/{f.name}"
                sftp.put(str(f), rpath + ".tmp")
                sftp.posix_rename(rpath + ".tmp", rpath)

        # Record exact deployed frozen commit SHA
        meta_path = f"{remote_dir}/data/deployed_version.json"
        with sftp.open(meta_path, "w") as fh:
            fh.write(json.dumps({"frozen_commit": commit_sha, "deployed_ts": time.time()}, indent=2))

        # Install systemd user unit
        unit_dir = f"/home/{user}/.config/systemd/user"
        _sftp_mkdir_p(sftp, unit_dir)
        local_unit = R14_ROOT / "deployment_r14" / "zerobot-individual-01-r14.service"
        sftp.put(str(local_unit), f"{unit_dir}/zerobot-individual-01-r14.service.tmp")
        sftp.posix_rename(f"{unit_dir}/zerobot-individual-01-r14.service.tmp", f"{unit_dir}/zerobot-individual-01-r14.service")
        sftp.close()

        for cmd in [
            "systemctl --user daemon-reload",
            "systemctl --user enable --now zerobot-individual-01-r14.service",
            "sleep 3",
            "systemctl --user is-active zerobot-individual-01-r14.service zerobot-individual-01-r13.service zerobot-individual-01-r12-replica.service zerobot-individual-01.service",
            "curl -sS http://127.0.0.1:18705/api/status",
        ]:
            rc, out, err = _ssh_exec(cl, cmd, timeout=30)
            print(f"$ {cmd}\nRC={rc}\n{out.strip()}")
            if err.strip():
                print("ERR:", err.strip())
        return 0
    finally:
        cl.close()


def fetch_status(env_txt: Path, save_to: Path | None) -> int:
    host, user, pw = _load_ssh_creds(env_txt)
    cl = paramiko.SSHClient()
    cl.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cl.connect(hostname=host, port=22, username=user, password=pw, timeout=20)
    try:
        rc, out, err = _ssh_exec(
            cl,
            "python3 -c \"import urllib.request, json; "
            "res={k: json.loads(urllib.request.urlopen(f'http://127.0.0.1:18705/api/{k}', timeout=5).read().decode()) for k in ['status','decisions','events','retained']}; "
            "print(json.dumps(res, ensure_ascii=False, indent=2))\"",
            timeout=25,
        )
        if rc != 0:
            print("STATUS_ERR:", err or out, file=sys.stderr)
            return rc
        if save_to is not None:
            save_to.parent.mkdir(parents=True, exist_ok=True)
            save_to.write_text(out, encoding="utf-8")
            print("SAVED SNAPSHOT:", save_to)
        data = json.loads(out)
        print(json.dumps(data["status"], ensure_ascii=False, indent=2))
        print("RETAINED:", len(data["retained"]["retained"]))
        for r in data["retained"]["retained"][:5]:
            print("  -", r["tick"], r["phase"], r["raw_model_text"][:90])
        return 0
    finally:
        cl.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--commit-sha", default="HEAD")
    parser.add_argument("--save-snapshot", default="")
    parser.add_argument("--env-txt", default=r"D:\project\zerobot-02\env.txt")
    args = parser.parse_args()
    if args.deploy:
        return deploy(Path(args.env_txt), args.commit_sha)
    if args.status:
        return fetch_status(Path(args.env_txt), Path(args.save_snapshot) if args.save_snapshot else None)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
