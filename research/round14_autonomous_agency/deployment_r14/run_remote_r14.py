"""Sync `research/round14_autonomous_agency` code to isolated Ubuntu `/home/<user>/zerobot-individual-01-r14`
and execute a specified R14 experiment script remotely (strictly decoupled from 18600/18701/18702/18703,
honoring `natural_priority.flag` and logging every offline 9B call to `r14_offline_usage.sqlite3`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import paramiko

R14_ROOT = Path(__file__).resolve().parents[1]
R11_ROOT = R14_ROOT.parent / "round11_open_ended_individual"
if str(R11_ROOT) not in sys.path:
    sys.path.insert(0, str(R11_ROOT))

from deployment.deploy_ubuntu import _load_ssh_creds


def _sftp_mkdir_p(sftp: paramiko.SFTPClient, remote_dir: str) -> None:
    parts = remote_dir.strip("/").split("/")
    cur = ""
    for p in parts:
        cur = f"{cur}/{p}"
        try:
            sftp.stat(cur)
        except FileNotFoundError:
            sftp.mkdir(cur)


def sync_and_run(script_rel: str, script_args: list[str], pull_rel_paths: list[str], env_txt: Path) -> int:
    host, user, pw = _load_ssh_creds(env_txt)
    remote_base = f"/home/{user}/zerobot-individual-01-r14"
    venv_py = f"/home/{user}/zerobot-individual-01-r13/.venv/bin/python"
    env_runtime = f"/home/{user}/zerobot-individual-01-r13/.env.runtime"
    nat_flag = f"/home/{user}/zerobot-individual-01-r13/data/natural_priority.flag"

    cl = paramiko.SSHClient()
    cl.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cl.connect(hostname=host, port=22, username=user, password=pw, timeout=20)
    try:
        sftp = cl.open_sftp()
        for sub in ["core_r14", "experiments_r14", "eval_r14", "tests_r14", "data_r14", "daemon_r14", "raw_results_r14", "data"]:
            _sftp_mkdir_p(sftp, f"{remote_base}/{sub}")

        # Upload all code & frozen data files (NEVER credentials or DBs!)
        for folder in ["core_r14", "experiments_r14", "eval_r14", "tests_r14", "data_r14", "daemon_r14"]:
            local_dir = R14_ROOT / folder
            if not local_dir.is_dir():
                continue
            for f in sorted(local_dir.rglob("*")):
                if f.is_file() and f.suffix in (".py", ".json", ".jsonl", ".md") and "__pycache__" not in str(f):
                    rel = f.relative_to(R14_ROOT).as_posix()
                    rpath = f"{remote_base}/{rel}"
                    _sftp_mkdir_p(sftp, str(Path(rpath).parent).replace("\\", "/"))
                    sftp.put(str(f), rpath + ".tmp")
                    sftp.posix_rename(rpath + ".tmp", rpath)

        extra = " ".join(script_args)
        cmd = (
            f"cd {remote_base} && "
            f"R14_ENV_FILE={env_runtime} "
            f"R14_NAT_PRIORITY_FLAG={nat_flag} "
            f"R14_DATA_DIR={remote_base}/data "
            f"{venv_py} -B {script_rel} {extra}"
        )
        stdin, stdout, stderr = cl.exec_command(cmd, timeout=7200)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        rc = stdout.channel.recv_exit_status()
        if out.strip():
            print(out)
        if err.strip():
            print("REMOTE_STDERR:", err, file=sys.stderr)

        # Pull requested result files back locally
        for rel in pull_rel_paths:
            rfile = f"{remote_base}/{rel}"
            lfile = R14_ROOT / rel
            lfile.parent.mkdir(parents=True, exist_ok=True)
            try:
                sftp.get(rfile, str(lfile) + ".tmp")
                Path(str(lfile) + ".tmp").replace(lfile)
                print(f"PULLED: {lfile}")
            except Exception as exc:
                print(f"PULL_FAILED {rfile}: {exc}", file=sys.stderr)
        sftp.close()
        return rc
    finally:
        cl.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", required=True, help="Relative path inside research/round14_autonomous_agency/")
    parser.add_argument("--pull", nargs="*", default=[], help="Relative result paths to pull back")
    parser.add_argument("--env-txt", default=r"D:\project\zerobot-02\env.txt")
    parser.add_argument("rest", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    rest = [x for x in args.rest if x != "--"]
    return sync_and_run(args.script, rest, args.pull, Path(args.env_txt))


if __name__ == "__main__":
    raise SystemExit(main())
