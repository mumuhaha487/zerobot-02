"""Isolated Ubuntu deployment tool for ZeroBot-Individual-01 (zero impact on /workspace/zerobot-02).

Strictly enforces:
- Independent directory: /home/<user>/zerobot-individual-01
- Independent Python venv (.venv) with numpy & scipy
- Independent SQLite WAL DB: data/individual_01.sqlite3
- Independent user systemd service: zerobot-individual-01.service
- Independent read-only observer port: 18701
- Zero secrets printed or uploaded to Git; runtime LLM config is extracted locally on Ubuntu
  into chmod-600 `.env.runtime` from the authorized host config.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import posixpath
import sys
import time
import urllib.request

try:
    import paramiko
except ImportError as exc:  # pragma: no cover
    raise SystemExit("paramiko is required for remote Ubuntu deployment") from exc


ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIRS = ("core", "adapters", "runtime", "baselines", "deployment")
REMOTE_DIR = "/home/mumuemhaha/zerobot-individual-01"
SERVICE_NAME = "zerobot-individual-01.service"
OBSERVER_PORT = 18701


def _load_ssh_creds(env_txt: Path | None) -> tuple[str, str, str]:
    host = os.environ.get("UBUNTU_HOST", "192.168.5.160")
    user = os.environ.get("UBUNTU_USER", "mumuemhaha")
    pw = os.environ.get("UBUNTU_SSH_PASSWORD", "")
    if not pw and env_txt and env_txt.is_file():
        sys.path.insert(0, str(env_txt.parent / "deploy"))
        import sync_ubuntu  # type: ignore
        creds = sync_ubuntu.parse_ubuntu_creds_from_env_txt(env_txt)
        host = creds.get("UBUNTU_HOST") or host
        user = creds.get("UBUNTU_USER") or user
        pw = creds.get("UBUNTU_SSH_PASSWORD") or pw
    if not pw:
        raise RuntimeError("Missing Ubuntu SSH password (set UBUNTU_SSH_PASSWORD or pass --env-txt)")
    return host, user, pw


def _exec(client: paramiko.SSHClient, cmd: str, timeout: int = 90) -> tuple[int, str, str]:
    _, out, err = client.exec_command(cmd, timeout=timeout)
    rc = out.channel.recv_exit_status()
    return rc, out.read().decode("utf-8", errors="replace").strip(), err.read().decode("utf-8", errors="replace").strip()


def _upload_tree(sftp: paramiko.SFTPClient, local_root: Path, remote_root: str) -> int:
    def _ensure_dir(rdir: str) -> None:
        parts = rdir.strip("/").split("/")
        cur = ""
        for part in parts:
            cur += "/" + part
            try:
                sftp.stat(cur)
            except IOError:
                sftp.mkdir(cur)

    _ensure_dir(remote_root)
    count = 0
    for dname in DEPLOY_DIRS:
        base = local_root / dname
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts or p.suffix == ".pyc" or not p.is_file():
                continue
            rel = p.relative_to(local_root).as_posix()
            rpath = posixpath.join(remote_root, rel)
            _ensure_dir(posixpath.dirname(rpath))
            tmp_path = rpath + ".tmp"
            sftp.put(str(p), tmp_path)
            sftp.posix_rename(tmp_path, rpath)
            count += 1
    return count


def deploy_and_start(env_txt: Path | None, restart: bool = True) -> dict[str, object]:
    host, user, pw = _load_ssh_creds(env_txt)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(hostname=host, port=22, username=user, password=pw, timeout=15)

    try:
        sftp = client.open_sftp()
        n_files = _upload_tree(sftp, ROOT, REMOTE_DIR)
        sftp.close()

        # Prepare independent data/logs directories & isolated venv (ZERO touch to /workspace/zerobot-02!)
        setup_cmd = (
            f"mkdir -p {REMOTE_DIR}/data {REMOTE_DIR}/logs ~/.config/systemd/user && "
            f"if [ ! -x {REMOTE_DIR}/.venv/bin/python ]; then "
            f"  uv venv {REMOTE_DIR}/.venv --python 3.12 && "
            f"  uv pip install --python {REMOTE_DIR}/.venv/bin/python numpy scipy; "
            f"fi && "
            f"grep -E '^(LLM_BASE_URL|LLM_API_KEY|LLM_MODEL)=' /workspace/zerobot-02/.env > {REMOTE_DIR}/.env.runtime && "
            f"chmod 600 {REMOTE_DIR}/.env.runtime && "
            f"cp {REMOTE_DIR}/deployment/{SERVICE_NAME} ~/.config/systemd/user/{SERVICE_NAME} && "
            f"systemctl --user daemon-reload && "
            f"systemctl --user enable {SERVICE_NAME}"
        )
        rc, out, err = _exec(client, setup_cmd, timeout=180)
        if rc != 0:
            raise RuntimeError(f"Setup failed (rc={rc}): {err or out}")

        if restart:
            rc2, out2, err2 = _exec(client, f"systemctl --user restart {SERVICE_NAME}", timeout=30)
            if rc2 != 0:
                raise RuntimeError(f"Service start failed (rc={rc2}): {err2 or out2}")

        time.sleep(3.5)
        rc3, svc_out, _ = _exec(client, f"systemctl --user is-active {SERVICE_NAME}; systemctl --user show -p MainPID --value {SERVICE_NAME}", timeout=15)
        lines = [ln.strip() for ln in svc_out.splitlines() if ln.strip()]
        is_active = lines[0] if lines else "unknown"
        main_pid = int(lines[1]) if len(lines) > 1 and lines[1].isdigit() else 0

        # Verify live HTTP observer endpoint via localhost on Ubuntu (firewall safely keeps port internal!)
        rc_h, h_raw, _ = _exec(client, f"curl -sS http://127.0.0.1:{OBSERVER_PORT}/health", timeout=10)
        rc_s, s_raw, _ = _exec(client, f"curl -sS http://127.0.0.1:{OBSERVER_PORT}/api/status", timeout=10)
        if rc_h != 0 or rc_s != 0:
            raise RuntimeError(f"Local observer health/status check failed (rc_h={rc_h}, rc_s={rc_s})")
        health = json.loads(h_raw)
        status = json.loads(s_raw)

        return {
            "ok": True,
            "host": host,
            "remote_dir": REMOTE_DIR,
            "service": SERVICE_NAME,
            "uploaded_files": n_files,
            "systemd_state": is_active,
            "main_pid": main_pid,
            "observer_port": OBSERVER_PORT,
            "health": health,
            "status_excerpt": {
                "individual_id": status.get("individual_id"),
                "model_name": status.get("model_name"),
                "model_online": status.get("model_online"),
                "real_uptime_seconds": status.get("real_uptime_seconds"),
                "store_summary": status.get("store_summary"),
            },
        }
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-txt", default="D:/project/zerobot-02/env.txt")
    parser.add_argument("--no-restart", action="store_true")
    args = parser.parse_args()
    res = deploy_and_start(Path(args.env_txt) if args.env_txt else None, restart=not args.no_restart)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
