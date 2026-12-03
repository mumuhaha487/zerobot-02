"""Download both completed archives, verify extracted files, and release only round6b-run."""
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone

from transfer import ROOT, RUN, unpack

SESSION = "round6b-run"


def colab(*args):
    cp = subprocess.run(["colab", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        env={**os.environ, "PYTHONIOENCODING":"utf-8"})
    log = cp.stdout.decode("utf-8", errors="replace")
    if cp.returncode:
        raise RuntimeError(f"colab {args[0]} failed ({cp.returncode}): {log[-600:]}")
    return log


def collect():
    files = {}
    for scale, remote, local in (("1.7b","r6b-results","results"), ("4b","r6b-4b-results","4b-results")):
        path = RUN / (local + ".zip")
        # CLI downloads directly; a successful extraction also verifies all member digests.
        colab("download", "-s", SESSION, "/content/" + remote + ".zip", str(path))
        if not unpack(scale):
            raise RuntimeError(f"{scale} archive reports an incomplete experiment")
        files[scale] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
    verified = datetime.now(timezone.utc).isoformat()
    stop = colab("stop", "-s", SESSION)
    for _ in range(4):
        state = colab("sessions")
        if f"[{SESSION}]" not in state and ("No active sessions" in state or "Hardware:" in state):
            break
        time.sleep(2)
    else:
        raise RuntimeError("Session release not confirmed")
    receipt = dict(session=SESSION, archives=files, verified_utc=verified,
                   released_utc=datetime.now(timezone.utc).isoformat(), stop_exit_code=0,
                   confirmation_command="colab sessions", session_absent=True,
                   stop_response=[line for line in stop.splitlines() if SESSION in line or "stopped" in line.lower()])
    (ROOT/"results"/"release_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    collect()
