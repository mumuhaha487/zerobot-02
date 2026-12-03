"""Record operations for the single authorized Colab session."""
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSION = "round8b-run"
LOG = ROOT / "receipts"


def now():
    return datetime.now(timezone.utc).isoformat()


def call(args, label):
    if args != ["sessions"] and args[1:3] != ["-s", SESSION]:
        raise ValueError("Session selection required")
    LOG.mkdir(exist_ok=True)
    start = now()
    cp = subprocess.run(["colab", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    output = cp.stdout.decode("utf-8", errors="replace")
    entry = dict(start=start, end=now(), args=args, rc=cp.returncode, output=output)
    (LOG / (start.replace(":", "-") + "_" + label + ".json")).write_text(
        json.dumps(entry, ensure_ascii=True, indent=2), encoding="utf-8")
    print(output.encode(sys.stdout.encoding or "utf-8", "replace").decode(sys.stdout.encoding or "utf-8"), flush=True)
    return cp.returncode, output


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    code, _ = call([command, *([] if command == "sessions" else ["-s", SESSION]), *args], command)
    raise SystemExit(code)
