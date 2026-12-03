"""Run the documented entry twice and compare the actual bytes, including figures."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def snapshot():
    buf = {"MANIFEST.json": (ROOT/"MANIFEST.json").read_bytes()}
    manifest = json.loads(buf["MANIFEST.json"])
    for group in ("artifacts", "source"):
        for name, expected in manifest[group].items():
            raw = (ROOT/name).read_bytes()
            if digest(raw) != expected:
                raise ValueError(f"Checksum mismatch: {name}")
            buf[name] = raw
    return buf


def main():
    previous = None
    for i in range(2):
        print(f"Reproduction {i+1}/2", flush=True)
        subprocess.run([sys.executable, "run_r4c.py"], cwd=ROOT, check=True)
        current = snapshot()
        if previous is not None and current != previous:
            changed = [n for n in sorted(current.keys() | previous.keys()) if current.get(n) != previous.get(n)]
            raise RuntimeError("Two runs differ: "+", ".join(changed))
        previous = current
    raw = current["MANIFEST.json"]
    receipt = {"matching_complete_runs":2, "comparison":"byte-for-byte",
               "entry":"python run_r4c.py", "manifest_sha256":digest(raw),
               "count_source":len(json.loads(raw)["source"]), "count_outputs":len(json.loads(raw)["artifacts"]),
               "verified_files":sorted(current)}
    (ROOT/"REPRODUCED.json").write_bytes((json.dumps(receipt, sort_keys=True, indent=2)+"\n").encode())
    print("Verified byte-for-byte: "+receipt["manifest_sha256"], flush=True)


if __name__ == "__main__":
    main()
