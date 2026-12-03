"""Wait cheaply for progress; other notebook jobs run in separate processes."""
import json
import time
from pathlib import Path

roots = [Path("/content/r6b"), Path("/content/r6b-4b")]
last = None
for i in range(42):
    status = []
    for r in roots:
        if (r/"job_status.json").exists():
            status.append("done" if json.loads((r/"job_status.json").read_text())["success"] else "failed")
        else:
            proc = Path("/proc", (r/"job.pid").read_text(), "stat")
            if not proc.exists() or proc.read_text().split(") ",1)[-1].split(" ",1)[0] == "Z":
                status.append("failed")
            else:
                status.append("running")
    lines = []
    for r,s in zip(roots,status):
        log = (r/"run.log").read_text(errors="replace").splitlines()
        lines.append(f"{r.name}: {s} {log[-1][:120] if log else ''}")
    current = " | ".join(lines)
    if current != last:
        print(current, flush=True)
        last = current
    if "failed" in status:
        print("R6B_JOB_FAILED",flush=True)
        break
    if status == ["done","done"]:
        print("R6B_BOTH_READY",flush=True)
        break
    time.sleep(3)
