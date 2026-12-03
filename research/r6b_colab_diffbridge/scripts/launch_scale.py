import subprocess
import sys
from pathlib import Path

root = Path("/content/r6b-4b")
root.mkdir(exist_ok=True)
assert not (root / "job.pid").exists(), "4B job already launched"
with (root / "run.log").open("wb") as f:
    p = subprocess.Popen([sys.executable,"-u","/content/r6b-scale-job.py"],
                         cwd=root, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
(root/"job.pid").write_text(str(p.pid))
print("4B queue process",p.pid)
