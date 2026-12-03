"""Colab kernel entry point, starts one background training process."""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

root = Path("/content/r6b")
assert not (root / "job.pid").exists(), "Job already launched"
with zipfile.ZipFile("/content/r6b-inputs.zip") as z:
    z.extractall(root)
with (root/"run.log").open("wb") as f:
    job = subprocess.Popen([sys.executable, "-u", "scripts/remote_job.py"], cwd=root, stdout=f,
                           stderr=subprocess.STDOUT, start_new_session=True)
(root/"job.pid").write_text(str(job.pid))
print("started", job.pid)
