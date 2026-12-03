"""Prefetch 4B with public access; wait for the first job to release the GPU."""
import json
import os
import runpy
import time
import zipfile
from pathlib import Path

os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
from huggingface_hub import snapshot_download

root = Path("/content/r6b-4b")
primary = Path("/content/r6b")
root.mkdir(exist_ok=True)
with zipfile.ZipFile("/content/r6b-inputs.zip") as z:
    z.extractall(root)
env = json.loads((primary / "environment.json").read_text())
env["repo"] = "Qwen/Qwen3-4B"
env["revision"] = "1cfa9a7208912126459214e8b04321603b3df60c"
env["location"] = snapshot_download(env["repo"], revision=env["revision"], token=False,
                                    allow_patterns=["*.json", "*.safetensors", "*.txt"], max_workers=3)
(root/"environment.json").write_text(json.dumps(env, indent=2))
print("4B prefetched", env["revision"], flush=True)
for _ in range(720):
    if (primary / "job_status.json").exists():
        assert json.loads((primary / "job_status.json").read_text())["success"], "Primary job failed"
        break
    time.sleep(5)
else:
    raise TimeoutError("Primary did not finish")
os.environ["R6B_JOB_ROOT"] = str(root)
runpy.run_path("/content/r6b-generic-job.py", run_name="__main__")
