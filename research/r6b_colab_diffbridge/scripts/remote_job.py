"""Run as a standalone process under /content/r6b; archive completed artifacts."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path

root = Path(os.environ.get("R6B_JOB_ROOT", "/content/r6b"))
os.chdir(root)
env = json.loads(Path("environment.json").read_text())
out = root / "results"
out.mkdir(exist_ok=True)
for name in (("environment.json", "probe.json") if (root/"probe.json").exists() else ("environment.json",)):
    shutil.copyfile(root / name, out / name)
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false",
                  PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
success = False
try:
    subprocess.run([sys.executable, "-u", "scripts/train.py", "--model", env["repo"], "--revision", env["revision"]], check=True)
    subprocess.run([sys.executable, "-u", "scripts/audit_language.py"], check=True)
    success = True
except Exception:
    traceback.print_exc()
finally:
    sys.stdout.flush()
    sys.stderr.flush()
    shutil.copyfile("run.log", out / "run.log")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "transfer.json")
    manifest = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out / "transfer.json").write_text(json.dumps(dict(success=success, sha256=manifest), indent=2))
    with zipfile.ZipFile("results.tmp", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in files + [out / "transfer.json"]:
            z.write(p, str(p.relative_to(out)))
    os.replace("results.tmp", root.parent / (root.name + "-results.zip"))
    (root / "job_status.json").write_text(json.dumps({"complete": True, "success":success}))
