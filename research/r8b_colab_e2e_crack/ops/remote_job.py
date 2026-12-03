"""Consume one locally specified job; write an integrity-checked archive, also on failure."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

ROOT = Path("/content/r8b")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(name):
    spec = json.loads((ROOT / (name + ".job.json")).read_text())
    job = ROOT / spec["work"]
    job.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_XET": "1",
           "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
    state = dict(name=name, start=time.time(), success=False)
    try:
        for dep in spec.get("wait", []):
            until = time.time() + 7200
            while not (ROOT / dep).is_file():
                if time.time() >= until:
                    raise TimeoutError(dep)
                time.sleep(2)
            if dep.endswith(".state.json"):
                assert json.loads((ROOT/dep).read_text())["success"], dep
        for location in spec.get("unpack", []):
            with zipfile.ZipFile(ROOT / location) as z:
                for member in z.namelist():
                    if not (job / member).resolve().is_relative_to(job):
                        raise ValueError(member)
                z.extractall(job)
        for argv in spec["commands"]:
            print("RUN", argv, flush=True)
            subprocess.run(argv, cwd=job, env=env, check=True)
        for target in spec.get("require", []):
            if not (job / target).exists():
                raise FileNotFoundError(target)
        state["success"] = True
    except BaseException:
        state["error"] = traceback.format_exc()
        print(state["error"], flush=True)
    state["finished"] = time.time()
    targets = {}
    for pattern in spec["collect"]:
        for path in job.glob(pattern):
            if path.is_file():
                targets[path.relative_to(job).as_posix()] = path
    for extra in ("environment.json", name + ".log"):
        if (ROOT / extra).exists():
            targets["_remote/" + extra] = ROOT / extra
    archive = ROOT / (name + ".zip")
    with zipfile.ZipFile(archive.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for key, path in sorted(targets.items()):
            z.write(path, key)
        z.writestr("_remote/manifest.json", json.dumps({k:digest(p) for k,p in targets.items()}, indent=2))
        z.writestr("_remote/state.json", json.dumps(state, indent=2))
    archive.with_suffix(".tmp").replace(archive)
    state.update(sha256=digest(archive), bytes=archive.stat().st_size, count=len(targets))
    tmp = ROOT / (name + ".state.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(ROOT/(name + ".state.json"))
    return int(not state["success"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
