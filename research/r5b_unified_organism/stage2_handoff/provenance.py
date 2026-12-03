"""Record the environment and link the report to immutable input/output bytes."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from lock_protocol import verify_lock


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def fresh(path,data):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("begin","seal","verify"))
    parser.add_argument("primary",type=Path)
    parser.add_argument("--artifacts",type=Path,nargs="*",default=[])
    a=parser.parse_args()
    p=a.primary.resolve()
    if not p.is_relative_to((ROOT/"results/stage2_gpu").resolve()):
        raise ValueError("expected a primary GPU run in the designated directory")
    run=json.loads((p/"run.json").read_bytes())
    folder=HERE/p.name
    folder.mkdir(exist_ok=True)
    protocol=verify_lock()
    source=ROOT.parent/"r5a_interface_diag/REPORT_R5A_INTERFACE.md"
    profile=HERE/"native_5a.json"
    evidence=run["interface_evidence"]
    if (run["lock"]!=protocol or digest(source)!=evidence["evidence_sha256"] or
            digest(profile)!=evidence["profile_sha256"] or
            any(v!={"interface":"native-no-think","think_tokens":0} for v in run["interfaces"].values())):
        raise ValueError("protocol / 5A handoff mismatch")
    if a.action=="begin":
        data={"utc":datetime.now(timezone.utc).isoformat(),"python":sys.version,
              "platform":platform.platform(),"primary":p.relative_to(ROOT).as_posix(),
              "command":"python -B run_stage2_gpu.py --authorize-gpu --profile-5a stage2_handoff/native_5a.json",
              "mode":"single-request empty-think; no system message",
              "evidence":evidence,"lock":protocol,
              "stage1_results_lock":digest(ROOT/"results/stage1/results_lock.json"),
              "supplement_manifest":digest(ROOT/"supplement/manifest.json"),
              "device_snapshot":subprocess.check_output(
                  ["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total",
                   "--format=csv,noheader"],text=True).strip()}
        fresh(folder/"environment.json",data)
    elif a.action=="seal":
        if run["status"]!="complete" or len(run["completed"])!=6 or not a.artifacts:
            raise ValueError("expected a full main run and requested audit artifacts")
        files=set()
        for path in [p,folder/"environment.json",profile,*a.artifacts]:
            path=path.resolve()
            if not path.is_relative_to(ROOT) or not path.exists():
                raise ValueError(str(path))
            files.update(f for f in (path.rglob("*") if path.is_dir() else [path])
                         if f.is_file() and not {"__pycache__","cuda-cache"}.intersection(f.parts))
        fresh(folder/"delivery_lock.json",{"primary":p.name,"protocol":protocol,
              "stage1_results_lock":digest(ROOT/"results/stage1/results_lock.json"),
              "sha256":{f.relative_to(ROOT).as_posix():digest(f) for f in sorted(files)}})
    else:
        lock=json.loads((folder/"delivery_lock.json").read_bytes())
        if (lock["primary"]!=p.name or lock["protocol"]!=protocol or
                lock["stage1_results_lock"]!=digest(ROOT/"results/stage1/results_lock.json")):
            raise ValueError("delivery identity mismatch")
        for name,h in lock["sha256"].items():
            file=(ROOT/name).resolve()
            if not file.is_relative_to(ROOT) or digest(file)!=h:
                raise ValueError("changed file: "+name)
        print(f"Verified {len(lock['sha256'])} deliverables and the Stage 1 protocol.")


if __name__=="__main__":
    main()
