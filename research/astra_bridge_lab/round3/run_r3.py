"""Run the CPU studies twice, then the GPU coexecution trials, then compare them."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CPU=("semantic","thought","language_audit")


def stage(name,out):
    out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,R3_RESULTS_DIR=str(out),PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",
             OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4")
    start=time.perf_counter()
    print(f"{out.name} | {name}",flush=True)
    subprocess.run([sys.executable,"-B",str(ROOT/(name+".py"))],cwd=ROOT,env=env,check=True)
    elapsed=time.perf_counter()-start
    print(f"{out.name} | {name} finished in {elapsed:.1f}s",flush=True)
    return dict(output=out.name,stage=name,seconds=elapsed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--once",action="store_true",help="one complete measurement instead of two")
    group.add_argument("--finish",action="store_true",help="reuse primary CPU results; run fresh CPU replay, both hardware suites and audit")
    group.add_argument("--stage",choices=(*CPU,"coexec","analyze"),help="run a single stage in the primary directory")
    args=p.parse_args()
    original,replay=ROOT/"results",ROOT/"replay"
    if args.stage:
        stage(args.stage,original)
        return
    logs=[]
    targets=[original] if args.once else [original,replay]
    for target in targets:
        if target==original and args.finish:
            if not all((target/x).is_file() for x in ("semantic.json","thought.json","language.json","language_timing.json")):
                raise SystemExit("missing primary CPU outputs; use the full default command")
            continue
        for name in CPU:
            logs.append(stage(name,target))
    for target in targets:
        logs.append(stage("coexec",target))
    env=dict(os.environ,R3_RESULTS_DIR=str(original),PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable,"-B",str(ROOT/"analyze.py"),*(["--single"] if args.once else [])],
                   cwd=ROOT,env=env,check=True)
    (original/"run_log.json").write_text(json.dumps(logs,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
