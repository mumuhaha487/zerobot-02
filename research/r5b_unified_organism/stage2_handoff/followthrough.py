"""Wait for the authorized main run, then give each audit exclusive use of the GPU."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def run(primary,profile):
    primary=primary.resolve()
    folder=HERE/primary.name
    if not primary.is_relative_to((ROOT/"results/stage2_gpu").resolve()):
        raise ValueError("unexpected main run path")
    ledger=folder/"followthrough.json"
    with ledger.open("x",encoding="utf-8") as f:
        json.dump({"status":"waiting","utc":now()},f)
    info={"primary":str(primary),"profile":str(profile),"jobs":{}}
    def put(status):
        temp=ledger.with_suffix(".part")
        temp.write_text(json.dumps({**info,"status":status,"updated_utc":now()},indent=2),
                        encoding="utf-8")
        temp.replace(ledger)
    def step(name,cli,root,result):
        base=ROOT/root
        prior=set(base.glob("*/"+result))
        j=info["jobs"][name]={"began_utc":now(),"command":list(map(str,cli))}
        put("running")
        cmd=[sys.executable,"-B",*map(str,cli)]
        print(f"{now()} {name}",flush=True)
        with (folder/(name+".log")).open("x",encoding="utf-8") as log:
            proc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        j.update(ended_utc=now(),returncode=proc.returncode)
        added=set(base.glob("*/"+result))-prior
        if len(added)==1:
            artifact=added.pop()
            j["result"]=str(artifact.relative_to(ROOT))
        put("running")
        if proc.returncode or "result" not in j:
            raise RuntimeError(f"{name}: exit {proc.returncode}; see {folder/(name+'.log')}")
        return artifact
    try:
        while True:
            main=read(primary/"run.json")
            if main["status"]=="complete" and len(main["completed"])==6:
                break
            if main["status"]!="running":
                raise RuntimeError("main run did not complete: "+str(main.get("error")))
            time.sleep(10)
        short=step("supplement",["supplement/probe.py","--authorize-gpu","--primary-run",primary,
                               "--profile-5a",profile],"supplement/results/gpu","result.json")
        capture=step("capture",["stage2_diagnostic/capture.py","--authorize-gpu","--main-run",primary,
                               "--profile-5a",profile],"stage2_diagnostic/results/gpu","capture.json")
        step("gpu_replay",["stage2_replay/audit.py","--authorize-gpu","--cuda-device","0","--run",primary,
                           "--profile-5a",profile],"stage2_replay/runs","report.json")
        step("cpu_replay",["stage2_diagnostic/replay.py","--capture",capture.parent],
             "stage2_diagnostic/results/cpu_replay","replay.json")
        figs=folder/"figures"
        subprocess.run([sys.executable,"-B","stage2_handoff/figures.py","--primary",primary,
                        "--supplement",short,"--capture",capture.parent,"--out",figs],cwd=ROOT,check=True)
        info["figures"]=str(figs.relative_to(ROOT))
        put("complete")
    except BaseException as exc:
        info["error"]=str(exc); put("failed"); raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-gpu",required=True,action="store_true")
    parser.add_argument("--primary",required=True,type=Path)
    parser.add_argument("--profile-5a",required=True,type=Path)
    args=parser.parse_args()
    run(args.primary,args.profile_5a.resolve())
