"""Start a named, serialized job or verify its remote archive locally."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from session import ROOT, LOG, SESSION, call, now

REMOTE = "/content/r8b/"
OPS = ROOT / "ops"
NAMES = ("bridge17","fit","blind","bridge4")


def checked(args):
    code, output = call(args, args[0])
    if code or "Traceback (most recent call last)" in output or "[colab] Error:" in output:
        raise RuntimeError(f"Operation failed: {args}")
    return output


def upload(path, dest):
    checked(["upload","-s",SESSION,str(path),REMOTE+dest])


def execute(code, name):
    f = ROOT / "transfer" / (name + ".py")
    f.parent.mkdir(exist_ok=True)
    f.write_text(code, encoding="utf-8")
    return checked(["exec","-s",SESSION,"--timeout","150","-f",str(f)])


def start(name):
    # The small job spec and launcher are sent inline. Input archives contain data only from allowlists.
    spec = (OPS/(name+".json")).read_text(encoding="utf-8")
    worker = (OPS/"remote_job.py").read_text(encoding="utf-8")
    code = f"""
import subprocess,sys,os
from pathlib import Path
r=Path({REMOTE!r})
n={name!r}
assert not (r/(n+'.state.json')).exists(), 'completed job already present'
(r/'remote_job.py').write_text({worker!r})
(r/(n+'.job.json')).write_text({spec!r})
with (r/(n+'.log')).open('w') as f:
    p=subprocess.Popen(['flock','-x',str(r/'gpu.lock'),sys.executable,'-u',str(r/'remote_job.py'),n],
        stdout=f,stderr=subprocess.STDOUT,cwd=r,start_new_session=True)
print('Launched',n,p.pid)
"""
    execute(code, "launch_"+name)


def collect(name):
    base = ROOT / "transfer"
    base.mkdir(exist_ok=True)
    info = LOG/(name+".state.json")
    checked(["download","-s",SESSION,REMOTE+name+".state.json",str(info)])
    state = json.loads(info.read_text())
    archive = base/(name+".zip")
    checked(["download","-s",SESSION,REMOTE+name+".zip",str(archive)])
    with archive.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest() == state["sha256"]
    dest = ROOT / ("bridge" if name.startswith("bridge") else "perception")
    with zipfile.ZipFile(archive) as z:
        files = json.loads(z.read("_remote/manifest.json"))
        assert len(files)==state["count"]
        assert set(z.namelist())==set(files)|{"_remote/manifest.json","_remote/state.json"}
        for rel, digest in files.items():
            data = z.read(rel)
            assert hashlib.sha256(data).hexdigest()==digest
            path = (dest / rel if not rel.startswith("_remote/") else LOG / name / Path(rel).name)
            assert path.resolve().is_relative_to(ROOT)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
    assert archive.stat().st_size==state["bytes"]
    proof=dict(verified_utc=now(), **state)
    (LOG/(name+".verified.json")).write_text(json.dumps(proof,indent=2), encoding="utf-8")
    print(name,"verified",len(files),"files; success =",state["success"])
    return state["success"]


if __name__=="__main__":
    cmd, name, *rest = sys.argv[1:]
    if cmd=="upload":
        upload(ROOT/name, rest[0])
    elif cmd=="start" and name in NAMES:
        start(name)
    elif cmd=="collect" and name in NAMES:
        raise SystemExit(not collect(name))
    else:
        raise ValueError((cmd,name))
