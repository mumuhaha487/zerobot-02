"""Monitor serialized jobs. Verify each download, then immediately stop this session."""
import json
import re
import sys
import time
from pathlib import Path
from control import ROOT, LOG, SESSION, REMOTE, call, checked, collect, execute, start, upload, now
from perception_pack import pack


def status():
    result = execute("""
import json
from pathlib import Path
r=Path('/content/r8b')
rec={p.name.split('.')[0]:json.loads(p.read_text())['success'] for p in r.glob('*.state.json')}
print('R8B_STATUS='+json.dumps(rec))
for p in sorted(r.glob('*.log')):
    if p.name!='setup.log' and p.stat().st_size:
        print(p.name,p.read_bytes()[-300:].decode(errors='replace'))
""","monitor")
    match = re.search(r"R8B_STATUS=([^\r\n]+)",result)
    if not match:
        raise RuntimeError("Monitor response missing")
    return json.loads(match[1])


def release():
    if not (LOG/"stop_ok.json").exists():
        rc, output = call(["stop","-s",SESSION],"stop")
        if rc:
            raise RuntimeError("Stop failed: "+output)
        (LOG/"stop_ok.json").write_text(json.dumps(dict(time=now(),session=SESSION)))
    for i in range(6):
        rc, state = call(["sessions"],"sessions")
        if rc==0 and SESSION not in state and ("No active sessions" in state or "Hardware:" in state):
            proofs = {n:json.loads(p.read_text()) for n in ["fit","blind","bridge17","bridge4"]
                      if (p:=LOG/(n+".verified.json")).exists()}
            ver = dict(session=SESSION, confirmed_utc=now(), absent=True, stop_rc=0,
                       command="colab sessions", response=("No active sessions found on server."
                       if "No active sessions" in state else "Named session absent."), downloads=proofs)
            (LOG/"release.json").write_text(json.dumps(ver,indent=2))
            return
        time.sleep(2)
    raise RuntimeError("Stop not yet confirmed")


def supervise():
    planned = ["bridge17","fit","blind","bridge4"]
    done = {n for n in planned if (LOG/(n+".verified.json")).exists()}
    for attempt in range(160):
        try:
            state = status()
        except Exception as e:
            print("Status retry",repr(e),flush=True)
            time.sleep(15)
            continue
        for name in planned:
            if name in done or name not in state:
                continue
            # Download retries cover transient Colab transport failures.
            for k in range(4):
                try:
                    ok = collect(name)
                    break
                except Exception:
                    if k==3: raise
                    time.sleep(3)
            done.add(name)
            if not ok:
                raise RuntimeError(name+" failed; retrieved diagnostics")
        if "fit" in done and not (LOG/"blind.started").exists() and "blind" not in state:
            pack("blind")
            upload(ROOT/"transfer/blind-input.zip","blind-input.zip")
            start("blind")
            (LOG/"blind.started").write_text(now())
            start("bridge4")
            (LOG/"bridge4.started").write_text(now())
        if len(done)==len(planned):
            release()
            return
        time.sleep(25)
    raise TimeoutError("Supervisor exceeded monitoring horizon")


if __name__=="__main__":
    if sys.argv[1:]==["release"]:
        release()
    else:
        supervise()
