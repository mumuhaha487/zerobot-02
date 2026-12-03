"""Offline verification of original inputs, actual transfers, and release chronology."""
import gzip
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT.parent
REC = ROOT/"receipts"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify():
    release = read(REC/"release.json")
    stop = read(REC/"stop_ok.json")
    session = stop["session"]
    assert session and session==release["session"] and release["stop_rc"]==0 and release["absent"]
    ops = sorted([read(f) for f in REC.glob("*+00-00_*.json")], key=lambda x:x["start"])
    assert all(r["args"]==["sessions"] or r["args"][1:3]==["-s",session] for r in ops)
    new = [r for r in ops if r["args"]==["new","-s",session,"--gpu","T4"] and r["rc"]==0]
    stops = [r for r in ops if r["args"]==["stop","-s",session] and r["rc"]==0]
    assert len(new)==len(stops)==1
    assert any(r["start"]>=stops[0]["end"] and r["args"]==["sessions"] and r["rc"]==0
               and session not in r["output"] and (r["output"]==release["response"] or
               ("No active sessions" in r["output"] and release["response"]=="No active sessions found on server.") or
               ("Hardware:" in r["output"] and release["response"]=="Named session absent.")) for r in ops)
    transfers = {}
    for name in ("bridge17","fit","blind","bridge4"):
        proof = read(REC/(name+".verified.json"))
        assert proof==release["downloads"][name] and proof["success"] and proof["verified_utc"]<=stops[0]["start"]
        archive = ROOT/"transfer"/(name+".zip")
        assert proof["sha256"]==sha(archive) and archive.stat().st_size==proof["bytes"]
        with zipfile.ZipFile(archive) as z:
            manifest = json.loads(z.read("_remote/manifest.json"))
            assert len(manifest)==proof["count"] and len(manifest)+2==len(z.namelist())
            for fn, digest in manifest.items():
                assert hashlib.sha256(z.read(fn)).hexdigest()==digest
                location=(REC/name/Path(fn).name if fn.startswith("_remote/") else
                          ROOT/("bridge" if name.startswith("bridge") else "perception")/fn)
                assert sha(location)==digest, location
        transfers[name] = {"files":len(manifest),"bytes":proof["bytes"],"sha256":proof["sha256"]}
    p=ROOT/"perception"
    with zipfile.ZipFile(ROOT/"transfer/fit-input.zip") as z:
        assert set(z.namelist())=={"runtime.py","train.py","train_lock.json","fit_input/train.jsonl",
                                   "fit_input/senses.json","fit_input/split.json"}
        rows=[json.loads(l) for l in z.read("fit_input/train.jsonl").splitlines()]
        assert len(rows)==480 and all(set(r)=={"text","y"} for r in rows)
    train_finish=read(REC/"fit.state.json")["finished"]
    blind_upload=[r for r in ops if r["args"][0]=="upload" and r["args"][-1].endswith("blind-input.zip")]
    assert len(blind_upload)==1 and datetime.fromisoformat(blind_upload[0]["start"]).timestamp()>train_finish
    orig=RESEARCH/"r5b_unified_organism"/"world_locked"/"audit.py"
    audit=subprocess.check_output([sys.executable,"-B",str(orig)],text=True).strip()
    counts={}
    for sub in ("results17","results4"):
        folder=ROOT/"bridge"/sub
        weights=list((folder/"weights").glob("*.pt"))
        assert len(weights)==36
        lock=read(folder/"model_lock.json")
        plock=read(folder/"predictions_lock.json")
        assert plock["model_lock_sha256"]==sha(folder/"model_lock.json")
        for record in (lock,plock):
            for f,h in record["sha256"].items():
                assert sha(folder/f)==h
        n=sum(len(read(f)) for f in (folder/"predictions").glob("*.json"))
        assert n==10368 and read(folder/"neutral.json")["n"]==669
        counts[sub]=dict(n=n,weights=len(weights))
    o = ROOT/"organism"/"results"
    body_runs=read(o/"results.json")["replay"]
    actions=0
    wakes=0
    for arm,record in body_runs.items():
        loc = o/("matched_off/dual" if arm=="4b_matched_off_dual" else "lora/"+arm.removeprefix("4b_lora_"))
        for fn,h in record["files_sha256"].items():
            assert sha(loc/fn)==h,fn
        with gzip.open(loc/"trials.jsonl.gz","rb") as stream:
            n=sum(1 for row in stream if json.loads(row))
        assert n==record["sampled_actions"] and record["max_abs_error"]==0.0
        assert record["double_run_exact_blocks"]==24 and record["checkpoints"]==48
        actions+=n
        wakes+=record["checkpoints"]
    assert len(body_runs)==4 and wakes==192
    scores=read(p/"scored/scores.json")
    assert sha(p/"scored/trials.jsonl")==scores["trials_sha256"]
    report=ROOT/"REPORT_R8B_COLAB_CRACK.md"
    body=report.read_text(encoding="utf-8")
    links=re.findall(r"\[[^\]]*\]\(([^ )]+)\)",body)
    assert len(links)>=12
    for rel in links:
        assert (ROOT/rel).exists(),rel
        if rel.endswith(".svg"):
            assert ElementTree.parse(ROOT/rel).getroot().tag.endswith("svg")
    completed=max(v["verified_utc"] for v in release["downloads"].values())
    delay=(datetime.fromisoformat(stops[0]["start"])-datetime.fromisoformat(completed)).total_seconds()
    result=dict(session=session,gpu="T4",creation_started=new[0]["start"],
                stop_started=stops[0]["start"],released=release["confirmed_utc"],
                seconds_from_last_verified_to_stop_command=delay,transfers=transfers,
                bridge=counts,body_sampled_actions=actions,cold_checkpoints=wakes,
                read_only_world_audit=audit,n_report_links=len(links))
    (REC/"offline_verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    verify()
