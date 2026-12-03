"""Recompute R4A co-run deadline, memory and latency tables from raw traces, without CUDA."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

MS = 1_000_000
WINDOW = 200*MS


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def audit_trial(path, r):
    path = path/r["id"]
    jobs, snaps = read(path/"jobs.json"), read(path/"snapshots.json")
    mem = np.loadtxt(path/"nvml.csv", dtype="i8", delimiter=",", skiprows=1)
    with gzip.open(path/"ticks.csv.gz", "rt", encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    n = r["ticks"]
    assert len(rows) == n and np.array_equal([int(z["tick"]) for z in rows], np.arange(1,n+1))
    ids = np.arange(1,n+1)
    ep = r["epoch_ns"]
    targets = np.array([int(z["target_start_ns"]) for z in rows])
    end = np.array([int(z["end_ns"]) for z in rows])
    deadlines = ep+ids*MS
    assert np.array_equal(targets,deadlines-MS)
    assert np.array_equal([int(z["deadline_ns"]) for z in rows],deadlines)
    assert np.all(np.diff(end)>=0)
    assert r["metrics"]["all"]["missed"]==sum(end>deadlines)
    burst = (ids%500>=198)&(ids%500<=202)
    assert np.array_equal([int(z["burst"]) for z in rows],burst)
    assert r["min_free_mib"]==mem[:,2].min()/2**20 and r["peak_used_mib"]==mem[:,1].max()/2**20
    assert np.all(mem[:,1] + mem[:,2] == mem[:,3])
    gpu = r["mode"] in ("joint","body")
    if gpu:
        sp = np.array([int(z["spikes"]) for z in rows])
        ev = np.array([float(z["gpu_event_ms"]) for z in rows])
        for k,mask in (("all",np.ones(n,bool)),("burst",burst),("nonburst",~burst)):
            if not mask.any():
                continue
            m = r["metrics"][k]
            assert abs(m["over_1ms_fraction"]-np.mean(ev[mask]>1))<1e-12
            assert np.allclose(np.percentile(ev[mask],[50,95,99]),[m["event_ms"][v] for v in ("p50","p95","p99")])
            assert np.isclose(m["observed_hz"],sp[mask].mean()*.01)
        for s in snaps:
            assert int(sp[s["tick"]-1]) == sum(s["counts"])
    valid = [j for j in jobs if j["status"]=="accepted"]
    done = [j for j in jobs if "service_ms" in j]
    assert (r["requests"],r["completed"],r["accepted"])==(len(jobs),len(done),len(valid))
    for i,j in enumerate(jobs):
        assert j["version"] == i and j["scheduled_ns"] == ep+i*WINDOW
        assert j["scheduled_ns"]<=j["created_ns"] and j["deadline_ns"]==ep+(i+1)*WINDOW
        assert j["status"] in {"accepted","expired","rollback_late","busy","end_of_run","missed_window"}
    for j in valid:
        assert j["scheduled_ns"]<=j["commit_ns"]<j["deadline_ns"]
        assert j["ready_ns"]<=j["observed_ns"]<=j["commit_ns"]<=end[j["commit_tick"]-1]
    assert r["stale_commits"] == 0
    for j in done:
        assert j["sent_ns"]<=j["start_ns"]<=j["generate_start_ns"]<=j["generate_done_ns"]<=j["ready_ns"]<=j["observed_ns"]
        assert len(j["tokens"])==2 and len(j["current"])==4 and max(abs(v) for v in j["current"])<=1.251
    for k in ("ttft_ms","tpot_ms","m4_service_ms"):
        key = k.replace("m4_","")
        if done:
            assert np.allclose([r[k][p] for p in ("p50","p95","p99")],np.percentile([j[key] for j in done],[50,95,99]))
    consumed_late=0
    if r["mode"]=="joint":
        witness = read(path/"m4_witness.json")
        assert [x["version"] for x in witness]==[j["version"] for j in valid]
        for x,j in zip(witness,valid):
            assert x["tick"]==j["commit_tick"] and x["changed"]>0 and x["err_max"]<.01
            assert np.allclose(np.array(x["cur"])-x["old"],np.repeat(j["current"],16),atol=1e-5)
            consumed_late+=int(int(rows[x["tick"]-1]["sync_ns"])>=j["deadline_ns"])
    return {"ticks":n,"requests":len(jobs),"accepted":len(valid),"burst_steps":int(burst.sum()),
            "witnesses":r["audit_count"],"witness_tick_synced_after_deadline":consumed_late}


def audit(paths):
    runs = {}
    for path in paths:
        run = read(path/"coexist.json")
        info = {r["id"]:audit_trial(path,r) for r in run["trials"]}
        assert len(info)==len(run["trials"])==len(run["plan"])
        runs[str(path)] = {"conditions":len(info),"ticks":sum(r["ticks"] for r in info.values()),
                           "requests":sum(r["requests"] for r in info.values()),
                           "accepted":sum(r["accepted"] for r in info.values()),
                           "witnesses":sum(r["witnesses"] for r in info.values()),
                           "witness_tick_synced_after_deadline":sum(r["witness_tick_synced_after_deadline"] for r in info.values())}
        if run["order"]=="crossover":
            controls=run["trials"]
            assert [(r["mode"],r["rate"],r["model"]) for r in controls] == [
                (mode,rate,m) for rate,model in ((5,"2b"),(24,"4b"),(24,"2b"),(5,"4b"))
                for mode,m in (("body",None),("joint",model))]
            for left,right in zip(controls,controls[1:]):
                assert left["epoch_ns"]+left["duration_s"]*1e9 < right["epoch_ns"]
    comparison = {}
    if len(paths)>=2:
        a,b=(read(p/"coexist.json") for p in paths[:2])
        assert a["ptx_sha256"]==b["ptx_sha256"] and a["graph_sha256"]==b["graph_sha256"]
        left,right=({r["id"]:r for r in d["trials"]} for d in (a,b))
        assert left.keys()==right.keys()
        for k,l in left.items():
            r=right[k]
            assert l["ticks"]==r["ticks"]
            row = {"min_free_mib":[l["min_free_mib"],r["min_free_mib"]],
                   "wall_miss_fraction":[z["metrics"]["all"]["wall_miss_fraction"] for z in (l,r)]}
            if l["mode"] in ("body","joint"):
                row["event_p95_ms"] = [z["metrics"]["all"]["event_ms"]["p95"] for z in (l,r)]
                row["nonburst_hz"] = [z["metrics"]["nonburst"]["observed_hz"] for z in (l,r)]
            if l["worker"]:
                assert np.allclose(l["worker"]["fixture_currents"],r["worker"]["fixture_currents"],atol=.001,rtol=.001)
                row.update(ttft_p95_ms=[z["ttft_ms"]["p95"] for z in (l,r)],
                           tpot_p95_ms=[z["tpot_ms"]["p95"] for z in (l,r)],
                           accepted=[z["accepted"] for z in (l,r)],requests=[z["requests"] for z in (l,r)])
            comparison[k]=row
    return {"runs":runs,"paired":comparison}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",type=Path,nargs="+")
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    result=audit(args.runs)
    if args.output:
        args.output.write_text(json.dumps(result,indent=1)+"\n",encoding="utf-8")
    print(json.dumps(result["runs"]))
