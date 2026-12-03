"""Replay A1: python -B a1_run.py [--out results]."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
sys.dont_write_bytecode = True

import numpy as np
from a1_device import Driver, Network, burst, graph

HERE = Path(__file__).resolve().parent
STEPS = 10000
N, DEGREE = 100000, 80


def stats(x, mask):
    x = x[mask]
    if not len(x):
        return {"n":0}
    p = np.percentile(x,[50,95,99]).tolist()
    return dict(n=len(x),p50_ms=p[0],p95_ms=p[1],p99_ms=p[2],max_ms=float(max(x)),
                over_1ms=int(np.sum(x>1)),over_1ms_rate=float(np.mean(x>1)))


def smi():
    fields = "name,driver_version,memory.total,memory.free,clocks.current.sm,temperature.gpu,pstate"
    result = subprocess.run(["nvidia-smi","--query-gpu="+fields,"--format=csv,noheader,nounits"],
                            capture_output=True,text=True,check=False)
    return dict(zip(fields.split(","),map(str.strip,result.stdout.strip().split(","))))


def measure(dr,g,mode,rate,out,drive=None):
    workload = "paced" if drive is None else "izh"
    warm = Network(dr,g,mode,rate,260,drive=drive)
    for t in range(1,261):
        warm.step(t)
    dr.call("cuCtxSynchronize")
    warm.close()
    before = smi()
    net = Network(dr,g,mode,rate,STEPS,drive=drive)
    after = smi()
    gpu, wall = np.empty(STEPS), np.empty(STEPS)
    loop_start = time.perf_counter()
    for idx in range(STEPS):
        start = time.perf_counter_ns()
        dr.call("cuEventRecord",dr.start,None)
        net.step(idx+1)
        dr.call("cuEventRecord",dr.end,None)
        gpu[idx] = dr.event_time()
        wall[idx] = (time.perf_counter_ns()-start)*1e-6
    loop_sec = time.perf_counter()-loop_start
    fires, post = net.read("counts")[1:], net.read("incoming")[1:]
    pre = DEGREE*fires
    w = net.read("w")
    ticks = np.arange(1,STEPS+1)
    bursts = np.array([burst(t) for t in ticks])
    boundaries = ticks%200==0
    masks = dict(all=ticks>0,normal=~bursts,burst=bursts,boundary=boundaries,
                 normal_nonboundary=(~bursts)&(~boundaries),normal_boundary=(~bursts)&boundaries,
                 burst_nonboundary=bursts&(~boundaries),burst_boundary=bursts&boundaries)
    gated = np.where(boundaries,net.edges,0) if not mode.endswith("shard") else (ticks>=200)*(net.edges//200)
    fname = f"a1_{rate}_{mode}"+("_izh" if drive is not None else "")+".npz"
    np.savez_compressed(out/fname,tick=ticks,burst=bursts,boundary=boundaries,
                        gpu_ms=gpu,wall_ms=wall,spikes=fires,pre_edges=pre,post_edges=post,
                        gated_edges=gated,w_sample=w[::4000])
    ebytes = net.array_bytes
    mem = dict(allocated_bytes=ebytes,allocated_MiB=ebytes/2**20,
               driver_delta_MiB=(net.mem_before["free"]-net.mem_after["free"])/2**20,
               driver_before=net.mem_before,driver_after=net.mem_after,
               smi_before_alloc=before,smi_after_alloc=after,smi_after_run=smi())
    net.close()
    result = dict(mode=mode,workload=workload,drive=drive,raw=fname,rate=rate,ticks=STEPS,burst_ticks=int(bursts.sum()),
        mean_normal_hz=float(fires[~bursts].mean()*1000/N),
        burst_fraction_per_tick=float(fires[bursts].mean()/N),mem=mem,loop_wall_s=loop_sec,
        event={k:stats(gpu,m) for k,m in masks.items()},wall={k:stats(wall,m) for k,m in masks.items()},
        total_spikes=int(fires.sum()),pre_visits=int(pre.sum()),post_candidates=int(post.sum()),
        total_gate_edges=int(gated.sum()),spike_count_sha256=hashlib.sha256(fires.tobytes()).hexdigest(),
        incoming_count_sha256=hashlib.sha256(post.tobytes()).hexdigest(),
        weights_min_max=[float(w.min()),float(w.max())],weight_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
        mean_normal_candidate_visits=float((pre[~bursts]+post[~bursts]).mean()),
        mean_burst_candidate_visits=float((pre[bursts]+post[bursts]).mean()),
        # FP32 weights read+write, dst and scale read; lazy e+timestamp / dense e read.
        gate_logical_GB_per_sim_s=float(gated.mean()*(36 if mode.startswith("split") else 24 if mode!="dense" else 20)/1e6),
        dense_eligibility_only_GB_per_sim_s=64. if mode=="dense" else 0.)
    print(rate,mode,result["event"]["all"],"wall",result["wall"]["all"],flush=True)
    return result


def calibrate(dr):
    g = graph(2000,80,1871)
    trials = []
    for target in (5,24):
        lo,hi = 2.,16.
        for _ in range(9):
            base = (lo+hi)/2
            net = Network(dr,g,"split_shard",target,2000,drive=base)
            for t in range(1,2001):
                net.step(t)
            spikes = net.read("counts")
            mask = np.array([(t>500 and not burst(t)) for t in range(2001)])
            actual = float(spikes[mask].mean()/2)
            net.close()
            trials.append(dict(target=target,base=base,normal_hz=actual))
            if actual>target:
                hi=base
            else:
                lo=base
    return trials


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=HERE/"results")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    dr = Driver()
    try:
        g = graph(N,DEGREE)
        data = dict(status="running",device=dr.name,driver_api=dr.version,
            python=sys.version.split()[0],numpy=np.__version__,platform=platform.platform(),
            started=datetime.now().astimezone().isoformat(),n=N,edges=N*DEGREE,degree=DEGREE,
            steps_per_condition=STEPS,topology_seed=731,workload_hash_seed=73129,
            dst_sha256=hashlib.sha256(g["dst"].tobytes()).hexdigest(),
            ptx_sha256=hashlib.sha256((HERE/"a1_kernels.ptx").read_bytes()).hexdigest(),
            conditions=[])
        def save():
            tmp = out/"a1.partial.json"
            tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
            tmp.replace(out/"a1.json")
        save()
        for rate,mode in [(5,"batch"),(24,"shard"),(5,"dense"),(24,"batch"),(5,"shard"),(24,"dense"),
                          (5,"split_batch"),(24,"split_shard"),(5,"split_shard"),(24,"split_batch")]:
            data["conditions"].append(measure(dr,g,mode,rate,out))
            save()
        for rate in (5,24):
            group = [c for c in data["conditions"] if c["rate"]==rate]
            for key in ("spike_count_sha256","incoming_count_sha256"):
                assert len({c[key] for c in group}) == 1, (rate,key)
        data["izh_calibration"] = calibrate(dr)
        for rate in (5,24):
            trials = [x for x in data["izh_calibration"] if x["target"]==rate]
            base = min(trials,key=lambda x:abs(x["normal_hz"]-rate))["base"]
            data["conditions"].append(measure(dr,g,"split_shard",rate,out,drive=base))
            save()
        from a1_validate import validate
        data["numerics"] = validate(dr,out)
        from a1_artifacts import produce
        produce(data,out)
        data["status"] = "complete"
        data["ended"] = datetime.now().astimezone().isoformat()
        save()
    finally:
        dr.close()


if __name__=="__main__":
    main()
