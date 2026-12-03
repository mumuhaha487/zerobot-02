"""E1: actual CPU and GPU Izhikevich/CSR benchmark. Run: python bench.py"""
import argparse
import ctypes as c
import datetime as dt
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from time import perf_counter_ns as clock
import numpy as np
from bench_cuda import Driver, DeviceNetwork, P, U


ROOT = Path(__file__).resolve().parent
DEGREE = 80


def state(n, plastic, seed):
    if n%16:
        raise ValueError("n must divide into 16 equal regions")
    rng = np.random.default_rng(seed)
    group = n//16
    f = lambda x: np.array(x,dtype=np.float32)
    i = np.arange(n)
    s = dict(v=f(rng.uniform(-72,-42,n)), u=f(rng.uniform(-15,-7,n)),
             drive=f(rng.uniform(7,13,n)), a=f(np.where(i%5==4,.1,.02)),
             d=f(np.where(i%5==4,2.,8.)), current=np.zeros(n,"f4"),
             spike=np.zeros(n,"u4"), trace=np.zeros(n if plastic else 0,"f4"),
             ptr=np.arange(0,n*DEGREE+1,DEGREE,dtype="u4"),
             dst=np.empty(n*DEGREE,"u4"), w=np.empty(n*DEGREE,"f4"),
             elig=np.zeros(n*DEGREE if plastic else 0,"f4"))
    for begin in range(0,n,2048):
        end = min(n,begin+2048)
        ids = i[begin:end]
        region = ids[:,None]//group
        target = rng.integers(0,group,(end-begin,DEGREE),dtype="u4")
        target[:,:60] += (region*group).astype("u4")
        target[:,60:72] += (((region+1)%16)*group).astype("u4")
        target[:,72:] += rng.integers(0,16,(end-begin,8),dtype="u4")*group
        weight = rng.integers(4,13,(end-begin,DEGREE)).astype("f4")/8
        weight[ids%5==4] *= -4
        span = slice(begin*DEGREE,end*DEGREE)
        s["dst"][span], s["w"][span] = target.ravel(),weight.ravel()
    return s


class Cpu:
    def __init__(self, lib, state, plastic):
        self.state = state
        self.fn = lib.step
        self.fn.argtypes = [U,U]+[P]*12+[U]
        self.fn.restype = None
        self.args = [len(state["v"]),DEGREE]+[a.ctypes.data for a in state.values()]+[int(plastic)]

    def step(self):
        self.fn(*self.args)

    def sync(self):
        pass

    def read(self,key,out):
        out[:] = self.state[key]


def smi():
    fields = ("name","driver_version","memory.total","memory.used","memory.free",
              "pstate","power.draw","clocks.sm","utilization.gpu")
    try:
        out = subprocess.check_output(["nvidia-smi","--query-gpu="+",".join(fields),
                      "--format=csv,noheader,nounits"],text=True).strip().splitlines()[0]
        return dict(zip(fields,[v.strip() for v in out.split(",")]))
    except (OSError,subprocess.SubprocessError,IndexError) as exc:
        return {"error":str(exc)}


def summarize(x):
    return {"mean":float(np.mean(x)),"p50":float(np.median(x)),
            "p95":float(np.quantile(x,.95)),"max":float(np.max(x))}


def measure(net, n, args, dr):
    spikes = np.empty(n,"u4")
    for _ in range(args.warmup):
        net.step()
    net.sync()
    counts=[]
    for _ in range(args.activity):
        net.step()
        net.read("spike",spikes)
        counts.append(int(spikes.sum()))
    lat, batches, device = [],[],[]
    for _ in range(args.repeats):
        for _ in range(args.sync_ticks):
            start = clock()
            net.step()
            net.sync()
            lat.append((clock()-start)/1e6)
        start = clock()
        if dr:
            dr.record(0)
        for _ in range(args.batch_ticks):
            net.step()
        if dr:
            dr.record(1)
            device.append(dr.event_ms()/args.batch_ticks)
        else:
            net.sync()
        batches.append((clock()-start)/(args.batch_ticks*1e6))
    return dict(activity_counts=counts,activity_hz=np.mean(counts)*1000/n,
                single_sync_wall_ms=summarize(lat),batch_wall_ms_per_tick=summarize(batches),
                batch_ticks_per_second=1000/np.mean(batches),
                fraction_sync_ticks_at_most_1ms=np.mean(np.array(lat)<=1.0),
                batch_cuda_event_ms_per_tick=summarize(device) if device else None,
                raw_sync_ms=lat,raw_batch_ms_per_tick=batches,raw_cuda_ms_per_tick=device)


def parity(lib,dr):
    out = []
    for plastic in (False,True):
        st=state(2000,plastic,901)
        host=Cpu(lib,st,plastic)
        gpu=DeviceNetwork(dr,st,DEGREE,plastic)
        diff = {k:0. for k in (("spike","v","u","current","w","elig") if plastic
                               else ("spike","v","u","current","w"))}
        mismatches = 0
        try:
            for _ in range(40 if not plastic else 8):
                host.step()
                gpu.step()
                for k in diff:
                    actual = np.empty_like(st[k])
                    gpu.read(k,actual)
                    diff[k] = max(diff[k],float(np.max(np.abs(st[k].astype("f8")-actual))))
                    if k=="spike":
                        mismatches+=int(np.sum(st[k]!=actual))
            out.append(dict(plastic=plastic,ticks=8 if plastic else 40,
                            spike_flag_mismatches=mismatches,max_abs=diff))
            if mismatches or (not plastic and any(diff.values())) or diff["v"]>1e-2:
                raise AssertionError(out)
        finally:
            gpu.close()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes",nargs="+",type=int,default=[2000,10000,50000,100000])
    p.add_argument("--backend",choices=["both","cpu","gpu"],default="both")
    p.add_argument("--warmup",type=int,default=128)
    p.add_argument("--activity",type=int,default=64)
    p.add_argument("--sync-ticks",type=int,default=48)
    p.add_argument("--batch-ticks",type=int,default=64)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--seed",type=int,default=1701)
    p.add_argument("--out",type=Path,default=ROOT/"results"/"bench.json")
    args = p.parse_args()
    result = dict(timestamp=dt.datetime.now().astimezone().isoformat(),platform=platform.platform(),
                  python=platform.python_version(),numpy=np.__version__,smi_initial=smi(),
                  configuration={k:v for k,v in vars(args).items() if k!="out"},degree=DEGREE,
                  preflight={},measurements=[])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="snn_bench_") as tmp:
        lib=None
        if args.backend!="gpu":
            path = Path(tmp)/("bench.dll" if os.name=="nt" else "bench.so")
            flags = ["-O3","-ffp-contract=off","-fno-math-errno","-shared"]
            if os.name!="nt":
                flags+=["-fPIC"]
            subprocess.run(["gcc",*flags,str(ROOT/"bench_cpu.c"),"-o",str(path),"-lm"],check=True)
            result["compiler"] = subprocess.check_output(["gcc","--version"],text=True).splitlines()[0]
            lib=c.CDLL(str(path))
        dr=None
        try:
            if args.backend!="cpu":
                dr=Driver((ROOT/"bench_cuda.ptx").read_bytes())
                result["driver_api_version"] = dr.version
            if lib and dr:
                result["preflight"]=parity(lib,dr)
            for n in args.sizes:
                for plastic in (False,True):
                    for backend in ("gpu","cpu") if args.backend=="both" else (args.backend,):
                        st=state(n,plastic,args.seed+n)
                        use_gpu = backend=="gpu"
                        before=smi() if use_gpu else None
                        net=DeviceNetwork(dr,st,DEGREE,plastic) if use_gpu else Cpu(lib,st,plastic)
                        row=dict(n=n,edges=n*DEGREE,plastic=plastic,backend=backend,
                                 array_bytes=sum(a.nbytes for a in st.values()))
                        try:
                            if use_gpu:
                                row.update(driver_memory_before=net.memory_before,
                                           driver_memory_after=net.memory_after,
                                           driver_delta_bytes=net.memory_before["free"]-net.memory_after["free"],
                                           smi_before=before,smi_allocated=smi())
                            row.update(measure(net,n,args,dr if use_gpu else None))
                            if use_gpu:
                                row["smi_after_timing"]=smi()
                        finally:
                            if use_gpu:
                                net.close()
                        result["measurements"].append(row)
                        args.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
                        print(n,plastic,backend,"p50/p95 sync:",row["single_sync_wall_ms"],
                              "batch mean:",row["batch_wall_ms_per_tick"]["mean"],flush=True)
        finally:
            if dr:
                dr.close()
            if lib and os.name=="nt":
                from _ctypes import FreeLibrary
                FreeLibrary(lib._handle)
    return result


if __name__ == "__main__":
    main()
