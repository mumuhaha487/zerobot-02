"""Timed R4A closed loop; use python -B coexist.py --out PATH."""

import argparse
import contextlib
import csv
import ctypes as C
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import threading
import time
import traceback

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "r4_shared"
sys.dont_write_bytecode = True
sys.path[:0] = [str(SHARED), str(HERE.parent / "astra_bridge_lab" / "round3")]
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_CACHE_PATH"] = str(HERE / "cuda_cache")

import numpy as np
from coexec_gpu import Body, DEG, N, PTX, RECEIVERS, predict_receivers, topology

clock = time.perf_counter_ns
MS = 1_000_000
WINDOW = 200 * MS


def dump(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def stats(values):
    a = np.asarray(values, dtype="f8")
    if not a.size:
        return {"n": 0}
    p = np.percentile(a, [50, 95, 99])
    return {"n": len(a), **dict(zip(("p50", "p95", "p99"), p.tolist())), "max": float(a.max())}


def lm_process(pipe, model, log_path):
    try:
        from gguf_gpu_bridge import GGUFBridge
        with GGUFBridge(model, ctx=512, kv="f16", log_path=log_path) as b:
            rng = np.random.default_rng(392701)
            low, high = rng.normal(0, .02, (2, 4, b.dim)).astype("f4")
            q = rng.normal(0, .02, (1, b.dim)).astype("f4")
            w = (rng.standard_normal((b.dim, 4)) / b.dim**.5).astype("f4")
            ew = np.array([-.75, -.25, .25, .75], dtype="f4")

            def infer(counts, pop):
                start = clock()
                alpha = np.clip(np.log1p(np.asarray(counts, dtype="f4") * (4000/pop)) / np.log(301.), 0, 1)
                x = np.concatenate((low + alpha[:, None]*(high-low), q)).astype("f4")
                generated_at = clock()
                r = b.generate(embd=x, n=2, return_hidden=True)
                generated = clock()
                tokens = list(map(int, r["tokens"]))
                assert len(tokens) == 2 and len(r["tpot_ms"]) == 1, r.keys()
                h = np.asarray(r["hidden"], dtype="f4").reshape(b.dim)
                logits = np.asarray(r["logits"], dtype="f4").reshape(b.vocab_size)
                logits = logits - logits.max()
                ex = np.exp(logits)
                z = ex.sum(dtype=np.float64)
                entropy = (np.log(z) - np.sum(ex * logits, dtype=np.float64)/z)/np.log(len(ex))
                cur = 1.25*np.tanh((h / max(float(np.sqrt(np.mean(h*h))), 1e-12)) @ w + (entropy-.5)*ew)
                assert np.isfinite(cur).all()
                ready = clock()
                return dict(start_ns=start, generate_start_ns=generated_at, generate_done_ns=generated,
                            ready_ns=ready, ttft_ms=float(r["ttft_ms"])+(generated_at-start)/MS,
                            tpot_ms=float(r["tpot_ms"][0]), service_ms=(ready-start)/MS,
                            tokens=tokens, current=cur.tolist(), entropy=float(entropy),
                            prefix_sha=digest(x), hidden_sha=digest(h))

            a, z = ([43, 78, 204, 511], [511, 204, 78, 43])
            f0, f1, f2 = (infer(c, N) for c in (a, z, a))
            assert f0["prefix_sha"] == f2["prefix_sha"] != f1["prefix_sha"]
            assert f0["tokens"] == f2["tokens"] and np.allclose(f0["current"], f2["current"], atol=1e-4)
            assert not np.allclose(f0["current"], f1["current"])
            pipe.send(("ready", {"dim": b.dim, "vocab": b.vocab_size, "pid": os.getpid(),
                                 "fixture_currents": [v["current"] for v in (f0, f1, f2)]}))
            while (job := pipe.recv()) is not None:
                version, counts, pop = job
                pipe.send(("result", version, infer(counts, pop)))
    except BaseException:
        with contextlib.suppress(OSError, EOFError):
            pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


class Worker:
    def __init__(self, model, log_path):
        ctx = mp.get_context("spawn")
        self.pipe, other = ctx.Pipe()
        self.p = ctx.Process(target=lm_process, args=(other, model, log_path))
        self.p.start()
        other.close()
        try:
            self.info = self.recv("ready")[0]
        except BaseException:
            self.close()
            raise

    def recv(self, kind, timeout=180):
        if not self.pipe.poll(timeout):
            raise TimeoutError(f"{kind}: no worker response in {timeout}s")
        try:
            r = self.pipe.recv()
        except EOFError as e:
            self.p.join(2)
            raise RuntimeError(f"GPU worker exited with {self.p.exitcode}") from e
        if r[0] != kind:
            raise RuntimeError(str(r))
        return r[1:]

    def close(self):
        with contextlib.suppress(OSError, EOFError):
            if self.p.is_alive():
                self.pipe.send(None)
        self.p.join(8)
        if self.p.is_alive():
            self.p.terminate()
            self.p.join(10)
        self.pipe.close()


class NvMem(C.Structure):
    _fields_ = [(k, C.c_ulonglong) for k in ("total", "free", "used")]


class Monitor:
    def __init__(self):
        self.lib = C.WinDLL("nvml.dll")
        self.device = C.c_void_p()
        self.rows = []
        self.stop = threading.Event()
        self.error = None
        self.call("nvmlInit_v2")
        self.call("nvmlDeviceGetHandleByIndex_v2", 0, C.byref(self.device))
        uid = C.create_string_buffer(96)
        self.call("nvmlDeviceGetUUID", self.device, uid, len(uid))
        self.uuid = uid.value.decode()
        self.thread = threading.Thread(target=self.sample_loop, daemon=True)

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name}: {rc}")

    def sample(self):
        mem = NvMem()
        self.call("nvmlDeviceGetMemoryInfo", self.device, C.byref(mem))
        self.rows.append([clock(), mem.used, mem.free, mem.total])

    def start(self):
        self.sample()
        self.thread.start()

    def sample_loop(self):
        try:
            while not self.stop.wait(.01):
                self.sample()
        except BaseException as e:
            self.error = e

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join()
        self.sample()
        self.call("nvmlShutdown")
        if self.error:
            raise self.error


class CPUBody:
    """256 recurrent Izhikevich cells, 8 incoming weighted ring offsets."""

    pop = 256

    def __init__(self, rate):
        rng = np.random.default_rng(543)
        self.v = rng.uniform(-72, -42, self.pop).astype("f4")
        self.u = .2*self.v
        self.current = np.zeros_like(self.v)
        i = np.arange(self.pop)
        self.drive = ({5: 3.8046875, 24: 8.75390625}[rate] * rng.uniform(.7, 1.3, self.pop)).astype("f4")
        self.a = np.where(i % 5 == 4, .1, .02).astype("f4")
        self.d = np.where(i % 5 == 4, 2., 8.).astype("f4")
        self.pre = (i[:, None] - np.arange(1, 9)) % self.pop
        self.w = (.055*np.where(self.pre % 5 == 4, -1, 1)).astype("f4")
        self.rng = np.random.default_rng(731)
        self.sp = np.zeros(self.pop, dtype=bool)

    def tick(self, t):
        drive = self.drive + self.current
        if 198 <= t % 500 <= 202:
            drive += (self.rng.random(self.pop) < .25)*160
        for _ in range(2):
            self.v += .5*((.04*self.v+5)*self.v+140-self.u+drive)
        self.u += self.a*(.2*self.v-self.u)
        self.sp = self.v >= 30
        self.v[self.sp] = -65
        self.u[self.sp] += self.d[self.sp]
        self.current[:] = np.einsum("ij,ij->i", self.sp[self.pre], self.w)
        return 0.

    def read(self, key, size=None):
        a = getattr(self, key)
        return a[:size].copy()

    def write_current(self, x):
        self.current[:len(x)] = x


def deliver(body, gpu, job, t):
    deadline = job["deadline_ns"]
    if clock() >= deadline:
        return "expired", None
    witness = None
    if body is not None:
        old = body.read("current", RECEIVERS)
        updated = old + np.repeat(np.array(job["current"], dtype="f4"), RECEIVERS//4)
        if gpu:
            witness = (job["version"], t, old, updated, body.read("v", RECEIVERS), body.read("u", RECEIVERS))
        body.write_current(updated)
    commit = clock()
    if commit >= deadline:
        if body is not None:
            body.write_current(old)
        return "rollback_late", None
    job.update(commit_ns=commit, commit_tick=t)
    return "accepted", witness


def trial(dest, mode, model, rate, ticks, graph, bank=None):
    dest.mkdir(parents=True, exist_ok=True)
    gpu = mode in ("body", "joint")
    worker = body = monitor = None
    jobs, snaps, oracle = [], [], []
    try:
        monitor = Monitor()
        monitor.sample()
        baseline = monitor.rows.pop()
        if mode != "body":
            worker = Worker(model, dest/"llama.log")
        if gpu:
            body = Body(graph, rate, ticks)
        elif mode == "cpu":
            body = CPUBody(rate)
        n = body.pop if mode == "cpu" else N
        gpu_ms = np.zeros(ticks)
        counts = np.zeros(ticks, dtype="u4")
        starts, ends, kernels, syncs = np.zeros((4, ticks), dtype="i8")
        active = None
        next_v = 0
        monitor.start()
        epoch = clock()+5*MS
        for i in range(ticks):
            t = i+1
            target = epoch+i*MS
            delta = target-clock()
            if delta > 0:
                time.sleep(delta/1e9)
            starts[i] = clock()
            witness = None
            if active is not None and worker.pipe.poll():
                v, r = worker.recv("result")
                assert active == v
                active = None
                j = jobs[v]
                j.update(r, observed_ns=clock())
                j["status"], witness = deliver(body, gpu, j, t)
            kernels[i] = clock()
            if body is not None:
                gpu_ms[i] = body.tick(t)
            syncs[i] = clock()
            if mode == "cpu":
                counts[i] = body.sp.sum()
            if witness is not None:
                oracle.append((*witness, body.read("v", RECEIVERS), body.read("u", RECEIVERS)))
            last_due = (clock()-epoch)//WINDOW
            while next_v <= last_due:
                v = next_v
                next_v += 1
                if body is None:
                    snap = bank[min(v, len(bank)-1)]["counts"]
                else:
                    snap = body.read("sp").reshape(4,-1).sum(axis=1).astype(int).tolist()
                now = clock()
                deadline = epoch+(v+1)*WINDOW
                snaps.append(dict(version=v, tick=t, counts=snap, seen_ns=now))
                if worker is not None:
                    j = dict(version=v, snapshot_tick=t, counts=snap, scheduled_ns=deadline-WINDOW,
                             created_ns=now, deadline_ns=deadline)
                    jobs.append(j)
                    if now >= deadline:
                        j["status"] = "missed_window"
                    elif active is not None:
                        j["status"] = "busy"
                    else:
                        active = v
                        j.update(status="sent", sent_ns=clock())
                        worker.pipe.send((v, snap, n))
            ends[i] = clock()
        if active is not None:
            v, r = worker.recv("result")
            assert active == v
            jobs[v].update(r, status="end_of_run", observed_ns=clock())
        monitor.close()
        samples = np.asarray(monitor.rows, dtype="i8")
        uuid = monitor.uuid
        monitor = None
        if gpu:
            counts = body.read("counts")[1:]
            assert all(sum(s["counts"]) == counts[s["tick"]-1] for s in snaps)
        return finalize(dest, mode, model, rate, ticks, gpu, n, gpu_ms, starts, ends, kernels, syncs,
                        epoch, jobs, snaps, counts, oracle, samples, baseline, uuid, body, worker), snaps
    finally:
        if monitor is not None:
            monitor.close()
        if gpu and body is not None:
            body.close()
        if worker is not None:
            worker.close()


def finalize(dest, mode, model, rate, ticks, gpu, n, events, starts, ends, kernels, syncs,
             epoch, jobs, snaps, counts, witnesses, samples, baseline, uuid, body, worker):
    ids = np.arange(1, ticks+1)
    burst = (ids % 500 >= 198) & (ids % 500 <= 202)
    deadline = epoch+ids*MS
    all_ticks = np.ones(ticks, dtype=bool)
    complete = [j for j in jobs if "service_ms" in j]
    accepted = [j for j in jobs if j["status"]=="accepted"]
    stale = [j for j in accepted if (j["commit_ns"]-epoch)//WINDOW != j["version"]]
    inside = np.zeros(ticks, dtype=bool)
    overlaps = np.zeros(ticks, dtype=bool)
    for j in complete:
        inside |= (kernels>=j["start_ns"]) & (syncs<=j["ready_ns"])
        overlaps |= (kernels<j["ready_ns"]) & (syncs>j["start_ns"])
    audit = []
    for v,t,old,cur,pv,pu,av,au in witnesses:
        actual = np.stack((av,au))
        pred = predict_receivers(rate,t,pv,pu,cur)
        zero = predict_receivers(rate,t,pv,pu,old)
        err = np.abs(actual-pred).max(axis=0)
        delta = np.abs(actual-zero).max(axis=0)
        audit.append(dict(version=v,tick=t,err_max=float(err.max()),zero_delta_max=float(delta.max()),
                          changed=int((delta>np.maximum(.001,10*err)).sum()),old=old.tolist(),
                          cur=cur.tolist(),pre_v=pv.tolist(),pre_u=pu.tolist(),actual_v=av.tolist(),
                          actual_u=au.tolist()))
    oracle_ok = all(a["err_max"] < .01 and a["changed"] > 0 for a in audit)
    for j in accepted:
        j["consuming_tick_host_launch_ns"] = int(kernels[j["commit_tick"]-1])
    masks = {"all":all_ticks,"burst":burst,"nonburst":~burst,"inside_llm_service":inside,
             "overlaps_llm_service":overlaps,"outside_llm_service":~overlaps}
    measures = {}
    for k,m in masks.items():
        if not m.any():
            continue
        z = {"ticks":int(m.sum()),"service_ms":stats((ends[m]-starts[m])/MS),
             "finish_minus_deadline_ms":stats((ends[m]-deadline[m])/MS),
             "missed":int((ends[m]>deadline[m]).sum()),"wall_miss_fraction":float((ends[m]>deadline[m]).mean())}
        if body is not None:
            z.update(observed_hz=float(counts[m].mean()*1000/n),max_fired_fraction=float(counts[m].max()/n))
        if gpu:
            z.update(event_ms=stats(events[m]),over_1ms_fraction=float((events[m]>1).mean()))
        measures[k] = z
    with gzip.open(dest/"ticks.csv.gz","wt",newline="",encoding="ascii") as f:
        w = csv.writer(f)
        w.writerow(("tick","target_start_ns","deadline_ns","host_start_ns","launch_ns","sync_ns","end_ns",
                    "gpu_event_ms","spikes","burst","within_worker_service","overlaps_worker_service"))
        w.writerows(zip(ids,deadline-MS,deadline,starts,kernels,syncs,ends,
                        events if gpu else [""]*ticks,counts if body is not None else [""]*ticks,
                        burst.astype(int),inside.astype(int),overlaps.astype(int)))
    np.savetxt(dest/"nvml.csv",samples,fmt="%d",delimiter=",",header="qpc_ns,used_bytes,free_bytes,total_bytes",comments="")
    dump(dest/"jobs.json", jobs)
    dump(dest/"snapshots.json", snaps)
    dump(dest/"m4_witness.json", audit)
    d = dict(id=dest.name, mode=mode, model=model, rate=rate, ticks=ticks, epoch_ns=epoch,
             duration_s=float((ends[-1]-epoch)/1e9), metrics=measures, requests=len(jobs),
             completed=len(complete), accepted=len(accepted), stale_commits=len(stale),
             job_status={s:sum(j["status"]==s for j in jobs) for s in sorted({j["status"] for j in jobs})},
             ttft_ms=stats([j["ttft_ms"] for j in complete]),tpot_ms=stats([j["tpot_ms"] for j in complete]),
             m4_service_ms=stats([j["service_ms"] for j in complete]),
             scheduled_to_commit_ms=stats([(j["commit_ns"]-j["scheduled_ns"])/MS for j in accepted]),
             nvml_uuid=uuid,baseline_free_mib=baseline[2]/2**20,
             peak_used_mib=float(samples[:,1].max()/2**20),min_free_mib=float(samples[:,2].min()/2**20),
             total_mib=float(samples[0,3]/2**20),samples=len(samples),
             max_sample_gap_ms=float(np.diff(samples[:,0]).max()/MS) if len(samples)>1 else None,
             audit_count=len(audit),oracle_ok=oracle_ok,
             accepted_launch_after_deadline=sum(j["consuming_tick_host_launch_ns"]>=j["deadline_ns"] for j in accepted),
             device_name=body.name if gpu else None,
             body_allocation_bytes=body.bytes if gpu else 0,
             body_driver_mem_before=body.mem_before if gpu else None,body_driver_mem_after=body.mem_after if gpu else None,
             worker=worker.info if worker else None)
    dump(dest/"summary.json", d)
    if not oracle_ok or stale or (mode=="joint" and len(audit)!=len(accepted)):
        raise AssertionError(f"{dest}: M4 validation failed; inspect recorded witnesses")
    print(f"{dest.name}: {len(accepted)}/{len(jobs)}; wall miss {measures['all']['wall_miss_fraction']:.2%}; free {d['min_free_mib']:.0f} MiB", flush=True)
    return d


def run(out, ticks=10000, order="forward", modes=("body","joint","llm","cpu"), models=("2b","4b"), rates=(5,24), resume=False):
    if ticks < 1:
        raise ValueError("ticks must be positive")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    Path(os.environ["CUDA_CACHE_PATH"]).mkdir(exist_ok=True)
    plan = []
    reverse = order=="reverse"
    rates = list(reversed(rates)) if reverse else list(rates)
    models = list(reversed(models)) if reverse else list(models)
    banks = {}
    for rate in rates:
        if "body" in modes or ("llm" in modes and not (out/f"body_{rate}"/"snapshots.json").is_file()):
            plan.append(("body",None,rate))
        elif "llm" in modes:
            banks[rate] = json.loads((out/f"body_{rate}"/"snapshots.json").read_text(encoding="utf-8"))
    for ri,rate in enumerate(rates):
        for mi,model in enumerate(models):
            cycle = ("joint","llm","cpu") if (mi+ri+reverse)%2==0 else ("cpu","llm","joint")
            plan.extend((mode,model,rate) for mode in cycle if mode in modes)
    if order=="crossover":
        plan=[]
        for rate,model in ((5,"2b"),(24,"4b"),(24,"2b"),(5,"4b")):
            plan.extend((("body",None,rate),("joint",model,rate)))
    graph = topology() if any(m in ("body","joint") for m,_,_ in plan) else None
    d = dict(ticks=ticks,order=order,plan=plan,ptx=str(PTX),ptx_sha256=hashlib.sha256(PTX.read_bytes()).hexdigest(),
             graph_sha256=digest(graph["dst"]) if graph else None,graph_seed=731,
             graph_cells=N,graph_edges=N*DEG,receiver_cells=RECEIVERS,period_ns=MS,window_ns=WINDOW,
             worker_policy="Single in flight; absolute 200 ms windows. No skipped physical ticks. Late HtoD restored before kernel.",
             m4="RMS-normalized prediction-state hidden and full-vocab entropy of second token; 4 projected currents into 4x16 cells.",
             m1="4 per-quarter spike counts interpolate fixed seeded FP32 endpoints; append constant query. No text.",
             baseline="LLM solo replays rate-matched independent GPU-body snapshots (last snapshot repeated if run exceeds baseline).",
             cpu="256 Izhikevich cells with 8 recurrent inputs, no GPU body; 25% excitation on same burst schedule.",
             timer="QPC host, CUDA events bracketing SNN kernels. Inside-worker includes host stages, not proof of concurrent SM residency.",
             samples="NVML whole-device used/free incl. desktop, 10ms nominal polling, loaded/warmed steady loop plus last outstanding response.",
             trials=[])
    for i,(mode,model,rate) in enumerate(plan):
        name = "_".join(str(x) for x in (mode,model,rate) if x is not None)
        if order=="crossover":
            name=f"{i+1:02d}_{name}"
        if resume and (out/name/"summary.json").is_file():
            r = json.loads((out/name/"summary.json").read_text(encoding="utf-8"))
            if (r["ticks"], r["mode"], r["rate"], r["model"])!=(ticks,mode,rate,model):
                raise ValueError(f"resume condition mismatch: {name}")
            if not r.get("oracle_ok",True) or r["stale_commits"]:
                raise ValueError(f"resume condition failed previous gate: {name}")
            snaps = json.loads((out/name/"snapshots.json").read_text(encoding="utf-8"))
        else:
            r, snaps = trial(out/name,mode,model,rate,ticks,graph,banks.get(rate))
        if mode == "body":
            banks[rate] = snaps
        d["trials"].append(r)
        dump(out/"coexist.json", d)
    return d


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--ticks",type=int,default=10000)
    ap.add_argument("--order",choices=("forward","reverse","crossover"),default="forward")
    ap.add_argument("--modes",default="body,joint,llm,cpu")
    ap.add_argument("--models",default="2b,4b")
    ap.add_argument("--rates",default="5,24")
    ap.add_argument("--resume",action="store_true",help="Reuse completed conditions in this output directory")
    args=ap.parse_args()
    run(args.out,args.ticks,args.order,args.modes.split(","),args.models.split(","),[int(r) for r in args.rates.split(",")],args.resume)
