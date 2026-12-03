"""R3-B3: versioned 200-tick GPU body / CPU SmolLM2 loop. Run after B1/B2."""

import argparse
import ctypes as ct
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path

from runtime_r3 import RESULTS, ROOT, WEIGHT_SHA256, fixed_query, load_model, sha256

import numpy as np

from coexec_gpu import Body, DEG, DRIVE, N, PTX, RECEIVERS, predict_receivers, topology

TICK_NS, WINDOW, STEPS = 1_000_000, 200, 10000
CLOCK = time.perf_counter_ns
W_SEED = 392701


def dump(path, obj):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1)+"\n", encoding="utf8")
    temp.replace(path)


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def lm_server(link):
    try:
        import torch
        lm, _ = load_model()
        with torch.inference_mode():
            pref = torch.load(RESULTS / "semantic_bridge.pt", map_location="cpu", weights_only=True)["prefix"].float()
            width = lm.config.hidden_size
            assert pref.shape == (2,4,width) and torch.get_num_threads() == 4
            assert all(not p.requires_grad and p.device.type=="cpu" for p in lm.parameters())
            q = fixed_query(lm).reshape(1,1,width)
            W = torch.randn(width, 4, generator=torch.Generator().manual_seed(W_SEED)) / math.sqrt(width)
            eW = torch.tensor([-.75,-.25,.25,.75])

            def infer(counts):
                start = CLOCK()
                alpha = (torch.log1p(torch.tensor(counts,dtype=torch.float32) * (1000/(N//4))) /
                         math.log(301)).clamp(0,1)[:,None]
                slots = pref[0] + alpha*(pref[1]-pref[0])
                x = torch.cat((slots.unsqueeze(0),q),dim=1)
                ctx = lm.model(inputs_embeds=x, use_cache=True)
                logits = lm.lm_head(ctx.last_hidden_state[:,-1,:])
                tok1 = logits.argmax(-1,keepdim=True)
                first = CLOCK()
                ctx = lm.model(input_ids=tok1, past_key_values=ctx.past_key_values, use_cache=True)
                tok2 = lm.lm_head(ctx.last_hidden_state[:,-1,:]).argmax(-1,keepdim=True)
                second = CLOCK()
                ctx = lm.model(input_ids=tok2, past_key_values=ctx.past_key_values, use_cache=True)
                h = ctx.last_hidden_state[:,-1,:]
                logp = torch.log_softmax(lm.lm_head(h),dim=-1)
                ent = -(logp.exp()*logp).sum() / math.log(logp.shape[-1])
                cur = 1.25*torch.tanh((h / h.square().mean().sqrt()) @ W + (ent-.5)*eW)
                ready = CLOCK()
                return dict(worker_start_ns=start, first_ns=first, second_ns=second, ready_ns=ready,
                            ttft_ms=(first-start)/1e6,tpot_ms=(second-first)/1e6,service_ms=(ready-start)/1e6,
                            prefix_sha=digest(x.numpy()),h_sha=digest(h.numpy()),entropy=float(ent),
                            tokens=[int(tok1.item()),int(tok2.item())],kv_slots=int(ctx.past_key_values.get_seq_length()),
                            current=cur.reshape(-1).tolist())

            a, b = [43,78,204,511], [511,204,78,43]
            fields = ("prefix_sha","h_sha","entropy","tokens","kv_slots","current")
            fixture = [{k:v for k,v in infer(c).items() if k in fields} for c in (a,b,a)]
            assert fixture[0] == fixture[2] and fixture[0]["kv_slots"] == 7
            assert all(fixture[0][k] != fixture[1][k] for k in ("prefix_sha","h_sha","current"))
            link.send(("ready",dict(torch=torch.__version__,threads=torch.get_num_threads(),
                fixture_counts=[a,b,a],fixture=fixture,weight_hash=WEIGHT_SHA256)))
            while True:
                job = link.recv()
                if job is None:
                    break
                v, counts = job
                link.send(("result",v,infer(counts)))
    except BaseException:
        link.send(("error",traceback.format_exc()))
    finally:
        link.close()


class Worker:
    def __init__(self):
        ctx = mp.get_context("spawn")
        self.link, other = ctx.Pipe()
        self.proc = ctx.Process(target=lm_server,args=(other,))
        self.proc.start()
        other.close()
        msg = self.link.recv()
        if msg[0] != "ready":
            self.close()
            raise RuntimeError(str(msg))
        self.info = msg[1]

    def result(self):
        msg = self.link.recv()
        if msg[0] != "result":
            raise RuntimeError(str(msg))
        return msg[1], msg[2]

    def close(self):
        if self.proc.is_alive():
            try:
                self.link.send(None)
            except (EOFError,BrokenPipeError,OSError):
                pass
        self.proc.join(120)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join()
        self.link.close()


class NvInfo(ct.Structure):
    _fields_ = [(s,ct.c_ulonglong) for s in ("total","free","used")]


class WorkingSet:
    def __init__(self, pid):
        self.pid = pid
        if os.name=="nt":
            self.dll = ct.WinDLL("kernel32",use_last_error=True)
            class Mem(ct.Structure):
                _fields_ = [("cb",ct.c_uint32),("faults",ct.c_uint32)] + [
                    (k,ct.c_size_t) for k in ("peak","rss","peak_p","p","peak_np","np","page","peak_page")]
            self.mem = Mem()
            self.mem.cb = ct.sizeof(self.mem)
            self.dll.OpenProcess.argtypes = [ct.c_uint32,ct.c_int,ct.c_uint32]
            self.dll.OpenProcess.restype = ct.c_void_p
            self.dll.K32GetProcessMemoryInfo.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_uint32]
            self.dll.CloseHandle.argtypes = [ct.c_void_p]
            self.handle = self.dll.OpenProcess(0x410,0,pid)
            if not self.handle:
                raise ct.WinError(ct.get_last_error())

    def read(self):
        if os.name=="nt":
            if not self.dll.K32GetProcessMemoryInfo(self.handle,ct.byref(self.mem),self.mem.cb):
                raise ct.WinError(ct.get_last_error())
            return self.mem.rss
        return int(Path(f"/proc/{self.pid}/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")

    def close(self):
        if os.name=="nt":
            self.dll.CloseHandle(self.handle)


class Monitor:
    """Process working-set sum and device-wide NVML readings on one monotonic clock."""
    def __init__(self, pid):
        lib = ct.WinDLL("nvml.dll") if os.name=="nt" else ct.CDLL("libnvidia-ml.so.1")
        self.lib, self.dev = lib, ct.c_void_p()
        for k, args in (("nvmlInit_v2",[]),("nvmlDeviceGetHandleByIndex_v2",[ct.c_uint,ct.c_void_p]),
                        ("nvmlDeviceGetMemoryInfo",[ct.c_void_p,ct.c_void_p]),("nvmlShutdown",[])):
            getattr(lib,k).argtypes = args
        if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(self.dev)):
            raise RuntimeError("device-wide NVML counters unavailable")
        self.procs = [WorkingSet(os.getpid())] + ([WorkingSet(pid)] if pid else [])
        self.rows, self.stop, self.error = [], threading.Event(), None
        self.thread = threading.Thread(target=self.loop,daemon=True)

    def sample(self):
        m = NvInfo()
        if self.lib.nvmlDeviceGetMemoryInfo(self.dev,ct.byref(m)):
            raise RuntimeError("nvmlDeviceGetMemoryInfo failed")
        rss = [p.read() for p in self.procs]
        self.rows.append([CLOCK(),rss[0],rss[1] if len(rss)>1 else 0,m.used,m.total])

    def loop(self):
        try:
            while not self.stop.wait(.02):
                self.sample()
        except BaseException as exc:
            self.error = exc

    def start(self):
        self.sample()
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join()
        self.sample()
        self.lib.nvmlShutdown()
        for p in self.procs:
            p.close()
        if self.error:
            raise self.error
        return np.array(self.rows,dtype=np.int64)


def distribution(x):
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return {"n":0}
    p50,p95,p99 = map(float,np.percentile(x,[50,95,99]))
    return dict(n=len(x),p50=p50,p95=p95,p99=p99,max=float(x.max()),
                over_1ms=int((x>1).sum()),over_1ms_fraction=float((x>1).mean()))


def expire(job, status):
    if job["status"] not in ("pending","sent"):
        raise AssertionError(job)
    job["status"] = status


def is_current(v, t, now, deadline):
    return v == (t-1)//WINDOW and now <= deadline


def gate_delivery(body, v, t, deadline, currents):
    if v != (t-1)//WINDOW:
        return "stale_version", None, None
    if CLOCK()>deadline:
        return "wall_deadline", None, None
    oracle = None
    if body is not None:
        orig = body.read("current",RECEIVERS)
        pre_v, pre_u = body.read("v",RECEIVERS), body.read("u",RECEIVERS)
        update = orig+np.repeat(np.array(currents,dtype="f4"),RECEIVERS//4)
        body.write_current(update)
        oracle = (v,orig,pre_v,pre_u,update)
    commit = CLOCK()
    if commit>deadline:
        # No cell kernel runs between the single contiguous write and its rollback.
        if body is not None:
            body.write_current(orig)
        return "wall_during_commit", None, None
    return "accepted",commit,oracle


def trial(out, name, g, rate, mode, steps, bank=None):
    has_lm = mode in ("joint","cpu")
    is_gpu = mode != "cpu"
    paced = mode != "anchor"
    worker, body, monitor = None, None, None
    dest = out/name
    dest.mkdir(parents=True,exist_ok=True)
    try:
        if has_lm:
            worker = Worker()
        if is_gpu:
            body = Body(g,rate,steps)
        gate_fixture = None
        if mode=="joint":
            before = digest(body.read("current",RECEIVERS))
            cases = [(0,201,CLOCK()+1_000_000_000),(0,1,CLOCK()-1)]
            why = [gate_delivery(body,v,t,d,[23,12,-11,17])[0] for v,t,d in cases]
            after = digest(body.read("current",RECEIVERS))
            assert why==["stale_version","wall_deadline"] and before==after
            gate_fixture = dict(reasons=why,before_sha=before,after_sha=after)
        monitor = Monitor(worker.proc.pid if worker else None)
        # Start after initialization, sample steady working sets through the last deadline.
        monitor.start()
        ticks = np.arange(1,steps+1)
        burst = (ticks%500 >= 198) & (ticks%500 <= 202)
        gpu = np.zeros(steps)
        starts, ends = np.zeros(steps,"i8"), np.zeros(steps,"i8")
        kernel_starts, kernel_ends = np.zeros(steps,"i8"), np.zeros(steps,"i8")
        snaps, jobs, audits = [], [], []
        active = pending = None
        epoch = CLOCK() + (5*TICK_NS if paced else 0)

        def issue(v):
            nonlocal active
            j = jobs[v]
            j["sent_ns"] = CLOCK()
            worker.link.send((v,j["counts"]))
            j["status"] = "sent"
            active = v

        for i in range(steps):
            t = i+1
            target = epoch+i*TICK_NS
            if paced:
                pause = target-CLOCK()
                if pause>0:
                    time.sleep(pause/1e9)
            starts[i] = CLOCK()
            oracle = None
            if active is not None and worker.link.poll():
                v, r = worker.result()
                assert active == v
                active = None
                j = jobs[v]
                j.update(r,observed_tick=t,observed_ns=CLOCK())
                why,commit,oracle = gate_delivery(body,v,t,j["deadline_ns"],r["current"])
                j["gate_reason"] = why
                if why=="accepted":
                    j.update(status="accepted",commit_ns=commit,commit_tick=t)
                else:
                    expire(j,"expired_result")
            if body is not None:
                kernel_starts[i] = CLOCK()
                gpu[i] = body.tick(t)
                kernel_ends[i] = CLOCK()
            if oracle is not None:
                v, orig, pv, pu, update = oracle
                actual = np.stack((body.read("v",RECEIVERS),body.read("u",RECEIVERS)))
                # Keep independent CPU-oracle arithmetic out of host tick timings.
                audits.append((v,t,pv,pu,orig,update,actual))
            if i%WINDOW == 0:
                v = i//WINDOW
                if body is not None:
                    counts = body.read("sp").reshape(4,-1).sum(1).tolist()
                else:
                    counts = bank[v]["counts"]
                snaps.append(dict(version=v,tick=t,counts=counts))
                if has_lm:
                    if pending is not None:
                        expire(jobs[pending],"missed_overwritten")
                    jobs.append(dict(version=v, snapshot_tick=t, counts=counts,status="pending",
                                     created_ns=CLOCK(),deadline_ns=epoch+(v+1)*WINDOW*TICK_NS))
                    pending = v
            if pending is not None and active is None:
                v = pending
                pending = None
                if is_current(v,t,CLOCK(),jobs[v]["deadline_ns"]):
                    issue(v)
                else:
                    expire(jobs[v],"missed_expired")
            ends[i] = CLOCK()
        # The next logical version would start here. No feedback may be applied after tick N.
        loop_end = int(ends[-1])
        samples = monitor.finish()
        monitor = None
        if active is not None:
            v,r = worker.result()
            assert v == active
            jobs[v].update(r,observed_ns=CLOCK(),observed_tick=steps+1)
            expire(jobs[v],"expired_end")
        if pending is not None:
            expire(jobs[pending],"missed_end")
        spike = body.read("counts")[1:] if body is not None else np.array([],dtype="u4")
        incoming = body.read("incoming")[1:] if body is not None else np.array([],dtype="u4")
        masks = {"all":np.full(steps,True),"burst":burst,"nonburst":~burst}
        if body is not None:
            assert all(sum(s["counts"]) == int(spike[s["tick"]-1]) for s in snaps)
        phase_ms = (starts-epoch-(ticks-1)*TICK_NS)/1e6
        late_ms = (ends-epoch-ticks*TICK_NS)/1e6
        wall_ms = (ends-starts)/1e6
        cap_fraction = lambda x: float(np.mean(x)) if len(x) else 0.
        measures = {}
        for block, m in masks.items():
            if not m.any():
                continue
            z = {}
            if is_gpu:
                z.update(event_ms=distribution(gpu[m]),spike_count_max=int(spike[m].max()),
                         measured_hz=float(spike[m].mean()*1000/N),
                         peak_sync_fraction=float(spike[m].max()/N),
                         mean_sync_fraction=float(spike[m].mean()/N))
            if is_gpu or paced:
                z["host_service_ms"]=distribution(wall_ms[m])
            if paced:
                z.update(start_phase_ms=distribution(phase_ms[m]),finish_minus_deadline_ms=distribution(late_ms[m]),
                         deadline_misses=int((late_ms[m]>0).sum()),deadline_miss_fraction=cap_fraction(late_ms[m]>0))
            measures[block] = z
        done = [j for j in jobs if "ready_ns" in j]
        accepted = [j for j in jobs if j["status"]=="accepted"]
        discarded = [j for j in jobs if j["status"].startswith("expired")]
        missed = [j for j in jobs if j["status"].startswith("missed")]
        assert len(jobs)==len(accepted)+len(discarded)+len(missed)
        assert len(done)==len(accepted)+len(discarded)
        assert all(is_current(j["version"],j["commit_tick"],j["commit_ns"],j["deadline_ns"]) for j in accepted)
        assert all(j["kv_slots"]==7 and len(j["tokens"])==2 for j in done)
        assert all(j["created_ns"]<=j["sent_ns"]<=j["worker_start_ns"]<=j["first_ns"]<=j["second_ns"]<=
                   j["ready_ns"]<=j["observed_ns"] for j in done)
        if mode=="joint":
            assert len(accepted)==len(audits)
        audit_log = []
        for v,t,pv,pu,orig,updated,actual in audits:
            pred,zero = (predict_receivers(rate,t,pv,pu,c) for c in (updated,orig))
            err, zero_err = np.max(np.abs(actual-pred),axis=0), np.max(np.abs(actual-zero),axis=0)
            audit_log.append(dict(version=v,tick=t,oracle_error_max=float(err.max()),
                         zero_M4_error_max=float(zero_err.max()),
                         nonzero_effect_receivers=int(np.sum(zero_err>np.maximum(1e-3,10*err))),
                         original=orig.tolist(),injected=updated.tolist(),pre_v=pv.tolist(),pre_u=pu.tolist(),
                         actual_v=actual[0].tolist(),actual_u=actual[1].tolist()))
        oracle_ok = all(a["oracle_error_max"]<.01 and a["nonzero_effect_receivers"]>0 for a in audit_log)
        duration = (loop_end-epoch)/1e9
        in_service = np.zeros(steps,dtype=bool)
        if mode=="joint":
            for j in done:
                in_service |= (kernel_starts>=j["worker_start_ns"]) & (kernel_ends<=j["ready_ns"])
        tokens_during_loop = sum(int(j[k]<=loop_end) for j in done for k in ("first_ns","second_ns"))
        result = dict(id=name,mode=mode,rate_target=rate,rate_baseline_hz={5:5.3,24:24.2}[rate],
            steps=steps,paced=paced,epoch_ns=epoch,loop_end_ns=loop_end,loop_s=duration,ticks_per_wall_s=steps/duration,
            metrics=measures,requests=len(jobs),completed=len(done),accepted=len(accepted),expired=len(discarded),
            missed=len(missed),stale_commits=0,ttft_ms=distribution([j["ttft_ms"] for j in done]),
            tpot_ms=distribution([j["tpot_ms"] for j in done]),lm_service_ms=distribution([j["service_ms"] for j in done]),
            dispatched_to_completion_ms=distribution([(j["ready_ns"]-j["sent_ns"])/1e6 for j in done]),
            snapshot_to_commit_ms=distribution([(j["commit_ns"]-j["created_ns"])/1e6 for j in accepted]),
            accepted_per_wall_s=len(accepted)/duration,completed_internal_tokens=2*len(done),
            generated_tokens_before_loop_end=tokens_during_loop,generated_tokens_per_wall_s=tokens_during_loop/duration,
            cpu_completions_before_loop_end=sum(j["ready_ns"]<=loop_end for j in done),
            gpu_ticks_fully_inside_cpu_inference=int(in_service.sum()),gpu_event_ms_inside_cpu=float(gpu[in_service].sum()),
            audit_ticks=len(audit_log),audit_effective_receivers=sum(a["nonzero_effect_receivers"] for a in audit_log),
            gate_rejection_fixture=gate_fixture,oracle_all_pass=oracle_ok,
            oracle_max_abs=max((a["oracle_error_max"] for a in audit_log),default=0),
            mem_samples=len(samples),mem_max_sample_gap_ms=float(np.max(np.diff(samples[:,0]))/1e6) if len(samples)>1 else 0,
            host_sampled_peak_MiB=float((samples[:,1]+samples[:,2]).max()/2**20),
            device_sampled_peak_MiB=float(samples[:,3].max()/2**20),device_total_MiB=float(samples[:,4].max()/2**20),
            raw=f"coexec_raw/{name}/")
        if body is not None:
            result.update(device=body.name,body_bytes=body.bytes,mem_before_alloc=body.mem_before,mem_after_alloc=body.mem_after,
                          spikes_total=int(spike.sum()),spikes_sha=digest(spike),incoming_sha=digest(incoming),
                          first_16_spike_counts=spike[:16].tolist())
        if worker is not None:
            result["cpu_fixture"] = worker.info
        np.savez_compressed(dest/"ticks.npz",tick=ticks,start_ns=starts,end_ns=ends,event_ms=gpu if is_gpu else [],
                            kernel_start_ns=kernel_starts if is_gpu else [],kernel_end_ns=kernel_ends if is_gpu else [],
                            burst=burst,spikes=spike,incoming=incoming,mem_ns_hostrss_lmrss_gpuused_gputotal=samples)
        dump(dest/"snapshots.json",snaps)
        dump(dest/"jobs.json",jobs)
        dump(dest/"gpu_oracle.json",audit_log)
        dump(dest/"summary.json",result)
        if not oracle_ok:
            raise AssertionError(f"{name}: actual versus counterfactual GPU audit; see {dest}")
        print(f"{name}: {steps/duration:.1f} ticks/s, jobs {len(accepted)}/{len(jobs)}, expired {len(discarded)}, missed {len(missed)}",flush=True)
        return result,snaps
    finally:
        if monitor is not None:
            monitor.finish()
        if body is not None:
            body.close()
        if worker is not None:
            worker.close()


def run(steps=STEPS):
    if steps%WINDOW or steps<WINDOW:
        raise ValueError("require complete 200-tick windows")
    out = RESULTS/"coexec_raw"
    out.mkdir(parents=True,exist_ok=True)
    Path(os.environ["CUDA_CACHE_PATH"]).mkdir(parents=True,exist_ok=True)
    g = topology()
    data = dict(status="running",steps=steps,window_ticks=WINDOW,target_period_ns=TICK_NS,
        origin="new measurements",ptx=PTX.name,ptx_sha=sha256(PTX),graph_dst_sha=digest(g["dst"]),
        graph_seed=731,voltage_seed=543,n=N,edges=N*DEG,drive=DRIVE,m4_seed=W_SEED,
        trained_prefix_sha=sha256(RESULTS/"semantic_bridge.pt"),model_sha=WEIGHT_SHA256,
        protocol={
            "body":"Read-only R2 PTX: izh_cells; split_events both eligibility traces; split_gate rotates 1/200 from tick 200. R2 CSR graph and Izh drive seeds.",
            "schedule":"Absolute QPC target = epoch+(tick-1)ms; no skipped ticks, no spin. Windows sleep may overshoot. Deadline for tick t is epoch+t ms.",
            "windows":"Fresh snapshot after ticks 1,201,...; logically valid for current 200-tick window, also bounded by its absolute 200 ms wall deadline. One in flight + one replaceable latest pending. Late write restored before next GPU kernel.",
            "M1":"Sum actual GPU spike flags in four contiguous quarters; slot j separately interpolates the two B1 trained endpoints with clip(log1p(1000*quarter fraction)/log(301),0,1); append fixed query. Timed stress interface, not a B1 decision task.",
            "M4":"Greedy two tokens, consume the second token in a third true forward. Project RMS-normalized hidden through seeded N(0,1)/sqrt(width) and normalized full-vocabulary entropy with [-.75,-.25,.25,.75]; bound 1.25*tanh. Add to recurrent current of cells 0:64 (four disjoint groups of 16), before next actual Izh kernel, so only 0.064% get direct drive.",
            "CPU_replay":"CPU-only replays the rate-matched independent unpaced GPU-only anchor snapshots. Window submissions and gate identical to joint. No GPU context active in CPU-only.",
            "timers":"Event ms is GPU stream interval around actual kernels; host service includes gate/copies/event synchronization but excludes absolute-clock sleep. LM TTFT=M1+five slots+argmax; TPOT=tok1->tok2; service also consumes tok2, final entropy and four-channel M4. Snapshot-to-commit includes IPC, gate and device update.",
            "memory":"During timed loop: 20 ms requested monitor interval plus start and end, timestamps stored. RSS = simultaneous parent+LM working sets (may count shared pages twice); GPU = device-wide NVML used/total, includes desktop. Driver allocation and context deltas separate. No claim about unsampled or initialization peaks.",
            "burst":"Predeclared R2 198<=tick%500<=202 (100 ticks of 10,000); report spike fraction and timing both inside and outside these ticks.",
            "overlap":"Count GPU tick kernel-launch-to-event-sync intervals entirely enclosed in a CPU request worker_start..M4_ready, using same machine's cross-process perf_counter_ns.",
            "oracle":"For every accepted GPU write, save four currents, original inputs and next GPU v/u; independently integrate both delivered current and zero-M4 twin on CPU over the identical pre-state. Body write accepts only current version before wall deadline; GPU feedback commits are consumed by that tick."
        },
        python=sys.version,numpy=np.__version__,os=platform.platform(),
        clock=str(time.get_clock_info("perf_counter")),started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),trials=[])
    banks = {}
    # GPU-only anchors avoid live CPU-only comparisons depending on an active CUDA context.
    plan = [(f"anchor_{r}",r,"anchor") for r in (5,24)]
    for rep, rates, modes in [(1,(5,24),("gpu","joint","cpu")),(2,(24,5),("cpu","joint","gpu"))]:
        for rate in rates:
            for mode in modes:
                plan.append((f"r{rep}_{rate}_{mode}",rate,mode))
    data["plan"] = plan
    dump(RESULTS/"coexec.json",data)
    for name,rate,mode in plan:
        result,snaps = trial(out,name,g,rate,mode,steps,banks.get(rate))
        if mode=="anchor":
            banks[rate] = snaps
        if mode=="joint":
            result["snapshots_exact_match_anchor"] = sum(x==y for x,y in zip(snaps,banks[rate]))
        data["trials"].append(result)
        dump(RESULTS/"coexec.json",data)
        gc.collect()
    fixtures = [r["cpu_fixture"]["fixture"] for r in data["trials"] if "cpu_fixture" in r]
    assert all(f==fixtures[0] for f in fixtures)
    assert all(not is_current(*x) for x in [(0,201,0,100),(0,1,101,100)])
    data.update(status="complete",finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                policy_negatives={"stale_version_rejected":True,"late_wall_clock_rejected":True},
                repeated_cpu_fixture_digest=digest(np.frombuffer(json.dumps(fixtures[0],sort_keys=True).encode(),"u1")))
    dump(RESULTS/"coexec.json",data)
    return data


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,default=STEPS)
    run(ap.parse_args().steps)
