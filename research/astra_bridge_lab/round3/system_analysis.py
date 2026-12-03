"""Audit raw R3-B3 traces and pool samples across repetitions without running a device."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from coexec_gpu import RECEIVERS, predict_receivers


def check(ok, what):
    if not ok:
        raise ValueError("B3 raw audit: " + what)


def same(a, b, what):
    if isinstance(a, (dict, list, tuple, str)) or isinstance(b, (dict, list, tuple, str)):
        check(a == b, what)
    else:
        check(np.isclose(a, b, atol=1e-9, rtol=1e-9), what)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def dist(a):
    a = np.asarray(a, dtype=float)
    if not a.size:
        return {"n":0}
    check(np.isfinite(a).all(), "nonfinite timing")
    p = np.percentile(a, [50, 95, 99]).tolist()
    return dict(n=int(a.size), p50=p[0], p95=p[1], p99=p[2], max=float(a.max()),
                over_1ms=int((a > 1).sum()), over_1ms_fraction=float((a > 1).mean()))


def checkdict(a, b, context):
    for k, v in a.items():
        if k not in b:
            continue
        if isinstance(v, dict):
            checkdict(v, b[k], context + "." + k)
        else:
            same(v, b[k], context + "." + k)


def periods(r, period_ns, n):
    tick = r["tick"]
    burst = (tick % 500 >= 198) & (tick % 500 <= 202)
    check(np.array_equal(burst, r["burst"]), "burst schedule")
    out = {}
    for label, m in (("all", np.full(len(tick), True)), ("burst", burst), ("nonburst", ~burst)):
        if not m.any():
            continue
        start, end = r["start_ns"][m], r["end_ns"][m]
        stats = dict(n=int(m.sum()), host_service_ms=dist((end-start)/1e6))
        if len(r["event_ms"]):
            spikes = r["spikes"][m]
            stats.update(event_ms=dist(r["event_ms"][m]),spike_count_max=int(spikes.max()),
                         measured_hz=float(spikes.mean()*1000/n), mean_sync_fraction=float(spikes.mean()/n),
                         peak_sync_fraction=float(spikes.max()/n))
        if "epoch_row" in r:
            phase = start-r["epoch_row"][m]-(tick[m]-1)*period_ns
            late = end-r["epoch_row"][m]-tick[m]*period_ns
            stats.update(start_phase_ms=dist(phase/1e6), finish_minus_deadline_ms=dist(late/1e6),
                         deadline_misses=int((late>0).sum()), deadline_miss_fraction=float((late>0).mean()))
        out[label] = stats
    return out


def lm_metrics(jobs):
    done = [j for j in jobs if "ready_ns" in j]
    accepted = [j for j in jobs if j["status"] == "accepted"]
    codes = Counter(j["status"] for j in jobs)
    expired = sum(n for k,n in codes.items() if k.startswith("expired"))
    missed = sum(n for k,n in codes.items() if k.startswith("missed"))
    return dict(requests=len(jobs), completed=len(done), accepted=len(accepted), expired=expired,
                missed=missed, status_counts=dict(codes), stale_commits=0,
                ttft_ms=dist([(j["first_ns"]-j["worker_start_ns"])/1e6 for j in done]),
                tpot_ms=dist([(j["second_ns"]-j["first_ns"])/1e6 for j in done]),
                lm_service_ms=dist([(j["ready_ns"]-j["worker_start_ns"])/1e6 for j in done]),
                dispatched_to_completion_ms=dist([(j["ready_ns"]-j["sent_ns"])/1e6 for j in done]),
                snapshot_to_commit_ms=dist([(j["commit_ns"]-j["created_ns"])/1e6 for j in accepted]),
                completed_internal_tokens=2*len(done))


def mem_metrics(arrs):
    a = np.vstack(arrs)
    return dict(mem_samples=len(a),
                mem_max_sample_gap_ms=max(float(np.diff(s[:,0]).max()/1e6) for s in arrs),
                host_sampled_peak_MiB=float((a[:,1]+a[:,2]).max()/2**20),
                host_parent_sampled_peak_MiB=float(a[:,1].max()/2**20),
                lm_child_sampled_peak_MiB=float(a[:,2].max()/2**20),
                device_sampled_peak_MiB=float(a[:,3].max()/2**20),
                device_total_MiB=float(a[:,4].max()/2**20))


def audit_trial(directory, doc, row, anchors, cpu_equivalence):
    name, mode, rate = row["id"], row["mode"], row["rate_target"]
    root = directory / "coexec_raw" / name
    saved = read(root / "summary.json")
    check(all(row.get(k) == v for k,v in saved.items()), name + " raw summary")
    with np.load(root / "ticks.npz", allow_pickle=False) as arrays:
        r = {k:arrays[k] for k in arrays.files}
    ticks = r["tick"]
    n, steps, win, ns = (doc[k] for k in ("n","steps","window_ticks","target_period_ns"))
    check(np.array_equal(ticks, np.arange(1,steps+1)), name + " tick sequence")
    start, end = r["start_ns"], r["end_ns"]
    check(np.all(start<=end) and np.all(end[:-1]<=start[1:]), name + " tick service chronology")
    duration = (int(end[-1])-row["epoch_ns"])/1e9
    same(duration,row["loop_s"],name + " duration")
    same(steps/duration,row["ticks_per_wall_s"],name + " tick throughput")
    gpu, cpu = mode != "cpu", mode in ("cpu", "joint")
    if row["paced"]:
        r["epoch_row"] = np.full(steps,row["epoch_ns"],dtype="i8")
    if gpu:
        ks, ke = r["kernel_start_ns"], r["kernel_end_ns"]
        check(np.all(start<=ks) and np.all(ks<=ke) and np.all(ke<=end), name + " kernel chronology")
        check(len(r["event_ms"]) == len(r["incoming"]) == len(r["spikes"]) == steps, name + " GPU quotas")
        check(np.all(r["event_ms"]>=0) and np.all(r["spikes"]<=n),name + " GPU ranges")
        same(digest(r["spikes"]),row["spikes_sha"],name + " spike digest")
        same(digest(r["incoming"]),row["incoming_sha"],name + " incoming digest")
        same(int(r["spikes"].sum()),row["spikes_total"],name + " spike total")
    else:
        check(all(len(r[k]) == 0 for k in ("event_ms","kernel_start_ns","kernel_end_ns","spikes","incoming")),
              name + " CPU-only trace")
    pp = periods(r,ns,n)
    checkdict(pp,row["metrics"],name + " tick metrics")
    sample = r["mem_ns_hostrss_lmrss_gpuused_gputotal"]
    check(sample.ndim == 2 and sample.shape[1] == 5 and len(sample)>=2,name+" memory trace")
    check(np.all(np.diff(sample[:,0])>=0) and np.all(sample[:,1:]>=0) and np.all(sample[:,3]<=sample[:,4]),
          name+" memory sample ranges")
    check(sample[0,0]<=start[0] and end[-1]<=sample[-1,0],name+" timed memory coverage")
    check(np.all(sample[:,2]>0) if cpu else np.all(sample[:,2]==0),name+" child RSS")
    checkdict(mem_metrics([sample]),row,name+" memory peaks")

    snaps, jobs, audit = [read(root / f) for f in ("snapshots.json","jobs.json","gpu_oracle.json")]
    check(len(snaps)==steps//win and len(jobs)==(len(snaps) if cpu else 0),name+" request quota")
    if mode == "anchor":
        anchors[rate] = snaps
    if mode == "cpu":
        check(snaps==anchors[rate],name+" standalone CPU anchor input")
    if mode=="joint":
        same(sum(a==b for a,b in zip(snaps,anchors[rate])),row["snapshots_exact_match_anchor"],name+" snapshot matches")
    for v,s in enumerate(snaps):
        t = v*win+1
        check(s["version"]==v and s["tick"]==t and len(s["counts"])==4 and
              all(0<=k<=n//4 for k in s["counts"]),name+" snapshot")
        if gpu:
            same(sum(s["counts"]),r["spikes"][t-1],name+" snapshot spike total")
    accepted, overlapping = {}, np.zeros(steps,bool)
    fields = ("prefix_sha","h_sha","entropy","tokens","kv_slots","current")
    if cpu:
        fixture = row["cpu_fixture"]
        check(fixture["threads"]==4 and fixture["weight_hash"]==doc["model_sha"],name+" frozen CPU fixture")
        counts = fixture["fixture_counts"]
        f = fixture["fixture"]
        check(len(counts)==len(f)==3 and counts[0]==counts[2] and f[0]==f[2],name+" repeated CPU fixture")
        check(all(f[0][key]!=f[1][key] for key in ("current","h_sha","prefix_sha")),name+" changed CPU fixture")
        for c,x in zip(counts,f):
            old = cpu_equivalence.setdefault(tuple(c),{k:x[k] for k in fields})
            check(old=={k:x[k] for k in fields},name+" CPU fixture equality")
    tokens_before_end = completed_before_end = sent_after_deadline = 0
    launch_after_deadline = finish_after_deadline = 0
    last_observed = 0
    for v,j in enumerate(jobs):
        t, deadline = v*win+1, row["epoch_ns"]+(v+1)*win*ns
        check(v==j["version"] and j["snapshot_tick"]==t and j["counts"]==snaps[v]["counts"] and
              j["deadline_ns"]==deadline and start[t-1]<=j["created_ns"]<=end[t-1],name+" versioned ticket")
        status = j["status"]
        check(status in ("accepted","expired_result","expired_end","missed_expired","missed_overwritten","missed_end"),
              name+" terminal status")
        if status.startswith("missed"):
            check(all(k not in j for k in ("sent_ns","ready_ns","commit_ns","commit_tick")),name+" unsent ticket")
            continue
        timeline=[j[k] for k in ("created_ns","sent_ns","worker_start_ns","first_ns","second_ns","ready_ns","observed_ns")]
        check(timeline==sorted(timeline) and last_observed<=j["sent_ns"],name+" one active request")
        sent_i=int(np.searchsorted(end,j["sent_ns"],side="left"))
        check(sent_i<steps and start[sent_i]<=j["sent_ns"] and sent_i//win==v,name+" send logical window")
        sent_after_deadline+=int(j["sent_ns"]>deadline)
        last_observed = j["observed_ns"]
        check(len(j["tokens"])==2 and all(0<=i<49152 for i in j["tokens"]) and j["kv_slots"]==7,name+" token quota")
        check(len(j["current"])==4 and np.max(np.abs(j["current"]))<=1.25 and 0<=j["entropy"]<=1,name+" M4 range")
        exact={k:j[k] for k in fields}
        check(cpu_equivalence.setdefault(tuple(j["counts"]),exact)==exact,name+" same CPU input -> same output")
        for key,a,b in (("ttft_ms","first_ns","worker_start_ns"),("tpot_ms","second_ns","first_ns"),
                        ("service_ms","ready_ns","worker_start_ns")):
            same((j[a]-j[b])/1e6,j[key],name+" ticket service clock")
        ot=j["observed_tick"]
        if ot<=steps:
            check(start[ot-1]<=j["observed_ns"]<=end[ot-1],name+" poll chronology")
        else:
            check(ot==steps+1 and status=="expired_end",name+" end-of-trial response")
        if status=="accepted":
            check(j["gate_reason"]=="accepted" and j["commit_tick"]==ot and (ot-1)//win==v and
                  j["observed_ns"]<=j["commit_ns"]<=min(deadline,end[ot-1]),name+" valid commit")
            if mode=="joint":
                check(j["commit_ns"]<=ks[ot-1],name+" write precedes consuming kernel")
                launch_after_deadline+=int(ks[ot-1]>deadline)
                finish_after_deadline+=int(ke[ot-1]>deadline)
            accepted[v]=j
        else:
            check("commit_ns" not in j and "commit_tick" not in j,name+" expired response was not applied")
            if status=="expired_result":
                why=j["gate_reason"]
                check(why in ("stale_version","wall_deadline","wall_during_commit"),name+" denial reason")
                if why=="stale_version":
                    check((ot-1)//win!=v,name+" stale version")
                else:
                    check((ot-1)//win==v and end[ot-1]>deadline,name+" actual wall expiry")
        if mode=="joint":
            overlapping |= (ks>=j["worker_start_ns"]) & (ke<=j["ready_ns"])
        tokens_before_end += sum(j[k]<=end[-1] for k in ("first_ns","second_ns"))
        completed_before_end += j["ready_ns"]<=end[-1]
    lm=lm_metrics(jobs)
    check(lm["requests"]==lm["accepted"]+lm["expired"]+lm["missed"] and
          lm["completed"]==lm["accepted"]+lm["expired"],name+" request conservation")
    extra=dict(gpu_ticks_fully_inside_cpu_inference=int(overlapping.sum()),
               gpu_event_ms_inside_cpu=float(r["event_ms"][overlapping].sum()) if gpu else 0.,
               generated_tokens_before_loop_end=int(tokens_before_end),cpu_completions_before_loop_end=int(completed_before_end),
               sent_timestamp_after_deadline=sent_after_deadline,
               accepted_consuming_launch_started_after_deadline=launch_after_deadline,
               accepted_consuming_kernel_sync_after_deadline=finish_after_deadline)
    checkdict(lm,row,name+" LM metrics")
    checkdict(extra,row,name+" overlap counts")
    receiver_effects, errors, zero_errors = [], [], []
    check(len(audit)==(len(accepted) if mode=="joint" else 0),name+" GPU oracle quota")
    versions = set()
    for a in audit:
        v,t=a["version"],a["tick"]
        check(v in accepted and v not in versions and t==accepted[v]["commit_tick"],name+" actual feedback version")
        versions.add(v)
        pv,pu,orig,updated,actual_v,actual_u = [np.asarray(a[k],dtype="f4")
            for k in ("pre_v","pre_u","original","injected","actual_v","actual_u")]
        check(all(arr.shape==(RECEIVERS,) for arr in (pv,pu,orig,updated,actual_v,actual_u)),name+" receiver quota")
        curr = np.repeat(np.array(accepted[v]["current"],dtype="f4"),RECEIVERS//4)
        check(np.array_equal(orig+curr,updated),name+" CPU currents equal actual injected GPU currents")
        got=np.stack([actual_v,actual_u])
        pred,zero = [predict_receivers(rate,t,pv,pu,c) for c in (updated,orig)]
        err=np.abs(got-pred).max(axis=0)
        zero_err=np.abs(got-zero).max(axis=0)
        effected=int(np.count_nonzero(zero_err>np.maximum(1e-3,10*err)))
        same(float(err.max()),a["oracle_error_max"],name+" GPU numerical oracle")
        same(float(zero_err.max()),a["zero_M4_error_max"],name+" no-injection counterfactual")
        same(effected,a["nonzero_effect_receivers"],name+" responding neurons")
        check(err.max()<.01 and effected>0,name+" verified physical effect")
        receiver_effects.append(effected); errors.append(float(err.max())); zero_errors.append(float(zero_err.max()))
    if mode=="joint":
        fixture=row["gate_rejection_fixture"]
        check(fixture["reasons"]==["stale_version","wall_deadline"] and fixture["before_sha"]==fixture["after_sha"],
              name+" rejection leaves GPU currents unchanged")
    oracle=dict(audit_ticks=len(audit),audit_effective_receivers=sum(receiver_effects),
                oracle_max_abs=max(errors,default=0),zero_counterfactual_max_abs=max(zero_errors,default=0),
                oracle_all_pass=True)
    checkdict(oracle,row,name+" oracle summary")
    return dict(r=r,jobs=jobs,sample=sample,oracle=oracle,overlap=extra,summary=row)


def aggregate(rr, doc):
    ns,n=doc["target_period_ns"],doc["n"]
    arr={k:np.concatenate([a["r"][k] for a in rr]) for k in
         ("tick","burst","start_ns","end_ns","epoch_row","event_ms","spikes")}
    pp=periods(arr,ns,n)
    lm=lm_metrics([j for a in rr for j in a["jobs"]])
    memory=mem_metrics([a["sample"] for a in rr])
    r0=rr[0]["summary"]
    if "body_bytes" in r0:
        memory["driver_explicit_body_MiB"]=[a["summary"]["body_bytes"]/2**20 for a in rr]
        memory["driver_free_change_after_alloc_MiB"]=[(a["summary"]["mem_before_alloc"]["free"]-
            a["summary"]["mem_after_alloc"]["free"])/2**20 for a in rr]
    au=dict(audit_ticks=sum(a["oracle"]["audit_ticks"] for a in rr),
            effective_receivers_across_writes=sum(a["oracle"]["audit_effective_receivers"] for a in rr),
            max_gpu_cpu_abs=max(a["oracle"]["oracle_max_abs"] for a in rr),
            max_gap_to_zero_current_twin=max(a["oracle"]["zero_counterfactual_max_abs"] for a in rr),
            unchanged_rejection_fixtures=sum(a["summary"]["mode"]=="joint" for a in rr))
    overlap={key:sum(a["overlap"][key] for a in rr) for key in rr[0]["overlap"]}
    return dict(trials=[a["summary"]["id"] for a in rr],periods=pp,lm=lm,memory=memory,audit=au,
                overlap=overlap,run_seconds=[a["summary"]["loop_s"] for a in rr])


def svg(directory, data):
    groups=data["groups"]
    hz={"5":"5.3", "24":"24.2"}
    solo, joint, ink, grey, grid = "#197657","#b44c22","#172c38","#546878","#dbe2e4"
    ns="http://www.w3.org/2000/svg"
    root=ET.Element("svg",dict(xmlns=ns,viewBox="0 0 1120 620",width="1120",height="620",role="img"))
    ET.SubElement(root,"title").text="GPU-SNN and CPU-LM tail latency: standalone versus concurrent"
    def el(tag,**attrs):
        return ET.SubElement(root,tag,{k.replace("_","-"):str(v) for k,v in attrs.items()})
    def label(x,y,s,size=14,color=ink,**attrs):
        el("text",x=x,y=y,fill=color,font_size=size,font_family="Segoe UI,Arial,sans-serif",**attrs).text=s
    def line(x,y,X,Y,color,w=1,**attrs):
        el("line",x1=x,y1=y,x2=X,y2=Y,stroke=color,stroke_width=w,**attrs)
    el("rect",x=0,y=0,width=1120,height=620,fill="#ffffff")
    label(38,42,"Does the shared machine meet its deadlines?",29,font_weight="650")
    label(38,69,"Two interleaved repetitions per load and mode; tick and request samples pooled within each mode.",16,grey)
    for xx,c,s in [(39,solo,"Standalone"),(178,joint,"Concurrent")]:
        line(xx,103,xx+29,103,c,4)
        label(xx+39,108,s)
    label(394,108,"Dot = lower percentile    |    Diamond = upper endpoint    |    All axes in milliseconds",14,grey)

    def panel(x,y,title,subtitle,series,axis_type,deadline=False):
        width=502
        label(x,y,title,19,font_weight="600")
        label(x,y+22,subtitle,13,grey)
        left,right=x+108,x+width-10
        vals=[v for _,_,a,b in series for v in (a,b)]
        if axis_type=="log":
            lo=min(-1,math.floor(math.log10(max(min(vals),.001))))
            hi=max(1,math.ceil(math.log10(max(vals))))
            at=lambda v:left+(math.log10(max(v,10**lo))-lo)/(hi-lo)*(right-left)
            axis=[10.**k for k in range(lo,hi+1)]
        else:
            hi=max(10,math.ceil(max(vals)/25)*25)
            at=lambda v:left+v/hi*(right-left)
            axis=np.linspace(0,hi,5)
        for value in axis:
            px=at(value)
            line(px,y+34,px,y+141,grid)
            label(px,y+159,f"{value:g}",12,grey,text_anchor="middle")
        if deadline:
            px=at(1)
            line(px,y+32,px,y+140,"#a82d48",1.5,stroke_dasharray="4 4")
        for i,(name,c,a,b) in enumerate(series):
            yy=y+47+28*i
            label(x,yy+5,name,13)
            xa,xb=at(a),at(b)
            line(xa,yy,xb,yy,c,3)
            el("circle",cx=xa,cy=yy,r=4,fill=c)
            el("polygon",points=f"{xb},{yy-5} {xb+5},{yy} {xb},{yy+5} {xb-5},{yy}",fill=c)
    for x,key,title in [(38,"event_ms","GPU event: kernel interval"),(580,"host_service_ms","Host service: active tick work")]:
        series=[]
        for rate in ("5","24"):
            for mode,c,short in (("gpu",solo,"solo"),("joint",joint,"joint")):
                s=groups[rate][mode]["periods"]["all"][key]
                series.append((f"{hz[rate]} Hz / {short}",c,s["p99"],s["max"]))
        panel(x,155,title,"p99 to maximum; logarithmic axis; dashed line = 1 ms",series,"log",True)
    for x,key,title in [(38,"ttft_ms","CPU: time to first token"),(580,"tpot_ms","CPU: first to second token")]:
        series=[]
        for rate in ("5","24"):
            for mode,c,short in (("cpu",solo,"solo"),("joint",joint,"joint")):
                s=groups[rate][mode]["lm"][key]
                series.append((f"{hz[rate]} Hz / {short}",c,s["p50"],s["p95"]))
        panel(x,373,title,"p50 to p95; linear axis; includes sent requests later discarded",series,"linear")
    line(38,563,1080,563,grid)
    misses=[]
    for rate in ("5","24"):
        p=groups[rate]["joint"]["periods"]["all"]
        misses.append(f"{hz[rate]} Hz: {p['deadline_misses']:,}/{p['n']:,} ({p['deadline_miss_fraction']:.1%})")
    label(38,591,"Concurrent ticks finishing after the absolute 1 ms deadline:   " + "     |     ".join(misses),15)
    ET.ElementTree(root).write(directory/"coexec_tail.svg",encoding="utf-8",xml_declaration=True)


def analyze_system(directory):
    directory=Path(directory)
    doc=read(directory/"coexec.json")
    check(doc["status"]=="complete","all trials complete")
    check((doc["n"],doc["edges"],doc["window_ticks"],doc["target_period_ns"])==(100000,8000000,200,1000000),
          "workload dimensions")
    check(doc["steps"]>0 and doc["steps"]%200==0,"whole cognitive windows")
    expected=[(f"anchor_{r}",r,"anchor") for r in (5,24)]
    for rep,rates,modes in [(1,(5,24),("gpu","joint","cpu")),(2,(24,5),("cpu","joint","gpu"))]:
        expected.extend((f"r{rep}_{r}_{m}",r,m) for r in rates for m in modes)
    check(expected==[tuple(p) for p in doc["plan"]]==[(r["id"],r["rate_target"],r["mode"]) for r in doc["trials"]],
          "counterbalanced trial and anchor plan")
    check(doc["policy_negatives"]==dict(stale_version_rejected=True,late_wall_clock_rejected=True),"gate negative fixtures")
    bins=defaultdict(list)
    anchors, cpu_equivalence = {}, {}
    for row in doc["trials"]:
        trace=audit_trial(directory,doc,row,anchors,cpu_equivalence)
        if row["mode"]!="anchor":
            bins[row["rate_target"],row["mode"]].append(trace)
    groups={str(rate):{m:aggregate(bins[rate,m],doc) for m in ("gpu","cpu","joint")} for rate in (5,24)}
    summary=dict(groups=groups,steps_per_run=doc["steps"],neuron_count=doc["n"],edges=doc["edges"],
                 window_ticks=doc["window_ticks"],trial_count=len(doc["trials"]),verified_unique_cpu_inputs=len(cpu_equivalence),
                 aggregation="Quantiles over pooled raw observations from both paced trials. Anchors only verify CPU-only input.",
                 memory_scope=doc["protocol"]["memory"],timing_scope=doc["protocol"]["timers"],
                 rate_scope="Mean spikes per neuron per simulated second; trial conditions are labeled by nominal drive 5 / 24.",
                 deadline_scope="Host finish > epoch + tick*1ms (paced only); distinct from active host service >1ms.",
                 oracle_scope="For every joint commit: replay tagged CPU current into 64 receiver cells, reconstruct next v/u with and without the current and compare with GPU observations.",
                 reproducibility_scope="Timing, congestion, admission, overlap, and later feedback-conditioned spike streams may change between runs. Fixed source hashes, schedules, and CPU fixtures are invariant.")
    (directory/"system_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    svg(directory,summary)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",nargs="?",type=Path,default=Path(__file__).resolve().parent/"results")
    args=parser.parse_args()
    print("Verified B3 trials:",analyze_system(args.directory)["trial_count"])
