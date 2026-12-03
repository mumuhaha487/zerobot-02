"""Validate both cold runs and draw the decision and hardware figures from raw results."""

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as E
from runtime_r3 import ROOT, RESULTS


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def filehash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def chart(path,doc):
    s=E.Element("svg",xmlns="http://www.w3.org/2000/svg",width="1020",height="534",viewBox="0 0 1020 534",role="img")
    E.SubElement(s,"title").text="Four policies on held-out language, and the fifth, body-swap intervention"
    def el(k,**a):
        return E.SubElement(s,k,{k.replace("_","-"):str(v) for k,v in a.items()})
    def text(x,y,txt,size=15,bold=False,color="#22322f"):
        el("text",x=x,y=y,font_size=size,font_family="Arial, sans-serif",fill=color,font_weight="700" if bold else "400").text=txt
    def line(x,y,X,Y,c="#dce4e1",w=1):
        el("line",x1=x,y1=y,x2=X,y2=Y,stroke=c,stroke_width=w)
    el("rect",x=0,y=0,width=1020,height=534,fill="white")
    text(30,39,"The body changes choices. Does it improve survival?",25,True)
    text(30,66,"24 held-out worlds; 384 endpoint trials. Dots: mean. Whiskers: paired-world sampling units, 95% bootstrap interval.",14)
    for x,name in ((245,"Balanced accuracy"),(630,"HVS: comfortable share of eight steps")):
        text(x,110,name,16,True)
        for v in (0,.25,.5,.75,1):
            col=x+240*v
            line(col,141,col,306)
            text(col-5,135,f"{v:g}",12)
    keys=[("coupled","1  Continuous body + LM"),("direct","2  Hashed text + body MLP"),
          ("no_body","3  LM without body"),("info_text","4  Body as text + LM")]
    for i,(k,label) in enumerate(keys):
        y=169+41*i
        text(30,y+5,label,15,i==0)
        for x,m,c in ((245,"ba","#197499"),(630,"hvs","#137763")):
            z=doc["arms"][k][m]
            line(x+240*z["lo"],y,x+240*z["hi"],y,c,3)
            el("circle",cx=x+240*z["mean"],cy=y,r=5,fill=c)
            text(x+255,y+5,f'{z["mean"]:.3f}',14)
    line(30,329,985,329)
    text(30,365,"5  Same sentence, swap only the body",18,True)
    z=doc["causal_swaps"]["coupled"]
    gauges=[("Correct flip when needed",z["sensitive_correct_direction"]["mean"],"#197499"),
            ("Unwanted flip on invariant pairs",z["invariant_false_flip"]["mean"],"#aa5938"),
            ("Flip from temperature alone",z["temp_any_flip"]["mean"],"#586861")]
    for i,(name,v,c) in enumerate(gauges):
        y=395+37*i
        text(30,y+5,name)
        el("rect",x=350,y=y-7,width=310,height=12,fill="#edf1ef")
        if v: el("rect",x=350,y=y-7,width=310*v,height=12,fill=c)
        text(681,y+5,f"{v:.1%}",15,True)
    text(30,514,"The swap is an intervention on policy 1, not a fifth independently trained policy.",14)
    E.ElementTree(s).write(path,encoding="utf-8",xml_declaration=True)


def scientific(d):
    s=read(d/"semantic.json")
    assert all(not any(check.values()) for check in s["audit"].values())
    assert len(s["world_data"]["coupled"])==24
    rows=[json.loads(x) for x in (d/"semantic_trials.jsonl").read_text(encoding="utf8").splitlines()]
    test=[r for r in rows if r["split"]=="test"]
    assert len(test)==384
    for arm in ("coupled","direct","no_body","info_text"):
        h=sum(sum(e>=.4 for e in r["actions"][r["pred"][arm]]["trace"])/8 for r in test)/len(test)
        assert abs(h-s["arms"][arm]["hvs"]["mean"])<1e-9
    masked=[v for k,v in read(d/"language.json")["summary"].items() if "/masked/" in k]
    assert len(masked)==6 and all(abs(v["ratio"]-1)<1e-5 and abs(v["kl"])<1e-5 for v in masked)
    thought=read(d/"thought.json")
    assert thought["heldout_worlds"]>=16 and thought["packet_bits"]==2
    chart(d/"semantic_five_arms.svg",s)
    from stress_world import run_stress
    run_stress(d)
    from system_analysis import analyze_system
    return analyze_system(d)


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj,separators=(",",":"),sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def verify(original,replay):
    import numpy as np
    records={}
    for name in ("semantic","semantic_fit","semantic_inputs","semantic_preregister","thought","language","lexical","stress_world"):
        a,b=[read(p/(name+".json")) for p in (original,replay)]
        records[name]=dict(equal=a==b,primary=canonical_hash(a),replay=canonical_hash(b))
    for name in ("thought_sources.jsonl","semantic_trials.jsonl","semantic_bridge.pt","semantic_model.pt"):
        a,b=[filehash(p/name) for p in (original,replay)]
        records[name]=dict(equal=a==b,primary=a,replay=b)
    a,b=[read(p/"coexec.json") for p in (original,replay)]
    for key in ("model_sha","ptx_sha","graph_dst_sha","repeated_cpu_fixture_digest","plan","policy_negatives"):
        records["system/"+key]=dict(equal=a[key]==b[key],primary=a[key],replay=b[key])
    modes=[]
    for x,y in zip(a["trials"],b["trials"],strict=True):
        assert x["id"]==y["id"] and x["steps"]==y["steps"]==10000
        assert x["stale_commits"]==y["stale_commits"]==0
        for z in (x,y):
            assert z["requests"]==z["accepted"]+z["expired"]+z["missed"]
        observed=dict(trial=x["id"],accepted=[x["accepted"],y["accepted"]],
                      expired=[x["expired"],y["expired"]],missed=[x["missed"],y["missed"]],
                      same_spike_trace=x["spikes_sha"]==y["spikes_sha"] if "spikes_sha" in x else None)
        if "spikes_sha" in x:
            with np.load(original/x["raw"]/"ticks.npz") as p, np.load(replay/y["raw"]/"ticks.npz") as q:
                u,v=p["spikes"].astype("int64"),q["spikes"].astype("int64")
                assert len(u)==len(v)==10000
                changed=np.flatnonzero(u!=v)
                assert bool(len(changed)==0)==observed["same_spike_trace"]
                observed.update(first_spike_count_difference_tick=int(changed[0]+1) if len(changed) else None,
                                different_spike_count_ticks=len(changed),
                                spike_totals=[int(u.sum()),int(v.sum())],
                                mean_hz_difference=float((u-v).mean()*1000/a["n"]))
        modes.append(observed)
    result=dict(all_fixed_equal=all(x["equal"] for x in records.values()),checks=records,
                live=modes,scope="Scientific outputs and fixed hardware fixtures tested for exact equality. Real wall-clock admission changes live inputs; differences are retained.")
    (original/"reproduction.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    if not result["all_fixed_equal"]:
        raise ValueError("deterministic replay mismatch: "+str([k for k,v in records.items() if not v["equal"]]))
    print("Deterministic science and fixed hardware fixtures reproduced; live counters reported separately.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--single",action="store_true")
    args=p.parse_args()
    scientific(RESULTS)
    if not args.single:
        scientific(ROOT/"replay")
        verify(RESULTS,ROOT/"replay")
