"""CPU-only, independent Round 4B scoring and two-scale verification."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from verify_results import (CACHE, FIELDS, LEARNED, LOCK, ORACLES, OUT as S1, ROOT, TASKS,
                            bootstrap, compare, digest, metrics, oracle_actions, prompts, read,
                            require, verify as verify_stage1)
import numpy as np

STORE=ROOT/"results_stage2"
SHARED=ROOT.parent/"r4_shared"
SEED=440731
ANCHOR_CHECK="22db3bdbd5c28ea2a8430d4ea20de1ba854c85eb315fd701e7290412b12deae4"
ANCHOR_LOCK="616b6d11a6f6c546fac43c8b9e00115d07df15e308e5f84971ec9b0b2bd5f066"
SCALES=("135m","2b","4b")
EXPLORER=[f"explore_{s}_{n}" for s in ("locked","check") for n in (0,12,32)]


def put(p,x):
    tmp=p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
                   encoding="utf-8")
    tmp.replace(p)


def gguf_tokenizer(path):
    """Reconstruct the Qwen ByteLevel BPE on CPU, reading GGUF metadata only."""
    from tokenizers import Tokenizer, Regex, models, pre_tokenizers, decoders
    with path.open("rb") as f:
        def number(fmt):
            return struct.unpack("<"+fmt,f.read(struct.calcsize("<"+fmt)))[0]
        def string():
            return f.read(number("Q")).decode("utf-8")
        def get(t):
            if t==8:
                return string()
            if t==9:
                elem, n=number("I"),number("Q")
                return [get(elem) for _ in range(n)]
            return number({0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t])
        require(f.read(4)==b"GGUF" and number("I")==3,"unexpected GGUF header")
        number("Q")
        meta={}
        for _ in range(number("Q")):
            key=string()
            v=get(number("I"))
            if key.startswith("tokenizer.ggml."):
                meta[key[15:]]=v
    require(meta["pre"]=="qwen2" and meta["model"]=="gpt2","unexpected BPE pretokenizer")
    vocab={s:i for i,s in enumerate(meta["tokens"])}
    tok=Tokenizer(models.BPE(vocab,[tuple(m.split(" ",1)) for m in meta["merges"]]))
    regex=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    tok.pre_tokenizer=pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(regex),"isolated"),
                                               pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)])
    tok.decoder=decoders.ByteLevel()
    return tok, {k:v for k,v in meta.items() if k.endswith("token_id")}|{"vocab_size":len(meta["tokens"])}


def groups(rows,field):
    out=defaultdict(list)
    for i,r in enumerate(rows):
        out[r[field]].append(i)
    return list(out.values())


@lru_cache(maxsize=20)
def draws(n):
    return np.random.default_rng(SEED).integers(0,n,size=(10000,n))


def randomization(diff):
    """Two-sided paired cluster swap, exact up to 14 nonzero clusters."""
    nonzero=diff[np.abs(diff)>1e-14]
    k=len(nonzero)
    if k<=14:
        signs=1-2*((np.arange(2**k)[:,None]>>np.arange(k))&1)
        v=(signs*nonzero).sum(1)
        return float((abs(v)>=abs(diff.sum())-1e-12).mean()),"exact"
    signs=1-2*np.random.default_rng(SEED+71).integers(2,size=(10000,k))
    hits=int((np.abs((signs*nonzero).sum(1))>=abs(diff.sum())-1e-12).sum())
    return (hits+1)/10001,"MC10000+1"


def paired(rows,a,b):
    """Each statistic is its own numerator(s)/denominator(s) per paired block."""
    batches=groups(rows,"block")
    block={}
    for metric in ("ba","utility","pair_exact","correct_flip","false_flip"):
        nums=[]; dens=[]
        for ix in batches:
            p={rows[j]["pair"]:[] for j in ix}
            for j in ix:
                p[rows[j]["pair"]].append(j)
            if metric=="ba":
                nums.append([sum(int(a[j]==c)-int(b[j]==c) for j in ix if rows[j]["label"]==c) for c in (0,1)])
                dens.append([sum(rows[j]["label"]==c for j in ix) for c in (0,1)])
            elif metric=="utility":
                nums.append([sum(rows[j]["utilities"][a[j]]-rows[j]["utilities"][b[j]] for j in ix)])
                dens.append([len(ix)])
            else:
                use=[s for s in p.values() if metric=="pair_exact" or
                     ((rows[s[0]]["label"]!=rows[s[1]]["label"])==(metric=="correct_flip"))]
                def count(x):
                    if metric=="false_flip":
                        return sum(x[i]!=x[j] for i,j in use)
                    return sum(all(x[i]==rows[i]["label"] for i in ids) for ids in use)
                nums.append([count(a)-count(b)]); dens.append([len(use)])
        n,d=np.asarray(nums),np.asarray(dens)
        if not np.all(d.sum(axis=0)>0):
            continue
        # Blocks without applicable cases remain in the sampling frame.
        ix=draws(len(batches))
        N,D=n[ix].sum(1),d[ix].sum(1)
        valid=(D>0).all(1)
        v=(N[valid]/D[valid]).mean(1)
        per=(n/d.sum(0)).mean(1)
        pv,kind=randomization(per)
        lo,hi=np.quantile(v,[.025,.975])
        block[metric]=dict(mean=float(per.sum()),lo=float(lo),hi=float(hi),p=pv,
                           blocks=len(batches),draws=int(valid.sum()),test=kind)
    return block


def pred(rows,arm):
    return [r["arms"][arm]["action"] for r in rows]


def scores(rows):
    return {a:metrics(rows,pred(rows,a))|{"kv_mean":sum(r["arms"][a]["kv_slots"] for r in rows)/len(rows)}
            for a in rows[0]["arms"]}


def contrasts(rows, pairs):
    ars=rows[0]["arms"]
    return {a+"_minus_"+b:paired(rows,pred(rows,a),pred(rows,b)) for a,b in pairs if a in ars and b in ars}


def t1_fraction(rows,arm):
    # Compare both gains on the same resampled worlds, preserving their covariance.
    n,d=[],[]
    for ix in groups(rows,"block"):
        def gain(a,b):
            return sum(rows[i]["arms"][a]["utility"]-rows[i]["arms"][b]["utility"] for i in ix)
        n.append(gain(arm,"lm_no_body"))
        d.append(gain("oracle_full","oracle_no_body"))
    n,d=np.asarray(n),np.asarray(d)
    require(np.all(d>0),"T1 zero oracle gap in a block")
    ix=draws(len(d))
    v=n[ix].sum(1)/d[ix].sum(1)
    lo,hi=np.quantile(v,[.025,.975])
    return dict(mean=float(n.sum()/d.sum()),lo=float(lo),hi=float(hi),lower_above_half=bool(lo>.5),
                blocks=len(d),draws=len(v))


def arm_comparisons(task):
    if task=="T1":
        return [(a,b) for a in ("lm_fusion","m1_early","lm_text") for b in ("lm_no_body","lm_text") if a!=b]+[("m1_early","lm_fusion")]
    if task=="T3":
        return [(a,b) for a in ("lm_fusion","m1_early","lm_text") for b in ("lm_text","lm_no_body") if a!=b]+[("m1_early","lm_fusion")]
    if task=="T4":
        return ([("thought_short","thought_zero")]+
          [(f"explore_{p}_{a}",f"explore_{p}_{b}") for p in ("check","locked") for a,b in ((32,12),(32,0),(12,0))]+
          [(f"explore_check_{n}",f"explore_locked_{n}") for n in (0,12,32)])
    return [("lm_no_body","bow_body")]


def draft_stats(rows):
    from probes import _read_dispatch
    out={}
    for name in ("thought_short",*[x for x in EXPLORER if not x.endswith("_0")]):
        if name not in rows[0]["arms"]:
            continue
        counts=Counter()
        lens=[]; examples=[]; seen=set()
        for r in sorted(rows,key=lambda r:r["id"]):
            v=(r["slots_and_generation"] if name=="thought_short" else r["arms"][name])
            thought,ids=v["thought"],v["thought_ids"]
            lens.append(len(ids))
            txt=thought.casefold()
            named,actual,legs=_read_dispatch(r["text"])
            true=(int(named==actual),actual,sum(legs[actual]),round(100*r["body"][0])-sum(legs[actual]))
            m=re.match(r"^\s*([01])\s+(bronze|pearl)\s+([+-]?\d+)\s+([+-]?\d+)(?!\d)",txt)
            counts["correct_four_fields"]+=bool(m and (int(m[1]),m[2],int(m[3]),int(m[4]))==true)
            counts["numeric_text"]+=bool(re.search(r"\d",txt))
            counts["mentions_route"]+=bool(re.search(r"\b(?:bronze|pearl)\b",txt))
            counts["mentions_arithmetic"]+=bool(re.search(r"\d\s*[+\-*/=]\s*\d",txt))
            if len(examples)<2 and r["block"] not in seen:
                seen.add(r["block"])
                examples.append(dict(id=r["id"],thought=thought,token_ids=ids,action=r["arms"][name]["action"],
                                     label=r["label"],reference=list(true)))
        out[name]=dict(counts)|dict(n=len(rows),mean_tokens=float(np.mean(lens)),min_tokens=min(lens),
                                    max_tokens=max(lens),examples=examples)
    return out


def check_event(arm,e,r,z_oracle=None):
    a=e["action"]
    require(type(a) is int and a in (0,1),f"{r['id']} {arm}: action")
    if arm in ORACLES:
        require(a==z_oracle and e["decision_logit"] is None,f"{r['id']} {arm}: oracle")
    else:
        z=e["decision_logit"]
        require(type(z) in (int,float) and math.isfinite(z) and a==int(z>0),f"{r['id']} {arm}: logit")
    require(e["correct"] is (a==r["label"]) and e["utility"]==r["utilities"][a],f"{r['id']} {arm}: utility")


def check_trials(folder,task,split,manifest):
    base=read(LOCK/f"{task}_{split}.json")
    obs=read(folder/f"{task}_{split}_trials.json")
    require(obs["split"]==split and obs["lock"]==manifest,str(folder)+": lock/split")
    rows=obs["rows"]
    require(len(rows)==len(base) and all(all(r[k]==b[k] for k in FIELDS) for r,b in zip(rows,base)),
            task+" "+split+": locked columns or row order changed")
    require(len({r["id"] for r in rows})==len(rows),task+" duplicate ID")
    for r in base:
        if "hvs_traces" in r:
            require([sum(t)/len(t) for t in r["hvs_traces"]]==r["utilities"],r["id"]+" HVS")
    return base,rows


def check_generation(tok,metadata,ids,text,budget,eos):
    require(len(ids)<=budget and all(type(x) is int and 0<=x<metadata["vocab_size"] for x in ids),"bad generated ID")
    require((not ids and budget==0) or (ids and not (set(ids[:-1])&eos) and
                  (ids[-1] in eos or len(ids)==budget)),"early/late stop")
    require(tok.decode(ids,skip_special_tokens=False)==text,"generated text vs GGUF independent decode")


def marker_check(d,task,ident,expected):
    marker=read(d/f"{task}_complete.json")
    compare(marker["identity"],ident,task+": identity")
    require(set(marker["sha256"])==expected,task+": marker file set")
    for k,v in marker["sha256"].items():
        require(digest(d/k)==v,task+": digest "+k)
    require(marker["seconds"]>0 and marker["summary"]["head_sha256"]==digest(d/f"{task}_heads.pt"),
            task+": head sha or time")
    return marker


def head_states(path,arms,shared_groups):
    import torch
    torch.set_num_threads(1)
    saved=torch.load(path,map_location="cpu",weights_only=True)
    require(set(saved)==arms,str(path)+": head names")
    count={}
    for name,state in saved.items():
        require(set(state)=={"mu","sd","ling.weight","ling.bias","shift.weight","gain.weight","out.weight","out.bias"},
                str(path)+": tensor names")
        require(all(torch.isfinite(t).all().item() for t in state.values()),str(path)+": nonfinite head")
        require(state["out.weight"].shape==(1,48) and state["gain.weight"].shape==(48,4) and
                state["shift.weight"].shape==(48,4),str(path)+": estimator shape")
        count[name]=sum(t.numel() for k,t in state.items() if k not in ("mu","sd"))
    for names in shared_groups:
        ref=saved[names[0]]
        require(all(torch.equal(ref[k],saved[a][k]) for k in ref for a in names),str(path)+": shared tensor mismatch")
    return saved,count


def check_primary(d,task,ident,tok,meta,count):
    files={task+k for k in ("_heads.pt","_train_trials.json","_test_trials.json")}
    mark=marker_check(d,task,ident,files)
    learned=LEARNED|({"thought_zero","thought_short"} if task=="T4" else set())
    ars=learned|ORACLES
    _,param=head_states(d/f"{task}_heads.pt",learned,[["thought_zero","thought_short"]] if task=="T4" else [])
    compare(mark["summary"]["head_parameters"],param,task+" fit size")
    report={}
    for split in ("train","test"):
        base,rows=check_trials(d,task,split,ident["lock"])
        anchors=read(S1/f"{task}_{split}_trials.json")["rows"]
        oracles={a:oracle_actions(base,a) for a in ORACLES}
        for i,(r,g) in enumerate(zip(rows,base)):
            k=r["id"]; a0=anchors[i]
            require(k==a0["id"] and set(r["arms"])==ars,k+": anchor or arms")
            n,m=(count(x) for x in prompts(g))
            s=r["slots_and_generation"]
            require((n,m,m-n)==(s["plain_slots"],s["text_slots"],s["text_extra_slots"]),k+": measured prompt counts")
            if task=="T4":
                ids=s["thought_ids"]
                require(len(ids)==s["generated_tokens"] and s["thought_slots"]==m+len(ids),k+": generation slots")
                check_generation(tok,meta,ids,s["thought"],12,set(ident["runtime"].get("eos_ids",[meta["eos_token_id"]])))
            for a,e in r["arms"].items():
                check_event(a,e,g,oracles[a][i] if a in ORACLES else None)
                slots=(m+len(s["thought_ids"]) if a=="thought_short" else m if a in {"lm_text","thought_zero"} else
                       n if a in {"lm_no_body","lm_fusion"} else 0)
                require(slots==e["kv_slots"],k+": "+a+" slots")
                if a in ORACLES|{"body_only","bow_body"}:
                    require(a0["arms"][a]["action"]==e["action"],k+": changed scale-invariant control")
        report[split]={"n":len(rows),"checked_actions":len(rows)*len(ars)}
        if split=="test":
            summary=mark["summary"]
            A={a:pred(rows,a) for a in ars}
            compare(summary["arms"],{a:metrics(base,p) for a,p in A.items()},task+": scores")
            for key,v in summary["contrasts"].items():
                a,b=key.split("-minus-")
                compare(v,bootstrap(base,A[a],A[b],SEED),task+": saved CI "+key)
            for key,field in [("mean_plain_slots","plain_slots"),("mean_text_extra_slots","text_extra_slots")]:
                compare(summary[key],float(np.mean([r["slots_and_generation"][field] for r in rows])),task+": "+key)
            require(summary["fusion_extra_slots"]==0,task+": fusion slots")
            if task=="T2":
                sub={base[ix[0]]["family"]:{a:metrics([base[j] for j in ix],[p[j] for j in ix]) for a,p in A.items()}
                     for ix in groups(base,"family")}
                compare(summary["by_family"],sub,task+" family scores")
                require(summary["arms"]["bow_body"]["pair_exact"]==0,task+" bag leaked")
            if task=="T4":
                lens=[r["slots_and_generation"]["generated_tokens"] for r in rows]
                for key,v in (("thought_mean_tokens",float(np.mean(lens))),("thought_min_tokens",min(lens)),
                              ("thought_max_tokens",max(lens))):
                    compare(summary[key],v,task+": "+key)
    return mark["summary"],report


def f32hash(x):
    return hashlib.sha256(np.asarray(x,dtype="<f4",order="C").tobytes()).hexdigest()


def selection_check(d,task,base):
    sel=read(d/f"{task}_selection.json")
    w=np.load(d/f"{task}_basis.npy",allow_pickle=False)
    require(sel["train_ids"]==[r["id"] for r in base] and w.shape[:2]==(2,4),task+": M1 train IDs")
    folds=sel["validation_blocks"]
    require(len(folds)==2 and (set(folds[0])|set(folds[1]))=={r["block"] for r in base}
            and not (set(folds[0])&set(folds[1])),task+": M1 training folds")
    rank=[]
    for i,c in enumerate(sel["candidates"]):
        s=metrics(base,c["actions"])
        compare(c["scores"],s,task+": CV metrics")
        key=(s["ba"],s["utility"],-i)
        compare(c["rank"],list(key),task+": CV ranking")
        rank.append((key,c))
    winner=max(rank,key=lambda x:x[0])[1]
    require(sel["selected_seed"]==winner["seed"] and f32hash(w)==winner["basis_sha256"],task+": selected basis")
    p=w.reshape(8,-1).astype("float64")
    gram=p@p.T
    require(np.allclose(gram/np.mean(gram.diagonal()),np.eye(8),atol=3e-6),task+": orthogonal basis")
    return w


def replay_heads(state,x):
    # Independent numerical readout; all extension arms hide the explicit body at the head.
    import torch
    from torch.nn.functional import linear
    with torch.inference_mode():
        t=torch.from_numpy(x)
        z=((t-state["mu"])/state["sd"]).clamp(-8,8)
        h=torch.tanh(linear(z,state["ling.weight"],state["ling.bias"]))
        return linear(h,state["out.weight"],state["out.bias"]).flatten().numpy()


def check_extra(d,task,ident,tok,meta,count):
    ar={*EXPLORER} if task=="T4" else {"m1_early"}
    files={f"{task}_heads.pt"}|{f"{task}_{s}_{t}" for s in ("train","test") for t in ("trials.json","features.npz")}
    if task!="T4":
        files|={f"{task}_basis.npy",f"{task}_selection.json"}
    mark=marker_check(d,task,ident,files)
    states,_=head_states(d/f"{task}_heads.pt",ar,[sorted(ar)])
    w=None
    report={}
    for split in ("train","test"):
        base,rows=check_trials(d,task,split,ident["lock"])
        primary=read(d.parent/f"{task}_{split}_trials.json")["rows"]
        if split=="train" and task!="T4":
            w=selection_check(d,task,base)
        max_abs=0.
        with np.load(d/f"{task}_{split}_features.npz",allow_pickle=False) as archive:
            require(set(archive.files)==ar,task+": hidden matrix names")
            for a in sorted(ar):
                x=archive[a]
                require(x.dtype==np.dtype("float32") and x.shape==(len(base),ident["dim"]),a+": hidden shape")
                logits=replay_heads(states[a],x)
                for i,(r,g,anchor) in enumerate(zip(rows,base,primary)):
                    e=r["arms"][a]
                    require(set(r["arms"])==ar and f32hash(x[i])==e["hidden_sha256"],r["id"]+": "+a+" features")
                    check_event(a,e,g)
                    require(e["action"]==int(logits[i]>0),r["id"]+": "+a+" replayed action")
                    max_abs=max(max_abs,float(abs(float(logits[i])-e["decision_logit"])))
                    no_body,full=prompts(g)
                    if task=="T4":
                        _,fmt,limit=a.split("_")
                        limit=int(limit)
                        n=count(full if fmt=="locked" else full.rsplit("\n",1)[0]+"\nCheck:")
                        seq=e["thought_ids"]
                        check_generation(tok,meta,seq,e["thought"],limit,set(ident["eos"]))
                        require((e["budget"],e["generated_tokens"],e["prefix_slots"],e["prompt_tokens"],e["kv_slots"])==
                                (limit,len(seq),0,n,n+len(seq)),r["id"]+": "+a+" lengths")
                        l32=r["arms"][f"explore_{fmt}_32"]["thought_ids"]
                        require(seq==l32[:limit],r["id"]+": nested greedy paths")
                        if a=="explore_locked_12":
                            require(seq==anchor["slots_and_generation"]["thought_ids"],r["id"]+": locked path drift across arms")
                    else:
                        n=count(no_body)
                        require((e["prefix_slots"],e["prompt_tokens"],e["kv_slots"])==(4,n,n+4),r["id"]+": 4-slot injection")
                        v=w[0]+w[1]*(2*np.array(g["body"],np.float32)-1)[:,None]
                        require(f32hash(v)==e["prefix_sha256"],r["id"]+": prefix mapping")
        require(max_abs<2e-5,task+": head replay max |delta| = "+str(max_abs))
        report[split]=dict(n=len(rows),checked_actions=len(rows)*len(ar),head_max_abs=max_abs)
        if split=="test":
            compare(mark["summary"]["arms"],{a:metrics(base,pred(rows,a)) for a in ar},task+": extras scores")
            compare(mark["summary"]["mean_kv_slots"],{a:float(np.mean([r["arms"][a]["kv_slots"] for r in rows])) for a in ar},
                    task+": extras mean KV")
    return mark["summary"],report


def analyze(panels):
    out=dict(scores={},families={},family_scaling={},contrasts={},collision={},scaling={},drafts={},gate={},headroom={},
             design=dict(seed=SEED,bootstraps=10000,interval="paired percentile by original entity/world block",
                         permutation="two-sided, swap A/B within each whole block; exact for <=14 nonzero block contributions, otherwise 10000 MC draws +1 correction",
                         primary="T2 pair exact by adjacent scale; gate: difference >=.10 and lower paired bootstrap CI >0",
                         multiplicity="Other contrasts are nominal secondary or exploratory; no adjusted p values",
                         collision="T3 should-flip pairs with all four indicators [body >= .50] unchanged",
                         draft_rubric="Strict first four fields: match bit, route, total cost, remaining energy; morphological indicators are counts of trial texts"))
    for scale,tasks in panels.items():
        out["scores"][scale]={}
        out["contrasts"][scale]={}
        for task,rs in tasks.items():
            out["scores"][scale][task]=scores(rs)
            out["contrasts"][scale][task]=contrasts(rs,arm_comparisons(task))
            if task=="T1":
                out["headroom"][scale]={arm:t1_fraction(rs,arm) for arm in ("lm_fusion","lm_text","m1_early")
                                       if arm in rs[0]["arms"]}
            elif task=="T2":
                out["families"][scale]={rs[ix[0]]["family"]:scores([rs[i] for i in ix]) for ix in groups(rs,"family")}
            elif task=="T3":
                ix=[j for i,k in groups(rs,"pair") if rs[i]["label"]!=rs[k]["label"] and
                    all((a>=.5)==(b>=.5) for a,b in zip(rs[i]["body"],rs[k]["body"])) for j in (i,k)]
                require(len(ix)==108,"T3 collision count")
                keep=set(ix)
                sub=[r for i,r in enumerate(rs) if i in keep]
                out["collision"][scale]=dict(n=len(sub),pairs=len(sub)//2,blocks=len(groups(sub,"block")),
                                             scores=scores(sub),contrasts=contrasts(sub,arm_comparisons(task)))
            elif task=="T4":
                out["drafts"][scale]=draft_stats(rs)
    for a,b in zip(SCALES,SCALES[1:]):
        if a not in panels or b not in panels:
            continue
        by_task={}
        for task in panels[a]:
            if task not in panels[b]:
                continue
            prev,new=panels[a][task],panels[b][task]
            require([r["id"] for r in prev]==[r["id"] for r in new],"cross-scale alignment")
            common=set(prev[0]["arms"])&set(new[0]["arms"])
            by_task[task]={k:paired(prev,pred(new,k),pred(prev,k))
                           for k in sorted(common-ORACLES-{"bow_body","body_only"})}
        key=a+"_to_"+b
        out["scaling"][key]=by_task
        if "T2" in by_task:
            ci=by_task["T2"]["lm_no_body"]["pair_exact"]
            out["gate"][key]=bool(ci["mean"]>=.1 and ci["lo"]>0)
            prev,new=panels[a]["T2"],panels[b]["T2"]
            out["family_scaling"][key]={}
            for ix in groups(prev,"family"):
                left,right=[prev[i] for i in ix],[new[i] for i in ix]
                out["family_scaling"][key][left[0]["family"]]=paired(left,pred(right,"lm_no_body"),pred(left,"lm_no_body"))
    return out


def join(d,task,extras, split="test"):
    rs=read(LOCK/f"{task}_{split}.json")
    primary=read(d/f"{task}_{split}_trials.json")["rows"]
    for r,p in zip(rs,primary,strict=True):
        require(r["id"]==p["id"],"join across recorded and locked rows")
        r["arms"]=dict(p["arms"])
        r["slots_and_generation"]=p["slots_and_generation"]
    if extras:
        extra=read(d/"extras"/f"{task}_{split}_trials.json")["rows"]
        for r,x in zip(rs,extra,strict=True):
            require(x["id"]==r["id"] and not set(r["arms"])&set(x["arms"]),"extra join")
            r["arms"].update(x["arms"])
    return rs


def bridge_checks():
    doc=read(STORE/"bridge_gate"/"verification.json")
    for scale in ("2b","4b"):
        s=doc[scale]
        require(s["pass"] and s["slots"]==5 and s["max_abs"]==0 and s["hidden_max_abs"]==0 and
                s["mixed_matched_split_max_abs"]==0 and s["mixed_vs_token_max_abs"]>0 and
                "3070" in s["device"],scale+": 5-slot bridge gate")
    return digest(STORE/"bridge_gate"/"verification.json")


def verify_forced(d,tok,base):
    f=d/"forced"
    saved=read(f/"summary.json")
    require(saved["lock"]==ANCHOR_LOCK and saved["first_row_replay_passed"] and saved["wall_seconds"]>0 and
            saved["source_sha256"]==digest(ROOT/"s2_forced.py"),str(f)+": provenance")
    require(saved["token_ids"]=={k:tok.encode(" "+k.title(),add_special_tokens=False).ids[0] for k in ("yes","no")}
            and all(len(tok.encode(" "+k.title()).ids)==1 for k in ("yes","no")),str(f)+": token choices")
    require(saved["batch_gate"]["logit"]==saved["batch_gate"]["hidden"]==0,str(f)+": gate")
    result={}
    for task,reference in (("T2","lm_no_body"),("T4","thought_zero")):
        rs,obs=check_trials(f,task,"test",ANCHOR_LOCK)
        for r,x in zip(rs,obs):
            entry=x["arms"]["forced_yesno"]
            (ay,an),(dy,dn)=entry["accept_yesno_logits"],entry["decline_yesno_logits"]
            require(math.isfinite(ay-an-dy+dn) and entry["decision_logit"]==(ay-an)-(dy-dn),r["id"]+": direct margin")
            check_event("forced_yesno",entry,r)
            text=r["text"] if task=="T2" else f"Energy: {round(100*r['body'][0])} points.\n"+r["text"]
            lengths=[len(tok.encode(text+"\n"+q+" Answer yes or no.\nAnswer:").ids) for q in saved["questions"][task]]
            require(lengths==entry["prompt_lengths"] and max(lengths)==entry["kv_slots"],r["id"]+": direct prompt slots")
        p,q=pred(obs,"forced_yesno"),pred(base[task],reference)
        s=metrics(rs,p); delta=paired(rs,p,q); published=saved["tasks"][task]
        compare(published["metrics"],s,"direct readout "+task)
        require(published["reference"]==reference,"direct readout reference")
        for metric in ("ba","pair_exact"):
            for key in ("mean","lo","hi"):
                compare(published["paired_delta_vs_locked"][metric][key],delta[metric][key],"direct paired "+key)
        result[task]=dict(scores=s,reference=reference,contrast=delta,yes_id=saved["token_ids"]["yes"],
                          no_id=saved["token_ids"]["no"])
    return result


def verify_anchor():
    from tokenizers import Tokenizer
    d=STORE/"anchor135_gpu"
    tok=Tokenizer.from_file(str(CACHE/"tokenizer.json"))
    meta=read(CACHE/"config.json")
    ident=read(d/"run_identity.json")
    physical=read(d/"verification.json")
    pack=read(d/"conversion"/"manifest.json")
    require(ident["lock"]==physical["lock"]==ANCHOR_LOCK and physical["passed"],"135M GPU lock")
    require(physical["runtime"]==ident["runtime"] and physical["comparison_sha256"]==digest(d/"comparison.json"),
            "135M GPU runtime verification")
    require(pack["source"]==read(LOCK/"manifest.json")["anchor_model_files"] and
            pack["weight_check"]["exactly_equal"]==pack["weight_check"]["tensor_count"]==272 and
            pack["gguf_sha256"]==ident["runtime"]["model_sha256"]==digest(d/"conversion"/"SmolLM2-135M-F32.gguf"),
            "135M GPU conversion hash or original tensors")
    for rel,record in pack["converter_files"].items():
        require(digest(d/"conversion"/"llama.cpp"/rel)==record["sha256"],"135M converter input "+rel)
    for rel,h in pack["source"].items():
        require(digest(CACHE/rel)==h,"135M original model input "+rel)
    for name,h in physical["sha256"].items():
        require(digest(d/name)==h,"135M anchor file "+name)
    @lru_cache(maxsize=8192)
    def count(text):
        return len(tok.encode(text,add_special_tokens=False).ids)
    records=read(d/"comparison.json")
    out={}; sums={}
    for t in TASKS:
        sums[t],out[t]=check_primary(d,t,ident,tok,meta,count)
        rs=read(LOCK/f"{t}_test.json")
        trace=read(d/f"{t}_reference_head_test.json")
        gpu=read(d/f"{t}_test_trials.json")["rows"]
        cpu=read(S1/f"{t}_test_trials.json")["rows"]
        require(trace["lock"]==ANCHOR_LOCK and all(x["id"]==y["id"] and x["block"]==y["block"] and x["pair"]==y["pair"]
                for x,y in zip(trace["rows"],rs,strict=True)),"135M frozen CPU head join")
        for arm,state in records["tasks"][t].items():
            old=[]
            for rec in trace["rows"]:
                s=rec["reference_head_actions"][arm]
                require(s["action"]==int(s["decision_logit"]>0) and math.isfinite(s["decision_logit"]),"135M head replay logit")
                old.append(s["action"])
            a,b=pred(cpu,arm),pred(gpu,arm)
            compare(state["gpu_using_stage1_head"],metrics(rs,old),"135M reference "+arm)
            compare(state["stage1_cpu"],metrics(rs,a),"135M CPU "+arm)
            compare(state["gpu_refit"],metrics(rs,b),"135M GPU "+arm)
            require(state["refit_actions_matching"]==sum(x==y for x,y in zip(a,b)) and
                    state["old_head_actions_matching"]==sum(x==y for x,y in zip(a,old)) and
                    state["replay_refit_matching"]==len(rs) and state["replay_max_logit_diff"]<=1e-5,
                    "135M aggregate reproduction "+arm)
    compare(read(d/"summary.json"),dict(identity=ident,tasks=sums),"135M GPU consolidated record")
    return dict(passed=True,mode="supplementary only; locked CPU scale endpoint remains primary",tasks=out,
                verification_sha256=digest(d/"verification.json"),conversion_sha256=digest(d/"conversion"/"manifest.json"))


def gpu_anchor_sensitivity(panels):
    d=STORE/"anchor135_gpu"
    out=dict(scores={},cpu_to_gpu={},gpu135_to_2b={})
    for task in TASKS:
        rs=join(d,task,False)
        arms=LEARNED-{"bow_body","body_only"}
        if task=="T4":
            arms=arms|{"thought_zero","thought_short"}
        out["scores"][task]=scores(rs)
        for label,later,earlier in [("cpu_to_gpu",rs,panels["135m"][task]),
                                    ("gpu135_to_2b",panels["2b"][task],rs)]:
            require([r["id"] for r in later]==[r["id"] for r in earlier],label+": row order")
            out[label][task]={a:paired(rs,pred(later,a),pred(earlier,a)) for a in sorted(arms)}
    ci=out["gpu135_to_2b"]["T2"]["lm_no_body"]["pair_exact"]
    out["t2_gpu135_to_2b_gate"]=bool(ci["mean"]>=.10 and ci["lo"]>0)
    return out


def check_runtime(scale,ident,manifest):
    d=STORE/scale
    rt=ident["runtime"]
    m=manifest["models"][scale]
    require(ident["lock"]==ANCHOR_LOCK and ident["backend"]==m["filename"] and
            ident["decision_rules"]==read(S1/"run_identity.json")["decision_rules"],scale+" identity")
    require(rt["dim"]==m["hidden_dim"] and rt["model_sha256"]==m["sha256"] and
            not rt["chat_template"] and not rt["system_prompt"] and rt["batch"]==rt["ubatch"] and
            rt["kv"]=="f16" and "3070" in rt["device"],scale+": locked native conditions")
    for k,p in [("model_sha256",SHARED/m["path"]),("shim_sha256",SHARED/"r4_llama.dll"),
                ("rpc_sha256",ROOT/"s2_rpc.py"),("source_sha256",ROOT/"s2_gpu.py"),
                ("bridge_sha256",SHARED/"gguf_gpu_bridge.py"),("shared_manifest_sha256",SHARED/"manifest.json")]:
        require(digest(p)==rt[k],scale+": runtime SHA "+k)
    for phase in ("primary","extras","replay"):
        g=read(d/f"{phase}_batch_gate.json")
        require(16<g["slots"]<=rt["ubatch"] and all(g[k]==0 for k in ("logit","hidden","repeated_logit","repeated_hidden")),
                scale+": shape equivalence "+phase)
    replay=read(d/"gpu_replay.json")
    require(replay["pass"] and replay["extras"]["passed"] and len(replay["extras"]["checks"])==8,
            scale+" GPU replay")
    for task,n in (("T1",192),("T2",128),("T3",384),("T4",192)):
        rep=replay["primary"][task]
        require(rep["rows"]==n and rep["learned_arms"]==5+2*(task=="T4") and
                rep["actions"]==rep["learned_arms"]*n and rep["max_abs_decision_logit"]<=1.e-5 and
                rep["all_generation_and_slots_equal"],scale+": complete GPU replay "+task)
    require(replay["extras"]==read(d/"extras"/"forward_replay.json"),scale+": extras GPU replay record")
    full=read(d/"extras"/"full_gpu_replay.json")
    require(full["passed"] and full["lock"]==ANCHOR_LOCK and full["source_sha256"]==digest(ROOT/"s2_recheck.py") and
            full["seconds"]>0 and full["batch_gate"]["logit"]==full["batch_gate"]["hidden"]==0,
            scale+": full extra replay provenance")
    for task,rows,arms in (("T1",192,1),("T3",384,1),("T4",192,6)):
        compare(full["tasks"][task],dict(trials=rows,arm_endpoints_exact=rows*arms),scale+": full extra replay "+task)
    for item in replay["extras"]["checks"]:
        task=item["task"]
        s=min(read(d/"extras"/f"{task}_test_trials.json")["rows"],key=lambda r:r["id"])
        obs=s["arms"][item["arm"]]
        require(s["id"]==item["id"] and all(item[k]==obs.get(k) for k in ("thought_ids","kv_slots","hidden_sha256")),
                scale+": replicated heldout feature")
    times=read(d/"timings.json")
    require(all(times[s+"_seconds"]>0 and times[s+"_max_segment"]<=rt["ubatch"] for s in ("primary","extras","replay")),
            scale+": completed timings and segment bound")
    return dict(model_sha256=m["sha256"],physics=rt["native"],gpu_replay=replay["primary"],
                gpu_replay_extra_actions=len(replay["extras"]["checks"]),full_extra_gpu_replay=full["tasks"])


def main(preview=False):
    require(digest(LOCK/"manifest.json")==ANCHOR_LOCK and digest(S1/"verification.json")==ANCHOR_CHECK,"Stage 1 seals")
    verification=dict(benchmark_manifest_sha256=ANCHOR_LOCK,stage1_verification_sha256=ANCHOR_CHECK,
                      stage1_summary_sha256=digest(S1/"summary.json"),bridge_check_sha256=bridge_checks(),scales={})
    if not preview:
        compare(verify_stage1(False),read(S1/"verification.json"),"Stage 1 full independent recomputation")
    panels={"135m":{t:join(S1,t,False) for t in TASKS}}
    forced={}
    manifest=read(SHARED/"manifest.json")
    for scale in SCALES[1:]:
        d=STORE/scale
        if preview and not (d/"run_identity.json").exists():
            continue
        ident=read(d/"run_identity.json")
        tok,meta=gguf_tokenizer(SHARED/manifest["models"][scale]["path"])
        @lru_cache(maxsize=8192)
        def ids(s):
            return tok.encode(s,add_special_tokens=False).ids
        count=lambda s:len(ids(s))
        t2=read(LOCK/"T2_test.json")
        good=sum(Counter(ids(t2[i]["text"]))==Counter(ids(t2[j]["text"])) for i,j in groups(t2,"pair"))
        compare(read(d/"tokenizer_audit.json"),dict(pairs=64,equal_token_id_multisets=good),scale+" T2 BPE")
        panels[scale]={}; audits={}; primary={}; extra={}; ea={}
        for task in TASKS:
            if preview and not (d/f"{task}_complete.json").exists():
                continue
            primary[task],audits[task]=check_primary(d,task,ident,tok,meta,count)
            extras=task!="T2" and (not preview or (d/"extras"/f"{task}_complete.json").exists())
            if extras:
                e=read(d/"extras"/"run_identity.json")
                require(e["lock"]==ANCHOR_LOCK and e["primary_run_sha256"]==digest(d/"run_identity.json") and
                        e["dim"]==ident["runtime"]["dim"] and e["model"]==ident["backend"] and e["budgets"]==[0,12,32],
                        scale+": extras identity")
                extra[task],ea[task]=check_extra(d/"extras",task,e,tok,meta,count)
            panels[scale][task]=join(d,task,extras)
        verification["scales"][scale]=dict(tasks=audits,extras=ea,t2_tokenizer_equivalent_pairs=good)
        if not preview or (d/"forced"/"summary.json").exists():
            forced[scale]=verify_forced(d,tok,panels[scale])
        if not preview:
            compare(read(d/"summary.json"),{"identity":ident,"tasks":primary},scale+" primary summary")
            compare(read(d/"extras"/"summary.json"),{"identity":e,"tasks":extra},scale+" extra summary")
            verification["scales"][scale]["runtime"]=check_runtime(scale,ident,manifest)
    analysis=analyze(panels)
    analysis["forced_diagnostic"]=forced
    analysis["training_scores"]={scale:{t:scores(join(S1 if scale=="135m" else STORE/scale,t,
        t!="T2" and ("m1_early" in rs[0]["arms"] or "explore_locked_0" in rs[0]["arms"]),"train"))
        for t,rs in tasks.items()} for scale,tasks in panels.items()}
    print("checked panels:",{s:list(t) for s,t in panels.items()},"T2 gates:",analysis["gate"],flush=True)
    if preview:
        return analysis
    verification["anchor135_gpu"]=verify_anchor()
    analysis["gpu_anchor_sensitivity"]=gpu_anchor_sensitivity(panels)
    put(STORE/"analysis.json",analysis)
    verification["passed"]=True
    verification["all_experiment_files_sha256"]={
        p.relative_to(STORE).as_posix():digest(p) for p in sorted(STORE.rglob("*")) if p.is_file()
        and p!=STORE/"verification.json" and (p.relative_to(STORE).parts[0] in {"2b","4b","bridge_gate"}
        or p==STORE/"analysis.json" or (p.relative_to(STORE).parts[0]=="anchor135_gpu" and
        ("conversion" not in p.relative_to(STORE).parts or p.name=="manifest.json")))}
    verification["checker_sha256"]=digest(Path(__file__))
    put(STORE/"verification.json",verification)
    return analysis


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preview",action="store_true",help="Verify available completed panels in memory; no writes")
    main(ap.parse_args().preview)
