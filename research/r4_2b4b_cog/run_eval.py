"""CPU Stage 1 CLI; authorized Stage 2 can reuse evaluate_backend."""
import os
if __name__=="__main__":
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    from eval_adapter import _cpu_environment
    _cpu_environment()
import platform
import time
from pathlib import Path

from scoring import (ROOT, LOCK, RESULTS, MODEL, SEED, TASKS, np, action_values, get, groups,
                     oracle, paired_ci, put, score, sha, verify_lock)
from protocol import (ARMS, BATCH, LEX_DIM, PHASE_RULES, STEPS, THOUGHT_TOKENS, WIDTH, Public,
                      fit, lexical, predict, prompt, torch)


def features(backend, rs, stage):
    ps=[Public.take(r) for r in rs]
    task=ps[0].task
    cache={}
    def extract(strings,thought=False):
        missing=sorted({s for s in strings if (thought,s) not in cache})
        for i in range(0,len(missing),BATCH*4):
            batch=missing[i:i+BATCH*4]
            if thought:
                out=backend.generate_batch(batch,THOUGHT_TOKENS,batch_size=BATCH,return_hidden=True)
            else:
                out=backend.extract_batch(batch,batch_size=BATCH,return_logits=False)
            for s,item in zip(batch,out,strict=True):
                if item.hidden is None or not np.isfinite(item.hidden).all():
                    raise ValueError("Missing or nonfinite backend features")
                cache[thought,s]=item
        return [cache[thought,s] for s in strings]
    base=extract([prompt(p,False) for p in ps])
    with_body=[prompt(p,True) for p in ps]
    text=extract(with_body)
    h=np.stack([f.hidden for f in base])
    hb=np.stack([f.hidden for f in text])
    b=np.array([r.body for r in ps],dtype=np.float32)
    b0=np.zeros_like(b)
    if task=="T2":  # The four fixed nuisance constants carry zero information.
        b=b0
    feats={"body_only":(np.zeros((len(ps),1),dtype=np.float32),b),
           "bow_body":(np.stack([lexical(p.text) for p in ps]),b),
           "lm_no_body":(h,b0),"lm_fusion":(h,b),"lm_text":(hb,b0)}
    meta=[dict(plain_slots=f.kv_tokens,text_slots=q.kv_tokens,
               text_extra_slots=q.kv_tokens-f.kv_tokens) for f,q in zip(base,text)]
    if task=="T4":
        short=extract(with_body,True)
        feats["thought_zero"]=(hb,b0)
        feats["thought_short"]=(np.stack([f.hidden for f in short]),b0)
        for item,t,q in zip(meta,short,text,strict=True):
            assert t.prompt_tokens==q.kv_tokens and 0<t.generated_tokens<=THOUGHT_TOKENS
            item.update(thought=t.text,thought_ids=list(t.token_ids),generated_tokens=t.generated_tokens,
                        thought_slots=t.kv_tokens)
    print(f"{task} {stage}: {len(ps)} trials, {len(cache)} distinct forwards/continuations",flush=True)
    return feats,meta


def ba_delta(rows, pa, pb):
    y=np.array([r["label"] for r in rows])
    d=(np.asarray(pa)==y).astype(float)-(np.asarray(pb)==y)
    blocks=list(groups(rows,lambda r:r["block"]).values())
    ix=np.random.default_rng(SEED).integers(len(blocks),size=(10000,len(blocks)))
    def strata(c):
        s=np.array([d[j][y[j]==c].sum() for j in blocks])
        n=np.array([(y[j]==c).sum() for j in blocks])
        return s.sum()/n.sum(),s[ix].sum(1)/n[ix].sum(1)
    a,b=strata(0),strata(1)
    lo,hi=np.quantile((a[1]+b[1])/2,[.025,.975])
    return dict(mean=float((a[0]+b[0])/2),lo=float(lo),hi=float(hi))


def contrasts(rows,preds):
    out={}
    for a,b in [("lm_fusion","lm_no_body"),("lm_fusion","lm_text"),("lm_fusion","bow_body"),
                ("thought_short","thought_zero")]:
        if a in preds:
            out[a+"-minus-"+b]=dict(ba=ba_delta(rows,preds[a],preds[b]),
                 utility=paired_ci(rows,action_values(rows,preds[a])-action_values(rows,preds[b])))
    return out


def run_task(backend, task, directory, digest):
    tr=get(LOCK/f"{task}_train.json")
    train,train_meta=features(backend,tr,"train")
    y=[r["label"] for r in tr]
    heads={arm:fit(*train[arm],y) for arm in ARMS}
    if task=="T4":
        # Same weights, trained equally on both readout positions.
        x,b=(np.concatenate([train["thought_zero"][i],train["thought_short"][i]]) for i in (0,1))
        heads["thought_zero"]=heads["thought_short"]=fit(x,b,y+y)
    head_path=directory/f"{task}_heads.pt"
    torch.save({k:h.state_dict() for k,h in heads.items()},head_path)
    te=get(LOCK/f"{task}_test.json")
    test,test_meta=features(backend,te,"test")
    summary={}
    for split,rs,views,meta in (("train",tr,train,train_meta),("test",te,test,test_meta)):
        preds={"oracle_"+v:oracle(rs,v) for v in ("full","no_body","no_language")}
        logits={}
        for arm,h in heads.items():
            preds[arm],logits[arm]=predict(h,*views[arm])
        rows=[]
        for i,r in enumerate(rs):
            arms={}
            for arm,p in preds.items():
                slots=(meta[i]["thought_slots"] if arm=="thought_short" else meta[i]["text_slots"]
                       if arm in ("lm_text","thought_zero") else meta[i]["plain_slots"]
                       if arm.startswith("lm_") else 0)
                arms[arm]=dict(action=p[i],correct=p[i]==r["label"],utility=r["utilities"][p[i]],
                               decision_logit=logits[arm][i] if arm in logits else None,kv_slots=slots)
            rows.append({k:r[k] for k in ("id","block","task","pair","text","body","label","utilities")} |
                        {"slots_and_generation":meta[i],"arms":arms})
        put(directory/f"{task}_{split}_trials.json",dict(lock=digest,split=split,rows=rows))
        if split=="test":
            summary=dict(arms={k:score(rs,p) for k,p in preds.items()},contrasts=contrasts(rs,preds),
                         mean_plain_slots=float(np.mean([m["plain_slots"] for m in meta])),
                         mean_text_extra_slots=float(np.mean([m["text_extra_slots"] for m in meta])),
                         fusion_extra_slots=0,head_sha256=sha(head_path),
                         head_parameters={a:sum(p.numel() for p in h.parameters()) for a,h in heads.items()})
            if task=="T4":
                counts=[m["generated_tokens"] for m in meta]
                summary.update(thought_mean_tokens=float(np.mean(counts)),thought_min_tokens=min(counts),
                               thought_max_tokens=max(counts))
            if task=="T2":
                summary["by_family"]={f:{a:score([rs[j] for j in ix],[p[j] for j in ix]) for a,p in preds.items()}
                                      for f,ix in groups(rs,lambda r:r["family"]).items()}
    return summary


def evaluate_backend(backend, directory, tag, runtime):
    directory=Path(directory).resolve()
    if not directory.is_relative_to(ROOT) or directory==ROOT or directory.is_relative_to(LOCK):
        raise ValueError("Results must be in a study output directory outside the data lock")
    digest=verify_lock()
    directory.mkdir(parents=True,exist_ok=True)
    ident={"lock":digest,"backend":tag,"runtime":runtime,"torch_threads":torch.get_num_threads(),
           "python":platform.python_version(),"numpy":np.__version__,"torch":str(torch.__version__),
           "readout_width":WIDTH,"fixed_train_steps":STEPS,"seed":SEED,"thought_limit":THOUGHT_TOKENS,
           "lexical_width":LEX_DIM,"decision_rules":PHASE_RULES}
    runfile=directory/"run_identity.json"
    if runfile.exists() and get(runfile)!=ident:
        raise RuntimeError("Different run identity: use a new directory")
    put(runfile,ident)
    out={}
    for task in TASKS:
        marker=directory/f"{task}_complete.json"
        if marker.exists():
            saved=get(marker)
            assert saved["identity"]==ident and all(sha(directory/k)==v for k,v in saved["sha256"].items())
            out[task]=saved["summary"]
            continue
        start=time.perf_counter()
        out[task]=run_task(backend,task,directory,digest)
        put(marker,dict(identity=ident,summary=out[task],seconds=time.perf_counter()-start,
                        sha256={task+s:sha(directory/(task+s)) for s in
                                ("_heads.pt","_train_trials.json","_test_trials.json")}))
        print(task,"scored",flush=True)
    put(directory/"summary.json",dict(identity=ident,tasks=out))
    return out


def main():
    from eval_adapter import SmolCPUBackend
    verify_lock()
    for name,h in get(LOCK/"manifest.json")["anchor_model_files"].items():
        if sha(MODEL/name)!=h:
            raise RuntimeError("Anchor cache changed: "+name)
    backend=SmolCPUBackend()
    assert torch.version.cuda is None and torch.get_num_threads()==4
    assert all(p.device.type=="cpu" and not p.requires_grad for p in backend.model.parameters())
    import transformers
    evaluate_backend(backend,RESULTS,"SmolLM2-135M",dict(device="cpu",dtype="float32",
                     transformers=transformers.__version__,frozen=True,
                     physical_parameters=backend.model.num_parameters(),batch=BATCH))


if __name__=="__main__":
    main()
