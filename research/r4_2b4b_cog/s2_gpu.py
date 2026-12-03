"""One GPU, one resident model. The pinned native ABI gets one decode per prefill."""
import argparse
from collections import Counter
import hashlib
import re
import sys
import time

from scoring import ROOT, LOCK, RESULTS, TASKS, get, put, sha, verify_lock, np
from eval_adapter import _GGUFBackend, GGUF_BRIDGE_PATH

OUT=ROOT/"results_stage2"
SHARED=GGUF_BRIDGE_PATH.parent


class WholeBridge:
    def __init__(self, raw):
        self.raw=raw
        self.calls=Counter()
        self.longest=0

    def __getattr__(self,name):
        return getattr(self.raw,name)

    def forward(self, *, tokens=None, embd=None, text=None, return_hidden=False):
        b=self.raw
        if sum(x is not None for x in (tokens,embd,text))!=1:
            raise ValueError("Exactly one input representation required")
        if text is not None:
            tokens=b.tokenize(text)
        soft=embd is not None
        a=np.ascontiguousarray(embd,dtype=np.float32) if soft else b._ids(tokens)
        if soft and (a.ndim!=2 or a.shape[1]!=b.dim or not np.isfinite(a).all()):
            raise ValueError("Bad continuous rows")
        if not (0<len(a)<=min(b.batch,b.ubatch)) or b.pos+len(a)>b.ctx:
            raise ValueError("Segment would require native subbatch splitting or overflow")
        z=np.empty(b.vocab_size,np.float32)
        h=np.empty(b.dim,np.float32) if return_hidden else None
        addr=a.ctypes.data
        if b.lib.r4_forward(b.h,None if soft else addr,addr if soft else None,len(a),z.ctypes.data,
                            h.ctypes.data if return_hidden else None):
            b.reset()
            b._err()
        self.calls["text" if not soft else "embd"]+=1
        self.calls["prefill" if b.pos==0 else "append"]+=1
        self.longest=max(self.longest,len(a))
        b.pos+=len(a)
        return (z,h) if return_hidden else z


def actual_shape_gate(b):
    ids=b.tokenize("This notebook entry has several quiet details about paper sizes and binding materials. "*4)
    assert 16<len(ids)<=b.ubatch
    e=b.token_embeddings(ids)
    def read(**kw):
        b.reset()
        return b.forward(**kw,return_hidden=True)
    z,h=read(tokens=ids)
    z2,h2=read(embd=e)
    z3,h3=read(tokens=ids)
    d=dict(slots=len(ids),logit=float(abs(z-z2).max()),hidden=float(abs(h-h2).max()),
           repeated_logit=float(abs(z-z3).max()),repeated_hidden=float(abs(h-h3).max()))
    assert all(v==0 for k,v in d.items() if k!="slots"),d
    return d


def replay_primary(backend, directory):
    from protocol import Head, torch, predict
    from run_eval import features
    audit={}
    for task in TASKS:
        rows=get(LOCK/f"{task}_test.json")
        recorded=get(directory/f"{task}_test_trials.json")["rows"]
        heads=torch.load(directory/f"{task}_heads.pt",map_location="cpu",weights_only=True)
        xs,meta=features(backend,rows,"GPU replay")
        assert [r["id"] for r in recorded]==[r["id"] for r in rows]
        assert meta==[r["slots_and_generation"] for r in recorded]
        maxdiff=0.
        for arm,state in heads.items():
            model=Head(torch.zeros((2,len(state["mu"]))))
            model.load_state_dict(state)
            p,z=predict(model.eval(),*xs[arm])
            expected=[r["arms"][arm] for r in recorded]
            assert p==[r["action"] for r in expected],(task,arm)
            diff=float(abs(np.array(z)-[r["decision_logit"] for r in expected]).max())
            assert diff<=1.e-5,(task,arm,diff)
            maxdiff=max(maxdiff,diff)
        audit[task]=dict(rows=len(rows),learned_arms=len(heads),actions=len(rows)*len(heads),
                         max_abs_decision_logit=maxdiff,all_generation_and_slots_equal=True)
    return audit


def run(scale,phase):
    from run_eval import evaluate_backend
    verify_lock()
    assert all(v["pass"] for v in get(OUT/"bridge_gate"/"verification.json").values())
    shared_manifest=get(SHARED/"manifest.json")
    m=shared_manifest["models"][scale]
    t=time.perf_counter()
    assert sha(SHARED/m["path"])==m["sha256"]
    assert (SHARED/"r4_llama.dll").is_file()
    from s2_rpc import RemoteBridge
    directory=OUT/scale
    directory.mkdir(exist_ok=True)
    gate_log=(OUT/"bridge_gate"/f"verify_{scale}.log").read_text(encoding="utf8",errors="replace")
    eos=sorted({int(x) for x in re.findall(r"print_info: EOG token\s+=\s+(\d+)",gate_log)})
    assert eos and 151645 in eos
    stamp=directory/"timings.json"
    times=get(stamp) if stamp.exists() else {}
    tload=time.perf_counter()
    with RemoteBridge(scale,ctx=256,batch=256,ubatch=256,kv="f16",log_path=directory/f"gpu_{phase}.log") as b:
        assert "3070" in b.device and b.dim==m["hidden_dim"]
        backend=_GGUFBackend(b,eos,False)
        times[phase+"_load_seconds"]=time.perf_counter()-tload
        gate=actual_shape_gate(b)
        put(directory/f"{phase}_batch_gate.json",gate)
        runtime=dict(device=b.device,dim=b.dim,model_sha256=m["sha256"],bridge_sha256=sha(GGUF_BRIDGE_PATH),
                     shim_sha256=sha(SHARED/"r4_llama.dll"),shared_manifest_sha256=sha(SHARED/"manifest.json"),
                     rpc_sha256=sha(ROOT/"s2_rpc.py"),
                     source_sha256=sha(ROOT/"s2_gpu.py"),eos_ids=eos,ctx=256,batch=256,ubatch=256,kv="f16",
                     native="one r4_forward call, one physical batch per prefill, one token per decode",
                     chat_template=False,system_prompt=False,tag=shared_manifest["runtime"]["tag"])
        t0=time.perf_counter()
        if phase=="primary":
            pairs={}
            for r in get(LOCK/"T2_test.json"):
                pairs.setdefault(r["pair"],[]).append(Counter(b.tokenize(r["text"])))
            put(directory/"tokenizer_audit.json",dict(pairs=len(pairs),equal_token_id_multisets=sum(a==c for a,c in pairs.values())))
            evaluate_backend(backend,directory,m["filename"],runtime)
        elif phase=="extras":
            from s2_extra import run_extras
            run_extras(backend,directory)
        else:
            from s2_extra import replay_extras
            rep=replay_primary(backend,directory)
            extra=replay_extras(backend,directory)
            put(directory/"gpu_replay.json",dict(pass_=True,primary=rep,extras=extra,**{"pass":True}))
        times[phase+"_seconds"]=time.perf_counter()-t0
        times[phase+"_physical_calls"]=dict(b.calls)
        times[phase+"_max_segment"]=b.longest
    times[phase+"_including_prechecks_load_close_seconds"]=time.perf_counter()-t
    put(stamp,times)
    print(scale,phase,times[phase+"_seconds"],"seconds; model closed",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scale",choices=["2b","4b"])
    p.add_argument("phase",choices=["primary","extras","replay"])
    args=p.parse_args()
    run(args.scale,args.phase)
