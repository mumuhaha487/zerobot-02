"""Independent whole-panel GPU replay of the extra arms; no encoder or fitting helpers."""
import argparse
import hashlib
import re
import sys
import time
from scoring import LOCK, get, put, sha, np
from s2_gpu import OUT, SHARED, WholeBridge, actual_shape_gate


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype="<f4").tobytes()).hexdigest()


def run(scale):
    sys.path.insert(0,str(SHARED))
    from gguf_gpu_bridge import GGUFBridge
    folder=OUT/scale
    ex=folder/"extras"
    identity=get(folder/"run_identity.json")
    assert sha(LOCK/"manifest.json")==identity["lock"]
    eos=set(identity["runtime"]["eos_ids"])
    assert (SHARED/"r4_llama.dll").is_file()
    start=time.perf_counter()
    proof={}
    with GGUFBridge(scale,ctx=256,batch=256,ubatch=256,kv="f16",
                    log_path=ex/"gpu_full_repeat.log") as raw:
        b=WholeBridge(raw)
        gate=actual_shape_gate(b)
        for task in ("T1","T3","T4"):
            locked=get(LOCK/f"{task}_test.json")
            data=get(ex/f"{task}_test_trials.json")["rows"]
            assert len(locked)==len(data)
            verified=0
            if task in ("T1","T3"):
                w=np.load(ex/f"{task}_basis.npy",allow_pickle=False)
                for r,record in zip(locked,data):
                    assert r["id"]==record["id"]
                    answer=record["arms"]["m1_early"]
                    ids=b.tokenize(r["text"])
                    signal=np.asarray(r["body"],dtype=np.float32)*2-1
                    prefix=np.ascontiguousarray(w[0]+w[1]*signal[:,None],dtype=np.float32)
                    assert fingerprint(prefix)==answer["prefix_sha256"]
                    b.reset()
                    _,h=b.forward(embd=np.vstack([prefix,b.token_embeddings(ids)]),return_hidden=True)
                    assert b.pos==answer["kv_slots"]==len(ids)+4
                    assert fingerprint(h)==answer["hidden_sha256"],r["id"]
                    verified+=1
            else:
                for r,record in zip(locked,data):
                    assert r["id"]==record["id"]
                    obs=f"Energy: {round(r['body'][0]*100)} points.\n"+r["text"]
                    for fmt,tail in (("locked","\nCheck mark, route, total cost, points left. Scratch:"),
                                     ("check","\nCheck:")):
                        ids=b.tokenize(obs+tail)
                        b.reset()
                        z,h=b.forward(tokens=ids,return_hidden=True)
                        got=[]
                        for cap in (0,12,32):
                            while len(got)<cap and (not got or got[-1] not in eos):
                                got.append(int(np.argmax(z)))
                                if len(got)==cap or got[-1] in eos:
                                    z,h=b.forward(tokens=got[-1:],return_hidden=True)
                                else:
                                    z=b.forward(tokens=got[-1:])
                            answer=record["arms"][f"explore_{fmt}_{cap}"]
                            assert got==answer["thought_ids"] and fingerprint(h)==answer["hidden_sha256"],r["id"]
                            assert b.pos==answer["kv_slots"]==len(ids)+len(got)
                            assert answer["thought"]==(b.detokenize(got) if got else "")
                            verified+=1
            proof[task]=dict(trials=len(data),arm_endpoints_exact=verified)
            print(scale,"additional full GPU replay",task,proof[task],flush=True)
    put(ex/"full_gpu_replay.json",dict(passed=True,lock=identity["lock"],source_sha256=sha(OUT.parent/"s2_recheck.py"),
                                       tasks=proof,batch_gate=gate,seconds=time.perf_counter()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scale",choices=("2b","4b"))
    run(p.parse_args().scale)
