"""Compare actual B1 interfaces on matched natural targets and warm batch-one prefill."""

import json
import math
import random
import time

from runtime_r3 import ROOT, RESULTS, REVISION, load_model, save_json

import numpy as np
import torch


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def ids(tok,s):
    return torch.tensor(tok.encode(s,add_special_tokens=False),dtype=torch.long)


def make(lm,tok,s,arm,state,prefix,code,meta):
    natural = ids(tok,s)
    if arm=="plain":
        return dict(input_ids=natural[None]),0,natural
    if arm=="text":
        if meta.get("text_join","separate_ids")=="concatenate":
            full=ids(tok,code[state]+meta.get("text_separator","")+s)
            # All scored conditional targets must be the same natural tokens.
            offset=len(full)-len(natural)
            if not torch.equal(full[offset+1:],natural[1:]):
                raise ValueError("joint tokenizer changed more than the first natural token")
        else:
            full=torch.cat([ids(tok,code[state]),natural])
            offset=len(full)-len(natural)
        return dict(input_ids=full[None]),offset,natural
    e=torch.cat([prefix[state],lm.get_input_embeddings()(natural)],0)[None]
    kw=dict(inputs_embeds=e)
    if arm=="masked":
        att=torch.ones(e.shape[:2],dtype=torch.long)
        att[:,:prefix.shape[1]]=0
        kw["attention_mask"]=att
    return kw,prefix.shape[1],natural


def summaries(rows):
    out={}
    for domain,arm,state in sorted({(r["domain"],r["arm"],r["state"]) for r in rows}):
        rs=[r for r in rows if (r["domain"],r["arm"],r["state"])==(domain,arm,state)]
        n=sum(r["n"] for r in rs)
        kl,b,alt=[sum(r[k] for r in rs)/n for k in ("kl","base_nll","nll")]
        out[f"{domain}/{arm}/{state}"]=dict(n=n,kl=kl,base_ppl=math.exp(b),ppl=math.exp(alt),
                                           ratio=math.exp(alt-b),mean_extra_slots=float(np.mean([r["extra_slots"] for r in rs])))
    return out


@torch.inference_mode()
def main():
    lm,tok=load_model()
    from lexical_control import run_lexical
    run_lexical(lm,tok)
    meta=read(RESULTS/"semantic_inputs.json")
    code=meta["state_texts"]
    examples=meta["examples"][:12]
    if not all(isinstance(s,str) for s in examples):
        examples=[s["text"] for s in examples]
    assert len(set(examples))>=12
    prefix=torch.load(RESULTS/"semantic_bridge.pt",map_location="cpu",weights_only=True)["prefix"].float()
    assert prefix.shape==(2,4,lm.config.hidden_size) and len(code)==2
    corpus=read(ROOT/"neutral.json")
    corpus["heldout"]=examples
    rows=[]
    for domain,ss in corpus.items():
        for index,s in enumerate(ss):
            kw,_,y=make(lm,tok,s,"plain",0,prefix,code,meta)
            base=lm(**kw,use_cache=False).logits[0,:-1].double().log_softmax(-1)
            p=base.exp()
            bn=-base.gather(1,y[1:,None]).sum().item()
            for state in range(2):
                for arm in ("continuous","text","masked"):
                    kw,n,yy=make(lm,tok,s,arm,state,prefix,code,meta)
                    assert torch.equal(yy,y)
                    lq=lm(**kw,use_cache=False).logits[0,n:-1].double().log_softmax(-1)
                    kl=(p*(base-lq)).sum().item()
                    alt=-lq.gather(1,y[1:,None]).sum().item()
                    rows.append(dict(domain=domain,item=index,state=state,arm=arm,n=len(y)-1,
                                     extra_slots=n,kl=kl,nll=alt,base_nll=bn))
    agg=summaries(rows)
    assert all(abs(v["kl"])<1e-5 and abs(v["ratio"]-1)<1e-5 for k,v in agg.items() if "/masked/" in k)
    save_json("language.json",dict(revision=REVISION,rows=rows,summary=agg,state_texts=code,
                                  examples=examples,unit="natural targets 1..end, nats/token; frozen FP32 LM, float64 KL; paired original texts"))
    rng=random.Random(83021)
    raw=[]
    for rep in range(3):
        tasks=[(i,state,arm) for i in range(len(examples)) for state in range(2)
               for arm in ("plain","continuous","text")]
        rng.shuffle(tasks)
        for i,state,arm in tasks:
            start=time.perf_counter_ns()
            kw,n,yy=make(lm,tok,examples[i],arm,state,prefix,code,meta)
            o=lm(**kw,use_cache=True,logits_to_keep=1)
            nxt=o.logits[0,-1].argmax().item()
            ms=(time.perf_counter_ns()-start)/1e6
            if rep:
                raw.append(dict(arm=arm,state=state,item=i,slots=n+len(yy),ttft_ms=ms,token=nxt))
    stats={}
    for arm in ("plain","continuous","text"):
        batch=[r for r in raw if r["arm"]==arm]
        v=[r["ttft_ms"] for r in batch]
        stats[arm]=dict(n=len(v),p50=float(np.percentile(v,50)),p95=float(np.percentile(v,95)),
                        mean_slots=float(np.mean([r["slots"] for r in batch])))
    kbytes=4*2*lm.config.num_hidden_layers*lm.config.num_key_value_heads*lm.config.head_dim
    save_json("language_timing.json",dict(stats=stats,raw=raw,bytes_per_slot=kbytes,
                                         clock="tokenization to first next-token argmax; fresh KV, B=1, hot, interleaved, including body-prefix lookup, excluding spike simulation"))
    print("Language audit:",stats,flush=True)


if __name__=="__main__":
    main()
