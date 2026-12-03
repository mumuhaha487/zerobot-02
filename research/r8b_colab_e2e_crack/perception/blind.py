"""Run sealed adapter inference without labels; measure native-language drift and single-request latency."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

from runtime import Engine, MODEL, REV, digest, question, save_json

EXPECTED = {'sense_requests.jsonl':'7b9832d214dcb68ea5136fb59f8ce7256be0f22e2ee580606fbe59a03090f05d',
            'action_requests.jsonl':'c9e5993883a49412e5b65f809b713c54b10f810e336402ccc896fcbd55490436'}
BATCH = 24


@torch.no_grad()
def neutral(e, corpus):
    out = {}
    for lang, samples in corpus.items():
        docs = []
        for s in samples:
            x = torch.tensor([e.tok.encode(s,add_special_tokens=False)],device='cuda')
            logits = e.model(x,use_cache=False).logits[0,:-1].contiguous()
            nll = float(F.cross_entropy(logits.float(),x[0,1:],reduction='sum'))
            docs.append(dict(text=s,n=x.numel()-1,nll=nll,logits_dtype=str(logits.dtype),
                             logits_sha256=sha256(logits.cpu().numpy().tobytes()).hexdigest()))
        count = sum(d['n'] for d in docs)
        out[lang] = dict(docs=docs,n=count,summed_nll=sum(d['nll'] for d in docs),ppl=math.exp(sum(d['nll'] for d in docs)/count))
    return out


def rank(x,p):
    return sorted(x)[math.ceil(len(x)*p)-1]


@torch.inference_mode()
def main(src, fit, out):
    if {p.name for p in src.iterdir()}!=set(EXPECTED) or {k:digest(src/k) for k in EXPECTED}!=EXPECTED:
        raise ValueError('blind manifest mismatch')
    out.mkdir(parents=True,exist_ok=False)
    seal = json.loads((fit/'fit_seal.json').read_bytes())
    if (digest(fit/'adapter.safetensors')!=seal['frozen_adapter_sha256'] or seal['model']!=MODEL or seal['revision']!=REV or
            digest(fit/'senses.json')!=seal['fit_payload_sha256']['senses.json']):
        raise ValueError('fit seal mismatch')
    e = Engine()
    np = Path(__file__).with_name('neutral.json')
    corpus = json.loads(np.read_bytes())
    e.tok.padding_side = 'right'
    base = neutral(e,corpus)
    e.attach()
    e.load(fit/'adapter.safetensors')
    e.model.requires_grad_(False)
    adapted = neutral(e,corpus)
    e.toggle(False)
    disabled = neutral(e,corpus)
    if base != disabled:
        raise RuntimeError('disabled path differs from pristine backbone on neutral documents')
    e.toggle(True)
    drift = dict(corpus_sha256=digest(np),pristine=base,enabled=adapted,disabled=disabled,
                 disabled_all_vocab_bit_identical=True,delta_ppl={lang:{'enabled':adapted[lang]['ppl']-base[lang]['ppl'],
                         'disabled':disabled[lang]['ppl']-base[lang]['ppl']} for lang in corpus})
    save_json(out/'ppl.json',drift)
    print('neutral PPL',drift['delta_ppl'],flush=True)
    senses = json.loads((fit/'senses.json').read_bytes())
    eval_meta = {}
    warmup_ids = None
    replay_one = []
    for name,target,is_sense,enabled in [('sense_requests.jsonl','readings.jsonl',True,True),
                                          ('action_requests.jsonl','actions.jsonl',False,True),
                                          ('sense_requests.jsonl','base_readings.jsonl',True,False)]:
        e.toggle(enabled)
        requests = [json.loads(line) for line in (src/name).read_bytes().splitlines()]
        ids = [e.ids(question(r['text'],senses) if is_sense else r['prompt']) for r in requests]
        if is_sense:
            assert all(set(r)=={'text','text_sha256'} and sha256(r['text'].encode()).hexdigest()==r['text_sha256'] for r in requests)
            warmup_ids = ids[:24]
        else:
            assert all(set(r)=={'text_sha256','allowed','horizon','prompt'} for r in requests)
        order = sorted(range(len(requests)),key=lambda i:len(ids[i]))
        wall = []
        torch.cuda.synchronize()
        t = time.perf_counter()
        with (out/target).open('w',encoding='utf-8',newline='\n') as f:
            for pos in range(0,len(order),BATCH):
                ii = order[pos:pos+BATCH]
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                z = e.logits([ids[i] for i in ii]).cpu().tolist()
                ms = (time.perf_counter()-t1)*1000
                wall.append(ms)
                for i,logits in zip(ii,z,strict=True):
                    r = requests[i]
                    assert all(math.isfinite(v) for v in logits)
                    common = {'text_sha256':r['text_sha256'],'tokens':len(ids[i]),'batch_size':len(ii),'batch_wall_ms':ms}
                    if is_sense:
                        row = dict(common,text=r['text'],predicted=max(range(5),key=logits.__getitem__),five_logits=logits)
                    else:
                        row = dict(common,allowed=r['allowed'],horizon=r['horizon'],logits=logits[:len(r['allowed'])])
                    f.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
                if pos//BATCH%15==14:
                    print(target,pos+len(ii),'/',len(requests),flush=True)
        eval_meta[target] = dict(n=len(requests),adapter_enabled=enabled,seconds=time.perf_counter()-t,batch_wall_ms_p50=rank(wall,.5),
                                 batch_wall_ms_p95=rank(wall,.95),sha256=digest(out/target))
    # Direct B=1 GPU wall time, separately from throughput-oriented batched reads.
    e.toggle(True)
    torch.cuda.synchronize()
    e.logits(warmup_ids[:1]); torch.cuda.synchronize()
    for seq in warmup_ids:
        t = time.perf_counter()
        z = e.logits([seq]).cpu().tolist()[0]
        dt = time.perf_counter()-t
        again = e.logits([seq]).cpu().tolist()[0]
        if z!=again:
            raise RuntimeError('B=1 repeated forward differs')
        replay_one.append(dict(tokens=len(seq),ms=1000*dt,max_repeat_error=0.))
    ds = [x['ms'] for x in replay_one]
    save_json(out/'blind_seal.json',dict(model=MODEL,revision=REV,fit_seal_sha256=digest(fit/'fit_seal.json'),
              adapter_sha256=digest(fit/'adapter.safetensors'),requests_sha256=EXPECTED,output=eval_meta,ppl_sha256=digest(out/'ppl.json'),
              peak_alloc_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),gpu=torch.cuda.get_device_name(),
              single_forward={'n':len(ds),'p50_ms':rank(ds,.5),'p95_ms':rank(ds,.95),'rows':replay_one},
              runner_sha256={k:digest(Path(__file__).with_name(k)) for k in ('blind.py','runtime.py','neutral.json')}))
    print('blind files sealed',eval_meta,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('input','fit','out'):
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    main(args.input,args.fit,args.out)
