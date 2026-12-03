"""Train on the isolated 480-row payload; stop/choose on disjoint TRAIN frames only."""

import argparse
import importlib.metadata as md
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from runtime import ALPHA, Engine, LAST_LAYERS, MODEL, RANK, REV, SEED, digest, question, save_json

EPOCHS = 5
BATCH = 12
LR = .00018


def main(src,out):
    expected = {'train.jsonl','split.json','senses.json'}
    if {p.name for p in src.iterdir()} != expected:
        raise ValueError('expected isolated fit_input with only the three preregistered files')
    hashes = {name:digest(src/name) for name in sorted(expected)}
    canonical = json.loads((Path(__file__).with_name('train_lock.json')).read_bytes())
    if hashes!=canonical:
        raise ValueError('fit payload SHA-256 mismatch')
    samples = [json.loads(line) for line in (src/'train.jsonl').read_bytes().splitlines()]
    split = json.loads((src/'split.json').read_bytes())
    senses = json.loads((src/'senses.json').read_bytes())
    fit,val = split['fit'],split['validate']
    assert len(samples)==480 and len(fit)==360 and len(val)==120 and sorted(fit+val)==list(range(480))
    assert all(set(r)=={'text','y'} and type(r['y']) is int and 0<=r['y']<5 for r in samples)
    out.mkdir(exist_ok=False,parents=True)
    save_json(out/'senses.json',senses)
    e = Engine()
    e.attach()
    ids = [e.ids(question(r['text'],senses)) for r in samples]
    labels = torch.tensor([r['y'] for r in samples],device='cuda')
    params = [p for p in e.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=LR,weight_decay=0.)
    scaler = torch.amp.GradScaler('cuda',init_scale=128.)
    history = []

    @torch.no_grad()
    def validate():
        scores = torch.cat([e.logits([ids[i] for i in val[j:j+BATCH]]) for j in range(0,len(val),BATCH)])
        if not torch.isfinite(scores).all():
            raise ValueError('nonfinite validation logits')
        y = labels[val]
        return dict(correct=int((scores.argmax(1)==y).sum()), n=len(val), ce=float(F.cross_entropy(scores,y)))

    t = time.perf_counter()
    checkpoint = out/'adapter.safetensors'
    base = validate()
    best_key = (-base['correct'],base['ce'])
    best_epoch = 0
    save_file(e.adapter_state(),str(checkpoint))
    print('epoch 0',base,flush=True)
    stop_reason = 'epoch_cap'
    for epoch in range(1,EPOCHS+1):
        sample_order = list(fit)
        random.Random(SEED+epoch).shuffle(sample_order)
        total_ce = 0.
        skipped = 0
        for start in range(0,len(sample_order),BATCH):
            batch = sample_order[start:start+BATCH]
            opt.zero_grad(set_to_none=True)
            scores = e.logits([ids[i] for i in batch])
            loss = F.cross_entropy(scores,labels[batch])
            if not torch.isfinite(loss):
                raise ValueError('nonfinite training CE')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,max_norm=1.)
            previous = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped += int(scaler.get_scale()<previous)
            total_ce += float(loss.detach())*len(batch)
            if start//BATCH%10==9:
                print(f'epoch {epoch} {start+len(batch)}/360 mean_ce={total_ce/(start+len(batch)):.4f}', flush=True)
        v = validate()
        key = (-v['correct'],v['ce'])
        history.append(dict(epoch=epoch,train_ce=total_ce/len(fit),valid=v,skipped_steps=skipped,elapsed_s=time.perf_counter()-t))
        print(f'epoch {epoch}',history[-1],flush=True)
        if key < best_key:
            best_key,best_epoch = key,epoch
            save_file(e.adapter_state(),str(checkpoint))
        elif epoch>=2:
            stop_reason = 'no_fold_improvement'
            break
        if v['correct']==len(val) and v['ce']<=.05:
            stop_reason = 'fold_saturated'
            break
    e.load(checkpoint)
    reread = validate()
    if (-reread['correct'],reread['ce'])!=best_key:
        raise ValueError('selected adapter did not reproduce fold logits summary')
    versions = {k:md.version(k) for k in ('torch','transformers','safetensors','accelerate')}
    report = dict(model=MODEL, revision=REV, dtype='float16', base_params=e.base_n, base_trainable=0,
                  adapter_params=e.trainable_n, frozen_fraction=e.base_n/(e.trainable_n+e.base_n), rank=RANK,lora_alpha=ALPHA,
                  target=f'last {LAST_LAYERS} decoder layers: q_proj,v_proj', seed=SEED, fit_rows=len(fit),fold_rows=len(val),epochs_max=EPOCHS,
                  lr=LR,batch=BATCH,epoch_selection='maximum held-out TRAIN-frame correct count; break ties by lowest CE', best_epoch=best_epoch,
                  baseline=base,selected=reread,history=history,stop_reason=stop_reason,fit_payload_sha256=hashes,
                  frozen_adapter_sha256=digest(checkpoint),adapter_bytes=checkpoint.stat().st_size,choices=e.letters,
                  train_gpu_peak_alloc_bytes=torch.cuda.max_memory_allocated(),train_gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  seconds_excluding_model_loading=time.perf_counter()-t,gpu=torch.cuda.get_device_name(),versions=versions,
                  runner_sha256={k:digest(Path(__file__).with_name(k)) for k in ('train.py','runtime.py','train_lock.json')})
    save_json(out/'fit_seal.json',report)
    print('fit_seal',report['frozen_adapter_sha256'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    main(args.input,args.out)
