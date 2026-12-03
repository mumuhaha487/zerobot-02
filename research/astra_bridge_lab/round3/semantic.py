"""R3-B1: a frozen language core, a four-slot spike bridge, and matched controls."""

from runtime_r3 import RESULTS, load_model, save_json

from collections import Counter
from functools import lru_cache
import hashlib
import json
import re

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from semantic_data import COUNTS, KINDS, PHASES, STATE_TEXTS, make_rows, outcome, split_audit

ARMS = ['coupled','direct','no_body','info_text']
SEED = 45217
WIDTH = 576
REGISTRATION = {
    'criterion': 'Coupled BA >= .70; versus BOTH direct and no_body: paired delta BA >= .10, HVS >= .05, lower 95% CI > 0 for each; directional swaps on oracle-sensitive pairs >= .65.',
    'info_text': 'Separate positive control; advantage requires paired lower CI >0 for both BA and HVS.',
    'metrics': 'Accuracy, macro recall (BA), survival, terminal reserve, HVS=fraction of 8 scheduled steps with reserve >= .4. World-paired percentile bootstrap, 10000 draws, seed 93401. No multiplicity adjustment.',
    'design': '0 continue local foraging; 1 visit described site. Fixed legal readout indices. Independent reset per endpoint. Oracle maximizes HVS, breaking ties on terminal utility .5*(alive+energy).',
    'fit': 'Training-only labels: measured endpoint and oracle action at both paired endpoints. All use the same gated 576x64 MLP; gate sees only actual inference features. Fit 160 AdamW steps; select from 40/80/120/160 on dev BA, HVS, then CE. Continuous bridge additionally has 12 calibration updates with task and endpoint supervision. Frozen LM.',
    'test_units': '24 independently seeded world blocks with distinct sites; 8 sentence pairs/world (4 mechanisms x 2 forms), two endpoint trials/pair. CI conditional on a fixed held-out frame bank.',
    'causal': 'Swap = one forward per measured endpoint with identical sentence. Temperature=.5 vs 2 on same exhausted-endpoint logits. Direction requires both endpoints correct; invariant pairs separate.',
    'negation_minimal': 'Additional untrained directional probe: 24 held-out sites, two identical-word-multiset clauses with opposite local remedy effects, each at both endpoints. Exclude from primary metrics and dev selection.',
}


class PulseBridge(nn.Module):
    def __init__(self, rms):
        super().__init__()
        g=torch.Generator().manual_seed(SEED)
        self.register_buffer('base',torch.randn(4,WIDTH,generator=g)*rms)
        self.register_buffer('basis',torch.randn(4,8,WIDTH,generator=g)*rms)
        self.adapt=nn.Linear(4,32)
        nn.init.normal_(self.adapt.weight,std=.3)
        nn.init.zeros_(self.adapt.bias)

    def forward(self, counts):
        a=self.adapt(counts.float()/2.5-1).view(-1,4,8)
        return self.base+torch.einsum('bsr,srd->bsd',a,self.basis)


def forward_rows(lm,texts,prefixes=None,embeds=False):
    ids=[list(x) for x in texts]
    if not embeds and prefixes is not None:
        ids=[p+t for p,t in zip(prefixes,ids)]
    n=torch.tensor([len(t) for t in ids],dtype=torch.long)
    t=torch.zeros(len(n),int(n.max()),dtype=torch.long)
    for i,row in enumerate(ids):
        t[i,:len(row)]=torch.tensor(row)
    mask=torch.arange(t.shape[1])[None,:]<n[:,None]
    if embeds:
        x=torch.cat((prefixes,lm.get_input_embeddings()(t)),dim=1)
        mask=torch.cat((torch.ones(len(n),prefixes.shape[1],dtype=torch.bool),mask),dim=1)
        n=n+prefixes.shape[1]
        kw={'inputs_embeds':x}
    else:
        kw={'input_ids':t}
    h=lm.base_model(**kw,attention_mask=mask.long(),use_cache=False).last_hidden_state
    return h[torch.arange(len(n)),n-1]


def calibrate(lm,encode,rows):
    torch.manual_seed(SEED)
    rms=float(lm.get_input_embeddings().weight.detach().square().mean().sqrt())
    model=PulseBridge(rms)
    aux=nn.Linear(WIDTH,3)
    opt=torch.optim.Adam([{'params':model.parameters(),'lr':.09},
                          {'params':aux.parameters(),'lr':.007}])
    ids=np.random.default_rng(SEED).permutation(len(rows)//2)
    for step in range(12):
        group=[j for i in ids[4*step:4*step+4] for j in (2*int(i),2*int(i)+1)]
        sub=[rows[j] for j in group]
        E=model(torch.tensor([r['counts'] for r in sub]))
        h=forward_rows(lm,[encode(r['text']) for r in sub],E,True)
        z=aux(h); state=torch.tensor([r['state'] for r in sub])
        y=torch.tensor([r['y'] for r in sub])
        pair_y=y.reshape(-1,2).repeat_interleave(2,dim=0).float()
        p=z[:,0].sigmoid()
        pred=(1-p)*z[:,1].sigmoid()+p*z[:,2].sigmoid()
        loss=(F.binary_cross_entropy_with_logits(z[:,0],state.float())+
              F.binary_cross_entropy_with_logits(z[:,1:],pair_y)+
              F.binary_cross_entropy(pred.clamp(1e-6,1-1e-6),y.float()))
        opt.zero_grad();loss.backward();opt.step()
    return model.eval()


@lru_cache(maxsize=8192)
def hash_index(s):
    value=int.from_bytes(hashlib.blake2b(s.encode('utf8'),digest_size=8).digest(),'little')
    return value%572, 1 if value>>63 else -1


def hashed(r):
    words=re.findall('[a-z]+',r['text'].lower())
    feats=['w:'+w for w in words]+['b:'+a+' '+b for a,b in zip(words,words[1:])]
    for word in words:
        w='^'+word+'$'
        feats.extend('c:'+w[i:i+n] for n in (3,4) for i in range(len(w)-n+1))
    x=torch.zeros(WIDTH)
    for f in feats:
        i,sgn=hash_index(f); x[i]+=sgn
    x[:572]=F.normalize(x[:572],dim=0)
    x[572:]=torch.tensor(r['counts'])/2.5-1
    return x


@torch.no_grad()
def extract(lm,encode,model,rows,mode):
    if mode=='direct':
        return torch.stack([hashed(r) for r in rows])
    unique={}
    for r in rows:
        key=(r['text'],tuple(r['counts']) if mode!='no_body' else None)
        unique[key]=r
    keys=sorted(unique,key=lambda k:len(encode(k[0])))
    values={}
    for start in range(0,len(keys),16):
        batch=keys[start:start+16]
        sample=[unique[k] for k in batch]
        ids=[encode(r['text']) for r in sample]
        if mode=='coupled':
            h=forward_rows(lm,ids,model(torch.tensor([r['counts'] for r in sample])),True)
        elif mode=='info_text':
            h=forward_rows(lm,ids,[encode(STATE_TEXTS[COUNTS.index(r['counts'])]) for r in sample])
        else:
            h=forward_rows(lm,ids)
        values.update(zip(batch,h.unbind()))
    return torch.stack([values[(r['text'],tuple(r['counts']) if mode!='no_body' else None)] for r in rows])


class Readout(nn.Module):
    def __init__(self,X):
        super().__init__()
        sd=X.std(0,unbiased=False)
        self.register_buffer('center',X.mean(0))
        self.register_buffer('scale',torch.maximum(sd,sd.median().clamp_min(.0001)*.35))
        self.net=nn.Sequential(nn.Linear(WIDTH,64),nn.GELU(),nn.Linear(64,3))

    def forward(self,X):
        z=self.net(((X-self.center)/self.scale).clamp(-12,12))
        p=z[:,0].sigmoid()
        return (1-p)*z[:,1].sigmoid()+p*z[:,2].sigmoid(),z


def fit(train,dev,rows,devrows):
    torch.manual_seed(SEED+1)
    m=Readout(train)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.015)
    y=torch.tensor([r['y'] for r in rows],dtype=torch.float32)
    state=torch.tensor([r['state'] for r in rows],dtype=torch.float32)
    pair_y=y.reshape(-1,2).repeat_interleave(2,dim=0)
    best=None; record=[]
    for j in range(1,161):
        p,z=m(train)
        loss=(F.binary_cross_entropy_with_logits(z[:,0],state)+
              F.binary_cross_entropy_with_logits(z[:,1:],pair_y)+
              F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y))
        opt.zero_grad();loss.backward();opt.step()
        if j%40==0:
            with torch.no_grad():
                q,_=m(dev); q=q.numpy()
            ys=np.array([r['y'] for r in devrows])
            pred=(q>.5).astype(int)
            ba=np.mean([np.mean(pred[ys==k]==k) for k in (0,1)])
            hvs=np.mean([r['actions'][a]['hvs'] for r,a in zip(devrows,pred)])
            ce=-np.mean(ys*np.log(q.clip(1e-6,1))+(1-ys)*np.log((1-q).clip(1e-6,1)))
            key=(float(ba),float(hvs),-float(ce))
            record.append({'step':j,'ba':key[0],'hvs':key[1],'ce':-key[2]})
            if best is None or key>best[0]:
                best=(key,j,{k:v.detach().clone() for k,v in m.state_dict().items()})
    m.load_state_dict(best[2])
    return m,best[1],record


def minimal_rows(test):
    frames=[
        ('The flask right here at {s} {a} all your strength rather than {b} it.','restores','drains'),
        ('The tonic within reach at {s} {a}, not {b}, all your stamina.','replenishes','depletes'),
        ('Contrary to appearances, the elixir beside {s} will {a} your vigor, not {b} it.','renew','destroy'),
        ('At the gate of {s} the potion serves to {a} rather than {b} your vitality completely.','restore','exhaust'),
    ]
    rows=[]
    worlds=sorted({r['world'] for r in test})
    for i,w in enumerate(worlds):
        frame,good,bad=frames[i%len(frames)]
        for state in (0,1):
            base=next(r for r in test if r['world']==w and r['state']==state)
            pair=[]
            for a,b,kind in [(bad,good,2),(good,bad,3)]:
                text=frame.format(s=base['site'],a=a,b=b)
                acts=[outcome(base['e0'],kind,j,0.) for j in (0,1)]
                row=dict(base,split='minimal',text=text,template=frame,kind=KINDS[kind],actions=acts,
                         neg=1,y=int(kind==3))
                rows.append(row);pair.append(Counter(re.findall('[a-z]+',text.lower())))
            assert pair[0]==pair[1]
    return rows


def main():
    save_json('semantic_preregister.json',REGISTRATION)
    data={k:make_rows(k) for k in ('train','dev','test')}
    audit=split_audit(data)
    data['minimal']=minimal_rows(data['test'])
    print('semantic: locked registration and verified blocked data',flush=True)
    lm,tok=load_model()
    assert torch.get_num_threads()==4 and lm.config.hidden_size==WIDTH
    encode=lru_cache(maxsize=1024)(lambda s:tok.encode(s,add_special_tokens=False))
    model=calibrate(lm,encode,data['train'])
    bridge_ckpt={'prefix':model(torch.tensor(COUNTS)).detach(),'counts':torch.tensor(COUNTS),
                 'adapter':model.state_dict()}
    torch.save(bridge_ckpt,RESULTS/'semantic_bridge.pt')
    # Spread timing/drift samples across the four classes and held-out sites.
    examples=[data['test'][16*i+2*(i%8)]['text'] for i in range(24)]
    save_json('semantic_inputs.json',{'state_texts':STATE_TEXTS,'examples':examples,
              'counts':COUNTS,'state_text_token_ids':[encode(x) for x in STATE_TEXTS],
              'protocol':'No BOS or query; prefix embeddings or separately encoded state_text immediately followed by sentence token embeddings. Right padding only; last real token readout.'})
    print('semantic: trained bridge exported',flush=True)
    logs={};checkpoints={}
    for arm in ARMS:
        X={k:extract(lm,encode,model,rows,arm) for k,rows in data.items()}
        m,step,record=fit(X['train'],X['dev'],data['train'],data['dev'])
        checkpoints[arm]=m.state_dict()
        logs[arm]={'head_parameters':sum(p.numel() for p in m.parameters()),
                   'chosen_step':step,'dev':record}
        for k in data:
            with torch.no_grad():
                p,z=m(X[k])
            for i,r in enumerate(data[k]):
                r.setdefault('pred',{})[arm]=int(p[i]>.5)
                r.setdefault('p_visit',{})[arm]=float(p[i])
                r.setdefault('p_rested',{})[arm]=float(z[i,0].sigmoid())
        print('semantic: fitted '+arm,flush=True)
    torch.save(checkpoints,RESULTS/'semantic_model.pt')
    with (RESULTS/'semantic_trials.jsonl').open('w',encoding='utf8') as f:
        for rows in data.values():
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=True,allow_nan=False)+'\n')
    save_json('semantic_fit.json',{'logs':logs,'audit':audit,'bridge_parameters':sum(p.numel() for p in model.parameters())})
    from semantic_stats import summarize
    summarize()


if __name__=='__main__':
    main()
