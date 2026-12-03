"""Control for pretrained lexical knowledge without a transformer forward pass."""

import numpy as np
import torch
from runtime_r3 import save_json
from semantic_data import make_rows


def score(rows,pred):
    return dict(accuracy=float(np.mean([r["y"]==p for r,p in zip(rows,pred)])),
                hvs=float(np.mean([r["actions"][p]["hvs"] for r,p in zip(rows,pred)])))


@torch.inference_mode()
def run_lexical(lm,tok):
    sets=[make_rows(k) for k in ("train","dev","test")]
    weight=lm.get_input_embeddings().weight
    sentences=sorted({r["text"] for rs in sets for r in rs})
    wordids=[torch.tensor(tok.encode(s,add_special_tokens=False)) for s in sentences]
    perm=torch.randperm(len(weight),generator=torch.Generator().manual_seed(435811))
    ans={}
    for arm in ("pretrained_embeddings","permuted_embeddings"):
        h=torch.stack([weight[t if arm=="pretrained_embeddings" else perm[t]].mean(0)
                       for t in wordids]).double()
        ix={s:i for i,s in enumerate(sentences)}
        outputs_by_lambda=[]
        for lam in (.01,1.,10.):
            outputs=[np.zeros(len(r)) for r in sets]
            for state in (0,1):
                tr=[r for r in sets[0] if r["state"]==state]
                x=h[[ix[r["text"]] for r in tr]]
                mu=x.mean(0)
                x=x-mu
                scale=(x.square().sum(1).mean()).clamp_min(1e-12).sqrt()
                x=x/scale
                y=torch.tensor([2*r["y"]-1 for r in tr],dtype=torch.float64)
                beta=x.T@torch.linalg.solve(x@x.T+torch.eye(len(x),dtype=x.dtype)*lam,y-y.mean())
                for i,rows in enumerate(sets):
                    at=[j for j,r in enumerate(rows) if r["state"]==state]
                    xq=(h[[ix[rows[j]["text"]] for j in at]]-mu)/scale
                    outputs[i][at]=(xq@beta+y.mean()).numpy()
            outputs_by_lambda.append((score(sets[1],(outputs[1]>0).astype(int)),lam,outputs))
        dev,lam,outputs=max(outputs_by_lambda,key=lambda p:(p[0]["accuracy"],p[0]["hvs"],-p[1]))
        test=sets[2]; pred=(outputs[2]>0).astype(int)
        blocks=[]
        for w in sorted({r["world"] for r in test}):
            indices=[i for i,r in enumerate(test) if r["world"]==w]
            blocks.append(dict(seed=w,**score([test[i] for i in indices],pred[indices])))
        ans[arm]=dict(test=score(test,pred),development=dev,ridge_lambda=lam,blocks=blocks,
                      predicted=pred.tolist())
    save_json("lexical.json",dict(method="Mean frozen token embedding, two body-specific linear heads, ridge by dev accuracy/HVS; no transformer or order features.",
                                  permuted="Same matrix with fixed permutation of token-to-row assignments.",
                                  learned_coefficients=2*(weight.shape[1]+1),lookup_bytes=weight.numel()*weight.element_size(),arms=ans))
