"""Pre-fit public views, estimator and decision rules. Only Public reaches features."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import re

from scoring import SEED, np
import torch
from torch import nn

torch.set_num_threads(4)
STEPS = 100
WIDTH = 48
LEX_DIM = 576
THOUGHT_TOKENS = 12
BATCH = 12
ARMS = ("bow_body", "body_only", "lm_no_body", "lm_fusion", "lm_text")
PHASE_RULES = {
    "T1": "Full-minus-no-body HVS >= .06; full-minus-no-language >= .10; both oracle paired lower CI > 0. For a learned bridge report paired HVS delta vs no-body and text, correct flips and false flips.",
    "T2": "Primary order measure is pair exact. A scale gain requires >= 10 percentage points vs the preceding anchor and paired block 95% CI lower > 0.",
    "T3": "Compare fusion-minus-text BA with paired block CI; report exact state information, additional logical KV slots and no-LM baselines.",
    "T4": "Short-generation gain requires paired block BA delta lower CI > 0 vs zero generation on the same prompts and shared head; report actual tokens. This endpoint measures generation benefit, not fidelity of the scratch.",
}


@dataclass(frozen=True)
class Public:
    task: str
    text: str
    body: tuple

    @classmethod
    def take(cls, row):
        return cls(row["task"], row["text"], tuple(row["body"]))


def body_code(r):
    if r.task=="T1":
        return ("Charge: empty.\n", "Charge: full.\n")[int(r.body[0])]
    if r.task=="T2":
        return ""
    if r.task=="T4":
        assert r.body[1:]==(0,0,0)
        return f"Energy: {round(100*r.body[0])} points.\n"
    return ("Energy %d; fatigue %d; trust %d; alarm %d (percent).\n" %
            tuple(round(100*x) for x in r.body))


def prompt(r, text_body):
    body = body_code(r) if text_body else ""
    tail = ("\nCheck mark, route, total cost, points left. Scratch:" if r.task=="T4" else "")
    return body + r.text + tail


@lru_cache(maxsize=32768)
def hashed(token):
    bits=int.from_bytes(hashlib.blake2b(token.encode(),digest_size=8).digest(),"little")
    return bits%LEX_DIM, (1 if bits>>63 else -1)


@lru_cache(maxsize=4096)
def lexical(s):
    s=s.casefold()
    features=Counter("w:"+w for w in re.findall(r"[a-z]+|\d+",s))
    for n in (3,4,5):
        features.update("c:"+s[i:i+n] for i in range(len(s)-n+1))
    x=np.zeros(LEX_DIM,dtype=np.float32)
    for token,count in sorted(features.items()):
        i,sign=hashed(token)
        x[i]+=sign*count
    return x/max(float(np.linalg.norm(x)),1e-8)


class Head(nn.Module):
    """Same 48-wide interaction head for every learned arm of a given width."""
    def __init__(self,x):
        super().__init__()
        mean=x.mean(0)
        sd=x.std(0,unbiased=False)
        self.register_buffer("mu",mean)
        self.register_buffer("sd",sd.clamp_min(max(float(sd.median())*.2,1e-4)))
        self.ling=nn.Linear(x.shape[1],WIDTH)
        self.shift=nn.Linear(4,WIDTH,bias=False)
        self.gain=nn.Linear(4,WIDTH,bias=False)
        self.out=nn.Linear(WIDTH,1)

    def forward(self,x,b):
        h=self.ling(((x-self.mu)/self.sd).clamp(-8,8))
        return self.out(torch.tanh(h*(1+self.gain(b))+self.shift(b))).flatten()


def tensor(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32,device="cpu")


def fit(x,b,y):
    torch.random.default_generator.manual_seed(SEED)
    x,b,y=map(tensor,(x,b,y))
    model=Head(x)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    for _ in range(STEPS):
        z=model(x,b)
        loss=nn.functional.binary_cross_entropy_with_logits(z,y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


@torch.inference_mode()
def predict(model,x,b):
    z=model(tensor(x),tensor(b))
    return (z>0).int().tolist(),z.tolist()
