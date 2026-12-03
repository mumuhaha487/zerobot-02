"""Frozen Qwen3 backbone, last-position native letter logits and FP32 rank-8 adapter."""

import hashlib
import json
import os
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

MODEL = 'Qwen/Qwen3-4B'
REV = '1cfa9a7208912126459214e8b04321603b3df60c'
SEED = 8081
RANK = 8
ALPHA = 16
LAST_LAYERS = 12


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_json(p, value):
    Path(p).write_bytes((json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode())


def seed_all():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False


class Rank8(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(RANK,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features,RANK,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a,a=5**0.5)
        self.active = True

    def forward(self, x):
        z = self.base(x)
        if not self.active:
            return z
        update = F.linear(F.linear(x,self.a.to(x.dtype)), self.b.to(x.dtype))
        return z + (ALPHA/RANK)*update


class Engine:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available() or not any(k in torch.cuda.get_device_name() for k in ('T4','L4')):
            raise RuntimeError('A Colab T4/L4 CUDA device is required')
        seed_all()
        os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN','1')
        # Optional local cache must be a pinned Hub snapshot, not an arbitrary set of weights.
        path = os.environ.get('R8B_QWEN4B_SNAPSHOT',MODEL)
        if path!=MODEL and Path(path).resolve().name!=REV:
            raise ValueError('local model must be a snapshot directory named by the pinned revision')
        self.tok = AutoTokenizer.from_pretrained(path,revision=REV,token=False)
        self.model = AutoModelForCausalLM.from_pretrained(path,revision=REV,token=False,torch_dtype=torch.float16,
                            device_map={'':'cuda:0'},attn_implementation='sdpa',low_cpu_mem_usage=True).eval()
        self.model.requires_grad_(False)
        self.base_n = sum(p.numel() for p in self.model.parameters())
        self.parts = {}
        self.letters = [self._single(c) for c in 'ABCDE']
        self.control = {k:self._single(k) for k in ('<|im_start|>','<|im_end|>','<think>','</think>')}
        if list(self.control.values()) != [151644,151645,151667,151668]:
            raise ValueError('Qwen control tokens differ from the R5B native bridge')
        self.head = self.model.get_output_embeddings()
        self.choices = self.head.weight[self.letters].detach().contiguous()
        self.bias = self.head.bias[self.letters].detach() if self.head.bias is not None else None

    def _single(self,s):
        ids = self.tok.encode(s,add_special_tokens=False)
        if len(ids)!=1 or self.tok.decode(ids)!=s:
            raise ValueError(f'not a lossless single token: {s}')
        return ids[0]

    def attach(self):
        if self.parts:
            raise ValueError('adapter already attached')
        layers = self.model.model.layers
        for index in range(len(layers)-LAST_LAYERS,len(layers)):
            a = layers[index].self_attn
            for name in ('q_proj','v_proj'):
                part = Rank8(getattr(a,name))
                setattr(a,name,part)
                self.parts[f'l{index}.{name}'] = part
        actual = {id(p) for p in self.model.parameters() if p.requires_grad}
        expected = {id(p) for a in self.parts.values() for p in (a.a,a.b)}
        if actual!=expected or len(self.parts)!=2*LAST_LAYERS:
            raise RuntimeError('unexpected trainable weights')
        self.trainable_n = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        assert self.trainable_n/(self.trainable_n+self.base_n) < .002

    def toggle(self,state):
        for p in self.parts.values():
            p.active = state

    def adapter_state(self):
        return {f'{name}.{ab}':getattr(part,ab).detach().cpu().contiguous() for name,part in self.parts.items() for ab in ('a','b')}

    def load(self,path):
        from safetensors.torch import load_file
        state = load_file(str(path))
        if set(state)!=set(self.adapter_state()):
            raise ValueError('adapter key mismatch')
        with torch.no_grad():
            for name,part in self.parts.items():
                for ab in ('a','b'):
                    w = state[f'{name}.{ab}']
                    assert w.shape==getattr(part,ab).shape and torch.isfinite(w).all()
                    getattr(part,ab).copy_(w)

    def ids(self,q):
        enc = lambda s:self.tok.encode(s,add_special_tokens=False)
        c = self.control
        return ([c['<|im_start|>']]+enc('user\n'+q)+[c['<|im_end|>']]+enc('\n')+
                [c['<|im_start|>']]+enc('assistant\n')+[c['<think>']]+enc('\n\n')+[c['</think>']]+enc('\n\n'))

    def logits(self,seqs):
        dev = self.choices.device
        n = max(map(len,seqs))
        indices = torch.tensor([len(s)-1 for s in seqs],device=dev)
        x = torch.tensor([s+[self.tok.pad_token_id]*(n-len(s)) for s in seqs],device=dev)
        mask = torch.arange(n,device=dev)[None,:] <= indices[:,None]
        hidden = self.model.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
        final = hidden[torch.arange(len(seqs),device=dev),indices]
        return F.linear(final,self.choices,self.bias).float()


def question(text, senses):
    choices = '\n'.join(f'{k}. {v}' for k,v in zip('ABCDE',senses,strict=True))
    return f'Which description matches the wording of the observation?\nObservation: {text}\n{choices}\nAnswer with one letter.'
