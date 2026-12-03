"""Millisecond spike body and the continuous/text interfaces used in B2."""

from functools import lru_cache
import math

import numpy as np
import torch
from torch import nn


def pulse_train(offset, ticks=200):
    return ((np.arange(ticks) - offset) % 40 == 0).astype(np.int8)


@lru_cache(maxsize=80)
def phase_pair(bit, offset):
    """Two coincidence cells, one with a fixed 20 ms synaptic delay."""
    ref = pulse_train(offset)
    code = pulse_train(offset + 20 * bit)
    delayed = np.roll(code, 20)  # Periodic input was present before the window.
    v = [0.0, 0.0]
    n = [0, 0]
    for t in range(len(ref)):
        for i, spike in enumerate((code[t], delayed[t])):
            v[i] = 0.2 * v[i] + int(ref[t]) + int(spike)
            if v[i] >= 1.9:
                n[i] += 1
                v[i] = 0.0
    return tuple(n)


def cue(bits, offsets, query=-1):
    return (*phase_pair(bits[0], offsets[0]), *phase_pair(bits[1], offsets[1]), int(query))


def render_text(z):
    z = tuple(int(k) for k in z)
    return ','.join(map(str, z[:4])) + ';' + {-1: 'n', 0: 'a', 1: 'b'}[z[4]]


def text_ids(tokenizer, z):
    return tokenizer.encode(render_text(z), add_special_tokens=False)


def scaled(z):
    return torch.cat((z[:, :4] / 5.0, z[:, 4:5]), dim=1)


class Bridge(nn.Module):
    """Low-rank slot adapters on a fixed, seed-defined embedding scale."""

    def __init__(self, width, rms, seed=412, rank=8):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.register_buffer('base', torch.randn(4, width, generator=gen) * rms)
        self.register_buffer('q', torch.randn(1, width, generator=gen) * rms)
        self.register_buffer('basis', torch.randn(4, rank, width, generator=gen) * rms)
        self.adapter = nn.Linear(5, 4 * rank)
        with torch.no_grad():
            self.adapter.weight.copy_(torch.randn(4 * rank, 5, generator=gen) * 0.22)
            self.adapter.bias.zero_()
        self.rank = rank

    def prefix(self, z):
        x = torch.as_tensor(z, dtype=self.q.dtype, device=self.q.device).reshape(-1, 5)
        a = self.adapter(scaled(x)).view(-1, 4, self.rank)
        return self.base + torch.einsum('bsr,srd->bsd', a, self.basis)

    def forward(self, z):
        e = self.prefix(z)
        return torch.cat((e, self.q.expand(e.shape[0], 1, -1)), dim=1)

    @classmethod
    def from_bundle(cls, bundle):
        state = bundle['bridge_state']
        bridge = cls(state['q'].shape[-1], 1., rank=state['basis'].shape[1])
        bridge.load_state_dict(state)
        return bridge.eval()


@lru_cache(maxsize=8192)
def memory_counts(currents):
    """Feedback current drives four LIF cells for the first target-window 200 ms."""
    v = [0.0] * 4
    n = [0] * 4
    for _ in range(200):
        for i, current in enumerate(currents):
            v[i] = max(0., 0.995 * v[i] + current)
            if v[i] >= 1.0:
                n[i] += 1
                v[i] = 0.
    return tuple(n)


def target_snapshot(currents, query):
    return (*memory_counts(tuple(float(x) for x in currents)), int(query))


def survival_step(energy, good, shock):
    if energy == 0:
        return 0
    return max(0, min(5, energy + (1 if good else -1) - shock))


def feature_rows(lm, inputs, steps, *, embeds):
    """Fresh context; h is after ingesting the final greedy token, never before."""
    kwargs = {'inputs_embeds' if embeds else 'input_ids': inputs}
    o = lm.base_model(**kwargs, use_cache=steps > 0)
    h = o.last_hidden_state[:, -1]
    ids = []
    scores = lm.get_output_embeddings()(h)
    for _ in range(steps):
        y = scores.argmax(-1, keepdim=True)
        ids.append(y)
        o = lm.base_model(input_ids=y, past_key_values=o.past_key_values, use_cache=True)
        h = o.last_hidden_state[:, -1]
        scores = lm.get_output_embeddings()(h)
    p = scores.float().log_softmax(-1)
    ent = -(p.exp() * p).sum(-1) / math.log(p.shape[-1])
    return h, ent, torch.cat(ids, 1) if ids else torch.empty((len(h), 0), dtype=torch.long)
