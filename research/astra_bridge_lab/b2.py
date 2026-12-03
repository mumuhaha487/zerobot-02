"""R2-B2. Run b1.py first, then python b2.py (or --prepare / --evaluate)."""

from model_io import ROOT, REVISION, load_model, fixed_query

import argparse
import gzip
import itertools
import json
import math
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from phase_task import (Bridge, cue, feature_rows, memory_counts, phase_pair,
                        pulse_train, render_text, scaled, survival_step,
                        target_snapshot, text_ids)


OUT = ROOT / 'results'
BITS = list(itertools.product(range(2), repeat=2))
TRAIN = 71001
DEVS = [72001, 72002, 72003, 72004]
TESTS = list(range(81001, 81025))
ARMS = ['full', 'query', 'zero', 'scrambled', 'text', 'body']
LABELS = ['Full-M1+M4-Thought', 'Query-Only-ZeroTok', 'Zero-Feedback',
          'Scrambled-M4', 'Info-Matched-Text-Prompt', 'Body-Direct-MLP-Head']


def dump(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')


def design(seed, n, split):
    rng = np.random.default_rng(seed)
    offsets = {'train': np.arange(0, 40, 4), 'dev': np.arange(1, 40, 4),
               'test': np.r_[2:40:4,3:40:4]}[split]
    bits = rng.integers(0, 2, (n, 2))
    shifts = rng.choice(offsets, (n, 2))
    return bits, shifts, rng.integers(0, 2, n), rng.integers(0, 2, n)


def read_h(lm, inputs, is_text=False):
    kw = {'input_ids' if is_text else 'inputs_embeds': inputs}
    return lm.base_model(**kw, use_cache=False).last_hidden_state[:, -1]


def prepare(lm):
    torch.manual_seed(TRAIN)
    width = lm.config.hidden_size
    rms = lm.get_input_embeddings().weight.detach().square().mean().sqrt().item()
    bridge = Bridge(width, rms)
    bridge.q.copy_(fixed_query(lm))
    # Development offsets have disjoint residues modulo the 40-ms period.
    b, offs, q, _ = design(TRAIN, 256, 'train')
    unique = sorted(set((cue(x, t, j), int(x[j])) for x, t, j in zip(b, offs, q)))
    x = torch.tensor([k for k, _ in unique], dtype=torch.float32)
    y = torch.tensor([v for _, v in unique])
    aux = nn.Linear(width, 2, bias=False)
    opt = torch.optim.Adam([{'params': bridge.parameters(), 'lr': .025},
                            {'params': aux.parameters(), 'lr': .0007}])
    log = []
    for step in range(8):
        opt.zero_grad()
        pred = aux(read_h(lm, bridge(x)))
        loss = F.cross_entropy(pred, y)
        loss.backward()
        opt.step()
        log.append(float(loss.detach()))
    bridge.eval()
    z = torch.tensor([cue(bits, (0, 0)) for bits in BITS], dtype=torch.float32)
    neutral_z = torch.tensor([[0., 0., 0., 0., -1.]])
    with torch.no_grad():
        bundle = {'prefix': bridge.prefix(z), 'q': bridge.q, 'neutral_prefix': bridge.prefix(neutral_z),
                  'z': z, 'neutral_z': neutral_z, 'bridge_state': bridge.state_dict()}
        torch.save(bundle, OUT / 'b2_prefix.pt')
    meta = {'phase_bits': BITS, 'array_order': '00,01,10,11; cue, no request',
            'z': z.tolist(), 'neutral_z': neutral_z.tolist(),
            'semantic_status': 'phase code only. Cue states are in task support; zero-input neutral has no cue spikes and is out of training support. No affect/PAD labels.',
            'rank': bridge.rank, 'rms': rms, 'q_source': 'model_io.fixed_query(lm)',
            'train_seed': TRAIN, 'optimizer_steps': 8, 'distinct_training_inputs': len(unique),
            'auxiliary_single_step_training_CE': log,
            'text': [render_text(row) for row in z],
            'text_protocol': 'literal ASCII, no BOS/q-star/template; text_ids(tokenizer,z)'}
    dump('b2_prefix.json', meta)
    print('prefix ready', flush=True)
    return bridge


class LMReader:
    def __init__(self, lm, tok, bridge, mode):
        self.lm, self.tok, self.bridge = lm, tok, bridge
        self.text = mode == 'text'
        self.steps = 0 if mode == 'query' else 2
        self.mode = mode

    @torch.no_grad()
    def batch(self, zs, *, generate):
        groups = defaultdict(list)
        inputs = [text_ids(self.tok, z) if self.text else z for z in zs]
        for ix, val in enumerate(inputs):
            groups[len(val)].append(ix)
        out = [None] * len(zs)
        for idxs in groups.values():
            for start in range(0, len(idxs), 32):
                idx = idxs[start:start+32]
                raw = torch.tensor([inputs[i] for i in idx])
                inp = raw if self.text else self.bridge(raw)
                if generate:
                    h, ent, ids = feature_rows(self.lm, inp, self.steps, embeds=not self.text)
                    for j, i in enumerate(idx):
                        out[i] = (h[j], ent[j].item(), ids[j].tolist())
                else:
                    h = read_h(self.lm, inp, self.text)
                    for j, i in enumerate(idx):
                        out[i] = h[j]
        return out


def ridge(x, y):
    x, y = x.double(), y.double()
    gram = x @ x.T
    return (x.T @ torch.linalg.solve(gram + torch.eye(len(x)).double() * 1e-7, y)).float()


def m4row(h, ent):
    # The fitted projection U has four coordinates (one per receiving region).
    return torch.cat((h, torch.tensor([float(ent)])))


def current(decoded, innovation):
    return tuple((.010 + .018 * np.tanh(2 * np.asarray(decoded)) + .0004 * innovation).tolist())


def external_innovation(observation):
    # Prediction 0.5 is sealed before an independent binary external observation.
    return 2 * (float(observation) - .5)


class BodyMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.trunk = nn.Linear(5, width)
        self.read = nn.Linear(width, 2, bias=False)
        self.write = nn.Linear(width, 4)

    def forward(self, x):
        h = torch.tanh(self.trunk(scaled(x)))
        return self.read(h), self.write(h)


def build_policies(lm, tok, bridge):
    torch.manual_seed(TRAIN)
    # Observed cue support from train interaction, detached from phase labels.
    bs, offsets, qs, obs = design(TRAIN, 256, 'train')
    Z = sorted(set(cue(b, s) for b, s in zip(bs, offsets)))
    zt = torch.tensor(Z, dtype=torch.float32)
    expected = zt[:, :4] / 2.5 - 1
    pred, write, params, diagnostics, checkpoints = {}, {}, {}, {}, {}
    for name in ['full', 'query', 'text', 'body']:
        m = LMReader(lm, tok, bridge, name)
        if name != 'body':
            feats = m.batch(Z, generate=True)
            gm = torch.stack([m4row(h, ent) for h, ent, ids in feats])
            U = ridge(gm, expected)
            decoded = (gm @ U).numpy()
            diagnostics[name] = {'cue': [list(k) for k in Z], 'entropy': [k[1] for k in feats],
                                 'internal_token_ids': [k[2] for k in feats],
                                 'generated_text': [tok.decode(k[2]) for k in feats],
                                 'entropy_projection_weights': U[-1].tolist(),
                                 'tokens_cue': [len(text_ids(tok,z)) if m.text else 5 for z in Z]}
        else:
            hidden = round((params['full'] - 4) / 12)
            body = BodyMLP(hidden)
            opt = torch.optim.Adam(body.parameters(), lr=.012)
            for epoch in range(90):
                opt.zero_grad()
                loss = F.mse_loss(body(zt)[1], expected)
                loss.backward()
                opt.step()
            with torch.no_grad():
                decoded = body(zt)[1].numpy()
        wr = {tuple(z): {inn: current(row, inn) for inn in [-1, 1]} for z, row in zip(Z, decoded)}
        write[name] = wr
        rows = set()
        for bit, off, j, o in zip(bs, offsets, qs, obs):
            key = cue(bit,off)
            rows.add((target_snapshot(wr[key][external_innovation(o)], j), int(bit[j])))
            rows.add((cue(bit,off,j), int(bit[j])))
        ordered = sorted(rows)
        zr = [row for row, label in ordered]
        y = torch.tensor([label for row, label in ordered])
        # No intercept and no direct z term on any LM action readout.
        if name != 'body':
            hm = torch.stack(m.batch(zr, generate=False))
            Wa = ridge(hm, F.one_hot(y,2) * 2 - 1)
            params[name] = U.numel() + Wa.numel() + (0 if name == 'text' else sum(p.numel() for p in bridge.parameters()))
            checkpoints[name] = {'U': U, 'Wa': Wa}
        else:
            # Freeze body write dynamics before fitting action readout.
            # The entire shared trunk was trained in the write phase.
            xx = torch.tensor(zr, dtype=torch.float32)
            with torch.no_grad():
                hm = torch.tanh(body.trunk(scaled(xx)))
                body.read.weight.copy_(ridge(hm, F.one_hot(y,2) * 2 - 1).T)
            params[name] = sum(p.numel() for p in body.parameters())
            checkpoints[name] = body.state_dict()
        # Precompute all reachable target states, including silenced M4.
        zeros = [target_snapshot((.0004*inn,) * 4, j) for inn in [-1,1] for j in [0,1]]
        all_z = sorted(set(zr + zeros + [target_snapshot(c, j) for w in wr.values()
                                         for c in w.values() for j in range(2)]))
        if name != 'body':
            logits = torch.stack(m.batch(all_z, generate=False)) @ Wa
        else:
            with torch.no_grad():
                logits = body(torch.tensor(all_z, dtype=torch.float32))[0]
        pred[name] = {z: val.tolist() for z, val in zip(all_z, logits)}
        diagnostics.setdefault(name, {})['train_read_rows'] = len(zr)
        diagnostics[name]['currents'] = [[list(z), val] for z, val in wr.items()]
        diagnostics[name]['lookup_logits'] = [[z,row] for z,row in pred[name].items()]
    torch.save(checkpoints, OUT / 'b2_heads.pt')
    return pred, write, params, diagnostics


def score_block(seed, split, pred, write):
    n_ep, steps, n_pairs = 32, 12, 64
    n = n_ep * steps
    bs, offs, ask, observe = design(seed, n, split)
    rng = np.random.default_rng(seed + 1000000)
    shock = rng.choice([0, 1, 2], n, p=[.71, .19, .10])
    # Shuffle without fixed points within the same block and innovation stratum.
    donor = np.arange(n)
    for v in range(2):
        group = rng.permutation(np.flatnonzero(observe == v))
        donor[group] = np.roll(group, 1)
    assert np.all(donor != np.arange(n)) and np.all(observe == observe[donor])
    Z = [cue(b,s) for b,s in zip(bs,offs)]
    ys = bs[np.arange(n), ask]
    raw = {'seed': seed, 'bits': bs.tolist(), 'shifts_ms': offs.tolist(),
           'query': ask.tolist(), 'external_sensor_bit': observe.tolist(),
           'shock': shock.tolist(), 'donor_index': donor.tolist(), 'arm': {}}
    result = {'seed': seed, 'arm': {}}
    for name in ARMS:
        read = name if name not in ('zero','scrambled') else 'full'
        picks = []
        for i in range(n):
            inn = external_innovation(observe[i])
            wr = write[read][Z[donor[i] if name == 'scrambled' else i]][inn]
            if name == 'zero':
                wr = (.0004 * inn,) * 4  # External channel unchanged; U,h,H channel zero.
            target = target_snapshot(wr, ask[i])
            picks.append(int(np.argmax(pred[read][target])))
        picks = np.asarray(picks)
        correct = (picks == ys).reshape(n_ep, steps)
        energy = np.empty((n_ep, steps), dtype=int)
        for episode in range(n_ep):
            e = 3
            for t in range(steps):
                e = survival_step(e, correct[episode,t], shock[episode*steps+t])
                energy[episode,t] = e
        raw['arm'][name] = {'action_probe': picks.tolist(), 'energy_after': energy.tolist()}
        result['arm'][name] = {'accuracy': float((picks == ys).mean()),
                            'balanced_accuracy': float(np.mean([(picks[ys==k] == k).mean() for k in range(2)])),
                            'HVS': float((energy >= 2).mean()), 'dead_episodes': int((energy[:,-1]==0).sum())}
    b2, s2, j2, _ = design(seed+100000, n_pairs, split)
    pairs = []
    for b,s,j in zip(b2,s2,j2):
        states = []
        for v in range(2):
            bit = b.copy()
            bit[j] = v
            states.append(pred['full'][cue(bit,s,j)])
        pairs.append(states)
    pair = np.asarray(pairs)
    mean_logits = pair.mean(0)
    fixed = np.repeat(pair[:,0:1,:], 2, axis=1)
    temps = [.25, 1., 4.]
    classes = [np.argmax(fixed/t, axis=2) for t in temps]
    result['ordering'] = {'avg_logits_A_B': mean_logits.tolist(),
                          'strict_swap': bool(mean_logits[0,0]>mean_logits[0,1] and mean_logits[1,1]>mean_logits[1,0]),
                          'pair_strict_direction_fraction': float(np.mean((pair[:,0,0]>pair[:,0,1]) & (pair[:,1,1]>pair[:,1,0]))),
                          'balanced_accuracy': float(np.mean(pair.argmax(2) == [0,1])),
                          'T_only_rank_change_rate': float((classes[0] != classes[-1]).mean()),
                          'fixed_body_accuracy_by_T': [float(np.mean(c == [0,1])) for c in classes],
                          'temperatures': temps}
    raw['swap'] = {'background_bits': b2.tolist(), 'shift_ms': s2.tolist(),
                   'query': j2.tolist(), 'A_B_logits': pairs}
    return result, raw


def inference_summary(blocks):
    n = len(blocks)
    rng = np.random.default_rng(4103)
    picks = rng.integers(n, size=(20000, n))
    metrics = {}
    for metric in ['accuracy','balanced_accuracy','HVS','dead_episodes']:
        metrics[metric] = {}
        for arm in ARMS:
            arr = np.array([b['arm'][arm][metric] for b in blocks])
            metrics[metric][arm] = {'mean': float(arr.mean()), 'total': float(arr.sum()),
                                    'CI95': np.quantile(arr[picks].mean(1), [.025,.975]).tolist()}
    differences = {}
    for arm in ARMS[1:] + ['best_zero_scrambled']:
        diff = np.array([b['arm']['full']['HVS'] - (b['arm'][arm]['HVS'] if arm != 'best_zero_scrambled' else
                         max(b['arm']['zero']['HVS'], b['arm']['scrambled']['HVS'])) for b in blocks])
        tests = {}
        for margin in [0,.05]:
            residual = diff - margin
            k = int((residual>1e-12).sum())
            m = int((np.abs(residual)>1e-12).sum())
            tests[str(margin)] = {'positive': k, 'non_tied': m,
                                  'p_greater': sum(math.comb(m,j) for j in range(k,m+1)) / 2**m}
        differences[arm] = {'mean': float(diff.mean()), 'CI95': np.quantile(diff[picks].mean(1), [.025,.975]).tolist(),
                            'sign_tests': tests, 'values': diff.tolist()}
    return {'metrics': metrics, 'paired_full_minus_other_HVS': differences}


def numbers(val):
    return dict(zip(['p50','p95','p99'], map(float, np.quantile(val,[.5,.95,.99]))))


@torch.no_grad()
def live_timing(lm, tok, bridge, heads, params, diagnostics, reps):
    tick = time.perf_counter_ns
    Z = [cue(b,(0,0)) for b in BITS]
    ans = {}
    body = BodyMLP((params['body']-4)//12)
    body.load_state_dict(heads['body'])
    for arm in ARMS:
        key = arm if arm not in ('scrambled','zero') else 'full'
        istext = key == 'text'
        count = 0 if key in ('body','query') else 2
        rows = []
        held_donor = np.array([.9,-.9,.9,-.9])  # Replaced twice during warm-up.
        for i in range(reps+2):
            z = Z[i%4]
            nu = 1 if i%2 else -1
            # Start at cue snapshot handoff; tokenize/build a fresh prefix each trial.
            t0 = tick()
            if key == 'body':
                inp = torch.tensor([z], dtype=torch.float32)
                dec = body(inp)[1][0].numpy()
                p0 = tick()
                post = []
            else:
                kw = {'input_ids': torch.tensor([text_ids(tok,z)])} if istext else {'inputs_embeds': bridge([z])}
                o = lm.base_model(**kw, use_cache=count>0)
                h = o.last_hidden_state[:,-1]
                scores = lm.get_output_embeddings()(h)
                y = scores.argmax(-1,keepdim=True)
                p0 = tick()
                post = []
                for j in range(count):
                    o = lm.base_model(input_ids=y, past_key_values=o.past_key_values, use_cache=True)
                    h = o.last_hidden_state[:,-1]
                    scores = lm.get_output_embeddings()(h)
                    y = scores.argmax(-1,keepdim=True)
                    post.append(tick())
                lp = scores.log_softmax(-1)
                ent = -(lp.exp()*lp).sum()/math.log(scores.shape[-1])
                dec = (m4row(h[0],ent) @ heads[key]['U']).numpy()
            decoded_this = dec
            if arm == 'scrambled':
                dec, held_donor = held_donor, decoded_this.copy()
            c = (.0004*nu,)*4 if arm == 'zero' else current(dec,nu)
            ready = tick()
            # Fresh target forward: no KV, hidden scratch or internal IDs are supplied.
            memory_counts.cache_clear()
            target = target_snapshot(c,i%2)
            if key == 'body':
                act = body(torch.tensor([target],dtype=torch.float32))[0]
            elif istext:
                act = read_h(lm,torch.tensor([text_ids(tok,target)]),True) @ heads[key]['Wa']
            else:
                act = read_h(lm,bridge([target])) @ heads[key]['Wa']
            _ = int(act.argmax())
            end = tick()
            if i>=2:
                rows.append({'prefill_ms': (p0-t0)/1e6,
                             'token_steps_ms': [(v-u)/1e6 for u,v in zip([p0]+post,post)],
                             'feedback_ready_ms': (ready-t0)/1e6,
                             'new_target_action_ms': (end-ready)/1e6})
        ready = [r['feedback_ready_ms'] for r in rows]
        token_steps = [r['token_steps_ms'][0] for r in rows if r['token_steps_ms']]
        ans[arm] = {'samples': rows, 'cue_slots': [len(text_ids(tok,z)) if istext else (0 if key=='body' else 5) for z in Z],
                    'peak_logical_cue_KV_slots': 0 if key=='body' else (len(text_ids(tok,Z[0])) if istext else 5) + count,
                    'prefill_ms': numbers([r['prefill_ms'] for r in rows]) if key!='body' else None,
                    'TPOT_second_token_ms': numbers(token_steps) if token_steps else None,
                    'feedback_ready_ms': numbers(ready), 'within_200ms': sum(t<=200 for t in ready),
                    'target_action_ms': numbers([r['new_target_action_ms'] for r in rows])}
    return ans


def checks():
    for o in range(40):
        for b in range(2):
            assert sum(pulse_train(o)) == sum(pulse_train(o+20*b)) == 5
            assert phase_pair(b,o) == ((5,0) if b==0 else (0,5))
    assert target_snapshot((0,0,0,0),1) == (0,0,0,0,1)
    assert target_snapshot((.029,0,0,.029),0)[0] > 0
    assert survival_step(1,False,1) == survival_step(0,True,0) == 0
    assert render_text([5,0,0,5,-1]) == '5,0,0,5;n'


@torch.no_grad()
def raw_phase_probe(lm, bridge):
    """Separate four-slot assay: no pair-wise statistic can enter any slot."""
    axis = np.exp(2j*np.pi*np.arange(200)/40)
    devs = {}
    for name, offsets in [('train',range(0,40,4)),('dev',range(1,40,4)),
                          ('test',[t for t in range(40) if t%4 in (2,3)])]:
        features, labels = [], []
        for shift, bit in itertools.product(offsets, range(2)):
            ref, code = pulse_train(shift), pulse_train(shift+20*bit)
            assert ref.sum() == code.sum() == 5
            r = axis[ref.astype(bool)].mean()
            c = axis[code.astype(bool)].mean()
            features.append([r.real,r.imag,c.real,c.imag])
            labels.append(bit)
        f = torch.tensor(features,dtype=torch.float32)
        # One scalar from one source population per slot; no learned cross-term.
        e = bridge.base + f[:,:,None] * bridge.basis[:,0,:]
        inp = torch.cat((e,bridge.q.expand(len(f),1,-1)),dim=1)
        h = torch.cat([read_h(lm,chunk) for chunk in inp.split(16)])
        y = torch.tensor(labels)
        if name == 'train':
            wa = ridge(h,F.one_hot(y,2)*2-1)
            # This linear control has no terms that combine the two source populations.
            wz = ridge(torch.cat((f,torch.ones(len(f),1)),dim=1),F.one_hot(y,2)*2-1)
        logits = (h @ wa).reshape(-1,2,2)
        plain = torch.cat((f,torch.ones(len(f),1)),dim=1) @ wz
        fixed = logits[0,0].expand(len(y),-1)
        devs[name] = {'offsets':list(offsets),'balanced_accuracy': (logits.argmax(-1).flatten()==y).float().mean().item(),
                      'raw_affine_control_accuracy': (plain.argmax(-1)==y).float().mean().item(),
                      'strict_pair_direction_fraction': float(((logits[:,0,0]>logits[:,0,1]) &
                                                               (logits[:,1,1]>logits[:,1,0])).float().mean()),
                      'mean_logits':logits.mean(0).tolist(), 'offset_pair_logits':logits.tolist(),
                      'rate_per_source_Hz':25, 'fixed_prefix_accuracy':float((fixed.argmax(-1)==y).float().mean()),
                      'T_only_rank_change_count':int(((fixed/.25).argmax(-1)!=(fixed/4).argmax(-1)).sum())}
    return {'description':'Single pair, real 1ms spike trains, 5 events per source. Four independent scalar slots for Re(ref),Im(ref),Re(code),Im(code). Fixed seed sine/cosine slot directions and q-star, no cross-group multiplication, coincidence count, or phase label in input. Only W_a fitted on train offsets. Different interface from the six-arm experiment; all 40 distinct offsets partitioned, not 40 independent controllers.',
            'splits':devs}


@torch.no_grad()
def verify(lm, tok, bridge):
    data = json.loads((OUT/'b2.json').read_text())
    heads = torch.load(OUT/'b2_heads.pt',weights_only=True)
    diagnostics = data['diagnostics']
    test = {r['seed']: r for r in data['test']}
    counts = defaultdict(int)
    for line in gzip.open(OUT/'b2_trials.jsonl.gz','rt',encoding='ascii'):
        trial = json.loads(line)
        row = test[trial['seed']]
        bits = np.asarray(trial['bits'])
        ask = np.asarray(trial['query'])
        inn = np.asarray(trial['external_sensor_bit'])
        donor = np.asarray(trial['donor_index'])
        assert np.all(inn == inn[donor]) and np.all(np.arange(len(bits)) != donor)
        assert all((i%4 in (2,3)) for pair in trial['shifts_ms'] for i in pair)
        ys = bits[np.arange(len(bits)),ask]
        for arm, events in trial['arm'].items():
            actions = np.array(events['action_probe'])
            saved = np.array(events['energy_after'])
            for ep, erow in enumerate(saved):
                e = 3
                for i, energy in enumerate(erow):
                    k = ep*len(erow)+i
                    e = survival_step(e,actions[k] == ys[k],trial['shock'][k])
                    assert e == energy
            assert abs((saved>=2).mean()-row['arm'][arm]['HVS']) < 1e-12
            counts['verified_energy_updates'] += int(saved.size)
        assert np.all(np.array(trial['swap']['A_B_logits']).argmax(-1) == [0,1])
        counts['verified_raw_swaps'] += len(trial['swap']['A_B_logits'])
    max_logit_error = 0.
    hidden_geometry = {}
    for key in ['full','query','text']:
        m = LMReader(lm,tok,bridge,key)
        cueinfo = diagnostics[key]
        states = cueinfo['cue']
        cached_current = {tuple(z): v for z,v in cueinfo['currents']}
        cached_logits = {tuple(z): v for z,v in cueinfo['lookup_logits']}
        feats = []
        for i,z in enumerate(states):
            h, ent, ids = m.batch([z],generate=True)[0]
            assert ids == cueinfo['internal_token_ids'][i]
            feats.append(m4row(h,ent))
            counts['single_row_recreated_generations'] += 1
            d = (feats[-1] @ heads[key]['U']).numpy()
            for innovation, query in itertools.product([-1,1],range(2)):
                target = target_snapshot(current(d,innovation),query)
                assert target == target_snapshot(cached_current[tuple(z)][str(innovation)],query)
                logits = m.batch([target],generate=False)[0] @ heads[key]['Wa']
                ref = torch.tensor(cached_logits[target])
                max_logit_error = max(max_logit_error,(logits-ref).abs().max().item())
                assert logits.argmax().item() == ref.argmax().item()
                counts['fresh_single_row_cue_to_action_checks'] += 1
        X = torch.stack(feats)
        singular = torch.linalg.svdvals(X-X.mean(0))
        hidden_geometry[key] = {'centered_feature_singular_values': singular.tolist(),
                                'distinct_token_strings': len({tuple(r) for r in cueinfo['internal_token_ids']})}
    # A development-only readout transfer: change token budget first, then adapt
    # the write projection only. The action decoder remains the Full checkpoint.
    m = LMReader(lm,tok,bridge,'query')
    Z = diagnostics['full']['cue']
    f = torch.stack([m4row(h,en) for h,en,_ in m.batch(Z,generate=True)])
    write_maps = {}
    for key in ['full','query']:
        pred = (f @ heads[key]['U']).numpy()
        write_maps[key] = {tuple(z): {iv:current(a,iv) for iv in [-1,1]} for z,a in zip(Z,pred)}
    iteration = {}
    for key,wr in write_maps.items():
        states = sorted({target_snapshot(c,j) for v in wr.values() for c in v.values() for j in range(2)})
        scores = torch.stack(m.batch(states,generate=False)) @ heads['full']['Wa']
        action = {z:int(s.argmax()) for z,s in zip(states,scores)}
        values = []
        for seed in DEVS:
            b,s,j,o = design(seed,384,'dev')
            shock = np.random.default_rng(seed+1000000).choice([0,1,2],384,p=[.71,.19,.10])
            hits,steady = 0,0
            for i in range(384):
                if i%12 == 0:
                    energy = 3
                z = cue(b[i],s[i])
                target = target_snapshot(wr[z][external_innovation(o[i])],j[i])
                good = action[target] == b[i,j[i]]
                energy = survival_step(energy,good,shock[i])
                hits += int(good)
                steady += int(energy>=2)
            values.append({'seed':seed,'accuracy':hits/384,'HVS':steady/384})
        iteration[key+'_U_with_zero_tokens'] = values
    dump('b2_verify.json',{'checks':dict(counts),'batch1_vs_batched_max_action_logit_error':max_logit_error,
                          'raw_phase_probe': raw_phase_probe(lm,bridge),
                          'state_feature_geometry':hidden_geometry, 'dev_only_iteration':iteration,
                          'iteration_design':'0 generated tokens, Full W_a fixed. Transfer Full U without adaptation, then use U recalibrated on same four training cue population targets from query-only h,H. No holdout selection or change to primary controllers.'})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--evaluate',action='store_true')
    p.add_argument('--time-only',action='store_true')
    p.add_argument('--unit',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--reps',type=int,default=16)
    args = p.parse_args()
    checks()
    if args.unit:
        print('80 shift/bit spike tests, current, decoder, death and serialization passed')
        return
    OUT.mkdir(exist_ok=True)
    lm,tok = load_model()
    assert not any(p.requires_grad for p in lm.parameters())
    bridge = (Bridge.from_bundle(torch.load(OUT / 'b2_prefix.pt', weights_only=True))
              if args.evaluate or args.time_only or args.verify else prepare(lm))
    if args.prepare:
        return
    if args.verify:
        verify(lm,tok,bridge)
        return
    if not args.time_only:
        pred, write, params, diagnostics = build_policies(lm,tok,bridge)
        print('feedback/head fitting complete', flush=True)
        dev = [score_block(s,'dev',pred,write)[0] for s in DEVS]
        blocks = []
        with gzip.open(OUT / 'b2_trials.jsonl.gz','wt',encoding='ascii') as out:
            for seed in TESTS:
                b, raw = score_block(seed,'test',pred,write)
                blocks.append(b)
                out.write(json.dumps(raw,separators=(',',':'))+'\n')
        trained = {'phase':'fixed single-controller seed with independent holdout world blocks',
                   'train_seed': TRAIN, 'dev_seeds': DEVS, 'test_seeds': TESTS, 'split_offsets_mod4':
                   {'train':[0], 'dev':[1], 'test':[2,3]}, 'optimizer_seed_count': 1,
                   'episodes_per_block':32, 'decisions_per_episode':12, 'paired_swaps_per_block':64,
                   'warmup':'5 spikes per periodic external population, exact 200ms, 25Hz',
                   'protocol':'200ms cue, 200ms dedicated compute, 200ms target; greedy; cleared KV and no cue at target. Innovation=2*(external_bit-0.5), sealed prediction; matched in all arms.',
                   'memory':'Only M4-driven LIF spike counts and numeric request enter new target prefix. All arms share external innovation. Zero/scrambled are acute interventions on full. Query/text write and action maps refit. Body uses its own trainable write MLP and fixed-after-write read trunk.',
                   'supervision':'8 auxiliary bridge updates with action labels on immediate cues. M4 ridge reconstructs cue population counts from generated final h plus exact normalized next-token entropy. No hidden bit labels in cue features. Final W_a fits supervised actions on training target and immediate snapshots. Not emergent self-supervision.',
                   'cache':'Exact frozen feature lookup reused only in simulation. Finite 4-cue support intentionally invariant to phase shifts. Test blocks vary shifts, events, queries and shocks, not weights. Live timings use no cross-trial LM, prefix or target-body cache.',
                   'HVS':'Fraction of all 12 scheduled target endpoints alive with energy>=2. Start at 3; E=clip(E+(correct?1:-1)-shock,0,5), shock=0/1/2, P=.71/.19/.10; zero absorbing. Accuracy measured on all open-loop probes separately.',
                   'statistics':'20,000 percentile-bootstrap draws of whole paired test blocks, RNG 4103. One-sided exact sign tests vs 0 and +.05, ties discarded (all ties: p=1); unadjusted p. Gain vs max controls uses within-block harder baseline.',
                   'arm_names': dict(zip(ARMS,LABELS)), 'trainable_parameters': params,
                   'body_vs_full_relative_param_difference': params['body']/params['full']-1,
                   'revision': REVISION, 'development': dev,'test': blocks,
                   'diagnostics': diagnostics, 'summary': inference_summary(blocks)}
        dump('b2.json',trained)
        print('locked scores ready',flush=True)
    else:
        trained = json.loads((OUT/'b2.json').read_text())
        params, diagnostics = trained['trainable_parameters'], trained['diagnostics']
    heads = torch.load(OUT / 'b2_heads.pt',weights_only=True)
    times = live_timing(lm,tok,bridge,heads,params,diagnostics,args.reps)
    dump('b2_timing.json',{'n_per_arm':args.reps,'warmups_per_arm':2,'threads':torch.get_num_threads(),
                          'protocol':'batch=1 serial, new LM session per cue and target. TTFT includes prefix construction or text tokenization; TPOT is token 1 -> 2. Feedback readiness also ingests token 2, entropy and projection. Target metric includes LIF and one fresh query. Sample percentiles; no artificial 200 ms sleep.',
                          'arms':times})
    print('live timings ready',flush=True)
    if not args.time_only:
        verify(lm,tok,bridge)


if __name__ == '__main__':
    main()
