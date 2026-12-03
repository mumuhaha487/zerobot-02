"""Shared-body social histories, neutral sleep and anonymous cold-start probes."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from brain import Brain, FEATURES

MEMBERS, STEPS, DAY = 16, 200, 86400.
MASK = np.array([True, True, False, False])
MODES = ('full', 'no_mb', 'no_body', 'neither')
FIELDS = ('ws', 'counts', 'r', 'anchor', 'cost')
TAILS = ((8, 4), (13, 4, 17), (4,), (4,), (13, 4))
GOOD, BAD, PRICE = .190, -.045, .0725
TC, TF, FUEL_TAU, BASAL = 1.8*3600., 18.*3600., 240.*3600., .11/3600.
PANEL_SEEDS = (91371, 72031, 61298)


def _copy(brain):
    return brain.take(np.arange(brain.n))


def _input(brain, freeze=False, mode='full'):
    q = _copy(brain)
    q.mode(mode)
    if freeze:
        q.freeze()
    return q


def _probe(brain, panel, mode='full'):
    q = _input(brain, freeze=True, mode=mode)
    rng = np.random.default_rng(PANEL_SEEDS[panel])
    out = np.empty((q.n, 16))
    price = np.zeros((q.n, 4), np.float32)
    for i in rng.permutation(16):
        j, side = divmod(int(i), 2)
        primary, minor = 5+j, 5+(j+(1, 3)[side]) % 8
        ratio = rng.uniform(.775, .825)
        x = ratio * FEATURES[primary] + (1.-ratio) * FEATURES[minor]
        q.fast_reset()
        p = q.choose_probs(np.full(q.n, primary, int), price, mask=MASK,
                           sensory=np.broadcast_to(x, (q.n, 8)), duration_ms=200)
        out[:, i] = p[:, 1]
    return out


def _social(mothers, seeds):
    brain = mothers.replicate(MEMBERS)
    brain.fast_reset()
    n, b = brain.n, len(seeds)
    if n != MEMBERS*b:
        raise ValueError('one port-trained mother required per seed')
    # The encounter tape belongs to the world. No RNG, ecology or identity enters the body.
    tape = np.concatenate([np.random.default_rng([int(seed), 6211]).random((STEPS, MEMBERS, 3))
                           for seed in seeds], axis=1)
    good_contact = np.tile(np.repeat([.73, .27], 8), b)
    prices = np.full((n, 4), PRICE, np.float32)
    fuel = np.full(n, 70.)
    low, gains, losses = fuel.copy(), np.zeros(n), np.zeros(n)
    hist = np.zeros((n, 8, 2, 2), np.int32)
    initial = brain.counts[:, 5:, :2, 13:].copy()
    rows = np.arange(n)
    for t in range(STEPS):
        encounter, race, chance = tape[t].T
        key = (8*encounter).astype(int)
        state = 5+key
        p = brain.choose_probs(state, prices, mask=MASK)
        contact = (race < p[:, 1]).astype(int)
        good = chance < np.where(contact==1, good_contact, 1.-good_contact)
        terminal = np.where(good, 3, 0)
        amount = np.where(good, GOOD, BAD)
        nxt = (8*tape[(t+1) % STEPS, :, 0]).astype(int)+5
        brain.event(state, contact, nxt, terminal, p)
        # Fuel settles at the closing boundary of the 200-ms decision window.
        after = np.clip(fuel + amount - PRICE, 0., 140.)
        net = after-fuel
        brain.credit(terminal, amount, net)
        brain.consolidate(.025)
        hist[rows, key, contact, good.astype(int)] += 1
        gains += np.maximum(net, 0.)
        losses += np.maximum(-net, 0.)
        low = np.minimum(low, after)
        fuel = after
    if np.any(low <= 0):
        raise RuntimeError('unexpected social training death: stop to prevent postmortem credit')
    edges = brain.counts[:, 5:, :2, 13:]-initial
    if not np.array_equal(hist, edges[..., (0, 3)]) or np.any(edges[..., 1:3]):
        raise AssertionError('social graph does not match physical deliveries')
    return brain, dict(fuel=fuel, low=low, gains=gains, losses=losses, hist=hist,
                       tape_sha=[hashlib.sha256(np.ascontiguousarray(tape[:, i*16:(i+1)*16]).tobytes()).hexdigest()
                                 for i in range(b)])


def train_social(mothers, seeds):
    if mothers.n != len(seeds):
        raise ValueError('seed/mother mismatch')
    live, train = _social(mothers, seeds)
    replica, _ = _social(mothers, seeds)
    a, b = live.as_arrays(), replica.as_arrays()
    if not all(np.array_equal(a[k], b[k]) for k in a) or not np.array_equal(live.w, replica.w):
        raise AssertionError('same-history independent retraining mismatch')
    gallery = _probe(live, 0)
    replica_equal_panel = _probe(replica, 0)
    if not np.array_equal(gallery, replica_equal_panel):
        raise AssertionError('same-history equal-panel retraining mismatch')
    return live, dict(train=train, gallery=gallery, gallery_replica=_probe(replica, 2),
                      replica_equal_panel=replica_equal_panel)


def _sleep(fast, slow, fuel, seconds):
    # df/dt=(s-f)/TF, ds/dt=(f-s)/TC and dE/dt=-E/FUEL_TAU-BASAL.
    rate = 1./TF + 1./TC
    integrated_gap = (fast-slow)*(-np.expm1(-rate*seconds)/rate)
    e = fuel*np.exp(-seconds/FUEL_TAU) + BASAL*FUEL_TAU*np.expm1(-seconds/FUEL_TAU)
    return fast-integrated_gap/TF, slow+integrated_gap/TC, np.maximum(0., e)


def sleep_skip_test(kind='snn'):
    rng = np.random.default_rng(752)
    f, s = rng.normal(size=(2, 4, 8, 4))
    e = rng.uniform(30., 90., 4)
    dt = .001
    step = np.array([[1.-dt/TF, dt/TF], [dt/TC, 1.-dt/TC]])
    reports = {}
    for h in (2., DAY):
        ff, ss, ee = _sleep(f, s, e, h)
        if h == 2.:
            f1, s1, e1 = f.copy(), s.copy(), e.copy()
            for _ in range(2000):
                gap = f1-s1
                f1 -= dt*gap/TF
                s1 += dt*gap/TC
                e1 -= dt*(e1/FUEL_TAU+BASAL)
        else:
            m = np.linalg.matrix_power(step, int(h/dt))
            f1, s1 = np.einsum('ij,j...->i...', m, np.stack([f, s]))
            decay = np.linalg.matrix_power(np.array([[1.-dt/FUEL_TAU, -dt*BASAL], [0., 1.]]), int(h/dt))
            e1 = np.maximum(0., e*decay[0, 0]+decay[0, 1])
        q = Brain(len(f), kind=kind)
        q.w[:] = ff
        pa = _probe(q, 1)
        q.w[:] = f1
        pb = _probe(q, 1)
        reports[str(int(h))] = dict(fast_max=float(np.max(abs(ff-f1))), slow_max=float(np.max(abs(ss-s1))),
            fuel_max=float(np.max(abs(ee-e1))), probe_max=float(np.max(abs(pa-pb))))
    if any(max(z['slow_max'], z['fuel_max']) >= .001 or z['probe_max'] >= .01 for z in reports.values()):
        raise AssertionError(reports)
    return reports


def _validate(fields):
    if set(fields) != set(FIELDS):
        raise ValueError('cold whitelist violation')
    n = len(fields['ws'])
    for k, tail in zip(FIELDS, TAILS):
        v = fields[k]
        if v.shape != (n,)+tail or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError('invalid cold array: '+k)


def _cold(src, dst, kind):
    with np.load(src, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    _validate(a)
    brain = Brain.from_arrays(a, kind=kind)
    ports = {f'{mode}_{p}': _probe(brain, p, mode) for mode in MODES for p in (1, 2)}
    np.savez(dst, **brain.as_arrays(), **ports, worker_pid=np.int64(os.getpid()))


def prepare(seeds, kind, mothers, prefix, folder):
    seeds = [int(x) for x in seeds]
    live, info = train_social(mothers, seeds)
    sleeping = _copy(live)
    fast, slow, fuel = live.w.astype(float), live.ws.astype(float), info['train']['fuel']
    f1, _, e1 = _sleep(fast, slow, fuel, 3600.)
    f24, s24, e24 = _sleep(fast, slow, fuel, DAY)
    sleeping.w[:] = f1
    q1h = _probe(sleeping, 1)
    sleeping.w[:], sleeping.ws[:] = f24, s24
    sleeping.fast_reset()
    original = {mode: _probe(sleeping, 1, mode) for mode in MODES}
    fields = sleeping.as_arrays()
    _validate(fields)
    sham = _copy(sleeping)
    for key in FIELDS:
        setattr(sham, key, fields[key].copy())
    sham_probes = {mode: _probe(sham, 1, mode) for mode in MODES}
    perm = np.random.default_rng(38715).permutation(live.n)
    back = np.argsort(perm)
    with tempfile.TemporaryDirectory(dir=folder, prefix='identity_cold_') as tmp:
        src, dst = Path(tmp)/'opaque.npz', Path(tmp)/'restored.npz'
        np.savez(src, **{k: fields[k][perm] for k in FIELDS})
        subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--cold', str(src), str(dst), kind], check=True)
        with np.load(dst, allow_pickle=False) as z:
            if int(z['worker_pid']) == os.getpid():
                raise AssertionError('cold probe did not run in a fresh process')
            restored = {k: z[k][back] for k in FIELDS}
            cold_probes = {mode: [z[f'{mode}_{p}'][back] for p in (1, 2)] for mode in MODES}
    if not all(np.array_equal(restored[k], fields[k]) for k in FIELDS):
        raise AssertionError('cold round-trip changed persistent state')
    cold = Brain.from_arrays(restored, kind=kind)
    info.update(original=original, sham_probes=sham_probes, cold_probes=cold_probes, q1h=q1h, e1=e1, e24=e24,
                skip=sleep_skip_test(kind), prefix=str(prefix))
    return live, cold, info


def _gap(p):
    return float(p[:8].mean()-p[8:].mean())


def _mad(a, b):
    return float(np.mean(np.abs(a-b)))


def _match(g, q, rng, null=False):
    subs, nulls = [], []
    for h in (0, 8):
        order = rng.permutation(8)
        d = np.abs(q[h:h+8, None] - g[None, h+order]).mean(axis=2)
        first = np.isclose(d, d.min(axis=1, keepdims=True), rtol=0., atol=1.e-12)
        share = first/first.sum(axis=1, keepdims=True)
        truth = np.argsort(order)
        subs.append(float(share[np.arange(8), truth].mean()))
        if null:
            perm = rng.random((256, 8)).argsort(axis=1)
            nulls.append(float(share[np.arange(8), truth[perm]].mean()))
    return subs, nulls


def _blind(g, queries, seed):
    rng = np.random.default_rng([int(seed), 65136])
    records = [_match(g, q, rng, True) for q in queries]
    subs, nulls = zip(*records)
    return dict(accuracy=float(np.mean(subs)), null_mean=float(np.mean(nulls)), sub_accuracy=subs,
                sub_null=nulls, null_permutations=256)


def _finite(g, queries, seed):
    scores = {}
    for n in (4, 16, 64):
        rng = np.random.default_rng([int(seed), 7283, n])
        reps = []
        for _ in range(8):
            gallery = rng.binomial(n, np.clip(g, 0., 1.))/n
            qs = [rng.binomial(n, np.clip(q, 0., 1.))/n for q in queries]
            reps.append(float(np.mean([_match(gallery, q, rng)[0] for q in qs])))
        scores[str(n)] = dict(mean=float(np.mean(reps)), repeats=reps)
    return scores


def _donors(seeds):
    cross, within = [], []
    for k, seed in enumerate(seeds):
        rng = np.random.default_rng([int(seed), 8756])
        pi = rng.permutation(8)
        cross.extend(k*16+np.r_[8+pi, np.argsort(pi)])
        for h in (0, 8):
            cycle = rng.permutation(8)
            within.extend(k*16+h+np.roll(cycle, 1)[np.argsort(cycle)])
    return dict(cross=np.asarray(cross), within=np.asarray(within))


def _surgeries(cold, seeds, arm, host):
    fields = cold.as_arrays()
    pairs = _donors(seeds)
    all_results = [{} for _ in seeds]
    for group, partner in pairs.items():
        donor = host[partner]
        fields_swapped = {k: v[partner] if k=='ws' else v.copy() for k, v in fields.items()}
        graph_swapped = {k: v.copy() if k=='ws' else v[partner] for k, v in fields.items()}
        full_swapped = {k: v[partner] for k, v in fields.items()}
        def read(a):
            return _probe(Brain.from_arrays(a, kind=cold.kind), 1, arm)
        surgeries = {'ws_only':read(fields_swapped), 'graph_only':read(graph_swapped), 'both':read(full_swapped)}
        fields_swapped['ws'][:] = fields['ws']
        rescued = read(fields_swapped)
        for k in range(len(seeds)):
            sl = slice(16*k, 16*(k+1))
            d0 = _mad(host[sl], donor[sl])
            err = _mad(rescued[sl], host[sl])
            m = {tag:_mad(probs[sl], donor[sl]) for tag, probs in surgeries.items()}
            transfer = {tag:(1.-x/d0 if d0>1.e-12 else None) for tag, x in m.items()}
            gate = dict(d0=d0>=.1, transfer=transfer['ws_only'] is not None and transfer['ws_only']>=.5,
                        rescue=err<=.03)
            all_results[k][group] = dict(pairs=(partner[sl]-16*k).tolist(), d0=d0, dj=m,
                transfer=transfer, rescue=err, gates=gate, passes=all(gate.values()))
    return all_results


def assess(live, cold, seeds, arm, metadata):
    if arm not in MODES:
        raise ValueError('unknown lesion: '+str(arm))
    tr = metadata['train']
    qs = metadata['cold_probes'][arm]
    sham = metadata['sham_probes'][arm]
    restored_probe = _probe(cold, 1, arm)
    if not np.array_equal(restored_probe, qs[0]):
        raise AssertionError('opaque row permutation or process changed cold-start readout')
    cold_fields = cold.as_arrays()
    blank = _probe(Brain(cold.n, kind=cold.kind), 1, arm)
    lesion_gallery = metadata['gallery'] if arm=='full' else _probe(live, 0, arm)
    surgery = _surgeries(cold, seeds, arm, qs[0])
    out = []
    for k, seed in enumerate(seeds):
        sl = slice(k*16, (k+1)*16)
        g, queries = metadata['gallery'][sl], [q[sl] for q in qs]
        q = queries[0]
        dt, d24 = _gap(g), _gap(q)
        ratio = d24/dt if dt>1.e-12 else None
        who = _blind(g, queries, seed)
        restored = _mad(q, metadata['original'][arm][sl])
        sham_err, erased = _mad(sham[sl], metadata['original'][arm][sl]), abs(_gap(blank[sl]))
        same_hist = _mad(g, metadata['gallery_replica'][sl])
        branch = dict(train_gap=dt>=.1, cold_gap=d24>=.1,
                      opposed=bool(q[:8].mean()>.5>q[8:].mean()), same_history=same_hist<=.03)
        training_deaths, sleep_deaths = int(np.sum(tr['low'][sl]<=0.)), int(np.sum(metadata['e24'][sl]<=0.))
        gates = dict(train_gap=dt>=.1, retention=ratio is not None and ratio>=.7,
                     eight_way=who['accuracy']>=.5, erase=erased<=.03, restore=restored<=.03,
                     sham=sham_err<=.03, survived=(training_deaths+sleep_deaths)==0)
        signatures = {tag:hashlib.sha256(np.ascontiguousarray(cold_fields[tag][sl]).tobytes()).hexdigest() for tag in FIELDS}
        out.append(dict(seed=int(seed), d_train=dt, d24=d24, retention=ratio, id8=who['accuracy'],
            label_shuffle=who['null_mean'], d5_pass=all(gates.values()), d5_gates=gates,
            failure=[k for k,v in gates.items() if not v], d1_branch=all(branch.values()), d1_branch_gates=branch,
            same_history_error=same_hist, eco_means=[float(q[:8].mean()), float(q[8:].mean())],
            same_history_equal_panel_mad=_mad(g, metadata['replica_equal_panel'][sl]),
            d_1h_intact=_gap(metadata['q1h'][sl]), restore_original_mad=restored, sham_mad=sham_err,
            erase_directed=erased, erase_baseline_mad=_mad(blank[sl], .5), cold_hash=signatures,
            anonymous_permutation_mad=_mad(restored_probe[sl], q), fresh_process_probe=True,
            id8_subscores=who['sub_accuracy'], label_shuffle_subscores=who['sub_null'],
            lesion_gallery_d_train=_gap(lesion_gallery[sl]), matched_lesion_id8=_blind(lesion_gallery[sl],queries,seed)['accuracy'],
            finite_action_id8=_finite(g,queries,seed), surgeries=surgery[k],
            training=dict(windows=STEPS, deaths=training_deaths, social_graph_ledger_matched=True, minima=tr['low'][sl].tolist(),
                energy_end=tr['fuel'][sl].tolist(), gains=tr['gains'][sl].tolist(), losses=tr['losses'][sl].tolist(),
                tape_sha256=tr['tape_sha'][k], social_counts=tr['hist'][sl].tolist()),
            sleep=dict(seconds=int(DAY), neutral_windows=432000, reward=0., deaths=sleep_deaths,
                energy_1h=metadata['e1'][sl].tolist(), energy_24h=metadata['e24'][sl].tolist(),
                metabolic_loss=(tr['fuel'][sl]-metadata['e24'][sl]).tolist(), skip_check=metadata['skip']),
            gallery=g.tolist(), cold_q1=q.tolist(), cold_q2=queries[1].tolist()))
    return out


if __name__ == '__main__':
    if len(sys.argv)!=5 or sys.argv[1]!='--cold':
        raise SystemExit('usage: identity.py --cold INPUT OUTPUT snn|rate')
    _cold(*sys.argv[2:])
