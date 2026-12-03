"""R3 D4: experience, discovery and frozen interventions for a single shared brain."""
import hashlib
import itertools
import os
from pathlib import Path

for _var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'
import numpy as np


K, EMPTY = 4, 4
LAW_SEED = 270131
PROBES, MAPS, STEPS = 1024, 32, 160
CONDITIONS = ('full', 'blocked', 'sham', 'devalued')
MODES = ('full', 'no_mb', 'no_body', 'neither')


def _law():
    g = np.random.default_rng(LAW_SEED)
    product = g.permutation(K)
    compatibility = np.full((K + 1, K), -1, dtype=int)
    for m in range(K):
        sockets = g.choice(K, 2, replace=False)
        compatibility[m, sockets] = g.choice(K, 2, replace=False)
    return product, compatibility, g.permutation([-.045, .035, .090, .190])


PRODUCT, COMPAT, UTILITY = _law()


def rnd(seeds, tag, shape):
    return np.stack([np.random.default_rng([int(s), tag]).random(shape) for s in seeds])


def choose(p, slots, u):
    physical = np.take_along_axis(p, slots, axis=1)
    j = (np.cumsum(physical, axis=1) < u[:, None]).sum(1).clip(0, K - 1)
    return slots[np.arange(len(p)), j]


def operate(m, a, condition='full', cut=None):
    outcome = COMPAT[m, a]
    nxt = np.where(outcome >= 0, EMPTY, PRODUCT[a])
    shadow = nxt.copy()
    if cut is not None:
        hit = (m == EMPTY) & (a == cut)
        if condition == 'blocked':
            nxt[hit] = EMPTY
        elif condition == 'sham':
            shadow[hit] = EMPTY
    return outcome, nxt, shadow


def catalog():
    for n in (2, 3, 4):
        for q in itertools.product(range(K), repeat=n):
            m, z = EMPTY, -1
            for a in q:
                if z >= 0:
                    break
                z = int(COMPAT[m, a])
                m = EMPTY if z >= 0 else PRODUCT[a]
            else:
                if z >= 0:
                    yield q, z


def port_train(seeds, kind):
    from brain import Brain

    b = Brain(len(seeds), kind=kind)
    tape = rnd(seeds, 197, (700, 12))
    n = len(seeds)
    idx = np.arange(n)
    energy, deaths = np.full(n, .65), np.zeros(n, int)
    terminal, amount, debit = np.full(n, -1), np.zeros(n), np.zeros(n)
    for cy in range(700):
        tx = tape[:, cy]
        m = np.full(n, EMPTY)
        slots, price = np.argsort(tx[:, :4], axis=1), .011 + .014 * tx[:, 4:8]
        for t in range(4):
            b.credit(terminal, amount, amount - debit)
            energy = np.clip(energy + amount - debit, 0, 1)
            dead = energy <= 0
            if dead.any():
                deaths += dead
                energy[dead] = .65
                m[dead] = EMPTY
                b.fast_reset(dead)
            p = b.choose_probs(m, price)
            act = choose(p, slots, tx[:, 8 + t])
            terminal, nxt, _ = operate(m, act)
            b.event(m, act, nxt, terminal, p)
            m, debit = nxt, price[idx, act]
            amount = np.where(terminal >= 0, UTILITY[terminal], 0.)
        b.consolidate(.025)
    b.credit(terminal, amount, amount - debit)
    b.fast_reset()
    b.port_deaths = deaths.tolist()
    return b


def _layout(body, seeds, members, maps):
    n = len(seeds)
    if body.n != n * members or maps % members:
        raise ValueError('Each block must have equal opportunities for every member')
    return np.repeat(np.arange(n * members), maps // members)


def _probe(b, seeds, members, condition='full', prefix=(), *, tag=679, samples=PROBES, audit=False):
    # A cloned lane is an independent fresh probe, not a repeated choice in one world.
    lanes = _layout(b, seeds, members, samples)
    tape = rnd(seeds, tag, (samples, 12)).reshape(-1, 12)
    n = len(tape)
    ticks = 4
    actions = np.empty((n, ticks), dtype=np.int8)
    out = np.empty_like(actions)
    cost = np.empty((n, ticks))
    pfirst = np.empty((n, K))
    price = .011 + .014 * tape[:, 4:8]
    counts = np.zeros((len(seeds), 4), dtype=np.int64)
    slices = (slice(i*samples+j, i*samples+min(j+512,samples))
              for i in range(len(seeds)) for j in range(0, samples, 512))
    for ix in slices:
        c = b.take(lanes[ix]); c.fast_reset()
        tx = tape[ix]; slots = np.argsort(tx[:, :4], axis=1)
        m = np.full(len(tx), EMPTY); rows = np.arange(len(tx))
        for t in range(ticks):
            p = c.choose_probs(m, price[ix]); a = choose(p, slots, tx[:, 8 + t])
            if t == 0:
                pfirst[ix] = p
                if audit:
                    counts[ix.start//samples, :2] += [c.gated, c.backups]
            z, m, _ = operate(m, a, condition, prefix[0] if prefix else None)
            actions[ix, t], out[ix, t], cost[ix, t] = a, z, price[ix][rows, a]
        if audit:
            counts[ix.start//samples, 2:] += [c.gated, c.backups]
    def fold(x):
        return x.reshape(len(seeds), samples, *x.shape[1:])
    result = tuple(fold(x) for x in (actions, out, cost, price, pfirst))
    return (*result, counts) if audit else result


def discover(trained_full, seeds, members):
    from brain import Brain

    b = trained_full.replicate(1); b.mode('full'); b.freeze()
    raw = Brain(b.n, kind=b.kind); raw.freeze()
    a0, _, _, _, _ = _probe(raw, seeds, members, tag=211)
    actions, output, spend, price, _ = _probe(b, seeds, members, tag=211)
    options = []
    for q, k in catalog():
        n = len(q)
        on = (actions[:, :, :n] == q).all(-1)
        pre = (a0[:, :, :n] == q).all(-1).mean(1)
        post = on.mean(1)
        obs = (np.where(output[:, :, :n] >= 0, UTILITY[output[:, :, :n]], 0.) - spend[:, :, :n]).sum(-1)
        force = UTILITY[k] - price[:, :, list(q)].sum(-1)
        # R2's paired comparison against unchosen alternatives, at identical initial prices.
        lift = np.array([(f[~mask] - o[~mask]).mean() for mask, f, o in zip(on, force, obs)])
        cov = int((post > 0).sum()); gain = float((post - pre).mean())
        ok = cov >= 6 and post.mean() >= .18 and gain >= .08 and lift.mean() >= .04
        options.append(dict(sequence=list(q), outcome=k, coverage=cov, post=float(post.mean()),
                            pre=float(pre.mean()), gain=gain, net_lift=float(lift.mean()), eligible=bool(ok),
                            per_block=dict(pre=pre.tolist(), post=post.tolist(), net_lift=lift.tolist())))
    options.sort(key=lambda x: (not x['eligible'], -x['post'] * x['net_lift'], x['sequence']))
    best = options[0]
    return dict(seeds=list(map(int, seeds)), sequence=best['sequence'], outcome=best['outcome'],
                eligible=best['eligible'], selected=best, catalog=options, members=int(members),
                opportunities_per_block=PROBES, layout_tag=211, law_seed=LAW_SEED,
                material=PRODUCT.tolist(), compatibility=COMPAT.tolist(), utility=UTILITY.tolist(),
                world_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def _live(b, seeds, members, condition, prefix, k, *, maps=MAPS, steps=STEPS):
    lanes = _layout(b, seeds, members, maps)
    c = b.take(lanes); c.fast_reset()
    n = len(lanes); idx = np.arange(n)
    tape = rnd(seeds, 491, (maps, steps // 4, 12)).reshape(n, steps // 4, 12)
    energy = np.full(n, .59); alive = np.ones(n, bool)
    ok, lifespan = np.zeros(n, int), np.zeros(n, int)
    pending, net = np.zeros(n), np.zeros(n)
    utility = UTILITY.copy()
    if condition == 'devalued':
        utility[k] = -.045
    for cy in range(steps // 4):
        tx = tape[:, cy]; m = np.full(n, EMPTY)
        slots, price = np.argsort(tx[:, :4], axis=1), .011 + .014 * tx[:, 4:8]
        for t in range(4):
            p = c.choose_probs(m, price); a = choose(p, slots, tx[:, 8 + t])
            z, m, _ = operate(m, a, condition, prefix[0])
            charge = price[idx, a]
            net += np.where(alive, pending - charge, 0.)
            energy = np.clip(energy + pending - charge, 0., 1.)
            alive &= energy > 0
            ok += (energy >= .32) & alive; lifespan += alive
            pending = np.where(z >= 0, utility[z], 0.)
    return tuple(x.reshape(len(seeds), maps) for x in (ok, lifespan, net))


def _expose(parent, k, mode, condition):
    b = parent.replicate(1); b.mode(mode); b.fast_reset()
    w, ws = b.w.copy(), b.ws.copy()
    for _ in range(16):
        for z, u in enumerate(UTILITY):
            b.passive(z, -.045 if (condition == 'devalued' and z == k) else float(u))
    if not np.array_equal(w, b.w) or not np.array_equal(ws, b.ws):
        raise AssertionError('Passive exposure must not update body weights')
    b.freeze()
    return b


def _condition(parent, seeds, members, q, k, mode, condition):
    pre = parent.r[:, k].reshape(len(seeds), members)
    b = _expose(parent, k, mode, condition)
    post = b.r[:, k].copy().reshape(len(seeds), members)
    a, _, _, _, p = _probe(b, seeds, members, condition, q)
    ok, life, net = _live(b, seeds, members, condition, q, k)
    seq = (a[:, :, :len(q)] == q).all(-1); first = a[:, :, 0] == q[0]
    return [dict(seq=float(seq[i].mean()), init=float(first[i].mean()),
                 init_probability=float(p[i, :, q[0]].mean()), hvs=float(ok[i].sum() / (MAPS * STEPS)),
                 seq_num=int(seq[i].sum()), first_num=int(first[i].sum()), probe_n=PROBES,
                 terminal_before=float(pre[i].mean()), terminal_value=float(post[i].mean()),
                 target_amount=float(-.045 if condition == 'devalued' else UTILITY[k]),
                 hvs_num=int(ok[i].sum()), hvs_den=MAPS * STEPS, survival_windows=float(life[i].mean()),
                 net=float(net[i].mean()), member_hvs=(ok[i].reshape(members, -1).mean(1) / STEPS).tolist(),
                 member_seq=seq[i].reshape(members, -1).mean(1).tolist(),
                 member_init=first[i].reshape(members, -1).mean(1).tolist()) for i in range(len(seeds))]


def run_assay(brain, seeds, members, sequence, arm):
    q = tuple(map(int, sequence)); k = dict(catalog())[q]
    if arm not in MODES:
        raise ValueError(f'Unknown lesion mode {arm}')
    rows = [dict(seed=int(s), arm=arm) for s in seeds]
    for condition in CONDITIONS:
        data = _condition(brain, seeds, members, q, k, arm, condition)
        for row, measure in zip(rows, data):
            row[condition] = measure
    for row in rows:
        f, blocked, sham, dv = (row[x] for x in CONDITIONS)
        if f != sham:
            raise AssertionError('Shadow cut must be physically and behaviorally cost matched')
        row.update(gain=f['hvs'] - blocked['hvs'], placebo=f['hvs'] - sham['hvs'],
                   seq_drop=f['seq'] - dv['seq'], init_drop=f['init'] - dv['init'],
                   init_probability_drop=f['init_probability'] - dv['init_probability'])
        row['passed'] = bool(row['gain'] >= .08 and abs(row['placebo']) <= .03 and row['seq_drop'] >= .20)
    return rows


def run_value_control(parent, seeds, members, sequence):
    """Hold GWT's pre-decision mismatch fixed while restoring only the planner's target value."""
    q = tuple(map(int, sequence)); k = dict(catalog())[q]
    full = _expose(parent, k, 'full', 'full')
    deval = _expose(parent, k, 'full', 'devalued')
    sham = deval.replicate(1)
    gap = deval.r[:, k] - deval.anchor[:, k]
    sham.r[:, k] = full.r[:, k]
    sham.anchor[:, k] = sham.r[:, k] - gap
    shift_error = np.max(np.abs((sham.r - sham.anchor) - (deval.r - deval.anchor)), axis=1)
    if np.max(shift_error) > 1.e-6:
        raise AssertionError('Artificial surprise does not match the actual exposure')
    rows = [dict(seed=int(seed), max_mismatch_error=float(shift_error.reshape(len(seeds),members)[i].max()))
            for i, seed in enumerate(seeds)]
    for name, brain in [('full', full), ('devalued', deval), ('sham_surprise', sham)]:
        actions, _, _, _, p, counts = _probe(brain, seeds, members, prefix=q, audit=True)
        seq = (actions[:, :, :len(q)] == q).all(-1)
        first = actions[:, :, 0] == q[0]
        for i, row in enumerate(rows):
            ix = slice(i*members,(i+1)*members)
            row[name] = dict(seq=float(seq[i].mean()), init=float(first[i].mean()),
                init_probability=float(p[i,:,q[0]].mean()), gate_rate=float(counts[i,2]/(PROBES*4)),
                backup_rate=float(counts[i,3]/(PROBES*4)), first_gate_rate=float(counts[i,0]/PROBES),
                first_backup_rate=float(counts[i,1]/PROBES), gate_n=int(counts[i,2]), backup_n=int(counts[i,3]),
                decisions=PROBES*4, probes=PROBES, target_value=float(brain.r[ix,k].mean()),
                target_anchor=float(brain.anchor[ix,k].mean()), target_discrepancy=float((brain.r[ix,k]-brain.anchor[ix,k]).mean()))
    for row in rows:
        d, h = row['devalued'], row['sham_surprise']
        if any(d[key] != h[key] for key in ('first_gate_rate','first_backup_rate')):
            raise AssertionError('Freshly ignited gate differs before the first action')
        row.update(seq_value_effect=h['seq']-d['seq'], first_value_effect=h['init_probability']-d['init_probability'])
    return rows
