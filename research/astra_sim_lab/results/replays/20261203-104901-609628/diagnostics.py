"""Secondary tests on first passage, praise specificity, and memory without spikes."""
from collections import defaultdict
import csv
import gzip

from experiments import OUT, FLIP, N, Organism, chosen, make_tape, np, save
from stats_lab import holm, paired, summary
from twins import GROW, grow, probe


def random_recovery(actions, rng, post_rich, reps=4096):
    # Keep survival and foraging opportunities; randomly choose left/right.
    a = actions[FLIP:]; food = np.isin(a, [1,2]); n = len(a)
    if n < 18:
        return 0., float((N - FLIP)*.2)
    match = (rng.integers(1,3,(reps,n)) == post_rich) & food
    def moving(x):
        cs = np.concatenate([np.zeros((*x.shape[:-1],1)), x.cumsum(-1)], axis=-1)
        return cs[...,16:] - cs[...,:-16]
    k = moving(food)
    ok = (moving(match) >= .65*k) & (k >= 4)
    ok = ok[:, 2:] & ok[:, 1:-1] & ok[:, :-2]
    use = ok.any(1)
    return float(use.mean()), float(np.where(use, ok.argmax(1)+18, N-FLIP).mean()*.2)


def main():
    version = chosen(); e3 = defaultdict(list); agents = defaultdict(list)
    with gzip.open(OUT/'e3_trace.csv.gz', 'rt', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            agents[int(r['seed']), r['mode']].append(r)
    for (s,m), rows in agents.items():
        actions = np.array([int(r['action']) for r in rows]); ev = np.array([int(r['event']) for r in rows]); fire = np.array([int(r['fire']) for r in rows])
        p, lag = random_recovery(actions, np.random.default_rng([912,s]), 3-int(rows[0]['rich']))
        e3[m].append(dict(seed=s, null_recovery=p, null_lag=lag, quiet_n=int(sum(ev == 0)), quiet_contacts=int(sum((ev == 0) & (actions == 3))), quiet_wake=float(fire[ev == 0].mean())))
    per_seed = []
    with gzip.open(OUT/'e4_probes.csv.gz','rt',encoding='utf-8') as f:
        p0 = defaultdict(list)
        for r in csv.DictReader(f):
            if r['branch'] in ('A0','A1','B0','B1'):
                p0[int(r['seed']),r['branch'],int(r['event'])].append(float(r['probs'].split()[3]))
    for s in range(301,313):
        row = dict(seed=s)
        for ev, label in enumerate(('quiet','praise','criticism','novelty')):
            a = np.mean([np.mean(p0[s,k,ev]) for k in ('A0','A1')]); b = np.mean([np.mean(p0[s,k,ev]) for k in ('B0','B1')])
            row[label] = a-b
            if ev == 1:
                row.update(full_a=a, full_b=b)
        row['specificity'] = row['praise'] - row['criticism']
        naive = probe(Organism(s,'full',version),s)
        row['naive_praise'] = naive['p'][naive['event'] == 1,3].mean()
        diff = []
        for j in (0,1):
            scores = []; tape = make_tape([803,s,j], GROW)
            for eco in ('gentle','trap'):
                scalar = Organism(s,'scalar',version); grow(scalar,tape,eco,GROW)
                pk = probe(scalar,s); scores.append(pk['p'][pk['event'] == 1,3].mean())
            diff.append(scores[0]-scores[1])
        row['scalar_praise'] = float(np.mean(diff)); row['full_minus_scalar'] = row['praise'] - row['scalar_praise']
        per_seed.append(row)
    out = dict(e3={k:{n:summary([z[n] for z in vals]) for n in ('null_recovery','null_lag','quiet_wake','quiet_contacts','quiet_n')} for k,vals in e3.items()},
               e4={k:summary([r[k] for r in per_seed]) for k in ('full_a','full_b','naive_praise','quiet','praise','criticism','novelty')},
               secondary_tests=holm({k:paired([r[k] for r in per_seed]) for k in ('specificity','scalar_praise','full_minus_scalar')}),
               e3_seed_rows=e3, e4_seed_rows=per_seed)
    save('diagnostics.json',out)


if __name__ == '__main__':
    main()
