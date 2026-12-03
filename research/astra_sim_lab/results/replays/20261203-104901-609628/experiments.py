"""Paired developmental pilots, E3 cohort, and replay timing."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np

from environment import DT, World, make_tape
from organism import Organism
from stats_lab import adaptation, ent, holm, paired, state_action_info, summary

OUT = Path(__file__).resolve().parent / 'results'
MODES = ('full', 'scalar', 'frozen', 'noise')
N, FLIP = 240, 80


def native(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(str(type(v)))


def save(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=native), encoding='utf-8')


def trajectory(seed, mode, version, n=N, flip=FLIP):
    tape = make_tape([1907, seed], n)
    world = World(tape, flip)
    agent = Organism(seed, mode, version)
    reward = 0.
    rows = []
    for t in range(n):
        x = world.observe(t)
        y = agent.step(x, reward, tape.u[t])
        action, fire = int(y['action']), bool(y['fire'])
        probs = np.asarray(y['probs'])
        assert np.all(probs >= 0) and abs(sum(probs) - 1) < 1e-6 and (fire or action == 0)
        r, breach = world.advance(t, action, fire, y['entropy'] / np.log(5.))
        rows.append(dict(t=t, obs=x, reward_in=reward, u=tape.u[t], event=int(tape.event[t]), rich=world.site(t),
                         reward_out=r, breach=breach, dead=world.dead, action=action, fire=fire, probs=probs.copy(),
                         state=np.asarray(y['state']).copy(), mods=np.asarray(y['mods']).copy(), pad=np.asarray(y['pad']).copy(),
                         entropy=y['entropy'], rates=np.asarray(y['rate_hz']).copy(), salience=y['salience'], threshold=y['threshold']))
        if world.dead:
            agent.terminal(r)
            break
        reward = r
    actions = np.array([r['action'] for r in rows]); times = np.arange(len(rows))
    state = np.array([r['state'] for r in rows]); fire = np.array([r['fire'] for r in rows])
    mi, raw = state_action_info(state, actions, times, flip)
    awake_mi, _ = state_action_info(state[fire], actions[fire], times[fire], flip)
    lag, success = adaptation(actions, flip, 3 - tape.initial_site, n)
    action_freq = np.bincount(actions, minlength=5) / len(rows)
    breaches = sum(r['breach'] for r in rows)
    def rich_rate(mask):
        choices = [a == rows[t]['rich'] for t, a in enumerate(actions) if mask[t] and a in (1, 2)]
        return float(np.mean(choices)) if choices else None
    m = dict(seed=seed, mode=mode, version=version, windows=len(rows), survival_s=len(rows) * DT, dead=world.dead,
             hvs=sum(not (r['breach'] or r['dead']) for r in rows) / n, breach_rate=breaches / len(rows),
             recovery_s=lag, recovered=success, pre_rich=rich_rate(times < flip), post_rich=rich_rate(times >= flip),
             wake=fire.mean(), active_idle=((actions == 0) & fire).sum() / max(1, fire.sum()), action_freq=action_freq,
             mi_excess_bits=mi, mi_raw_bits=raw, awake_mi_excess_bits=awake_mi,
             action_entropy_bits=ent(action_freq), effective_actions=2 ** ent(action_freq))
    return m, rows


def pilot():
    data = [trajectory(s, m, v)[0] for v in (1, 2) for s in range(31, 35) for m in MODES]
    by_v = {v: {m: summary([x['hvs'] for x in data if x['mode'] == m and x['version'] == v]) for m in MODES} for v in (1, 2)}
    pick = 2 if by_v[2]['full']['mean'] > by_v[1]['full']['mean'] else 1
    save('pilot.json', dict(versions=by_v, selected=pick, rows=data))
    print('Pilot HVS:', by_v, 'selected', pick, flush=True)


def chosen():
    return json.loads((OUT / 'pilot.json').read_text(encoding='utf-8'))['selected']


def e3():
    version = chosen(); metrics = []
    OUT.mkdir(exist_ok=True)
    with gzip.open(OUT / 'e3_trace.csv.gz', 'wt', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed', 'mode', 't', 'event', 'rich', 'obs', 'action', 'fire', 'probs', 'state', 'mods', 'pad', 'rate_hz', 'salience', 'threshold', 'reward', 'breach', 'dead'])
        for seed in range(101, 117):
            for mode in MODES:
                m, rows = trajectory(seed, mode, version); metrics.append(m)
                for r in rows:
                    def vector(key):
                        return ' '.join(format(float(x), '.7g') for x in np.ravel(r[key]))
                    writer.writerow([seed, mode, r['t'], r['event'], r['rich'], vector('obs'), r['action'], int(r['fire']),
                                     vector('probs'), vector('state'), vector('mods'), vector('pad'), vector('rates'), r['salience'], r['threshold'],
                                     r['reward_out'], int(r['breach']), int(r['dead'])])
            if seed % 4 == 0:
                print('E3 complete through seed', seed, flush=True)
    keys = ['survival_s', 'dead', 'hvs', 'breach_rate', 'recovery_s', 'recovered', 'pre_rich', 'post_rich', 'wake', 'active_idle',
            'mi_excess_bits', 'mi_raw_bits', 'awake_mi_excess_bits', 'effective_actions', 'action_entropy_bits']
    group = {m: [r for r in metrics if r['mode'] == m] for m in MODES}
    stats = {m: {k: summary([r[k] for r in rows]) for k in keys} for m, rows in group.items()}
    tests = {m: paired([a['hvs'] - b['hvs'] for a, b in zip(group['full'], group[m], strict=True)]) for m in MODES[1:]}
    save('e3.json', dict(version=version, seeds=list(range(101, 117)), horizon=N, flip=FLIP, groups=stats, tests=holm(tests), rows=metrics))


def timing():
    version = chosen(); measurements = []
    for seed in range(101, 107):
        _, rows = trajectory(seed, 'full', version)
        for repeat in range(4):
            for force in ([False, True] if (seed + repeat) % 2 else [True, False]):
                agent = Organism(seed, 'full', version)
                calls = 0; t0 = perf_counter()
                for r in rows:
                    calls += agent.step(r['obs'], r['reward_in'], r['u'], force=force)['fire']
                elapsed = perf_counter() - t0
                measurements.append(dict(seed=seed, repeat=repeat, force=force, calls=int(calls), windows=len(rows), elapsed_s=elapsed))
    times = {f: [r for r in measurements if r['force'] == f] for f in [False, True]}
    save('timing.json', dict(runs=measurements, gate_over_always_time=sum(r['elapsed_s'] for r in times[False]) / sum(r['elapsed_s'] for r in times[True]),
                            gate_over_always_calls=sum(r['calls'] for r in times[False]) / sum(r['calls'] for r in times[True])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['pilot', 'e3', 'timing']); args = p.parse_args()
    globals()[args.stage]()
