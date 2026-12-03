"""Crossed histories, common probes, frozen-weight transplants and live washout."""
import csv
import gzip

from experiments import OUT, Organism, World, chosen, make_tape, np, save
from stats_lab import holm, js, paired, summary

GROW, BLOCK = 200, 24
SIGNALS = np.array([[0., .06], [1., .12], [-1., .12], [0., .96]])


def grow(agent, tape, ecology, n):
    w = World(tape, n, ecology); reward = 0.; deaths = 0; engagements = 0
    for t in range(n):
        y = agent.step(w.observe(t), reward, tape.u[t]); a = int(y['action'])
        engagements += int(a == 3 and tape.event[t] == 1)
        reward, _ = w.advance(t, a, y['fire'], y['entropy'] / np.log(5))
        if w.dead or t == n - 1:
            agent.terminal(reward)
        if w.dead:
            deaths += 1; w = World(tape, n, ecology); reward = 0.
            agent.reset_fast(100000 + agent.seed + t)
    return {'deaths': deaths, 'praise_contacts': engagements, 'learned': agent.long_digest()}


def rebuild(src, other=None, part=None):
    a = Organism(src.seed, src.mode, src.version); a.copy_long_from(src)
    if other is not None:
        a.copy_long_from(other, parts=part)
    a.reset_fast(src.seed + 90000)
    return a


def probe(src, seed):
    a = rebuild(src); a.learning = False; before = a.long_digest()
    rng = np.random.default_rng([19, seed]); out = []
    # Each group of four contains exactly one of each signal; order is counterbalanced by seed.
    for event in np.concatenate([rng.permutation(4) for _ in range(3 * BLOCK // 4)]):
        val, novelty = SIGNALS[event]
        obs = np.array([.64, .68, .53, .21, val, novelty, .0, .0])
        r = a.step(obs, .0, rng.random())
        out.append((event, r['probs'], r['state'], r['pad'], r['mods'], r['fire'], r['action'], r['hidden']))
    assert a.long_digest() == before
    return {k: np.asarray(v) for k, v in zip(('event', 'p', 'state', 'pad', 'mods', 'fire', 'act', 'hidden'), zip(*out))}


def compare(a, b, sel):
    ev = a['event'][sel]; p = a['p'][sel]; q = b['p'][sel]
    def l1(key):
        return np.abs(a[key][sel] - b[key][sel]).mean(axis=0)
    def cosine(key):
        x, y = a[key][sel], b[key][sel]
        norm = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        valid = norm > 1e-12
        return float(np.mean(1 - np.clip((x[valid] * y[valid]).sum(1) / norm[valid], -1, 1))) if valid.any() else 0.
    # idle can mean no ignition or an explicit idle action at ignition; report separately.
    return dict(js_bits=np.mean([js(x, y) for x, y in zip(p, q)]), praise_engage=float((p-q)[ev == 1, 3].mean()),
                quiet_engage=float((p-q)[ev == 0, 3].mean()), idle=float((p-q)[:, 0].mean()),
                actual_idle=float(np.mean(a['act'][sel] == 0) - np.mean(b['act'][sel] == 0)),
                gate_silence=float(np.mean(~a['fire'][sel]) - np.mean(~b['fire'][sel])),
                policy_idle=float(np.mean(p[:, 0]*a['fire'][sel]) - np.mean(q[:, 0]*b['fire'][sel])),
                body_cosine=cosine('state'), hidden_cosine=cosine('hidden'), pad_abs=l1('pad'), mods_abs=l1('mods'))


def average(pairs):
    return {k: np.mean([p[k] for p in pairs], axis=0) for k in pairs[0]}


def main():
    version = chosen(); per_seed = []; slices = [slice(i, i + BLOCK) for i in range(0, 3 * BLOCK, BLOCK)]
    with gzip.open(OUT / 'e4_probes.csv.gz', 'wt', encoding='utf-8', newline='') as f:
        log = csv.writer(f); log.writerow(['seed', 'branch', 't', 'event', 'fire', 'action', 'probs', 'state', 'hidden', 'pad', 'mods'])
        for seed in range(301, 313):
            trained, growth, initial, probes = {}, {}, {}, {}
            for j in (0, 1):
                tape = make_tape([803, seed, j], GROW)
                for eco, label in [('gentle', 'A'), ('trap', 'B')]:
                    a = Organism(seed, 'full', version); k = label + str(j)
                    initial[k] = a.digest(); growth[k] = grow(a, tape, eco, GROW); trained[k] = a
                    probes[k] = probe(a, seed)
            assert len(set(initial.values())) == 1
            sham = Organism(seed, 'full', version)
            grow(sham, make_tape([803, seed, 0], GROW), 'gentle', GROW)
            assert sham.digest() == trained['A0'].digest()
            probes['sham'] = probe(sham, seed)
            for part in ('body', 'cortex', 'all'):
                probes[part] = probe(rebuild(trained['A0'], trained['B0'], part), seed)
            assert all(np.array_equal(probes['all'][k], probes['B0'][k]) and np.array_equal(probes['sham'][k], probes['A0'][k]) for k in probes['A0'])
            # Sensitivity: common retraining in a live gentle world with plasticity re-enabled.
            for k in ('A0', 'B0'):
                a = rebuild(trained[k]); grow(a, make_tape([404, seed], 160), 'gentle', 160); probes[k+'live'] = probe(a, seed)
            for k, p in probes.items():
                for t in range(3 * BLOCK):
                    log.writerow([seed, k, t, p['event'][t], int(p['fire'][t]), p['act'][t], *[' '.join(format(float(x), '.7g') for x in p[name][t]) for name in ('p', 'state', 'hidden', 'pad', 'mods')]])
            def pair(i, j, sel=slice(None)):
                return compare(probes[i], probes[j], sel)
            def matched(sel):
                return average([pair('A0', 'B0', sel), pair('A1', 'B1', sel)])
            cross = average([pair('A0', 'B1'), pair('A1', 'B0')])['js_bits']
            within = average([pair('A0', 'A1'), pair('B0', 'B1')])['js_bits']
            row = dict(seed=seed, initial=initial, growth=growth, matched=matched(slice(None)), blocks=[matched(sel) for sel in slices],
                       cross_tape_js=cross, within_ecology_js=within, excess_js=cross-within,
                       sham=pair('A0', 'sham'), initial_mismatch=False,
                       transplant_remaining_js={k:pair(k, 'B0')['js_bits'] for k in ['A0', 'body', 'cortex', 'all']},
                       after_common_learning=pair('A0live', 'B0live'), before_common_learning=pair('A0', 'B0'))
            per_seed.append(row)
    stages = {str(i): paired([r['blocks'][i]['praise_engage'] for r in per_seed]) for i in range(3)}
    scalar_keys = ['js_bits', 'praise_engage', 'quiet_engage', 'idle', 'actual_idle', 'gate_silence', 'policy_idle', 'body_cosine', 'hidden_cosine']
    result = dict(seeds=list(range(301,313)), version=version, rows=per_seed,
                  global_test=paired([r['matched']['praise_engage'] for r in per_seed]), stages=holm(stages),
                  contrast_js=paired([r['excess_js'] for r in per_seed]),
                  distance={k:summary([r[k] for r in per_seed]) for k in ('cross_tape_js', 'within_ecology_js')},
                  means={k:summary([r['matched'][k] for r in per_seed]) for k in scalar_keys},
                  matched_abs={k: np.mean([r['matched'][k] for r in per_seed], axis=0) for k in ('pad_abs','mods_abs')},
                  transplants={k:summary([r['transplant_remaining_js'][k] for r in per_seed]) for k in ('A0','body','cortex','all')},
                  washout={k:paired([r[k]['praise_engage'] for r in per_seed]) for k in ('before_common_learning','after_common_learning')})
    save('e4.json', result)
    print('E4 praise:', result['global_test'], 'excess JS:', result['contrast_js'], flush=True)


if __name__ == '__main__':
    main()
