"""Offline checks of published traces, endpoint accounting, and replay determinism."""
from collections import defaultdict
import csv
import gzip
import json

from experiments import MODES, N, OUT, np, save, trajectory
from stats_lab import adaptation, js, paired


def main():
    def load(k):
        return json.loads((OUT/k).read_text(encoding='utf-8'))
    e3, e4 = load('e3.json'), load('e4.json')
    assert paired([0.,0.])['p_flip'] == 1 and js(np.array([1.,0.]),np.array([0.,1.])) == 1
    assert adaptation(np.ones(18),0,1,18) == (3.6,True)
    assert adaptation(np.zeros(18),0,1,18) == (3.6,False)
    traces = defaultdict(list)
    with gzip.open(OUT/'e3_trace.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            traces[int(row['seed']),row['mode']].append(row)
    assert len(traces) == 16*4
    for row in e3['rows']:
        t = traces[row['seed'],row['mode']]; assert len(t) == row['windows']
        assert np.isclose(sum(x['breach'] == x['dead'] == '0' for x in t)/N,row['hvs'])
        assert not any(x['dead'] == '1' for x in t[:-1]); assert int(t[-1]['dead']) == row['dead']
        assert np.isclose(sum(int(x['fire']) for x in t)/len(t),row['wake'])
        for x in t:
            p = np.fromstring(x['probs'],sep=' '); assert abs(p.sum()-1.) < 1e-6 and p[int(x['action'])] > 0
        if row['seed']==101:
            metric, _ = trajectory(101,row['mode'],e3['version'])
            assert metric['hvs']==row['hvs'] and metric['wake']==row['wake'] and np.allclose(metric['action_freq'],row['action_freq'])
    assert all(r['sham']['js_bits']==r['transplant_remaining_js']['all']==0 for r in e4['rows'])
    assert len(e4['rows']) == 12 and all(len(set(r['initial'].values()))==1 for r in e4['rows'])
    save('checks.json', dict(e3_rows=sum(map(len,traces.values())), e3_seed_mode_runs=len(traces),
                            e3_seed_101_replayed=list(MODES), e4_initial_and_sham_checks=12, status='passed'))
    print('Trace accounting, E3 replay, twin hash/sham/transplant and metric edge checks passed.')


if __name__=='__main__':
    main()
