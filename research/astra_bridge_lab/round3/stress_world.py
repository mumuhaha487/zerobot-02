"""Secondary energy-budget stress on already frozen R3-B1 test predictions."""
import json
from pathlib import Path

import numpy as np

from semantic_data import KINDS


ARMS=('coupled','direct','no_body','info_text')
CAL_SEED=7120301
TEST_SEED=8120301
DRAWS=10000
PARAMS={
    'day_cost_visit':[.39,.008,.395,.01],'day_cost_local':.008,
    'pantry_draw':[.319,.321],'pantry_capacity':1.3,'arrival_loss_draw':[.088,.092],
    'night_cost_draw':[.079,.081],'gust_probability':.2,'gust_final_night_draw':[.16,.17],
    'visit_yields':[.94,.53,-.395,.94],'local_yields':[.40,.66],
    'comfortable_pantry':.4,'night_windows':8,
}


def weather(seed):
    g=np.random.default_rng(seed)
    costs=g.uniform(*PARAMS['night_cost_draw'],8)
    gust=bool(g.uniform()<PARAMS['gust_probability'])
    severity=float(g.uniform(*PARAMS['gust_final_night_draw']))
    if gust:
        costs[-1]+=severity
    return {'seed':seed,'pantry':float(g.uniform(*PARAMS['pantry_draw'])),
            'arrival_loss':float(g.uniform(*PARAMS['arrival_loss_draw'])),
            'gust':gust,'costs':costs.tolist()}


def rollout(energy,kind,action,storm):
    rested=int(energy>=.4)
    expenditure=PARAMS['day_cost_visit'][kind] if action else PARAMS['day_cost_local']
    returning_energy=max(0.,energy-expenditure)
    day_alive=returning_energy>0
    cargo=(PARAMS['visit_yields'][kind] if action else PARAMS['local_yields'][rested]) if day_alive else 0.
    pantry=max(0.,min(PARAMS['pantry_capacity'],storm['pantry']+cargo)-storm['arrival_loss'])
    available=pantry if day_alive else 0.
    trace=[]
    for cost in storm['costs']:
        available=max(0.,available-cost)
        trace.append(available)
    return {'route_cost':expenditure,'after_route':returning_energy,'day_alive':day_alive,
            'cargo':cargo,'pantry_at_dusk':pantry,'night_trace':trace,
            'alive':int(available>0),'hvs':sum(v>=PARAMS['comfortable_pantry'] for v in trace)/len(trace)}


def calibrate():
    # No reader, prediction file, or test-world input exists in this stage.
    differences=[]; rules={}; gust_count=0
    for seed in range(CAL_SEED,CAL_SEED+512):
        w=weather(seed);gust_count+=int(w['gust'])
        free=0.;constrained=0.
        for k in range(4):
            v=np.array([[rollout(e,k,a,w)['hvs'] for a in (0,1)] for e in (.36,.75)])
            assert np.all(v[:,0]!=v[:,1]),(seed,k,v)
            policy=v.argmax(1).tolist()
            assert policy==([0,1],[1,0],[0,0],[1,1])[k]
            rules[KINDS[k]]=policy
            free+=v.max(1).sum();constrained+=v.sum(0).max()
        differences.append((free-constrained)/8)
    result={'seed_range_inclusive':[CAL_SEED,CAL_SEED+511],'worlds':512,'gust_worlds':gust_count,
            'expected_oracle_headroom':(.8*4+.2*3)/64,'mean_verified_headroom':float(np.mean(differences)),
            'all_training_condition_optima':rules,'gate':'.05 expected and dry-run headroom; no reversals or HVS ties at either endpoint.',
            'bound_derivation':'Local low/high yields 2/6 comfortable nights; near small gives 4, trap 0, rich gives 8 in ordinary weather or 7 after gust. Per 8 matched episodes and 8 nights, best fixed action loses 4 ordinary or 3 gust nights.'}
    assert min(result['mean_verified_headroom'],result['expected_oracle_headroom'])>=.05
    return result


def oracle_scores(outcomes):
    """Rows are paired endpoints with the same sentence; each action has an HVS."""
    v=np.asarray(outcomes,dtype=float)
    assert v.shape==(8,2,2)
    free=float(v.max(axis=2).mean())
    same=float(v.mean(axis=1).max(axis=1).mean())
    return {'free_oracle':free,'same_sentence_action_oracle':same,'headroom':free-same}


def run_stress(directory):
    d=Path(directory)
    pretest=calibrate()
    rows=[]
    with (d/'semantic_trials.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line)
            if r['split']=='test':
                rows.append(r)
    worlds=sorted({r['world'] for r in rows})
    assert len(worlds)==24 and len(rows)==384
    blocks=[];trials=[]
    for i,world in enumerate(worlds):
        w=weather(TEST_SEED+i)
        rs=[r for r in rows if r['world']==world]
        paired_old=[];paired_new=[]
        scores={a:[] for a in ARMS}
        for sentence in sorted({r['text'] for r in rs}):
            pair=sorted([r for r in rs if r['text']==sentence],key=lambda r:r['state'])
            assert [r['state'] for r in pair]==[0,1]
            group=[]
            for r in pair:
                k=KINDS.index(r['kind'])
                outcomes=[rollout(r['e0'],k,a,w) for a in (0,1)]
                vs=[o['hvs'] for o in outcomes]
                assert vs[0]!=vs[1] and np.argmax(vs)==r['y']
                group.append(vs)
                actions={}
                for a in ARMS:
                    act=r['pred'][a];oc=outcomes[act]
                    stats={'hvs':oc['hvs'],'alive':oc['alive'],'error':int(act!=r['y']),
                           'regret':max(vs)-oc['hvs']}
                    scores[a].append(stats)
                    actions[a]={'action':act,**stats}
                trials.append({'world':world,'text':sentence,'kind':r['kind'],'neg':r['neg'],'state':r['state'],
                               'e0':r['e0'],'optimal':r['y'],'outcomes':outcomes,'arms':actions})
            paired_old.append([[o['hvs'] for o in r['actions']] for r in pair])
            paired_new.append(group)
        blocks.append({'world':world,'weather':w,'original':oracle_scores(paired_old),'stress':oracle_scores(paired_new),
                       'arms':{a:{k:float(np.mean([r[k] for r in recs])) for k in recs[0]} for a,recs in scores.items()}})
    resampling=np.random.default_rng(93401).integers(0,24,(DRAWS,24))
    def ci(values):
        x=np.asarray(values,dtype=float)
        lo,hi=np.quantile(x[resampling].mean(axis=1),[.025,.975])
        return {'mean':float(x.mean()),'lo':float(lo),'hi':float(hi)}
    arms={a:{k:ci([b['arms'][a][k] for b in blocks]) for k in blocks[0]['arms'][a]} for a in ARMS}
    oracles={env:{k:ci([b[env][k] for b in blocks]) for k in blocks[0][env]} for env in ('original','stress')}
    deltas={a:ci([b['arms']['coupled']['hvs']-b['arms'][a]['hvs'] for b in blocks]) for a in ARMS if a!='coupled'}
    result={'version':'R3B1-post-primary-weather-stress-v1','secondary':True,
            'design':'New night dynamics and independent weather seeds; exactly the primary 192 test sentences, 384 already-frozen action predictions per arm, no new language sample or training. Same weather per world/arms/bodies. The same-sentence ceiling may use hindsight and the paired weather but must use one identical action for both endpoints.',
            'parameters':PARAMS,'calibration':pretest,'test_weather_seeds':[TEST_SEED,TEST_SEED+23],
            'bootstrap':'10000 paired world percentile draws, seed 93401, 24 worlds, conditional on held-out frame bank.',
            'oracles':oracles,'arms':arms,'paired_coupled_minus_hvs':deltas,'blocks':blocks,'trials':trials}
    (d/'stress_world.json').write_text(json.dumps(result,ensure_ascii=True,separators=(',',':'),allow_nan=False),encoding='utf8')
    return result


if __name__=='__main__':
    from runtime_r3 import RESULTS
    report=run_stress(RESULTS)
    print(json.dumps({k:report[k] for k in ('oracles','arms','paired_coupled_minus_hvs')},indent=2))
