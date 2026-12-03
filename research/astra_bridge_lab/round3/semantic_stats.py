"""Aggregate paired test worlds. No fitting or model selection takes place here."""
from runtime_r3 import RESULTS, save_json

from collections import defaultdict
import json
import numpy as np

from semantic_data import KINDS, PHASES


ARMS=('coupled','direct','no_body','info_text')
DRAWS=np.random.default_rng(93401).integers(0,24,(10000,24))


def interval(vals):
    x=np.asarray(vals,dtype=float)
    assert x.shape==(24,)
    lo,hi=np.percentile(x[DRAWS].mean(axis=1),[2.5,97.5])
    return {'mean':float(x.mean()),'lo':float(lo),'hi':float(hi)}


def action(r,arm):
    return r['y'] if arm=='oracle' else r['pred'][arm]


def stats(rows,arm):
    y=np.array([r['y'] for r in rows])
    pred=np.array([action(r,arm) for r in rows])
    out=[r['actions'][a] for r,a in zip(rows,pred)]
    result={'accuracy':float(np.mean(y==pred)),
            'ba':float(np.mean([np.mean(pred[y==k]==k) for k in np.unique(y)])),
            'deaths':int(sum(1-o['alive'] for o in out))}
    for k in ('hvs','alive','energy','terminal_utility'):
        result[k]=float(np.mean([o[k] for o in out]))
    for threshold in (.3,.5):
        result[f'hvs_at_{threshold}']=float(np.mean([np.asarray(o['trace'])>=threshold for o in out]))
    if arm!='oracle':
        result['endpoint_acc']=float(np.mean([(r['p_rested'][arm]>.5)==bool(r['state']) for r in rows]))
    return result


def swap(rows,arm):
    sensitive=[]; invariant=[]; temps=[]; directional_margin=[]
    by=defaultdict(list)
    for r in rows:
        by[r['text']].append(r)
    for rs in by.values():
        low,high=sorted(rs,key=lambda r:r['state'])
        assert low['state']==0 and high['state']==1 and low['phase']==high['phase']
        a,b=action(low,arm),action(high,arm)
        record=[float(a!=b),float(a==low['y'] and b==high['y'])]
        if low['y']!=high['y']:
            sensitive.append(record)
            margin=high['p_visit'][arm]-low['p_visit'][arm]
            directional_margin.append(float(margin*(high['y']-low['y'])>0))
        else:
            invariant.append(record)
        p=np.clip(low['p_visit'][arm],1e-12,1.-1e-12)
        logits=np.array([np.log1p(-p),np.log(p)])
        temps.append(float(np.argmax(logits/.5)!=np.argmax(logits/2.)))
    return {'sensitive_any_flip':np.mean(sensitive,axis=0)[0],
            'sensitive_correct_direction':np.mean(sensitive,axis=0)[1],
            'sensitive_correct_score_shift':np.mean(directional_margin),
            'invariant_false_flip':np.mean(invariant,axis=0)[0],
            'invariant_both_correct':np.mean(invariant,axis=0)[1],
            'temp_any_flip':np.mean(temps)}


def min_neg(rows,arm):
    by=defaultdict(list)
    for r in rows:
        by[(r['site'],r['state'])].append(r)
    out=[]
    for rs in by.values():
        bad,good=sorted(rs,key=lambda r:r['y'])
        assert bad['state']==good['state'] and bad['site']==good['site']
        p,q=bad['p_visit'][arm],good['p_visit'][arm]
        a,b=action(bad,arm),action(good,arm)
        out.append([p<q,a!=b,a==0 and b==1,(int(a==0)+int(b==1))/2])
    return dict(zip(['correct_score_direction','any_action_flip','both_correct','accuracy'],
                    np.mean(out,axis=0)))


def grouped(rows,fn):
    blocks=defaultdict(list)
    for r in rows:
        blocks[r['world']].append(r)
    return [fn(blocks[w]) for w in sorted(blocks)]


def aggregate(b):
    return {k:interval([x[k] for x in b]) for k in b[0]}


def summarize():
    data=defaultdict(list)
    with (RESULTS/'semantic_trials.jsonl').open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line);data[r['split']].append(r)
    test=data['test']
    fit=json.loads((RESULTS/'semantic_fit.json').read_text(encoding='utf8'))
    tab={};by_arm={};sw={};mins={};subs={};pairs={}
    for arm in (*ARMS,'oracle'):
        bs=grouped(test,lambda rs:stats(rs,arm))
        by_arm[arm]=bs
        tab[arm]=aggregate(bs)
        if arm=='oracle':
            continue
        sw[arm]=aggregate(grouped(test,lambda rs:swap(rs,arm)))
        mins[arm]=aggregate(grouped(data['minimal'],lambda rs:min_neg(rs,arm)))
        subsets={k:[r for r in test if r['kind']==k] for k in KINDS}
        subsets.update({k:[r for r in test if r['neg']==i]
                        for i,k in enumerate(('affirmative','negation_or_contrast'))})
        subsets.update({k:[r for r in test if r['state']==i]
                        for i,k in enumerate(('exhausted','rested'))})
        subs[arm]={k:aggregate(grouped(rs,lambda g:stats(g,arm))) for k,rs in subsets.items()}
    for arm in ('direct','no_body','info_text'):
        pairs[arm]={k:interval([a[k]-b[k] for a,b in zip(by_arm['coupled'],by_arm[arm])])
                    for k in ('accuracy','ba','hvs','alive','energy','terminal_utility','hvs_at_0.3','hvs_at_0.5')}
    ties=[r for r in test if r['actions'][0]['hvs']==r['actions'][1]['hvs']]
    contrary=sum(r['y']!=int(r['actions'][1]['terminal_utility']>r['actions'][0]['terminal_utility']) for r in test)
    gate=(tab['coupled']['ba']['mean']>=.70 and sw['coupled']['sensitive_correct_direction']['mean']>=.65 and
          all(pairs[a][m]['mean']>=v and pairs[a][m]['lo']>0 for a in ('direct','no_body') for m,v in [('ba',.1),('hvs',.05)]))
    summary={'version':'R3B1-v1','prereg':json.loads((RESULTS/'semantic_preregister.json').read_text(encoding='utf8')),
             'audit':fit['audit'],'parameters':{'bridge':fit['bridge_parameters'],'heads':fit['logs']['coupled']['head_parameters']},
             'dev_fit':fit['logs'],'sampling':{k:{'worlds':len({r['world'] for r in v}),'trials':len(v),
                    'sentences':len({r['text'] for r in v}),'templates':len({r['template'] for r in v})}
                    for k,v in data.items()},'phase_support_ms':PHASES,'arms':tab,'paired_coupled_minus':pairs,
             'causal_swaps':sw,'negation_minimal':mins,'subgroups':subs,'world_data':by_arm,
             'hard_label_audit':{'hvs_tie_broken_on_terminal_count':len(ties),'terminal_only_action_disagreements':contrary,
                                'n_test':len(test),'directional_swap_pairs':96,'invariant_pairs':96,
                                'minimal_paired_sentences_by_endpoint':48,'body_only_optimal_accuracy_ceiling':.5,
                                'sentence_only_optimal_accuracy_ceiling':.75},
             'passes_joint_gate':bool(gate),'beats_info_text_both_metrics_ci':all(pairs['info_text'][m]['lo']>0 for m in ('ba','hvs'))}
    save_json('semantic.json',summary)
    print('semantic: test BA/HVS', {a:(round(t['ba']['mean'],4),round(t['hvs']['mean'],4)) for a,t in tab.items()}, flush=True)


if __name__=='__main__':
    summarize()
