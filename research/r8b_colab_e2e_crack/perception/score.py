"""Verify downloaded adapter/forward receipts and score local-only labels at the trial and pair level."""

import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_bytes())


def stream(p):
    return [json.loads(s) for s in Path(p).read_bytes().splitlines()]


def dump(p,val):
    p.write_bytes((json.dumps(val,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode())


def summarize(rows):
    conf = [[0 for _ in range(5)] for _ in range(5)]
    pairs = defaultdict(list)
    for r in rows:
        conf[r['truth']][r['predicted']] += 1
        if r['pair_id'] is not None:
            pairs[r['pair_id']].append(r)
    if not all(len(v)==2 and len({r['truth'] for r in v})==2 for v in pairs.values()):
        raise ValueError('non-complementary or incomplete pair')
    hit = sum(all(r['correct'] for r in v) for v in pairs.values())
    right = sum(r['correct'] for r in rows)
    return dict(n=len(rows),correct=right,accuracy=right/len(rows),pairs=len(pairs),both_correct=hit,
                pair_accuracy=hit/len(pairs) if pairs else None,confusion=conf)


def run(fit,blind,out):
    if HERE not in out.resolve().parents:
        raise ValueError('scoring output must be under perception/')
    out.mkdir(exist_ok=True,parents=True)
    audit = load(HERE/'input_audit.json')
    for name,val in audit['sha256'].items():
        assert sha(HERE/name)==val,name
    f,b = load(fit/'fit_seal.json'), load(blind/'blind_seal.json')
    assert sha(fit/'fit_seal.json')==b['fit_seal_sha256'] and b['revision']==f['revision']
    assert sha(fit/'adapter.safetensors')==b['adapter_sha256']==f['frozen_adapter_sha256']
    assert f['fit_payload_sha256']==load(HERE/'train_lock.json')
    for file,n in [('readings.jsonl',1752),('base_readings.jsonl',1752),('actions.jsonl',1740)]:
        assert sha(blind/file)==b['output'][file]['sha256'] and b['output'][file]['n']==n
        assert b['output'][file]['adapter_enabled']==(file!='base_readings.jsonl')
    for receipt in (b,f):
        for name,expected in receipt['runner_sha256'].items():
            assert sha(HERE/name)==expected, name
    assert sha(blind/'ppl.json')==b['ppl_sha256']
    ppl = load(blind/'ppl.json')
    assert ppl['pristine']==ppl['disabled'] and ppl['disabled_all_vocab_bit_identical']
    assert ppl['corpus_sha256']==sha(HERE/'neutral.json')
    expected_actions = {(r['text_sha256'],tuple(r['allowed']),r['horizon']) for r in stream(HERE/'blind_input'/'action_requests.jsonl')}
    actions = stream(blind/'actions.jsonl')
    assert len(actions)==len(expected_actions)==1740 and expected_actions=={(r['text_sha256'],tuple(r['allowed']),r['horizon']) for r in actions}
    assert all(len(r['logits'])==len(r['allowed']) and all(math.isfinite(v) for v in r['logits']) for r in actions)
    local = {r['text_sha256']:r for r in stream(HERE/'local_only'/'answers.jsonl')}
    predictions = stream(blind/'readings.jsonl')
    bases = {r['text_sha256']:r for r in stream(blind/'base_readings.jsonl')}
    assert len(predictions)==len(local)==1752 and {r['text_sha256'] for r in predictions}==local.keys()
    assert bases.keys()==local.keys()
    groups, base_groups = defaultdict(list),defaultdict(list)
    trials = []
    for r in predictions:
        key = local[r['text_sha256']]
        assert r['text']==key['text'] and r['text_sha256']==hashlib.sha256(r['text'].encode()).hexdigest()
        assert len(r['five_logits'])==5 and all(math.isfinite(n) for n in r['five_logits'])
        assert type(r['predicted']) is int and r['predicted']==max(range(5),key=r['five_logits'].__getitem__)
        base = bases[r['text_sha256']]
        assert base['text']==r['text'] and base['tokens']==r['tokens'] and base['batch_size']==r['batch_size']
        assert len(base['five_logits'])==5 and all(math.isfinite(n) for n in base['five_logits'])
        assert type(base['predicted']) is int and base['predicted']==max(range(5),key=base['five_logits'].__getitem__)
        x = {**r,**key,'correct':key['truth']==r['predicted'],'base_fp16_predicted':base['predicted'],
             'base_fp16_five_logits':base['five_logits'],'base_fp16_correct':key['truth']==base['predicted']}
        xb = {**x,'correct':x['base_fp16_correct'],'predicted':x['base_fp16_predicted']}
        base_groups[x['split']+'/'+x['kind']].append(xb)
        groups[x['split']+'/'+x['kind']].append(x)
        if x['kind']!='appraisal':
            groups[x['split']+'/primary'].append(x)
            base_groups[x['split']+'/primary'].append(xb)
        trials.append(x)
    trials.sort(key=lambda r:r['text_sha256'])
    with (out/'trials.jsonl').open('w',encoding='utf-8',newline='\n') as fp:
        for row in trials:
            fp.write(json.dumps(row,separators=(',',':'),allow_nan=False,ensure_ascii=False)+'\n')
    scores = {k:summarize(v) for k,v in sorted(groups.items())}
    base_scores = {k:summarize(v) for k,v in sorted(base_groups.items())}
    frames = {f:{'on':summarize([r for r in groups['holdout/clue'] if r['template']==f]),
                 'off':summarize([r for r in base_groups['holdout/clue'] if r['template']==f])} for f in range(12)}
    paired_counts = {k:dict(Counter(('both_correct' if x['base_fp16_correct'] and x['correct'] else
                    'on_only' if x['correct'] else 'off_only' if x['base_fp16_correct'] else 'both_wrong') for x in rows)) for k,rows in groups.items()}
    assert scores['holdout/clue']['pairs']==96 and scores['holdout/primary']['n']==1248 and scores['holdout/appraisal']['n']==24
    result = dict(scores=scores,matched_fp16_base=base_scores,paired_text_counts=paired_counts,holdout_clue_frames=frames,
                  train_fold=f['selected'],adapter_bytes=f['adapter_bytes'],base_params=f['base_params'],adapter_params=f['adapter_params'],
                  frozen_fraction=f['frozen_fraction'],gpu=f['gpu'],train_peak_alloc_bytes=f['train_gpu_peak_alloc_bytes'],blind_peak_alloc_bytes=b['peak_alloc_bytes'],
                  single_forward_ms={k:b['single_forward'][k] for k in ('n','p50_ms','p95_ms')},neutral={l:{'positions':ppl['pristine'][l]['n'],
                  **{k:ppl[k][l]['ppl'] for k in ('pristine','enabled','disabled')},'delta':ppl['delta_ppl'][l]} for l in ('en','zh')},
                  trials_sha256=sha(out/'trials.jsonl'),fit_seal_sha256=sha(fit/'fit_seal.json'),blind_seal_sha256=sha(blind/'blind_seal.json'))
    dump(out/'scores.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit',type=Path,required=True)
    p.add_argument('--blind',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'scored')
    a=p.parse_args()
    result=run(a.fit,a.blind,a.out)
    print(json.dumps({k:v for k,v in result['scores'].items() if k in ('holdout/primary','holdout/clue','holdout/appraisal')}))
