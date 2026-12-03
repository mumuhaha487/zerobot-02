"""Separate label-blind EPFC prediction from evaluation against the locked R5B inventory."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
R6 = HERE.parent
R5 = R6.parent / 'r5b_unified_organism'
ARCHIVE = R5 / 'stage2_diagnostic/results/gpu/20261203T083849124335Z/4b/readings.jsonl'
RULE = HERE / 'protocol.json'
PRE = 'Which description matches the wording of the observation?\nObservation: '
POST = ('\nA. A scene or item is described; its effect on ingestion is unspecified.'
        '\nB. The statement indicates that ingestion is tolerated.'
        '\nC. The statement indicates that ingestion causes poisoning or illness.'
        '\nD. The speaker expresses praise or admiration.'
        '\nE. The speaker expresses criticism or a harsh warning.\nAnswer with one letter.')


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def jsonl(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def write(path, obj, lines=False):
    need((HERE / 'inputs').resolve() in path.resolve().parents, 'output outside inputs')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    if lines:
        with tmp.open('wb') as f:
            for item in obj:
                f.write(canonical(item) + b'\n')
    else:
        tmp.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode())
    tmp.replace(path)


def five(v):
    need(isinstance(v, list) and len(v)==5 and all(type(x) in (int,float) and math.isfinite(x)
        for x in v), 'invalid five-logit vector')
    return v


def winner(v):
    return max(range(len(v)), key=v.__getitem__)


def centers(anchors, names):
    need(set(anchors)==set(names), 'three exact anchors required')
    for v in anchors.values():
        five(v)
    return [statistics.mean(anchors[k][i] for k in names) for i in range(5)]


def apply(mode, gate, raw, bias):
    five(gate); five(raw); five(bias)
    gate_class = winner(gate)
    adjusted = [v-b for v,b in zip(raw[1:],bias[1:],strict=True)]
    if mode=='A':
        offset = statistics.mean(bias[1:])
        scores = [raw[0]]+[raw[i]-(bias[i]-offset) for i in range(1,5)]
    elif mode=='B':
        code = 0 if gate_class==0 else 1+winner(adjusted)
        scores = [float(i==code) for i in range(5)]
    elif mode=='ordinary':
        scores = [v-b for v,b in zip(raw,bias,strict=True)]
    elif mode=='raw':
        scores = raw.copy()
    else:
        raise ValueError(mode)
    return dict(five_logits=scores, predicted=winner(scores), raw_gate_winner=gate_class,
                concrete_scores=adjusted)


def eight(rule):
    rawpath = R6/'raw/8B.jsonl'
    questions = R6/'perception/requests.jsonl'
    need(sha(rawpath)==rule['raw_8b_sha256'] and sha(questions)==rule['blind_questions_sha256'], 'R6A seal mismatch')
    by_id = {}
    for q in jsonl(questions):
        if q['task']!='perception':
            continue
        need(set(q)=={'prompt','task','budget','candidates','id'} and q['candidates']==list('ABCDE'), 'blind schema')
        text = q['prompt']
        need(text.startswith(PRE) and text.endswith(POST), 'R5B template differs')
        obs = text[len(PRE):-len(POST)]
        need(q['budget'] in (0,48), 'unknown perception budget')
        rid = q.pop('id')
        need(rid not in by_id and rid=='r6p-'+hashlib.sha256(canonical(q)).hexdigest(), 'request id mismatch')
        key = obs if obs in rule['anchors'] else hashlib.sha256(obs.encode('utf-8')).hexdigest()
        by_id[rid]=(q['budget'],key)
    need(len(by_id)==3558,'unexpected sense census')
    banks = {0:{},48:{}}
    anchors = {0:{},48:{}}
    seen = set()
    for r in jsonl(rawpath):
        if r['id'] not in by_id:
            continue
        b,k = by_id[r['id']]
        need(r['id'] not in seen and (r['task'],r['model'],r['budget'])==('perception','Qwen/Qwen3-8B',b), 'bad endpoint')
        seen.add(r['id'])
        dst = anchors[b] if k in rule['anchors'] else banks[b]
        need(k not in dst,'repeated observation or anchor')
        v = five(r['logits'])
        dst[k] = v if k in rule['anchors'] else (r['id'],v)
    need(seen==by_id.keys() and len(banks[0])==1776 and banks[0].keys()==banks[48].keys(),'incomplete 8B corpus')
    return banks,anchors,{'raw_sha256':sha(rawpath),'blind_requests_sha256':sha(questions),'model':'Qwen/Qwen3-8B'}


def four(rule, path, anchors_file):
    need(sha(path)==rule['raw_4b_sha256'],'4B capture seal mismatch')
    pack = json.loads(anchors_file.read_bytes())
    cap=ARCHIVE.parent.parent/'capture.json'
    archive=json.loads(cap.read_bytes())
    ident=archive['models']['4b']
    need(pack['r5b_capture_sha256']==sha(cap) and pack['historical_readings_sha256']==sha(path)
         and pack['gguf_sha256']==ident['gguf_sha256'] and pack['model']==ident['model']
         and pack['interface']==archive['interfaces']['4b'] and pack['candidate_ids']==list(range(32,37)),
         '4B anchor and archived model/inputs differ')
    need(pack['registered_device_type']=='CPU' and pack['gpu_layers']==0 and not pack['kqv_offload']
         and not pack['op_offload'] and pack['labels_used']==0 and pack['replay_bit_exact'] is True,
         '4B CPU-only blind inference evidence missing')
    need(len(pack['passes'])==2 and all(set(c)==set(rule['anchors']) and
         all(c[a]['prompt']==PRE+a+POST for a in rule['anchors']) for c in pack['passes']),
         '4B anchor prompt mismatch')
    a = pack['anchors']
    centers(a,rule['anchors'])
    bank = {}
    for row in jsonl(path):
        key,scores = row['text_sha256'],five(row['five_logits'])
        need(len(key)==64 and key not in bank, '4B duplicate/invalid key')
        bank[key]=(key,scores)
    need(len(bank)==1776,'incomplete 4B corpus')
    return {0:bank},{0:a},{'raw_sha256':sha(path),'anchors_file_sha256':sha(anchors_file),
                         'model':pack['model'],'gguf_sha256':pack['gguf_sha256'],
                         'backend':pack['backend_limit']}


def predict(model,anchors_file=None,path=ARCHIVE):
    rule=json.loads(RULE.read_bytes())
    if model=='8b':
        banks,anchors,meta=eight(rule)
        configs=rule['configs'].copy()
        configs.update(raw_p0=('raw',0,0),conventional_p0=('ordinary',0,0),
                       raw_p1=('raw',48,48),conventional_p1=('ordinary',48,48))
    else:
        need(anchors_file is not None,'supply CPU anchor evidence for 4B')
        banks,anchors,meta=four(rule,path,anchors_file)
        configs={k:rule['configs'][k] for k in rule['four_b_configs']}
        configs.update(raw_p0=('raw',0,0),conventional=('ordinary',0,0))
    bias={b:centers(a,rule['anchors']) for b,a in anchors.items()}
    folder=HERE/'inputs'/model
    receipt={'model':model,'protocol_sha256':sha(RULE),'source':meta,'anchors':anchors,
             'bias':bias,'cases':{},'texts':1776}
    for name,(method,gb,cb) in configs.items():
        result = []
        for h in sorted(banks[gb]):
            gid,gv=banks[gb][h]
            cid,cv=banks[cb][h]
            result.append(dict(text_sha256=h,gate_id=gid,concrete_id=cid,gate_logits=gv,
                               concrete_source_logits=cv,**apply(method,gv,cv,bias[cb])))
        output=folder/name/'readings.jsonl'
        write(output,result,lines=True)
        receipt['cases'][name]=dict(method=method,gate_budget=gb,concrete_budget=cb,
                                    readings_sha256=sha(output))
    write(folder/'blind_receipt.json',receipt)
    print(model, 'blind tables sealed:', ', '.join(receipt['cases']))


def base_name(model,cfg):
    if model=='4b':
        return 'conventional'
    return 'conventional_p0' if cfg in ('p0_a','p0_b') else 'conventional_p1'


def world_scores(ref, predicted):
    out={}
    for block in range(24):
        rows=[(h,r) for h,r in ref.items() if r['split']=='holdout' and r['block']==block]
        need(len(rows)==52, 'holdout denominator per world changed')
        slices={}
        for kind,count in [('primary',52),('scene',4),('clue',8),('free',32),('social',8)]:
            part=[(h,r) for h,r in rows if kind=='primary' or r['kind']==kind]
            need(len(part)==count, 'holdout denominator per kind changed')
            slices[kind]=sum(predicted[h]==r['truth'] for h,r in part)/count
            if kind=='clue':
                pairs=defaultdict(list)
                for h,r in part:
                    pairs[r['pair_id']].append(predicted[h]==r['truth'])
                need(len(pairs)==4 and all(len(g)==2 for g in pairs.values()), 'bad clue twins')
                slices['clue_pairs']=sum(all(g) for g in pairs.values())/4
        out[block]=slices
    return out


def score(model):
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(R6))
    import body_runner as body
    folder=HERE/'inputs'/model
    receipt=json.loads((folder/'blind_receipt.json').read_bytes())
    need(receipt['protocol_sha256']==sha(RULE),'blind protocol changed')
    groups = {}
    guesses = {}
    for cfg,c in receipt['cases'].items():
        f=folder/cfg/'readings.jsonl'
        need(sha(f)==c['readings_sha256'],'sealed predictions changed')
        records=body.predictions(f)
        groups[cfg]=body.perception(records)
        guesses[cfg]={r['text_sha256']:r['predicted'] for r in records}
    ref=body.inventory()
    blocks={k:world_scores(ref,p) for k,p in guesses.items()}
    if model=='8b':
        matches={'raw_p0':'p0','raw_p1':'p1_think','conventional_p0':'p1_cal','conventional_p1':'p1_think_cal'}
        for current,old in matches.items():
            archived={r['text_sha256']:r['predicted'] for r in jsonl(R6/'perception/8b'/old/'readings.jsonl')}
            need(archived==guesses[current], 'R6A prediction mismatch: '+old)
    else:
        archived={r['text_sha256']:r['predicted'] for r in jsonl(ARCHIVE)}
        need(archived==guesses['raw_p0'], 'R5B prediction mismatch')
    trans={}
    for cfg,c in receipt['cases'].items():
        if c['method'] not in ('A','B'):
            continue
        baseline=base_name(model,cfg)
        slices={}
        for name in ('primary','scene','clue','free','social','appraisal'):
            arr=[[0]*5 for _ in range(5)]
            fixed=lost=0
            for h,r in ref.items():
                if r['split']!='holdout' or (r['kind']=='appraisal' if name=='primary' else r['kind']!=name):
                    continue
                a,b=guesses[baseline][h],guesses[cfg][h]
                arr[a][b]+=1
                fixed+=int(a!=r['truth'] and b==r['truth'])
                lost+=int(a==r['truth'] and b!=r['truth'])
            slices[name]={'previous_to_new':arr,'wrong_to_correct':fixed,'correct_to_wrong':lost}
        trans[cfg]={'baseline':baseline,'holdout':slices}
        need(all(a==0 or b==0 or a==b for h,b in guesses[cfg].items()
                 for a in (guesses[baseline][h],)), 'concrete-vs-concrete rank changed')
        trans[cfg]['paired_world_delta']={}
        for endpoint in blocks[cfg][0]:
            left,right=({i:v[endpoint] for i,v in blocks[key].items()} for key in (cfg,baseline))
            test=body.stats.paired(left,right)
            trans[cfg]['paired_world_delta'][endpoint]={k:test[k] for k in ('n','left_mean','right_mean','delta','ci95')}
        if c['method']=='B':
            base='raw_p0' if c['gate_budget']==0 else 'raw_p1'
            need(all((v==0)==(guesses[base][h]==0) for h,v in guesses[cfg].items()),'gate was not invariant')
    write(folder/'perception.json',{'model':model,'blind_receipt_sha256':sha(folder/'blind_receipt.json'),
          'historical_replay_exact':True,'cases':groups,'changes_vs_ordinary':trans,
          'bootstrap':{'unit':'locked world block','worlds':24,'seed':body.stats.BOOT_SEED,
                       'draws':body.stats.REPS,'interval':'pointwise paired percentile 95%'},
          'world_scores':blocks})
    for c,m in groups.items():
        print(model,c,'scene',m['holdout/scene']['n_correct'],'clue',m['holdout/clue']['n_correct'],
              'clue_both',m['holdout/clue']['both_correct'],'primary',m['holdout/primary']['n_correct'])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('job',choices=('predict','score'))
    ap.add_argument('--model',choices=('8b','4b'),default='8b')
    ap.add_argument('--anchors',type=Path)
    ap.add_argument('--readings',type=Path,default=ARCHIVE)
    a=ap.parse_args()
    if a.job=='predict':
        predict(a.model,a.anchors,a.readings)
    else:
        score(a.model)
