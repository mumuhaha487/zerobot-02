"""Independent CPU-only audit of two solo passes. No inference or NVML imports."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def stats(series):
    if not series:
        return None
    vals=sorted(series)
    def q(p):
        pos=(len(vals)-1)*p
        i=math.floor(pos)
        return vals[i]+(vals[math.ceil(pos)]-vals[i])*(pos-i)
    return dict(n=len(vals),p50=q(.50),p95=q(.95),p99=q(.99),max=vals[-1],mean=math.fsum(vals)/len(vals))


def same(actual, reported):
    if isinstance(actual, dict):
        return isinstance(reported, dict) and set(actual)==set(reported) and all(same(v,reported[k]) for k,v in actual.items())
    if actual is None: return reported is None
    if isinstance(actual, int): return actual==reported
    return isinstance(reported,(float,int)) and math.isclose(actual,reported,rel_tol=2e-12,abs_tol=1e-10)


def key(obj):
    return (obj['model'],obj['ctx'],obj['prompt'],obj['n'])


def one_pass(folder):
    groups=defaultdict(list); block_mem=defaultdict(list); report={}; files={}; issues=[]
    def require(ok, detail):
        if not ok: issues.append(detail)
    pattern='solo_*_*_f16_*.json'
    paths=sorted(folder.glob(pattern))
    require(len(paths)==8, f'expected 8 timed blocks, found {len(paths)}')
    bkeys=[]
    for path in paths:
        raw=read(path); b=(raw['model'],raw['ctx'],raw['block']); bkeys.append(b)
        require(raw.get('kv')=='f16',f'{path.name}: unexpected KV format')
        require(raw['nvml_columns']==['perf_counter_ns','total_bytes','free_bytes','used_bytes'],f'{path.name}: NVML column mismatch')
        samples=sorted(raw['nvml']); stamps=[x[0] for x in samples]
        require(bool(samples),f'{path.name}: empty NVML trace')
        if not samples: continue
        require(all(0<=min(x[2],x[3]) and x[1]>=max(x[2],x[3]) for x in samples),f'{path.name}: invalid NVML bytes')
        min_free=min(x[2] for x in samples); peak=max(x[3] for x in samples)
        block_mem[b[:2]].append((min_free,peak))
        require(raw['memory']['min_free']==min_free and raw['memory']['max_used']==peak,
                f'{path.name}: incorrect block memory extrema')
        require(raw['allocations']['offload']==[{'2b':'29/29','4b':'37/37'}.get(b[0])],f'{path.name}: missing full offload')
        coverage=defaultdict(list); prev=0
        for j,r in enumerate(raw['rows']):
            s,e=int(r['start_ns']),int(r['end_ns']); wall=(e-s)/1e6; token=r['tokens']; n=r['n']
            require(len(token)==n and len(r['tpot_ms'])==n-1 and all(type(t) is int and 0<=t<151936 for t in token),f'{path.name}:{j}: invalid output count/IDs')
            require(s>=prev and e>s and same(wall,r['wall_ms']),f'{path.name}:{j}: invalid QPC interval or wall duration')
            prev=e
            times=[r['ttft_ms'],*r['tpot_ms']]; remainder=wall-math.fsum(times)
            require(all(math.isfinite(t) and t>0 for t in times) and remainder>=-1e-7, f'{path.name}:{j}: token times exceed QPC envelope')
            start=bisect_left(stamps,s); end=bisect_left(stamps,e)
            hits=samples[start:end]
            coverage[(r['prompt'],n)].append(r['iteration'])
            groups[(*b[:2],r['prompt'],n)].append((r,wall,remainder,max((x[3] for x in hits),default=None),
                                                   min((x[2] for x in hits),default=None),len(hits)))
        want=({(p,n) for p in ('body5','text25') for n in (1,4,16)} if b[1]==512 else {('history517',16)})
        require(set(coverage)==want,f'{path.name}: missing or unexpected scenario')
        counts={len(rows) for rows in coverage.values()}
        require(len(counts)==1 and all(sorted(rows)==list(range(len(rows))) for rows in coverage.values()),f'{path.name}: duplicate or incomplete iterations')
        files[path.name]=dict(sha256=sha256(path.read_bytes()).hexdigest(),requests=len(raw['rows']),nvml_samples=len(samples),
                             block_peak_used_bytes=peak,block_min_free_bytes=min_free)
    require(len(set(bkeys))==8 and {k:len(v) for k,v in block_mem.items()}=={(m,c):2 for m in ('2b','4b') for c in (512,2048)},'wrong model/context/block coverage')
    summary_path=folder/'solo.json'
    declared=read(summary_path) if summary_path.exists() else []
    declared_by={key(x):x for x in declared}
    require(len(declared)==len(declared_by)==14 and set(declared_by)==set(groups),'wrong solo.json scenario coverage')
    for k,rows in groups.items():
        item=declared_by.get(k,{})
        ttft=stats([r[0]['ttft_ms'] for r in rows]); gaps=[v for r in rows for v in r[0]['tpot_ms']]; tpot=stats(gaps)
        wall=math.fsum(r[1] for r in rows); observed=[r for r in rows if r[5]]
        require(bool(observed),f'{k}: no in-request NVML sample')
        calc=dict(ttft=ttft,tpot=tpot,decode_tps=(1000*len(gaps)/math.fsum(gaps) if gaps else None),
                  end_to_end_tps=len(rows)*k[3]*1000/wall,case_peak_used=max((r[3] for r in observed),default=None),
                  case_min_free=min((r[4] for r in observed),default=None),
                  peak_used=max(v[1] for v in block_mem[k[:2]]),min_free=min(v[0] for v in block_mem[k[:2]]))
        bad=[name for name,v in calc.items() if name not in item or not same(v,item[name])]
        require(not bad, f'{k}: summary mismatch {bad}')
        variants=Counter(tuple(r[0]['tokens']) for r in rows)
        report[k]=dict(**calc,requests=len(rows),generated_tokens=len(rows)*k[3],in_window_nvml_samples=sum(r[5] for r in observed),
                       requests_with_nvml=len(observed),qpc_wall_ms=stats([r[1] for r in rows]),
                       qpc_residual_after_token_timing_ms=stats([r[2] for r in rows]),
                       greedy_sequences=[dict(tokens=list(seq),requests=c) for seq,c in sorted(variants.items())],
                       ttft_pass=ttft['p95']<=200,tpot_pass=tpot['p95']<=50 if tpot else None,summary_mismatches=bad)
    return files,report,issues


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--out',type=Path,required=True)
    root=ap.parse_args().out
    result=dict(method='Independent linear (n-1)p quantiles and QPC [start,end) NVML alignment; byte values are device-wide sampled extrema.',passes={},cross_pass=[],issues=[])
    both=[]
    for name in ('primary','replay'):
        files,table,issues=one_pass(root/name); both.append(table)
        result['passes'][name]=dict(raw_files=files,cases=[dict(model=m,ctx=c,prompt=p,n=n,**v) for (m,c,p,n),v in sorted(table.items())]); result['issues'].extend(f'{name}: {s}' for s in issues)
    for k in sorted(both[0].keys() & both[1].keys()):
        a,b=(t[k] for t in both)
        seqs={tuple(v['tokens']) for row in (a,b) for v in row['greedy_sequences']}
        result['cross_pass'].append(dict(model=k[0],ctx=k[1],prompt=k[2],n=k[3],all_requests_same_greedy_ids=len(seqs)==1,
            ttft_p95_ms=[a['ttft']['p95'],b['ttft']['p95']],tpot_p95_ms=[x['tpot']['p95'] if x['tpot'] else None for x in (a,b)],
            ttft_gate_changed=a['ttft_pass']!=b['ttft_pass'],tpot_gate_changed=a['tpot_pass']!=b['tpot_pass'] if k[3]>1 else None,
            sampled_peak_used_bytes=[a['case_peak_used'],b['case_peak_used']],minimum_free_bytes=[a['case_min_free'],b['case_min_free']]))
    result['summary']=dict(paired_cases=len(result['cross_pass']),requests_by_pass={name:sum(x['requests'] for x in p['cases']) for name,p in result['passes'].items()},
                           inconsistent_greedy_cases=sum(not x['all_requests_same_greedy_ids'] for x in result['cross_pass']),
                           ttft_gate_changed_cases=sum(x['ttft_gate_changed'] for x in result['cross_pass']),
                           tpot_gate_changed_cases=sum(x['tpot_gate_changed'] is True for x in result['cross_pass']))
    result['verified']=not result['issues']; dst=root/'audit_solo.json'
    dst.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f'{dst}: verified={result["verified"]}, {len(result["cross_pass"])} paired cases, {len(result["issues"])} issues')
    if not result['verified']: raise SystemExit(1)


if __name__=='__main__': main()
