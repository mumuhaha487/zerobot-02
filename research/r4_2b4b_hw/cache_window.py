"""Measure a turn after its 512-slot history is already resident in the GPU KV cache."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

from solo import inputs
from hw_meter import Sampler, stats, write_json
from gguf_gpu_bridge import GGUFBridge


def sample(b, hist, body):
    begin=time.perf_counter_ns()
    b.reset()
    # forward returns full host logits: this is a synchronization point. No
    # history kernel or transfer remains in flight when the window opens.
    b.forward(embd=hist)
    ready=time.perf_counter_ns()
    clocks=[]; ids=[]
    for i in range(16):
        y=b.forward(embd=body) if i==0 else b.forward(tokens=[ids[-1]])
        ids.append(int(y.argmax())); clocks.append(time.perf_counter_ns())
    text=b.detokenize(ids)
    end=time.perf_counter_ns()
    return dict(history_start_ns=begin,window_start_ns=ready,token_ready_ns=clocks,end_ns=end,
                history_ms=(ready-begin)/1e6,ttft_ms=(clocks[0]-ready)/1e6,
                tpot_ms=[(v-u)/1e6 for u,v in zip(clocks,clocks[1:])],window_ms=(end-ready)/1e6,
                rebuilt_history_plus_window_ms=(end-begin)/1e6,tokens=ids,text=text)


def worker(folder, model, reps):
    folder.mkdir(parents=True, exist_ok=True)
    log=folder/f'cache_window_{model}.log'
    with Sampler() as mem, GGUFBridge(model,ctx=2048,kv='f16',log_path=log) as b:
        x=inputs(b)['history517']['embd']; hist,body=x[:512],x[512:]
        assert x.shape==(517,b.dim)
        cold=b.generate(embd=x,n=16)
        warmup=sample(b,hist,body)
        rows=[sample(b,hist,body) for i in range(reps)]
    comparisons=[]
    for path in sorted(folder.glob(f'solo_{model}_2048_f16_*.json')):
        raw=json.loads(path.read_text(encoding='utf-8'))
        for r in raw['rows']:
            if r['prompt']=='history517' and r['n']==16:
                comparisons.append(r)
    cold_comparator=dict(archived_solo_n=len(comparisons),
                         archived_solo_ttft=stats([r['ttft_ms'] for r in comparisons]),
                         archived_solo_tpot=stats([v for r in comparisons for v in r['tpot_ms']]),
                         archived_solo_ids_match_reference=(all(r['tokens']==cold['tokens'] for r in comparisons)
                                                           if comparisons else None))
    results=dict(model=model,input_sha256=sha256(x.tobytes()).hexdigest(),ctx=2048,kv='f16',batch=512,ubatch=128,
                 reference_full_prefill_512_plus_5=cold,warmup_ids_match=warmup['tokens']==cold['tokens'],
                 all_measured_ids_match=all(r['tokens']==cold['tokens'] for r in rows),cold=cold_comparator,
                 history=stats([r['history_ms'] for r in rows]),ttft=stats([r['ttft_ms'] for r in rows]),
                 tpot=stats([v for r in rows for v in r['tpot_ms']]),window=stats([r['window_ms'] for r in rows]),
                 including_rebuild=stats([r['rebuilt_history_plus_window_ms'] for r in rows]),
                 nvml=mem.summary(),rows=rows)
    write_json(folder/f'cache_window_{model}.json',results)
    print(model, f"history={results['history']['p95']:.2f} ms, cached TTFT p95={results['ttft']['p95']:.2f} ms, ids match={results['all_measured_ids_match']}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reps',type=int,default=16)
    parser.add_argument('--pass-name',choices=('primary','replay','both'),default='both')
    parser.add_argument('--worker-model',choices=('2b','4b'),help=argparse.SUPPRESS)
    parser.add_argument('--summarize',action='store_true',help='Read both cached-window passes without using the GPU.')
    a=parser.parse_args(); root=a.out.resolve()
    if a.reps<1: parser.error('--reps must be positive')
    if a.worker_model: return worker(root,a.worker_model,a.reps)
    if not a.summarize:
        for name in ('primary','replay') if a.pass_name=='both' else (a.pass_name,):
            f=root/name
            for m in (('2b','4b') if name=='primary' else ('4b','2b')):
                subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--out',str(f),
                                '--reps',str(a.reps),'--worker-model',m],check=True)
            write_json(f/'cache_window.json',{m:json.loads((f/f'cache_window_{m}.json').read_text(encoding='utf-8')) for m in ('2b','4b')})
    if not all((root/name/'cache_window.json').exists() for name in ('primary','replay')):
        if a.summarize: raise FileNotFoundError('both pass files required')
        return
    passes=[json.loads((root/name/'cache_window.json').read_text(encoding='utf-8')) for name in ('primary','replay')]
    summary={}
    for m in ('2b','4b'):
        rows=[r[m] for r in passes]; sequences=[v['reference_full_prefill_512_plus_5']['tokens'] for v in rows]
        summary[m]=dict(passes=['primary','replay'],raw_requests=[len(v['rows']) for v in rows],
            same_input_sha256=rows[0]['input_sha256']==rows[1]['input_sha256'],
            same_greedy_ids_across_windows_and_passes=sequences[0]==sequences[1] and all(v['all_measured_ids_match'] and v['warmup_ids_match'] for v in rows),
            archived_solo_ids_match=[v['cold']['archived_solo_ids_match_reference'] for v in rows],
            archived_full_prefill_ttft_p95=[v['cold']['archived_solo_ttft']['p95'] if v['cold']['archived_solo_ttft'] else None for v in rows],
            rebuild_history_p95_ms=[v['history']['p95'] for v in rows],cached_ttft_p95_ms=[v['ttft']['p95'] for v in rows],
            cached_tpot_p95_ms=[v['tpot']['p95'] for v in rows],cached_16token_window_p95_ms=[v['window']['p95'] for v in rows],
            history_plus_16token_p95_ms=[v['including_rebuild']['p95'] for v in rows],
            cached_ttft_under_200=[v['ttft']['p95']<=200 for v in rows],cached_tpot_under_50=[v['tpot']['p95']<=50 for v in rows])
    write_json(root/'cache_window.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
