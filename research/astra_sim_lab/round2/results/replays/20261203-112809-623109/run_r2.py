"""One command for a fresh R2A replication, preserving the released measurement files."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

BASE=Path(__file__).resolve().parent


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only',action='store_true',help='Run without the NVIDIA device benchmark')
    parser.add_argument('--check',action='store_true',help='Audit the existing published results, without rerunning the experiments')
    args=parser.parse_args(); env=os.environ.copy()
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[k]='1'
    env['PYTHONUTF8']='1';env['PYTHONDONTWRITEBYTECODE']='1'
    loc=BASE if args.check else BASE/'results'/'replays'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    if not args.check:
        loc.mkdir(parents=True)
        for p in sorted(BASE.iterdir()):
            if p.is_file() and (p.suffix in ('.py','.cpp','.cu','.c','.ptx') or 'protocol' in p.name):shutil.copy2(p,loc/p.name)
    (loc/'results').mkdir(exist_ok=True)
    scratch=loc/'results'/'_scratch';scratch.mkdir(exist_ok=True)
    for k in ('TMP','TEMP','TMPDIR'):env[k]=str(scratch)
    # Also keep the driver JIT cache inside this experiment.
    env['CUDA_CACHE_PATH']=str(scratch)
    if args.check:
        stages=([] if args.cpu_only else ['a1_artifacts.py'])+['a3_verify.py','r2_check.py']
    else:
        stages=([] if args.cpu_only else ['a1_run.py','a1_artifacts.py'])+['a2_run.py','a2_audit.py','score_a2.py','a3_run.py','a3_verify.py',
                      'd4_run.py --stage dev','d4_run.py --stage held','r2_figures.py','r2_check.py']
    if args.cpu_only:stages[-1]+=' --cpu-only'
    print('Run directory:',loc,flush=True);times={}
    for s in stages:
        print('>>>',s,flush=True);start=time.perf_counter()
        subprocess.run([sys.executable,'-B',*s.split()],cwd=loc,env=env,check=True);times[s]=time.perf_counter()-start
    if args.check:return
    compared={}
    for name in ('a2_inference.json','d4.json','d4_lock.json'):
        ref=BASE/'results'/name
        if ref.exists():compared[name]=sha(ref)==sha(loc/'results'/name)
    ref=BASE/'results'/'a3.json'
    if ref.exists():
        published=json.loads(ref.read_text(encoding='utf8')); replay=json.loads((loc/'results'/'a3.json').read_text(encoding='utf8'))
        compared['a3.json:arms']=published['arms']==replay['arms']
    manifest=dict(seconds=times,sim_vs_published=compared,thread_limit=1,python=sys.version,
                  sources={p.name:sha(p) for p in sorted(loc.iterdir()) if p.is_file()})
    (loc/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    print('Deterministic comparisons:',compared,flush=True)
    if not all(compared.values()):raise SystemExit('Simulation replay differs from the published reference.')


if __name__=='__main__':main()
