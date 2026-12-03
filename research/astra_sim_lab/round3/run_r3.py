"""Run all locked experiments and check previous deterministic results on replay."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
import brain
import forage
import identity
import wta_assay
from bench_r3 import run_bench
from chart_r3 import draw
from forage_replay import run_replay
from audit_r3 import check

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
DEV=list(range(5000,5008))
HELD=list(range(5100,5132))
MODES=('full','no_mb','no_body','neither','rate')

def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def set_gain(g):
    brain.CONFIG['strength']=g
    os.environ['R3_WTA_GAIN']=str(g)

def prepare(seeds,kind,tag):
    return identity.prepare(seeds,kind,forage.port_train(seeds,kind),tag,OUT)

def development():
    candidates=[]
    for gain in (1.6,2.0):
        set_gain(gain)
        live,cold,meta=prepare(DEV,'snn','dev')
        lock=forage.discover(cold,DEV,identity.MEMBERS)
        food=forage.run_assay(cold,DEV,16,lock['sequence'],'full')
        who=identity.assess(live,cold,DEV,'full',meta)
        loops=wta_assay.assess_d1(cold,DEV,'full')
        d4=int(lock['eligible'])*sum(r['passed'] for r in food)
        d15=sum(a['d5_pass'] and a['d1_branch'] and b['loop_pass'] for a,b in zip(who,loops))
        candidates.append(dict(gain=gain,d4=d4,d15=d15,discovery=lock,dev_d4=food,
                               dev_identity=who,dev_d1=loops))
    chosen=max(candidates,key=lambda x:(x['d4']+x['d15'],min(x['d4'],x['d15']),-x['gain']))
    set_gain(chosen['gain'])
    lock=dict(dev=DEV,held=HELD,config=dict(brain.CONFIG),sequence=chosen['discovery']['sequence'],
              eligible=chosen['discovery']['eligible'],stage='before_held',
              ranking=[dict(gain=c['gain'],d4=c['d4'],d15=c['d15']) for c in candidates],
              code={p.name:sha(p) for p in sorted(HERE.glob('*.py'))},
              protocol_sha256=sha(HERE/'protocol.md'))
    write('development.json',candidates);write('lock.json',lock)
    print('Development lock:',lock['ranking'],lock['sequence'],flush=True)
    return lock

def main():
    from analyze import analyze
    OUT.mkdir(exist_ok=True)
    deterministic=['development.json','lock.json','held.json','control.json','fixed_r2_sequence.json',
                   'summary.json','forage_r2_replay.json','audit.json','dissociation.svg','d4_revaluation.svg','hysteresis.svg']
    last={n:sha(OUT/n) for n in deterministic if (OUT/n).is_file()}
    start=time.perf_counter()
    for script in ('forage_test.py','wta_test.py','stat_r3.py'):
        subprocess.run([sys.executable,'-B',str(HERE/script)],check=True,cwd=HERE)
    literal=run_replay(OUT);lock=development()
    if not lock['eligible']:raise RuntimeError('No eligible development sequence; do not open the holdout.')
    raw={};original={};controls=None
    for kind in ('snn','rate'):
        live,cold,meta=prepare(HELD,kind,'held')
        for name in (MODES[:4] if kind=='snn' else ('rate',)):
            mode='full' if name=='rate' else name
            ds=forage.run_assay(cold,HELD,16,lock['sequence'],mode)
            ids=identity.assess(live,cold,HELD,mode,meta)
            hs=wta_assay.assess_d1(cold,HELD,mode)
            raw[name]=[]
            for s,d,i,h in zip(HELD,ds,ids,hs,strict=True):
                assert s==d['seed']==i['seed']==h['seed']
                raw[name].append(dict(seed=s,d4=d,d5=i,d1=h,
                    d15=i['d1_branch'] and i['d5_pass'] and h['loop_pass'],d45=d['passed'] and i['d5_pass']))
            if name in ('full','no_mb'):
                original[name]=ds if lock['sequence']==literal['sequence'] else forage.run_assay(cold,HELD,16,literal['sequence'],mode)
            if name=='full':
                controls=forage.run_value_control(cold,HELD,16,lock['sequence'])
            print('Holdout complete:',name,flush=True)
    write('held.json',raw);write('control.json',controls);write('fixed_r2_sequence.json',original)
    write('audit.json',check(raw,lock['sequence'],controls))
    write('summary.json',analyze(raw,literal,controls))
    draw(OUT);wta_assay.wta_fig([r['d1'] for r in raw['full']],OUT/'hysteresis.svg')
    write('benchmark.json',run_bench())
    current={n:sha(OUT/n) for n in deterministic}
    same={n:(last[n]==v) for n,v in current.items() if n in last}
    write('manifest.json',dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,
        seconds=time.perf_counter()-start,deterministic=current,previous_equal=same,
        code=lock['code'],cpu_threads=1,used_gpu=False))
    print('Compared deterministic outputs to prior run:',same,flush=True)
    if len(last)==len(deterministic) and not all(same.values()):
        raise RuntimeError('Different deterministic outputs; see manifest.json')

if __name__=='__main__':main()
