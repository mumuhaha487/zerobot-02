"""Run the locked R5A study; use --verify-only after GPU handoff."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from engine import Engine, HERE, SHARED, R4, fingerprint

OUT=HERE/'results'


def read(p):
    return json.loads(p.read_bytes())


def put(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def lock():
    f=R4/'benchmark_locked/manifest.json'
    assert fingerprint(f)=='616b6d11a6f6c546fac43c8b9e00115d07df15e308e5f84971ec9b0b2bd5f066'
    for name,h in read(f)['files'].items():
        assert fingerprint(R4/name)==h,name
    return fingerprint(f)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',nargs='+',choices=('2b','4b'),default=['2b','4b'])
    ap.add_argument('--tasks',nargs='+',choices=('t2','body','t4'),default=['t2','body','t4'])
    ap.add_argument('--verify-only',action='store_true')
    ap.add_argument('--no-report',action='store_true')
    ap.add_argument('--fresh',action='store_true',help='Archive existing results and infer every sample again')
    args=ap.parse_args()
    digest=lock()
    if not args.verify_only:
        if not (SHARED/'r4_llama.dll').is_file():
            raise FileNotFoundError('The pinned read-only R4 bridge DLL must already exist')
        if args.fresh and OUT.exists():
            archive=HERE/time.strftime('results_before_%Y%m%d_%H%M%S')
            if OUT.resolve().parent!=HERE or archive.resolve().parent!=HERE or OUT.is_symlink():
                raise ValueError('Expected a local study results directory')
            if archive.exists(): raise FileExistsError(archive)
            OUT.rename(archive)
        for model in args.models:
            dest=OUT/model; dest.mkdir(exist_ok=True,parents=True)
            meta=read(SHARED/'manifest.json')['models'][model]
            assert fingerprint(SHARED/meta['path'])==meta['sha256']
            print(model,'loading',flush=True)
            record={}
            with Engine(model,dest/'gpu.log') as e:
                assert '3070' in e.identity['device'] and e.dim==meta['hidden_dim']
                put(dest/'identity.json',dict(**e.identity,weights_sha256=meta['sha256'],
                    lock_sha256=digest,bridge_sha256=fingerprint(SHARED/'gguf_gpu_bridge.py'),
                    source_sha256=fingerprint(HERE/'parallel.cpp'),shim_sha256=fingerprint(HERE/'parallel.dll'),
                    gate=e.gate()))
                for task in args.tasks:
                    print(model,task,'start',flush=True)
                    t=time.perf_counter()
                    importlib.import_module(task).run(model,e,OUT)
                    if task=='t2':
                        from t2_recheck import replay
                        assert replay(model,e,OUT)['passed']
                    record[task]=time.perf_counter()-t
                    print(model,task,'done',round(record[task],1),'s',flush=True)
            print(model,'GPU model released',flush=True)
            put(dest/'session.json',dict(tasks_seconds=record,gpu_released=True))
    if not args.no_report:
        import report
        report.run()


if __name__=='__main__':
    main()
