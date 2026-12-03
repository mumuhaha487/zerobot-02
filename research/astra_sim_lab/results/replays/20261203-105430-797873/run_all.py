"""Reproduce R1 next to, not on top of, the published measurement snapshot."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


BASE = Path(__file__).resolve().parent
STAGES = ['inventory.py', 'bench_suite.py', 'dyn_run.py --pilot', 'dyn_run.py', 'dyn_check.py',
          'organism_check.py', 'experiments.py pilot', 'experiments.py e3', 'twins.py', 'experiments.py timing',
          'diagnostics.py', 'probe_metrics.py', 'figures.py', 'verify.py', 'energy.py']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--closed-loop',action='store_true', help='Run E2 to E4 without the E1 performance and dynamics sweeps.')
    p.add_argument('--check',action='store_true',help='Verify the existing published traces, without making a replica.')
    args = p.parse_args()
    if args.check:
        for program in ('dyn_check.py','verify.py'):
            subprocess.run([sys.executable,program],cwd=BASE,check=True)
        return
    run = BASE/'results'/'replays'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    run.mkdir(parents=True)
    for src in sorted(BASE.iterdir()):
        if src.suffix in ('.py','.c','.ptx'):
            shutil.copy2(src,run/src.name)
    print('Replay directory:',run,flush=True)
    stages = STAGES[5:] if args.closed_loop else STAGES
    for s in stages:
        print('>>>',s,flush=True)
        subprocess.run([sys.executable,*s.split()],cwd=run,check=True)
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    same = {}
    for name in ('pilot.json','e3.json','e4.json','diagnostics.json','probe_metrics.json'):
        if (BASE/'results'/name).is_file():
            same[name] = digest(run/'results'/name)==digest(BASE/'results'/name)
    manifest = dict(stages=stages, same_as_published_bytes=same,
                    source_sha256={p.name:digest(p) for p in sorted(run.iterdir()) if p.is_file()})
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Deterministic result files versus published snapshot:',same,flush=True)
    if not all(same.values()):
        raise SystemExit('Replay completed but deterministic results differ. Compare the JSON files.')


if __name__=='__main__':
    main()
