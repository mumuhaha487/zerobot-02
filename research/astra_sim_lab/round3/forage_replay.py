"""Execute archived R2 D4 sources with R3-local outputs; check JSON and every trace array."""
import hashlib
import json
import os
import sys
import types
from contextlib import ExitStack
from pathlib import Path

for _var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'
import numpy as np


HERE = Path(__file__).resolve().parent
R2 = HERE.parent / 'round2'
SOURCE_HASH = {
    'd4_model': 'aee5f68aa8967d1457dcf8e4285ffde69dc25f8560dedc7a3ef10f360885988f',
    'inference': '1ec798db7fbcb61facd6f8a5f6fde52abecb6d43dafd2f8492b9e55f29d40ce2',
    'd4_run': '274f928d83c8d925dca77cd44ebb1c3fd22f2d0d42fb710f326d0bf46cb714aa',
}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(name, context):
    path = R2 / (name + '.py')
    src = path.read_bytes()
    if hashlib.sha256(src).hexdigest() != SOURCE_HASH[name]:
        raise ValueError(f'Archived R2 source changed: {path}')
    mod = types.ModuleType(name); mod.__file__ = str(path)
    if name in sys.modules:
        context.callback(sys.modules.__setitem__, name, sys.modules[name])
    else:
        context.callback(sys.modules.pop, name, None)
    sys.modules[name] = mod
    exec(compile(src, str(path), 'exec'), mod.__dict__)
    return mod


def run_replay(output=None):
    dest = (HERE / 'results' if output is None else Path(output).resolve())
    if not dest.is_relative_to(HERE):
        raise ValueError('Replay must write within round3')
    work = dest / 'forage_r2_replay'; work.mkdir(parents=True, exist_ok=True)
    with ExitStack() as context:
        _load('d4_model', context); _load('inference', context)
        run = _load('d4_run', context)
        run.OUT = work
        run.development(); run.held()
    checks = {}
    for name in ('d4_lock.json', 'd4.json'):
        r2, r3 = R2 / 'results' / name, work / name
        checks[name] = dict(equal=json.loads(r2.read_text('utf-8')) == json.loads(r3.read_text('utf-8')),
                            r2_sha256=_sha(r2), replay_sha256=_sha(r3))
    for name in ('d4_dev_trace.npz', 'd4_held_trace.npz'):
        with np.load(R2 / 'results' / name, allow_pickle=False) as a, np.load(work / name, allow_pickle=False) as b:
            same_fields = set(a.files) == set(b.files)
            fields = {k: (a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k])) for k in a.files if k in b}
            checks[name] = dict(equal=bool(same_fields and all(fields.values())), fields=fields)
    report = json.loads((work / 'd4.json').read_text('utf-8'))
    arms = report['arms']; seq = np.mean([x['seq_num'] / x['probe_n'] for x in arms['devalued']]); full = arms['full']
    res = dict(verified=all(c['equal'] for c in checks.values()), source_sha256=SOURCE_HASH, files=checks,
               sequence=report['locked_sequence'], passed=report['counts']['all_three'],
               seeds=report['seeds'], devalued_hvs=float(np.mean([x['hvs'] for x in arms['devalued']])),
               devalued_seq=float(seq), full_seq=float(np.mean([x['seq_num'] / x['probe_n'] for x in full])),
               full_init=float(np.mean([x['first_num'] / x['probe_n'] for x in full])),
               devalued_init=float(np.mean([x['first_num'] / x['probe_n'] for x in arms['devalued']])),
               per_block_devalued_hvs=[x['hvs'] for x in arms['devalued']])
    (dest / 'forage_r2_replay.json').write_text(json.dumps(res, indent=2, allow_nan=False), encoding='utf-8')
    if not res['verified']:
        raise AssertionError('Literal R2 replay diverged; inspect forage_r2_replay.json')
    return res


if __name__ == '__main__':
    r = run_replay()
    print('Archived R2 JSONs and every array matched; devalued HVS:', r['devalued_hvs'])
