"""Replay the registered blind Colab run; use --check or explicitly authorize paid compute."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
NAME = 'round6a-run'
REMOTE = '/content/r6a'
SIZES = ('8B', '14B')
REV = dict(zip(SIZES, ('b968826d9c46dd6066d109eabc6255188de91218',
                       '40c069824f4251a91eefaf281ebe4c544efd3e18')))
HASH = {'perception': '802baed2d85ad7b4635711a2fb42fc06c39e45dd5cc8c6b93bbe5791f3daaae1',
        'cognitive': 'c25770cb93ab669d37b772ae46f85cba3fb017575f2828743a2d0b59429d1c37'}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    req = {}
    for name, expected in HASH.items():
        p = HERE / name / 'requests.jsonl'
        require(sha(p) == expected, f'{name}: blind request hash mismatch')
        fields = {'id', 'prompt', 'task', 'budget'} | (
            {'candidates'} if name == 'perception' else {'kind', 'max_answer_tokens'})
        for line in p.read_bytes().splitlines():
            r = json.loads(line)
            require(set(r) == fields and r['id'] not in req, 'unexpected field or duplicate ID in blind input')
            req[r['id']] = r
    require(len(req) == 7794, 'blind census mismatch')
    for script in ('cloud_setup.py', 'cloud_runner.py'):
        compile((HERE / script).read_bytes(), script, 'exec')
    return req


def verify(folder, size, req, *, complete=True, hardware=None):
    path = folder / (size+'.jsonl')
    meta = json.loads((folder/(size+'-meta.json')).read_bytes())
    model = 'Qwen/Qwen3-'+size
    require(meta['model'] == model and meta['revision'] == REV[size] and meta['requests_sha256'] == HASH,
            'model revision or input hashes differ')
    hw = re.search(r'\b(L4|T4)\b', meta['gpu'])
    require(hw and (size == '8B' or hw[1] == 'L4') and (hardware is None or hardware == hw[1]),
            'wrong inference hardware')
    dtype = 'torch.bfloat16' if hw[1] == 'L4' else 'torch.float16'
    require(meta['compute_dtype'] == dtype and meta['quantization'] == 'bitsandbytes NF4, double quantization',
            'wrong numerical configuration')
    seen, batches, groups = set(), Counter(), defaultdict(set)
    num = lambda v: type(v) in (int, float) and math.isfinite(v)
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            r = json.loads(line)
            k = r['id']
            require(k in req and k not in seen, f'unregistered or repeated ID: {k}')
            seen.add(k)
            q, z = req[k], r['logits']
            group = (q['budget'], q['task'], q.get('kind', ''), tuple(q.get('candidates', ())))
            groups[str(group)].add(k)
            require(r['model'] == model and r['task'] == q['task'] and r['budget'] == q['budget'], k)
            require(isinstance(z, list) and len(z) == len(q.get('candidates', [None]*4)) and all(map(num, z)), k)
            tokens, b, early = r['tokens'], q['budget'], r['closed_early']
            require(type(tokens) is int and 0 <= tokens <= b and type(early) is bool, k)
            if 'candidates' in q or b == 0 or tokens < b:
                require(early is bool(b and tokens < b), k)
            require(num(r['wall_ms']) and r['wall_ms'] >= 0 and type(r['batch_size']) is int and r['batch_size'] >= 2
                    and type(r['peak_allocated_bytes']) is int and r['peak_allocated_bytes'] > 0, k)
            require(type(r['answer_tokens']) is int and 0 <= r['answer_tokens'] <= q.get('max_answer_tokens', 0), k)
            if 'candidates' not in q:
                require(r['margin'] == z[0]-z[1] and r['bare_margin'] == z[2]-z[3], k)
            if q.get('kind') == 'ledger':
                require(isinstance(r['answer'], str), k)
            batches[r['batch_id'],r['batch_size']] += 1
    if complete:
        require(seen == req.keys() and meta['rows'] == len(req) and sha(path) == meta['output_sha256'],
                'incomplete endpoints or output SHA-256 mismatch')
        require(all(id_ in seen and n == count for (id_, n), count in batches.items()), 'batch ledger mismatch')
        require(set(meta['gates']) == groups.keys() and all(2 <= len(ids) <= 4 and len(set(ids)) == len(ids)
                and set(ids) <= groups[key] for key, ids in meta['gates'].items()), 'missing fixed-input recheck')
    return len(seen)


def cli(args, *, code=None, timeout=150, check=True):
    cmd = ['colab', args[0], *([] if args[0] == 'sessions' else ['-s', NAME]), *map(str, args[1:])]
    proc = subprocess.run(cmd, input=code, capture_output=True, text=True, encoding='utf-8', errors='replace',
                          timeout=timeout)
    # Avoid logging CLI traces, connection URLs or the names of unrelated sessions.
    if check and proc.returncode:
        raise RuntimeError(f'colab {args[0]} failed (exit {proc.returncode})')
    return proc.returncode, proc.stdout + '\n' + proc.stderr


def sessions():
    _, txt = cli(['sessions'])
    parsed = re.findall(r'^\[([^\]\n]+)\] ([^|\s]+) \| Hardware: ([^|\r\n]+) \|', txt, re.M)
    require(parsed or 'No active sessions found on server.' in txt, 'could not verify Colab session inventory')
    own = [(ep, hw.strip()) for name, ep, hw in parsed if name == NAME]
    require(len(own) <= 1, 'ambiguous session identity')
    return (own[0] if own else None), {ep for _, ep, _ in parsed}, {ep for name, ep, _ in parsed if name == '?'}


def remote(code):
    _, txt = cli(['exec', '--timeout', '90'], code=code, timeout=125)
    lines = [v.partition('R6A_RESULT:')[2] for v in txt.splitlines() if v.startswith('R6A_RESULT:')]
    require(len(lines) == 1, 'missing remote receipt')
    return json.loads(lines[0])


def retrieve(size, dest, partial=False):
    dest.mkdir(exist_ok=True, parents=True)
    names = [size+'.jsonl', size+'-meta.json'] + ([size+'.log'] if partial else [])
    # Freeze live output at complete JSONL records before downloading a partial run.
    receipts = remote(f'''from pathlib import Path
import hashlib, json
root=Path({REMOTE!r}); receipts={{}}
for name in {names!r}:
    p=root/name
    if not p.exists(): continue
    b=p.read_bytes()
    if {partial!r} and name.endswith('.jsonl') and not b.endswith(b'\\n'): b=b[:b.rfind(b'\\n')+1]
    if {partial!r} and name.endswith('.log'): b=b[-65536:]
    (root/('transfer-'+name)).write_bytes(b)
    receipts[name]=hashlib.sha256(b).hexdigest()
print('R6A_RESULT:'+json.dumps(receipts))''')
    require(isinstance(receipts, dict) and receipts.keys() <= set(names), 'invalid transfer receipt')
    if not partial:
        require(receipts.keys() == set(names), 'missing remote result or metadata')
    for name, digest in receipts.items():
        dst = dest / name
        require(not dst.exists(), f'refusing to overwrite {dst.name}')
        temp = dst.with_suffix(dst.suffix+'.download')
        cli(['download', REMOTE+'/transfer-'+name, temp], timeout=230)
        require(sha(temp) == digest, f'{name}: downloaded SHA-256 differs from remote')
        temp.replace(dst)
    return receipts


def launch(size):
    wrapper = "import pathlib,subprocess,sys; p=pathlib.Path('/content/r6a'); s=sys.argv[1]; " \
              "r=subprocess.run([sys.executable,'-u',str(p/'cloud_runner.py'),s]); " \
              "(p/(s+'.exit')).write_text(str(r.returncode))"
    return remote(f'''import subprocess, sys, json
with open({(REMOTE+'/'+size+'.log')!r},'wb') as logfile:
    job=subprocess.Popen([sys.executable,'-c',{wrapper!r},{size!r}], start_new_session=True,
                         stdin=subprocess.DEVNULL,stdout=logfile,stderr=subprocess.STDOUT)
print('R6A_RESULT:'+json.dumps(job.pid))''')


def wait(size, seconds):
    deadline = time.monotonic()+seconds
    while time.monotonic() < deadline:
        status = remote(f'''from pathlib import Path
import json
p=Path({REMOTE!r}); e=p/{(size+'.exit')!r}; d=p/{(size+'.jsonl')!r}
print('R6A_RESULT:'+json.dumps([int(e.read_text()) if e.exists() else None, d.stat().st_size if d.exists() else 0]))''')
        rc, nbytes = status
        if rc is not None:
            require(rc == 0, f'{size} remote worker exited {rc}')
            return
        print(f'{size}: {nbytes:,} output bytes', flush=True)
        time.sleep(min(45, max(0, deadline-time.monotonic())))
    raise TimeoutError(f'{size} exceeded its model time limit')


def release(endpoint, old_orphans):
    errors = []
    for _ in range(3):
        try:
            try:
                own, endpoints, orphans = sessions()
            except Exception:
                if endpoint is None:
                    raise
                # The allocation handshake identified our VM. A listing outage
                # must not prevent a best-effort stop of that dedicated name.
                cli(['stop'], timeout=150)
                own, endpoints, orphans = sessions()
            if not own and (endpoint is None or endpoint not in endpoints):
                require(endpoint is not None or orphans <= old_orphans,
                        'new untracked assignment after allocation attempt; cannot establish its owner')
                print(f'{NAME}: release verified', flush=True)
                return {'session_absent': True, 'known_endpoint_absent': endpoint is not None}
            require(own and (endpoint is None or own[0] == endpoint), 'session name no longer identifies our VM')
            endpoint = own[0]
            cli(['stop'], timeout=150)
            own, endpoints, _ = sessions()
            if not own and endpoint not in endpoints:
                print(f'{NAME}: release verified', flush=True)
                return {'session_absent': True, 'known_endpoint_absent': True}
        except Exception as e:
            errors.append(str(e))
        time.sleep(3)
    raise RuntimeError(f'{NAME}: release not verified. Check colab sessions; last error: {errors[-1:]}')


def run(raw, req, only14, timeout):
    previous, _, old_orphans = sessions()
    require(previous is None, f'{NAME} is already active; refusing to use or stop it')
    expected = ('14B',) if only14 else SIZES
    if only14:
        verify(raw, '8B', req)
    for size in expected:
        for name in (size+'.jsonl', size+'-meta.json'):
            require(not (raw/name).exists(), f'{name} exists; choose an empty --raw-dir or use --only-14b-on-l4')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    raw.mkdir(exist_ok=True, parents=True)
    attempted, endpoint, current = False, None, None
    audit = {'started_utc': stamp, 'session': NAME, 'initial_session_absent': True,
             'only_14b_on_l4': only14, 'attempts': [], 'models_verified': [], 'released': False}
    try:
        for hardware in (('L4',) if only14 else ('L4', 'T4')):
            attempted = True
            note = {'hardware': hardware, 'status': 'requesting'}
            audit['attempts'].append(note)
            code, text = cli(['new', '--gpu', hardware], timeout=200, check=False)
            own, _, orphans = sessions()
            if not own:
                require(orphans <= old_orphans, 'an unidentified VM appeared during allocation; fallback disabled')
            if own:
                endpoint = own[0]
            if code == 0:
                require(own and re.search(r'\b'+hardware+r'\b', own[1], re.I), 'unexpected allocated hardware')
                note['status'] = 'allocated'
                break
            reason = next((s for s in ('allocation refused', 'backend rejected accelerator', 'service unavailable')
                           if s in text.lower()), None)
            if not reason and re.search(r'\b503\b', text):
                reason = 'HTTP 503'
            refused = reason is not None
            note.update(status='refused' if refused else 'failed', reason=reason, exit_code=code)
            require(hardware == 'L4' and not only14 and own is None and refused,
                    f'{hardware} allocation failed; no further allocation')
            print('L4 allocation unavailable; requesting T4 for 8B only', flush=True)
        setup = ['exec', '--timeout', '1000', '-f', HERE/'cloud_setup.py']
        if only14:
            setup.extend(['--env','R6A_ONLY_14B=1'])
        cli(setup, timeout=1060)
        for name in HASH:
            cli(['upload', HERE/name/'requests.jsonl', REMOTE+'/'+name+'.jsonl'])
        cli(['upload', HERE/'cloud_runner.py', REMOTE+'/cloud_runner.py'])
        for size in (('14B',) if only14 else (SIZES if hardware == 'L4' else ('8B',))):
            current = size
            launch(size)
            wait(size, timeout)
            staging = raw/'transfer'/stamp
            retrieve(size, staging)
            n = verify(staging, size, req, hardware=hardware)
            for fn in (size+'.jsonl', size+'-meta.json'):
                (staging/fn).replace(raw/fn)
            current = None
            audit['models_verified'].append({'size': size, 'rows': n, 'output_sha256': sha(raw/(size+'.jsonl'))})
            print(f'{size}: verified {n} rows and SHA-256', flush=True)
    except BaseException as exc:
        audit['error_type'] = type(exc).__name__
        raise
    finally:
        try:
            if current and endpoint:
                partial = raw/'partial'/stamp
                try:
                    retrieve(current, partial, partial=True)
                    if (partial/(current+'.jsonl')).is_file() and (partial/(current+'-meta.json')).is_file():
                        count = verify(partial, current, req, complete=False, hardware=hardware)
                        audit['partial'] = {'model': current, 'verified_rows': count, 'path': str(partial)}
                        print(f'{current}: recovered {count} verified partial rows at {partial}', flush=True)
                except Exception as e:
                    print(f'Partial recovery: {e}', file=sys.stderr)
        finally:
            try:
                if attempted:
                    audit['verification'] = release(endpoint, old_orphans)
                    audit['released'] = True
            finally:
                audit['ended_utc'] = datetime.now(timezone.utc).isoformat()
                (raw/('cloud-lifecycle-'+stamp+'.json')).write_text(json.dumps(audit, indent=2)+'\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    intent = p.add_mutually_exclusive_group(required=True)
    intent.add_argument('--authorize-paid-colab', action='store_true', help='allocate and release only round6a-run')
    intent.add_argument('--check', action='store_true', help='offline input check; also verify any existing complete files')
    p.add_argument('--only-14b-on-l4', action='store_true', help='verify the existing 8B endpoints first; never fall back to T4')
    p.add_argument('--raw-dir', type=Path, default=HERE/'raw')
    p.add_argument('--model-timeout', type=int, default=3600, help='seconds per model process, excluding setup')
    args = p.parse_args()
    raw = args.raw_dir.resolve()
    require(HERE in raw.parents and args.model_timeout > 0, 'invalid R6A output directory or time limit')
    req = inputs()
    print(f'Blind request hashes verified: {len(req)} unique IDs', flush=True)
    if args.check:
        for size in SIZES:
            if (raw/(size+'.jsonl')).exists() or (raw/(size+'-meta.json')).exists() or (args.only_14b_on_l4 and size == '8B'):
                print(size, verify(raw, size, req), 'verified rows')
        return
    raw.mkdir(parents=True, exist_ok=True)
    lock = HERE/'.replay-cloud.lock'
    with lock.open('x') as handle:
        handle.write('Check colab sessions before clearing a stale lock.\n')
    try:
        run(raw, req, args.only_14b_on_l4, args.model_timeout)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
