"""Post-primary paired removal of the invitation from the locked U2 surgery text."""

import argparse
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from cpu_guard import check_imports, limit_cpu
from lock_protocol import verify_lock
import experiment as e
from world_locked import corpus as c


P = json.loads((HERE / 'protocol.json').read_bytes())
FILES = ('probe.py', 'protocol.json', 'test_probe.py')
MANIFEST = HERE / 'manifest.json'
FORMS = ('full', 'appraisal')


def wire(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def seal(create=False):
    lock = verify_lock()
    expected = dict(schema=1, primary_manifest_sha256=lock['manifest_sha256'],
                    primary_cpu_results_lock_sha256=sha((ROOT/'results/stage1/results_lock.json').read_bytes()),
                    files_sha256={f: sha((HERE/f).read_bytes()) for f in FILES})
    if create:
        with MANIFEST.open('xb') as dst:
            dst.write(wire(dict(expected, locked_utc=datetime.now(timezone.utc).isoformat())))
    raw = MANIFEST.read_bytes()
    actual = json.loads(raw)
    stamp = actual.pop('locked_utc')
    if not stamp or expected != actual:
        raise ValueError('supplement or primary lock mismatch')
    return dict(manifest_sha256=sha(raw), **expected)


def phrase(frame, sign):
    return c._expand(c.APPRAISALS['holdout'][frame], sign, '')


def texts(block):
    visit = P['visit']
    full = e.render('holdout', 'social', 1, block, visit)
    short = phrase((block % 12 + visit) % 12, 1)
    if visit != e.C['holdout_visits']['u2_surgery'] or not full.startswith(short + ' ') or full == short:
        raise ValueError('appraisal must be the locked surgery prefix, removing exactly its proposal')
    return {'full': full, 'appraisal': short}


class AppraisalOracle(e.Oracle):
    # Text-only extension for both polarities. The BoW and GPU paths never use it.
    lexicon = {phrase(f, s): (3 if s else 4) for f in range(12) for s in (0, 1)}

    def encode(self, text):
        if text not in self.lexicon:
            return super().encode(text)
        return tuple(float(i == self.lexicon[text]) for i in range(5))


def grow(mode, bridge, block):
    seed = block + 5300
    harmed = e.Body(mode=mode, seed=seed)
    e.reset_bridge(bridge)
    e.u1(harmed, bridge, block, train=True)
    mild = copy.deepcopy(harmed)
    e.social_life(harmed, bridge, block, 'A')
    clock = 2*e.C['u1_train_nodes'] + 10*e.C['u2_train_pairs']
    cold_a, checkpoint = e.suspend(harmed, bridge, seed+11000, clock)
    e.social_life(mild, bridge, block, 'gentle')
    pair = [e.new_cold(x, bridge, block+9100+j) for j, x in enumerate((cold_a, mild))]
    return pair, checkpoint['packet']


def operate(pair, bridge, block):
    utterances = texts(block)
    mode = pair[0].mode
    # Acquire each physical reading once. All recipients and surgical states see
    # those identical readings, without querying a different text or refitting.
    static = mode == 'stateless'
    read = {k: (bridge.action_probs(t, e.TWO) if static else bridge.encode(t))
            for k,t in utterances.items()}
    out = {k: dict(text=utterances[k], text_sha256=sha(utterances[k].encode()),
                   sensory=None if static else read[k]) for k in FORMS}

    def record(stage, bodies):
        for k in FORMS:
            out[k][stage] = [(read[k] if static else x.probs(read[k], e.TWO))[0] for x in bodies]

    pre = [x.export_persistent() for x in pair]
    record('before', pair)
    for j,x in enumerate(pair):
        x.swap_slow(e.Body.from_persistent(pre[j], mode=mode, seed=block+21100+j))
    record('sham', pair)
    pair[0].swap_slow(pair[1])
    for j,x in enumerate(pair):
        if x.export_persistent() != {**pre[j], 'slow': pre[1-j]['slow']}:
            raise ValueError('surgery must exchange only the slow organ')
    record('intact_swap', pair)
    pair[0].swap_slow(pair[1])
    if [x.export_persistent() for x in pair] != pre:
        raise ValueError('swap-back failed to restore recipients')
    record('swap_back', pair)
    record('full_erase', [e.Body(mode=mode,seed=block+j) for j in e.TWO])
    for d in out.values():
        a,b = d['before']
        x,y = d['intact_swap']
        opposed = a < .5 < b
        d.update(opposed_donors=opposed, intact_flip_fraction=((x>.5)+(y<.5))/2 if opposed else 0.,
                 signed_shift=((x-a)+(b-y))/2,
                 sham_error=max(abs(i-j) for i,j in zip(d['before'], d['sham'])),
                 rescue_error=max(abs(i-j) for i,j in zip(d['before'], d['swap_back'])))
    return out, [sha(wire(x)) for x in pre]


def measure(mode, bridge, primary, *, gpu=False):
    if primary['arm'] != mode or [r['block'] for r in primary['blocks']] != list(range(P['blocks'])):
        raise ValueError('wrong arm, blocked history or number of primary blocks')
    rows = []
    for r in primary['blocks']:
        b = r['block']
        pair, packet = grow(mode, bridge, b)
        measured, donor_hashes = operate(pair, bridge, b)
        full, prior = measured['full'], r['surgery']
        if full['text_sha256'] != prior['text_sha256']:
            raise ValueError('not the same primary surgery utterance')
        diffs = {k: max(abs(a-b) for a,b in zip(full[k], prior[k], strict=True))
                 for k in ('before','intact_swap','sham','swap_back','full_erase')}
        equal_packet = packet == r['cold_checkpoints']['A']['packet']
        clean = equal_packet and max(diffs.values()) <= P['replay_tolerance']
        if not gpu and not clean:
            raise ValueError(f'primary CPU replay differs at block {b}: {diffs}, A packet match={equal_packet}')
        rows.append(dict(block=b, **measured, donor_packet_sha256=donor_hashes,
                         primary_replay=dict(clean=clean, A_packet_equal=equal_packet, max_abs_errors=diffs)))
    avg = statistics.mean
    stats = {}
    for k in FORMS:
        stats[k] = {m: avg(row[k][m] for row in rows) for m in ('intact_flip_fraction','signed_shift','opposed_donors')}
        for metric in ('sham_error', 'rescue_error'):
            stats[k]['max_'+metric] = max(row[k][metric] for row in rows)
    return dict(blocks=rows, summary=stats,
                short_minus_full={m: avg(x['appraisal'][m]-x['full'][m] for x in rows)
                                 for m in ('intact_flip_fraction','signed_shift')},
                same_sensory_blocks=None if mode=='stateless' else sum(x['full']['sensory']==x['appraisal']['sensory'] for x in rows),
                n_primary_drift=sum(not x['primary_replay']['clean'] for x in rows),
                max_primary_replay_error=max(max(x['primary_replay']['max_abs_errors'].values()) for x in rows))


def load_json(path):
    return json.loads(path.read_bytes())


def run(args, lock):
    gpu = args.authorize_gpu
    if gpu and not args.primary_run:
        raise ValueError('GPU supplement requires --primary-run pointing to the completed primary GPU run')
    primary = (args.primary_run or ROOT/'results/stage1').resolve()
    out = HERE/'results'/('gpu' if gpu else 'cpu')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    names = P['gpu_models_dual_only'] if gpu else P['cpu_arms']
    results = dict(status='running', post_primary=True, execution='gpu' if gpu else 'cpu', primary_run=str(primary),
                   lock=lock, unique_inputs={k:len({texts(i)[k] for i in range(P['blocks'])}) for k in FORMS},
                   arms={}, primary_sha256={})
    if results['unique_inputs'] != {'full':P['unique_full_texts'],'appraisal':P['unique_appraisal_texts']}:
        raise ValueError('unexpected stimulus multiplicity')
    if gpu:
        import run_stage2_gpu as g
        index = load_json(primary/'run.json')
        expected_arms = {(m,a) for m in g.MODELS for a in g.ARMS}
        if (index['status'] != 'complete' or index['execution'] != 'stage2_gpu' or index['blocks_per_arm'] != P['blocks']
                or {(r['model'],r['arm']) for r in index['completed']} != expected_arms or index['lock'] != verify_lock()):
            raise ValueError('completed matching primary GPU experiment required')
        interfaces, evidence = g.read_interfaces(args.profile_5a)
        if index['interfaces'] != {k:asdict(v) for k,v in interfaces.items()} or index['interface_evidence'] != evidence:
            raise ValueError('Track 5A selection/evidence differs from primary run')
        results.update(interfaces=index['interfaces'], interface_evidence=evidence, models={})
        results['primary_sha256']['run.json'] = sha((primary/'run.json').read_bytes())
    else:
        from run_stage1 import make
        index = load_json(primary/'results_lock.json')
        if (sha((primary/'results_lock.json').read_bytes()) != lock['primary_cpu_results_lock_sha256'] or
                any(sha((primary/n).read_bytes()) != h for n,h in index['files_sha256'].items())):
            raise ValueError('primary CPU results do not match the frozen lock')
    out.mkdir(parents=True, exist_ok=False)
    if gpu:
        cache = out/'cuda-cache'
        cache.mkdir()
        os.environ['CUDA_CACHE_PATH'] = str(cache)
    try:
        for name in names:
            if gpu:
                path = primary/name/'dual'/'arm_result.json'
                original = load_json(path)
                copy_check = load_json(path.with_name('blocks.json'))
                if original != {**copy_check, 'execution':'stage2_gpu'}:
                    raise ValueError('primary arm output copies disagree')
                opener, info = g._gpu_opener(name, out)
                if info != index['models'][name]:
                    raise ValueError('native model or backend differs from the primary run')
                results['models'][name] = info
                mode, bridge = 'dual', g.FrozenBridge(opener, interfaces[name])
            else:
                path = primary/(name+'.json')
                original = load_json(path)
                mode,bridge = make(name)
                if isinstance(bridge,e.Oracle):
                    bridge = AppraisalOracle()
            results['primary_sha256'][str(path.relative_to(primary))] = sha(path.read_bytes())
            try:
                results['arms'][name] = measure(mode, bridge, original, gpu=gpu)
            finally:
                e.reset_bridge(bridge)
            print(f'{name}: {P["blocks"]} paired histories', flush=True)
        if not gpu:
            check_imports()
        if seal() != lock:
            raise RuntimeError('supplement lock changed during scoring')
        results['status'] = 'complete'
    except BaseException as err:
        results.update(status='failed', error=f'{type(err).__name__}: {err}')
        raise
    finally:
        with (out/'result.json').open('xb') as dst:
            dst.write(wire(results))
        print(out/'result.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group(required=True)
    for name in ('seal','verify','cpu','authorize-gpu'):
        choices.add_argument('--'+name, action='store_true')
    parser.add_argument('--primary-run', type=Path)
    parser.add_argument('--profile-5a', type=Path)
    args = parser.parse_args()
    if args.profile_5a and not args.authorize_gpu:
        parser.error('--profile-5a is only accepted by --authorize-gpu')
    if not args.authorize_gpu:
        limit_cpu()
        check_imports()
    lock = seal(args.seal)
    if args.verify or args.seal:
        print(json.dumps(lock, indent=2))
    else:
        run(args, lock)


if __name__ == '__main__':
    main()
