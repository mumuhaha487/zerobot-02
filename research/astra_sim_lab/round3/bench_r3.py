"""Paired single-thread cost of the two bodies on identical physical transition tapes."""
import ctypes
import hashlib
import json
import os
import platform
import statistics
import sys
import time

THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS')
for _v in THREAD_VARS:
    os.environ[_v] = '1'

import numpy as np

from brain import Brain
from forage import EMPTY, UTILITY, operate


def _cycle_reader():
    if sys.platform != 'win32':
        return None
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    q = k32.QueryThreadCycleTime
    q.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))
    q.restype = ctypes.c_int
    thread = ctypes.c_void_p(-2)  # GetCurrentThread() pseudo-handle.
    ticks = ctypes.c_uint64()

    def read():
        if not q(thread, ctypes.byref(ticks)):
            raise ctypes.WinError(ctypes.get_last_error())
        return ticks.value
    return read


def _tape(n, steps, seed):
    rng = np.random.default_rng(seed)
    m = np.full(n, EMPTY)
    idx = np.arange(n)
    record = []
    for _ in range(steps):
        price = rng.uniform(.011, .025, (n, 4)).astype(np.float32)
        a = rng.integers(0, 4, n)
        z, nxt, _ = operate(m, a)
        gross = np.where(z >= 0, UTILITY[z], 0.)
        record.append((m, price, a, nxt, z, gross, gross - price[idx, a]))
        m = nxt
    return record


def _run(q, tape, online):
    for i, (m, price, a, nxt, terminal, gross, net) in enumerate(tape):
        p = q.choose_probs(m, price)
        if online:
            q.event(m, a, nxt, terminal, p)
            q.credit(terminal, gross, net)
            if i % 4 == 3:
                q.consolidate(.025)


def _snapshot(n, seed):
    # Fill the graph and body from a common forced experience tape before timing.
    # Mean the two initial weight tensors to avoid privileging one encoder.
    tape = _tape(n, 80, seed)
    aa = []
    for kind in ('snn', 'rate'):
        b = Brain(n, kind=kind)
        _run(b, tape, True)
        aa.append(b.as_arrays())
    a, b = aa
    for k in a:
        if k == 'ws':
            a[k] = (a[k] + b[k]) * .5
        else:
            np.testing.assert_array_equal(a[k], b[k])
    return a


def run_bench(n=16, steps=48, repeats=6):
    """Measured cycles are amortized across n organisms, not a serial device estimate."""
    if n < 1 or steps < 1 or repeats < 2:
        raise ValueError('n, steps must be positive and >=2 paired repetitions are required')
    cycle = _cycle_reader()
    state = _snapshot(n, 703619)
    tape = _tape(n, steps, 330981)
    fields = {k: int(v[0].nbytes * 8) for k, v in state.items()}
    models = ('snn', 'rate')
    stages = ('online', 'frozen')
    timing = {stage: {kind: [] for kind in models} for stage in stages}

    def trial(kind, stage, measure):
        q = Brain.from_arrays(state, kind).mode('full')
        if stage == 'frozen':
            q.freeze()
        wall0, cpu0 = time.perf_counter_ns(), time.thread_time_ns()
        c0 = cycle() if cycle else 0
        _run(q, tape, stage == 'online')
        c1 = cycle() if cycle else 0
        wall1, cpu1 = time.perf_counter_ns(), time.thread_time_ns()
        if measure:
            count = n * steps
            assert q.decisions == count
            timing[stage][kind].append(dict(rep=rep, order=order, batch_wall_ns=wall1-wall0,
                thread_cpu_ns=cpu1-cpu0, thread_cycles=c1-c0 if cycle else None,
                ns_per_individual_decision=(wall1-wall0)/count,
                cycles_per_individual_decision=(c1-c0)/count if cycle else None,
                gated=q.gated, backups=q.backups))
    for stage in stages:
        for kind in models:
            trial(kind, stage, False)
    for rep in range(repeats):
        # Reverse both stage and kind order on successive paired repetitions.
        for stage in (stages if rep % 2 == 0 else stages[::-1]):
            for order, kind in enumerate(models if (rep + stages.index(stage)) % 2 == 0 else models[::-1]):
                trial(kind, stage, True)
    summary = {}
    for stage, t in timing.items():
        sub = {}
        for kind, samples in t.items():
            sub[kind] = dict(wall_ns_per_decision=statistics.median(r['ns_per_individual_decision'] for r in samples),
                cycles_per_decision=statistics.median(r['cycles_per_individual_decision'] for r in samples) if cycle else None,
                gated_per_batch=statistics.median(r['gated'] for r in samples),
                backups_per_batch=statistics.median(r['backups'] for r in samples))
        for metric, field in (('wall', 'batch_wall_ns'), ('cycles', 'thread_cycles')):
            sub['paired_snn_over_rate_' + metric] = statistics.median(
                a[field] / b[field] for a, b in zip(t['snn'], t['rate'])) if cycle or metric == 'wall' else None
        summary[stage] = sub
    return dict(thread_env={k:os.environ[k] for k in THREAD_VARS}, python=sys.version.split()[0], numpy=np.__version__,
                platform=platform.platform(), processor=platform.processor(), cycles_api='QueryThreadCycleTime' if cycle else None,
                bodies_per_batch=n, decisions_per_body=steps, pairs_per_stage=repeats, warmup_per_cell=1,
                setup_and_serialization_timed=False, online='choose + event + credit + consolidate every 4 windows',
                frozen='choose only', persistent_bits_per_body={k:sum(fields.values()) for k in models},
                persistent_bits_by_field=fields,
                start_digest=hashlib.sha256(b''.join(state[k].tobytes() for k in sorted(state))).hexdigest(),
                tape_digest=hashlib.sha256(b''.join(x.tobytes() for ti in tape for x in ti)).hexdigest(),
                summary=summary, samples=timing)


if __name__ == '__main__':
    print(json.dumps(run_bench(), ensure_ascii=False, indent=2))
