"""Paired 16-region plasticity experiment. Run: python dyn_run.py"""
import argparse
import ctypes as ct
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal.windows import hann
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
N, R = 320, 16
SEEDS = [19, 41, 67, 89, 107, 131]
PILOT = {"weak": (2.5, 1.0), "reference": (4.3, 1.0),
              "strong_input": (6.8, 1.0), "strong_gain": (4.3, 2.5),
              "joint_stress": (6.8, 2.5)}
CONDITIONS = {**PILOT, "gain_1p5": (4.3, 1.5), "gain_2p0": (4.3, 2.0),
              "underdrive": (-1.0, 1.0)}
RULES = {"pair": (0, 0.0), "triple": (1, 0.005), "triple_tonic": (2, 0.005),
         "frozen": (3, 0.0)}
COLS = ["e_spikes", "i_spikes", "mean_e_current", "mean_i_current",
        "ee_weight", "ie_magnitude", "ee_bound_fraction", "rate_0", "modulator", "eligibility_0"]
F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


def avalanches(x, width):
    count = x[:len(x)//width*width].reshape(-1, width).sum(axis=1)
    active = count > 0
    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    a, b = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    # Discard runs touching recording boundaries: size and duration may be censored.
    use = (a > 0) & (b < len(count))
    a, b = a[use], b[use]
    totals = np.r_[0, np.cumsum(count, dtype=np.int64)]
    size, duration = totals[b]-totals[a], (b-a)*width
    def hist(v):
        values, freq = np.unique(v, return_counts=True)
        return dict(zip(map(str, values), map(int, freq)))
    return {"n": len(a), "size_hist": hist(size), "duration_ms_hist": hist(duration),
            "p50": float(np.median(size)) if len(a) else None,
            "p95": float(np.percentile(size, 95)) if len(a) else None,
            "max": int(size.max()) if len(a) else None,
            "nonempty_bins": float(active.mean())}


def coherence(region, seed):
    # Welch magnitude-squared coherence: 10 ms bins, 1.28 s Hann, 50% overlap.
    region = region.reshape(-1, 10, R).sum(axis=1)
    win = sliding_window_view(region, 128, axis=0)[::64]
    ft = np.fft.rfft((win-win.mean(axis=2, keepdims=True))*hann(128, sym=False), axis=2)
    freq = np.fft.rfftfreq(128, d=0.01)
    ft = ft[:, :, (freq >= 2) & (freq <= 25)]
    def msc(f):
        cov = np.einsum("sif,sjf->ijf", f, f.conj(), optimize=True)
        power = np.diagonal(cov, axis1=0, axis2=1).real.T
        denom = power[:, None]*power[None, :]
        ratios = np.divide(np.abs(cov)**2, denom, out=np.full(denom.shape, np.nan),
                           where=denom > 0)
        values = ratios[np.triu_indices(R, k=1)]
        return float(np.nanmean(values)) if np.isfinite(values).any() else None
    rng = np.random.default_rng(seed)
    null = np.stack([ft[rng.permutation(len(ft)), i] for i in range(R)], axis=1)
    return msc(ft), msc(null)


def metrics(spikes, windows, seed):
    raw_count = spikes.sum(axis=1).astype(float)
    bins = windows[:, :2].sum(axis=1)*10/N
    cut = len(bins)//2
    x, areas, w, rate = raw_count[cut*100:], spikes[cut*100:], windows[cut:], bins[cut:]
    lagged, future = x[:-1], x[1:]
    v = np.var(lagged)
    slope = np.mean((lagged-lagged.mean())*(future-future.mean()))/v if v else None
    positive = lagged > 0
    cond = future[positive].sum()/lagged.sum() if lagged.sum() else None
    ac = {str(width): avalanches(x.astype(np.int32), width) for width in [1, 2]}
    coh, null = coherence(areas, seed)
    c_i, c_e = float(w[:, 3].mean()), float(w[:, 2].mean())
    return {
        "all_mean_hz": float(bins.mean()), "first_quarter_hz": float(bins[:len(bins)//4].mean()),
        "last_quarter_hz": float(bins[-len(bins)//4:].mean()),
        "mean_hz": float(rate.mean()), "e_hz": float(w[:, 0].mean()*10/256),
        "i_hz": float(w[:, 1].mean()*10/64), "rate_sd_hz": float(rate.std()),
        "rate_cv": float(rate.std()/rate.mean()) if rate.mean() else None,
        "silent_100ms": float((rate == 0).mean()), "low_100ms": float((rate < 1).mean()),
        "burst_100ms": float((rate > 40).mean()), "peak_100ms_hz": float(rate.max()),
        "e_target_rmse_hz": float(np.sqrt(np.mean((w[:, 0]*10/256-8)**2))),
        "mean_excitatory_current": c_e, "mean_inhibitory_current_magnitude": c_i,
        "ei_current_ratio": c_e/c_i if c_i else None,
        "branch_ar1": float(slope) if slope is not None else None,
        "branch_active_pooled": float(cond) if cond is not None else None,
        "region_msc": coh, "region_permuted_msc": null, "avalanche": ac,
        "end_ee_weight": float(w[-1, 4]), "end_ie_magnitude": float(w[-1, 5]),
        "end_ee_bound_fraction": float(w[-1, 6]),
    }


def aggregate(rows):
    out = {}
    for row in rows:
        out.setdefault(row["condition"]+"/"+row["rule"], []).append(row["metrics"])
    def describe(v):
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v)>1 else None,
                "n_defined": len(v)}
    groups = {}
    for k, rr in out.items():
        groups[k] = {}
        for col in rr[0]:
            if col == "avalanche":
                continue
            val = np.asarray([r[col] for r in rr if r[col] is not None])
            if len(val): groups[k][col] = describe(val)
        for width in [1, 2]:
            for stat in ["n", "p50", "p95", "max", "nonempty_bins"]:
                v = [r["avalanche"][str(width)][stat] for r in rr]
                v = np.asarray([x for x in v if x is not None])
                if len(v): groups[k][f"av{width}_{stat}"] = describe(v)
    contrasts = {}
    for cond in CONDITIONS:
        for base, comp in [("pair", "triple"), ("triple", "triple_tonic"), ("frozen","pair")]:
            a = {r["seed"]: r["metrics"] for r in rows if r["condition"]==cond and r["rule"]==base}
            b = {r["seed"]: r["metrics"] for r in rows if r["condition"]==cond and r["rule"]==comp}
            pairs = sorted(set(a)&set(b))
            if len(pairs) < 2: continue
            group = {}
            for col in ["mean_hz", "e_target_rmse_hz", "burst_100ms", "region_msc", "rate_cv"]:
                d = np.array([b[s][col]-a[s][col] for s in pairs
                              if b[s][col] is not None and a[s][col] is not None])
                if len(d)<2: continue
                half = float(student_t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
                group[col] = {"paired_delta": float(d.mean()), "ci95": [d.mean()-half,d.mean()+half],
                              "per_seed_deltas": d.tolist()}
            contrasts[f"{cond}/{comp}-{base}"] = group
    return groups, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="one seed, 8 s; separate output")
    parser.add_argument("--no-followup", action="store_true", help="omit intrinsic current and frozen controls")
    args = parser.parse_args()
    ticks, seeds = (8000, SEEDS[:1]) if args.pilot else (40000, SEEDS)
    if ticks%2000: raise ValueError("metrics require complete analysis windows")
    RESULTS.mkdir(exist_ok=True)
    rows, traces = [], {}
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="snn_dyn_") as tmp:
        libpath = Path(tmp)/("dyn.dll" if platform.system()=="Windows" else "dyn.so")
        flags = ["gcc", "-O3", "-std=c11", "-shared", "-fPIC", str(ROOT/"dyn_kernel.c"),
                 "-o", str(libpath), "-lm"]
        subprocess.run(flags, check=True)
        dll = ct.CDLL(str(libpath)); fn=dll.simulate
        fn.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_float, ct.c_float, ct.c_float,
                       np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"), F32,
                       np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")]
        fn.restype = ct.c_int
        conditions = PILOT if args.pilot else CONDITIONS
        for cond,(bias,gain) in conditions.items():
            active = ["pair", "triple"]
            if not args.no_followup and not args.pilot:
                if cond in ("underdrive","reference"): active.append("triple_tonic")
                if cond in ("reference","strong_gain"): active.append("frozen")
            for seed in seeds:
                hashes = None
                for rule in active:
                    mode, speed = RULES[rule]
                    spike=np.zeros((ticks,R),np.uint8); w=np.zeros((ticks//100,len(COLS)),np.float32)
                    dig=np.zeros(2,np.uint64)
                    rc=fn(seed,ticks,mode,bias,gain,speed,spike,w,dig)
                    if rc or not np.all(np.isfinite(w)): raise RuntimeError((cond,seed,rc))
                    if hashes is None: hashes=dig.copy()
                    np.testing.assert_array_equal(hashes,dig)
                    np.testing.assert_array_equal(spike.reshape(-1,100,R).sum(axis=(1,2)),
                                                  w[:,:2].sum(axis=1))
                    name=f"{cond}_{seed}_{rule}"
                    traces[name+"_spikes"]=spike; traces[name+"_100ms"]=w
                    rows.append({"condition":cond,"rule":rule,"seed":seed,
                                 "initial_hash":hex(int(dig[0])),"input_rng_end":hex(int(dig[1])),
                                 "metrics":metrics(spike,w,seed)})
            print(f"{cond}: {len(rows)} runs", flush=True)
        if platform.system()=="Windows":
            import _ctypes
            _ctypes.FreeLibrary(dll._handle)
    groups, contrasts = aggregate(rows)
    basename="dyn_pilot" if args.pilot else "dyn"
    np.savez_compressed(RESULTS/(basename+"_traces.npz"), **traces)
    result={"ticks":ticks,"analysis_ticks":[ticks//2,ticks],"seeds":seeds,
            "network":{"n":N,"regions":R,"e":256,"i":64,"outdegree":32,"n_synapses":N*32},
            "conditions_bias_egain":conditions,"rules_mode_scaling":RULES,
            "trace_100ms_cols":COLS,"python":platform.python_version(),"numpy":np.__version__,
            "scipy":scipy.__version__, "compiler":subprocess.check_output(["gcc","-dumpfullversion"],text=True).strip(),
            "wall_s":round(time.perf_counter()-start,2),"rows":rows,"groups":groups,
            "paired_unadjusted_t_intervals":contrasts}
    (RESULTS/(basename+".json")).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,
                                                       separators=(",",":")),encoding="utf-8")
    if not args.pilot:
        from dyn_figure import render
        render(rows,groups,traces,RESULTS/"dyn_phase.svg")
    print(f"{len(rows)} trajectories, {result['wall_s']} wall s",flush=True)


if __name__=="__main__":
    main()
