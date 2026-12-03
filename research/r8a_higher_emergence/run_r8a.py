"""Run all four CPU experiments twice and publish only matching artifacts."""

import argparse
import ctypes
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
MODULES = ("m1_signal", "m2_sleep", "m3_culture", "m4_boundary")
REPEATS = 5000
os.environ.update({k: "1" for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                     "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                                     "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")})
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                  PYTHONHASHSEED="0", PYTHONUTF8="1")


def bind_cpu():
    if sys.platform == "win32":
        lib = ctypes.WinDLL("kernel32", use_last_error=True)
        word = ctypes.c_size_t
        handle = ctypes.c_void_p(-1)
        mask, system_mask = word(), word()
        if not lib.GetProcessAffinityMask(handle, ctypes.byref(mask), ctypes.byref(system_mask)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not lib.SetProcessAffinityMask(handle, word(mask.value & -mask.value)):
            raise ctypes.WinError(ctypes.get_last_error())
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})


def encode(obj, compact=False):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       indent=None if compact else 2,
                       separators=(",", ":") if compact else None) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def quantile(values, p):
    q = (len(values)-1)*p
    j = int(q)
    return values[j] + (q-j)*(values[min(j+1, len(values)-1)]-values[j])


def inference(modules):
    out = {}
    for m, result in modules.items():
        for key, v in sorted(result["contrasts"].items()):
            name = m+"."+key
            assert len(v) == 32 and all(math.isfinite(x) for x in v), name
            pos = sum(x > 1e-12 for x in v)
            neg = sum(x < -1e-12 for x in v)
            n = pos+neg
            p = min(1., 2*sum(math.comb(n, k) for k in range(min(pos, neg)+1))/2**n)
            rng = random.Random(int(digest(name.encode())[:16], 16))
            bs = sorted(sum(rng.choices(v, k=len(v)))/len(v) for _ in range(REPEATS))
            out[name] = dict(mean=sum(v)/len(v), lo=quantile(bs, .025), hi=quantile(bs, .975),
                             pos=pos, neg=neg, ties=32-n, p=p)
    prior = 0.
    for j, name in enumerate(sorted(out, key=lambda k: (out[k]["p"], k))):
        prior = max(prior, min(1., (len(out)-j)*out[name]["p"]))
        out[name]["p_holm"] = prior
    return out


def compute(directory):
    from figures import make_figures
    from reporting import REPORT, report, verdicts
    modules = {}
    for i, name in enumerate(MODULES, 1):
        print(f"M{i}: 32 blocks", flush=True)
        seeds = list(range(880000+1000*i, 880032+1000*i))
        result = importlib.import_module(name).run(seeds)
        assert len(result["blocks"]) == 32
        assert [b["seed"] for b in result["blocks"]] == seeds
        modules[f"m{i}"] = result
        write(directory/"results"/f"m{i}.json", encode(result, compact=True))
    stats = inference(modules)
    write(directory/"results"/"statistics.json", encode(stats))
    decisions = verdicts(modules, stats)
    write(directory/"results"/"verdicts.json", encode(decisions))
    write(directory/REPORT, report(decisions, stats).encode())
    for name, svg in make_figures(modules, stats).items():
        write(directory/"figures"/(name+".svg"), svg.encode())
    assert len(list((directory/"figures").glob("*.svg"))) == 4


def files(directory):
    return {p.relative_to(directory).as_posix(): p.read_bytes()
            for p in sorted(directory.rglob("*")) if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    bind_cpu()
    if args.child:
        directory = args.child.resolve()
        if directory.parent.parent != ROOT or not directory.parent.name.startswith(".r8a-"):
            parser.error("child output must be a private directory under this experiment")
        compute(directory)
        return
    with TemporaryDirectory(dir=ROOT, prefix=".r8a-") as tmp:
        runs = []
        for iteration in (1, 2):
            path = Path(tmp)/str(iteration)
            print(f"Independent full run {iteration}/2", flush=True)
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child", str(path)],
                           check=True, cwd=ROOT)
            runs.append(files(path))
        a, b = runs
        keys = sorted(set(a) | set(b))
        mismatch = [k for k in keys if a.get(k) != b.get(k)]
        expected = {"results/"+n+".json" for n in ("m1", "m2", "m3", "m4", "statistics", "verdicts")}
        expected.update("figures/"+n+".svg" for n in MODULES)
        expected.add("REPORT_R8A_HIGHER_EMERGENCE.md")
        if mismatch or set(keys) != expected:
            raise RuntimeError(f"artifact check failed: {mismatch}, {len(keys)} artifacts")
        for k in keys:
            write(ROOT/k, a[k])
        evidence = {k: {"run_1": digest(a[k]), "run_2": digest(b[k]), "bytes": len(a[k])}
                    for k in keys}
        sources = [*ROOT.glob("*.py"), *ROOT.glob("*rotocol.md"), ROOT/"PROTOCOL.md",
                   *sorted((ROOT/"sections").glob("*.md"))]
        write(ROOT/"REPRODUCED.json", encode(dict(artifacts=evidence, matches=len(keys),
              python=sys.version.split()[0], replicates=2, blocks_per_experiment=32,
              compute="sequential single-thread CPU; no accelerator dependencies",
              source_sha256={p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in sources})))
    print(f"Verified {len(keys)} byte-identical artifacts. See {ROOT/'REPRODUCED.json'}", flush=True)


if __name__ == "__main__":
    main()
