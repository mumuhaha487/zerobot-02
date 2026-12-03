"""Run four single-CPU experiments, inference, figures and the research report."""

import os
import sys

sys.dont_write_bytecode = True
for k in ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
          "NUMEXPR_MAX_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import json
import platform
import time
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent


def pin():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        ptr = ctypes.POINTER(ctypes.c_size_t)
        k.GetProcessAffinityMask.argtypes = (wintypes.HANDLE, ptr, ptr)
        k.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
        h, mask, system = k.GetCurrentProcess(), ctypes.c_size_t(), ctypes.c_size_t()
        if not k.GetProcessAffinityMask(h, ctypes.byref(mask), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not k.SetProcessAffinityMask(h, mask.value & -mask.value):
            raise ctypes.WinError(ctypes.get_last_error())
    elif hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})


def write(rel, content):
    path = ROOT/rel
    path.parent.mkdir(exist_ok=True)
    path.write_bytes((content.rstrip()+"\n").encode("utf-8"))
    return rel


def dump(a):
    return json.dumps(a, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)


def sha(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


def main():
    pin()
    import numpy as np
    import analysis_r4c, report_r4c
    import e1, e2, e3, e4
    modules = (e1,e2,e3,e4)
    analysis_r4c.check()
    ex, artifacts = {}, []
    start = time.perf_counter()
    for i, module in enumerate(modules, 1):
        name = f"E{i}"
        seeds = list(range(440000+1000*i, 440032+1000*i))
        print(f"{name}: 32 held-out blocks, one CPU", flush=True)
        d = module.run(seeds)
        assert [b["seed"] for b in d["blocks"]] == seeds
        ex[name] = d
        artifacts.append(write(f"results/{name.lower()}.json", dump(d)))
        svg = module.figure(d)
        root = ET.fromstring(svg)
        assert root.tag.endswith("}svg") and "viewBox" in root.attrib and len(list(root.iter())) > 20
        artifacts.append(write(f"figures/{name.lower()}.svg", svg))
    stats = analysis_r4c.analyze(ex)
    artifacts.append(write("results/statistics.json", dump(stats)))
    artifacts.append(write("REPORT_R4C_EMERGENCE.md", report_r4c.build(ex, stats, modules)))
    inputs = sorted([p.name for p in ROOT.glob("*.py")] + ["PROTOCOL.md"])
    manifest = {"python": platform.python_version(), "numpy": np.__version__, "cpu_threads": 1,
                "source": {f:sha(f) for f in inputs}, "artifacts": {f:sha(f) for f in artifacts}}
    write("MANIFEST.json", dump(manifest))
    receipt = ROOT/"REPRODUCED.json"
    if receipt.exists() and json.loads(receipt.read_bytes())["manifest_sha256"] != sha("MANIFEST.json"):
        receipt.unlink()
    print(f"PASS: {len(artifacts)} artifacts, {sum(len(v) for v in stats.values())} paired contrasts, "
          f"{time.perf_counter()-start:.1f}s; manifest={sha('MANIFEST.json')}", flush=True)


if __name__ == "__main__":
    main()
