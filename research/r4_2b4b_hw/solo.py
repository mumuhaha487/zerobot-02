"""Isolated-process CUDA inference measurements. Each block starts unloaded."""
import argparse
import collections
import contextlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from hw_meter import Sampler, stats, write_json

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "r4_shared"
sys.path.insert(0, str(SHARED))
NATURAL = ("User: The battery is low and the north path is blocked. "
           "Which route reaches the charger before sunset?\nAssistant: The southern path is open.\n")


def inputs(b):
    ids = (b.tokenize(NATURAL) * 80)[:512]
    assert len(ids) == 512
    # Synthetic analog observations, scaled to the real embedding RMS.
    sample = b.token_embeddings(ids[:25])
    body = np.random.default_rng(42).normal(size=(5, b.dim)).astype('f')
    body *= np.sqrt(np.mean(sample ** 2))
    return {"body5": {"embd": body}, "text25": {"tokens": ids[:25]},
            "history517": {"embd": np.vstack((b.token_embeddings(ids), body))}}


def allocations(path):
    txt = path.read_text(encoding="utf-8", errors="replace")
    parts = {}
    for name in ("model", "KV", "compute", "output"):
        hits = re.findall(r"\bCUDA0\s+" + name + r" buffer size\s*=\s*([\d.]+) MiB", txt)
        if hits:
            parts[name] = float(hits[-1])
    parts["offload"] = re.findall(r"offloaded\s+(\d+/\d+) layers to GPU", txt)
    return parts


def worker(args):
    from gguf_gpu_bridge import GGUFBridge

    path = args.file
    path.parent.mkdir(parents=True, exist_ok=True)
    log = path.with_suffix(".log")
    rows = []
    from alloc_meter import AllocationMeter
    with Sampler() as meter, (AllocationMeter(SHARED/"llama_cuda") if args.kind == "alloc"
                              else contextlib.nullcontext()) as allocations_meter:
        with GGUFBridge(args.model, ctx=args.ctx, kv=args.kv, log_path=log) as b:
            pref = inputs(b)
            cases = ([(p, n) for p in ("body5", "text25") for n in (1, 4, 16)]
                     if args.ctx == 512 else [("history517", 16)])
            if args.kind == "alloc":
                cases = [("body5", 2)]
            for p, n in cases:
                b.generate(**pref[p], n=n)
            rng = random.Random(785 + args.block)
            for i in range(args.reps):
                order = list(cases)
                rng.shuffle(order)
                for p, n in order:
                    tic = time.perf_counter_ns()
                    out = b.generate(**pref[p], n=n)
                    end = time.perf_counter_ns()
                    assert len(out["tokens"]) == n and len(out["tpot_ms"]) == n - 1
                    rows.append(dict(prompt=p, n=n, iteration=i, start_ns=tic, end_ns=end,
                                     tokens=out["tokens"], ttft_ms=out["ttft_ms"],
                                     tpot_ms=out["tpot_ms"], wall_ms=(end-tic)/1e6))
            meter.rows.append(meter.board.read())
    data = dict(model=args.model, ctx=args.ctx, kv=args.kv, block=args.block,
                allocations=allocations(log), memory=meter.summary(), rows=rows,
                nvml_columns=["perf_counter_ns", "total_bytes", "free_bytes", "used_bytes"],
                nvml=meter.rows, buffer_trace=allocations_meter.rows if allocations_meter else [])
    write_json(path, data)
    print(path.name, data["allocations"], "free MiB", data["memory"]["min_free"]/2**20, flush=True)
    return data


def child(out, kind, model, ctx, kv, block, reps, resume=False):
    path = out / f"{kind}_{model}_{ctx}_{kv}_{block}.json"
    if resume and path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        expected = reps*(6 if kind=="solo" and ctx==512 else 1)
        if ((cached["model"],cached["ctx"],cached["kv"],cached["block"])==(model,ctx,kv,block)
                and len(cached["rows"])==expected and cached["allocations"]["offload"]):
            print("Using completed block",path.name,flush=True)
            return cached
    cmd = [sys.executable, "-B", str(Path(__file__)), "--file", str(path), "--kind", kind,
           "--model", model, "--ctx", str(ctx), "--kv", kv, "--block", str(block),
           "--reps", str(reps)]
    subprocess.run(cmd, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return json.loads(path.read_text(encoding="utf-8"))


def run_solo(out, reverse=False, reps=16, resume=False):
    results = []
    out = Path(out)
    models = ["2b", "4b", "4b", "2b"]
    if reverse:
        models = ["4b", "2b", "2b", "4b"]
    for block, model in enumerate(models):
        for ctx in ((512, 2048) if block % 2 == 0 else (2048, 512)):
            results.append(child(out, "solo", model, ctx, "f16", block, reps,resume))
    groups = collections.defaultdict(list)
    for result in results:
        samples=np.asarray(result["nvml"],dtype=np.int64)
        samples=samples[np.argsort(samples[:,0])]
        for row in result["rows"]:
            i,j=samples[:,0].searchsorted([row["start_ns"],row["end_ns"]])
            region=samples[i:j]
            row["sample_peak"]=int(region[:,3].max()) if len(region) else None
            row["sample_free"]=int(region[:,2].min()) if len(region) else None
            groups[result["model"], result["ctx"], row["prompt"], row["n"]].append(row)
    summary = []
    for (model, ctx, prompt, n), rows in sorted(groups.items()):
        steps = [v for r in rows for v in r["tpot_ms"]]
        mem = [r["memory"] for r in results if r["model"] == model and r["ctx"] == ctx]
        summary.append(dict(model=model, ctx=ctx, prompt=prompt, n=n, ttft=stats([r["ttft_ms"] for r in rows]),
                            tpot=stats(steps), decode_tps=1000/np.mean(steps) if steps else None,
                            end_to_end_tps=len(rows)*n*1000/sum(r["wall_ms"] for r in rows),
                            case_peak_used=max(r["sample_peak"] for r in rows if r["sample_peak"] is not None),
                            case_min_free=min(r["sample_free"] for r in rows if r["sample_free"] is not None),
                            peak_used=max(x["max_used"] for x in mem), min_free=min(x["min_free"] for x in mem)))
    write_json(out/"solo.json", summary)


def run_alloc(out,resume=False):
    out = Path(out)
    rows = []
    for model in ["2b", "4b"]:
        for ctx in [512, 1024, 2048, 4096]:
            for kv in ["f16", "q8_0"]:
                r = child(out, "alloc", model, ctx, kv, 0, 1,resume)
                rows.append({k: r[k] for k in ("model","ctx","kv","memory","allocations","buffer_trace")})
    write_json(out/"alloc.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--kind", choices=["solo", "alloc"], required=True)
    p.add_argument("--model", choices=["2b", "4b"], required=True)
    p.add_argument("--ctx", type=int, required=True)
    p.add_argument("--kv", required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--reps", type=int, required=True)
    worker(p.parse_args())
