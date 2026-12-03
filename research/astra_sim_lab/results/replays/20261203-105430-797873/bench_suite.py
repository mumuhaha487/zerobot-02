"""Rebuild the CPU/GPU benchmark, capacity sweep, and quantized-model budget."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/"results"


def budget():
    main=json.loads((RESULTS/"bench.json").read_text(encoding="utf-8"))
    row=next(r for r in main["measurements"]
             if r["backend"]=="gpu" and r["plastic"] and r["n"]==100000)
    free=float(row["smi_allocated"]["memory.free"])
    params=9_000_000_000
    layers,kv_heads,head_dim,elem_bytes=36,8,128,2
    kv_bytes_token=2*layers*kv_heads*head_dim*elem_bytes
    reserve=256
    scenarios=[]
    for bpw in (4.0,4.5,4.8):
        weight=bpw*params/(8*2**20)
        for ctx in (512,1024,2048,4096):
            kv=kv_bytes_token*ctx/2**20
            scenarios.append(dict(bpw=bpw,params=params,ctx=ctx,weight_mib=weight,
                                  kv_mib=kv,workspace_mib=reserve,
                                  margin_after_snn_mib=free-weight-kv-reserve))
    d=dict(observed_free_mib_with_snn_and_cuda_context=free,snn_driver_delta_mib=row["driver_delta_bytes"]/2**20,
           illustrative_kv=dict(layers=layers,kv_heads=kv_heads,head_dim=head_dim,
                                elem_bytes=elem_bytes,bytes_per_token=kv_bytes_token),
           assumptions="9 billion parameters; effective bits per weight includes quantization bookkeeping. "
                       "KV plus flat 256 MiB workspace are examples, not measurements of a loaded model.",
           scenarios=scenarios)
    (RESULTS/"bench_budget.json").write_text(json.dumps(d,indent=2),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summarize-only",action="store_true")
    args=p.parse_args()
    if not args.summarize_only:
        subprocess.run([sys.executable,str(ROOT/"bench.py")],check=True)
        subprocess.run([sys.executable,str(ROOT/"bench.py"),"--backend","gpu","--sizes",
                        "100000","150000","200000","300000","--out",str(RESULTS/"bench_scale.json")],
                       check=True)
    budget()


if __name__=="__main__":
    main()
