"""Fresh two-pass reproduction on the local RTX 3070, starting from pinned artifacts."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import importlib.util
import shutil
import subprocess
import sys

os.environ.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1")
sys.dont_write_bytecode = True
from hw_meter import Board, write_json
from solo import run_alloc, run_solo

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "r4_shared"


def call(script, *args):
    subprocess.run([sys.executable, "-B", str(script), *map(str, args)], check=True)


def inventory(out):
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,uuid,pci.bus_id,"
                    "memory.total,memory.used,memory.free,temperature.gpu,clocks.sm,power.draw",
                    "--format=csv"], text=True).strip()
    b = Board()
    sample = b.read()
    b.close()
    files = [*HERE.glob("*.py"), *SHARED.glob("*.py"), *SHARED.glob("*.cpp"), *SHARED.glob("*.dll")]
    write_json(out/"environment.json", dict(date=dt.datetime.now().astimezone().isoformat(),
               python=sys.version, os=platform.platform(), smi=smi, nvml=sample,
               path_tools={k:shutil.which(k) for k in ("llama-cli","llama-server","ollama","nvcc","nvidia-smi")},
               python_llama_cpp=bool(importlib.util.find_spec("llama_cpp")),
               cuda_path=os.environ.get("CUDA_PATH"),
               files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))


def verify_models():
    if not (SHARED/"manifest.json").exists():
        call(SHARED/"prepare_artifacts.py")
    manifest = json.loads((SHARED/"manifest.json").read_text(encoding="utf-8"))
    for m in manifest["models"].values():
        with (SHARED/m["path"]).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != m["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {m['path']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--phase", choices=("all","verify","alloc","solo","coexist","cached","analyze"), default="all")
    p.add_argument("--pass-name", choices=("primary","replay","both"), default="both")
    p.add_argument("--reps", type=int, default=16)
    p.add_argument("--resume-coexist", action="store_true")
    p.add_argument("--resume-blocks", action="store_true", help="reuse completed blocks in an explicit output directory")
    args = p.parse_args()
    out = (args.out or HERE/"results"/dt.datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print("Result directory:", out, flush=True)
    phase = args.phase
    if phase in ("verify","all"):
        verify_models()
        call(HERE/"tensor_audit.py","--output",out/"tensor_audit.json")
    for name in (["primary","replay"] if args.pass_name=="both" else [args.pass_name]):
        dest = out / name
        dest.mkdir(parents=True, exist_ok=True)
        if not (dest/"environment.json").exists() and phase != "analyze":
            inventory(dest)
        if phase in ("verify","all"):
            call(SHARED/"verify_bridge.py","--output", dest/"bridge.json","--log-dir",dest/"bridge_logs")
            call(HERE/"runtime_smoke.py","--out",dest/"runtime_smoke")
        if phase in ("alloc","all"):
            run_alloc(dest,args.resume_blocks)
        if phase in ("solo","all"):
            run_solo(dest, name=="replay", args.reps,args.resume_blocks)
        if phase in ("coexist","all"):
            call(HERE/"coexist.py", "--out", dest, "--order","reverse" if name=="replay" else "forward",
                 *(["--resume"] if args.resume_coexist else []))
    if phase in ("coexist","all") and args.pass_name=="both":
        call(HERE/"coexist.py","--out",out/"crossover","--order","crossover",
             *(["--resume"] if args.resume_coexist else []))
    if phase in ("cached","all") and args.pass_name=="both":
        call(HERE/"cache_window.py","--out",out)
    if phase in ("analyze","all"):
        call(HERE/"analyze_r4a.py","--out",out)


if __name__ == "__main__":
    main()
