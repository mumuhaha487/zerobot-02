"""Inspect runtime and common model caches without downloading or loading weights."""
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def call(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, errors='replace', timeout=30)
        return (p.stdout or p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)


def main():
    packages = {}
    for k in ('numpy', 'scipy', 'numba', 'torch', 'transformers', 'cupy', 'pillow', 'matplotlib', 'huggingface-hub'):
        try:
            packages[k] = md.version(k)
        except md.PackageNotFoundError:
            packages[k] = None
    h = Path.home(); hf = Path(os.getenv('HF_HOME') or h/'.cache/huggingface')
    roots = {Path(os.getenv('HF_HUB_CACHE') or hf/'hub'), Path(os.getenv('OLLAMA_MODELS') or h/'.ollama/models'),
             h/'.lmstudio/models', h/'.cache/lm-studio/models', h/'.cache/modelscope/hub', Path(__file__).resolve().parent/'models'}
    for k in ('TRANSFORMERS_CACHE', 'HUGGINGFACE_HUB_CACHE'):
        if os.getenv(k):
            roots.add(Path(os.environ[k]))
    caches = []
    for path in sorted(roots):
        info = dict(path=str(path), exists=path.is_dir(), model_dirs=[], candidate_files=[])
        if path.is_dir():
            info['model_dirs'] = [p.name for p in sorted(path.glob('models--*')) if p.is_dir()]
            for f in path.rglob('*'):
                if f.is_file() and (f.suffix.lower() in ('.gguf','.safetensors','.bin','.pt','.pth','.onnx') or f.stat().st_size > 10_000_000):
                    info['candidate_files'].append([str(f.relative_to(path)), f.stat().st_size])
        caches.append(info)
    try:
        import torch
        torch_device = (torch.cuda.is_available(), torch.version.cuda)
    except ImportError:
        torch_device = (False, None)
    data = dict(python=sys.version, executable=sys.executable, os=platform.platform(), cpu=platform.processor(),
                cpu_name=call(['powershell','-NoProfile','-Command','(Get-CimInstance Win32_Processor).Name']) if os.name=='nt' else platform.processor(),
                packages=packages, cuda_available=torch_device[0], torch_cuda_version=torch_device[1],
                gpu=call(['nvidia-smi','--query-gpu=name,memory.total,memory.used,memory.free,driver_version','--format=csv']),
                gcc=shutil.which('gcc'), compiler=call(['gcc','--version']).splitlines()[0], caches=caches)
    dest = Path(__file__).resolve().parent/'results'; dest.mkdir(exist_ok=True)
    (dest/'environment.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(data['python'], data['gpu'], sep='\n')


if __name__ == '__main__':
    main()
