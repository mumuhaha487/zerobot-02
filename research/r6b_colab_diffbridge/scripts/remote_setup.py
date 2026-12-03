"""Run once with colab exec -s round6b-run; only public weights are used."""
import json
import os
import subprocess
import sys
from pathlib import Path

work = Path("/content/r6b")
work.mkdir(exist_ok=True)
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_XET="1", TOKENIZERS_PARALLELISM="false")


def setup():
    import importlib.metadata as md
    import torch
    assert torch.cuda.is_available(), "No CUDA device"
    gpu = torch.cuda.get_device_properties(0)
    assert any(k in gpu.name for k in ("T4", "L4")), gpu.name
    print("GPU", gpu.name, gpu.total_memory, flush=True)
    if md.version("transformers") != "4.57.6":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"], check=True)
    from huggingface_hub import snapshot_download
    repo = "Qwen/Qwen3-1.7B"
    revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    location = snapshot_download(repo, revision=revision, token=False,
                                 allow_patterns=["*.json", "*.safetensors", "*.txt"], max_workers=3)
    versions = {p: md.version(p) for p in ("torch", "transformers", "huggingface_hub", "numpy", "tokenizers","safetensors")}
    info = dict(repo=repo, revision=revision, location=location, gpu=gpu.name, vram=gpu.total_memory,
                versions=versions, cuda=torch.version.cuda, python=sys.version)
    (work / "environment.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)


setup()
