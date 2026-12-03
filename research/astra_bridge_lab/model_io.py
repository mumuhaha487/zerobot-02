"""Pinned local SmolLM2 loader for the CPU bridge experiments."""

import hashlib
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "model_cache" / "SmolLM2-135M"
RUNTIME = ROOT / "model_cache" / "_runtime"
REPO = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
QUERY_SEED = 271828
FILES = {
    # Small Hub files use Git's SHA-1 of the blob header plus contents.
    "model.safetensors": (269060552, "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"),
    "config.json": (704, "ccf3dac2f33905d152adbdf3886b5e38a4eb7579"),
    "generation_config.json": (111, "0fce861c328ff24830f3037d91ce773254447bf7"),
    "merges.txt": (466391, "69503b13f727ba3812b6803e97442a6de05ef5eb"),
    "special_tokens_map.json": (831, "f6652f246cb895ca1edfb16d10b57917b266e335"),
    "tokenizer.json": (2104556, "f922b1797f0c88e71addc8393787831f2477a4bd"),
    "tokenizer_config.json": (3658, "d45192775d58298087a1fedf5967fe5b63b091ab"),
    "vocab.json": (800662, "0ad5ecc2035b7031b88afb544ee95e2d49baa484"),
}


def configure_environment():
    for name, subdir in {
        "HF_HOME": "hf", "HUGGINGFACE_HUB_CACHE": "hf/hub",
        "HF_HUB_CACHE": "hf/hub", "HF_MODULES_CACHE": "hf/modules",
        "TORCH_HOME": "torch", "XDG_CACHE_HOME": "xdg", "TRITON_CACHE_DIR": "triton",
        "TORCHINDUCTOR_CACHE_DIR": "inductor", "MPLCONFIGDIR": "matplotlib",
    }.items():
        os.environ[name] = str(RUNTIME / subdir)
    for name in ["HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "TRANSFORMERS_OFFLINE"]:
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[name] = "4"
    sys.dont_write_bytecode = True


configure_environment()


def checked(path, name):
    size, expected = FILES[name]
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def ensure_cache():
    import requests

    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (size, _) in FILES.items():
        target = CACHE / name
        if checked(target, name):
            continue
        part = target.with_suffix(target.suffix + ".part")
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        for attempt in range(4):
            try:
                # A fresh signed CDN URL avoids stale expiring Hub redirects.
                resp = requests.get(url, params={"download": "true", "t": time.time_ns()},
                                    stream=True, timeout=(15, 90))
                with resp:
                    resp.raise_for_status()
                    with part.open("wb") as out:
                        for chunk in resp.iter_content(1024 * 1024):
                            out.write(chunk)
                if not checked(part, name):
                    raise OSError(f"{name}: source hash or size differs from pinned revision")
                part.replace(target)
                print(f"verified {name}: {size} bytes", flush=True)
                break
            except (requests.RequestException, OSError) as error:
                if attempt == 3:
                    raise
                print(f"retrying {name}: {error}", flush=True)
                time.sleep(2 ** attempt)
    return CACHE


def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # Another CPU workload already initialized the process-wide pool.
    ensure_cache()
    model = AutoModelForCausalLM.from_pretrained(
        str(CACHE), local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="sdpa",
    ).cpu().eval()
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(str(CACHE), local_files_only=True,
                                               trust_remote_code=False, use_fast=True)
    return model, tokenizer


def fixed_query(model):
    """A deterministic vector with vocabulary-like RMS; never a token lookup."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(QUERY_SEED)
    q = torch.randn(model.config.hidden_size, generator=g)
    return (q / q.square().mean().sqrt() * model.config.initializer_range).detach()


def backbone_checksum(model):
    """SHA-256 of names, tensor shapes and all unique parameter bytes in module order."""
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        t = param.detach().cpu().contiguous()
        h.update(f"{name}|{tuple(t.shape)}|{t.dtype}\n".encode())
        h.update(memoryview(t.numpy()).cast("B"))
    return h.hexdigest()


if __name__ == "__main__":
    print(ensure_cache())
