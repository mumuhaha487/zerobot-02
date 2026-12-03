"""Read-only model snapshot; isolate caches and outputs inside round3."""

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("R3_RESULTS_DIR", str(ROOT / "results"))).resolve()
if not RESULTS.is_relative_to(ROOT) or RESULTS == ROOT:
    raise ValueError("R3_RESULTS_DIR must be a subdirectory of round3")
RESULTS.mkdir(parents=True, exist_ok=True)
MODEL = ROOT.parent / "model_cache" / "SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
WEIGHT_SHA256 = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
sys.dont_write_bytecode = True
for key in ("HF_HOME","HF_HUB_CACHE","HF_MODULES_CACHE","TORCH_HOME","XDG_CACHE_HOME",
            "TRITON_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR","CUDA_CACHE_PATH","MPLCONFIGDIR"):
    os.environ[key] = str(ROOT / ".runtime" / key.lower())
for key in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_HUB_DISABLE_TELEMETRY"):
    os.environ[key] = "1"
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if sha256(MODEL / "model.safetensors") != WEIGHT_SHA256:
        raise ValueError("pinned Round 2B model hash mismatch")
    lm = AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=False,
                                               dtype=torch.float32,attn_implementation="sdpa").cpu().eval()
    lm.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=False,use_fast=True)
    return lm,tok


def fixed_query(model):
    import torch
    q = torch.randn(model.config.hidden_size,generator=torch.Generator().manual_seed(271828))
    return q / q.square().mean().sqrt() * model.config.initializer_range


def save_json(name,value):
    (RESULTS / name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
