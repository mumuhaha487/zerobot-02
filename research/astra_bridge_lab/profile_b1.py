"""Equivalence, memory and latency of the pinned five-slot CPU bridge."""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import sys
import time

import model_io as io


def rss():
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in (
                    "peak", "current", "peak_paged", "paged", "peak_nonpaged",
                    "nonpaged", "pagefile", "peak_pagefile",
                )
            ]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = wintypes.HANDLE
        read = ctypes.windll.psapi.GetProcessMemoryInfo
        read.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not read(process(), ctypes.byref(c), c.cb):
            raise ctypes.WinError()
        return {"current": c.current, "peak": c.peak}
    import resource
    from pathlib import Path
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return {"current": pages * os.sysconf("SC_PAGE_SIZE"),
            "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def summarize(v):
    import numpy as np
    return {k: float(np.percentile(v, p)) for k, p in [("p50", 50), ("p95", 95), ("p99", 99)]}


def training_probe(model, q):
    import torch
    import torch.nn.functional as F

    output = []
    for n in (1, 8, 16, 32):
        g = torch.Generator().manual_seed(140 + n)
        values = torch.randn(n, 4, q.numel(), generator=g) * model.config.initializer_range
        target = torch.randint(0, model.config.vocab_size, (n,), generator=g)
        records = []
        for _ in range(4):
            x = values.detach().requires_grad_(True)
            tick = time.perf_counter_ns()
            slots = torch.cat((x, q.expand(n, 1, -1)), dim=1)
            y = model(inputs_embeds=slots, use_cache=False, logits_to_keep=1).logits
            loss = F.cross_entropy(y[:, -1], target)
            middle = time.perf_counter_ns()
            loss.backward()
            end = time.perf_counter_ns()
            assert torch.isfinite(x.grad).all() and x.grad.norm().item() > 0
            records.append(((middle - tick) * 1e-6, (end - middle) * 1e-6))
        records = records[1:]
        row = {"batch": n, "forward_ms": [v[0] for v in records],
               "backward_ms": [v[1] for v in records],
               "step_ms": summarize([a + b for a, b in records]),
               "samples_per_second_p50": n * 1000 / summarize([a + b for a, b in records])["p50"],
               "input_grad_norm_last": x.grad.norm().item()}
        print("training probe", json.dumps(row), flush=True)
        output.append(row)
    assert all(p.grad is None for p in model.parameters())
    return output


def equivalence(model, tokenizer):
    import torch

    texts = ["The planet rotates around its axis each day.",
             "Ordinary people visit the market before noon."]
    ids = torch.tensor([tokenizer(t, add_special_tokens=False).input_ids[:5] for t in texts])
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        a = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        b = model(inputs_embeds=model.get_input_embeddings()(ids), attention_mask=mask,
                  use_cache=False).logits
        d = (a - b).abs()
        maximum = d.max().item()
    assert maximum <= 1e-5
    return {"ids": ids.tolist(), "logit_shape": list(a.shape), "compared_logits": d.numel(),
            "max_absolute_error": maximum, "mean_absolute_error": d.mean().item(),
            "bitwise_equal": torch.equal(a, b), "atol": 1e-5, "pass": True,
            "scope": "real-token interface audit only; these IDs never enter the body runs"}


def latency(model, q, count):
    import torch

    slots = torch.randn(1, 4, q.numel(), generator=torch.Generator().manual_seed(99117))
    slots = torch.cat((slots * model.config.initializer_range, q.view(1, 1, -1)), dim=1)
    prefill, decode = [], []
    with torch.inference_mode():
        for i in range(count + 6):
            start = time.perf_counter_ns()
            out = model(inputs_embeds=slots, use_cache=True, logits_to_keep=1)
            token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            middle = time.perf_counter_ns()
            step = model(input_ids=token, past_key_values=out.past_key_values,
                         use_cache=True, logits_to_keep=1)
            step.logits[:, -1].argmax(dim=-1, keepdim=True)
            end = time.perf_counter_ns()
            if i >= 6:
                prefill.append((middle - start) * 1e-6)
                decode.append((end - middle) * 1e-6)
            del out, step, token
    return {"unit": "ms", "clock": "perf_counter_ns", "batch": 1, "slots": 5,
            "timed_pairs": count, "discarded_warmup_pairs": 6, "quantile_method": "linear",
            "measurement": "FP32 CPU synchronous forward plus greedy argmax; fresh KV at prefill; next step reuses 5-slot KV",
            "ttft_ms": summarize(prefill), "tpot_ms": summarize(decode),
            "ttft_raw_ms": prefill, "tpot_raw_ms": decode}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    rss_start = rss()
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer  # baseline includes these imports
    del AutoModelForCausalLM, AutoTokenizer
    before = rss()
    t = time.perf_counter()
    model, tokenizer = io.load_model()
    after = rss()
    load_s = time.perf_counter() - t
    digest = io.backbone_checksum(model)
    q = io.fixed_query(model)
    print(f"loaded, frozen: {digest}", flush=True)
    train = training_probe(model, q)
    eq = equivalence(model, tokenizer)
    perf = latency(model, q, args.samples)
    digest_end = io.backbone_checksum(model)
    params = list(model.parameters())
    assert digest == digest_end and not model.training
    assert all(not p.requires_grad and p.dtype == torch.float32 and p.device.type == "cpu" for p in params)
    result = {
        "model": io.REPO, "revision": io.REVISION,
        "snapshot_files": {k: {"bytes": v[0], "lfs_sha256" if len(v[1]) == 64 else "git_blob_sha1": v[1]}
                           for k, v in io.FILES.items()},
        "model_config": model.config.to_dict(), "software": {"torch": torch.__version__,
        "transformers": transformers.__version__, "python": sys.version, "platform": platform.platform()},
        "num_threads": torch.get_num_threads(), "num_interop_threads": torch.get_num_interop_threads(),
        "dtype": "float32", "device": "cpu", "attention": model.config._attn_implementation,
        "model_eval": not model.training, "frozen_parameters": sum(p.numel() for p in params if not p.requires_grad),
        "trainable_lm_parameters": sum(p.numel() for p in params if p.requires_grad),
        "unique_parameter_bytes": sum(p.numel() * p.element_size() for p in params),
        "fingerprint_before_probe": digest, "fingerprint_after_probe": digest_end,
        "query": {"seed": io.QUERY_SEED, "shape": list(q.shape), "rms": q.square().mean().sqrt().item(),
                  "sha256_f32le": hashlib.sha256(q.numpy().tobytes()).hexdigest()},
        "load": {"seconds_including_cache_validation": load_s, "unit": "bytes",
                 "rss_at_script_start": rss_start, "rss_before_load_after_imports": before,
                 "rss_after_model_and_tokenizer": after, "rss_load_delta": after["current"] - before["current"],
                 "rss_after_probes": rss()},
        "training_probe": train, "training_probe_protocol": "five-slot prefill, 4 trainable inputs / fixed q, last-vocab cross entropy; one warm-up then three timings per batch, no optimizer",
        "equivalence": eq, "latency": perf,
    }
    folder = io.ROOT / "results"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "b1.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("equivalence", eq, "ttft", perf["ttft_ms"], "tpot", perf["tpot_ms"], flush=True)


if __name__ == "__main__":
    main()
