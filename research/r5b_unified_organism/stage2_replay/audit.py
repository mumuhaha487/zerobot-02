"""Compare saved Stage 2 cold scores and fixed-input logits across fresh processes."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL))
from worker import HERE, PROBES, SHARED, json_bytes, save
from experiment import C, TWO, corpus, render
from lock_protocol import verify_lock
from run_stage2_gpu import ARMS, MODELS, Interface, digest, read_interfaces


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def log_evidence(path, entry):
    raw = path.read_bytes()
    txt = raw.decode("utf-8", errors="replace")
    def extract(pattern, cast=str):
        matches = re.findall(pattern, txt, re.MULTILINE)
        return cast(matches[-1]) if matches else None
    device = extract(r"using device (CUDA\d+ \([^\r\n]+?\))")
    file = extract(r"llama_model_loader: loaded meta data [^\r\n]*? tensors from (.*?) \(version GGUF")
    layers = extract(r"offloaded (\d+/\d+) layers to GPU")
    size = {kind: extract(rf"\bCUDA0\s+{kind} buffer size\s*=\s*([\d.]+) MiB", float)
            for kind in ("model", "KV", "compute")}
    ctx = {key: extract(rf"^llama_context:\s+{key}\s*=\s*(\d+)", int)
           for key in ("n_ctx", "n_batch", "n_ubatch")}
    f16 = bool(re.search(r"K \(f16\):[^\r\n]+V \(f16\):", txt))
    total = entry["layers"] + 1
    full = (device is not None and device.startswith("CUDA0 ") and file is not None and
            Path(file).resolve() == (SHARED / entry["path"]).resolve() and
            layers == f"{total}/{total}" and all(x is not None and x > 0 for x in size.values()) and
            ctx == {"n_ctx": 768, "n_batch": 512, "n_ubatch": 128} and f16)
    return {"path": str(path), "sha256": sha256(raw).hexdigest(), "device": device,
            "model_path": file, "layers_offloaded": layers, "cuda_mib": size,
            "context": ctx, "f16_kv": f16, "cuda_full_offload_and_config": full}


def model_inputs(run, main, model, blocks):
    batch, expected, src = [], {}, {}
    cold_visit = C["holdout_visits"]["u2_cold"]
    train = {x["text"] for x in corpus.records() if x["split"] == "train"}
    clock_a = 2*C["u1_train_nodes"] + 10*C["u2_train_pairs"]
    for arm in ARMS:
        folder = run / model / arm
        result = read(folder / "arm_result.json")
        require(result.pop("execution") == main["execution"] and result["arm"] == arm and
                read(folder / "blocks.json") == result, f"inconsistent arm artifacts: {model}/{arm}")
        src[arm] = {name: digest(folder / name) for name in ("arm_result.json", "blocks.json")}
        require([r["block"] for r in result["blocks"]] == list(range(blocks)), f"bad block IDs: {arm}")
        for row in result["blocks"]:
            b = row["block"]
            observations = [render("holdout", "social", i, b, cold_visit) for i in TWO]
            require(not train.intersection(observations), "wake observations present in training corpus")
            require(set(row["cold_checkpoints"]) == {"A", "B"}, "missing A/B checkpoint")
            require(row["cold_elapsed_sim_hours"] == C["cold_elapsed_sim_hours"] == 24,
                    "expected 24-hour simulated cold gap")
            for phase, labels, clock, seed in (
                ("A", ("cold_a_heed_rebuke", "cold_a_reject_praise"), clock_a, 16300+b),
                ("B", ("cold_b_reject_rebuke", "cold_b_heed_praise"),
                 clock_a + 10*C["u2_reversal_pairs"], 27300+b),
            ):
                ck = row["cold_checkpoints"][phase]
                require(set(ck) == {"packet", "sleep_s", "wake_s", "wake_rng_seed"} and
                        ck["sleep_s"] == clock and ck["wake_s"] == clock + 24*3600 and
                        ck["wake_rng_seed"] == seed, f"invalid {arm}/{b}/{phase} clock or seed")
                packet = ck["packet"]
                require(set(packet) == {"slow", "T", "R"} and
                        all(isinstance(v, list) for v in packet.values()) and
                        (arm != "stateless" or not any(packet.values())) and
                        (arm != "model_free" or not packet["T"] and not packet["R"]),
                        f"invalid {arm}/{b}/{phase} packet")
                expected[arm, b, phase] = {k: row[k] for k in labels}
                batch.append({"arm": arm, "block": b, "phase": phase, "seed": seed, "sleep_s": clock,
                              "wake_s": ck["wake_s"], "packet": packet, "observations": observations,
                              "mask": list(TWO), "horizon": 2})
    return batch, expected, src


def cold_comparison(rows, expected, batch):
    lookup = {(p["arm"], p["block"], p["phase"]): p for p in batch}
    require(len(rows) == len(expected) == len(lookup), "missing cold readings")
    comparisons, errors = [], []
    observed = set()
    for row in rows:
        key = row["arm"], row["block"], row["phase"]
        item = lookup[key]
        require(key not in observed, "duplicate cold reading")
        observed.add(key)
        require(row["packet_sha256"] == sha256(json_bytes(item["packet"])).hexdigest() and
                [v["text_sha256"] for v in row["values"]] ==
                [sha256(v.encode()).hexdigest() for v in item["observations"]], "wrong cold input")
        h, p = [v["probs"][0] for v in row["values"]]
        # Compare in the stored direction. Inverting a stored 1-p can lose a bit.
        values = (h, 1-p) if row["phase"] == "A" else (1-h, p)
        ref = expected[key]
        measured = dict(zip(ref, values))
        diffs = {k: abs(ref[k] - measured[k]) for k in ref}
        require(all(math.isfinite(n) for n in diffs.values()), "non-finite cold comparison")
        comparisons.append({**row, "expected": ref, "replayed": measured, "abs_diff": diffs})
        errors.extend(diffs.values())
    return {"packets": len(rows), "readings": len(errors), "exact": sum(d == 0 for d in errors),
            "max_abs_diff": max(errors), "rows": comparisons}


def compare_probes(first, second, dirs):
    import numpy as np
    require(len(first) == len(second) == len(PROBES), "missing fixed probes")
    rows = []
    for i, (a, b) in enumerate(zip(first, second)):
        require(a["observation"] == b["observation"] == PROBES[i] and
                a["candidate_token_ids"] == b["candidate_token_ids"], "fixed inputs differ")
        blobs = [(p / f"probe-{i}.f32le").read_bytes() for p in dirs]
        require(all(len(raw) == row["vocab_size"]*4 and sha256(raw).hexdigest() == row["f32le_sha256"]
                    for raw, row in zip(blobs, (a, b))), "invalid full-vocab transfer")
        x, y = [np.frombuffer(blob, dtype="<f4").astype(np.float64) for blob in blobs]
        require(x.shape == y.shape, "different vocabulary sizes in fresh processes")
        diff = np.abs(x-y)
        rows.append({"index": i, "first": a, "second": b,
                     "full_hash_equal": a["f32le_sha256"] == b["f32le_sha256"],
                     "max_abs_diff": float(diff.max()), "argmax_abs_diff_id": int(diff.argmax()),
                     "candidate_max_abs_diff": max(abs(l-r) for l, r in
                                                   zip(a["candidate_logits"], b["candidate_logits"])),
                     "vocab_top_equal": a["vocab_top_id"] == b["vocab_top_id"],
                     "candidate_top_equal": a["candidate_top"] == b["candidate_top"],
                     "perception_equal": a["perception"] == b["perception"],
                     "same_evaluated_tokens": a["forward_token_slices_sha256"] == b["forward_token_slices_sha256"]})
    return {"count": len(rows), "full_hash_matches": sum(r["full_hash_equal"] for r in rows),
            "max_abs_diff": max(r["max_abs_diff"] for r in rows), "rows": rows}


def child(work, evidence, model, role, job, env, smoke):
    folder = work / model / role
    folder.mkdir(parents=True)
    log_dir = evidence / model / role
    if not smoke:
        log_dir.mkdir(parents=True)
    save(folder / "job.json", {**job, "kind": "cold" if role == "cold" else "fixed",
                               "model": model, "log_dir": str(log_dir)})
    subprocess.run([sys.executable, "-I", "-B", str(LOCAL / "worker.py"), str(folder / "job.json"),
                    "--smoke" if smoke else "--authorize-gpu"], check=True, env=env)
    return read(folder / "result.json"), folder


def execute(args, out, report):
    run = args.run.resolve()
    main = read(run / "run.json")
    smoke = args.smoke
    execution, blocks = ("stage2_cpu_smoke", 1) if smoke else ("stage2_gpu", 24)
    require(main["execution"] == execution and main["status"] == "complete" and
            main["blocks_per_arm"] == blocks, "a completed run of the selected backend is required")
    require(sorted((x["model"], x["arm"]) for x in main["completed"]) ==
            sorted((m, a) for m in MODELS for a in ARMS) and
            all(x["queries"] > 0 for x in main["completed"]), "incomplete main-run cells")
    require(main["lock"] == verify_lock(), "main run lock mismatch")
    if main["interface_evidence"]["selection"] == "preregistered-default" and not args.profile_5a:
        interfaces, source = {m: Interface() for m in MODELS}, {"selection": "preregistered-default"}
    else:
        interfaces, source = read_interfaces(args.profile_5a)
    require(main["interfaces"] == {m: asdict(v) for m, v in interfaces.items()} and
            main["interface_evidence"] == source, "select the exact --profile-5a used in the main run")
    require(not {r["text"] for r in corpus.records()}.intersection(PROBES), "fixed probe appears in corpus")
    env = os.environ.copy()
    if smoke:
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif args.cuda_device is not None:
        require(re.fullmatch(r"\d+", args.cuda_device) is not None, "expected a single CUDA device index")
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_device
    elif env.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        raise ValueError("CUDA hidden by parent environment; explicitly select --cuda-device 0")
    manifest = read(SHARED / "manifest.json")
    report.update({"source": str(run), "run_json_sha256": digest(run / "run.json"),
                   "source_backend": execution, "lock": main["lock"], "models": {},
                   "interface_evidence": source, "profile_path": str(args.profile_5a.resolve()) if args.profile_5a else None,
                   "interfaces": main["interfaces"], "controller_pid": os.getpid(),
                   "inherited_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "worker_cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
                   "cold_protocol": {"simulated_hours": 24, "split": "holdout", "visit": C["holdout_visits"]["u2_cold"],
                                     "mask": list(TWO), "horizon": 2, "explore": False},
                   "implementation_sha256": {f: digest(LOCAL / f) for f in ("audit.py", "worker.py")}})
    if not smoke:
        report["runtime_manifest"] = manifest["runtime"]
        report["runtime_dll_sha256"] = {name: digest(SHARED / "llama_cuda" / name) for name in
                                        ("ggml-cuda.dll", "llama.dll", "ggml-base.dll", "ggml.dll")}
        if shutil.which("nvidia-smi"):
            result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total,memory.free",
                                     "--format=csv"], capture_output=True, text=True, timeout=20)
            report["nvidia_smi_before_workers"] = {"returncode": result.returncode, "stdout": result.stdout.strip()}
    good = True
    # Remove packet transfers, raw arrays and CUDA JIT cache once the comparison is recorded.
    with tempfile.TemporaryDirectory(prefix="work-", dir=out) as tmp:
        work = Path(tmp)
        if not smoke:
            cache = work / "cuda-cache"
            cache.mkdir()
            env["CUDA_CACHE_PATH"] = str(cache)
        for model in MODELS:
            batch, expected, src = model_inputs(run, main, model, blocks)
            info = report["models"][model] = {"source_sha256": src, "workers": {}, "backend_logs": {}}
            entry = manifest["models"][model]
            if not smoke:
                info["weights_manifest"] = entry
                info["backend_logs"]["main_last_load"] = log_evidence(run / f"{model}-backend.log", entry)
            job = {"model_info": main["models"][model], "interface": main["interfaces"][model]}
            raw = {}
            for role in ("cold", "fixed-first", "fixed-second"):
                data, folder = child(work, out, model, role, {**job, **({"packets": batch} if role == "cold" else {})},
                                     env, smoke)
                info["workers"][role] = data["environment"]
                if not smoke:
                    info["backend_logs"][role] = log_evidence(out / model / role / f"{model}-backend.log", entry)
                if role == "cold":
                    info["cold"] = cold_comparison(data["records"], expected, batch)
                else:
                    raw[role] = data["records"], folder
            info["fixed"] = compare_probes(raw["fixed-first"][0], raw["fixed-second"][0],
                                          [raw["fixed-first"][1], raw["fixed-second"][1]])
            metrics, probes = info["cold"], info["fixed"]
            good = (good and metrics["exact"] == metrics["readings"] and
                    probes["full_hash_matches"] == probes["count"] and
                    all(r["same_evaluated_tokens"] and r["perception_equal"] for r in probes["rows"]) and
                    all(log["cuda_full_offload_and_config"] for log in info["backend_logs"].values()))
            print(f'{model}: cold {metrics["exact"]}/{metrics["readings"]}; '
                  f'full-vocab hashes {probes["full_hash_matches"]}/{probes["count"]}', flush=True)
            save(out / "report.json", report)
    require(main["lock"] == verify_lock() and digest(run / "run.json") == report["run_json_sha256"],
            "main run or protocol changed during replay")
    for model in MODELS:
        for arm, files in report["models"][model]["source_sha256"].items():
            require(all(digest(run / model / arm / name) == checksum for name, checksum in files.items()),
                    "source packets changed during replay")
    return good


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="new output directory below stage2_replay")
    parser.add_argument("--profile-5a", type=Path)
    parser.add_argument("--cuda-device", help="set CUDA_VISIBLE_DEVICES in authorized children only")
    permit = parser.add_mutually_exclusive_group(required=True)
    permit.add_argument("--authorize-gpu", action="store_true")
    permit.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        if args.cuda_device is not None:
            parser.error("--cuda-device requires --authorize-gpu")
        from cpu_guard import limit_cpu
        limit_cpu()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (args.out or LOCAL / "runs" / stamp).resolve()
    require(out.is_relative_to(LOCAL) and out != LOCAL, "--out must be inside stage2_replay")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Replay: {out}", flush=True)
    report = {"schema": 1, "status": "running", "began_utc": datetime.now(timezone.utc).isoformat()}
    try:
        ok = execute(args, out, report)
        report["status"] = "exact" if ok else "differences"
        return 0 if ok else 1
    except BaseException as e:
        report.update(status="failed", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        report["ended_utc"] = datetime.now(timezone.utc).isoformat()
        save(out / "report.json", report)


if __name__ == "__main__":
    raise SystemExit(main())
