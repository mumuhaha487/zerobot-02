"""World-grouped training, model lock, and label-blind prediction for R6B."""
import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F


ARMS = ("m1", "m2", "fixed", "none", "text")
SEEDS = (101, 202, 303)
TASKS = {"T1": (1, 128, 192), "T3": (4, 256, 384)}
FOLD_SEED = 440731


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2),
                   encoding="utf-8")
    os.replace(tmp, path)


def write_pt(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_id(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_backbone(model, revision=None, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but no GPU is available")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    backbone = AutoModelForCausalLM.from_pretrained(
        model, revision=revision,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    backbone.requires_grad_(False).eval()
    backbone.config.use_cache = False
    return backbone, tokenizer


def body_text(task, body):
    if task == "T1":
        if body[0] not in (0.0, 1.0):
            raise ValueError("T1 body must be binary")
        return ("Charge: empty.\n", "Charge: full.\n")[int(body[0])]
    vals = tuple(round(v * 100) for v in body)
    if any(abs(v - q / 100) > 1e-7 for v, q in zip(body, vals)):
        raise ValueError("T3 input is not an exact integer percentage")
    return "Energy %d; fatigue %d; trust %d; alarm %d (percent).\n" % vals


def load_rows(directory, task, split):
    dim, ntrain, neval = TASKS[task]
    path = directory / f"{task}_{split}.jsonl"
    fields = {"id", "block", "text", "body"}
    if split == "train":
        fields.add("label")
    elif split != "public":
        raise ValueError(split)
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if set(row) != fields:
                raise ValueError(f"Unexpected fields in {path.name}: {set(row) ^ fields}")
            if any(not isinstance(row[k], str) or not row[k] for k in ("id", "text", "block")):
                raise ValueError("Missing identity, world, or text")
            raw = row["body"]
            if not isinstance(raw, list) or (len(raw) != dim and
                    not (task == "T1" and len(raw) == 4 and all(v == 0 for v in raw[1:]))):
                raise ValueError("Invalid body shape")
            if not all(type(v) in (int, float) and 0 <= v <= 1 for v in raw):
                raise ValueError("Invalid body coordinate")
            row["body"] = list(map(float, raw[:dim]))
            if split == "train" and (type(row["label"]) != int or row["label"] not in (0, 1)):
                raise ValueError("Invalid action label")
            rows.append(row)
    n = ntrain if split == "train" else neval
    worlds = 16 if split == "train" else 24
    blocks = [r["block"] for r in rows]
    if (len(rows) != n or len({r["id"] for r in rows}) != n or len(set(blocks)) != worlds
            or any(blocks.count(b) != n // worlds for b in set(blocks))):
        raise ValueError(f"Unexpected panel dimensions in {path}")
    return rows


def fold_indices(rows):
    worlds = sorted({r["block"] for r in rows})
    random.Random(FOLD_SEED).shuffle(worlds)
    folds = []
    for valid in (set(worlds[::2]), set(worlds[1::2])):
        train = [i for i, r in enumerate(rows) if r["block"] not in valid]
        val = [i for i, r in enumerate(rows) if r["block"] in valid]
        folds.append((train, val, sorted(valid)))
    return folds


class Panel:
    def __init__(self, rows, task, tokenizer, device):
        self.rows, self.device = rows, device
        self.pad = tokenizer.pad_token_id
        if self.pad is None:
            self.pad = tokenizer.eos_token_id
        self.b = torch.tensor([r["body"] for r in rows], dtype=torch.float32)
        self.y = (torch.tensor([r["label"] for r in rows], dtype=torch.long)
                  if "label" in rows[0] else None)
        self.ids = {}
        for view in ("none", "text"):
            s = [(body_text(task, r["body"]) if view == "text" else "") + r["text"]
                 for r in rows]
            self.ids[view] = tokenizer(s, add_special_tokens=False,
                                       truncation=False, padding=False)["input_ids"]
            if not all(0 < len(v) < 1024 for v in self.ids[view]):
                raise ValueError("Empty or unexpectedly long locked observation")
        self.hidden = {}

    def batch(self, arm, ix):
        view = "text" if arm == "text" else "none"
        seq = [self.ids[view][i] for i in ix]
        width = max(map(len, seq))
        ids = torch.tensor([s + [self.pad] * (width - len(s)) for s in seq])
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seq])
        return (ids.to(self.device), mask.to(self.device),
                self.b[ix].to(self.device) if arm in ("m1", "m2") else None)

    def forward(self, model, arm, ix):
        if arm in self.hidden:
            return model.classify(self.hidden[arm][ix].to(self.device))
        return model(*self.batch(arm, ix))

    @torch.no_grad()
    def cache(self, model, arm, size):
        model.eval()
        unique = {}
        inverse = []
        keep = []
        for i, row in enumerate(self.ids[arm]):
            key = tuple(row)
            if key not in unique:
                unique[key] = len(keep)
                keep.append(i)
            inverse.append(unique[key])
        values = [model.encode(*self.batch(arm, ix)).detach().float().cpu()
                  for ix in batches(keep, size)]
        self.hidden[arm] = torch.cat(values)[inverse]
        return {"rows": len(inverse), "distinct_prefills": len(keep)}


def batches(indices, size):
    for pos in range(0, len(indices), size):
        yield indices[pos:pos + size]


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def gpu_reset(device):
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def gpu_memory(device):
    if torch.device(device).type != "cuda":
        return {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


@dataclass
class Fit:
    model: object
    optimizer: object
    params: list


def make_fit(backbone, task, arm, seed, cfg):
    from bridge import BridgeModel

    seed_all(seed)
    model = BridgeModel(backbone, arm, TASKS[task][0], dropout=cfg["dropout"],
                        checkpointing=True, seed=seed)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not params or any(not n.startswith(("bridge.", "readout.")) for n, _ in params):
        raise RuntimeError(f"Unexpected trainable parameters: {[n for n, _ in params]}")
    opt = torch.optim.AdamW([p for _, p in params], lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    return Fit(model, opt, params)


def gradient(fit, backbone):
    # A nonzero bridge gradient can only arrive through the frozen decoder.
    norms = {n: float(p.grad.detach().float().norm()) if p.grad is not None else 0.
             for n, p in fit.params}
    if any(p.requires_grad or p.grad is not None for p in backbone.parameters()):
        raise RuntimeError("A backbone parameter became trainable or acquired a gradient")
    if not all(math.isfinite(v) for v in norms.values()):
        raise RuntimeError("Non-finite gradient")
    return norms


def train_epoch(fit, backbone, panel, arm, indices, epoch, seed, batch, audit=False):
    if panel.y is None:
        raise ValueError("Training requires training-world labels")
    order = list(indices)
    subseed = seed * 10000 + epoch
    random.Random(subseed).shuffle(order)
    seed_all(subseed)
    fit.model.train()
    gpu_reset(panel.device)
    sync(panel.device)
    start = time.perf_counter()
    loss_sum, steps, norms = 0., 0, {}
    for ix in batches(order, batch):
        fit.optimizer.zero_grad(set_to_none=True)
        logits = panel.forward(fit.model, arm, ix)
        loss = F.cross_entropy(logits.float(), panel.y[ix].to(panel.device))
        loss.backward()
        if audit and steps < 2:
            for n, val in gradient(fit, backbone).items():
                norms[n] = max(norms.get(n, 0.), val)
        torch.nn.utils.clip_grad_norm_([p for _, p in fit.params], 1.,
                                       error_if_nonfinite=True)
        fit.optimizer.step()
        loss_sum += loss.item() * len(ix)
        steps += 1
    sync(panel.device)
    result = {"epoch": epoch, "steps": steps, "n": len(order),
              "loss": loss_sum / len(order), "seconds": time.perf_counter() - start,
              **gpu_memory(panel.device)}
    if audit:
        def has(prefix):
            return any(n.startswith(prefix) and g > 0 for n, g in norms.items())

        if not has("readout.") or (arm in ("m1", "m2", "fixed") and not has("bridge.")):
            raise RuntimeError(f"Gradient did not reach {arm}: {norms}")
        if arm == "m2" and (not has("bridge.gate.") or
                not all(has(f"bridge.layers.{i}.") for i in fit.model.mid_layers)):
            raise RuntimeError(f"Gradient did not reach every M2 injection and gate: {norms}")
        result["gradient_audit"] = {"max_l2_first_two_batches": norms,
                                    "backbone_grad_tensors": 0,
                                    "backbone_trainable_parameters": 0}
    return result


@torch.no_grad()
def validate(fit, panel, arm, ix, batch):
    fit.model.eval()
    logits = torch.cat([panel.forward(fit.model, arm, v).cpu() for v in batches(ix, batch)])
    loss = F.cross_entropy(logits.float(), panel.y[ix]).item()
    if not math.isfinite(loss):
        raise RuntimeError("Non-finite validation loss")
    return {"n": len(ix), "loss": loss,
            "accuracy": float((logits.argmax(-1) == panel.y[ix]).float().mean())}


def cpu_state(model):
    return {k: v.detach().cpu() for k, v in model.small_state_dict().items()}


def select_epoch(backbone, panel, task, cfg, out):
    path = out / "logs" / f"{task}_selection.json"
    if path.exists():
        j = read_json(path)
        if j["train_id"] != cfg["train_id"]:
            raise RuntimeError("Selection belongs to a different protocol")
        return j["selected_epoch"]
    folds = fold_indices(panel.rows)
    fits = {(arm, k): make_fit(backbone, task, arm, SEEDS[0], cfg)
            for arm in ARMS for k in range(len(folds))}
    history, best, best_epoch = [], math.inf, 0
    for epoch in range(1, cfg["epochs"] + 1):
        entries = []
        for (arm, k), fit in fits.items():
            train, val, _ = folds[k]
            progress = train_epoch(fit, backbone, panel, arm, train, epoch, SEEDS[0], cfg["batch"])
            metrics = validate(fit, panel, arm, val, cfg["batch"])
            entries.append({"arm": arm, "fold": k, "train": progress, "valid": metrics})
        score = statistics.mean(v["valid"]["loss"] for v in entries)
        history.append({"epoch": epoch, "macro_mean_valid_ce": score, "fits": entries})
        print(f"CV {task} epoch={epoch} pooled_valid_ce={score:.5f}", flush=True)
        if score < best - 1e-5:
            best, best_epoch = score, epoch
        if epoch >= 2 and epoch - best_epoch >= cfg["patience"]:
            break
    write_json(path, {"train_id": cfg["train_id"], "task": task, "cv_seed": SEEDS[0],
                      "fold_seed": FOLD_SEED, "validation_worlds": [v[2] for v in folds],
                      "rule": "Minimum macro mean validation CE across five arms and both folds; earliest tie (1e-5).",
                      "selected_epoch": best_epoch, "history": history})
    return best_epoch


def fit_task(backbone, tokenizer, task, cfg, data, out):
    rows = load_rows(data, task, "train")
    panel = Panel(rows, task, tokenizer, cfg["device"])
    cache = {}
    for arm in ("none", "text"):
        probe = make_fit(backbone, task, arm, SEEDS[0], cfg)
        cache[arm] = panel.cache(probe.model, arm, cfg["batch"])
        del probe
    n_epochs = select_epoch(backbone, panel, task, cfg, out)
    for seed in SEEDS:
        for arm in ARMS:
            tag = f"{task}_{arm}_{seed}"
            path = out / "weights" / (tag + ".pt")
            log = out / "logs" / (tag + ".json")
            if path.exists() and log.exists():
                old = read_json(log)
                if old["train_id"] != cfg["train_id"] or sha(path) != old["weights_sha256"]:
                    raise RuntimeError(f"Cannot resume mismatched fit {tag}")
                continue
            fit = make_fit(backbone, task, arm, seed, cfg)
            history = [train_epoch(fit, backbone, panel, arm, list(range(len(rows))), ep,
                                   seed, cfg["batch"], audit=(ep == 1))
                       for ep in range(1, n_epochs + 1)]
            blob = {"model": cfg["model"], "revision": cfg["revision"],
                    "dropout": cfg["dropout"], "body_dim": TASKS[task][0], "task": task,
                    "arm": arm, "seed": seed, "train_id": cfg["train_id"],
                    "state": cpu_state(fit.model)}
            write_pt(path, blob)
            write_json(log, {"train_id": cfg["train_id"], "task": task, "arm": arm,
                             "seed": seed, "epochs": n_epochs, "cache": cache.get(arm),
                             "trainable_parameters": sum(p.numel() for _, p in fit.params),
                             "history": history, "worlds": sorted({r["block"] for r in rows}),
                             "mid_layers": list(fit.model.mid_layers),
                             "prefix_slots": fit.model.prefix_slots, "weights_sha256": sha(path)})
            print(f"LOCKED {tag} epochs={n_epochs} last_loss={history[-1]['loss']:.5f}", flush=True)
            del fit


def tags():
    for task in TASKS:
        for seed in SEEDS:
            for arm in ARMS:
                yield task, arm, seed, f"{task}_{arm}_{seed}"


def training(backbone, tokenizer, args, revision):
    import transformers

    out, data = args.out, args.data
    src = Path(__file__).resolve()
    cfg = {"model": args.model, "revision": revision, "device": args.device,
           "epochs": args.epochs, "patience": args.patience, "batch": args.batch,
           "dropout": args.dropout, "weight_decay": args.weight_decay, "lr": args.lr,
           "seeds": list(SEEDS), "arms": list(ARMS), "folds": 2, "fold_seed": FOLD_SEED,
           "inputs": "raw observation; no chat/system template; no added special tokens",
           "torch": str(torch.__version__), "transformers": transformers.__version__,
           "gpu": (torch.cuda.get_device_name(torch.device(args.device))
                   if torch.device(args.device).type == "cuda" else None),
           "script_sha256": {p.name: sha(p) for p in (src, src.with_name("bridge.py"))},
           "train_sha256": {t: sha(data / f"{t}_train.jsonl") for t in TASKS}}
    cfg["train_id"] = stable_id(cfg)
    proto = out / "protocol.json"
    if proto.exists() and read_json(proto) != cfg:
        raise RuntimeError("Existing result directory has a different training protocol")
    write_json(proto, cfg)
    if not (out / "model_lock.json").exists():
        for task in TASKS:
            fit_task(backbone, tokenizer, task, cfg, data, out)
        paths = [out / folder / (tag + suf) for _, _, _, tag in tags()
                 for folder, suf in (("weights", ".pt"), ("logs", ".json"))]
        paths += [out / "logs" / f"{t}_selection.json" for t in TASKS]
        paths.append(proto)
        write_json(out / "model_lock.json",
                   {"train_id": cfg["train_id"], "locked_unix_s": time.time(),
                    "sha256": {p.relative_to(out).as_posix(): sha(p) for p in paths}})
    return cfg


def verify_lock(out):
    lock = read_json(out / "model_lock.json")
    cfg = read_json(out / "protocol.json")
    if (cfg["train_id"] != lock["train_id"] or
            any(f"weights/{tag}.pt" not in lock["sha256"] for _, _, _, tag in tags())):
        raise RuntimeError("Incomplete or mismatched model lock")
    for filename, expected in lock["sha256"].items():
        if sha(out / filename) != expected:
            raise RuntimeError(f"Locked artifact changed: {filename}")
    for name, expected in cfg["script_sha256"].items():
        if sha(Path(__file__).resolve().with_name(name)) != expected:
            raise RuntimeError(f"Prediction implementation changed after lock: {name}")
    return cfg


@torch.no_grad()
def measure_latency(model, panel, arm, indices):
    # Batch one, inputs already on device. Time one complete, uncached task decision.
    items = [panel.batch(arm, [i]) for i in indices]
    for inputs in items[:2]:
        model(*inputs)
    sync(panel.device)
    elapsed = []
    gpu_reset(panel.device)
    for inputs in items:
        sync(panel.device)
        start = time.perf_counter()
        model(*inputs)
        sync(panel.device)
        elapsed.append((time.perf_counter() - start) * 1000)
    return {"batch": 1, "warmups": min(2, len(items)), "milliseconds": elapsed,
            "median_ms": statistics.median(elapsed), **gpu_memory(panel.device)}


@torch.no_grad()
def prediction(backbone, tokenizer, args, revision):
    cfg = verify_lock(args.out)
    if args.model != cfg["model"] or revision != cfg["revision"] or args.device != cfg["device"]:
        raise RuntimeError("Prediction runtime does not match model lock")
    for task in TASKS:
        rows = load_rows(args.data, task, "public")
        fit_worlds = set(read_json(args.out / "logs" / f"{task}_none_{SEEDS[0]}.json")["worlds"])
        if fit_worlds & {r["block"] for r in rows}:
            raise RuntimeError("Training/evaluation world overlap")
        panel = Panel(rows, task, tokenizer, args.device)
        probe_ix = random.Random(8471).sample(range(len(rows)), min(12, len(rows)))
        for t, arm, seed, tag in tags():
            if t != task:
                continue
            fit = make_fit(backbone, task, arm, seed, cfg)
            blob = torch.load(args.out / "weights" / (tag + ".pt"),
                              map_location="cpu", weights_only=True)
            fit.model.load_small_state_dict(blob["state"])
            fit.model.eval()
            logits = torch.cat([fit.model(*panel.batch(arm, ix)).float().cpu()
                                for ix in batches(list(range(len(rows))), cfg["batch"])])
            if tuple(logits.shape) != (len(rows), 2) or not logits.isfinite().all():
                raise RuntimeError(f"Invalid prediction logits for {tag}")
            path = args.out / "predictions" / (tag + ".jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".jsonl.tmp")
            with tmp.open("w", encoding="utf-8") as stream:
                for i, (r, scores) in enumerate(zip(rows, logits.tolist())):
                    extra = (len(panel.ids["text"][i]) - len(panel.ids["none"][i])
                             if arm == "text" else fit.model.prefix_slots)
                    stream.write(json.dumps({"id": r["id"], "block": r["block"], "task": t,
                                             "arm": arm, "seed": seed, "score": scores[1] - scores[0],
                                             "pred": int(scores[1] > scores[0]), "kv_extra": extra},
                                            ensure_ascii=False, allow_nan=False) + "\n")
            os.replace(tmp, path)
            perf = measure_latency(fit.model, panel, arm, probe_ix)
            write_json(args.out / "timing" / (tag + ".json"),
                       {"task": t, "arm": arm, "seed": seed, "rows": [rows[i]["id"] for i in probe_ix],
                        "timing": perf, "weight_sha256": sha(args.out / "weights" / (tag + ".pt")),
                        "predictions_sha256": sha(path), "public_sha256": sha(args.data / f"{t}_public.jsonl")})
            print(f"PREDICTED {tag} rows={len(rows)} median_ms={perf['median_ms']:.1f}", flush=True)
            del fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--revision", help="HF commit; defaults to resolved checkpoint revision")
    p.add_argument("--phase", choices=("train", "predict", "all"), default="all")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--patience", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--weight-decay", type=float, default=0.05)
    a = p.parse_args()
    if min(a.batch, a.patience) < 1 or a.epochs < 2 or not (0 <= a.dropout < 1):
        p.error("Invalid optimization settings")
    revision = a.revision
    if a.phase == "predict":
        cfg = verify_lock(a.out)
        revision = revision or cfg["revision"]
    backbone, tokenizer = load_backbone(a.model, revision, a.device)
    revision = getattr(backbone.config, "_commit_hash", None) or revision
    if not revision:
        p.error("Unidentified checkpoint: pass --revision for local checkpoints")
    if a.phase in ("all", "train"):
        training(backbone, tokenizer, a, revision)
    if a.phase in ("all", "predict"):
        prediction(backbone, tokenizer, a, revision)


if __name__ == "__main__":
    main()
