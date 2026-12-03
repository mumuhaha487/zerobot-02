"""R8B paired body intervention. Train on R4 train worlds, seal, then predict."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import transformers
from torch.nn import functional as F

import train as r6
from audit_language import audit_priors, read_corpora

HOME = Path(__file__).resolve().parent
ARMS = ("m2_pair", "m2_matched_ce", "m2_legacy_ce", "fixed", "none", "text")
SEEDS = (101, 202, 303)
MARGIN, DIRECTION, INVARIANCE = 1.0, 0.5, 1.0
ALPHA, LR, LR_BRIDGE = 1.0, 0.001, 0.002
MAX_EPOCH, PATIENCE, BATCH = 10, 3, 32
read, write = r6.read_json, r6.write_json


def mode(arm):
    return "m2" if arm.startswith("m2_") else arm


def pair_groups(rows, indices):
    groups = defaultdict(list)
    for i in indices:
        groups[rows[i]["block"], rows[i]["text"]].append(i)
    if not groups or any(len(g) != 2 for g in groups.values()):
        raise ValueError("Every scene must have exactly two rows in one world")
    return list(groups.values())


def contrast(logits, y):
    """Joint signed margin, separate side constraints, and probability invariance."""
    z = (logits[:, 1] - logits[:, 0]).reshape(-1, 2)
    signs = (2 * y - 1).reshape_as(z)
    s = z * signs
    flip = signs[:, 0] != signs[:, 1]
    zero = z.new_zeros(())
    # On flip pairs s.sum is the oriented log-odds difference. The side term
    # prevents meeting the difference margin with both actions on the same side.
    directed = F.relu(MARGIN - s[flip].sum(1)).mean() if flip.any() else zero
    side = F.relu(MARGIN / 2 - s[flip]).mean() if flip.any() else zero
    p = z[~flip].sigmoid()
    inv = (p[:, 0] - p[:, 1]).square().mean() if len(p) else zero
    ce = F.cross_entropy(logits, y)
    return ce + directed + DIRECTION * side + INVARIANCE * inv


def new_fit(lm, task, arm, seed):
    legacy = arm == "m2_legacy_ce"
    fit = r6.make_fit(lm, task, mode(arm), seed, dict(dropout=0.1 if legacy else 0.,
        lr=LR, weight_decay=0.05))
    if not legacy:
        # Matched CE / paired M2 are identical up to the loss, including order.
        with torch.no_grad():
            fit.model.readout[-1].weight.mul_(0.25)
            fit.model.readout[-1].bias.zero_()
            if mode(arm) == "m2":
                for layer in fit.model.bridge.layers.values():
                    layer.alpha = ALPHA
        groups = [dict(params=[p for n, p in fit.params if n.startswith(prefix)], lr=lr)
                  for prefix, lr in (("readout.", LR), ("bridge.", LR_BRIDGE))]
        fit.optimizer = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=0.05)
    return fit


def epoch(fit, lm, panel, arm, indices, nr, seed, audit=False):
    if arm == "m2_legacy_ce":
        return r6.train_epoch(fit, lm, panel, "m2", indices, nr, seed, BATCH, audit)
    pairs = pair_groups(panel.rows, indices)
    r6.seed_all(seed * 10000 + nr)
    random.Random(seed * 10000 + nr).shuffle(pairs)
    fit.model.train()
    r6.gpu_reset(panel.device)
    r6.sync(panel.device)
    start, losses, gradients = time.perf_counter(), [], {}
    for grouped in r6.batches(pairs, BATCH // 2):
        ix = [i for pair in grouped for i in pair]
        y = panel.y[ix].to(panel.device)
        fit.optimizer.zero_grad(set_to_none=True)
        scores = panel.forward(fit.model, mode(arm), ix).float()
        loss = F.cross_entropy(scores, y) if arm == "m2_matched_ce" else contrast(scores, y)
        loss.backward()
        if audit and len(losses) < 2:
            for name, n in r6.gradient(fit, lm).items():
                gradients[name] = max(gradients.get(name, 0.), n)
        torch.nn.utils.clip_grad_norm_([p for _, p in fit.params], 1., error_if_nonfinite=True)
        fit.optimizer.step()
        losses.append((float(loss.detach()), len(ix)))
    if audit:
        expected = ["readout."] + (["bridge.gate."] + [f"bridge.layers.{k}." for k in fit.model.mid_layers]
                    if mode(arm) == "m2" else ["bridge."] if arm == "fixed" else [])
        if not all(any(v > 0 and n.startswith(p) for n, v in gradients.items()) for p in expected):
            raise RuntimeError(f"Missing gradient for {arm}: {gradients}")
    r6.sync(panel.device)
    return dict(epoch=nr, n=len(indices), steps=len(losses), seconds=time.perf_counter()-start,
        loss=sum(v*n for v,n in losses)/len(indices), **r6.gpu_memory(panel.device),
        **(dict(grad_norms=gradients, backbone_grad_tensors=0) if audit else {}))


@torch.no_grad()
def valid(fit, panel, arm, indices):
    fit.model.eval()
    ix = [i for pair in pair_groups(panel.rows, indices) for i in pair]
    y = panel.y[ix].cpu()
    logits = torch.cat([panel.forward(fit.model, mode(arm), v).cpu() for v in r6.batches(ix, BATCH)])
    pred, yy = logits.argmax(-1).reshape(-1,2), y.reshape(-1,2)
    flips = yy[:,0] != yy[:,1]
    return dict(objective=contrast(logits, y).item(), ce=F.cross_entropy(logits, y).item(),
        accuracy=(pred == yy).float().mean().item(), should_correct=int((pred[flips]==yy[flips]).all(1).sum()),
        false_flip=int((pred[~flips,0]!=pred[~flips,1]).sum()), flips=int(flips.sum()), pairs=len(yy))


def select(lm, panel, task, arm):
    folds = r6.fold_indices(panel.rows)
    fits = [new_fit(lm, task, arm, SEEDS[0]) for _ in folds]
    best, chosen, history = math.inf, 0, []
    for nr in range(1, MAX_EPOCH + 1):
        vals = []
        for fit, (tr, va, worlds) in zip(fits, folds):
            stats = epoch(fit, lm, panel, arm, tr, nr, SEEDS[0])
            vals.append(dict(valid=valid(fit, panel, arm, va), train=stats, valid_worlds=worlds))
        criterion = sum(x["valid"]["objective"] for x in vals)/len(vals)
        if not math.isfinite(criterion):
            raise RuntimeError("Nonfinite inner-fold estimate")
        history.append(dict(epoch=nr, objective=criterion, folds=vals))
        if criterion < best - 1e-5:
            best, chosen = criterion, nr
        if nr - chosen >= PATIENCE:
            break
    print(f"CV {task} {arm}: epoch {chosen}/{nr} valid={best:.4f}", flush=True)
    return dict(selected_epoch=chosen, history=history)


def check_files(root, expected):
    for name, digest in expected.items():
        if r6.sha(root / name) != digest:
            raise ValueError(f"Changed artifact: {name}")


def train_all(lm, tok, cfg, out):
    expected = ["protocol.json"]
    for task in r6.TASKS:
        rows = r6.load_rows(HOME / "data", task, "train")
        panel = r6.Panel(rows, task, tok, cfg["device"])
        all_ix = list(range(len(rows)))
        for arm in ("none", "text"):
            panel.cache(new_fit(lm, task, arm, SEEDS[0]).model, arm, BATCH)
        epochs = {}
        for arm in ARMS:
            cvname = f"logs/{task}_{arm}_selection.json"
            if arm == "m2_matched_ce":
                cv = dict(selected_epoch=epochs["m2_pair"], copied="m2_pair")
            elif arm == "m2_legacy_ce":
                cv = dict(selected_epoch=cfg["legacy_epochs"][task], copied="R6B same-model same-task")
            elif (out / cvname).exists():
                cv = read(out / cvname)
                if cv["protocol_id"] != cfg["protocol_id"]:
                    raise ValueError("Stale CV")
            else:
                cv = select(lm, panel, task, arm)
            cv["protocol_id"] = cfg["protocol_id"]
            write(out / cvname, cv)
            epochs[arm] = cv["selected_epoch"]
            expected.append(cvname)
            for seed in SEEDS:
                tag = f"{task}_{arm}_{seed}"
                w, l = f"weights/{tag}.pt", f"logs/{tag}.json"
                expected += [w, l]
                if (out / l).exists():
                    rec = read(out / l)
                    if rec["sha256"] != r6.sha(out / w) or rec["protocol_id"] != cfg["protocol_id"]:
                        raise ValueError(f"Invalid resume: {tag}")
                    continue
                fit = new_fit(lm, task, arm, seed)
                hist = [epoch(fit, lm, panel, arm, all_ix, nr, seed, audit=nr==1)
                        for nr in range(1, epochs[arm] + 1)]
                spec = dict(task=task, arm=arm, seed=seed, protocol_id=cfg["protocol_id"],
                    revision=cfg["revision"], model=cfg["model"])
                r6.write_pt(out / w, dict(**spec, state=fit.model.small_state_dict()))
                write(out / l, dict(**spec, history=hist, sha256=r6.sha(out / w),
                    trainable_parameters=sum(p.numel() for _,p in fit.params),
                    worlds=sorted({r["block"] for r in rows})))
                print(f"LOCKED {tag} epochs={epochs[arm]}", flush=True)
                del fit
    write(out / "model_lock.json", dict(protocol_id=cfg["protocol_id"], locked_unix=time.time(),
        sha256={k:r6.sha(out/k) for k in expected}))


def restored(lm, out, cfg, task, arm, seed):
    name = f"{task}_{arm}_{seed}"
    spec = torch.load(out / "weights" / (name + ".pt"), map_location="cpu", weights_only=True)
    if (spec["task"],spec["arm"],spec["seed"],spec["protocol_id"]) != (task,arm,seed,cfg["protocol_id"]):
        raise ValueError(f"Unexpected model state: {name}")
    fit = new_fit(lm, task, arm, seed)
    fit.model.load_small_state_dict(spec["state"])
    return fit.model.eval()


@torch.inference_mode()
def predict(lm, tok, cfg, out):
    lock = read(out / "model_lock.json")
    check_files(out, lock["sha256"])
    if lock["protocol_id"] != cfg["protocol_id"]:
        raise ValueError("Lock mismatch")
    signed = read(HOME/"input_lock.json")["sha256"]
    hashes = {}
    for task in r6.TASKS:
        public = f"data/{task}_public.jsonl"
        check_files(HOME, {public:signed[public]})
        rows = r6.load_rows(HOME / "data", task, "public")
        assert not {r["block"] for r in rows} & set(read(out/"logs"/f"{task}_m2_pair_101.json")["worlds"])
        panel = r6.Panel(rows, task, tok, cfg["device"])
        for arm in ARMS:
            for seed in SEEDS:
                tag = f"{task}_{arm}_{seed}"
                model = restored(lm, out, cfg, task, arm, seed)
                logits = torch.cat([model(*panel.batch(mode(arm), ix)).float().cpu()
                                    for ix in r6.batches(list(range(len(rows))), BATCH)])
                if logits.shape != (len(rows),2) or not torch.isfinite(logits).all():
                    raise RuntimeError(tag)
                result = [dict(id=r["id"], block=r["block"], task=task, arm=arm, seed=seed,
                    logits=s, pred=int(s[1]>s[0]), kv_extra=(len(panel.ids["text"][i]) - len(panel.ids["none"][i])
                        if arm=="text" else model.prefix_slots)) for i,(r,s) in enumerate(zip(rows,logits.tolist()))]
                name = f"predictions/{tag}.json"
                write(out / name, result)
                hashes[name] = r6.sha(out/name)
                del model
        print("BLIND PREDICTIONS", task, flush=True)
    # Same checkpoint choice as the historical audit, declared before scoring.
    model = restored(lm, out, cfg, "T3", "m2_pair", 101)
    prior = audit_priors(lm, {"m2":model}, tok, read_corpora(HOME/"corpora"),
        torch.full((1,4),0.5,device=cfg["device"]), cfg["device"])
    n = sum(group["m2"]["n_targets"] for groups in prior["summary"].values() for group in groups.values())
    if n != 669:
        raise RuntimeError(f"Expected 669 natural-token positions, got {n}")
    write(out / "neutral.json", dict(task="T3", arm="m2_pair", seed=101, n=n,
        checkpoint_sha256=r6.sha(out/"weights/T3_m2_pair_101.pt"), **prior))
    hashes["neutral.json"] = r6.sha(out/"neutral.json")
    write(out / "predictions_lock.json", dict(completed_unix=time.time(),
        model_lock_sha256=r6.sha(out/"model_lock.json"), sha256=hashes))
    print("DONE", cfg["model"], "positions", n, "equal", prior["m2_all_scored_logits_equal"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase", choices=["train","predict","all"], default="all")
    a = p.parse_args()
    signed = read(HOME / "input_lock.json")
    spec = signed["model"][a.model]
    # No public-row read (including byte hashes) before model_lock.
    check_files(HOME, {k:v for k,v in signed["sha256"].items() if "_public." not in k})
    if transformers.__version__ != "4.57.6":
        raise RuntimeError("Run with transformers==4.57.6 as in the R6B bridge")
    lm, tok = r6.load_backbone(a.model, spec["revision"], "cuda")
    if lm.config._commit_hash != spec["revision"]:
        raise RuntimeError("Backbone revision mismatch")
    cfg = dict(model=a.model, **spec, device="cuda", gpu=torch.cuda.get_device_name(),
        dtype=str(lm.get_input_embeddings().weight.dtype), torch=str(torch.__version__),
        transformers=transformers.__version__, arch="R6B M2 native decoder, no body bypass",
        seeds=SEEDS, arms=ARMS, batch=BATCH, margin=MARGIN, side_lambda=DIRECTION,
        invariance_lambda=INVARIANCE, alpha=ALPHA, lr=LR, bridge_lr=LR_BRIDGE,
        max_epochs=MAX_EPOCH, patience=PATIENCE, folds=2, fold_seed=r6.FOLD_SEED,
        input_lock_sha256=r6.sha(HOME/"input_lock.json"))
    cfg = json.loads(json.dumps(cfg))
    cfg["protocol_id"] = r6.stable_id(cfg)
    proto = a.out / "protocol.json"
    if proto.exists() and read(proto) != cfg:
        raise ValueError("Output belongs to another protocol")
    if a.phase != "predict":
        write(proto, cfg)
        if not (a.out/"model_lock.json").exists():
            train_all(lm, tok, cfg, a.out)
    if a.phase != "train":
        predict(lm, tok, cfg, a.out)


if __name__ == "__main__":
    main()
