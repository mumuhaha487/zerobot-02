"""Local, post-lock scorer. Sampling units are worlds, not trials or seeds."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from prepare import LOCK, ROOT, TASKS, read_locked

ARMS = ("m1", "m2", "fixed", "none", "text")
SEEDS = (101, 202, 303)
CONTRASTS = [(a, b) for a in ("m1", "m2") for b in ("fixed", "none", "text")] + [("m2", "m1")]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_receipts(results, data, benchmark_manifest):
    # Complete the chain for every task and arm before opening either answer file.
    lock = read(results / "model_lock.json")
    cfg = read(results / "protocol.json")
    manifest = read(data / "manifest.json")
    source = read(benchmark_manifest)["files"]
    train_id = cfg["train_id"]
    key = hashlib.sha256(json.dumps({k:v for k,v in cfg.items() if k != "train_id"},
                                    sort_keys=True).encode()).hexdigest()
    require(train_id == key == lock["train_id"], "Training protocol fingerprint mismatch")
    require(tuple(cfg["arms"]) == ARMS and tuple(cfg["seeds"]) == SEEDS, "Wrong arms or seeds")
    tags = [(t,a,s,f"{t}_{a}_{s}") for t in TASKS for a in ARMS for s in SEEDS]
    expected = {"protocol.json", *(f"logs/{t}_selection.json" for t in TASKS)}
    expected.update(p for _,_,_,tag in tags for p in (f"weights/{tag}.pt", f"logs/{tag}.json"))
    require(set(lock["sha256"]) == expected, "Incomplete or unexpected set of locked artifacts")
    for name in sorted(expected):
        require(digest(results / name) == lock["sha256"][name], f"Locked artifact changed: {name}")
    public, inputs = {}, {}
    for task in TASKS:
        selection = read(results / "logs" / f"{task}_selection.json")
        require(selection["train_id"] == train_id and selection["task"] == task,
                f"Validation receipt does not belong to {task}")
        for split, origin in (("train","train"), ("public","test")):
            name = f"{task}_{split}.jsonl"
            meta = manifest[name]
            d = digest(data / name)
            require(d == meta["sha256"], f"Export changed: {name}")
            require(meta["source_sha256"] == source[f"benchmark_locked/{task}_{origin}.json"],
                    f"Export source does not match benchmark lock: {name}")
            inputs[name] = d
            if split == "train":
                require(d == cfg["train_sha256"][task], f"Different training input: {task}")
            else:
                rows = [json.loads(line) for line in (data / name).read_bytes().splitlines()]
                require(all(set(r) == {"id","block","text","body"} for r in rows),
                        f"Public fields differ from allowlist: {task}")
                public[task] = {r["id"]:r["block"] for r in rows}
                require(len(public[task]) == len(rows) == (192 if task == "T1" else 384)
                        and len(set(public[task].values())) == 24, f"Wrong public panel: {task}")
    predictions, hashes = {}, {}
    for t, a, s, tag in tags:
        receipt = read(results / "timing" / (tag + ".json"))
        log = read(results / "logs" / (tag + ".json"))
        weight_sha = lock["sha256"][f"weights/{tag}.pt"]
        require(weight_sha == receipt["weight_sha256"] == log["weights_sha256"],
                f"Weight/prediction receipt mismatch: {tag}")
        require(log["train_id"] == train_id and all((j["task"], j["arm"], j["seed"]) == (t,a,s)
                for j in (log,receipt)), f"Wrong fit identity: {tag}")
        require(receipt["public_sha256"] == inputs[f"{t}_public.jsonl"], f"Different public panel: {tag}")
        raw = (results / "predictions" / (tag + ".jsonl")).read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        require(h == receipt["predictions_sha256"], f"Prediction digest mismatch: {tag}")
        records = [json.loads(line) for line in raw.splitlines()]
        require(len(records) == len(public[t]) and {r["id"]:r["block"] for r in records} == public[t],
                f"Prediction IDs do not cover the public panel: {tag}")
        require(all((r["task"],r["arm"],r["seed"]) == (t,a,s) and type(r["pred"]) is int
                    and r["pred"] in (0,1) and type(r["score"]) in (float,int) and np.isfinite(r["score"])
                    and r["pred"] == int(r["score"] > 0) for r in records), f"Invalid prediction: {tag}")
        predictions[t,a,s] = {r["id"]:r["pred"] for r in records}
        hashes[tag + ".jsonl"] = h
    return predictions, hashes, public, dict(train_id=train_id, model_lock_sha256=digest(results/"model_lock.json"),
                                            data_sha256=inputs, verified_fits=len(tags))


def counts(rows, preds):
    # Each row is a numerator/denominator for one block.
    groups = defaultdict(list)
    for r in rows:
        groups[r["pair"]].append(r)
    sums = defaultdict(lambda: [0., 0])
    for a, b in groups.values():
        p, q = preds[a["id"]], preds[b["id"]]
        y, z = a["label"], b["label"]
        ok = int(p == y) + int(q == z)
        flip = y != z
        collision = flip and a["task"] == "T3" and all((i >= .5) == (j >= .5) for i, j in zip(a["body"], b["body"], strict=True))
        for name, num, den in [
            ("hvs", a["utilities"][p] + b["utilities"][q], 2),
            ("accuracy", ok, 2), ("pair_exact", int(ok == 2), 1),
            ("should_correct", int(ok == 2 and flip), int(flip)),
            ("false_flip", int(not flip and p != q), int(not flip)),
            ("collision_exact", int(collision and ok == 2), int(collision)),
            ("collision_trial", ok*int(collision), 2*int(collision)),
        ]:
            sums[name][0] += num
            sums[name][1] += den
    return sums


def summary(draws, direct):
    finite = draws[np.isfinite(draws)]
    require(len(finite) > 0 and np.all(np.isfinite(direct)), "No finite bootstrap estimates")
    lo, hi = np.quantile(finite, [.025, .975])
    return dict(mean=float(np.mean(direct)), lo=float(lo), hi=float(hi),
                seed_sd=float(np.std(direct, ddof=1)), per_seed=dict(zip(SEEDS, map(float, direct))))


def score(results, *, data=ROOT/"data", benchmark_manifest=LOCK/"manifest.json"):
    predictions, hashes, public, receipt = verify_receipts(results, data, benchmark_manifest)
    output = dict(seeds=SEEDS, bootstrap=dict(unit="world", repetitions=10000, seed=66024,
                  paired_across_arms_and_seeds=True, seeds_resampled=False), verification=receipt, tasks={})
    for task in TASKS:
        rows = read_locked(task, "test")
        blocks = defaultdict(list)
        for r in rows:
            blocks[r["block"]].append(r)
        ids = {r["id"]:r["block"] for r in rows}
        require(len(blocks) == 24 and len(rows) == len(ids) and ids == public[task],
                f"Answer IDs/worlds differ from verified public panel: {task}")
        draws = np.random.default_rng(66024).integers(0, len(blocks), size=(10000, len(blocks)))
        task_out = dict(arms={}, contrasts={}, verdict={}, prediction_sha256={})
        output["tasks"][task] = task_out
        all_draws, all_direct = {}, {}
        utility = np.asarray([r["utilities"] for r in rows])
        scenes = defaultdict(list)
        for r in rows:
            scenes[r["text"]].append(r["utilities"])
        task_out["oracle"] = dict(full=float(utility.max(1).mean()),
                  identical_text_upper=float(sum(np.sum(u, axis=0).max() for u in scenes.values())/len(rows)))
        for arm in ARMS:
            metrics = defaultdict(list)
            for seed in SEEDS:
                name = f"{task}_{arm}_{seed}.jsonl"
                task_out["prediction_sha256"][name] = hashes[name]
                pred = predictions[task,arm,seed]
                by_block = [counts(blocks[b], pred) for b in sorted(blocks)]
                for name in by_block[0]:
                    x = np.asarray([b[name] for b in by_block])
                    if x[:, 1].sum():
                        metrics[name].append(x)
            arm_out = task_out["arms"][arm] = {}
            required = {"hvs","accuracy","pair_exact","should_correct","false_flip"}
            if task == "T3":
                required |= {"collision_exact","collision_trial"}
            require(set(metrics) == required, f"Missing or unexpected metric: {task} {arm}")
            for name, values in metrics.items():
                v = np.stack(values)
                num, den = v.sum(axis=1).T
                if name == "should_correct" or name == "false_flip":
                    require(np.all(den == (48 if task == "T1" else 96)), f"Wrong pair count: {task} {name}")
                if name == "collision_exact":
                    require(np.all(den == 54), "Wrong T3 continuous collision count")
                direct = num / den
                a = v[:, draws, :].sum(axis=2)
                with np.errstate(invalid="ignore"):
                    estimate = (a[:, :, 0] / a[:, :, 1]).mean(axis=0)
                all_direct[arm, name], all_draws[arm, name] = direct, estimate
                arm_out[name] = dict(**summary(estimate, direct), numerator_by_seed=num.tolist(), denominator=int(den[0]))
        for arm, ref in CONTRASTS:
            series = task_out["contrasts"][arm + "-" + ref] = {}
            for name in task_out["arms"][arm]:
                series[name] = summary(all_draws[arm,name] - all_draws[ref,name],
                                       all_direct[arm,name] - all_direct[ref,name])
        for arm in ("m1", "m2"):
            task_out["verdict"][arm] = dict(beats_both_controls=all(
                task_out["contrasts"][arm+"-"+b]["hvs"]["lo"] > 0 for b in ("fixed", "none")))
    (results/"statistics.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--results", type=Path, default=ROOT/"results")
    print(json.dumps({k:v["verdict"] for k,v in score(cli.parse_args().results)["tasks"].items()}))
