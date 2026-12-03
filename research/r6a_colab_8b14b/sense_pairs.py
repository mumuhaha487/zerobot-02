"""World-paired CIs for the sealed R5B held-out perception outcomes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import body_runner as body
import perception as p
from stage2_analysis import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "perception" / "paired_worlds.json"
METRICS = ("primary_accuracy", "paid_clue_pair_rate")


def provenance(path):
    try:
        return path.resolve().relative_to(HERE.parent.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def score_blocks(rows, archived):
    blocks = defaultdict(list)
    for r in rows:
        if r["split"] == "holdout" and r["kind"] != "appraisal":
            blocks[r["block"]].append(r)
    body.require(set(blocks) == set(range(24)), "missing locked holdout block")
    scores = {}
    for block, ra in sorted(blocks.items()):
        body.require(len(ra) == 52, "expected 52 unique primary sentences per block")
        pairs = defaultdict(list)
        for r in ra:
            if r["kind"] == "clue":
                pairs[r["pair_id"]].append(r)
        body.require(len(pairs) == 4 and all(len(g) == 2 and {r["truth"] for r in g} == {1, 2}
                                            for g in pairs.values()), "incomplete paid-clue twin pair")
        correct = sum(r["truth"] == r["predicted"] for r in ra)
        both = sum(all(r["truth"] == r["predicted"] for r in g) for g in pairs.values())
        scores[block] = dict(primary_correct=correct, primary_n=52, primary_accuracy=correct/52,
                             paid_clue_pairs_correct=both, paid_clue_pairs=4, paid_clue_pair_rate=both/4)
    totals = dict(primary_correct=sum(r["primary_correct"] for r in scores.values()), primary_n=1248,
                  paid_clue_pairs_correct=sum(r["paid_clue_pairs_correct"] for r in scores.values()),
                  paid_clue_pairs=96)
    a, b = archived["holdout/primary"], archived["holdout/clue"]
    body.require([totals[k] for k in ("primary_correct", "primary_n", "paid_clue_pairs_correct",
                                      "paid_clue_pairs")] == [a["n_correct"], a["n"], b["both_correct"], b["pairs"]],
                 "independent block counts disagree with archive")
    return {"totals": totals, "blocks": scores}


def historical():
    capture_path = body.CAPTURE / "capture.json"
    capture = body.load(capture_path)
    delivery = body.load(body.R5 / "stage2_handoff" / body.RUN / "delivery_lock.json")
    rel = capture_path.relative_to(body.R5).as_posix()
    body.require(body.sha(capture_path) == delivery["sha256"][rel], "R5B capture hash mismatch")
    result = {}
    for key, alias in (("2b", "1.7b"), ("4b", "4b")):
        src, meta = body.CAPTURE / key, capture["models"][key]
        body.require(meta["model"].lower() == "qwen/qwen3-" + alias, "historical model identity mismatch")
        body.require(capture["interfaces"][key] == {"interface": "native-no-think", "think_tokens": 0},
                     "incompatible historical interface")
        for name in ("readings.jsonl", "metrics.json"):
            body.require(body.sha(src / name) == meta["files_sha256"][name], "historical file hash mismatch")
        result[alias + "/p0"] = score_blocks(body.predictions(src / "readings.jsonl"), body.load(src / "metrics.json"))
        result[alias + "/p0"]["identity"] = {
            "model": meta["model"], "config": "p0", "model_sha256": meta["gguf_sha256"],
            "source": provenance(capture_path), "source_sha256": body.sha(capture_path),
            "readings": provenance(src / "readings.jsonl"), "readings_sha256": meta["files_sha256"]["readings.jsonl"]}
    return result


def new_conditions(folder, raw_hash_paths, reqs, refs, protocol):
    report = body.load(folder / "perception_summary.json")
    model = report["model"]
    body.require(model in ("Qwen/Qwen3-8B", "Qwen/Qwen3-14B"), "unrecognized model identity")
    body.require(report["protocol_sha256"] == p.file_sha(p.DEFAULT/"protocol.json") and
                 report["requests_sha256"] == protocol["requests_sha256"], "perception protocol mismatch")
    body.require(set(report["conditions"]) == set(p.MODES), "incomplete perception configs")
    raw = raw_hash_paths.get(report["source_sha256"])
    body.require(raw is not None, f"{model}: matching raw JSONL not found; pass --raw <file>")
    seen = p.measured(raw, model, reqs)
    # Link calibrated and uncalibrated predictions back to that model's real blind endpoints.
    tables, _, calibration = p.derive(seen, refs, reqs)
    body.require(json.loads(json.dumps(calibration)) == report["calibration"], "anchor calibration changed")
    result = {}
    for cfg, rebuilt in tables.items():
        path = folder / cfg / "readings.jsonl"
        stamp = report["conditions"][cfg]
        body.require(body.sha(path) == stamp["readings_sha256"], "readings digest mismatch")
        expected = {r["text_sha256"]: r for r in rebuilt}
        for row in body.lines(path):
            target = expected.pop(row["text_sha256"])
            body.require(all(row[k] == target[k] for k in ("id", "five_logits", "predicted")),
                         "derived readings do not match raw model output")
        body.require(not expected, "missing derived readings")
        alias = model.rsplit("-", 1)[1].lower() + "/" + cfg
        result[alias] = score_blocks(body.predictions(path), stamp["summary"])
        result[alias]["identity"] = {
            "model": model, "config": cfg, "raw": provenance(raw), "raw_sha256": report["source_sha256"],
            "summary_sha256": body.sha(folder / "perception_summary.json"),
            "readings": provenance(path), "readings_sha256": stamp["readings_sha256"]}
    return result


def paired(all_runs, left, right):
    result = {}
    for metric in METRICS:
        a, b = [{i: v[metric] for i,v in all_runs[k]["blocks"].items()} for k in (left,right)]
        full = stats.paired(a, b)
        result[metric] = {k: full[k] for k in ("n", "left_mean", "right_mean", "delta", "ci95",
                                                "positive", "negative", "ties")}
    return {"left": left, "right": right, "metrics": result}


def run(folders, raw_paths):
    body.locks()
    body.require((stats.REPS, stats.BOOT_SEED) == (4000, 73118), "bootstrap configuration changed")
    arms = historical()
    if folders:
        reqs, refs, protocol = p.design()
        body.require(protocol == body.load(p.DEFAULT/"protocol.json"), "blind census has changed")
        hashed = {body.sha(path): path for path in raw_paths}
        for folder in folders:
            current = new_conditions(folder, hashed, reqs, refs, protocol)
            body.require(not arms.keys() & current.keys(), "model directory supplied twice")
            arms.update(current)
    comps = [("4b/p0", "1.7b/p0")]
    for model in ("8b", "14b"):
        base = model + "/p0"
        if base in arms:
            comps.append((base, "4b/p0"))
            comps.extend((model + "/" + cfg, base) for cfg in p.MODES if cfg != "p0")
    if "8b/p0" in arms and "14b/p0" in arms:
        comps.extend(("14b/"+cfg, "8b/"+cfg) for cfg in p.MODES)
    result = {"method": {"unit": "whole paired world, matched by integer block ID",
                         "endpoints": {"primary_accuracy": "52 unique held-out primary texts per block; "
                                       "includes scene, paid clue, free scene+clue and social; excludes appraisal",
                                       "paid_clue_pair_rate": "4 paid clue pairs per block; both labels correct"},
                         "worlds": 24, "draws": 4000, "seed": 73118,
                         "ci": "paired percentile bootstrap of world differences, nearest ranks 100 and 3900",
                         "coverage": "95% pointwise per endpoint; left minus right in proportion units"},
              "arms": arms, "contrasts": [paired(arms, a, b) for a,b in comps]}
    p.write_json(OUT, result)
    print(f"{len(arms)} reading sets, {len(comps)} matched comparisons: {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", action="append", type=Path,
                    help="scored model directory; repeatable; default is each completed perception/{8b,14b}")
    ap.add_argument("--raw", type=Path, action="append", default=[], help="additional raw JSONL to verify by hash")
    args = ap.parse_args()
    default = [p.DEFAULT / key for key in ("8b", "14b") if (p.DEFAULT/key/"perception_summary.json").is_file()]
    run(args.model_dir or default, [*args.raw, *(HERE / "raw").glob("*.jsonl")])
