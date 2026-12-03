"""Post-lock paired-body swap: compare recorded actions on identical scenarios."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from prepare import LOCK, ROOT, TASKS, read_locked
from score import ARMS, SEEDS, require, summary, verify_receipts


COUNTS = ("correct_direction", "reverse_direction", "missed_flip", "false_flip", "invariant_stable")
BOOT_SEED = 66024
REPS = 10000


def matched_pairs(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["pair"]].append(row)
    worlds = defaultdict(list)
    for name, values in grouped.items():
        require(len(values) == 2, f"Expected two observations in pair {name}")
        a, b = values
        require(a["block"] == b["block"] and a["text"] == b["text"],
                f"Pair does not share exactly the same world and scenario: {name}")
        worlds[a["block"]].append((a,b))
    return worlds


def world_tally(pairs, pred):
    tally = Counter(dict.fromkeys(COUNTS, 0))
    orig, swapped = 0., 0.
    for a, b in pairs:
        p, q = pred[a["id"]], pred[b["id"]]
        y, z = a["label"], b["label"]
        require((p in (0,1) and q in (0,1) and y in (0,1) and z in (0,1)),
                f"Nonbinary decisions in pair {a['pair']}")
        orig += a["utilities"][p] + b["utilities"][q]
        swapped += a["utilities"][q] + b["utilities"][p]
        if y != z:
            category = ("missed_flip" if p == q else
                        "correct_direction" if (p,q) == (y,z) else "reverse_direction")
        else:
            category = "false_flip" if p != q else "invariant_stable"
        tally[category] += 1
    return orig, swapped, len(pairs)*2, tally


def arm_result(worlds, predictions, samples):
    per_seed, rates = {}, []
    for seed in SEEDS:
        seed_counts = Counter()
        totals = []
        for key in sorted(worlds):
            orig, swapped, n, counts = world_tally(worlds[key], predictions[seed])
            totals.append((orig,swapped,n))
            seed_counts.update(counts)
        per_seed[seed] = dict(seed_counts)
        rates.append(totals)
    # Aggregate utility by trial within each seed using the same world redraw;
    # average the paired differences across the three fixed training seeds.
    x = np.asarray(rates, dtype=float)
    direct = x.sum(axis=1)
    redraw = x[:,samples,:].sum(axis=2)
    base, swap = (direct[:,k]/direct[:,2] for k in (0,1))
    base_boot, swap_boot = ((redraw[:,:,k]/redraw[:,:,2]).mean(axis=0) for k in (0,1))
    return dict(hvs_original=summary(base_boot,base), hvs_swapped=summary(swap_boot,swap),
                hvs_original_minus_swapped=summary(base_boot-swap_boot,base-swap),
                counts_by_seed=per_seed,
                mean_counts={k:float(np.mean([per_seed[s][k] for s in SEEDS])) for k in COUNTS})


def diagnose(results, *, data=ROOT/"data", benchmark_manifest=LOCK/"manifest.json"):
    pred, _, public, receipt = verify_receipts(results, data, benchmark_manifest)
    output = dict(analysis="post-lock paired-body swap of recorded decisions; positive delta favors original pairing",
                  verification=receipt, seeds=SEEDS,
                  bootstrap=dict(unit="world",repetitions=REPS,seed=BOOT_SEED,
                                 paired_original_swapped_arms_seeds=True,seeds_resampled=False),
                  tasks={})
    controls = []
    for task in TASKS:
        rows = read_locked(task,"test")
        ids = {r["id"]:r["block"] for r in rows}
        require(len(ids) == len(rows) and ids == public[task], f"Answer panel mismatch: {task}")
        worlds = matched_pairs(rows)
        require(len(worlds) == 24, f"Expected 24 worlds in {task}")
        n_pairs = sum(map(len,worlds.values()))
        same_body = sum(a["body"] == b["body"] for pairs in worlds.values() for a,b in pairs)
        should = sum(a["label"] != b["label"] for pairs in worlds.values() for a,b in pairs)
        samples = np.random.default_rng(BOOT_SEED).integers(0,len(worlds),(REPS,len(worlds)))
        task_out = {"trials":len(rows),"identical_scenario_pairs":n_pairs,"identical_body_pairs":same_body,
                    "should_flip_pairs":should,
                    "invariant_pairs":n_pairs-should,"arms":{}}
        output["tasks"][task] = task_out
        for arm in ARMS:
            entry = arm_result(worlds, {s:pred[task,arm,s] for s in SEEDS}, samples)
            task_out["arms"][arm] = entry
            if arm in ("fixed","none"):
                # Also inspect actions; positive and negative utility changes can cancel.
                same_actions = all(c["correct_direction"]+c["reverse_direction"]+c["false_flip"] == 0
                                   for c in entry["counts_by_seed"].values())
                zero_delta = all(v == 0 for v in entry["hvs_original_minus_swapped"]["per_seed"].values())
                entry["control_check"] = dict(identical_actions_all_pairs=same_actions,
                                              zero_hvs_delta_every_seed=zero_delta, passed=same_actions and zero_delta)
                controls.append(entry["control_check"]["passed"])
    output["all_body_blind_controls_invariant"] = all(controls)
    path = results/"swap_diagnostic.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(output,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,default=ROOT/"results")
    cli.add_argument("--data",type=Path,default=ROOT/"data")
    args = cli.parse_args()
    report = diagnose(args.results,data=args.data)
    print(json.dumps({t:{a:v["hvs_original_minus_swapped"]["mean"] for a,v in task["arms"].items()}
                      for t,task in report["tasks"].items()}))
