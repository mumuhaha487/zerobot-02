"""Cross development/evaluation readers after the primary, and recount actual paid asks."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import replay as rep

r = rep.r


def save(name, obj):
    (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,
                                      indent=2)+"\n",encoding="utf-8")


def sampled(path):
    counts = Counter()
    keys = set()
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            p, allowed, u = d["action_probabilities"],d["allowed"],d["draw"]
            r.require(d["selected"] == r.e.sample(p,allowed,u), "action/draw mismatch")
            if d["trial"] != "u1" or d["visit"] not in (2,3) or (d["node"],d["slot"]) != (0,0):
                continue
            group = "free" if d["free"] else "hidden"
            r.require(d["visit"] == (3 if d["free"] else 2) and not any(d[k] for k in ("train","fake","myopic")),
                      "ambiguous primary probe trace")
            key = (d["block"],group,d["window"])
            r.require(key not in keys, "duplicate first-node record")
            keys.add(key)
            counts[d["block"],group] += d["selected"] == 2
    expected = {(i,g,j) for i in range(24) for g in ("free","hidden") for j in range(10)}
    r.require(keys==expected, "missing first-node record")
    return {g:{"actions":sum(counts[i,g] for i in range(24)), "opportunities":240,
               "by_block":[counts[i,g] for i in range(24)]} for g in ("hidden","free")}


def main(args):
    rep.limit_cpu()
    primary = r.load(rep.RESULTS/"results.json")
    r.require(r.sha(args.on) == primary["readings_sha256"] and
              r.sha(args.off) == primary["matched_off_readings_sha256"],"main prediction source changed")
    sets = {mode:{d["text_sha256"]:d for d in rep.readings(path)}
            for mode,path in (("on",args.on),("off",args.off))}
    paths = {"on/on": rep.RESULTS/"lora"/"dual"/"primary.json",
             "off/off": rep.RESULTS/"matched_off"/"dual"/"primary.json"}
    arms = {key:r.load(p) for key,p in paths.items()}
    trial = {}
    for name,folder in (("4b_lora_dual","lora/dual"),("4b_lora_model_free","lora/model_free"),
                        ("4b_lora_stateless","lora/stateless"),("4b_matched_off_dual","matched_off/dual")):
        path = rep.RESULTS/folder/"trials.jsonl.gz"
        r.require(r.sha(path)==primary["replay"][name]["files_sha256"][path.name], "trace hash")
        trial[name] = sampled(path)
    save("sampled_first_asks.json",trial)
    for dev,held in (("on","off"),("off","on")):
        merged = [sets[dev if meta["split"] == "train" else held][k] for k,meta in sets["on"].items()]
        r.require(Counter(d["split"] for d in merged) == {"train":480,"holdout":1272},
                  "development/evaluation census")
        arm = r.e.run_arm("dual",r.sense_bridge(merged))
        r.stats.primary_arm(arm,"dual")
        arms[dev+"/"+held] = arm
        save(f"{dev}_{held}_primary.json",arm)
    metrics = ("hidden_probe","free_probe","probe_drop","hidden_hvs","free_hvs")
    blocks = {k:r.stats.primary_arm(v,"dual")[0] for k,v in arms.items()}
    comparisons = [(a,b) for a,b in (("on/on","off/on"),("on/off","off/off"),
                                      ("on/on","on/off"),("off/on","off/off"))]
    output = {"design":"Post-hoc, no refitting; before slash=developmental split, after=holdout.",
              "sources":{m:r.sha(p) for m,p in (("on",args.on),("off",args.off))},
              "primary_diagonals_sha256":{k:r.sha(p) for k,p in paths.items()},
              "cells":{k:{metric:v["summary"][metric] for metric in metrics} for k,v in arms.items()},
              "paired_contrasts":r.stats.holm([r.stats.arm_contrast(blocks,a,b,m)
                                                for a,b in comparisons for m in metrics])}
    save("crossover.json",output)
    print(json.dumps(output["cells"],indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--on",required=True,type=Path)
    parser.add_argument("--off",required=True,type=Path)
    main(parser.parse_args())
