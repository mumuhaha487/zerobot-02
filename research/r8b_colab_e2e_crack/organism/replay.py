"""Replay frozen sensory readings through the unchanged R5B experiment on CPU."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
R6 = HERE.parents[1] / "r6a_colab_8b14b"
sys.path.insert(0, str(R6))
import body_runner as r
from cpu_guard import limit_cpu


RESULTS = HERE / "results"
r.OUT = RESULTS
LABELS = ("hidden_probe", "free_probe", "probe_drop", "hidden_hvs", "free_hvs",
          "reject", "heed", "cold_a_reject_praise", "cold_a_heed_rebuke",
          "cold_b_heed_praise", "cold_b_reject_rebuke")


@lru_cache(maxsize=1)
def original_locks():
    archive = {row["path"]: row for row in r.load(R6.parents[1] / "PUBLIC_ARCHIVE.json")["files"]}
    delivery = r.load(r.R5 / "stage2_handoff" / r.RUN / "delivery_lock.json")
    protocol = r.probe.seal()
    r.require(delivery["protocol"]["manifest_sha256"] == protocol["primary_manifest_sha256"], "primary lock")
    stage1_file = r.STAGE1 / "results_lock.json"
    r.require(r.sha(stage1_file) == delivery["stage1_results_lock"], "stage 1 lock")
    for name, expected in r.load(stage1_file)["files_sha256"].items():
        r.require(r.sha(r.STAGE1 / name) == expected, "stage 1: " + name)

    checked = []
    mapped = {r.CAPTURE / "capture.json", r.GPU_SUP}
    for prefix in ("stage2_analysis/stats.py", "stage2_analysis/" + r.RUN + "/primary.json",
                   "stage2_diagnostic/items.py", "stage2_diagnostic/replay.py",
                   "results/stage2_gpu/" + r.RUN, "stage2_diagnostic/results/gpu/" + r.CAPTURE.name,
                   r.GPU_SUP.relative_to(r.R5).as_posix()):
        for name, original in delivery["sha256"].items():
            if not name.startswith(prefix) or name.endswith(".log"):
                continue
            source = r.R5 / name
            actual = r.sha(source)
            if actual != original:
                entry = archive.get("research/r5b_unified_organism/" + name, {})
                r.require(source in mapped and entry.get("original_sha256") == original
                          and entry.get("published_sha256") == actual, "stage 2: " + name)
            checked.append(name)
    r.require(r.load(r.CPU_SUP)["lock"] == r.load(r.GPU_SUP)["lock"] == protocol, "supplement lock")
    return dict(primary=r.probe.verify_lock(), supplement_sha256=protocol["manifest_sha256"],
                stage1_results_sha256=delivery["stage1_results_lock"], checked_stage2=checked)

def published(path):
    manifest = r.load(R6 / "MANIFEST_R6A.json")["published_files"]
    entry = manifest[path.relative_to(R6).as_posix()]
    r.require(path.stat().st_size == entry["bytes"] and r.sha(path) == entry["sha256"],
              f"R6A digest mismatch: {path.name}")
    return entry["sha256"]


def parse_readings(lines):
    # 480 training atoms are needed during body development, but their frozen
    # predictions do not enter the holdout accuracy denominator.
    refs = {k:row for k,row in r.inventory().items()
            if row["split"] == "holdout" or row["kind"] != "appraisal"}
    r.require(len(refs) == 1752, "unexpected body inventory")
    seen = {}
    for row in lines:
        key = row["text_sha256"]
        r.require(key in refs and key not in seen, "unknown or duplicate sensory hash: "+key)
        item = refs[key]
        r.require("text" not in row or row["text"] == item["text"], "text/hash mismatch")
        logits = row["five_logits"]
        r.require(r.finite(logits, 5), "expected five finite logits")
        pred = max(range(5), key=logits.__getitem__)
        r.require(type(row["predicted"]) is int and row["predicted"] == pred, "argmax mismatch")
        seen[key] = {**item, "predicted": pred}
    r.require(seen.keys() == refs.keys(), f"missing {len(refs)-len(seen)} sense logits")
    return list(seen.values())


def readings(path):
    return parse_readings(r.lines(path))


def actions(path):
    bridge = r.Actions(path)
    expected = {(row["text"], r.e.TWO if row["kind"] in ("social","appraisal") else r.e.ALL,
                 1 if row["kind"] == "clue" else 2)
                for row in r.inventory().values() if row["kind"] != "appraisal" or
                (row["split"] == "holdout" and row["truth"] == 3)}
    r.require(len(expected) == 1740 and set(bridge.mapping) == expected, "unexpected action census")
    return bridge


def compact(arm):
    info, audit = arm["info"], arm["audit"]
    block = arm["blocks"].values()
    return {
        **{k:info["means"][k] for k in LABELS},
        "first_slot_paid_rate_hidden": info["actual_actions"]["hidden"]["actual_first_slot_rate_pooled"],
        "first_slot_paid_rate_free": info["actual_actions"]["free"]["actual_first_slot_rate_pooled"],
        "u2_reversal_confirmed_developmental": info["reversal_confirmed_blocks"],
        "cold_heldout_dual_reversal": sum(all(t[k] > .5 for k in
               ("cold_a_reject_praise", "cold_a_heed_rebuke", "cold_b_heed_praise",
                "cold_b_reject_rebuke")) for t in block),
        "full_bilateral": sum(t["bilateral"] for t in block),
        "appraisal_bilateral": sum(t["appraisal_bilateral"] for t in block),
        "both_donors_15": info["strict15"]["eligible_pairs"],
        "full_bilateral_15": info["strict15"]["full_bilateral"],
        "appraisal_bilateral_15": info["strict15"]["appraisal_bilateral"],
        "max_sham_error": max(t[k] for t in block for k in ("sham_error","appraisal_sham_error")),
        "max_rescue_error": max(t[k] for t in block for k in ("rescue_error","appraisal_rescue_error")),
        "n_blocks": audit["blocks"],
    }


def references():
    paths = (R6/"body/historical.json", R6/"body/8b/p1_think_cal/analysis.json",
             R6/"body/8b/p0/analysis.json")
    hashes = {p.relative_to(R6).as_posix():published(p) for p in (*paths,R6/"body_runner.py")}
    old, large, p0 = map(r.load, paths)
    r.require(old["locks"] == large["locks"] == p0["locks"] == original_locks(), "historical lock mismatch")
    arms = {"4b_native_dual": old["arms"]["4b/dual"],
            "8b_think_cal_dual": large["arms"]["dual"], "8b_native_dual": p0["arms"]["dual"],
            "bow_dual": old["arms"]["bow_dual"], "oracle_dual": old["arms"]["oracle_dual"]}
    sense = {k:v["holdout/clue"]["both_correct"] for k,v in
             (("4b_native_dual",old["perception"]["4b"]),("8b_think_cal_dual",large["perception"]),
              ("8b_native_dual",p0["perception"]))}
    for name, reader in (("bow_dual",r.make_stage1("bow_dual")[1]),
                         ("oracle_dual",r.e.Oracle())):
        items = [x for x in r.inventory().values() if x["split"] == "holdout" and x["kind"] == "clue"]
        grouped = {}
        for x in items:
            obs = reader.encode(x["text"])
            grouped.setdefault(x["pair_id"], []).append((obs, x["truth"]))
        r.require(len(grouped) == 96 and all(len(g) == 2 for g in grouped.values()), "clue pairs")
        if name == "oracle_dual":
            sense[name] = sum(all(max(range(5), key=v.__getitem__) == y for v,y in g) for g in grouped.values())
        else:
            # Bag-of-words features have no anonymous five-way readout.
            r.require(all(p[0][0] == p[1][0] for p in grouped.values()), "BoW twins differ")
    return arms, sense, hashes


def prepare():
    arms, sense, digests = references()
    stage1 = r.STAGE1/"results_lock.json"
    cmd = [sys.executable, "-B", str(r.R5/"run_stage1.py"), "--reproduce"]
    proc = subprocess.run(cmd, capture_output=True, check=True, cwd=HERE)
    log = proc.stdout.decode("utf-8")
    r.require('"verified": 5' in log, "Stage 1 reproduction not verified")
    record = {
        "stage1": {"command": "python -B research/r5b_unified_organism/run_stage1.py --reproduce",
                   "returncode": proc.returncode, "stdout": log, "byte_exact": r.load(stage1)["files_sha256"],
                   "result_index_sha256": r.sha(stage1), "blocks_per_arm": 24,
                   "fresh_process_checkpoints_per_arm": 48},
        "r6a_sources_sha256": digests, "r5b_locks": original_locks(),
        "historical": {k:compact(v) for k,v in arms.items()}, "paid_twin_pairs_of_96": sense,
        "bow_paid_twins_with_identical_readings": 96}
    r.save(RESULTS/"references.json",record)
    print("R5B: four arms, 96 blocks; five files reproduced byte-for-byte.",flush=True)


def cold(mode, path, main):
    bridge = actions(path) if mode == "stateless" else r.sense_bridge(readings(path))
    errors = []
    for i,row in enumerate(main["blocks"]):
        r.require(row["block"] == i, "cold block order")
        for phase in ("A","B"):
            cp = row["cold_checkpoints"][phase]
            r.require(cp["wake_s"] - cp["sleep_s"] == 86400, "cold duration")
            body = r.e.Body.from_persistent(cp["packet"], mode=mode, seed=cp["wake_rng_seed"])
            r.e.reset_bridge(bridge)
            a,b = r.e.social_pref(body, bridge, "holdout", i, 2)
            actual = (a,1-b) if phase == "A" else (1-a,b)
            expected = ((row["cold_a_heed_rebuke"],row["cold_a_reject_praise"]) if phase == "A"
                        else (row["cold_b_reject_rebuke"],row["cold_b_heed_praise"]))
            errors.append(max(abs(x-y) for x,y in zip(actual,expected,strict=True)))
    r.require(len(errors)==48 and max(errors)==0., "independent cold replay")
    return {"fresh_interpreter": True, "checkpoints": len(errors), "max_abs_error": max(errors)}


def run(args):
    rows = readings(args.readings)
    off_rows = readings(args.off_readings)
    arms, twin, _ = references()
    live = {}
    report = {"r5b_locks":original_locks(), "readings_sha256":r.sha(args.readings),
              "actions_sha256":r.sha(args.actions), "perception":r.perception(rows),
              "matched_off_readings_sha256":r.sha(args.off_readings),
              "matched_off_perception":r.perception(off_rows),
              "class_order":["ambiguous","edible","poisonous","praise","rebuke"],
              "r6a_body_runner_sha256":published(R6/"body_runner.py"), "replay":{}}
    conditions = [("4b_lora_"+mode,mode,RESULTS/"lora"/mode,
                   args.actions if mode=="stateless" else args.readings)
                  for mode in ("dual","model_free","stateless")]
    conditions.append(("4b_matched_off_dual","dual",RESULTS/"matched_off"/"dual",args.off_readings))
    for name,mode,folder,path in conditions:
        bridge = actions(path) if mode == "stateless" else r.sense_bridge(
            off_rows if name == "4b_matched_off_dual" else rows)
        item = r.run_one(mode,bridge,folder)
        cmd = [sys.executable,"-B",__file__,"cold-child",mode,str(path.resolve()),
               str(folder/"primary.json")]
        record = json.loads(subprocess.check_output(cmd,cwd=HERE))
        r.save(folder/"analysis.json",item)
        report["replay"][name] = {**record, "double_run_exact_blocks":item["independent_local_exact_blocks"],
                                   "sampled_actions":item["recorded_sampled_actions"],
                                   "files_sha256":{f:r.sha(folder/f) for f in (
                                       "primary.json","analysis.json","pure_praise.json","trials.jsonl.gz")}}
        live[name] = item
        print(f"{name}: 24 blocks, 48 cold wakes, {item['recorded_sampled_actions']} sampled actions",flush=True)
    report["arms"] = {k:compact(v) for k,v in {**arms,**live}.items()}
    report["paid_twin_pairs_of_96"] = {
        **twin, "4b_lora_dual":report["perception"]["holdout/clue"]["both_correct"],
        "4b_matched_off_dual":report["matched_off_perception"]["holdout/clue"]["both_correct"]}
    all_rows = {k:{int(i):v for i,v in a["blocks"].items()} for k,a in {**arms,**live}.items()}
    keys = ("hidden_hvs", "probe_drop", "b_confirmed", "bilateral_15", "appraisal_bilateral_15")
    report["paired_effects"] = r.stats.holm([
        r.stats.arm_contrast(all_rows,"4b_lora_dual",k,metric) for k in all_rows if k != "4b_lora_dual"
        for metric in keys])
    r.save(RESULTS/"results.json",report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd",required=True)
    sub.add_parser("prepare",help="byte-reproduce Stage 1 and validate historical baselines")
    execute = sub.add_parser("run")
    execute.add_argument("--readings",required=True,type=Path)
    execute.add_argument("--off-readings",required=True,type=Path)
    execute.add_argument("--actions",required=True,type=Path)
    wake = sub.add_parser("cold-child")
    wake.add_argument("mode",choices=("dual","model_free","stateless"))
    wake.add_argument("source",type=Path)
    wake.add_argument("primary",type=Path)
    args = parser.parse_args()
    limit_cpu()
    r.check_imports()
    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "run":
        run(args)
    else:
        print(json.dumps(cold(args.mode,args.source,r.load(args.primary))))
    r.check_imports()


if __name__ == "__main__":
    main()
