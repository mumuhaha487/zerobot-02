"""Run the locked R5B bodies locally on R7 hard choices, then pair identical world IDs."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
R6 = HERE.parent
OUT = HERE / "body"
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(R6))
import body_runner as br

br.OUT = OUT
S = br.stats
MANIFEST = "1eb0053c15cb1f61d9773a2e65b0996f551a4d907e4c6895080bc9886c520a28"
CONFIGS = {"8b": ("p0_a", "p0_b", "p1_a", "p1_b", "hybrid"), "4b": ("p0_a", "p0_b")}
PRIMARY = ("probe_drop", "hidden_hvs")
SECONDARY = ("hidden_probe", "free_probe", "fake_probe", "free_hvs", "fake_hvs",
             "a_balanced", "reject", "heed", "b_confirmed", "reversal_pairs", "b_deaths",
             "b_deaths_to_confirmation", "cold_a_heed_rebuke", "cold_a_reject_praise",
             "cold_b_heed_praise", "cold_b_reject_rebuke", "post_b_cold_u1_hvs",
             "bilateral", "appraisal_bilateral", "bilateral_15", "appraisal_bilateral_15",
             "flips", "appraisal_flips", "signed_shift", "appraisal_signed_shift")


@lru_cache(maxsize=1)
def manifest():
    file = R6 / "MANIFEST_R6A.json"
    br.require(br.sha(file) == MANIFEST, "original delivery manifest differs")
    return br.load(file)["published_files"]


def original(rel):
    file = R6 / rel
    br.require(br.sha(file) == manifest()[rel]["sha256"], "original artifact differs: "+rel)
    return file


def export(rel, value):
    br.save(OUT / rel, value)


def locked_source():
    original("body_runner.py")
    br.locks()
    br.check_imports()


def repeat_short(arm, bridge, folder, data):
    source = br.load(folder / "primary.json")
    again = br.probe.measure(arm, bridge, source)
    br.require(br.canonical(again) == br.canonical(br.load(folder / "pure_praise.json")),
               "independent pure-sentence procedure differs")
    data["independent_supplement_exact_blocks"] = len(again["blocks"])
    br.require(data["independent_supplement_exact_blocks"] == 24, "short replay block count")


def one(arm, bridge, folder):
    data = br.run_one(arm, bridge, folder)
    repeat_short(arm, bridge, folder, data)
    br.require(data["audit"]["checkpoints"] == 48 and data["audit"]["distinct_wake_seeds"] == 48,
               "expected two independent wake-ups per block")
    return data


def stateless(model):
    legacy = br.load(original("body/historical.json"))["arms"]
    if model == "4b":
        data = legacy["4b/stateless"]
        data["evidence"] = "R5B archived stateless action arm, not a new action-logit measurement"
        data["source_primary_sha256"] = br.sha(br.PRIMARY / "4b/stateless/arm_result.json")
        export("4b/stateless_p0/analysis.json", data)
        return data
    folder = OUT / "8b/stateless_p0"
    raw = original("perception/8b/actions.jsonl")
    data = one("stateless", br.Actions(raw), folder)
    for name in ("primary.json", "pure_praise.json"):
        br.require(br.canonical(br.load(folder/name)) ==
                   br.canonical(br.load(original("body/8b/stateless_p0/"+name))),
                   "stateless vs R6A archive: "+name)
    previous = br.load(original("body/8b/p0/analysis.json"))["arms"]["stateless"]
    br.require(all(json.loads(br.canonical(data[k])) == v for k,v in previous.items()),
               "8B stateless derived R6A metrics differ")
    data.update(evidence="independent R7 replay of archived 1,740 P0 direct action logits",
                source_actions_sha256=br.sha(raw), matched_archived_r6a_blocks=24)
    export("8b/stateless_p0/analysis.json",data)
    return data


def config(model, name, action_control):
    source = HERE / "inputs" / model / name / "readings.jsonl"
    if not source.is_file():
        raise FileNotFoundError(source)
    rows = br.predictions(source)
    folder = OUT / model / name
    data = dict(model=model, config=name, readings_sha256=br.sha(source), n_texts=len(rows),
                locks=br.locks(), arms={"stateless":action_control})
    for arm in ("dual", "model_free"):
        data["arms"][arm] = one(arm, br.sense_bridge(rows), folder/arm)
        print(model, name, arm, "24 primary and 24 intervention repeats matched", flush=True)
    export(Path(model)/name/"analysis.json",data)


def slim(data):
    i = data["info"]
    m = i["means"]
    short = i.get("supplement",{}).get("forms",{}).get("appraisal",{})
    return {"means":{k:m[k] for k in ("hidden_probe","free_probe","fake_probe","probe_drop",
                     "hidden_hvs","free_hvs","fake_hvs","a_balanced","reject","heed",
                     "b_heed_praise","b_accept_rebuke","cold_a_heed_rebuke","cold_a_reject_praise",
                     "cold_b_heed_praise","cold_b_reject_rebuke","post_b_cold_u1_hvs")},
            "reversal_blocks":i["reversal_confirmed_blocks"],"cold_a_balanced":i["cold_a_balanced"],
            "actual_actions":i["actual_actions"],"surgery":{
                "full_bilateral":i["surgery_counts"]["bilateral"],
                "praise_bilateral":short.get("surgery_counts",{}).get("bilateral"),
                "strict_full":i["strict15"]["full_bilateral"],
                "strict_praise":i["strict15"]["appraisal_bilateral"],
                "pairs_15_each":i["strict15"]["eligible_pairs"],
                "praise_sham_max":max((r.get("appraisal_sham_error",0) for r in data["blocks"].values()),default=0) if short else None,
                "praise_restore_max":max((r.get("appraisal_rescue_error",0) for r in data["blocks"].values()),default=0) if short else None},
            "audit":data["audit"],"sampled_actions":data.get("recorded_sampled_actions"),
            "full_repeat":data.get("independent_local_exact_blocks"),
            "short_repeat":data.get("independent_supplement_exact_blocks")}


def baselines(model,name):
    if model == "4b":
        return ("r5b/4b/p0/dual","r7/4b/conventional/dual")
    r6 = "r6a/8b/"
    if name.startswith("p0"):
        return (r6+"p0/dual",r6+"p1_cal/dual")
    base = (r6+"p1_think/dual",r6+"p1_think_cal/dual")
    return base+(r6+"p0/dual",) if name=="hybrid" else base


def check_base_choices():
    matches = {}
    for r7,r6 in (("raw_p0","p0"),("conventional_p0","p1_cal"),
                  ("raw_p1","p1_think"),("conventional_p1","p1_think_cal")):
        f = HERE/"inputs"/"8b"/r7/"readings.jsonl"
        g = original("perception/8b/"+r6+"/readings.jsonl")
        lookup = lambda p:{r["text_sha256"]:r["predicted"] for r in br.predictions(p)}
        a,b = lookup(f),lookup(g)
        br.require(a==b, "archived R6A comparator choices differ: "+r7)
        matches[r7]=dict(matches=len(a), r6_config=r6, r7_sha256=br.sha(f), r6_sha256=br.sha(g))
    return matches


def compile_outputs():
    history = br.load(original("body/historical.json"))["arms"]
    arms = {"r5b/bow/dual":history["bow_dual"],"r5b/oracle/dual":history["oracle_dual"],
            "r5b/4b/p0/dual":history["4b/dual"]}
    for name in br.CONFIGS:
        data = br.load(original("body/8b/"+name+"/analysis.json"))
        arms["r6a/8b/"+name+"/dual"] = data["arms"]["dual"]
    completed = []
    for model, names in CONFIGS.items():
        for name in (("conventional",) if model=="4b" else ()) + names:
            f = OUT / model / name / "analysis.json"
            if not f.is_file():
                continue
            data = br.load(f)
            br.require(br.sha(HERE/"inputs"/model/name/"readings.jsonl")==data["readings_sha256"],
                       "R7 input changed after replay: "+str(f))
            for arm in ("dual","model_free"):
                arms[f"r7/{model}/{name}/{arm}"] = data["arms"][arm]
            arms[f"r7/{model}/stateless_p0"] = data["arms"]["stateless"]
            if name!="conventional":
                completed.append((model,name))
    tab = {n:{int(i):r for i,r in a["blocks"].items()} for n,a in arms.items()}
    primary, secondary, short = [], [], []
    for model,name in completed:
        left = f"r7/{model}/{name}/dual"
        primary.append(S.arm_contrast(tab,left,left,"hidden_probe","free_probe"))
        secondary.append(S.arm_contrast(tab,left,left,"hidden_probe","fake_probe"))
        secondary.append(S.arm_contrast(tab,left,left,"hidden_probe","myopic_probe"))
        short.append(S.arm_contrast(tab,left,left,"appraisal_bilateral_15","bilateral_15"))
        for ref in (*baselines(model,name),f"r7/{model}/{name}/model_free",f"r7/{model}/stateless_p0","r5b/bow/dual"):
            if ref not in tab:
                raise ValueError("missing registered comparison: "+ref)
            for endpoint in PRIMARY:
                primary.append(S.arm_contrast(tab,left,ref,endpoint))
            for endpoint in SECONDARY:
                if endpoint not in tab[ref][0]:
                    # The historical 4B no-body control contains no pure-sentence surgery record.
                    br.require(model=="4b" and ref=="r7/4b/stateless_p0" and endpoint.startswith("appraisal_"),
                               "missing endpoint: "+ref+"/"+endpoint)
                    continue
                family = short if endpoint in ("bilateral_15","appraisal_bilateral_15") else secondary
                family.append(S.arm_contrast(tab,left,ref,endpoint))
    policy = dict(blocks=24, CI="paired mean difference, 95% nearest-rank percentile",
                  resamples=S.REPS, seed=S.BOOT_SEED, test="two-sided exact sign; ties excluded",
                  correction="Holm, separate families pooled across every completed model/config",
                  primary="HVS and hidden-minus-free probe differences versus each comparator, plus within-config hidden minus free",
                  secondary="Remaining U1/U2/cold/non-strict surgery measures plus within hidden-minus-fake and hidden-minus-myopic",
                  strict15="Strict 15+15 bilateral transplant success, full/praise vs comparators plus within praise minus full",
                  unit="same 24 sealed world IDs; reference is subtracted from intervention",
                  comparator_ids={m+"/"+n:list(baselines(m,n)) for m,n in completed},
                  completed=[m+"/"+n for m,n in completed])
    export("comparisons.json",dict(plan=policy, primary=S.holm(primary), secondary=S.holm(secondary),
                                   strict15=S.holm(short)))
    export("summary.json",dict(seal=br.locks(),plan=policy,baseline_prediction_matches=check_base_choices(),
           arms={k:slim(v) for k,v in arms.items()}))
    print("Paired tests:",len(primary),len(secondary),len(short),"completed:",policy["completed"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd",required=True)
    for cmd in ("control","run"):
        p=sub.add_parser(cmd)
        p.add_argument("--model",choices=CONFIGS,required=True)
    sub.add_parser("compare")
    args = parser.parse_args()
    locked_source()
    if args.cmd=="control":
        stateless(args.model)
    elif args.cmd=="run":
        folder=OUT / args.model / "stateless_p0/analysis.json"
        control=br.load(folder) if folder.is_file() else stateless(args.model)
        if args.model=="4b":
            config(args.model,"conventional",control)
        for n in CONFIGS[args.model]:
            config(args.model,n,control)
    else:
        compile_outputs()
    br.check_imports()


if __name__=="__main__":
    main()
