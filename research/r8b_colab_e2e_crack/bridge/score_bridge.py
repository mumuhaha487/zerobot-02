"""Offline verification, paired bootstrap, and body-swap diagnosis after prediction lock."""
import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pack_bridge import ARMS, HERE, LOCK, R6, SEEDS, blob, sha
sys.dont_write_bytecode = True
sys.path.insert(0, str(R6 / "scripts"))
from score import counts, require, summary
from swap_diagnostic import matched_pairs, world_tally
from pack_bridge import MODELS


def write(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def verify(out):
    cfg, model, pred = [blob(out / (name+".json")) for name in ("protocol","model_lock","predictions_lock")]
    signed = blob(HERE/"input_lock.json")
    require(cfg["input_lock_sha256"] == sha((HERE/"input_lock.json").read_bytes()), "Archive lock mismatch")
    require(cfg["revision"] == signed["model"][cfg["model"]]["revision"], "Backbone not pinned")
    expected = hashlib.sha256(json.dumps({k:v for k,v in cfg.items() if k!="protocol_id"},
                              sort_keys=True).encode()).hexdigest()
    require(cfg["protocol_id"] == expected == model["protocol_id"], "Protocol mismatch")
    require(list(ARMS)==cfg["arms"] and list(SEEDS)==cfg["seeds"], "Wrong arms / seeds")
    require(pred["model_lock_sha256"]==sha((out/"model_lock.json").read_bytes()), "Model lock mismatch")
    require(pred["completed_unix"]>=model["locked_unix"],"Time ordering")
    phase1, phase2 = {"protocol.json"}, {"neutral.json"}
    tags = [(t,a,s,f"{t}_{a}_{s}") for t in ("T1","T3") for a in ARMS for s in SEEDS]
    for t,a,s,tag in tags:
        phase1 |= {f"logs/{t}_{a}_selection.json", f"weights/{tag}.pt", f"logs/{tag}.json"}
        phase2.add(f"predictions/{tag}.json")
    for lock, files in ((model,phase1),(pred,phase2)):
        require(set(lock["sha256"])==files,"Wrong file set")
        for k in files:
            require(sha((out/k).read_bytes()) == lock["sha256"][k],f"Changed {k}")
    ids = {}
    with ZipFile(HERE/"remote.zip") as z:
        require(json.loads(z.read("input_lock.json"))==signed, "Different remote bundle")
        for k,v in signed["sha256"].items():
            require(sha(z.read(k))==v, f"Remote bundle content mismatch: {k}")
        for t in ("T1","T3"):
            rows = [json.loads(x) for x in z.read(f"data/{t}_public.jsonl").splitlines()]
            require(all(set(r)=={"id","text","block","body"} for r in rows),"Blind fields")
            ids[t] = {r["id"]:r["block"] for r in rows}
            require(len(rows)==len(ids[t])=={"T1":192,"T3":384}[t],"Wrong panel size")
    acts, by_id = {}, defaultdict(dict)
    for t,a,s,tag in tags:
        log = blob(out/"logs"/(tag+".json"))
        require(log["protocol_id"]==expected and log["sha256"]==model["sha256"][f"weights/{tag}.pt"],
                "Training receipt mismatch")
        require((log["task"],log["arm"],log["seed"])==(t,a,s), "Misnamed training log")
        require(not set(log["worlds"]) & set(ids[t].values()),"Overlap in train/public worlds")
        sel=blob(out/"logs"/f"{t}_{a}_selection.json")
        require(len(log["history"])==sel["selected_epoch"] and sel["protocol_id"]==expected,"Epoch or CV")
        rows = blob(out/"predictions"/(tag+".json"))
        require(len(rows)==len(ids[t]) and {r["id"]:r["block"] for r in rows}==ids[t],"Incomplete rows")
        dec = {}
        for r in rows:
            u,v = r["logits"]
            require(math.isfinite(u) and math.isfinite(v) and type(r["pred"]) is int and r["pred"]==int(v>u),
                    f"Decision disagrees with logits: {tag}")
            require((r["task"],r["arm"],r["seed"])==(t,a,s), "Misnamed prediction")
            if a!="text":
                require(r["kv_extra"] == (4 if a=="fixed" else 0),"Unexpected position count")
            else:
                require(r["kv_extra"]>0,"Missing textual body")
            dec[r["id"]] = r["pred"]
            by_id[r["id"]][f"{a}_{s}"] = dict(pred=r["pred"], logits=[u,v], kv_extra=r["kv_extra"])
        acts[t,a,s]=dec
    neutral=blob(out/"neutral.json")
    require(neutral["checkpoint_sha256"]==model["sha256"]["weights/T3_m2_pair_101.pt"],"Neutral checkpoint")
    require(neutral["n"]==669 and len(neutral["sentences"])==40,"Incorrect neutral panel")
    require(sum(len(s["arms"]["m2"]) for s in neutral["sentences"])==669,"Missing neutral positions")
    checked=defaultdict(list)
    for sentence in neutral["sentences"]:
        kk=sentence["corpus"],sentence["lang"]
        positions=sentence["arms"]["m2"]
        require(len(positions)==len(sentence["ids"])-1,"Misaligned neutral rows")
        checked[kk].extend(positions)
    unequal=0
    for (name,lang),items in checked.items():
        summary0=neutral["summary"][name][lang]["m2"]
        n=len(items)
        mean=lambda k: math.fsum(q[k] for q in items)/n
        kl=mean("kl_nats")
        delta=math.exp(mean("nll"))-math.exp(mean("base_nll"))
        bad=sum(q["unequal_logits"] for q in items)
        require(n==summary0["n_targets"] and math.isclose(kl,summary0["kl_nats"],abs_tol=1e-12)
                and math.isclose(delta,summary0["delta_ppl"],abs_tol=1e-9) and bad==summary0["unequal_logits"],
                "Neutral summary mismatch")
        unequal+=bad
    require((unequal==0)==neutral["m2_all_scored_logits_equal"],"Neutral full-vocabulary mismatch")
    receipt=dict(model=cfg["model"],revision=cfg["revision"],model_lock_sha256=pred["model_lock_sha256"],
        verified_weights=len(tags), verified_decisions=sum(len(v) for v in acts.values()),
        neutral_positions=neutral["n"], exact_neutral_logits=neutral["m2_all_scored_logits_equal"])
    return cfg, ids, acts, by_id, receipt


def score(out):
    cfg, ids, acts, by_id, receipt = verify(out)
    draws=np.random.default_rng(66024).integers(0,24,(10000,24))
    report=dict(verification=receipt, bootstrap=dict(unit="world",n=10000,seed=66024,paired=True,
                training_seeds_held_fixed=list(SEEDS)),tasks={})
    joined=[]
    for t in ("T1","T3"):
        # Gold is consulted only after verifying all arms and both blind output panels.
        path=LOCK/f"{t}_test.json"
        require(sha(path.read_bytes())==blob(LOCK/"manifest.json")["files"]["benchmark_locked/"+path.name],"Gold lock")
        rows=blob(path)
        require({r["id"]:r["block"] for r in rows}==ids[t],"Gold row IDs")
        worlds=matched_pairs(rows)
        require(len(worlds)==24,"Expected 24 held-out worlds")
        task=report["tasks"][t]=dict(arms={}, paired_differences={},historical_ce_replication={})
        est, obs={},{}
        for r in rows:
            joined.append({k:r[k] for k in ("task","id","block","pair","text","body","label","utilities")}
                          | {"predictions":by_id[r["id"]]})
        for a in ARMS:
            arm=task["arms"][a]=dict(swap_counts_by_seed={})
            values=defaultdict(list)
            for s in SEEDS:
                preds=acts[t,a,s]
                if a=="m2_legacy_ce":
                    hist=R6/"results"/MODELS[cfg["model"]]
                    hp=hist/"predictions"/f"{t}_m2_{s}.jsonl"
                    hh=sha(hp.read_bytes())
                    require(hh==blob(hist/"timing"/f"{t}_m2_{s}.json")["predictions_sha256"],
                            "Historical prediction checksum")
                    old={v["id"]:v["pred"] for v in map(json.loads,hp.read_bytes().splitlines())}
                    require(old.keys()==preds.keys(),"Different historical benchmark rows")
                    task["historical_ce_replication"][s]=dict(
                        trials=len(old),identical=sum(old[k]==preds[k] for k in old),
                        historical_hvs=sum(r["utilities"][old[r["id"]]] for r in rows)/len(rows),
                        rerun_hvs=sum(r["utilities"][preds[r["id"]]] for r in rows)/len(rows),
                        historical_prediction_sha256=hh)
                acc=defaultdict(list)
                tally=defaultdict(int)
                hard=dict(exact=0,reverse=0,same_decision=0,margin_in_right_direction=0,
                          margin_in_wrong_direction=0,tied_margin=0)
                for key in sorted(worlds):
                    pairs=worlds[key]
                    row=[r for p in pairs for r in p]
                    b=counts(row,preds)
                    orig,swapped,n,cc=world_tally(pairs,preds)
                    b["swapped_hvs"]=[swapped,n]
                    b["original_minus_swapped"]=[orig-swapped,n]
                    for k,v in cc.items():
                        tally[k]+=v
                    for p,q in pairs:
                        if t!="T3" or p["label"]==q["label"] or not all(
                            (u>=.5)==(v>=.5) for u,v in zip(p["body"],q["body"],strict=True)):
                            continue
                        u,v=(by_id[r["id"]][f"{a}_{s}"] for r in (p,q))
                        gap=lambda x: x["logits"][1]-x["logits"][0]
                        signed=(2*p["label"]-1)*(gap(u)-gap(v))
                        hard["margin_in_right_direction" if signed>0 else
                             "margin_in_wrong_direction" if signed<0 else "tied_margin"]+=1
                        hard["same_decision" if u["pred"]==v["pred"] else
                             "exact" if u["pred"]==p["label"] else "reverse"]+=1
                    for k,v in b.items():
                        acc[k].append(v)
                for k,x in acc.items():
                    if sum(d for n,d in x):
                        values[k].append(x)
                arm["swap_counts_by_seed"][s]=dict(tally)
                if t=="T3":
                    require(hard["exact"]+hard["reverse"]+hard["same_decision"]==54,"Hard subset")
                    arm.setdefault("hard_pair_diagnosis",{})[s]=hard
                if a in ("fixed","none"):
                    require(not sum(tally[k] for k in ("correct_direction","reverse_direction","false_flip")),
                            f"Body-blind control changed decision: {t}/{a}/{s}")
            for k,v in values.items():
                v=np.array(v,dtype=float)
                num,den=v.sum(axis=1).T
                if k in ("false_flip","should_correct"):
                    require((den==(48 if t=="T1" else 96)).all(), "Wrong count of pairs")
                if k=="collision_exact":
                    require((den==54).all(), "Wrong T3 hard panel")
                boot=v[:,draws,:].sum(axis=2)
                with np.errstate(invalid="ignore"):
                    estimate=(boot[:,:,0]/boot[:,:,1]).mean(axis=0)
                direct=num/den
                arm[k]=dict(**summary(estimate,direct), numerator_by_seed=num.tolist(), denominator=int(den[0]))
                est[a,k],obs[a,k]=estimate,direct
        for a in ARMS[1:]:
            sub=task["paired_differences"][f"m2_pair-{a}"]={}
            for k in ("hvs","accuracy","should_correct","false_flip","original_minus_swapped",
                      *(("collision_trial","collision_exact") if t=="T3" else ())):
                sub[k]=summary(est["m2_pair",k]-est[a,k], obs["m2_pair",k]-obs[a,k])
    write(out/"statistics.json",report)
    write(out/"trial_predictions.json",joined)
    write(out/"local_verification.json",dict(**receipt,statistics_sha256=sha((out/"statistics.json").read_bytes()),
        joined_rows=len(joined), joined_sha256=sha((out/"trial_predictions.json").read_bytes())))
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    args=p.parse_args()
    target=args.results.resolve()
    if not target.is_relative_to(HERE.parent):
        raise ValueError("Output must be inside Round 8B")
    print(json.dumps(score(target)["verification"],indent=2))
