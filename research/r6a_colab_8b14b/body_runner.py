"""Local CPU replay of frozen R5B bodies. See CLI help for the input contract."""

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUT = HERE / "body"
R5 = HERE.parent / "r5b_unified_organism"
RUN = "20261203T065948516835Z"
PRIMARY = R5 / "results/stage2_gpu" / RUN
GPU_SUP = R5 / "supplement/results/gpu/20261203T082043615001Z/result.json"
CPU_SUP = R5 / "supplement/results/cpu/20261203T063726197043Z/result.json"
CAPTURE = R5 / "stage2_diagnostic/results/gpu/20261203T083849124335Z"
STAGE1 = R5 / "results/stage1"
for folder in (R5, R5 / "stage2_diagnostic", R5 / "stage2_analysis"):
    sys.path.insert(0, str(folder))

from cpu_guard import check_imports
import experiment as e
from run_stage1 import make as make_stage1
from stage2_diagnostic import items
from stage2_diagnostic.replay import ReadOnlyBridge
from stage2_analysis import stats
from supplement import probe

CONFIGS = ("p0", "p1_cal", "p1_think", "p1_think_cal")
MODES = ("dual", "model_free", "stateless")
N = 24


def require(cond, message):
    if not cond:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    require(OUT.resolve() in path.resolve().parents, f"output outside body/: {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def lines(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def finite(scores, n):
    return isinstance(scores, list) and len(scores) == n and all(
        type(s) in (float, int) and math.isfinite(s) for s in scores)


@lru_cache(maxsize=1)
def inventory():
    rows = items.inventory()
    require(len(rows) == len({r["text_sha256"] for r in rows}) == 1776, "locked text inventory")
    return {r["text_sha256"]: r for r in rows}


def predictions(path):
    reference = inventory()
    seen, output = set(), []
    for line in lines(path):
        key = line["text_sha256"]
        require(key in reference and key not in seen, f"duplicate or unknown text hash: {key}")
        seen.add(key)
        item = reference[key]
        require(all(line[k] == v for k, v in item.items() if k in line), "metadata mismatch: "+key)
        logits = line["five_logits"]
        require(finite(logits, 5), "bad five_logits: "+key)
        pred = max(range(5), key=logits.__getitem__)
        require("predicted" not in line or type(line["predicted"]) is int and line["predicted"] == pred,
                "prediction disagrees with scores: "+key)
        output.append({**item, "predicted":pred})
    require(seen == reference.keys(), f"missing {len(reference)-len(seen)} readings")
    return output


def perception(rows):
    groups = {"holdout/primary": [r for r in rows if r["split"] == "holdout" and r["kind"] != "appraisal"]}
    for split in ("train","holdout"):
        for kind in ("scene","clue","free","social","appraisal"):
            selected = [r for r in rows if (r["split"],r["kind"]) == (split,kind)]
            if selected:
                groups[f"{split}/{kind}"] = selected
    output = {}
    for name, group in groups.items():
        # The locked helper requires timing for a separate field. No timing is
        # estimated here: score only the confusion and paired correctness.
        confusion = [[0]*5 for _ in range(5)]
        pairs = {}
        for row in group:
            y, pred = row["truth"], row["predicted"]
            confusion[y][pred] += 1
            if row["pair_id"] is not None:
                pairs.setdefault(row["pair_id"], []).append(y == pred)
        require(all(len(pair) == 2 for pair in pairs.values()), "incomplete opposition pair")
        correct = sum(confusion[i][i] for i in range(5))
        output[name] = dict(n=len(group), n_correct=correct, accuracy=correct/len(group),
                            pairs=len(pairs), both_correct=sum(all(pair) for pair in pairs.values()),
                            confusion=confusion)
    return output


def sense_bridge(rows):
    return ReadOnlyBridge({r["text"]:r["predicted"] for r in rows})


class Actions:
    """Exact R5B physical-action softmax; no channel labels enter this control."""

    def __init__(self, path):
        self.mapping = {}
        reference = inventory()
        for row in lines(path):
            key = row["text_sha256"]
            allowed, h = tuple(row["allowed"]), row["horizon"]
            require(key in reference and all(type(a) is int for a in allowed)
                    and allowed in (e.TWO,e.ALL) and type(h) is int and h in (1,2), "bad action key")
            target = (reference[key]["text"], allowed, h)
            scores = row["logits"]
            require(target not in self.mapping and finite(scores,len(allowed)), "bad logits or duplicate action key")
            peak = max(scores)
            weights = [math.exp(s-peak) for s in scores]
            total = sum(weights)
            p = [0.] * 3
            for a, w in zip(allowed,weights):
                p[a] = w / total
            self.mapping[target] = tuple(p)
        for item in reference.values():
            kind = item["kind"]
            allowed = e.TWO if kind in ("social","appraisal") else e.ALL
            # Pure-sentence stateless supplement needs only its locked holdout positive subset.
            if kind != "appraisal" or (item["split"] == "holdout" and item["truth"] == 3):
                require((item["text"],allowed,1 if kind == "clue" else 2) in self.mapping,
                        "missing action: "+item["text_sha256"])

    def action_probs_at(self, text, allowed, horizon):
        return self.mapping[text,tuple(allowed),horizon]

    def action_probs(self, text, allowed):
        return self.action_probs_at(text, allowed, 2)

    def reset(self):
        pass


@contextmanager
def trace_samples(path):
    """Observe sampled actions after the locked sampler returns, without extra RNG draws."""
    require(OUT.resolve() in path.resolve().parents, "trace destination outside body/")
    path.parent.mkdir(parents=True, exist_ok=True)
    orig_sample, orig_u1 = e.sample, e.u1
    counters = Counter()
    u1_call = None
    count = 0
    ids = {r["text"]:key for key,r in inventory().items()}
    def u1(body, bridge, block, **kwargs):
        nonlocal u1_call
        counters[block] += 1
        u1_call = counters[block]
        return orig_u1(body,bridge,block,**kwargs)

    temporary = path.with_suffix(".partial")
    with gzip.open(temporary,"wt",encoding="utf-8",compresslevel=1) as dst:
        def sampled(p, allowed, coin):
            nonlocal count
            action = orig_sample(p,allowed,coin)
            frame = sys._getframe(1)
            at = frame.f_locals
            name = frame.f_code.co_name
            if name == "u1":
                context = dict(trial="u1", visit=u1_call, train=at["train"], fake=at["fake"],
                               free=at["free"], myopic=at["myopic"], window=at["_"],
                               node=at["pos"], slot=at["slot"], safe=at["safe"],
                               perceived_sign=at["perceived_sign"], text_sha256=ids[at["text"]])
            elif name == "social_life":
                context = dict(trial="u2",phase=at["phase"],pair=at["r"],praise=at["praise"],
                               event=at["event"],text_sha256=ids[at["tx"]])
            else:
                raise RuntimeError("unknown locked sampler call: "+name)
            record = dict(block=at["block"], **context, energy_before=at["energy"],
                          allowed=allowed, action_probabilities=p, draw=coin, selected=action)
            dst.write(json.dumps(record, separators=(",",":"), allow_nan=False)+"\n")
            count += 1
            return action
        e.sample, e.u1 = sampled, u1
        try:
            yield
        finally:
            e.sample, e.u1 = orig_sample, orig_u1
    require(count > 0, "empty action trace")
    temporary.replace(path)


@lru_cache(maxsize=1)
def locks():
    delivery = load(R5 / "stage2_handoff" / RUN / "delivery_lock.json")
    protocol = probe.seal()
    require(delivery["protocol"]["manifest_sha256"] == protocol["primary_manifest_sha256"], "primary lock")
    stage1 = load(STAGE1 / "results_lock.json")
    require(sha(STAGE1/"results_lock.json") == delivery["stage1_results_lock"], "stage 1 lock")
    for name, digest in stage1["files_sha256"].items():
        require(sha(STAGE1/name) == digest, "stage 1: "+name)
    checked = []
    for prefix in ("stage2_analysis/stats.py","stage2_analysis/"+RUN+"/primary.json",
                   "stage2_diagnostic/items.py","stage2_diagnostic/replay.py",
                   "results/stage2_gpu/"+RUN, "stage2_diagnostic/results/gpu/"+CAPTURE.name,
                   GPU_SUP.relative_to(R5).as_posix()):
        for name,digest in delivery["sha256"].items():
            if name.startswith(prefix) and not name.endswith(".log"):
                require(sha(R5/name) == digest, "stage 2: "+name)
                checked.append(name)
    require(load(CPU_SUP)["lock"] == load(GPU_SUP)["lock"] == protocol, "supplement evidence lock")
    return dict(primary=probe.verify_lock(),supplement_sha256=protocol["manifest_sha256"],
                stage1_results_sha256=delivery["stage1_results_lock"],checked_stage2=checked)


def arm_info(arm, mode, sup=None, bridge=None):
    metrics, info, audit = stats.primary_arm(arm,mode)
    primary = stats.indexed(arm["blocks"],N)
    detail = {}
    for block, b in primary.items():
        counts = b["surgery"]["donor_slow_scalars"]
        qualified = counts == [15,15]
        metrics[block]["bilateral_15"] = int(qualified and metrics[block]["bilateral"])
        detail[block] = dict(slow_scalars=counts,both_donors_15=qualified,
                             full_bilateral=metrics[block]["bilateral"],full_strict=metrics[block]["bilateral_15"])
    if sup is not None:
        require(bridge is not None,"strict pure-praise audit needs the frozen developmental bridge")
        forms, sup_info = stats.supplement_arm(sup,primary,
                                               "stateless" if mode == "stateless" else "stateful")
        info["supplement"] = sup_info
        supplemental = stats.indexed(sup["blocks"],N)
        for i,val in metrics.items():
            for k in (*stats.SUP_ENDPOINTS, "opposed", "sham_error", "rescue_error"):
                val["appraisal_"+k] = forms["appraisal"][i][k]
            # Reconstruct both actual donors of the short sentence, independently
            # of the primary count. Their archived hashes bind both histories.
            donors,_ = probe.grow(mode,bridge,i)
            packets = [x.export_persistent() for x in donors]
            hashes = [probe.sha(probe.wire(packet)) for packet in packets]
            n = [sum(len(w) for _,w in packet["slow"]) for packet in packets]
            require(hashes == supplemental[i]["donor_packet_sha256"] and n == detail[i]["slow_scalars"],
                    f"primary and pure-praise slow-donor identities diverged: {mode}/{i}")
            val["appraisal_bilateral_15"] = int(n == [15,15] and val["appraisal_bilateral"])
            detail[i].update(appraisal_bilateral=val["appraisal_bilateral"],
                             appraisal_strict=val["appraisal_bilateral_15"],appraisal_donor_sha256=hashes)
    info["strict15"] = dict(denominator=N,eligible_pairs=sum(r["both_donors_15"] for r in detail.values()),
                            full_bilateral=sum(r["full_strict"] for r in detail.values()),
                            appraisal_bilateral=sum(r["appraisal_strict"] for r in detail.values()) if sup is not None else None,
                            by_block=detail)
    counts = [k for b in arm["blocks"] for k in b["surgery"]["donor_slow_scalars"]]
    info["slow_scalars_per_donor_histogram"] = dict(Counter(counts))
    info["reversal_confirmed_blocks"] = sum(r["b_confirmed"] for r in metrics.values())
    info["cold_a_balanced"] = (info["means"]["cold_a_reject_praise"]+info["means"]["cold_a_heed_rebuke"])/2
    return dict(info=info,audit=audit,blocks=metrics)


def historical():
    locks()
    sup_gpu = load(GPU_SUP)["arms"]
    sup_cpu = load(CPU_SUP)["arms"]
    result = {}
    for m in ("2b","4b"):
        for mode in MODES:
            raw = load(PRIMARY/m/mode/"arm_result.json")
            bridge = sense_bridge(predictions(CAPTURE/m/"readings.jsonl")) if mode == "dual" else None
            result[m+"/"+mode] = arm_info(raw, mode, sup_gpu[m] if mode == "dual" else None, bridge)
    for name in stats.CPU_ARMS:
        raw = load(STAGE1/(name+".json"))
        mode,bridge = make_stage1(name)
        result[name] = arm_info(raw,mode,sup_cpu[name],bridge)
    return dict(locks=locks(), evidence_origin="locked R5B historical GPU and stage 1 CPU records",
                arms=result, perception={m:perception(predictions(CAPTURE/m/"readings.jsonl")) for m in ("2b","4b")})


def regression():
    """Historical 4B needs no GPU. Compare complete states and action probabilities."""
    history = historical()
    save(OUT/"historical.json",history)
    rows = predictions(CAPTURE/"4b"/"readings.jsonl")
    summary = {}
    for model in ("2b","4b"):
        archived = load(CAPTURE/model/"metrics.json")
        for name,vals in history["perception"][model].items():
            require(all(v == archived[name][k] for k,v in vals.items() if k != "accuracy")
                    and math.isclose(vals["accuracy"],archived[name]["accuracy"],abs_tol=1e-15),
                    "historical sensory score mismatch: "+model+"/"+name)
    for mode in ("dual","model_free"):
        out = OUT/"regression_4b"/mode
        measured = run_one(mode,sense_bridge(rows),out)
        result = load(out/"primary.json")
        prev = load(PRIMARY/"4b"/mode/"arm_result.json")
        require(canonical(result) == canonical({k:prev[k] for k in result}), "4B block/arm mismatch: "+mode)
        summary[mode] = dict(exact_blocks=N, arm_and_summary_exact=True,
                             state_sha256=hashlib.sha256(canonical(result).encode()).hexdigest(),
                             independent_local_exact_blocks=measured["independent_local_exact_blocks"],
                             recorded_sampled_actions=measured["recorded_sampled_actions"])
        if mode == "dual":
            measure = load(out/"pure_praise.json")
            original = load(GPU_SUP)["arms"]["4b"]
            require(canonical(measure) == canonical(original), "4B pure-praise supplement diverged")
            summary[mode]["supplement_exact_blocks"] = N
        print("R5B 4B matched:",mode,flush=True)
    summary["historical_stateless"] = dict(
        source="recorded R5B arm; individual action logits not present in the archive",
        audit=history["arms"]["4b/stateless"]["audit"],
        paired_dual_minus_stateless={k: stats.arm_contrast(
            {name:history["arms"][name]["blocks"] for name in ("4b/dual","4b/stateless")},
            "4b/dual","4b/stateless",k) for k in stats.ENDPOINTS})
    old_tests = load(R5/"stage2_analysis"/RUN/"primary.json")["contrasts"]
    paired = summary["historical_stateless"]["paired_dual_minus_stateless"]
    published = {r["left_metric"]:r for r in old_tests
                 if (r["left"],r["right"]) == ("4b/dual","4b/stateless")}
    require(published.keys() == paired.keys(), "historical action-control endpoint coverage")
    for k,test in paired.items():
        require(all(v == published[k][field] for field,v in test.items()),
                "historical action-control contrast mismatch: "+k)
        test["p_holm_historical_family"] = published[k]["p_holm"]
    summary["historical_stateless"]["exact_archived_contrasts"] = len(paired)
    oracle = e.run_arm("dual",probe.AppraisalOracle())
    prev = load(STAGE1/"oracle_dual.json")
    require(canonical(oracle) == canonical({k:prev[k] for k in oracle}), "stage 1 oracle mismatch")
    summary["stage1_oracle_dual"] = dict(exact_blocks=N, arm_and_summary_exact=True)
    save(OUT/"regression_4b.json",dict(status="passed",results=summary,
         historical_capture_sha256=sha(CAPTURE/"4b"/"readings.jsonl"), locks=locks()))


def validate_replay(mode, bridge, result):
    replay = e.run_arm(mode,bridge)
    require(canonical(replay) == canonical(result), "second independent local run diverged: "+mode)


def run_one(mode, bridge, folder):
    # Store every sampled action, plus complete R5B checkpoints and deterministic interventions.
    with trace_samples(folder/"trials.jsonl.gz"):
        main = e.run_arm(mode,bridge)
    validate_replay(mode,bridge,main)
    supp = probe.measure(mode,bridge,main)
    derived = arm_info(main,mode,supp,bridge)
    require(derived["audit"]["max_sham_error"] == derived["audit"]["max_rescue_error"] == 0 and
            supp["summary"]["appraisal"]["max_sham_error"] == supp["summary"]["appraisal"]["max_rescue_error"] == 0,
            "nonzero sham or swap-back drift")
    save(folder/"primary.json",main)
    save(folder/"pure_praise.json",supp)
    derived["independent_local_exact_blocks"] = 24
    with gzip.open(folder/"trials.jsonl.gz","rt",encoding="utf-8") as trace:
        derived["recorded_sampled_actions"] = sum(1 for _ in trace)
    return derived


def run_model(args):
    folder = args.input.resolve()
    base = OUT/args.model
    action_file = folder/"actions.jsonl"
    actions = Actions(action_file)
    ctl = run_one("stateless", actions,base/"stateless_p0")
    save(base/"stateless_p0"/"analysis.json",ctl)
    for cfg in args.config or CONFIGS:
        root = base/cfg
        source = folder/cfg/"readings.jsonl"
        rows = predictions(source)
        output = dict(model=args.model,config=cfg,evidence_origin="supplied inference files",
                      readings_sha256=sha(source),actions_p0_sha256=sha(action_file),n_texts=len(rows),
                      perception=perception(rows),arms={"stateless":ctl},locks=locks())
        for mode in ("dual","model_free"):
            output["arms"][mode] = run_one(mode,sense_bridge(rows),root/mode)
            print(args.model,cfg,mode,"24 blocks and full repeat matched",flush=True)
        save(root/"analysis.json",output)
    compare()


def compare():
    old = historical()
    save(OUT/"historical.json",old)
    current = {}
    for model in ("8b","14b"):
        for cfg in CONFIGS:
            path = OUT/model/cfg/"analysis.json"
            if path.is_file():
                current[model,cfg] = load(path)["arms"]
    if not current:
        return
    primary, supplement, strict = [], [], []
    for (m,cfg), arms in current.items():
        left = m+"/"+cfg+"/dual"
        controls = {m+"/"+cfg+"/model_free":arms["model_free"],m+"/p0/stateless":arms["stateless"],
                    **{k:old["arms"][k] for k in ("2b/dual","4b/dual",*stats.CPU_ARMS)}}
        if cfg != "p0" and (m,"p0") in current:
            controls[m+"/p0/dual"] = current[m,"p0"]["dual"]
        if m == "14b" and ("8b",cfg) in current:
            controls["8b/"+cfg+"/dual"] = current["8b",cfg]["dual"]
        sources = {left:arms["dual"], **controls}
        tab = {name:{int(i):v for i,v in data["blocks"].items()} for name,data in sources.items()}
        for ref in controls:
            primary.extend(stats.arm_contrast(tab,left,ref,k) for k in stats.ENDPOINTS)
            strict.append(stats.arm_contrast(tab,left,ref,"bilateral_15"))
            if "appraisal_bilateral" in tab[ref][0]:
                supplement.extend(stats.arm_contrast(tab,left,ref,"appraisal_"+k) for k in stats.SUP_ENDPOINTS)
                strict.append(stats.arm_contrast(tab,left,ref,"appraisal_bilateral_15"))
        primary.extend(stats.arm_contrast(tab,left,left,k,j) for k,j in stats.WITHIN)
        supplement.extend(stats.arm_contrast(tab,left,left,"appraisal_"+k,k) for k in stats.SUP_ENDPOINTS)
        strict.append(stats.arm_contrast(tab,left,left,"appraisal_bilateral_15","bilateral_15"))
    save(OUT/"comparisons.json",dict(bootstrap=dict(seed=stats.BOOT_SEED,draws=stats.REPS,blocks=N,
         interval="paired percentile CI95, nearest ranks",test="two-sided exact sign, Holm per family",
         families="all completed configurations and comparisons in this file",
         configs_complete=[list(key) for key in current]),primary=stats.holm(primary),
         supplement=stats.holm(supplement),strict15=stats.holm(strict)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd",required=True)
    commands.add_parser("regression",help="verify locked stage 1 oracle, real historical 4B bodies and surgery")
    commands.add_parser("compare",help="summarize locked baselines and pair all completed R6A conditions")
    run = commands.add_parser("run",help="run dual/model_free/stateless, supplementary surgery and double CPU replay")
    run.add_argument("--model",required=True, choices=("8b","14b"))
    run.add_argument("--input",required=True,type=Path,help="model folder with actions.jsonl and CONFIG/readings.jsonl")
    run.add_argument("--config",action="append",choices=CONFIGS,help="repeatable; defaults to all four")
    args = parser.parse_args()
    locks()
    check_imports()
    if args.cmd == "regression":
        regression()
    elif args.cmd == "run":
        run_model(args)
    else:
        compare()
    check_imports()


if __name__ == "__main__":
    main()
