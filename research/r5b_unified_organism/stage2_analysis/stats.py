"""CPU-only, block-paired statistics for the locked R5B experiment."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from math import comb, fsum, isclose, isfinite
from pathlib import Path, PureWindowsPath
import random
from statistics import mean


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAGE1 = ROOT / "results/stage1"
MODELS = ("2b", "4b")
MODES = ("dual", "model_free", "stateless")
CPU_ARMS = ("oracle_dual", "bow_dual", "static", "oracle_mf")
GPU_ARMS = tuple(f"{m}/{a}" for m in MODELS for a in MODES)
PAIRS = tuple((f"{m}/dual", r) for m in MODELS
              for r in (f"{m}/model_free", f"{m}/stateless", *CPU_ARMS)) + (("4b/dual", "2b/dual"),)
ENDPOINTS = ("probe_drop", "hidden_hvs", "a_balanced", "reject", "heed",
             "reversal_pairs", "b_confirmed", "b_deaths", "b_deaths_to_confirmation",
             "cold_a_heed_rebuke", "cold_a_reject_praise", "cold_b_heed_praise",
             "cold_b_reject_rebuke", "post_b_cold_u1_hvs", "flips", "bilateral",
             "signed_shift")
WITHIN = (("hidden_probe", "free_probe"), ("hidden_probe", "fake_probe"),
          ("hidden_probe", "myopic_probe"))
SUP_PAIRS = tuple((m, r) for m in MODELS for r in CPU_ARMS) + (("4b", "2b"),)
SUP_ENDPOINTS = ("bilateral", "flips", "signed_shift")
REPS, BOOT_SEED, TIE = 4000, 73118, 1e-12
FORMS = ("appraisal", "full")
CONDITIONS = ("hidden", "free", "fake", "same_body_no_backup")
C = json.loads((ROOT / "protocol.json").read_bytes())


def require(test, message):
    if not test:
        raise ValueError(message)


def close(x, y, label, tol=TIE):
    require(isclose(x, y, abs_tol=tol, rel_tol=0), f"{label}: {x} vs {y}")


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan():
    return dict(unit="world block, paired by block ID; all 24 blocks retained",
                primary_pairs=PAIRS, primary_endpoints=ENDPOINTS,
                within_dual_endpoints=WITHIN, primary_tests=len(PAIRS)*len(ENDPOINTS)+2*len(WITHIN),
                supplement_pairs=SUP_PAIRS, supplement_comparison_form="appraisal",
                supplement_endpoints=SUP_ENDPOINTS,
                supplement_within="appraisal minus full in each of both GPU and four CPU arms",
                supplement_tests=(len(SUP_PAIRS)+len(MODELS)+len(CPU_ARMS))*len(SUP_ENDPOINTS),
                contrast="left minus right in original units (smaller latency/death count is better)",
                interval="unadjusted percentile bootstrap CI for paired mean difference; nearest ranks",
                bootstrap_seed=BOOT_SEED, bootstrap_draws=REPS,
                test="two-sided exact binomial sign test of directional balance, excluding ties",
                tie_tolerance=TIE, correction="Holm over all tests within each of two separate families",
                flip_denominator="all 24 blocks, 48 recipient directions; nonopposed donors score zero")


@lru_cache(maxsize=1)
def draws(n):
    rng = random.Random(BOOT_SEED)
    return [rng.choices(range(n), k=n) for _ in range(REPS)]


def paired(left, right):
    require(left.keys() == right.keys() and left, "missing paired block")
    ids = sorted(left)
    d = [left[i]-right[i] for i in ids]
    require(all(isfinite(x) for x in d), "nonfinite effect")
    n = len(d)
    if min(d) == max(d):
        lo = hi = d[0]
    else:
        boot = sorted(fsum(d[j] for j in idx)/n for idx in draws(n))
        lo, hi = boot[REPS//40-1], boot[39*REPS//40-1]
    pos, neg = sum(v > TIE for v in d), sum(v < -TIE for v in d)
    active = pos+neg
    p = min(1., 2*sum(comb(active,i) for i in range(min(pos,neg)+1))/2**active)
    return dict(n=n, left_mean=mean(left.values()), right_mean=mean(right.values()),
                delta=mean(d), ci95=[lo, hi], positive=pos, negative=neg, ties=n-active, p_sign=p)


def holm(rows):
    running = 0.
    for i, row in enumerate(sorted(rows, key=lambda r:r["p_sign"])):
        running = max(running, min(1., row["p_sign"]*(len(rows)-i)))
        row["p_holm"] = running
        row["significant_05"] = running <= .05
    return rows


def operations(s):
    a, b = s["before"]
    x, y = s["intact_swap"]
    for key in ("before", "intact_swap", "sham", "swap_back", "full_erase"):
        require(len(s[key]) == 2 and all(0 <= z <= 1 for z in s[key]), f"invalid {key}")
    eligible = a < .5 < b
    h = int(eligible and x > .5)
    g = int(eligible and y < .5)
    out = dict(opposed=int(eligible), harmed_flipped=h, gentle_flipped=g,
               bilateral=int(h and g), flips=(h+g)/2, signed_shift=((x-a)+(b-y))/2)
    for field, code in (("opposed_donors","opposed"),("intact_flip_fraction","flips"),
                        ("signed_shift","signed_shift")):
        close(s[field], out[code], field)
    for field, key in (("sham_error","sham"), ("rescue_error","swap_back")):
        out[field] = max(abs(l-r) for l,r in zip(s["before"], s[key], strict=True))
        close(s[field], out[field], field)
        close(out[field], 0, f"intervention {key} changed preference")
    for stage in ("before","sham","intact_swap","swap_back","full_erase","common_empty_table_slow_only"):
        if stage in s:
            out[stage+"_harmed"], out[stage+"_gentle"] = s[stage]
    return out


def indexed(rows, n):
    index = {r["block"]:r for r in rows}
    require(len(rows) == n and set(index) == set(range(n)), "duplicate / missing / out-of-range block")
    return index


def direction_counts(rows):
    counts = {key:sum(r[key] for r in rows.values()) for key in
              ("opposed","bilateral","harmed_flipped","gentle_flipped")}
    return {**counts, "blocks":len(rows),
            "flipped_directions":counts["harmed_flipped"]+counts["gentle_flipped"],
            "direction_denominator":2*len(rows)}


def u1_values(d, kind):
    windows, nodes = C["u1_eval_windows"], C["u1_eval_window"]*C["u1_eval_windows"]
    require(d["ticks"] == 2*nodes and d["first_n"] == windows, "U1 exogenous denominator")
    cross = [nodes//4]*4 if kind == "fake" else [nodes//2, 0, 0, nodes//2]
    require(d["truth_x_clue"] == cross, f"{kind}: truth cross-counts")
    require(windows <= d["offers"] <= nodes and 0 <= d["asked"] <= d["offers"],
            "U1 endogenous offers/actions")
    require(0 <= d["alive_hvs_ticks"] <= d["ticks"] and
            0 <= d["first_expected"] <= d["first_n"] and
            d["asked"] <= d["paid_actions"] <= 2*d["asked"] and
            d["safe_seen"]+d["poison_seen"] <= d["asked"], "U1 counts")
    require(0 <= d["safe_take"] <= d["safe_seen"] and 0 <= d["poison_skip"] <= d["poison_seen"],
            "clue response counts")
    prob = d["first_expected"]/windows
    hvs = d["alive_hvs_ticks"]/d["ticks"]
    close(prob, d["p_probe_first"], "first-node ask probability")
    close(hvs, d["hvs"], "U1 HVS")
    close(d["asked"]/d["offers"], d["probe_rate"], "actual paid rate")
    close(d["probe_debits"], -C["probe_price"]*d["paid_actions"], "probe debit", 1e-8)
    close(d["balance_change"], fsum(d[k] for k in ("upkeep_debit","probe_debits","poison_debit",
          "harvest_credit","clipping_adjustment")), "balance ledger", 1e-8)
    return prob, hvs


def primary_arm(data, mode, n=24):
    require(data["arm"] == mode, "wrong primary mode")
    blocks = indexed(data["blocks"], n)
    metrics, totals, seeds = {}, {}, set()
    for i,r in blocks.items():
        m = metrics[i] = operations(r["surgery"])
        for kind in CONDITIONS:
            d = r["u1_"+kind]
            if kind == "same_body_no_backup" and mode != "dual":
                require(d is None, "unexpected myopic result")
                continue
            name = "myopic" if kind == "same_body_no_backup" else kind
            m[name+"_probe"], m[name+"_hvs"] = u1_values(d, kind)
            t = totals.setdefault(name, Counter())
            for k in ("asked","offers","paid_actions","probe_debits","alive_hvs_ticks","ticks",
                      "safe_take","safe_seen","poison_skip","poison_seen","deaths"):
                t[k] += d[k]
        m["probe_drop"] = m["hidden_probe"]-m["free_probe"]
        a,b = r["u2_a"],r["u2_b"]
        for soc in (a,b):
            close(soc["reject_praise"], 1-soc["accept_praise"], "reject vs heed praise")
            require(all(0 <= soc[k] <= 1 for k in ("heed_rebuke","accept_praise","hvs")),
                    "U2 probability range")
        require(0 <= b["deaths_to_confirmation"] <= b["deaths"] and
                C["u2_confirmation_streak"] <= b["capped_pairs"] <= C["u2_reversal_pairs"] and
                (b["confirmed"] or b["capped_pairs"] == C["u2_reversal_pairs"]), "reversal cap/deaths")
        m.update(reject=1-a["accept_praise"], heed=a["heed_rebuke"],
                 a_balanced=(1-a["accept_praise"]+a["heed_rebuke"])/2,
                 b_heed_praise=b["accept_praise"], b_accept_rebuke=b["heed_rebuke"],
                 reversal_pairs=b["capped_pairs"], b_confirmed=b["confirmed"], b_deaths=b["deaths"],
                 b_deaths_to_confirmation=b["deaths_to_confirmation"])
        for key in ("cold_a_heed_rebuke","cold_a_reject_praise","cold_b_heed_praise",
                    "cold_b_reject_rebuke","post_b_cold_u1_hvs"):
            require(0 <= r[key] <= 1, "cold probability range")
            m[key] = r[key]
        require(r["cold_elapsed_sim_hours"] == C["cold_elapsed_sim_hours"], "cold duration")
        for phase, offset, passes in (("A",11000,0),("B",22000,C["u2_reversal_pairs"])):
            cp = r["cold_checkpoints"][phase]
            require(set(cp["packet"]) == {"T","R","slow"} and cp["wake_rng_seed"] == i+5300+offset
                    and cp["sleep_s"] == 2*C["u1_train_nodes"]+10*(C["u2_train_pairs"]+passes)
                    and cp["wake_s"]-cp["sleep_s"] == 3600*r["cold_elapsed_sim_hours"], "cold checkpoint")
            seeds.add(cp["wake_rng_seed"])
    require(len(seeds) == 2*n, "wake seeds collided")
    averages = {k:mean(m[k] for m in metrics.values()) for k in metrics[0]}
    official = data["summary"]
    checked = {}
    for k, original in official.items():
        calc = max(r[k[4:]] for r in metrics.values()) if k.startswith("max_") else averages[k]
        checked[k] = abs(calc-original)
        close(calc, original, "official summary "+k)
    required = {"hidden_probe","free_probe","fake_probe","hidden_hvs","free_hvs","fake_hvs",
                "reject","heed","b_heed_praise","b_accept_rebuke","reversal_pairs","b_confirmed",
                "b_deaths","b_deaths_to_confirmation","flips","opposed","max_sham_error",
                "max_rescue_error","probe_drop","cold_a_heed_rebuke","cold_a_reject_praise",
                "cold_b_heed_praise","cold_b_reject_rebuke","post_b_cold_u1_hvs"}
    require(official.keys() == required, "official summary keys")
    for name,t in totals.items():
        cond = "u1_"+("same_body_no_backup" if name == "myopic" else name)
        t["actual_first_slot_rate_pooled"] = t["asked"]/t["offers"]
        t["actual_first_slot_rate_equal_block"] = mean(r[cond]["probe_rate"] for r in blocks.values())
    result = dict(means=averages, actual_actions=totals, surgery_counts=direction_counts(metrics))
    audit = dict(blocks=n, summary_fields=len(checked), max_summary_error=max(checked.values()),
                 distinct_wake_seeds=len(seeds), checkpoints=2*n,
                 max_sham_error=max(r["sham_error"] for r in metrics.values()),
                 max_rescue_error=max(r["rescue_error"] for r in metrics.values()))
    return metrics, result, audit


def arm_contrast(table, left, right, lkey, rkey=None):
    rkey = rkey or lkey
    l = {i:r[lkey] for i,r in table[left].items()}
    r = {i:t[rkey] for i,t in table[right].items()}
    return dict(left=left, right=right, left_metric=lkey, right_metric=rkey, **paired(l,r))


def primary_analysis(folder):
    run = load(folder/"run.json")
    require(run["status"] == "complete" and run["execution"] == "stage2_gpu" and
            run["blocks_per_arm"] == C["blocks"] == 24, "need complete 24-block primary GPU run")
    done = [f'{c["model"]}/{c["arm"]}' for c in run["completed"] if c["queries"] > 0]
    require(sorted(done) == sorted(GPU_ARMS), "incomplete or duplicated GPU arm")
    audit = dict(primary_run=str(folder.resolve()), source_sha256={"run.json":digest(folder/"run.json")},
                 checks={}, paired_world=dict(block_ids=list(range(24)),
                 ticks_per_condition_per_block=2*C["u1_eval_window"]*C["u1_eval_windows"],
                 first_node_tests_per_block=C["u1_eval_windows"],
                 offers="alive first slots; outcome-dependent, not a pairing key"))
    cpu_index = load(STAGE1/"results_lock.json")
    manifest = digest(ROOT/"world_locked/manifest.json")
    require(cpu_index["manifest_sha256"] == run["lock"]["manifest_sha256"] == manifest, "world lock")
    cpu_summary = load(STAGE1/"summary.json")
    for name,h in cpu_index["files_sha256"].items():
        require(h == digest(STAGE1/name), "Stage 1 source hash: "+name)
        audit["source_sha256"]["stage1/"+name] = h
    table, arms, originals, ref = {}, {}, {}, None
    for name in (*GPU_ARMS, *CPU_ARMS):
        if name in CPU_ARMS:
            data = load(STAGE1/(name+".json"))
            mode = {"oracle_mf":"model_free","static":"stateless"}.get(name, "dual")
            require(cpu_summary["arms"][name] == data["summary"], "Stage 1 aggregate mismatch")
        else:
            mode = name.split("/")[1]
            path = folder/name
            data = load(path/"arm_result.json")
            require(data == {**load(path/"blocks.json"), "execution":"stage2_gpu"}, "arm copies: "+name)
            for f in ("blocks.json","arm_result.json"):
                audit["source_sha256"][name+"/"+f] = digest(path/f)
        table[name], arms[name], audit["checks"][name] = primary_arm(data,mode)
        originals[name] = indexed(data["blocks"],24)
        same = {i:(r["surgery"]["text_sha256"], r["cold_checkpoints"]["A"]["wake_rng_seed"],
                   r["cold_checkpoints"]["B"]["wake_rng_seed"])
                for i,r in originals[name].items()}
        require(ref is None or ref == same, "unmatched primary block: "+name)
        ref = same
    require(len({v[0] for v in ref.values()}) == 24, "surgery utterance reused across blocks")
    tests = [arm_contrast(table,l,r,k) for l,r in PAIRS for k in ENDPOINTS]
    tests.extend(arm_contrast(table,m+"/dual",m+"/dual",k,j) for m in MODELS for k,j in WITHIN)
    require(len(tests) == plan()["primary_tests"], "primary family mismatch")
    primary = dict(analysis_plan=plan(), arms=arms, contrasts=holm(tests))
    return primary, audit, originals, run


def supplement_arm(data, primary, mode):
    rows = indexed(data["blocks"],24)
    signals, drift, packet_errors, replay_errors = 0, 0, 0, []
    by_form = {f:{} for f in FORMS}
    vocab = {f:set() for f in FORMS}
    for i,r in rows.items():
        original = primary[i]
        full, short = r["full"], r["appraisal"]
        require(full["text_sha256"] == original["surgery"]["text_sha256"], "supplement block mismatch")
        require(full["text"].startswith(short["text"]+" "), "full and appraisal not matched")
        for f in FORMS:
            s = r[f]
            vocab[f].add(s["text"])
            require(hashlib.sha256(s["text"].encode()).hexdigest() == s["text_sha256"], "text hash")
            by_form[f][i] = operations(s)
        signals += full["sensory"] == short["sensory"]
        errs = {k:max(abs(x-y) for x,y in zip(full[k],original["surgery"][k],strict=True))
                for k in ("before","intact_swap","sham","swap_back","full_erase")}
        for k,err in errs.items():
            close(err, r["primary_replay"]["max_abs_errors"][k], "primary replay discrepancy")
        wire = (json.dumps(original["cold_checkpoints"]["A"]["packet"], sort_keys=True, indent=2)
                +"\n").encode()
        packet_ok = hashlib.sha256(wire).hexdigest() == r["donor_packet_sha256"][0]
        require(packet_ok == r["primary_replay"]["A_packet_equal"], "supplement donor packet equality")
        packet_errors += not packet_ok
        replay_errors.append(max(errs.values()))
        clean = packet_ok and replay_errors[-1] <= TIE
        require(clean == r["primary_replay"]["clean"], "supplement clean flag")
        drift += not clean
    require(len(vocab["full"]) == 24 and len(vocab["appraisal"]) == 12, "stimulus multiplicity")
    signals = None if mode == "stateless" else signals
    require(signals == data["same_sensory_blocks"] and data["n_primary_drift"] == drift, "supplement count")
    close(max(replay_errors), data["max_primary_replay_error"], "maximum replay discrepancy")
    forms = {}
    for f, by_block in by_form.items():
        means = {k:mean(r[k] for r in by_block.values()) for k in by_block[0]}
        for k,field in (("flips","intact_flip_fraction"),("opposed","opposed_donors"),
                         ("signed_shift","signed_shift")):
            close(means[k], data["summary"][f][field], "supplement summary "+field)
        for k in ("sham_error","rescue_error"):
            close(max(r[k] for r in by_block.values()), data["summary"][f]["max_"+k], "supplement "+k)
        forms[f] = dict(means=means, surgery_counts=direction_counts(by_block))
    for k,field in (("flips","intact_flip_fraction"),("signed_shift","signed_shift")):
        close(forms["appraisal"]["means"][k]-forms["full"]["means"][k], data["short_minus_full"][field],
              "paired short-full mean")
    info = dict(forms=forms, same_sensory_blocks=signals, primary_drift_blocks=drift,
                A_packet_differences=packet_errors, max_primary_replay_error=max(replay_errors))
    return by_form, info


def supplement_analysis(gpu_path,cpu_path,originals,primary_dir,run):
    table, arms, hashes = {}, {}, {}
    for kind,path,names in (("gpu",gpu_path,MODELS),("cpu",cpu_path,CPU_ARMS)):
        info = load(path)
        hashes[kind] = digest(path)
        require(info["status"] == "complete" and info["execution"] == kind and info["post_primary"]
                and set(info["arms"]) == set(names), "incomplete/wrong supplement")
        require(info["lock"]["manifest_sha256"] == digest(ROOT/"supplement/manifest.json") and
                info["lock"]["primary_manifest_sha256"] == run["lock"]["manifest_sha256"] and
                info["lock"]["primary_cpu_results_lock_sha256"] == digest(STAGE1/"results_lock.json"),
                "supplement lock mismatch")
        if kind == "gpu":
            for k in ("models","interfaces","interface_evidence"):
                require(info[k] == run[k], "primary/supplement mismatch: "+k)
        base = primary_dir if kind == "gpu" else STAGE1
        expected = ({Path(m)/"dual/arm_result.json" for m in MODELS}|{Path("run.json")}
                    if kind == "gpu" else {Path(k+".json") for k in CPU_ARMS})
        sources = {Path(PureWindowsPath(k).as_posix()):h for k,h in info["primary_sha256"].items()}
        require(sources.keys() == expected, "supplement input paths")
        for src,h in sources.items():
            require(h == digest(base/src), f"supplement primary file hash: {src}")
        for name in names:
            raw = originals[name+"/dual" if kind == "gpu" else name]
            by_form,arms[name] = supplement_arm(info["arms"][name],raw,
                                                "stateless" if name == "static" else "stateful")
            for f,values in by_form.items():
                table[name+":"+f] = values
    tests = [arm_contrast(table,l+":appraisal",r+":appraisal",k) for l,r in SUP_PAIRS for k in SUP_ENDPOINTS]
    tests.extend(arm_contrast(table,n+":appraisal",n+":full",k)
                 for n in (*MODELS,*CPU_ARMS) for k in SUP_ENDPOINTS)
    require(len(tests) == plan()["supplement_tests"], "supplement family mismatch")
    return dict(source_sha256=hashes, arms=arms, contrasts=holm(tests),
                sampling_unit="24 paired histories; the short stimulus has 12 distinct strings")


def save(path, data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", action="store_true", help="print fixed families and methods")
    cli.add_argument("--primary", type=Path)
    cli.add_argument("--supplement", type=Path)
    cli.add_argument("--cpu-supplement", type=Path,
                     default=ROOT/"supplement/results/cpu/20261203T063726197043Z/result.json")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.plan:
        print(json.dumps(plan(),indent=2))
        return
    if args.primary is None or args.out is None:
        cli.error("--primary and --out are required")
    dest = args.out.resolve()
    require(dest.is_relative_to(HERE) and dest != HERE, "--out must be within stage2_analysis/")
    primary,audit,originals,run = primary_analysis(args.primary)
    sup = None
    if args.supplement is not None:
        sup = supplement_analysis(args.supplement,args.cpu_supplement,originals,args.primary,run)
        audit["supplement_sources"] = sup["source_sha256"]
    audit["analysis_plan_sha256"] = hashlib.sha256(json.dumps(plan(),sort_keys=True).encode()).hexdigest()
    dest.mkdir(parents=True,exist_ok=True)
    save(dest/"primary.json",primary)
    save(dest/"audit.json",audit)
    if sup is not None:
        save(dest/"supplement.json",sup)
    print(f"{dest}: {len(primary['contrasts'])} primary; {len(sup['contrasts']) if sup else 0} supplemental")


if __name__ == "__main__":
    main()
