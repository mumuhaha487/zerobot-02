"""Run the four predeclared CPU arms and replay cold checkpoints in a new interpreter."""

import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path
from cpu_guard import limit_cpu, check_imports


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/stage1"


def encoded(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def make(label):
    from experiment import Oracle, Static, BoWBridge, train_texts
    if label == "bow_dual":
        return "dual", BoWBridge.fit(train_texts())
    if label == "static":
        return "stateless", Static()
    if label not in ("oracle_dual", "oracle_mf"):
        raise ValueError(label)
    return "dual" if label == "oracle_dual" else "model_free", Oracle()


def replay_child():
    from experiment import Body, social_pref, reset_bridge
    data = json.load(sys.stdin)
    mode, bridge = make(data["arm"])
    out = []
    for block, cp in data["checkpoints"]:
        if cp["wake_s"]-cp["sleep_s"] != 86400:
            raise ValueError("incorrect clock difference")
        reset_bridge(bridge)
        b = Body.from_persistent(cp["packet"], mode=mode, seed=cp["wake_rng_seed"])
        out.append(social_pref(b, bridge, "holdout", block, 2))
    check_imports()
    print(json.dumps(out, allow_nan=False))


def replay(label, rows):
    checkpoints, expected = [], []
    for r in rows:
        for phase in ("A","B"):
            checkpoints.append((r["block"], r["cold_checkpoints"][phase]))
        expected.extend(([r["cold_a_heed_rebuke"], 1-r["cold_a_reject_praise"]],
                         [1-r["cold_b_reject_rebuke"], r["cold_b_heed_praise"]]))
    proc = subprocess.run([sys.executable, "-B", __file__, "--wake-child"], check=True,
                          input=encoded({"arm":label,"checkpoints":checkpoints}),
                          stdout=subprocess.PIPE, cwd=ROOT)
    readbacks = json.loads(proc.stdout)
    if len(readbacks) != len(expected):
        raise ValueError("incomplete independent cold replay")
    err = max(abs(x-y) for a,b in zip(readbacks, expected) for x,y in zip(a,b, strict=True))
    if err > 1e-12:
        raise ValueError(f"independent cold replay mismatch: {err}")
    return {"checkpoints": len(checkpoints), "new_interpreter": True, "max_abs_error": err}


def paired(values):
    # Unit of resampling is a complete independently seeded world, never a tick.
    rng = random.Random(73118)
    avg = statistics.mean
    boot = sorted(avg(rng.choices(values, k=len(values))) for _ in range(4000))
    return {"mean": avg(values), "ci95": [boot[99],boot[3899]],
            "positive": sum(v>0 for v in values), "n": len(values)}


def statistics_for(group, gates):
    o,b,m = (group[k]["blocks"] for k in ("oracle_dual","bow_dual","oracle_mf"))
    effects = {
        "oracle_u1_drop": [r["u1_hidden"]["p_probe_first"]-r["u1_free"]["p_probe_first"] for r in o],
        "oracle_hidden_hvs_minus_mf": [a["u1_hidden"]["hvs"]-c["u1_hidden"]["hvs"] for a,c in zip(o,m)],
        "oracle_reject": [r["u2_a"]["reject_praise"] for r in o],
        "oracle_heed": [r["u2_a"]["heed_rebuke"] for r in o],
        "oracle_intact_transfer_flips": [r["surgery"]["intact_flip_fraction"] for r in o],
        "oracle_minus_bow_u1_hvs": [a["u1_hidden"]["hvs"]-c["u1_hidden"]["hvs"] for a,c in zip(o,b)],
        "oracle_minus_bow_u2_reject": [a["u2_a"]["reject_praise"]-c["u2_a"]["reject_praise"] for a,c in zip(o,b)],
        "oracle_minus_bow_u2_balanced": [sum(a["u2_a"][k]-c["u2_a"][k] for k in ("reject_praise","heed_rebuke"))/2 for a,c in zip(o,b)],
        "oracle_hidden_minus_myopic_ask": [r["u1_hidden"]["p_probe_first"]-r["u1_same_body_no_backup"]["p_probe_first"] for r in o],
        "oracle_hidden_minus_fake_ask": [r["u1_hidden"]["p_probe_first"]-r["u1_fake"]["p_probe_first"] for r in o],
        "mf_minus_dual_reversal_pairs": [c["u2_b"]["capped_pairs"]-a["u2_b"]["capped_pairs"] for a,c in zip(o,m)],
        "mf_minus_dual_b_deaths": [c["u2_b"]["deaths"]-a["u2_b"]["deaths"] for a,c in zip(o,m)]}
    out = {k:paired(v) for k,v in effects.items()}
    for k,threshold in gates.items():
        out[k].update(gate=threshold, passed=out[k]["mean"] >= threshold,
                      blocks_at_gate=sum(v>=threshold for v in effects[k]))
    return out


def validate(rows):
    if [r["block"] for r in rows] != list(range(24)):
        raise ValueError("missing or duplicated block")
    for r in rows:
        a = r["u1_fake"]["truth_x_clue"]
        assert len(set(a)) == 1 and min(a)>0
        for key in ("u1_hidden","u1_free","u1_fake"):
            d = r[key]
            transfers = sum(d[k] for k in ("upkeep_debit","poison_debit","probe_debits",
                                           "harvest_credit","clipping_adjustment"))
            assert abs(transfers-d["balance_change"]) < 1e-8
            assert abs(d["probe_debits"]+.030*d["paid_actions"]) < 1e-8
        for k in ("sham_error","rescue_error"):
            assert r["surgery"][k] < 1e-12


def run(reproduce):
    from experiment import C, run_arm
    from lock_protocol import verify_lock
    lock = verify_lock()
    index_path = RESULTS / "results_lock.json"
    if not reproduce and RESULTS.exists():
        raise FileExistsError("Stage 1 results directory already exists; use --verify or --reproduce")
    if reproduce:
        verify()
    else:
        RESULTS.mkdir(parents=True)
    files, group, cold = {}, {}, {}
    def record(name,obj):
        data = encoded(obj)
        dest = RESULTS / name
        if reproduce:
            if dest.read_bytes() != data:
                raise ValueError(f"reproduction differs: {name}")
        else:
            with dest.open("xb") as f:
                f.write(data)
        files[name] = digest(data)
    for label in C["arms"]:
        print(f"{label}: 24 paired blocks", flush=True)
        mode, bridge = make(label)
        result = run_arm(mode, bridge)
        validate(result["blocks"])
        cold[label] = replay(label, result["blocks"])
        group[label] = result
        record(label+".json", result)
    summary = {"protocol_lock":lock, "arms":{k:v["summary"] for k,v in group.items()},
               "paired_effects":statistics_for(group, C["gates"]), "fresh_process_replays": cold}
    record("summary.json", summary)
    check_imports()
    if verify_lock() != lock:
        raise ValueError("protocol changed during run")
    index = {"manifest_sha256":lock["manifest_sha256"], "files_sha256":files,
             "logical_cpus":1, "numeric_threads":1, "forbidden_backend_imports":0}
    if reproduce:
        if json.loads(index_path.read_bytes()) != index:
            raise ValueError("reproduction index differs")
    else:
        with index_path.open("xb") as f:
            f.write(encoded(index))
    return verify()


def verify():
    from lock_protocol import verify_lock
    locked = verify_lock()
    index = json.loads((RESULTS/"results_lock.json").read_bytes())
    names = {"oracle_dual.json","bow_dual.json","static.json","oracle_mf.json","summary.json"}
    if (index["manifest_sha256"] != locked["manifest_sha256"] or
            set(index["files_sha256"]) != names or
            any(digest((RESULTS/n).read_bytes()) != index["files_sha256"][n] for n in names)):
        raise ValueError("Stage 1 result lock mismatch")
    return {"verified":len(names), "manifest_sha256":locked["manifest_sha256"]}


def main():
    limit_cpu()
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group(required=True)
    for name in ("run","verify","reproduce","wake-child"):
        opts.add_argument("--"+name, action="store_true")
    args = parser.parse_args()
    if args.wake_child:
        return replay_child()
    print(json.dumps(verify() if args.verify else run(args.reproduce), indent=2))


if __name__ == "__main__":
    main()
