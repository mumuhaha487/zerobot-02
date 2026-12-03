"""Paired CPU interventions on captured anonymous channels using the locked dual arm."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import statistics as st

from capture import HERE, ROOT, SCHEMA, g, inventory, load, now, verify_lock, verify_primary
from cpu_guard import check_imports, limit_cpu
import experiment as e

SCENARIOS = ("oracle_u1", "oracle_u2", "repair25", "repair50", "repair75", "oracle_all")
EXTRA = ("oracle_scene", "oracle_clue", "oracle_free", "oracle_praise", "oracle_rebuke")
VECTORS = tuple(tuple(float(i==j) for j in range(5)) for i in range(5))


class ReadOnlyBridge:
    def __init__(self, mapping):
        self.mapping = {k:VECTORS[v] for k,v in mapping.items()}

    def encode(self, text):
        return self.mapping[text]

    def reset(self):
        # This mapping is an immutable stand-in for a text-only frozen function.
        pass


def read_rows(folder, model):
    rows = []
    with (folder/model/"readings.jsonl").open(encoding="utf-8") as src:
        for line in src:
            rows.append(json.loads(line))
    source = {r["text"]:r for r in inventory()}
    if len(rows) != len(source) or {r["text"] for r in rows} != source.keys():
        raise ValueError("incomplete or duplicate captured text keys")
    for r in rows:
        identity = source[r["text"]]
        scores = r["five_logits"]
        if ({k:r[k] for k in identity} != identity or len(scores) != 5 or
                not all(math.isfinite(v) for v in scores) or
                r["predicted"] != max(range(5), key=scores.__getitem__) or
                type(r["miss_wall_ns"]) != int or r["miss_wall_ns"] < 0):
            raise ValueError(f"invalid recorded scores or metadata: {r['text_sha256']}")
    return rows


def mapping_for(rows, scenario):
    allowed = set(SCENARIOS + EXTRA + ("recorded",))
    if scenario not in allowed:
        raise ValueError(scenario)
    predicted = {r["text"]:r["predicted"] for r in rows}
    if scenario == "recorded":
        return predicted, []
    relevant = [r for r in rows if r["kind"] != "appraisal" and r["truth"] != r["predicted"]]
    if scenario.startswith("repair"):
        percent = int(scenario.removeprefix("repair"))
        strata = defaultdict(list)
        for r in relevant:
            strata[r["split"],r["kind"],r["truth"]].append(r)
        # Nested masks, nearest integer per stratum. A text is repaired consistently
        # in every life, reread, training phase and counterfactual with a larger mask.
        changed = []
        for items in strata.values():
            items.sort(key=lambda r: sha256(("r5b-repair-v1/"+r["text"]).encode()).digest())
            changed.extend(items[:(len(items)*percent+50)//100])
    else:
        tests = {"oracle_u1": lambda r: r["truth"] < 3,
                 "oracle_u2": lambda r: r["truth"] >= 3,
                 "oracle_all": lambda r: True,
                 "oracle_scene": lambda r: r["kind"] == "scene",
                 "oracle_free": lambda r: r["kind"] == "free",
                 "oracle_clue": lambda r: r["kind"] == "clue",
                 "oracle_praise": lambda r: r["truth"] == 3,
                 "oracle_rebuke": lambda r: r["truth"] == 4}
        changed = [r for r in relevant if tests[scenario](r)]
    for r in changed:
        predicted[r["text"]] = r["truth"]
    return predicted, sorted(r["text_sha256"] for r in changed)


def scores(b):
    return {"hidden_hvs": b["u1_hidden"]["hvs"], "free_hvs": b["u1_free"]["hvs"],
            "probe_drop": b["u1_hidden"]["p_probe_first"]-b["u1_free"]["p_probe_first"],
            "post_b_cold_u1_hvs": b["post_b_cold_u1_hvs"],
            "u2_a_hvs": b["u2_a"]["hvs"], "u2_b_hvs": b["u2_b"]["hvs"],
            "intact_flip_fraction": b["surgery"]["intact_flip_fraction"],
            "opposed_donors": float(b["surgery"]["opposed_donors"]),
            "signed_shift": b["surgery"]["signed_shift"]}


def paired(base, target):
    if [r["block"] for r in base] != [r["block"] for r in target]:
        raise ValueError("unpaired block IDs")
    bs, ts = [scores(r) for r in base], [scores(r) for r in target]
    rng = random.Random(502611)
    n = len(bs)
    indices = [rng.choices(range(n),k=n) for _ in range(4000)]
    out = {}
    for metric in bs[0]:
        diffs = [t[metric]-b[metric] for b,t in zip(bs,ts)]
        means = sorted(sum(diffs[i] for i in ids)/n for ids in indices)
        a = st.mean(r[metric] for r in bs)
        out[metric] = {"baseline": a, "corrected": st.mean(r[metric] for r in ts),
                       "mean_paired_delta": st.mean(diffs),
                       "ci95_paired_blocks": [means[99],means[3899]],
                       "upper_gain_from_metric_ceiling": 1-a, "block_deltas": diffs}
    return out


def assert_reference(result, reference, path):
    actual = json.loads(json.dumps(result, allow_nan=False))
    expected = {k:reference[k] for k in actual}
    if actual != expected:
        bad = [a["block"] for a,b in zip(actual["blocks"], expected["blocks"]) if a != b]
        g.write_json(path, {"mismatched_blocks": bad, "summary_matches": actual["summary"]==expected["summary"],
                            "replayed":actual})
        raise ValueError(f"replay diverged on blocks {bad}, see {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--scenario", choices=SCENARIOS+EXTRA, action="append",
                   help="repeat for specific interventions, default: both domains, 25/50/75 percent, all")
    args = p.parse_args()
    cpu = limit_cpu()
    check_imports()
    cap = args.capture.resolve()
    rep = load(cap/"capture.json")
    if (rep["execution"] != "stage2_diagnostic_gpu" or rep["schema"] != SCHEMA
            or rep["status"] != "complete" or rep["lock"] != verify_lock()):
        raise ValueError("complete verified real capture required")
    primary = Path(rep["primary_run"])
    index, _, _ = verify_primary(primary, Path(rep["profile_5a"]))
    if (g.digest(primary/"run.json") != rep["primary_index_sha256"] or
            any(g.digest(primary/m/"dual"/"arm_result.json") != rep["primary_dual_sha256"][m] for m in g.MODELS)):
        raise ValueError("primary result changed since capture")
    for m in g.MODELS:
        if (any(rep["models"][m].get(k) != v for k,v in index["models"][m].items())
                or g.digest(cap/m/"readings.jsonl") != rep["models"][m]["files_sha256"]["readings.jsonl"]):
            raise ValueError(f"bad model identity or changed readings: {m}")
    oracle_file = ROOT/"results"/"stage1"/"oracle_dual.json"
    oracle_lock = load(oracle_file.with_name("results_lock.json"))
    if (g.digest(oracle_file) != oracle_lock["files_sha256"][oracle_file.name] or
            oracle_lock["manifest_sha256"] != rep["lock"]["manifest_sha256"]):
        raise ValueError("changed Stage 1 oracle endpoint")
    out = HERE/"results"/"cpu_replay"/now()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", execution="stage2_diagnostic_cpu_counterfactual", cpu=cpu,
                  capture=str(cap), capture_sha256=g.digest(cap/"capture.json"),
                  replay_source_sha256=g.digest(HERE/"replay.py"), models={})
    print(out, flush=True)
    try:
        for m in g.MODELS:
            rows = read_rows(cap, m)
            folder = out/m
            folder.mkdir()
            mapping, _ = mapping_for(rows,"recorded")
            base = e.run_arm("dual", ReadOnlyBridge(mapping))
            assert_reference(base, load(primary/m/"dual"/"arm_result.json"), folder/"baseline_mismatch.json")
            report["models"][m] = group = dict(primary_blocks_exact=24, scenarios={})
            errors = sum(r["kind"] != "appraisal" and r["truth"] != r["predicted"] for r in rows)
            group["wrong_primary_texts"] = errors
            print(f"  {m}: 24 primary blocks match in full", flush=True)
            for scenario in dict.fromkeys(args.scenario or SCENARIOS):
                mapping, changed = mapping_for(rows, scenario)
                arm = e.run_arm("dual", ReadOnlyBridge(mapping))
                if scenario == "oracle_all":
                    assert_reference(arm, load(oracle_file), folder/"oracle_mismatch.json")
                stats = paired(base["blocks"],arm["blocks"])
                item = dict(n_repaired=len(changed), wrong_fraction_repaired=len(changed)/errors if errors else None,
                            metrics=stats, arm_summary=arm["summary"])
                g.write_json(folder/(scenario+".json"), {**item, "repaired_text_sha256":changed,
                             "blocks":[dict(block=b["block"], **scores(b)) for b in arm["blocks"]]})
                group["scenarios"][scenario] = item
                g.write_json(out/"replay.json", report)
                print(f"  {m}/{scenario}: HVS {stats['hidden_hvs']['mean_paired_delta']:+.3f}, "
                      f"flips {stats['intact_flip_fraction']['mean_paired_delta']:+.3f}", flush=True)
        check_imports()
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        g.write_json(out/"replay.json", report)


if __name__ == "__main__":
    main()
