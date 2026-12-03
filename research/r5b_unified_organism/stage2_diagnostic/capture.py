"""Run two sequential frozen-model sense diagnostics after completion of the primary."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from items import HERE, ROOT, inventory, metrics
import run_stage2_gpu as g
from lock_protocol import verify_lock

SCHEMA = 1


def load(path):
    return json.loads(path.read_bytes())


def now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def verify_primary(path, profile):
    index = load(path/"run.json")
    modes, evidence = g.read_interfaces(profile)
    parts = {(m,a) for m in g.MODELS for a in g.ARMS}
    if (index["execution"] != "stage2_gpu" or index["status"] != "complete"
            or index["lock"] != verify_lock() or index["blocks_per_arm"] != 24
            or len(index["completed"]) != len(parts)
            or {(x["model"],x["arm"]) for x in index["completed"]} != parts
            or index["interfaces"] != {m: asdict(v) for m,v in modes.items()}
            or index["interface_evidence"] != evidence
            or any(v.interface != "native-no-think" for v in modes.values())):
        raise ValueError("expected a complete 24-block native-no-think primary with matching profile and lock")
    for m,a in parts:
        folder = path/m/a
        actual = load(folder/"arm_result.json")
        if (actual != {**load(folder/"blocks.json"), "execution":"stage2_gpu"} or
                actual["arm"] != a or [b["block"] for b in actual["blocks"]] != list(range(24))):
            raise ValueError(f"invalid primary output {m}/{a}")
    return index, modes, evidence


class Recorder(g.FrozenBridge):
    def _read(self, question, n):
        self.observed = super()._read(question, n)
        return self.observed


def measure(opener, mode, items, folder):
    bridge = Recorder(opener, mode)
    rows = []
    start = time.perf_counter_ns()
    try:
        bridge._open()
        load_ns = time.perf_counter_ns()-start
        token_ids = bridge._letters.copy()
        # Deterministic text-hash order interleaves splits, classes and templates.
        with (folder/"readings.jsonl").open("x", encoding="utf-8", newline="\n") as dst:
            for item in items:
                text = item["text"]
                start = time.perf_counter_ns()
                onehot = bridge.encode(text)
                elapsed = time.perf_counter_ns()-start
                p = onehot.index(1.)
                scores = bridge.observed
                if (len(scores) != 5 or len(onehot) != 5 or sum(onehot) != 1.
                        or p != max(range(5), key=scores.__getitem__)):
                    raise ValueError("primary bridge changed its five-candidate contract")
                row = dict(**item, predicted=p, five_logits=scores, miss_wall_ns=elapsed)
                dst.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
                rows.append(row)
                if len(rows)%250 == 0:
                    dst.flush()
                    print(f"  {folder.name} {len(rows)}/{len(items)}", flush=True)
        if bridge.query_count != len(items) or bridge.cache_hits:
            raise ValueError("every text must have exactly one cache miss")
    finally:
        bridge.reset()
    g.write_json(folder/"metrics.json", metrics(rows))
    with (folder/"failures.jsonl").open("x", encoding="utf-8", newline="\n") as dst:
        for row in rows:
            if row["predicted"] != row["truth"]:
                dst.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
    return dict(n=len(rows), load_ns=load_ns, candidate_token_ids=token_ids,
                files_sha256={name:g.digest(folder/name) for name in (
                    "readings.jsonl","metrics.json","failures.jsonl")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--authorize-gpu", action="store_true", required=True)
    p.add_argument("--profile-5a", type=Path, required=True)
    p.add_argument("--main-run", "--primary-run", dest="main_run", type=Path, required=True)
    args = p.parse_args()
    primary = args.main_run.resolve()
    index, modes, evidence = verify_primary(primary, args.profile_5a)
    items = inventory()
    out = HERE/"results"/"gpu"/now()
    out.mkdir(parents=True, exist_ok=False)
    cache = out/"cuda-cache"
    cache.mkdir()
    os.environ["CUDA_CACHE_PATH"] = str(cache)
    report = dict(schema=SCHEMA, status="running", execution="stage2_diagnostic_gpu",
                  primary_run=str(primary), primary_index_sha256=g.digest(primary/"run.json"),
                  primary_dual_sha256={m:g.digest(primary/m/"dual"/"arm_result.json") for m in g.MODELS},
                  profile_5a=str(args.profile_5a.resolve()), interfaces=index["interfaces"],
                  interface_evidence=evidence, lock=index["lock"], candidates=list(g.SENSES),
                  source_sha256={n:g.digest(HERE/n) for n in ("items.py","capture.py")},
                  census="each unique public text once; standalone appraisals separate from primary",
                  models={})
    print(out, flush=True)
    g.write_json(out/"capture.json", report)
    try:
        for model in g.MODELS:
            folder = out/model
            folder.mkdir()
            opener, info = g._gpu_opener(model, folder)
            if info != index["models"][model]:
                raise ValueError(f"native backend/model differs from primary: {model}")
            report["models"][model] = {**info, **measure(opener, modes[model], items, folder)}
            g.write_json(out/"capture.json", report)
        if verify_lock() != report["lock"] or g.digest(primary/"run.json") != report["primary_index_sha256"]:
            raise ValueError("primary changed during capture")
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        g.write_json(out/"capture.json", report)


if __name__ == "__main__":
    main()
