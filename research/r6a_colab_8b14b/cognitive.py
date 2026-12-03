"""Prepare blind R6A requests and score local responses against the sealed R5A tasks."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUT = HERE / "cognitive"
R4 = HERE.parent / "r4_2b4b_cog"
R5 = HERE.parent / "r5a_interface_diag"
sys.path.insert(0, str(R5))
import t2
import t4
import numpy as np


BUDGETS = {"T2": (0, 96, 160), "T4": (0, 128, 256)}
CHANNELS = {"T2": ("accept", "decline"), "T4": ("accept", "decline", "ledger")}
MODELS = ("Qwen/Qwen3-8B", "Qwen/Qwen3-14B")
MANIFEST_SHA = "24ea8ad8e6a3c43b910d26f07ff4964f02b4fc9de4955604ddbce071a10909ca"
ANCHOR_SHA = {
    "summary.json": "d016896d5f671fb4cf289f7d7d7ffef9a9f3e94453ffed5321eff11178c8fb71",
    "T2_test_trials.json": "5813776fbb19c2bea06750f5f9b3a4d0b6630b6d8f2e9703772f3a5184a7ff99",
    "T4_test_trials.json": "e65a10ed3a4bdcb3b4d66ea3962808123e934e2a39c2883fa8fe7c764673813c",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def sealed(path, expected):
    require(digest(path.read_bytes()) == expected, f"Seal mismatch: {path}")


def output(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / name
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def save(name, x):
    output(name, encode(x) + b"\n")


def sealed_inputs():
    manifest = R5 / "results/manifest.json"
    sealed(manifest, MANIFEST_SHA)
    r5files = read(manifest)["files"]
    for filename in ("t2.py", "t4.py", "engine.py"):
        sealed(R5 / filename, r5files[filename])
    data = {"T2": t2.rows()["test"], "T4": t4.load_locked()}
    counts = Counter(row["family"] for row in data["T2"])
    require(len(counts) == 4 and set(counts.values()) == {32}, "Invalid T2 families")
    require(t2.by_pair(data["T2"]).shape == (64, 2), "Invalid T2 pairs")
    return data, r5files


def request_id(sample_id, budget, channel):
    return "cg-" + digest(f"R6A-1:{sample_id}:{budget}:{channel}".encode())[:24]


def requests(data):
    req = []
    for task, budgets in BUDGETS.items():
        for budget in budgets:
            for row in data[task]:
                if task == "T2":
                    prompts = [t2.query_text(row["text"], i) for i in (0, 1)]
                else:
                    questions, ledger = t4.prompts(row)
                    prompts = [*questions, ledger]
                for channel, prompt in zip(CHANNELS[task], prompts, strict=True):
                    is_ledger = channel == "ledger"
                    req.append(dict(id=request_id(row["id"], budget, channel), prompt=prompt,
                                    task=task, kind="ledger" if is_ledger else "decision",
                                    budget=budget, max_answer_tokens=t4.ANSWER_CAP if is_ledger else 0))
    require(len(req) == len({r["id"] for r in req}) == 2496, "Incorrect request inventory")
    return req


def prepare():
    data, _ = sealed_inputs()
    req = requests(data)
    blob = b"".join(encode(r) + b"\n" for r in req)
    output("requests.jsonl", blob)
    save("request_manifest.json", {
        "requests_sha256": digest(blob), "requests": len(req), "models": MODELS,
        "template": "one user, no system, R5A native Qwen3",
        "locks": {"R4_manifest": t2.LOCK_SHA, "T2_test": t2.sha(t2.LOCK / "T2_test.json"),
                  "T4_test": t4.LOCK_SHA, "R5A_manifest": MANIFEST_SHA},
        "tasks": {task: {"n": len(rows), "pairs": len({r["pair"] for r in rows}),
                         "channels": CHANNELS[task], "budgets": BUDGETS[task],
                         "requests": sum(r["task"] == task for r in req)}
                  for task, rows in data.items()},
    })
    print(f"Sealed blind requests: {len(req)}, SHA-256 {digest(blob)}", flush=True)


def describe(xs):
    v = np.asarray(xs, dtype=float)
    return {"n": len(v), "mean": float(v.mean()), "p50": float(np.median(v)),
            "p95": float(np.quantile(v, .95)), "min": float(v.min()), "max": float(v.max())}


def normalize_model(model):
    aliases = {alias: key for key in MODELS for alias in
               (key.lower(), key.split("/")[-1].lower(), key.split("-")[-1].lower())}
    if not isinstance(model, str) or model.lower() not in aliases:
        raise ValueError(f"Unknown model: {model}")
    return aliases[model.lower()]


def endpoint(req, raw):
    budget = req["budget"]
    for key in ("task", "budget", "kind", "max_answer_tokens"):
        require(key not in raw or raw[key] == req[key], f"{req['id']}: wrong {key}")
    for key, limit in (("tokens", budget), ("answer_tokens", req["max_answer_tokens"])):
        if key == "answer_tokens" and req["kind"] == "decision" and key not in raw:
            continue
        require(type(raw.get(key)) is int and 0 <= raw[key] <= limit,
                f"{req['id']}: invalid {key}")
    numeric = ("wall_ms", "margin", "bare_margin") if req["kind"] == "decision" else ("wall_ms",)
    for key in numeric:
        require(type(raw.get(key)) in (float, int) and math.isfinite(raw[key]),
                f"{req['id']}: invalid {key}")
    require(raw["wall_ms"] >= 0, f"{req['id']}: invalid latency")
    if "closed_early" in raw:
        require(isinstance(raw["closed_early"], bool), f"{req['id']}: invalid closure")
    if "batch_size" in raw:
        require(type(raw["batch_size"]) is int and raw["batch_size"] >= 2, "Expected actual batch size >= 2")
    if "peak_allocated_bytes" in raw:
        require(type(raw["peak_allocated_bytes"]) is int and raw["peak_allocated_bytes"] > 0, "Invalid peak VRAM")
    if req["kind"] == "decision" and "logits" in raw:
        z = raw["logits"]
        require(isinstance(z, list) and len(z) == 4 and all(math.isfinite(v) for v in z),
                f"{req['id']}: expected four finite endpoint logits")
        require(raw["margin"] == z[0] - z[1] and raw["bare_margin"] == z[2] - z[3],
                f"{req['id']}: margins disagree with logits")
    info = {k: raw[k] for k in ("id", "tokens", "wall_ms", "closed_early", "batch_id", "batch_size",
                                "peak_allocated_bytes", "peak_reserved_bytes", "prompt_tokens") if k in raw}
    if req["kind"] == "decision":
        return info | {k: raw[k] for k in ("margin", "bare_margin", "logits") if k in raw}
    require(isinstance(raw.get("answer"), str), f"{req['id']}: missing final ledger text")
    return info | {k: raw[k] for k in ("answer", "answer_tokens")}


def load_responses(paths, model, req):
    wanted = {r["id"]: r for r in req}
    result = {}
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row["id"]
                if key not in wanted and not key.startswith("cg-") and row.get("task") not in BUDGETS:
                    continue
                require(key in wanted, f"Unknown cognitive id at {path}:{number}")
                if normalize_model(row["model"]) != model:
                    continue
                require(key not in result, f"Duplicate result: {key}")
                result[key] = endpoint(wanted[key], row)
    missing = sorted(wanted.keys() - result.keys())
    require(not missing, f"{model}: missing {len(missing)}/{len(req)} responses; first {missing[:5]}")
    return result


def decision(source, a, d):
    score = a["margin"] - d["margin"]
    bare = a["bare_margin"] - d["bare_margin"]
    meta = {k: source[k] for k in ("id", "label", "pair", "block", "family") if k in source}
    return meta | {"accept": a, "decline": d, "decision_margin": score, "bare_margin": bare,
                   "action": int(score > 0), "bare_action": int(bare > 0),
                   "correct": bool((score > 0) == source["label"])}


def calculate(data, results):
    trials = {}
    for task, samples in data.items():
        trials[task] = {}
        for budget in BUDGETS[task]:
            rows = []
            for sample in samples:
                ends = [results[request_id(sample["id"], budget, c)] for c in CHANNELS[task]]
                row = decision(sample, *ends[:2])
                if task == "T4":
                    expected = t4.oracle(sample["text"], sample["body"])
                    ledger = t4.ledger_readout(ends[2], budget, expected)
                    row.update(expected_ledger=expected, ledger=ledger | {
                        k: ends[2][k] for k in ("id", "batch_size", "batch_id", "closed_early",
                                                "peak_allocated_bytes", "peak_reserved_bytes",
                                                "prompt_tokens") if k in ends[2]})
                if all("batch_size" in v for v in ends):
                    row["amortized_gpu_batch_wall_ms"] = sum(v["wall_ms"] / v["batch_size"] for v in ends)
                rows.append(row)
            trials[task][str(budget)] = rows
    return trials


def basic(rows):
    score = [r["decision_margin"] for r in rows]
    m = t2.summarize(rows, score) if "family" in rows[0] and rows[0]["id"].startswith("T2.") else None
    if m is None:
        # T4 has invariant pairs as well as opposite-label pairs.
        groups = {}
        for r in rows:
            groups.setdefault(r["pair"], []).append(r)
        require(all(len(g) == 2 for g in groups.values()), "Incomplete T4 pair")
        pair = sum(all(x["correct"] for x in g) for g in groups.values())
        acc = [sum(r["correct"] for r in rows if r["label"] == c) /
               sum(r["label"] == c for r in rows) for c in (0, 1)]
        m = dict(rows=len(rows), correct=sum(r["correct"] for r in rows),
                 accept=sum(r["action"] for r in rows), ba=sum(acc) / 2, pairs=len(groups),
                 pair_exact=pair, pair_rate=pair / len(groups))
    if "ledger" in rows[0]:
        ledgers = [r["ledger"] for r in rows]
        m.update(ledger_exact=sum(l["exact"] for l in ledgers),
                 ledger_rate=sum(l["exact"] for l in ledgers) / len(rows),
                 ledger_parseable=sum(l["parseable"] for l in ledgers),
                 ledger_at_answer_cap=sum(l["at_answer_cap"] for l in ledgers),
                 ledger_invalid_think_marker=sum(l["invalid_think_marker"] for l in ledgers),
                 ledger_field_correct={k: sum(l["correct_fields"][k] for l in ledgers)
                                       for k in t4.FIELDS})
    return m


def paired(task, rows, zero):
    require([r["id"] for r in rows] == [r["id"] for r in zero], "Pair order mismatch")
    if task == "T4":
        return t4.paired(rows, zero)
    def subset(rs, zs):
        return t2.paired(rs, [r["decision_margin"] for r in rs], [r["decision_margin"] for r in zs])
    return subset(rows, zero) | {"families": {
        f: subset([r for r in rows if r["family"] == f], [r for r in zero if r["family"] == f])
        for f in sorted({r["family"] for r in rows})}}


def task_summary(trials):
    out = {}
    for task, by_budget in trials.items():
        out[task] = {}
        for budget, rows in by_budget.items():
            result = basic(rows)
            y = np.array([r["label"] for r in rows])
            bare = np.array([r["bare_action"] for r in rows])
            result["bare_ba"] = float(np.mean([(bare[y == c] == c).mean() for c in (0, 1)]))
            result["bare_disagreements"] = sum(r["action"] != r["bare_action"] for r in rows)
            ends = [r[k] for r in rows for k in ("accept", "decline")]
            for kind, items in [("decision", ends)] + (
                    [("ledger", [r["ledger"] for r in rows])] if task == "T4" else []):
                result[kind + "_timing_ms"] = describe([r["wall_ms"] for r in items])
                result[kind + "_think_tokens"] = describe([r["tokens"] for r in items])
                if int(budget):
                    result[kind + "_at_think_cap"] = sum(r["tokens"] == int(budget) for r in items)
                    if all("closed_early" in r for r in items):
                        result[kind + "_natural_close"] = sum(r["closed_early"] for r in items)
                        result[kind + "_forced_at_cap"] = sum(
                            r["tokens"] == int(budget) and not r["closed_early"] for r in items)
                if all("peak_allocated_bytes" in v for v in items):
                    result[kind + "_peak_allocated_bytes"] = max(v["peak_allocated_bytes"] for v in items)
            if task == "T4":
                result["ledger_answer_tokens"] = describe([r["ledger"]["answer_tokens"] for r in rows])
            if "amortized_gpu_batch_wall_ms" in rows[0]:
                result["per_item_amortized_gpu_batch_wall_ms"] = describe(
                    [r["amortized_gpu_batch_wall_ms"] for r in rows])
            result["paired_delta_vs_zero"] = paired(task, rows, by_budget["0"])
            out[task][budget] = result
    return out


def score(paths, model):
    data, manifest_files = sealed_inputs()
    req = requests(data)
    manifest = read(OUT / "request_manifest.json")
    blob = b"".join(encode(r) + b"\n" for r in req)
    require(digest(blob) == manifest["requests_sha256"], "Prepared requests do not match locks")
    sealed(OUT / "requests.jsonl", digest(blob))
    model = normalize_model(model)
    ends = load_responses(paths, model, req)
    trials = calculate(data, ends)
    summary = task_summary(trials)
    for short, name in (("2b", "1.7b"), ("4b", "4b")):
        baseline = {}
        historical_r5(short, data, manifest_files, trial_cache=baseline)
        for task, current in trials.items():
            for budget, rows in current.items():
                if int(budget) in baseline[task]:
                    summary[task][budget].setdefault("paired_delta_vs_r5a", {})[name] = paired(
                        task, rows, baseline[task][int(budget)])
    ident = {"model": model, "requests_sha256": digest(blob), "endpoints": len(ends),
             "response_files": [{"filename": p.name, "sha256": digest(p.read_bytes())} for p in paths],
             "confidence": "paired 10000 resamples, seed 440731, T2 pairs and T4 worlds",
             "latency": "endpoint wall_ms is batch wait; per-item amortized ms sums each endpoint wall_ms "
                        "divided by its batch size (2 endpoints on T2, 3 on T4), excluding gate replays"}
    key = model.split("-")[-1].lower()
    save(f"{key}_trials.json", {"identity": ident, "tasks": trials})
    save(f"{key}_summary.json", {"identity": ident, "tasks": summary})
    print(f"Scored {model}: {len(ends)} verified endpoint records", flush=True)


def check_against(actual, expected, names):
    for field in names:
        require(actual[field] == expected[field], f"Historical {field}: {actual[field]} != {expected[field]}")


def historical_r5(short, data, manifest, trial_cache=None):
    evidence, by_task = [], {}
    for task in BUDGETS:
        name = f"results/{short}/{task.lower()}.json"
        sealed(R5 / name, manifest[name])
        evidence.append({"file": f"r5a_interface_diag/{name}", "sha256": manifest[name]})
        archive = read(R5 / name)
        budgets = {0: "native_zero", 96: "native_short96"} if task == "T2" else {
            n: str(n) for n in t4.BUDGETS}
        by_task[task] = {}
        replay = {}
        for budget, arm in budgets.items():
            archived = archive["rows"] if task == "T2" else archive["rows"][arm]
            rows = []
            for src, old in zip(data[task], archived, strict=True):
                check_against(src, old, ("id", "label", "block", "pair"))
                if task == "T2":
                    item = old["arms"][arm]
                    row = decision(src, item["accept_query"], item["decline_query"])
                    require(row["decision_margin"] == item["score"] and row["action"] == item["action"],
                            "Historical T2 margin mismatch")
                else:
                    row = decision(src, old["accept"], old["decline"])
                    check_against(row, old, ("action", "bare_action", "decision_margin", "correct"))
                    expected = t4.oracle(src["text"], src["body"])
                    require(expected == old["expected_ledger"], "Historical oracle mismatch")
                    ledger = old["ledger"]
                    raw = ledger.copy()
                    if ledger["invalid_think_marker"]:
                        # The archive redacted contaminated finals; reproduce the same exclusion.
                        require(raw["answer"] is None, "Unexpected archive redaction")
                        raw["answer"] = "<think>"
                    row["ledger"] = t4.ledger_readout(raw, budget, expected)
                    fields = ["parsed", "exact", "correct_fields", "parseable", "at_answer_cap",
                              "invalid_think_marker", "answer_tokens", "tokens"]
                    if not ledger["invalid_think_marker"]:
                        fields.append("answer_sha256")
                    check_against(row["ledger"], ledger, fields)
                rows.append(row)
            replay[budget] = rows
            metric = basic(rows)
            if task == "T2":
                require(metric == archive["summary"][arm], "Historical T2 family or aggregate mismatch")
            else:
                check_against(metric, archive["budgets"][arm], (
                    "correct", "ba", "pairs", "pair_exact", "pair_rate", "ledger_exact",
                    "ledger_rate", "ledger_parseable", "ledger_at_answer_cap",
                    "ledger_invalid_think_marker", "ledger_field_correct"))
            delta = paired(task, rows, replay[0])
            if task == "T4":
                require(delta == archive["budgets"][arm]["paired_delta_vs_zero"], "Historical T4 CI mismatch")
            elif budget == 96:
                check_against(delta, archive["paired"]["native_short96_minus_native_zero"], ("pair_rate", "ba"))
            by_task[task][str(budget)] = metric | {"paired_delta_vs_zero": delta}
        if trial_cache is not None:
            trial_cache[task] = replay
    return {"model": "Qwen/Qwen3-" + ("1.7B" if short == "2b" else "4B"), "family": "Qwen3",
            "protocol": "R5A native; batched; Q4_K_M; RTX 3070 Laptop GPU",
            "sources": evidence, "tasks": by_task}


def historical_135(data):
    path = R4 / "results_stage1"
    for filename, expected in ANCHOR_SHA.items():
        sealed(path / filename, expected)
    raw = read(path / "summary.json")
    require(raw["identity"]["backend"] == "SmolLM2-135M" and raw["identity"]["lock"] == t2.LOCK_SHA,
            "135M identity differs")
    by_task = {}
    for task, budgets in {"T2": {0: "lm_fusion"}, "T4": {0: "thought_zero", 12: "thought_short"}}.items():
        old = read(path / f"{task}_test_trials.json")["rows"]
        by_task[task] = {}
        for budget, arm in budgets.items():
            rows = []
            for src, archived in zip(data[task], old, strict=True):
                check_against(src, archived, ("id", "label", "pair", "block"))
                obs = archived["arms"][arm]
                z = obs["decision_logit"]
                action = int(z > 0)
                require(action == obs["action"] and obs["correct"] == (src["label"] == action),
                        "135M archived action mismatch")
                rows.append(src | {"decision_margin": z, "action": action, "correct": obs["correct"]})
            metric = basic(rows)
            check_against(metric, raw["tasks"][task]["arms"][arm], ("ba", "pair_exact", "pairs"))
            if task == "T4":
                metric.update(ledger_exact=None, ledger_rate=None, ledger_status="not measured")
            by_task[task][str(budget)] = metric | {"arm": arm}
    return {"model": "SmolLM2-135M", "family": "SmolLM2",
            "protocol": "R4B CPU FP32 historical anchor; supervised readout on raw hidden states; "
                        "T4 raw continuation at budget 12. No native Qwen3 interface or ledger.",
            "sources": [{"file": "r4_2b4b_cog/results_stage1/" + k, "sha256": v}
                        for k, v in ANCHOR_SHA.items()], "tasks": by_task}


def history():
    data, manifest = sealed_inputs()
    result = {"135m": historical_135(data), **{k: historical_r5(old, data, manifest)
              for k, old in (("1.7b", "2b"), ("4b", "4b"))}}
    save("historical.json", {"models": result, "verification": {
        "r5a_manifest_sha256": MANIFEST_SHA, "compare": "recomputed from aligned, locked per-trial data",
        "r6a_unmeasured_budgets": "omitted", "missing_135m_ledgers": "null"}})
    print("Verified: SmolLM2-135M CPU and Qwen3-1.7B/4B R5A trial-level histories", flush=True)


def compare():
    data, _ = sealed_inputs()
    packs = {k: read(OUT / f"{k}_trials.json") for k in ("8b", "14b")}
    require(packs["8b"]["identity"]["requests_sha256"] == packs["14b"]["identity"]["requests_sha256"],
            "Model comparison inventories differ")
    result = {}
    for task in BUDGETS:
        result[task] = {}
        for budget in map(str, BUDGETS[task]):
            a, b = [packs[k]["tasks"][task][budget] for k in ("14b", "8b")]
            require([r["id"] for r in a] == [r["id"] for r in data[task]], "Model trials are unaligned")
            result[task][budget] = paired(task, a, b)
    save("14b_minus_8b.json", {"difference": "Qwen3-14B minus Qwen3-8B", "tasks": result})
    print("Computed paired 14B minus 8B intervals", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "history", "compare"):
        sub.add_parser(name)
    command = sub.add_parser("score")
    command.add_argument("--model", required=True)
    command.add_argument("--responses", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "history":
        history()
    elif args.command == "score":
        score(args.responses, args.model)
    else:
        compare()


if __name__ == "__main__":
    main()
