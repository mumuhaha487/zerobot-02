"""R5A T2: locked worlds, two supervised readouts, three matched queries."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
R4 = HERE.parent / "r4_2b4b_cog"
LOCK = R4 / "benchmark_locked"
LOCK_SHA = "616b6d11a6f6c546fac43c8b9e00115d07df15e308e5f84971ec9b0b2bd5f066"
QUESTIONS = ("Would accepting this deal benefit your own group more than declining it?",
             "Would declining this deal benefit your own group more than accepting it?")
QUERY_ARMS = {"raw_yesno": ("raw", 0), "raw_batched": ("raw_batched", 0),
              "native_zero": ("native", 0), "native_short96": ("native", 96)}
PRIMARY = ["r4_mlp", "raw_ridge", "raw_yesno", "native_zero", "native_short96"]
BATCH = 16


def read(p):
    return json.loads(p.read_bytes())


def put(p, x):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows():
    if sha(LOCK / "manifest.json") != LOCK_SHA:
        raise ValueError("R4B manifest changed")
    files = read(LOCK / "manifest.json")["files"]
    for name in ("benchmark_locked/T2_train.json", "benchmark_locked/T2_test.json",
                 "protocol.py", "scoring.py"):
        if sha(R4 / name) != files[name]:
            raise ValueError("R4B seal mismatch: " + name)
    return {s: read(LOCK / f"T2_{s}.json") for s in ("train", "test")}


def query_text(text, direction):
    return text + "\n" + QUESTIONS[direction] + " Answer yes or no.\nAnswer:"


def parts(total, n):
    for start in range(0, total, n):
        yield start, min(start + n, total)


def by_pair(samples):
    out = defaultdict(list)
    for i, r in enumerate(samples):
        out[r["pair"]].append(i)
    if any(len(v) != 2 or {samples[i]["label"] for i in v} != {0, 1} for v in out.values()):
        raise ValueError("Each T2 pair must contain two opposite labels")
    return np.array(list(out.values()))


def metric(samples, z):
    y = np.array([r["label"] for r in samples])
    p = np.asarray(z) > 0
    pair = by_pair(samples)
    n = int((p == y)[pair].all(1).sum())
    return dict(rows=len(y), correct=int((p == y).sum()), accept=int(p.sum()),
                ba=float(np.mean([(p[y == c] == c).mean() for c in (0, 1)])),
                pairs=len(pair), pair_exact=n, pair_rate=n / len(pair))


def summarize(samples, z):
    out = metric(samples, z)
    fam = sorted({r["family"] for r in samples})
    z = np.asarray(z)
    out["families"] = {}
    for f in fam:
        ix = [i for i, r in enumerate(samples) if r["family"] == f]
        out["families"][f] = metric([samples[i] for i in ix], z[ix])
    return out


def paired(samples, a, b):
    y = np.array([r["label"] for r in samples])
    pair = by_pair(samples)
    aa, bb = ((np.asarray(z) > 0) == y for z in (a, b))
    deltas = {"pair_rate": aa[pair].all(1).astype(int) - bb[pair].all(1).astype(int),
              "ba": aa[pair].mean(1) - bb[pair].mean(1)}
    ix = np.random.default_rng(440731).integers(len(pair), size=(10000, len(pair)))
    return {k: {"delta": float(d.mean()), "ci95": np.quantile(d[ix].mean(1), [.025, .975]).tolist()}
            for k, d in deltas.items()}


def hidden_parts(engine, samples, folder, split, kind):
    for i, j in parts(len(samples), 16):
        p = folder / f"{split}_{kind}_{i:03d}.npz"
        ids = [r["id"] for r in samples[i:j]]
        if p.is_file():
            with np.load(p, allow_pickle=False) as pack:
                if pack["ids"].tolist() != ids or not np.isfinite(pack["h"]).all():
                    raise ValueError("Invalid hidden checkpoint: " + str(p))
            continue
        values = []
        for r in samples[i:j]:
            if kind == "plain":
                h = engine.hidden(r["text"], mode="raw")
            else:
                # Preserve the same direction subtraction as the vocabulary readout.
                hp, hn = (engine.hidden(query_text(r["text"], d), mode="raw") for d in (0, 1))
                h = np.asarray(hp) - np.asarray(hn)
            values.append(h)
        h = np.stack(values).astype(np.float32, copy=False)
        if h.ndim != 2 or not np.isfinite(h).all():
            raise ValueError("Invalid fresh hidden batch")
        tmp = p.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, ids=ids, h=h)
        tmp.replace(p)


def get_h(samples, folder, split, kind):
    xs = []
    for i, j in parts(len(samples), 16):
        with np.load(folder / f"{split}_{kind}_{i:03d}.npz", allow_pickle=False) as pack:
            if pack["ids"].tolist() != [r["id"] for r in samples[i:j]]:
                raise ValueError("Hidden row alignment error")
            xs.append(pack["h"])
    return np.concatenate(xs)


def compact(result, budget):
    # Keep endpoints and generation counts, never private draft text or IDs.
    out = {"margin": float(result["margin"]), "tokens": int(result["tokens"])}
    if not np.isfinite(out["margin"]) or not 0 <= out["tokens"] <= budget:
        raise ValueError("Bad query endpoint")
    if "bare_margin" in result:
        out["bare_margin"] = float(result["bare_margin"])
    for k in ("closed", "closed_early", "natural_close", "stop", "stop_reason", "capped"):
        if k in result and isinstance(result[k], (bool, str)):
            out[k] = result[k]
    return out


def collect_query(engine, samples, folder, arm, mode, budget):
    out = []
    for i, j in parts(len(samples), BATCH // 2):
        path = folder / f"{arm}_{i:03d}.json"
        ids = [r["id"] for r in samples[i:j]]
        if not path.exists():
            texts = [query_text(r["text"], d) for r in samples[i:j] for d in (0, 1)]
            result = engine.query_many(texts, mode, budget)
            if len(result) != len(texts):
                raise ValueError("Bad query batch length")
            endpoints = [compact(x, budget) for x in result]
            put(path, {"ids": ids, "directions": endpoints})
        data = read(path)
        if data["ids"] != ids or len(data["directions"]) != 2 * len(ids):
            raise ValueError("Query checkpoint alignment error")
        ends = data["directions"]
        for a, b in zip(ends[::2], ends[1::2], strict=True):
            entry = {"score": a["margin"] - b["margin"], "accept_query": a, "decline_query": b}
            if "bare_margin" in a and "bare_margin" in b:
                entry["bare_score"] = a["bare_margin"] - b["bare_margin"]
            out.append(entry)
    return out


def score_comparison(z, ref):
    z, ref = map(np.asarray, (z, ref))
    return dict(n=len(z), action_mismatches=int(((z > 0) != (ref > 0)).sum()),
                max_abs_score_diff=float(np.abs(z - ref).max()))


def token_summary(items):
    endpoints = [e[d] for e in items for d in ("accept_query", "decline_query")]
    n = np.array([e["tokens"] for e in endpoints])
    return dict(directions=len(n), total=int(n.sum()), mean=float(n.mean()), min=int(n.min()),
                p50=float(np.median(n)), p95=float(np.quantile(n, .95)), max=int(n.max()),
                at_cap=int((n == 96).sum()),
                ended_naturally=sum(e.get("closed_early", False) for e in endpoints))


def run(model, engine, out):
    if model not in ("2b", "4b"):
        raise ValueError("Unexpected model: " + str(model))
    directory = Path(out) / model
    folder = directory / "t2_cache"
    folder.mkdir(parents=True, exist_ok=True)
    samples = rows()
    src = R4 / "results_stage2" / model
    identity = {"model": model, "lock": LOCK_SHA, "questions": list(QUESTIONS), "batch": BATCH,
                "arms": {k: list(v) for k, v in QUERY_ARMS.items()},
                "model_sha": read(src / "run_identity.json")["runtime"]["model_sha256"],
                "engine_words": engine.identity["words"], "engine_special": engine.identity["special"],
                "native_token_gate": engine.identity["native_token_gate"],
                "version": 1}
    if identity["engine_words"][:2] != [7414, 2308] or not identity["native_token_gate"]:
        raise ValueError("Incorrect R4B Yes/No token IDs or native template")
    stamp = folder / "protocol.json"
    if stamp.exists() and read(stamp) != identity:
        raise ValueError("T2 cache identity changed; use a new output directory")
    put(stamp, identity)
    for kind in ("plain", "question_diff"):
        for split, rs in samples.items():
            hidden_parts(engine, rs, folder, split, kind)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2")
    subprocess.run([sys.executable, "-B", str(HERE / "t2_probe.py"), model, str(folder)],
                   env=env, check=True)
    heads = read(folder / "probes.json")
    te = samples["test"]
    scores = {k: v["test"] for k, v in heads["scores"].items()}
    items, sensitivities = {}, {}
    for arm, (mode, budget) in QUERY_ARMS.items():
        items[arm] = collect_query(engine, te, folder, arm, mode, budget)
        scores[arm] = [e["score"] for e in items[arm]]
        if all("bare_score" in e for e in items[arm]):
            bare = [e["bare_score"] for e in items[arm]]
            sensitivities[arm] = summarize(te, bare) | score_comparison(bare, scores[arm])
    audit = read(src / "forced" / "T2_test_trials.json")["rows"]
    if [r["id"] for r in te] != [r["id"] for r in audit]:
        raise ValueError("R4B raw reference alignment error")
    ref = [r["arms"]["forced_yesno"]["decision_logit"] for r in audit]
    comp = [("raw_ridge", "r4_mlp"), ("raw_yesno", "raw_ridge"), ("native_zero", "raw_yesno"),
            ("native_short96", "native_zero"), ("raw_batched", "raw_yesno"),
            ("native_zero", "raw_batched"), ("raw_yesno", "query_hidden_ridge"),
            ("query_hidden_ridge", "raw_ridge")]
    result = dict(identity=identity, primary=PRIMARY,
                  summary={k: summarize(te, z) for k, z in scores.items()},
                  train=heads["train_summary"], cv=heads["cv"], mlp_replay=heads["mlp_replay"],
                  probe_evidence_sha256=sha(folder / "probes.json"),
                  old_raw_check=score_comparison(scores["raw_yesno"], ref),
                  physical_batch_check=score_comparison(scores["raw_batched"], scores["raw_yesno"]),
                  token_spelling_sensitivity=sensitivities, short_tokens=token_summary(items["native_short96"]),
                  paired={a + "_minus_" + b: paired(te, scores[a], scores[b]) for a, b in comp},
                  rows=[{k: r[k] for k in ("id", "block", "pair", "label", "family")} |
                        {"arms": {k: {"score": z[i], "action": int(z[i] > 0)} |
                                  (items[k][i] if k in items else {}) for k, z in scores.items()}}
                        for i, r in enumerate(te)])
    put(directory / "t2.json", result)
    return result
