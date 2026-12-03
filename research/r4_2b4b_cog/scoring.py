"""Locked action convention, empirical information ceilings and paired scoring."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")

import numpy as np

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "benchmark_locked"
RESULTS = ROOT / "results_stage1"
MODEL = ROOT.parent / "astra_bridge_lab" / "model_cache" / "SmolLM2-135M"
TASKS = ("T1", "T2", "T3", "T4")
SEED = 440731


def encoded(x):
    return (json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")


def put(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(encoded(x))
    tmp.replace(path)


def get(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def groups(rows, fn):
    out = defaultdict(list)
    for i, row in enumerate(rows):
        out[fn(row)].append(i)
    return out


def oracle(rows, view):
    # Empirical Bayes ceiling on this exact finite panel; never a training input.
    key = {"full": lambda r: (r["text"], tuple(r["body"])), "no_body": lambda r: r["text"],
           "no_language": lambda r: tuple(r["body"])}[view]
    u = np.array([r["utilities"] for r in rows])
    out = np.zeros(len(rows), dtype=int)
    for ix in groups(rows, key).values():
        mu = u[ix].mean(axis=0)
        out[ix] = int(mu[1] - mu[0] > 1.e-12)
    return out.tolist()


def score(rows, pred):
    y = np.array([r["label"] for r in rows])
    p = np.asarray(pred)
    assert len(y) == len(p) and set(p.tolist()) <= {0, 1}
    assert set(y.tolist()) == {0, 1}
    exact, s, sf, direction, ns, ff = 0, 0, 0, 0, 0, 0
    pairs = groups(rows, lambda r: r["pair"])
    for ix in pairs.values():
        i, j = ix
        ok = bool((y[ix] == p[ix]).all())
        exact += ok
        if y[i] != y[j]:
            s += 1
            sf += int(p[i] != p[j])
            direction += ok
        else:
            ns += 1
            ff += int(p[i] != p[j])
    u = float(np.mean([r["utilities"][int(a)] for r, a in zip(rows, p, strict=True)]))
    return dict(n=len(p), ba=float(np.mean([(p[y == c] == c).mean() for c in (0, 1)])),
                accuracy=float((p == y).mean()), utility=u, hvs=u if rows[0]["task"] in ("T1","T3") else None,
                pairs=len(pairs), pair_exact=exact, should=s, should_any_flip=sf,
                should_correct_flip=direction, invariant=ns, false_flip=ff)


def paired_ci(rows, differences):
    blocks = groups(rows, lambda r: r["block"])
    v = np.asarray(differences, dtype=float)
    sums = np.array([v[ix].sum() for ix in blocks.values()])
    sizes = np.array([len(ix) for ix in blocks.values()])
    ix = np.random.default_rng(SEED).integers(len(sizes), size=(10000, len(sizes)))
    lo, hi = np.quantile(sums[ix].sum(1) / sizes[ix].sum(1), [.025, .975])
    return dict(mean=float(v.mean()), lo=float(lo), hi=float(hi), blocks=len(sizes))


def action_values(rows, preds):
    return np.array([r["utilities"][p] for r, p in zip(rows, preds, strict=True)])


def load_rows(split):
    return [r for t in TASKS for r in get(LOCK / f"{t}_{split}.json")]


def verify_lock():
    manifest = get(LOCK / "manifest.json")
    for name, digest in manifest["files"].items():
        if sha(ROOT / name) != digest:
            raise RuntimeError(f"Study lock changed: {name}")
    if not get(LOCK / "leakage.json")["passed"] or not get(LOCK / "oracle_gate.json")["passed"]:
        raise RuntimeError("Audit gate failed")
    return sha(LOCK / "manifest.json")
