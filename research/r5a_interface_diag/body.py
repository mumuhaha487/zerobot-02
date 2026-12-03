"""Native, frozen T1/T3 readouts. Test labels enter only scoring."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import time

import numpy as np


HERE = Path(__file__).resolve().parent
R4 = HERE.parent / "r4_2b4b_cog"
LOCK = R4 / "benchmark_locked"
RANKS = (2, 4, 8, 16, 32)
PENALTIES = (4.0, 1.0, 0.25)
SEED = 440731
B_ARMS = ("B_no_body", "B_text", "B_prefix", "B_neutral")
ARMS = ("A_fusion", "A_no_body", *B_ARMS)
DIFFS = (("A_fusion", "A_no_body"), ("A_fusion", "B_no_body"),
         ("B_prefix", "B_no_body"), ("B_text", "B_no_body"),
         ("B_prefix", "B_text"), ("B_prefix", "B_neutral"),
         ("B_neutral", "B_no_body"))


def read(p):
    return json.loads(p.read_bytes())


def dump(p, obj):
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                   encoding="utf-8")
    tmp.replace(p)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_sha(x):
    return hashlib.sha256(np.asarray(x, dtype="<f4", order="C").tobytes()).hexdigest()


def atomic_npz(p, **arrays):
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, p)


@dataclass(frozen=True)
class Public:
    text: str
    body: tuple


def public(rows):
    return [Public(r["text"], tuple(r["body"])) for r in rows]


def text_body(task, body):
    if task == "T1":
        assert body[0] in (0, 1) and not any(body[1:])
        return ("Charge: empty.\n", "Charge: full.\n")[int(body[0])]
    values = tuple(round(v*100) for v in body)
    assert all(abs(i/100-v) < 1e-8 for i, v in zip(values, body, strict=True))
    return "Energy %d; fatigue %d; trust %d; alarm %d (percent).\n" % values


def slots(basis, body):
    coeff = 2 * np.asarray(body, dtype=np.float32) - 1
    return np.ascontiguousarray(basis[0] + coeff[:, None] * basis[1], dtype=np.float32)


def fields(p, arm, task, basis, neutral):
    if arm == "B_text":
        return text_body(task, p.body) + p.text, None
    if arm == "B_prefix":
        return p.text, slots(basis, p.body)
    if arm == "B_neutral":
        return p.text, slots(basis, neutral)
    assert arm == "B_no_body"
    return p.text, None


def features(pubs, engine, task, basis, neutral, identity, split, directory):
    result = {}
    for arm in B_ARMS:
        filename = directory / f"{task}_{split}_{arm}_features.npz"
        if filename.exists():
            with np.load(filename, allow_pickle=False) as saved:
                if str(saved["identity"]) != identity:
                    raise RuntimeError(f"Different extraction identity: {filename}")
                x = saved["hidden"]
        else:
            cache = {}
            values = []
            for p in pubs:
                s, pre = fields(p, arm, task, basis, neutral)
                key = s, None if pre is None else pre.tobytes()
                if key not in cache:
                    h = np.asarray(engine.hidden(s, mode="native", prefix=pre), dtype=np.float32)
                    if h.shape != (engine.dim,) or not np.isfinite(h).all():
                        raise ValueError("Invalid frozen hidden")
                    cache[key] = h.copy()
                values.append(cache[key])
            x = np.stack(values)
            atomic_npz(filename, hidden=x, identity=identity)
            print(f"{task} {split} {arm}: {len(cache)} native prefills", flush=True)
        if x.shape != (len(pubs), engine.dim) or not np.isfinite(x).all():
            raise ValueError(f"Invalid feature cache: {filename}")
        result[arm] = x
    return result


def folds(rows):
    block = np.array([r["block"] for r in rows])
    order = np.random.default_rng(SEED).permutation(sorted(set(block)))
    return [(np.flatnonzero(~np.isin(block, f)), np.flatnonzero(np.isin(block, f)), list(f))
            for f in (order[i::4] for i in range(4))]


def pca(x):
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(0)
    c = x - mu
    # The training panel has fewer rows than coordinates. Solve its row Gram matrix.
    vals, vec = np.linalg.eigh(c @ c.T)
    vals, vec = vals[::-1], vec[:, ::-1]
    keep = np.flatnonzero(vals > max(vals[0]*1e-10, 1e-12))[:max(RANKS)]
    if not len(keep):
        raise ValueError("Training hidden states have no varying direction")
    # Give the first score unit variance, retaining relative variance for L2 shrinkage.
    scale = np.sqrt(len(c) / vals[0]) / np.sqrt(vals[keep])
    projection = (c.T @ vec[:, keep]) * scale
    return mu, projection


def design(z, b):
    if b is None:
        return z
    return np.column_stack([z, b, (z[:, :, None]*b[:, None, :]).reshape(len(z), -1)])


def ridge(x, y, penalty):
    mu = x.mean(0)
    q = x-mu
    target = 2*np.asarray(y) - 1
    intercept = float(target.mean())
    gram = q.T @ q / len(q)
    gram.flat[::len(gram)+1] += penalty
    w = np.linalg.solve(gram, q.T @ (target-intercept) / len(q))
    return mu, w, np.asarray(intercept)


def linear_predict(x, head):
    mu, w, bias = head
    return (x-mu) @ w + bias


def body_data(pubs, task):
    width = 1 if task == "T1" else 4
    return np.array([p.body[:width] for p in pubs], dtype=np.float64)


def metric(rows, pred):
    y = np.array([r["label"] for r in rows])
    p = np.asarray(pred, dtype=int)
    u = np.array([r["utilities"] for r in rows])
    assert p.shape == y.shape and set(np.unique(p)) <= {0, 1}
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["pair"], []).append(i)
    ix = np.array(list(groups.values()), dtype=int)
    assert ix.shape == (len(rows)//2, 2)
    should = y[ix[:, 0]] != y[ix[:, 1]]
    flip = p[ix[:, 0]] != p[ix[:, 1]]
    entire = np.all(p[ix] == y[ix], axis=1)
    utility = float(u[np.arange(len(p)), p].mean())
    return dict(n=len(p), hvs=utility, utility=utility, pairs=len(ix),
                accuracy=float(np.mean(y == p)), ba=float(np.mean([(y[y==i]==p[y==i]).mean()
                for i in (0, 1)])), pair_exact=int(entire.sum()), should=int(should.sum()),
                should_any_flip=int((should & flip).sum()), should_correct_flip=int((should & entire).sum()),
                invariant=int((~should).sum()), false_flip=int((~should & flip).sum()))


def select(rows, xx, b):
    split = folds(rows)
    y = np.array([r["label"] for r in rows])
    conds = ("A_fusion", *B_ARMS)
    oof = {(arm, k, a):np.zeros(len(y), dtype=np.int8)
           for arm in conds for k in RANKS for a in PENALTIES}
    for train, val, _ in split:
        bm, bs = b[train].mean(0), np.maximum(b[train].std(0), 1e-8)
        for source, x in xx.items():
            mu, v = pca(x[train])
            z = (x-mu) @ v
            for arm in (("A_fusion", source) if source == "B_no_body" else (source,)):
                body = (b-bm)/bs if arm == "A_fusion" else None
                for k in RANKS:
                    q = design(z[:, :k], body)
                    for a in PENALTIES:
                        head = ridge(q[train], y[train], a)
                        oof[arm, k, a][val] = linear_predict(q[val], head) > 0
    scores = {key:metric(rows, preds) for key, preds in oof.items()}
    picks, grids = {}, {}
    for family, arms in (("A", ("A_fusion",)), ("B", B_ARMS)):
        candidates = []
        for k in RANKS:
            for a in PENALTIES:
                panel = {arm:scores[arm, k, a] for arm in arms}
                candidates.append(dict(rank=k, penalty=a, oof=panel,
                    hvs=float(np.mean([m["hvs"] for m in panel.values()])),
                    ba=float(np.mean([m["ba"] for m in panel.values()]))))
        best = max(candidates, key=lambda v:(v["hvs"], v["ba"], -v["rank"], v["penalty"]))
        picks[family] = dict(rank=best["rank"], penalty=best["penalty"])
        grids[family] = candidates
    return dict(selected=picks, candidates=grids, validation_worlds=[v for _, _, v in split],
                rule="4-fold OOF by training world. Max HVS, then BA, then lower rank and larger penalty. "
                     "B uses one shared rank and penalty, averaging OOF metrics over its four interfaces.")


def fit_readouts(xx, b, y, selected):
    params = {}
    for arm in ARMS:
        family = arm[0]
        source = "B_no_body" if family == "A" else arm
        x = xx[source]
        k, penalty = selected[family]["rank"], selected[family]["penalty"]
        mu, v = pca(x)
        v = v[:, :k]
        z = (x-mu) @ v
        bm, bs = b.mean(0), np.maximum(b.std(0), 1e-8)
        q = design(z, (b-bm)/bs if arm == "A_fusion" else None)
        params[arm] = (mu, v, bm, bs, *ridge(q, y, penalty))
    return params


def decision(arm, h, b, weights):
    mu, v, bm, bs, *head = weights
    q = design((h-mu) @ v, (b-bm)/bs if arm == "A_fusion" else None)
    return linear_predict(q, head)


def oracle(rows):
    u = np.array([r["utilities"] for r in rows])
    pred = np.zeros(len(u), dtype=int)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["text"], []).append(i)
    for ix in groups.values():
        mean = u[ix].mean(0)
        pred[ix] = int(mean[1]-mean[0] > 1e-12)
    full = metric(rows, np.argmax(u, axis=1))
    nob = metric(rows, pred)
    return dict(full=full, no_body=nob, theoretical_body_hvs=full["hvs"]-nob["hvs"])


def contrast(rows, scores, high, low):
    y = np.array([r["label"] for r in rows])
    u = np.array([r["utilities"] for r in rows])
    p, q = (scores[a] > 0 for a in (high, low))
    diff = u[np.arange(len(y)), p.astype(int)]-u[np.arange(len(y)), q.astype(int)]
    block = np.array([r["block"] for r in rows])
    bins = [np.flatnonzero(block == w) for w in sorted(set(block))]
    ix = np.random.default_rng(SEED).integers(0, len(bins), (10000, len(bins)))
    def interval(sums, sizes):
        bootstrap = sums[ix].sum(1) / sizes[ix].sum(1)
        return bootstrap, sums.sum()/sizes.sum()
    samples, m = interval(np.array([diff[ix].sum() for ix in bins]), np.array([len(ix) for ix in bins]))
    acc = (p==y).astype(int) - (q==y)
    cls = [interval(np.array([acc[ii][y[ii]==c].sum() for ii in bins]),
                    np.array([np.sum(y[ii]==c) for ii in bins])) for c in (0, 1)]
    def ci(values, mean):
        lo, hi = np.quantile(values, [.025, .975])
        return dict(mean=float(mean), lo=float(lo), hi=float(hi), blocks=len(bins))
    return dict(hvs=ci(samples, m), ba=ci((cls[0][0]+cls[1][0])/2, (cls[0][1]+cls[1][1])/2))


def hash_basis(model, task, dim):
    path = R4 / "results_stage2" / model / "extras" / f"{task}_basis.npy"
    info = read(path.with_name(f"{task}_selection.json"))
    value = np.load(path, allow_pickle=False)
    wanted = next(c for c in info["candidates"] if c["seed"] == info["selected_seed"])
    if value.shape != (2, 4, dim) or array_sha(value) != wanted["basis_sha256"]:
        raise RuntimeError(f"R4 M1 basis mismatch: {path}")
    return value, dict(seed=info["selected_seed"], sha256=array_sha(value), file_sha256=digest(path))


def run_task(model, engine, directory, task):
    start = time.perf_counter()
    manifest = read(LOCK / "manifest.json")["files"]
    paths = {s:LOCK / f"{task}_{s}.json" for s in ("train", "test")}
    split_digest = {s:digest(p) for s, p in paths.items()}
    assert all(split_digest[s] == manifest["benchmark_locked/"+p.name] for s, p in paths.items())
    basis, meta = hash_basis(model, task, engine.dim)
    tr = read(paths["train"])
    pubs = public(tr)
    neutral = np.asarray([p.body for p in pubs]).mean(0)
    meta.update(neutral_training_body=neutral.tolist(), slots=4,
                placement="after native user header, before public scene")
    from inspect import getfile
    eng_path = Path(getfile(type(engine)))
    identity = json.dumps(dict(model=model, dim=engine.dim, splits=split_digest, basis=meta["sha256"],
                               implementation=digest(Path(__file__)), engine_sha256=digest(eng_path)),
                          sort_keys=True)
    xf = lambda pubs, split: features(pubs, engine, task, basis, neutral, identity, split, directory)
    train_x = xf(pubs, "train")
    b = body_data(pubs, task)
    cv = select(tr, train_x, b)
    heads = fit_readouts(train_x, b, [r["label"] for r in tr], cv["selected"])
    head_path = directory / f"{task}_body_heads.npz"
    atomic_npz(head_path, **{f"{a}_{i}":w for a, ws in heads.items() for i, w in enumerate(ws)})
    test = read(paths["test"])
    assert len(test) == {"T1":192, "T3":384}[task]
    assert not ({r["block"] for r in tr} & {r["block"] for r in test})
    tp = public(test)
    test_x = xf(tp, "test")
    b_test = body_data(tp, task)
    def predict_views(xx, bs):
        return {a:decision(a, xx["B_no_body" if a.startswith("A") else a], bs, heads[a]) for a in ARMS}
    train_z, z = predict_views(train_x, b), predict_views(test_x, b_test)
    rows = []
    for i, row in enumerate(test):
        info = {k:row[k] for k in ("id", "block", "pair", "text", "body", "label", "utilities")}
        info["arms"] = {}
        for a in ARMS:
            action = int(z[a][i] > 0)
            info["arms"][a] = dict(action=action, decision_score=float(z[a][i]), utility=row["utilities"][action])
        rows.append(info)
    replay = {}
    for a in B_ARMS:
        text, prefix = fields(tp[0], a, task, basis, neutral)
        hidden = engine.hidden(text, mode="native", prefix=prefix)
        replay[a] = dict(id=test[0]["id"], hidden_sha256=array_sha(hidden),
                         cached_hidden_sha256=array_sha(test_x[a][0]))
        if replay[a]["hidden_sha256"] != replay[a]["cached_hidden_sha256"]:
            raise RuntimeError(f"GPU feature replay mismatch {task} {a}")
    contrasts = {f"{a}-minus-{b}":contrast(test, z, a, b) for a,b in DIFFS}
    ceil = oracle(test)
    for c in contrasts.values():
        c["fraction_of_oracle_body_gap"] = c["hvs"]["mean"] / ceil["theoretical_body_hvs"]
    files = [head_path, *(directory / f"{task}_{s}_{a}_features.npz" for s in paths for a in B_ARMS)]
    summary = dict(task=task, model=model, arms={a:metric(test, z[a]>0) for a in ARMS},
                   train_arms={a:metric(tr, train_z[a]>0) for a in ARMS},
                   contrasts=contrasts, oracle=ceil, basis=meta, selected=cv["selected"],
                   split_sha256=split_digest, seconds=time.perf_counter()-start, replay=replay)
    dump(directory/f"{task}_body.json", dict(**summary, cv=cv, extraction_id=json.loads(identity),
                                             artifacts={p.name:digest(p) for p in files}, rows=rows))
    print(f"{model} {task} body complete: {summary['seconds']:.1f}s", flush=True)
    return summary


def run(model, engine, out):
    d = (Path(out) / model).resolve()
    if not d.is_relative_to(HERE) or model not in {"2b", "4b"}:
        raise ValueError("Body outcomes must be below this study directory")
    d.mkdir(parents=True, exist_ok=True)
    return {t:run_task(model, engine, d, t) for t in ("T1", "T3")}
