"""CPU readouts for T2. CV holds out whole training templates and their worlds."""
import argparse
from pathlib import Path
import sys

import numpy as np

from t2 import R4, get_h, metric, put, read, rows, score_comparison, sha, summarize


RANKS = (4, 8, 16, 32, 64)
LAMBDAS = (.25, 1., 4.)


def factors(train, target, y):
    """PCA on training data; the first training PC has unit population variance."""
    x = np.asarray(train, dtype=np.float64)
    q = np.asarray(target, dtype=np.float64)
    mean, sd = x.mean(0), x.std(0)
    sd = np.maximum(sd, max(np.median(sd) * .2, 1.e-4))
    x, q = (x - mean) / sd, (q - mean) / sd
    values, u = np.linalg.eigh(x @ x.T)
    ix = np.flatnonzero(values > max(1.e-10, values[-1] * 1.e-11))[::-1][:max(RANKS)]
    if len(ix) == 0:
        raise ValueError("Training features contain no nonconstant components")
    v, u = values[ix], u[:, ix]
    # All coordinates share the same scaling, preserving the PCA variance ratios.
    scale = np.sqrt(len(x) / v[0])
    train_pc = u * np.sqrt(v) * scale
    q_pc = (q @ x.T @ u) * (scale / np.sqrt(v))
    y = 2 * np.asarray(y, dtype=np.float64) - 1.
    return q_pc, train_pc.T @ (y - y.mean()) / len(y), v / v[0], float(y.mean())


def apply(f, rank, penalty):
    x, xy, var, mean = f
    return x[:, :rank] @ (xy[:rank] / (var[:rank] + penalty)) + mean


def ridge(train_rows, train, test):
    templates = sorted({r["template"] for r in train_rows})
    y = np.array([r["label"] for r in train_rows])
    grid = {(r, l): np.zeros(len(y)) for r in RANKS for l in LAMBDAS}
    folds = []
    for name in templates:
        h = np.array([r["template"] == name for r in train_rows])
        worlds = sorted({r["block"] for r, k in zip(train_rows, h) if k})
        if set(worlds) & {r["block"] for r, k in zip(train_rows, h) if not k}:
            raise ValueError("A training world straddles the two sides of a CV fold")
        f = factors(train[~h], train[h], y[~h])
        for (r, l), z in grid.items():
            z[h] = apply(f, r, l)
        folds.append(dict(template=name, heldout_worlds=worlds, rows=int(h.sum())))
    scores = {k: metric(train_rows, v) for k, v in grid.items()}
    # Match the locked primary endpoint. Prefer fewer dimensions, then stronger L2.
    best = max(grid, key=lambda k: (scores[k]["pair_exact"], scores[k]["ba"], -k[0], k[1]))
    f = factors(train, np.concatenate((train, test)), y)
    z = apply(f, *best)
    cv = {"criterion": "max OOF pair exact, then BA, lower rank, higher L2",
          "ridge_objective": "mean squared error on +/-1 labels + lambda * sum(coef**2); unpenalized intercept",
          "folds": folds, "train_worlds": len({r["block"] for r in train_rows}),
          "candidates": [{"rank": k[0], "lambda": k[1], **s} for k, s in scores.items()],
          "selected": {"rank": best[0], "lambda": best[1], "oof": scores[best]},
          "oof_scores": grid[best].tolist()}
    return {"train": z[:len(train)].tolist(), "test": z[len(train):].tolist()}, cv


def original(model, samples, train, test):
    # Run the archived estimator inside this CPU process, with its original seed and threads.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(R4))
    from protocol import Head, fit, predict, torch

    src = R4 / "results_stage2" / model
    marker = read(src / "T2_complete.json")
    for k, v in marker["sha256"].items():
        if sha(src / k) != v:
            raise ValueError("T2 historical artifact changed: " + k)
    b = {s: np.zeros((len(rs), 4), np.float32) for s, rs in samples.items()}
    learned = fit(train, b["train"], [r["label"] for r in samples["train"]])
    saved = torch.load(src / "T2_heads.pt", map_location="cpu", weights_only=True)["lm_no_body"]
    old = Head(torch.zeros((2, train.shape[1]), device="cpu"))
    old.load_state_dict(saved)
    z, audit = {}, {}
    for s, x in (("train", train), ("test", test)):
        archived = read(src / f"T2_{s}_trials.json")["rows"]
        if [r["id"] for r in samples[s]] != [r["id"] for r in archived]:
            raise ValueError("R4B reference order mismatch")
        ref = [r["arms"]["lm_no_body"]["decision_logit"] for r in archived]
        _, z[s] = predict(learned, x, b[s])
        _, old_z = predict(old.eval(), x, b[s])
        audit[s] = {"archived_weights": score_comparison(old_z, ref),
                    "new_fit": score_comparison(z[s], ref),
                    "reference": metric(samples[s], ref)}
    audit.update(trainable_parameters=sum(p.numel() for p in learned.parameters()),
                 original_seed=440731, steps=100, width=48, torch=str(torch.__version__),
                 max_abs_state_delta=max(float((a - saved[k]).abs().max()) for k, a in learned.state_dict().items()))
    return z, audit


def run(model, folder):
    samples = rows()
    scores, cv, mlp = {}, {}, None
    for kind, arm in (("plain", "raw_ridge"), ("question_diff", "query_hidden_ridge")):
        train, test = (get_h(samples[s], folder, s, kind) for s in ("train", "test"))
        if kind == "plain":
            scores["r4_mlp"], mlp = original(model, samples, train, test)
        scores[arm], cv[arm] = ridge(samples["train"], train, test)
    put(folder / "probes.json", dict(scores=scores, cv=cv, mlp_replay=mlp,
                                    train_summary={k: summarize(samples["train"], z["train"]) for k, z in scores.items()},
                                    hidden_sha256={p.name: sha(p) for p in sorted(folder.glob("*.npz"))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("2b", "4b"))
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    run(args.model, args.cache)
