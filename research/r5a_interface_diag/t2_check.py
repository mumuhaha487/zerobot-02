"""Independent CPU check for T2 trial scores and grouped CV. Does not open a model."""
import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import t2
from t2_probe import LAMBDAS, RANKS, apply, factors, ridge


def measure(samples, values):
    groups = defaultdict(list)
    correct = accepts = 0
    hits, totals = [0, 0], [0, 0]
    for r, z in zip(samples, values, strict=True):
        action = int(z > 0)
        label = r["label"]
        ok = action == label
        accepts += action
        correct += ok
        hits[label] += ok
        totals[label] += 1
        groups[r["pair"]].append(ok)
    assert all(len(v) == 2 for v in groups.values())
    exact = sum(all(v) for v in groups.values())
    return {"correct": correct, "pair_exact": exact, "pairs": len(groups), "accept": accepts,
            "pair_rate": exact / len(groups), "rows": len(samples),
            "ba": (hits[0] / totals[0] + hits[1] / totals[1]) / 2}


def independent_ridge(train, target, labels, rank, penalty):
    """Primal PCA via SVD and an explicit ridge solve (the fitter uses a dual eigensystem)."""
    train, target = train.astype(np.float64), target.astype(np.float64)
    m, sd = train.mean(0), train.std(0)
    sd = np.maximum(sd, max(np.median(sd) * .2, 1.e-4))
    standardized = (train - m) / sd
    _, sv, vt = np.linalg.svd(standardized, full_matrices=False)
    k = min(rank, int((sv**2 > max(1.e-10, sv[0]**2 * 1.e-11)).sum()))
    w = vt[:k].T * (len(train)**.5 / sv[0])
    a, b = standardized @ w, ((target - m) / sd) @ w
    y = 2. * np.asarray(labels) - 1.
    beta = np.linalg.solve(a.T @ a + penalty * len(a) * np.eye(k), a.T @ (y - y.mean()))
    return y.mean() + b @ beta


def check(out, model):
    path = out / model / "t2.json"
    obj = t2.read(path)
    tr, te = map(t2.rows().get, ("train", "test"))
    assert len(tr) == 192 and len(te) == 128 and obj["primary"] == t2.PRIMARY
    folder = path.parent / "t2_cache"
    assert t2.sha(folder / "probes.json") == obj["probe_evidence_sha256"]
    probes = t2.read(folder / "probes.json")
    assert all(t2.sha(folder / p) == v for p, v in probes["hidden_sha256"].items())
    assert len(probes["hidden_sha256"]) == 40
    for a, b in zip(obj["rows"], te, strict=True):
        assert all(a[k] == b[k] for k in ("id", "pair", "block", "family", "label"))
    assert obj["identity"]["lock"] == t2.LOCK_SHA
    assert obj["identity"]["questions"] == list(t2.QUESTIONS)
    assert obj["identity"]["engine_words"][:2] == [7414, 2308]
    assert obj["identity"]["native_token_gate"]
    assert set(obj["summary"]) == set(t2.PRIMARY) | {"raw_batched", "query_hidden_ridge"}
    short_counts = []
    for arm, main in obj["summary"].items():
        values = []
        for r in obj["rows"]:
            detail = r["arms"][arm]
            val = detail["score"]
            assert np.isfinite(val) and (val > 0) == detail["action"]
            if arm in t2.QUERY_ARMS:
                a, b = detail["accept_query"], detail["decline_query"]
                assert val == a["margin"] - b["margin"]
                assert detail["bare_score"] == a["bare_margin"] - b["bare_margin"]
                limit = t2.QUERY_ARMS[arm][1]
                assert all(0 <= e["tokens"] <= limit for e in (a, b))
                if arm == "native_short96":
                    short_counts.extend([a["tokens"], b["tokens"]])
            values.append(val)
        assert all(main[k] == v for k, v in measure(te, values).items())
        for fam, result in main["families"].items():
            ix = [i for i, r in enumerate(te) if r["family"] == fam]
            assert len(ix) == 32
            fam_result = measure([te[i] for i in ix], [values[i] for i in ix])
            assert result == fam_result
    assert sum(short_counts) == obj["short_tokens"]["total"] and len(short_counts) == 256
    ridge_maxerr = {}
    for name, cv in obj["cv"].items():
        assert len(cv["folds"]) == 8 and cv["train_worlds"] == 96
        worlds = [w for f in cv["folds"] for w in f["heldout_worlds"]]
        assert len(set(worlds)) == len(worlds) == 96
        for f in cv["folds"]:
            matching = [r for r in tr if r["block"] in f["heldout_worlds"]]
            assert len(matching) == f["rows"] and all(r["template"] == f["template"] for r in matching)
        chosen = max(cv["candidates"], key=lambda x: (x["pair_exact"], x["ba"], -x["rank"], x["lambda"]))
        assert (chosen["rank"], chosen["lambda"]) == (cv["selected"]["rank"], cv["selected"]["lambda"])
        assert cv["selected"]["oof"] == measure(tr, cv["oof_scores"])
        assert obj["train"][name]["pair_exact"] == measure(tr, probes["scores"][name]["train"])["pair_exact"]
        kind = {"raw_ridge": "plain", "query_hidden_ridge": "question_diff"}[name]
        xtr = t2.get_h(tr, folder, "train", kind)
        xte = t2.get_h(te, folder, "test", kind)
        replay_z = independent_ridge(xtr, np.concatenate((xtr, xte)), [r["label"] for r in tr],
                                     chosen["rank"], chosen["lambda"])
        recorded = probes["scores"][name]["train"] + [r["arms"][name]["score"] for r in obj["rows"]]
        ridge_maxerr[name] = float(np.abs(replay_z - recorded).max())
        assert ridge_maxerr[name] < 1.e-8, (name, ridge_maxerr[name])
    old_raw = obj["old_raw_check"]
    old_mlp = obj["mlp_replay"]
    expected = 2 if model == "2b" else 11
    src = t2.R4 / "results_stage2" / model
    for data, arm, target in ((src / "T2_test_trials.json", "lm_no_body", "r4_mlp"),
                              (src / "forced" / "T2_test_trials.json", "forced_yesno", "raw_yesno")):
        base = t2.read(data)["rows"]
        assert [r["id"] for r in base] == [r["id"] for r in te]
        fresh = np.array([r["arms"][target]["score"] for r in obj["rows"]])
        prior = np.array([r["arms"][arm]["decision_logit"] for r in base])
        seen = old_mlp["test"]["new_fit"] if target == "r4_mlp" else old_raw
        assert float(abs(fresh - prior).max()) == seen["max_abs_score_diff"]
        assert int(((fresh > 0) != (prior > 0)).sum()) == seen["action_mismatches"]
    assert old_mlp["test"]["reference"]["pair_exact"] == expected
    assert old_mlp["train"]["reference"]["pair_exact"] == 96
    replay = all(old_mlp[s][k]["action_mismatches"] == 0 for k in ("new_fit", "archived_weights")
                 for s in ("train", "test"))
    return {"model": model, "trial_scores": 128 * len(obj["summary"]), "checked_family_tables": 28,
            "mlp_actions_match_r4b": replay, "raw_actions_match_r4b": old_raw["action_mismatches"] == 0,
            "independent_ridge_max_abs_score_diff": ridge_maxerr,
            "raw_r4b_max_abs_score_diff": old_raw["max_abs_score_diff"], "t2_sha256": t2.sha(path)}


def self_test():
    all_rows = t2.rows()
    tr = all_rows["train"]
    rng = np.random.default_rng(87031)
    x = rng.normal(size=(192, 84))
    q = rng.normal(size=(32, 84))
    y = np.array([r["label"] for r in tr])
    correct = np.zeros(len(y), dtype=bool)
    for label, n in ((0, 67), (1, 54)):
        correct[np.flatnonzero(y == label)[:n]] = True
    fixture = np.where(correct, y, 1 - y)
    assert measure(tr, fixture)["ba"] == (67 / 96 + 54 / 96) / 2
    f = factors(x, q, y)
    # Reference solution fits ridge against the explicit SVD coordinate matrix.
    m, sd = x.mean(0), x.std(0)
    u, s, vt = np.linalg.svd((x - m) / sd, full_matrices=False)
    k, l = 8, .25
    a, b = u[:, :k] * s[:k] * (len(y) ** .5 / s[0]), (q - m) / sd @ vt[:k].T * (len(y) ** .5 / s[0])
    beta = np.linalg.solve(a.T @ a / len(y) + l * np.eye(k), a.T @ (2 * y - 1) / len(y))
    assert np.allclose(b @ beta, apply(f, k, l), atol=1.e-12)
    z, cv = ridge(tr, x, q)
    assert len(z["train"]) == 192 and len(z["test"]) == 32
    assert len(cv["candidates"]) == len(RANKS) * len(LAMBDAS) and len(cv["folds"]) == 8
    assert measure(tr, cv["oof_scores"]) == cv["selected"]["oof"]
    for model, expected in (("2b", 2), ("4b", 11)):
        for split in ("train", "test"):
            rs = all_rows[split]
            path = t2.R4 / "results_stage2" / model / f"T2_{split}_trials.json"
            recorded = t2.read(path)["rows"]
            assert [r["id"] for r in rs] == [r["id"] for r in recorded]
            z = [r["arms"]["lm_no_body"]["decision_logit"] for r in recorded]
            assert measure(rs, z)["pair_exact"] == (96 if split == "train" else expected)

    class Fake:
        def __init__(self):
            self.calls = 0

        def hidden(self, text, mode):
            self.calls += 1
            return np.array([len(text), ord(text[-1])], dtype=np.float32)

        def query_many(self, texts, mode, budget):
            self.calls += 1
            return [{"margin": -2.5 if t2.QUESTIONS[1] in t else 1.25, "tokens": budget,
                     "bare_margin": 0., "private_test_string": "discard"} for t in texts]

    with TemporaryDirectory(dir=t2.HERE, prefix="cpu_test_") as temp:
        folder, e = Path(temp), Fake()
        small = tr[:20]
        t2.hidden_parts(e, small, folder, "train", "plain")
        assert e.calls == 20 and t2.get_h(small, folder, "train", "plain").shape == (20, 2)
        t2.hidden_parts(e, small, folder, "train", "plain")
        assert e.calls == 20
        a = t2.collect_query(e, small, folder, "arm", "native", 96)
        assert e.calls == 23 and all(r["score"] == 3.75 for r in a)
        assert "private_test_string" not in repr(a)
        assert a == t2.collect_query(e, small, folder, "arm", "native", 96) and e.calls == 23
    print("CPU checks passed: sealed T2 labels and archived endpoints; grouped CV, SVD/ridge equivalence, resume and score direction.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--model", choices=("2b", "4b"))
    args = parser.parse_args()
    if args.results:
        for scale in ([args.model] if args.model else ["2b", "4b"]):
            print(check(args.results, scale))
    else:
        self_test()
