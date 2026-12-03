"""CPU replay of saved PCA/ridge decisions, utilities and world-paired contrasts."""
import argparse
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from body import (ARMS, B_ARMS, DIFFS, HERE, LOCK, R4, body_data, contrast, decision,
                  digest, fit_readouts, folds, hash_basis, metric, oracle, public, read,
                  run, select, slots, text_body)


def verify(out, model, task):
    d = Path(out) / model
    result = read(d/f"{task}_body.json")
    assert result["model"] == model and result["task"] == task
    for file, checksum in result["artifacts"].items():
        assert digest(d/file) == checksum, file
    for split in ("train", "test"):
        path = LOCK/f"{task}_{split}.json"
        assert digest(path) == result["split_sha256"][split]
        rows = read(path)
        b = body_data(public(rows), task)
        with np.load(d/f"{task}_body_heads.npz", allow_pickle=False) as heads:
            logits = {}
            for arm in ARMS:
                source = "B_no_body" if arm.startswith("A") else arm
                with np.load(d/f"{task}_{split}_{source}_features.npz", allow_pickle=False) as data:
                    weights = [heads[f"{arm}_{i}"] for i in range(7)]
                    logits[arm] = decision(arm, data["hidden"], b, weights)
                expected = result["train_arms" if split == "train" else "arms"][arm]
                assert metric(rows, logits[arm]>0) == expected, arm
        if split == "train":
            continue
        assert oracle(rows) == result["oracle"]
        assert result["arms"]["B_no_body"]["should_any_flip"] == 0
        assert result["arms"]["B_neutral"]["should_any_flip"] == 0
        assert result["arms"]["A_no_body"]["should_any_flip"] == 0
        for a,bname in DIFFS:
            obs = contrast(rows, logits, a, bname)
            rec = result["contrasts"][f"{a}-minus-{bname}"]
            assert obs["hvs"] == rec["hvs"] and obs["ba"] == rec["ba"]
        for i, (r, saved) in enumerate(zip(rows, result["rows"], strict=True)):
            assert all(r[k]==saved[k] for k in ("id", "pair", "body", "text", "block", "label", "utilities"))
            for a in ARMS:
                pred = int(logits[a][i] > 0)
                cell = saved["arms"][a]
                assert cell["action"] == pred and cell["utility"] == r["utilities"][pred]
                assert abs(cell["decision_score"] - logits[a][i]) < 1e-8
    return dict(model=model, task=task, rows=len(rows), heldout_decisions=len(rows)*len(ARMS),
                arms=len(ARMS), contrasts=len(DIFFS), artifact_hashes=len(result["artifacts"]))


def smoke():
    for task in ("T1", "T3"):
        rows = read(LOCK/f"{task}_train.json")
        test = read(LOCK/f"{task}_test.json")
        pubs = public(rows)
        b = body_data(pubs, task)
        fs = folds(rows)
        assert sorted(sum((list(v) for _, v, _ in fs), [])) == list(range(len(rows)))
        assert all(not ({rows[i]["block"] for i in a} & {rows[i]["block"] for i in v}) for a,v,_ in fs)
        # Recover the archived scoring exactly, including full and missing-body bounds.
        want_ceil = oracle(test)
        for model in ("2b", "4b"):
            archive = R4/"results_stage2"/model
            scores = read(archive/"summary.json")["tasks"][task]["arms"]
            assert want_ceil["full"] == scores["oracle_full"]
            assert want_ceil["no_body"] == scores["oracle_no_body"]
            records = read(archive/f"{task}_test_trials.json")["rows"]
            assert metric(test, [r["arms"]["lm_fusion"]["action"] for r in records]) == scores["lm_fusion"]
            basis, _ = hash_basis(model, task, {"2b":2048, "4b":2560}[model])
            for i in range(0, len(rows), 2):
                left, right = pubs[i:i+2]
                assert left.text == right.text
                assert text_body(task, left.body) != text_body(task, right.body)
                assert not np.array_equal(slots(basis,left.body), slots(basis,right.body))
        rng = np.random.default_rng(100)
        vectors = {s:rng.normal(size=40) for s in sorted({p.text for p in pubs})}
        h = np.stack([vectors[p.text] for p in pubs])
        xx = {a:(h+rng.normal(scale=.02,size=h.shape) if a in ("B_text","B_prefix") else h)
              for a in B_ARMS}
        cv = select(rows, xx, b)
        head = fit_readouts(xx, b, [r["label"] for r in rows], cv["selected"])
        assert set(head) == set(ARMS)
        z = decision("A_fusion", h, b, head["A_fusion"])
        # Removing the varying body from the explicit readout fixes each pair's inputs.
        constant = np.repeat(b.mean(0, keepdims=True), len(b), axis=0)
        z0 = decision("A_fusion", h, constant, head["A_fusion"])
        assert np.any(abs(z-z0) > 1e-8)
        assert np.allclose(z0[::2], z0[1::2], atol=1e-12)
        print(f"{task}: locked R4 metrics, four-fold isolation, prefix/text information and CPU heads passed")


class Synthetic:
    dim = 2048

    def hidden(self, text, mode="native", prefix=None):
        assert mode == "native"
        key = text.encode() + (b"" if prefix is None else prefix.tobytes())
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        return rng.standard_normal(self.dim, dtype=np.float32)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pipeline-smoke", action="store_true")
    p.add_argument("--out", type=Path, default=HERE/"results")
    p.add_argument("--model", choices=("2b", "4b"))
    args = p.parse_args()
    if args.pipeline_smoke:
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            run("2b", Synthetic(), tmp)
            for t in ("T1","T3"):
                print("Synthetic CPU pipeline:", verify(tmp, "2b", t))
    elif args.smoke:
        smoke()
    else:
        for model in ([args.model] if args.model else ("2b", "4b")):
            for t in ("T1", "T3"):
                print(verify(args.out, model, t))
