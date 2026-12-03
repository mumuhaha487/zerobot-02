"""Synthetic, analytically scored panels with no access to the held-out benchmark."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import score


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf8")


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


class Synthetic:
    def __init__(self, root):
        self.data, self.out = root/"data", root/"results"
        self.source = root/"synthetic_manifest.json"
        self.answers = {}
        cfg = dict(seeds=score.SEEDS, arms=score.ARMS, train_sha256={})
        meta, source = {}, {}
        for t in score.TASKS:
            src_hash = hashlib.sha256(t.encode()).hexdigest()
            n_pairs = 4 if t == "T1" else 8
            rows, pub = [], []
            for w in range(24):
                world = f"world.{w:02d}"
                for j in range(n_pairs):
                    flip = j < n_pairs//2
                    collides = t == "T3" and flip and w * (n_pairs//2) + j < 54
                    for side in range(2):
                        label = int(flip and side)
                        val = .25 if side == 0 else (.26 if collides else .75)
                        obs = dict(id=f"{t}.{w}.{j}.{side}", block=world, text=f"text.{w}.{j}",
                                   body=[val, .6, .7, .1])
                        pub.append(obs)
                        rows.append(dict(**obs, task=t, pair=f"{w}.{j}", label=label,
                                         utilities=[float(label == 0), float(label == 1)]))
            self.answers[t] = rows
            for split, origin in (("train","train"),("public","test")):
                name = f"{t}_{split}.jsonl"
                lines(self.data/name, pub if split == "public" else [dict(sample="synthetic input")])
                sha = score.digest(self.data/name)
                source[f"benchmark_locked/{t}_{origin}.json"] = src_hash
                meta[name] = dict(sha256=sha, source_sha256=src_hash)
                if split == "train":
                    cfg["train_sha256"][t] = sha
        write(self.source, dict(files=source))
        write(self.data/"manifest.json", meta)
        train_id = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        cfg["train_id"] = train_id
        write(self.out/"protocol.json", cfg)
        locked = ["protocol.json"]
        for t in score.TASKS:
            selection = f"logs/{t}_selection.json"
            write(self.out/selection, dict(task=t,train_id=train_id))
            locked.append(selection)
            for a in score.ARMS:
                for i,s in enumerate(score.SEEDS):
                    identity = dict(task=t,arm=a,seed=s)
                    tag = f"{t}_{a}_{s}"
                    weight, log = f"weights/{tag}.pt", f"logs/{tag}.json"
                    write(self.out/weight, identity)
                    wh = score.digest(self.out/weight)
                    write(self.out/log, dict(**identity, weights_sha256=wh, train_id=train_id))
                    locked.extend((weight,log))
                    predictions = []
                    for row in self.answers[t]:
                        w = int(row["block"].split(".")[-1])
                        perfect = a in ("m1","m2") and w < 6*(i+1)
                        pred = row["label"] if perfect else 0
                        predictions.append(dict(**identity,id=row["id"],block=row["block"],
                                                pred=pred,score=1 if pred else -1))
                    p = self.out/"predictions"/(tag+".jsonl")
                    lines(p,predictions)
                    write(self.out/"timing"/(tag+".json"), dict(**identity, weight_sha256=wh,
                          predictions_sha256=score.digest(p), public_sha256=meta[f"{t}_public.jsonl"]["sha256"]))
        write(self.out/"model_lock.json", dict(train_id=train_id,
              sha256={p:score.digest(self.out/p) for p in locked}))


class ScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.f = Synthetic(Path(tmp.name))

    def call(self):
        return score.score(self.f.out, data=self.f.data, benchmark_manifest=self.f.source)

    def test_analytic_metrics_and_paired_seed_world_ci(self):
        with patch.object(score,"read_locked",side_effect=lambda task,_: self.f.answers[task]) as reader:
            result = self.call()
            self.assertEqual(reader.call_count, 2)
        self.assertEqual(result["verification"]["verified_fits"], 30)
        self.assertFalse(result["bootstrap"]["seeds_resampled"])
        worlds = np.arange(24)
        frac = np.mean([worlds < n for n in (6,12,18)],axis=0)
        resample = np.random.default_rng(66024).integers(0,24,(10000,24))
        delta_ci = np.quantile((.25*frac)[resample].mean(axis=1), [.025,.975])
        for t in score.TASKS:
            actual = result["tasks"][t]
            m1 = actual["arms"]["m1"]
            self.assertEqual(m1["accuracy"]["mean"], .875)
            self.assertEqual(m1["pair_exact"]["mean"], .75)
            self.assertEqual(m1["false_flip"]["mean"], 0)
            self.assertEqual(m1["should_correct"]["per_seed"],dict(zip(score.SEEDS,(.25,.5,.75))))
            self.assertEqual(m1["should_correct"]["seed_sd"], .25)
            delta = actual["contrasts"]["m1-fixed"]["hvs"]
            np.testing.assert_allclose([delta["lo"], delta["hi"]], delta_ci, atol=1e-14)
            self.assertEqual(delta["mean"], .125)
            self.assertTrue(actual["verdict"]["m1"]["beats_both_controls"])
            null = actual["contrasts"]["m2-m1"]["hvs"]
            self.assertEqual((null["lo"],null["hi"]),(0,0))
        c = result["tasks"]["T3"]["arms"]["m1"]
        self.assertEqual(c["collision_exact"]["denominator"],54)
        self.assertEqual(c["collision_trial"]["denominator"],108)
        self.assertAlmostEqual(c["collision_exact"]["mean"],42/54)
        self.assertAlmostEqual(c["collision_trial"]["mean"],.5+.5*(42/54))

    def test_no_answers_opened_for_corrupt_artifacts(self):
        paths = [self.f.out/"model_lock.json",self.f.out/"weights/T3_m2_303.pt",
                 self.f.out/"logs/T3_m2_303.json",self.f.out/"predictions/T3_m2_303.jsonl",
                 self.f.data/"T3_train.jsonl",self.f.data/"T3_public.jsonl"]
        with patch.object(score,"read_locked",side_effect=AssertionError("opened answers")) as reader:
            for path in paths:
                with self.subTest(name=path.name):
                    original = path.read_bytes()
                    path.write_bytes(original + b"!")
                    with self.assertRaises(ValueError):
                        self.call()
                    path.write_bytes(original)
            receipt = self.f.out/"timing"/"T3_m2_303.json"
            original = score.read(receipt)
            for key in ("weight_sha256","public_sha256","predictions_sha256"):
                with self.subTest(key=key):
                    write(receipt, dict(original, **{key:"stale"}))
                    with self.assertRaises(ValueError):
                        self.call()
            reader.assert_not_called()

    def test_invariant_false_flip_is_pair_level(self):
        rows = [r for r in self.f.answers["T1"] if r["pair"]=="0.2"]
        self.assertEqual([r["label"] for r in rows],[0,0])
        c = score.counts(rows,{r["id"]:n for n,r in enumerate(rows)})
        self.assertEqual(c["accuracy"], [1,2])
        self.assertEqual(c["pair_exact"], [0,1])
        self.assertEqual(c["false_flip"], [1,1])
        self.assertEqual(c["should_correct"], [0,0])


if __name__ == "__main__":
    unittest.main()
