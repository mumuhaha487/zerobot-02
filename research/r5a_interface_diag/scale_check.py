"""CPU-only paired scale contrasts, clustered by locked held-out world."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LOCK = HERE.parent / "r4_2b4b_cog" / "benchmark_locked"
SEED = 440731
BOOT = 10000
BUCKETS = ("0", "32", "64", "128")
T2_ARMS = ("r4_mlp", "raw_ridge", "raw_yesno", "native_zero", "native_short96")
BODY_ARMS = ("A_fusion", "B_prefix", "B_text")
FIELDS = ("agreement", "route", "cost", "balance")


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def align(locked, rows):
    by_id = {r["id"]:r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != {r["id"] for r in locked}:
        raise ValueError("Scale endpoints do not cover the locked trial IDs exactly")
    ordered = [by_id[r["id"]] for r in locked]
    for a,b in zip(locked, ordered, strict=True):
        if any(a[k] != b[k] for k in ("id","block","pair","label")):
            raise ValueError(f"Scale metadata differs at {a['id']}")
    return ordered


class Panel:
    def __init__(self, rows):
        self.rows = rows
        self.labels = np.array([r["label"] for r in rows], dtype=int)
        worlds = sorted({r["block"] for r in rows})
        self.worlds = len(worlds)
        self.b = np.array([worlds.index(r["block"]) for r in rows])
        pairs = defaultdict(list)
        for i,r in enumerate(rows):
            pairs[r["pair"]].append(i)
        self.pair = np.asarray(list(pairs.values()), dtype=int)
        if self.pair.shape != (len(rows)//2, 2):
            raise ValueError("Pairs must have two members")
        self.pb = self.b[self.pair[:,0]]
        assert np.array_equal(self.pb, self.b[self.pair[:,1]])
        self.samples = np.random.default_rng(SEED).integers(0,self.worlds,(BOOT,self.worlds))

    def counter(self, block, values):
        return np.bincount(block, weights=values, minlength=self.worlds)

    def ratio(self, block, num, den):
        n, d = self.counter(block, num), self.counter(block, den)
        bd = d[self.samples].sum(1)
        if np.any(bd <= 0):
            raise ValueError("An empty denominator in the world-cluster bootstrap")
        return n.sum()/d.sum(), n[self.samples].sum(1)/bd

    def mean(self, values):
        return self.ratio(self.b, values, np.ones(len(values)))

    def action_metrics(self, actions):
        p = np.asarray(actions)
        if p.shape != self.labels.shape or not np.isin(p, (0,1)).all():
            raise ValueError("Invalid action vector")
        ok = p == self.labels
        c = [self.ratio(self.b, ok & (self.labels==y), self.labels==y) for y in (0,1)]
        ba = (c[0][0]+c[1][0])/2, (c[0][1]+c[1][1])/2
        pair_ok = np.all(ok[self.pair], axis=1)
        pr = self.ratio(self.pb, pair_ok, np.ones(len(pair_ok)))
        return {"ba":ba, "pair_rate":pr}


def estimate(param):
    point, samples = param
    lo, hi = np.quantile(samples, [.025,.975])
    return dict(mean=float(point), lo=float(lo), hi=float(hi))


def difference(large, small):
    return estimate((large[0]-small[0], large[1]-small[1]))


def comparison(stats):
    return {m:dict(model_2b=estimate(v), model_4b=estimate(stats["4b"][m]),
                   delta_4b_minus_2b=difference(stats["4b"][m], v))
            for m, v in stats["2b"].items()}


def t4_panel(panel, rows):
    fields = {k:0 for k in FIELDS}
    valid, complete, joint = 0, [], 0
    for i,row in enumerate(rows):
        ledger = row["ledger"]
        parsed, expected = ledger["parsed"], row["expected_ledger"]
        oks = [parsed[k] is not None and parsed[k] == expected[k] for k in FIELDS]
        exact = all(oks)
        parseable = all(parsed[k] is not None for k in FIELDS)
        assert exact == ledger["exact"] and parseable == ledger["parseable"]
        assert row["correct"] == (row["action"] == panel.labels[i])
        for k, ok in zip(FIELDS, oks, strict=True):
            assert ledger["correct_fields"][k] == ok
            fields[k] += int(ok)
        valid += int(parseable)
        complete.append(exact)
        joint += int(row["correct"] and exact)
    n = len(rows)
    stats = panel.action_metrics([r["action"] for r in rows])
    stats["ledger_rate"] = panel.mean(complete)
    counts = dict(n=n, fields_correct={"gauge" if k=="agreement" else k:v for k,v in fields.items()},
                  format_valid=valid, format_valid_rate=valid/n, all_correct=sum(complete),
                  all_correct_among_valid=sum(complete)/valid if valid else None,
                  action_and_ledger_correct=joint, action_and_ledger_correct_rate=joint/n)
    return stats, counts


def run(out):
    d = Path(out).resolve()
    if not d.is_relative_to(HERE):
        raise ValueError("Write scale summary in the R5A study directory")
    manifest = read(LOCK/"manifest.json")["files"]
    sources = {}
    result = dict(design=dict(replicates=BOOT, seed=SEED, cluster="locked held-out world",
                  interval="pointwise two-sided 95% percentile; same world draws for every paired endpoint",
                  ba="reweight both observed classes equally within every bootstrap draw",
                  joint="same trial; action and ledger were requested independently"),
                  source_sha256=sources, t2={}, t4={}, body={}, t4_diagnostics={})
    for task in ("T2", "T4", "T1", "T3"):
        f = LOCK/f"{task}_test.json"
        assert digest(f) == manifest["benchmark_locked/"+f.name]
        rows = read(f)
        panel = Panel(rows)
        filename = task.lower()+".json" if task in ("T2","T4") else task+"_body.json"
        raw = {}
        for m in ("2b","4b"):
            source = d/m/filename
            sources[f"{m}/{filename}"] = digest(source)
            raw[m] = read(source)
        if task == "T2":
            data = {m:align(rows, r["rows"]) for m, r in raw.items()}
            for a in T2_ARMS:
                result["t2"][a] = comparison({m:panel.action_metrics([r["arms"][a]["action"] for r in s])
                                              for m,s in data.items()})
        elif task == "T4":
            for key in BUCKETS:
                vals, diag = {}, {}
                for m in ("2b", "4b"):
                    vals[m], diag[m] = t4_panel(panel, align(rows, raw[m]["rows"][key]))
                    ba = vals[m]["ba"]
                    diag[m]["ba_minus_50pct"] = estimate((ba[0]-.5, ba[1]-.5))
                result["t4"][key] = comparison(vals)
                result["t4_diagnostics"][key] = diag
        else:
            data = {m:align(rows, r["rows"]) for m, r in raw.items()}
            result["body"][task] = {}
            for a in BODY_ARMS:
                metrics = {}
                for m, items in data.items():
                    v = [r["utilities"][s["arms"][a]["action"]] for r,s in zip(rows, items, strict=True)]
                    assert v == [s["arms"][a]["utility"] for s in items]
                    metrics[m] = {"hvs":panel.mean(v)}
                result["body"][task][a] = comparison(metrics)
    dest = d/"paired_scale.json"
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    tmp.replace(dest)
    return result


def smoke():
    import tempfile
    rows = read(LOCK/"T4_test.json")
    a = Panel(rows)
    y = a.labels
    for action, score in ((y,1.),(1-y,0.),(np.zeros_like(y),.5)):
        z = a.action_metrics(action)
        assert estimate(z["ba"]) == dict(mean=score, lo=score, hi=score)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        d = Path(tmp)
        for m in ("2b","4b"):
            sub = d / m
            sub.mkdir()
            for t in ("T1","T2","T3","T4"):
                ls = read(LOCK/f"{t}_test.json")
                data = []
                for i,r in enumerate(ls):
                    p = r["label"] if m == "4b" else 1 - r["label"]
                    row = {k:r[k] for k in ("id","block","pair","label")}
                    if t == "T4":
                        good = m == "4b"
                        expected = dict(agreement="match", route="pearl", cost=35, balance=10)
                        parsed = expected.copy() if good else {k:None for k in FIELDS}
                        row.update(action=p, correct=good, expected_ledger=expected,
                                   ledger=dict(parsed=parsed, correct_fields={k:good for k in FIELDS},
                                               exact=good, parseable=good))
                    else:
                        row.update(arms={k:dict(action=p, utility=r["utilities"][p]) for k in
                                         (T2_ARMS if t=="T2" else BODY_ARMS)})
                    data.append(row)
                # Test that models need not serialize the same row order.
                if m == "4b":
                    data.reverse()
                name = t.lower()+".json" if t in ("T2","T4") else t+"_body.json"
                (sub/name).write_text(json.dumps(dict(rows={k:data for k in BUCKETS} if t=="T4" else data)))
        result = run(d)
        one = dict(mean=1., lo=1., hi=1.)
        assert result["t2"]["raw_ridge"]["ba"]["delta_4b_minus_2b"] == one
        assert result["t4"]["32"]["ledger_rate"]["delta_4b_minus_2b"] == one
        assert result["t4_diagnostics"]["0"]["2b"]["all_correct_among_valid"] is None
        assert result["t4_diagnostics"]["128"]["4b"]["action_and_ledger_correct"] == len(rows)
    print("Paired scale smoke passed: sign, cluster BA, rates, zero validity and ID realignment")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE/"results")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        smoke()
    else:
        run(args.out)
