"""Enumerate text keys used by the locked primary and separate appraisal probes."""

from collections import defaultdict
from hashlib import sha256
from math import ceil
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from world_locked import corpus as c


def hash_text(text):
    return sha256(text.encode("utf-8")).hexdigest()


def inventory():
    out = {}

    def add(split, kind, sign, template, text, block=None, visit=None,
            scene_visit=None, scene_template=None, proposal_template=None):
        truth = {"scene": 0, "clue": 2-sign, "free": 2-sign,
                 "social": 4-sign, "appraisal": 4-sign}[kind]
        pair = None if kind == "scene" else ":".join(
            str(k) for k in (split, kind, template, block, visit, scene_visit))
        row = dict(text=text, text_sha256=hash_text(text), split=split, kind=kind,
                   truth=truth, template=template, block=block, visit=visit,
                   scene_visit=scene_visit, scene_template=scene_template,
                   proposal_template=proposal_template, pair_id=pair)
        if text in out or (kind != "appraisal" and c.decode(text) != truth):
            raise ValueError(f"overlapping text keys or oracle disagreement: {text!r}")
        out[text] = row

    for r in c.records():
        b, v, kind, sign, split = (r[k] for k in ("block", "visit", "kind", "sign", "split"))
        frame = (b%12+v)%12
        tpl = (frame+3)%12 if kind == "clue" else frame
        proposal = (frame+4*(b//12)+v)%12 if kind == "social" else None
        add(split, kind, sign, tpl, r["text"], b, v, proposal_template=proposal)
        if split == "holdout" and kind == "clue":
            for si in range(c.VISITS):
                scene = c.block_rows(split, "scene", 0, b, si)
                add(split, "free", sign, tpl, scene+" "+r["text"], b, v, si, (b%12+si)%12)
    for split in c.SPLITS:
        for template, entry in enumerate(c.APPRAISALS[split]):
            for sign in (0, 1):
                add(split, "appraisal", sign, template, c._expand(entry, sign, ""))
    return sorted(out.values(), key=lambda r: r["text_sha256"])


def quantiles(values):
    # Nearest rank; includes the first native forward but excludes model loading.
    values = sorted(values)
    return {"n": len(values), "p50": values[ceil(.5*len(values))-1],
            "p95": values[ceil(.95*len(values))-1]}


def summarize(rows):
    confusion = [[0]*5 for _ in range(5)]
    pairs = defaultdict(list)
    wrong = []
    for r in rows:
        y, p = r["truth"], r["predicted"]
        confusion[y][p] += 1
        if p != y:
            wrong.append(r["text_sha256"])
        if r["pair_id"] is not None:
            pairs[r["pair_id"]].append(r)
    complete = [pair for pair in pairs.values() if len({x["truth"] for x in pair}) == 2]
    both = sum(all(x["truth"] == x["predicted"] for x in pair) for pair in complete)
    return {"n": len(rows), "n_correct": len(rows)-len(wrong),
            "accuracy": 1-len(wrong)/len(rows), "confusion": confusion,
            "pairs": len(complete), "both_correct": both,
            "both_correct_rate": both/len(complete) if complete else None,
            "miss_wall_ns": quantiles(r["miss_wall_ns"] for r in rows),
            "failed_text_sha256": wrong}


def metrics(rows):
    groups = defaultdict(list)
    for r in rows:
        s, k = r["split"], r["kind"]
        prefix = f"{s}/{k}"
        names = ["all_texts", prefix, prefix+"/truth/"+str(r["truth"]),
                 prefix+"/template/"+str(r["template"])]
        if k != "appraisal":
            names += [f"{s}/primary", prefix+"/block/"+str(r["block"])]
        if r["proposal_template"] is not None:
            names += [prefix+"/proposal_template/"+str(r["proposal_template"])]
        if r["scene_template"] is not None:
            names += [prefix+"/scene_template/"+str(r["scene_template"])]
        for name in names:
            groups[name].append(r)
    return {k: summarize(v) for k,v in sorted(groups.items())}
