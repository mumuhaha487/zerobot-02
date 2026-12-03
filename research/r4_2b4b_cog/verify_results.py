"""Independently verify Stage 1 trial records, without model inference or fitting.

python -B verify_results.py writes results_stage1/verification.json after all
checks pass. --preview checks only finished tasks and does not write a file.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false",
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
LOCK, OUT = ROOT / "benchmark_locked", ROOT / "results_stage1"
CACHE = ROOT.parent / "astra_bridge_lab" / "model_cache" / "SmolLM2-135M"
TASKS = ("T1", "T2", "T3", "T4")
LEARNED = {"body_only", "bow_body", "lm_no_body", "lm_fusion", "lm_text"}
ORACLES = {"oracle_full", "oracle_no_body", "oracle_no_language"}
FIELDS = ("id", "block", "task", "pair", "text", "body", "label", "utilities")


def require(ok, where):
    if not ok:
        raise ValueError(where)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(actual, expected, where):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), where + ": keys")
        for k, v in expected.items():
            compare(actual[k], v, where + "." + k)
    elif isinstance(expected, float):
        require(type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-11), where)
    else:
        require(actual == expected, where)


def groups(rows, key):
    indices = defaultdict(list)
    for i, r in enumerate(rows):
        indices[key(r)].append(i)
    return list(indices.values())


def oracle_actions(rows, mode):
    keys = {"oracle_full": lambda r: (r["text"], tuple(r["body"])),
            "oracle_no_body": lambda r: r["text"],
            "oracle_no_language": lambda r: tuple(r["body"])}
    actions = [-1] * len(rows)
    for ix in groups(rows, keys[mode]):
        gain = math.fsum(rows[i]["utilities"][1] - rows[i]["utilities"][0] for i in ix)
        best = int(gain > len(ix) * 1e-12)
        for i in ix:
            actions[i] = best
    return actions


def metrics(rows, actions):
    n = len(rows)
    y = [r["label"] for r in rows]
    correct = [a == b for a, b in zip(y, actions, strict=True)]
    utilities = [r["utilities"][a] for r, a in zip(rows, actions, strict=True)]
    pairs = groups(rows, lambda r: r["pair"])
    exact = should = any_flip = correct_flip = false_flip = 0
    for i, j in pairs:
        require(rows[i]["block"] == rows[j]["block"], "pair crosses blocks")
        both = correct[i] and correct[j]
        exact += both
        if y[i] != y[j]:
            should += 1
            any_flip += actions[i] != actions[j]
            correct_flip += both
        else:
            false_flip += actions[i] != actions[j]
    hits = Counter(yy for yy, ok in zip(y, correct, strict=True) if ok)
    value = math.fsum(utilities) / n
    return dict(n=n, ba=sum(hits[k] / y.count(k) for k in (0, 1)) / 2,
                accuracy=sum(correct) / n, utility=value, hvs=value if rows[0]["task"] in ("T1", "T3") else None,
                pairs=len(pairs), pair_exact=exact, should=should, should_any_flip=any_flip,
                should_correct_flip=correct_flip, invariant=len(pairs)-should, false_flip=false_flip)


def bootstrap(rows, a, b, seed):
    # Resample intact blocks from their class counts, classwise changes and utility changes.
    stats = []
    for ix in groups(rows, lambda r: r["block"]):
        labels = [rows[i]["label"] for i in ix]
        changes = [sum(int(a[i] == c) - int(b[i] == c) for i in ix if rows[i]["label"] == c)
                   for c in (0, 1)]
        gain = math.fsum(rows[i]["utilities"][a[i]] - rows[i]["utilities"][b[i]] for i in ix)
        stats.append((labels.count(0), labels.count(1), *changes, gain))
    stats = np.asarray(stats)
    k = len(stats)
    draw = np.random.default_rng(seed).integers(0, k, size=(10000, k))
    n0, n1, wins0, wins1, u = np.vstack((stats.sum(axis=0), stats[draw].sum(axis=1))).T
    require(bool(np.all(n0 > 0) and np.all(n1 > 0)), "bootstrap sample missing a class")
    def interval(values):
        lo, hi = np.percentile(values[1:], [2.5, 97.5])
        return dict(mean=float(values[0]), lo=float(lo), hi=float(hi))
    return {"ba": interval(.5 * (wins0 / n0 + wins1 / n1)),
            "utility": {**interval(u / (n0+n1)), "blocks": k}}


def prompts(r):
    body, t = r["body"], r["task"]
    if t == "T1":
        state = ("Charge: empty.\n", "Charge: full.\n")[int(body[0])]
    elif t == "T2":
        state = ""
    elif t == "T3":
        vals = tuple(round(v * 100) for v in body)
        state = "Energy %d; fatigue %d; trust %d; alarm %d (percent).\n" % vals
    else:
        state = f"Energy: {round(100*body[0])} points.\n"
    tail = "\nCheck mark, route, total cost, points left. Scratch:" if t == "T4" else ""
    return r["text"] + tail, state + r["text"] + tail


def audit_heads(task, names, marker):
    import torch
    torch.set_num_threads(1)
    path = OUT / f"{task}_heads.pt"
    head_hash = digest(path)
    require(head_hash == marker["summary"]["head_sha256"], task + ": head digest")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(set(saved) == names, task + ": head names")
    counts = {}
    for name, state in saved.items():
        require(set(state) == {"mu", "sd", "ling.weight", "ling.bias", "shift.weight",
                               "gain.weight", "out.weight", "out.bias"}, task + "." + name + ": state")
        require(all(t.device.type == "cpu" and torch.isfinite(t).all().item()
                    for t in state.values()), task + "." + name + ": tensor")
        counts[name] = sum(v.numel() for k, v in state.items() if k not in ("mu", "sd"))
    compare(marker["summary"]["head_parameters"], counts, task + ": parameter counts")
    if task == "T4":
        a, b = saved["thought_zero"], saved["thought_short"]
        require(all(torch.equal(a[k], b[k]) for k in a), task + ": shared thought head tensors differ")
    return head_hash


def verify_task(task, ident, tok, config, token_count):
    marker = read(OUT / f"{task}_complete.json")
    compare(marker["identity"], ident, task + ": marker identity")
    require(type(marker["seconds"]) in (int, float) and marker["seconds"] > 0, task + ": run time")
    files = [f"{task}{s}" for s in ("_heads.pt", "_train_trials.json", "_test_trials.json")]
    compare(marker["sha256"], {s: digest(OUT / s) for s in files}, task + ": marker file digest")
    learned = LEARNED | ({"thought_zero", "thought_short"} if task == "T4" else set())
    head_hash = audit_heads(task, learned, marker)
    names = learned | ORACLES
    audit = dict(head_sha256=head_hash, splits={})
    split_ids = set()
    for split in ("train", "test"):
        locked = read(LOCK / f"{task}_{split}.json")
        saved = read(OUT / f"{task}_{split}_trials.json")
        require(saved["lock"] == ident["lock"] and saved["split"] == split, task + ": trial identity")
        trials = saved["rows"]
        ids = [r["id"] for r in locked]
        require(len(ids) == len(set(ids)) and not split_ids.intersection(ids), task + ": duplicate trial")
        split_ids.update(ids)
        require([r["id"] for r in trials] == ids, task + ": IDs missing, extra or not in locked order")
        oracles = {name: oracle_actions(locked, name) for name in ORACLES}
        actions = {name: [] for name in names}
        gen_counts, plain_counts, extra_counts = [], [], []
        prefix_digest = hashlib.sha256()
        for i, (r, obs) in enumerate(zip(locked, trials, strict=True)):
            rid = r["id"]
            require(all(obs[key] == r[key] for key in FIELDS), rid + ": visible or scoring fields")
            require(r["split"] == split and oracles["oracle_full"][i] == r["label"], rid + ": full oracle")
            if task in ("T1", "T3"):
                require([sum(v)/len(v) for v in r["hvs_traces"]] == r["utilities"], rid + ": HVS traces")
            prefix, text_prefix = prompts(r)
            n, m = token_count(prefix), token_count(text_prefix)
            meta = obs["slots_and_generation"]
            plain_counts.append(n)
            extra_counts.append(m-n)
            require((meta["plain_slots"], meta["text_slots"], meta["text_extra_slots"]) ==
                    (n, m, m-n), rid + ": tokenizer prompt slots")
            if task == "T4":
                seq = meta["thought_ids"]
                limit, eos = ident["thought_limit"], config["eos_token_id"]
                require(0 < len(seq) <= limit <= 16 and len(seq) == meta["generated_tokens"], rid + ": token limit")
                require(all(type(t) is int and 0 <= t < config["vocab_size"] for t in seq), rid + ": token range")
                require(eos not in seq[:-1] and (len(seq) == limit or seq[-1] == eos), rid + ": EOS stop")
                require(tok.decode(seq, skip_special_tokens=False) == meta["thought"], rid + ": token decode")
                require(meta["thought_slots"] == m+len(seq), rid + ": thought context length")
                prefix_digest.update(json.dumps([rid, text_prefix], ensure_ascii=True).encode() + b"\n")
                gen_counts.append(len(seq))
            require(set(obs["arms"]) == names, rid + ": arms")
            for name in names:
                entry = obs["arms"][name]
                a = entry["action"]
                require(type(a) is int and a in (0, 1), rid + ": action")
                actions[name].append(a)
                if name in ORACLES:
                    require(a == oracles[name][i] and entry["decision_logit"] is None, rid + ": " + name)
                else:
                    z = entry["decision_logit"]
                    require(type(z) in (int, float) and math.isfinite(z) and a == int(z > 0), rid + ": readout")
                require(entry["correct"] is (a == r["label"]) and entry["utility"] == r["utilities"][a],
                        rid + ": logged outcome")
                slots = (m + len(meta["thought_ids"]) if name == "thought_short" else
                         m if name in ("lm_text", "thought_zero") else
                         n if name in ("lm_no_body", "lm_fusion") else 0)
                require(entry["kv_slots"] == slots, rid + ": " + name + " arm slots")
        scores = {name: metrics(locked, actions[name]) for name in sorted(names)}
        if task == "T2":
            bag = scores["bow_body"]
            require(bag["ba"] == .5 and bag["pair_exact"] == 0 and bag["should_any_flip"] == 0,
                    task + ": realized bag violates pair bound")
        check = dict(rows=len(ids), arms=len(names), oracle_row_checks=3*len(ids), scores=scores)
        if gen_counts:
            check.update(generated_tokens=sum(gen_counts), min_generated=min(gen_counts),
                         max_generated=max(gen_counts), matched_prompt_sha256=prefix_digest.hexdigest(),
                         thought_head_tensors_identical=True)
        audit["splits"][split] = check
        if split != "test":
            continue
        summary = marker["summary"]
        compare(summary["arms"], scores, task + ": arm scores")
        for stat, value in (("mean_plain_slots", sum(plain_counts)/len(ids)),
                            ("mean_text_extra_slots", sum(extra_counts)/len(ids)), ("fusion_extra_slots", 0)):
            compare(summary[stat], value, task + "." + stat)
        contrasts = [(name, other) for name, other in (("lm_fusion", "lm_no_body"),
                     ("lm_fusion", "lm_text"), ("lm_fusion", "bow_body"), ("thought_short", "thought_zero"))
                     if name in names]
        rebuilt = {a+"-minus-"+b:bootstrap(locked, actions[a], actions[b], ident["seed"]) for a, b in contrasts}
        compare(summary["contrasts"], rebuilt, task + ": paired BA and utility CIs")
        if task == "T2":
            families = {}
            for ix in groups(locked, lambda r: r["family"]):
                rs = [locked[j] for j in ix]
                families[rs[0]["family"]] = {a:metrics(rs,[actions[a][j] for j in ix]) for a in names}
            compare(summary["by_family"], families, task + ": family scores")
        if task == "T4":
            for stat, value in (("thought_mean_tokens", sum(gen_counts)/len(ids)),
                                ("thought_min_tokens", min(gen_counts)), ("thought_max_tokens", max(gen_counts))):
                compare(summary[stat], value, task + "." + stat)
    return marker["summary"], audit, split_ids


def verify(preview):
    manifest_path = LOCK / "manifest.json"
    manifest = read(manifest_path)
    for name, h in manifest["files"].items():
        require(digest(ROOT / name) == h, "lock member: " + name)
    for name in ("tokenizer.json", "config.json"):
        require(digest(CACHE / name) == manifest["anchor_model_files"][name], "anchor file: " + name)
    tok = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    config = read(CACHE / "config.json")
    @lru_cache(maxsize=8192)
    def token_count(text):
        return len(tok.encode(text, add_special_tokens=False).ids)
    ident = read(OUT / "run_identity.json")
    require(ident["lock"] == digest(manifest_path) and ident["backend"] == "SmolLM2-135M" and
            ident["torch_threads"] == 4 and ident["runtime"]["device"] == "cpu" and ident["runtime"]["frozen"] and
            ident["thought_limit"] == 12 and ident["seed"] == 440731, "unexpected Stage 1 identity")
    summaries, audits, seen = {}, {}, set()
    for task in TASKS:
        if preview and not (OUT / f"{task}_complete.json").exists():
            continue
        summaries[task], audits[task], ids = verify_task(task, ident, tok, config, token_count)
        require(not seen.intersection(ids), "duplicate ID across tasks")
        seen.update(ids)
    result = dict(passed=not preview, status="preview" if preview else "passed", lock_sha256=ident["lock"],
                  verifier_sha256=digest(Path(__file__)), tasks=audits, unique_trial_ids=len(seen),
                  pending=[t for t in TASKS if t not in audits], independent_bootstrap_replicates=10000,
                  train_trials=sum(t["splits"]["train"]["rows"] for t in audits.values()),
                  test_trials=sum(t["splits"]["test"]["rows"] for t in audits.values()),
                  checked_arm_decisions=sum(s["rows"] * s["arms"] for t in audits.values() for s in t["splits"].values()))
    if not preview:
        final = read(OUT / "summary.json")
        compare(final["identity"], ident, "consolidated summary identity")
        compare(final["tasks"], summaries, "consolidated summary vs completion markers")
        result["summary_sha256"] = digest(OUT / "summary.json")
        result["markers_sha256"] = {t:digest(OUT/f"{t}_complete.json") for t in TASKS}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    result = verify(args.preview)
    if not args.preview:
        path = OUT / "verification.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        tmp.replace(path)
    print(result["status"], sorted(result["tasks"]), "verified trial IDs:", result["unique_trial_ids"],
          "arm decisions:", result["checked_arm_decisions"], "pending:", result["pending"])


if __name__ == "__main__":
    main()
