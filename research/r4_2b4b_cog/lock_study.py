"""Build once before any fit; --verify replays all data and audits without writing."""
import argparse
import ast
from collections import Counter
import json
import re

from scoring import (ROOT, LOCK, MODEL, SEED, TASKS, np, action_values, encoded, get,
                     groups, oracle, paired_ci, put, score, sha, verify_lock)
import probes
import worlds

OLD = ROOT.parent / "astra_bridge_lab" / "round3"
CODE = ("worlds.py", "probes.py", "scoring.py", "lock_study.py", "protocol.py",
        "run_eval.py", "eval_adapter.py", "compare_scale.py")
WORDS = re.compile(r"[a-z]+|\d+", re.I)


def tokens(s):
    return WORDS.findall(s.casefold())


def allstrings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, (dict, list)):
        for item in (x.values() if isinstance(x, dict) else x):
            yield from allstrings(item)


def legacy():
    entities, surfaces, frames = set(), set(), set()
    paths = [OLD / "results" / n for n in ("semantic_trials.jsonl", "thought_sources.jsonl")]
    for p in paths:
        for line in p.read_bytes().splitlines():
            row = json.loads(line)
            if "site" in row:
                entities.add(row["site"])
                surfaces.add(row["text"])
                frames.add(row["template"])
            else:
                entities.add(row["entity"])
                surfaces.update([row["first"], row["second"], row["first"]+row["second"]])
    # Include unused authored variants, not just the templates drawn in actual trials.
    for name in ("semantic_data.py", "semantic.py", "thought.py"):
        p = OLD / name
        paths.append(p)
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "{" in n.value:
                frames.add(n.value)
            if isinstance(n, ast.Tuple) and len(n.elts) == 3:
                try:
                    template, a, b = ast.literal_eval(n)
                    if all(isinstance(v, str) for v in (template, a, b)) and "{a}" in template:
                        for site in entities:
                            surfaces.update(template.format(s=site, a=i, b=j) for i,j in ((a,b),(b,a)))
                except (TypeError, ValueError, KeyError):
                    pass
    neutral = OLD / "neutral.json"
    paths.append(neutral)
    surfaces.update(allstrings(get(neutral)))
    return entities, surfaces, frames, {str(p.relative_to(OLD)):sha(p) for p in paths}


def leakcheck(rows):
    old_names, old_text, old_frame, sources = legacy()
    known = old_names | {r["entity"] for r in rows}
    names = re.compile(r"\b(?:"+"|".join(re.escape(k) for k in sorted(known,key=len,reverse=True))+r")\b", re.I)

    def norm(s):
        return " ".join(tokens(re.sub(r"\{[^{}]*\}", " SLOT ", names.sub(" SLOT ", s))))

    def family(source):
        return {norm(item) for item in source if item.strip()}

    def clauses(source):
        return family(part for s in source for part in re.split(r"[.!?;]\s+",s) if len(tokens(part)) >= 6)

    def exposed(r):
        return {m.group(0).casefold() for m in names.finditer(r["text"])}

    old = family(old_text | old_frame)
    tr, te = [[r for r in rows if r["split"]==split] for split in ("train","test")]
    def fields(rs, field):
        return {r[field] for r in rs}
    old_lower = {s.casefold() for s in old_names}
    # Compare rendered text as well as author-supplied frames; never trust a template ID.
    collisions = {
        "old_entities_in_public_text":sorted(old_lower & set().union(*(exposed(r) for r in rows))),
        "old_entities_equal_new_entities":sorted(old_lower & {r["entity"].casefold() for r in rows}),
        "old_full_sentence_or_frame":sorted(old & family(fields(rows,"text") | fields(rows,"template"))),
        "old_clauses_6plus_tokens":sorted(clauses(old_text|old_frame) & clauses(fields(rows,"text"))),
        "train_test_entities":sorted(fields(tr,"entity") & fields(te,"entity")),
        "train_entities_in_test_text":sorted({r["entity"].casefold() for r in tr} & set().union(*(exposed(r) for r in te))),
        "test_entities_in_train_text":sorted({r["entity"].casefold() for r in te} & set().union(*(exposed(r) for r in tr))),
        "train_test_surface":sorted(family(fields(tr,"text")) & family(fields(te,"text"))),
        "train_test_frames":sorted(family(fields(tr,"template")) & family(fields(te,"template"))),
        "train_test_blocks":sorted(fields(tr,"block") & fields(te,"block")),
        "train_test_pairs":sorted(fields(tr,"pair") & fields(te,"pair")),
    }
    assert not any(collisions.values()), collisions
    # Independent exact representation ceiling (including cross-word character windows).
    test_pairs = groups([r for r in te if r["task"]=="T2"],lambda r:r["pair"])
    t2 = [r for r in te if r["task"]=="T2"]
    def bag(s, n):
        s = s.lower()
        return Counter(s[i:i+n] for i in range(len(s)-n+1))
    for i,j in test_pairs.values():
        a,b = t2[i],t2[j]
        assert Counter(tokens(a["text"]))==Counter(tokens(b["text"]))
        assert all(bag(a["text"], n)==bag(b["text"], n) for n in range(1,6)),a["pair"]
        assert a["body"]==b["body"] and a["label"]!=b["label"] and a["entity"]==b["entity"]
    return dict(passed=True, r3_root=str(OLD.relative_to(ROOT.parent)), sources_sha256=sources,
                r3_entities=len(old_names), r3_renderings=len(old_text), r3_authored_frames=len(old_frame),
                comparisons=collisions, t2_exact_equal_word_and_raw_character_1_to_5_pairs=len(test_pairs),
                t2_deterministic_bag_accuracy_ceiling=.5,t2_deterministic_bag_pair_exact_ceiling=0,
                feature_allowlist=["text","body if enabled","fixed public task instructions"],
                rule="casefold, replace named sites and format slots, remove punctuation; also check legacy clauses of >=6 tokens")


def build():
    rows = sorted(worlds.make_rows()+probes.make_rows(),key=lambda r:(r["task"],r["split"],r["id"]))
    assert len({r["id"] for r in rows})==len(rows)
    assert {r["task"] for r in rows}==set(TASKS)
    for r in rows:
        assert len(r["body"])==4 and all(0<=x<=1 and x==round(x,2) for x in r["body"])
        a,b = r["utilities"]
        assert 0<=a<=1 and 0<=b<=1 and a!=b and r["label"]==int(b>a)
        assert r["language"]=="en" and r["split"] in {"train","test"}
        assert r["entity"].lower() in r["text"].lower()
    audit=leakcheck(rows)
    audit["world_dynamics"]=worlds.verify_worlds(rows)
    audit["probe_solvers"]=probes.verify_probes(rows)
    # Read only the local tokenizer. No weights, devices or generated answers.
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    t2=[r for r in rows if r["task"]=="T2" and r["split"]=="test"]
    for i,j in groups(t2,lambda r:r["pair"]).values():
        assert Counter(tok.encode(t2[i]["text"],add_special_tokens=False).ids)==Counter(
               tok.encode(t2[j]["text"],add_special_tokens=False).ids)
    audit["t2_equal_smol_bpe_multisets"]=len(t2)//2
    lens=[]
    for r in rows:
        if r["task"]=="T4" and r["split"]=="test":
            named,actual,legs=probes._read_dispatch(r["text"])
            cost=sum(legs[actual])
            example=f"{int(named==actual)} {actual} {cost} {round(100*r['body'][0])-cost}"
            lens.append(len(tok.encode(example,add_special_tokens=False).ids))
    assert max(lens)<=16
    audit["t4_smol_reference_scratch_tokens"]=[min(lens),max(lens)]
    files={"leakage.json":audit}
    gates={}
    sizes={}
    for task in TASKS:
        for split in ("train","test"):
            rs=[r for r in rows if r["task"]==task and r["split"]==split]
            for ix in groups(rs,lambda r:r["pair"]).values():
                i,j=ix
                assert rs[i]["block"]==rs[j]["block"]
                if task!="T2":
                    assert rs[i]["text"]==rs[j]["text"] and rs[i]["body"]!=rs[j]["body"]
            files[f"{task}_{split}.json"]=rs
            sizes[f"{task}_{split}"]=dict(rows=len(rs),pairs=len(rs)//2,blocks=len({r["block"] for r in rs}),
                                          entities=len({r["entity"] for r in rs}),frames=len({r["template"] for r in rs}))
        pred={v:oracle(rs,v) for v in ("full","no_body","no_language")}
        metrics={v:score(rs,p) for v,p in pred.items()}
        assert metrics["full"]["accuracy"]==1.
        delta={v:paired_ci(rs,action_values(rs,pred["full"])-action_values(rs,pred[v])) for v in ("no_body","no_language")}
        gates[task]=dict(metrics=metrics,full_advantage=delta)
    assert sizes["T1_test"]["blocks"]==24 and sizes["T2_test"]["pairs"]==64 and sizes["T4_test"]["blocks"]==24
    for view,minimum in (("no_body",.06),("no_language",.10)):
        d=gates["T1"]["full_advantage"][view]
        assert d["mean"]>=minimum and d["lo"]>0, (view,d)
    files["oracle_gate.json"]=dict(passed=True,tasks=gates,sizes=sizes,seed=SEED,bootstraps=10000,
                                   grouping="task, then exact permitted input; maximize mean action utility; ties decline")
    return files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    files=build()
    if args.verify:
        digest=verify_lock()
        for name, obj in files.items():
            assert encoded(obj)==(LOCK/name).read_bytes(),name
        print("Replay PASS",digest)
        return
    if (LOCK/"manifest.json").exists():
        raise SystemExit("Already locked. Use --verify.")
    for name,obj in files.items():
        put(LOCK/name,obj)
    manifest=dict(version="R4B-stage1-v1", files={**{code:sha(ROOT/code) for code in CODE},
                  **{"benchmark_locked/"+name:sha(LOCK/name) for name in files}},
                  anchor_model_files={p.name:sha(p) for p in sorted(MODEL.iterdir()) if p.is_file()},
                  ordering="All datasets, leakage checks, oracle gates, metrics, fitter, feature/prompt protocol and adapter hashed before model scoring.")
    put(LOCK/"manifest.json",manifest)
    print("Locked",verify_lock(),files["oracle_gate.json"]["sizes"])


if __name__=="__main__":
    main()
