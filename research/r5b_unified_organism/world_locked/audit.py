"""Verify the fixed English corpus and its historical comparators using only stdlib."""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

if __package__:
    from . import corpus as c
else:
    import corpus as c


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent.parent
WORD = re.compile(r"[a-z]+")
# Closed-class words, including auxiliary verbs, quantifiers and clitics. The
# exact intersection is printed so the choice of exclusions is inspectable.
FUNCTION = set((
    "a about above across after all along although am among an and any anybody anyone anything are around as at away "
    "be because been before behind below beneath beside besides between beyond both but by can cannot could despite did "
    "do does down during each either else everybody every for from had hardly has have he her here hers herself him his "
    "how i if in inside instead into is it its itself like me might mine must my myself near neither never no nobody none "
    "nor not nothing of off on once one only onto or other others our ours out outside over past per rather s she should "
    "since so some somebody someone such t than that the their theirs them themselves then there these they this those "
    "through throughout to toward two under unlike unless until up upon us was we were what whatever when whenever "
    "where whereas whether which while who whom whose why will with within without would you your yours yourself"
).split())


def tokens(text):
    return WORD.findall(text.casefold())


def keys(text):
    return {" ".join(t) for x in [text, *re.split(r"(?<=[.!?])\s+", text.strip())] if (t := tokens(x))}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def line(row):
    return json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n"


def families(split):
    return [*c.SCENES[split], *(r[0] for pool in (c.CLUES, c.APPRAISALS, c.PROPOSALS) for r in pool[split])]


def skeleton(fmt):
    marked = re.sub(r"\{([abs])\}", r" SLOT\1 ", fmt).lower()
    return tuple(w if w in FUNCTION or w.startswith("slot") else "*" for w in tokens(marked))


def history():
    r3 = RESEARCH / 'astra_bridge_lab' / 'round3'
    r4 = RESEARCH / 'r4_2b4b_cog' / 'benchmark_locked'
    fingerprints, vocabulary, entities = {}, set(), set()

    def load(path):
        raw = path.read_bytes()
        fingerprints[path.relative_to(RESEARCH).as_posix()] = sha(raw)
        if path.suffix == '.jsonl':
            return [json.loads(s) for s in raw.decode('utf8').splitlines()]
        return json.loads(raw)

    def ingest(text):
        vocabulary.update(keys(text))

    trials = load(r3 / 'results' / 'semantic_trials.jsonl')
    sites = defaultdict(set)
    for r in trials:
        ingest(r['text'])
        sites[r['split']].add(r['site'])
        entities.add(r['site'].lower())
    # Expand all R3B1 templates, including variants absent in its sampled trials.
    src = r3 / 'semantic_data.py'
    raw = src.read_bytes()
    fingerprints[src.relative_to(RESEARCH).as_posix()] = sha(raw)
    assignments = {n.targets[0].id: n.value for n in ast.parse(raw).body
                   if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    for split, pools in ast.literal_eval(assignments['POOLS']).items():
        for forms in pools:
            for variants in forms:
                for fmt in variants:
                    for site in sites[split]:
                        ingest(fmt.format(s=site))
    for r in load(r3 / 'results' / 'thought_sources.jsonl'):
        ingest(r['first'] + r['second'])
        ingest(r['first'])
        ingest(r['second'])
        entities.add(r['entity'].lower())
    for value in load(r3 / 'neutral.json').values():
        for text in value:
            ingest(text)
    for task in ('T1', 'T2', 'T3', 'T4'):
        for split in ('train', 'test'):
            for r in load(r4 / f'{task}_{split}.json'):
                ingest(r['text'])
                entities.add(r['entity'].lower())
    return vocabulary, entities, fingerprints


def audit(rows):
    assert len(rows) == len({r['text'] for r in rows}) == 960
    by_split = {split: [r for r in rows if r['split'] == split] for split in c.SPLITS}
    words = [{w for r in rs for w in tokens(r['text'])} for rs in by_split.values()]
    shared_words = words[0] & words[1]
    assert not shared_words - FUNCTION, sorted(shared_words - FUNCTION)
    frame_overlap = set(families('train')) & set(families('holdout'))
    skeleton_overlap = set(map(skeleton, families('train'))) & set(map(skeleton, families('holdout')))
    assert not frame_overlap and not skeleton_overlap, (frame_overlap, skeleton_overlap)
    train_keys, hold_keys = ({k for r in rs for k in keys(r['text'])} for rs in by_split.values())
    assert not train_keys & hold_keys
    historical, old_entities, sources = history()
    assert not (train_keys | hold_keys) & historical, sorted((train_keys | hold_keys) & historical)
    train_entities, hold_entities = ({x.lower() for x in c.SITES[s]} for s in c.SPLITS)
    assert len(train_entities) == len(hold_entities) == c.BLOCKS
    assert not train_entities & hold_entities and not (train_entities | hold_entities) & old_entities

    stats = {}
    pair_signature = lambda t: tuple(sorted(Counter(tokens(t)).items()))
    expected = {('scene', 0): 0, ('clue', 0): 2, ('clue', 1): 1, ('social', 0): 4, ('social', 1): 3}
    for r in rows:
        assert c.decode(r['text']) == expected[r['kind'], r['sign']]
    assert c.decode('This observation is not registered.') is None
    for split in c.SPLITS:
        for kind in ('clue', 'social'):
            p0, p1 = (c.rows(split, kind, s) for s in (0, 1))
            counts = defaultdict(Counter)
            for a, b in zip(p0, p1, strict=True):
                assert pair_signature(a) == pair_signature(b)
                for s, t in enumerate((a, b)):
                    counts[pair_signature(t)][s] += 1
            best = sum(max(v.values()) for v in counts.values()) / (len(p0) + len(p1))
            assert best == .5
            stats[split + '/' + kind] = dict(exact_bag_twins=len(p0), unigram_accuracy_ceiling=best)
        for block in range(c.BLOCKS):
            for sign in (0, 1):
                social = [c.block_rows(split, 'social', sign, block, v) for v in range(c.VISITS)]
                assert len(set(social)) == c.VISITS
                frames = [(block % 12 + v) % 12 for v in range(c.VISITS)]
                proposals = [(f + 4 * (block // 12) + v) % 12 for v, f in enumerate(frames)]
                assert len(set(frames)) == len(set(proposals)) == c.VISITS
                for v in range(c.VISITS):
                    scene = c.block_rows(split, 'scene', 0, block, v)
                    for u in range(c.VISITS):
                        clue = c.block_rows(split, 'clue', sign, block, u)
                        assert c.decode(scene + ' ' + clue) == c.decode(clue)
    # Fit a conventional multinomial unigram model on training utterances;
    # deterministically resolving ties makes balanced holdout accuracy auditable.
    fitted = {}
    for kind in ('clue', 'social'):
        cs = [Counter(w for t in c.rows('train', kind, s) for w in tokens(t)) for s in (0, 1)]
        vocab = set(cs[0]) | set(cs[1])
        def predict(t):
            scores = [sum(math.log((counter[w] + 1) / (counter.total() + len(vocab)))
                          for w in tokens(t) if w in vocab) for counter in cs]
            return int(scores[1] > scores[0])
        fitted[kind] = sum(predict(t) == s for s in (0, 1) for t in c.rows('holdout', kind, s)) / 192
        assert fitted[kind] == .5
    return dict(language='en', text_rows=len(rows), train_rows=480, holdout_rows=480,
                blocks_per_split=c.BLOCKS, visits_per_block=c.VISITS, atomic_oracle_readbacks=len(rows),
                distinct_full_observations=len({r['text'] for r in rows}),
                exact_frame_counts={s: len(families(s)) for s in c.SPLITS},
                cross_split_sentence_or_message_overlap=0, cross_block_full_message_overlap=0,
                cross_split_frame_overlap=0, cross_split_function_skeleton_overlap=0,
                cross_split_entity_overlap=0, historical_entity_overlap=0,
                cross_split_content_wordform_overlap=0, shared_function_wordforms=sorted(shared_words),
                historical_sentence_or_message_overlap=0, historical_english_keys_checked=len(historical),
                historical_sources=sources, free_reads_checked=2 * 24 * 2 * 4 * 4,
                bag_audit=stats, heldout_fitted_multinomial_unigram_accuracy=fitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='materialize canonical corpus and its audit')
    args = parser.parse_args()
    rows = list(c.records())
    raw = ''.join(map(line, rows)).encode('ascii')
    report = audit(rows)
    report['observations_sha256'] = sha(raw)
    result = (json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + '\n').encode('ascii')
    for file, data in ((HERE / 'observations.jsonl', raw), (HERE / 'audit.json', result)):
        if args.write:
            file.write_bytes(data)
        elif not file.exists() or file.read_bytes() != data:
            raise SystemExit(f'locked artifact mismatch: {file.name}')
    print(f"{len(rows)} observations; 384 exact-bag pairs; 1536 free reads; zero split/historical overlap. {sha(raw)}")


if __name__ == '__main__':
    main()
