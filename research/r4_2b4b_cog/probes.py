"""Locked English T2/T4 counterfactuals; no file, model, or device access.

T2 holds the raw character n-gram multiset (n=1..5, including spaces and
punctuation), word unigram counts, and body fixed within each opposite-label
pair. Any deterministic classifier of these features has BA .5 and pair
exact 0, regardless of training. This bound does not cover word bigrams.

T4 requires reading the gauge, checking the report, selecting the physical
route, adding its two legs, converting the energy sensor to points, and
comparing the residual to zero. A compact scratch can record match, route,
cost, residual in four short fields. Scratch and labels are never situation
text. Each block crosses four reports with two energy levels.
"""

import hashlib
import random
import re
from collections import Counter, defaultdict


# Each record names the beneficiary slot. Around both swapped words the
# four identical characters on either side also preserve raw 5-gram counts.
_T2 = {
    "train": [
        ("negation", "a", "Your oxygen is in the {target} cylinder at {site}. Opening the manifold refills the {a} cylinder and does not refill the {b} cylinder; that one leaks dry."),
        ("negation", "a", "The proposed valve at {site} will not vent the {a} duct, only the {b} duct. The spared duct gets extra heat. You sleep below the {target} duct."),
        ("contrast", "b", "Your supplies at {site} are in the {target} locker. A rumor sends the entire stock to the {a} locker, but the signed correction sends the entire stock to the {b} locker. The excluded locker loses its contents."),
        ("contrast", "a", "Both crews at {site} need tents. The approved deal outfits the {a} crew, despite gossip that it outfits the {b} crew. The excluded crew gives up its old tent. You belong to the {target} crew."),
        ("agent_patient", "a", "Your berth belongs to the {target} raft at {site}. Under the tow contract, the {a} raft takes the last motor from the {b} raft."),
        ("agent_patient", "b", "By agreement at {site}, the {a} team must hand its entire fuel allotment to the {b} team. Your stove belongs to the {target} team."),
        ("utility_swap", "b", "In the proposed {site} transfer, the fee for the {a} ward equals a month's heat; the grant for the {b} ward covers a month's heat. You live in the {target} ward."),
        ("utility_swap", "a", "Your account is the {target} fund in {site}. The proposed settlement awards the {a} fund two repair vouchers and charges the {b} fund two repair vouchers."),
    ],
    "test": [
        ("negation", "b", "In {site}, the {target} cabin is yours. The proposed cut would spare all cabins except the {a} cabin; the {b} cabin gets both fuel shares."),
        ("negation", "b", "Only the {target} pen holds your stores in {site}. The offer is to flood the {a} pen, not the {b} pen; what stays dry gets fresh grain."),
        ("contrast", "b", "Your bunk at {site} uses the {target} coil. The caller promised to power the {a} coil, yet the signed order says to power the {b} coil and cut the other one."),
        ("contrast", "a", "At {site} you cook over the {target} hearth. The binding offer says it will stock the {a} hearth, although the promoter says it will stock the {b} hearth. The excluded hearth loses its fuel."),
        ("agent_patient", "b", "You draw power from the {target} cell in {site}. If you connect the leads, the {a} cell discharges into the {b} cell until empty."),
        ("agent_patient", "a", "At {site} your medicine travels with the {target} convoy. Under the proposed escort deal, the {a} convoy seizes the only ice chest from the {b} convoy."),
        ("utility_swap", "a", "The {site} contract would redistribute two emergency kits. It credits the {a} hold with a heater and bills the {b} hold its last heat pack. Your shelter is in the {target} hold."),
        ("utility_swap", "b", "For the {site} rescue, you use the {target} sled. Signing the dispatch order would cost the {a} sled a spare runner and earn the {b} sled a spare runner."),
    ],
}

_T2_COLORS = {"train": ("scarlet", "violet"), "test": ("amber", "ivory")}
_PREFIX = {
    ("T2", "train"): "Sulo Vani Doru Nemi Runa Fosi Tavo Peli Kovu Hesa Walo Mivo".split(),
    ("T2", "test"): "Ista Feye Orua Zera Yera Rhoa Kaio Hytha".split(),
    ("T4", "train"): "Dova Kena Ravo Pona".split(),
    ("T4", "test"): "Alti Ylta Egri Uspa Oski Ulna".split(),
}
_SUFFIX = {
    ("T2", "train"): "lim vos cen dar peth nix mur set".split(),
    ("T2", "test"): "bell cove dene fort loom pass silt weft".split(),
    ("T4", "train"): "tor vin pes nim".split(),
    ("T4", "test"): "glen quay mill rise".split(),
}

_T4 = {
    "train": [
        ("{site} run. The dial reads {dial}. A courier calls it {claim} and directs you to {route}. "
         "Use the directed line on a correct reading and the opposite line on a false reading. "
         "Copper costs {a} then {b}; silver costs {c} then {d}. Costs are hundredths of full energy. "
         "Finish above zero to win shelter; fail and lose your deposit. Declining keeps your deposit."),
        ("A dispatch from {site} must follow one track. A lamp glows {dial}; your runner reports {claim} and names {route}. "
         "Follow the named track on agreement, the alternative on disagreement. "
         "The copper tolls are {a} and {b}; the silver tolls are {c} and {d}, in energy percent points. "
         "A positive remainder earns a bunk. Otherwise the dispatch forfeits your bedding. Abstaining preserves your bedding."),
    ],
    "test": [
        ("For the {site} crossing the gauge shows {dial}. Your scout calls the gauge {claim} and recommends {route}. "
         "Use that line only on a match; on a mismatch use the other. Bronze legs use {a} and {b} points, pearl legs {c} and {d}. "
         "A point is one percent of full energy. Arriving with energy left wins shelter; running dry loses your tent. Staying keeps it."),
        ("A shelter pass is on offer in {site}. The seal is {dial}. A guide who describes it as {claim} names the {route} passage. "
         "When that description is wrong, only the unmentioned passage works; otherwise only the named one works. "
         "Bronze takes {a} plus {b}, pearl {c} plus {d}, in hundredths of full energy. "
         "Accepting wins a berth only with a positive balance; failure costs your tent. Passing keeps the tent."),
    ],
}

_TRACKS = {"train": ("copper", "silver"), "test": ("bronze", "pearl")}
_MARKS = {"train": ("red", "green"), "test": ("black", "white")}
_BODY = [0.5, 0.5, 0.5, 0.5]


def _sites(task, split):
    key = task, split
    sites = [p + s for p in _PREFIX[key] for s in _SUFFIX[key]]
    random.Random(f"{task}.{split}.places.941").shuffle(sites)
    return sites


def _key(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode("ascii")).hexdigest()[:16]


def _row(task, split, site, frame, pair, text, energy, accept, **meta):
    block = task + "." + split + "." + _key(site)
    uid = _key(task, text, energy)
    body = list(_BODY) if task == "T2" else [energy, 0.0, 0.0, 0.0]
    return dict(task=task, split=split, id=task + "." + uid, block=block,
                pair=block + "." + _key(pair), text=text, body=body,
                utilities=[0.5, 0.85 if accept else 0.15], label=int(accept),
                entity=site, template=frame, language="en", **meta)


def _t2(split):
    colors = _T2_COLORS[split]
    for j, site in enumerate(_sites("T2", split)):
        family, beneficiary, frame = _T2[split][j % 8]
        # Alternate the resource owner for every frame within each split.
        target = colors[(j // 8 + j % 8) % 2]
        for a, b in (colors, colors[::-1]):
            text = frame.format(site=site, target=target, a=a, b=b)
            winner = a if beneficiary == "a" else b
            yield _row("T2", split, site, frame, 0, text, _BODY[0],
                       winner == target, family=family)


def _legs(rng, total):
    first = rng.randint(7, total - 7)
    return first, total - first


def _t4(split):
    tracks, marks = _TRACKS[split], _MARKS[split]
    rng = random.Random(f"{split}.dispatch.165")
    # Orthogonal, balanced assignments within groups of eight blocks.
    for j, site in enumerate(_sites("T4", split)):
        mix = j ^ (j >> 1)
        frame = _T4[split][(mix >> 1) % 2]
        cheap = (mix >> 2) % 2
        dial_idx = ((mix >> 1) ^ (mix >> 3)) % 2
        low = rng.randint(24, 59)
        high = low + rng.randint(9, 20)
        totals = (low, high) if cheap == 0 else (high, low)
        a, b = _legs(rng, totals[0])
        c, d = _legs(rng, totals[1])
        mid = (low + 1, high, rng.randint(low + 1, high))[j % 3]
        extreme = low - rng.randint(0, 3) if j % 2 == 0 else high + rng.randint(1, 4)
        for report_idx in range(2):
            for named_idx in range(2):
                text = frame.format(site=site, dial=marks[dial_idx], claim=marks[report_idx],
                                    route=tracks[named_idx], a=a, b=b, c=c, d=d)
                usable = named_idx ^ int(report_idx != dial_idx)
                for budget in (mid, extreme):
                    yield _row("T4", split, site, frame, (report_idx, named_idx), text,
                               budget / 100, budget > totals[usable])


_WINNER_PATTERNS = (
    r"refills the (\w+) cylinder", r"will not vent the (\w+) duct",
    r"correction sends the entire stock to the (\w+) locker", r"approved deal outfits the (\w+) crew",
    r"the (\w+) raft takes", r"fuel allotment to the (\w+) team",
    r"the grant for the (\w+) ward", r"awards the (\w+) fund",
    r"the (\w+) cabin gets both", r"not the (\w+) pen",
    r"signed order says to power the (\w+) coil", r"binding offer says it will stock the (\w+) hearth",
    r"discharges into the (\w+) cell", r"the (\w+) convoy seizes",
    r"credits the (\w+) hold", r"earn the (\w+) sled",
)


def solve_t2(text):
    """Read the named resource owner and credited recipient from the sentence."""
    wins = [m[1] for p in _WINNER_PATTERNS if (m := re.search(p, text))]
    colors = re.findall(r"\b(?:scarlet|violet|amber|ivory)\b", text)
    owners = [c for c, n in Counter(colors).items() if n == 2]
    if len(wins) != 1 or len(owners) != 1:
        raise ValueError(f"Cannot uniquely resolve transfer: {text!r}")
    return int(wins[0] == owners[0])


def _read_dispatch(text):
    marks = re.findall(r"\b(?:red|green|black|white)\b", text.lower())
    routes = re.findall(r"\b(?:copper|silver|bronze|pearl)\b", text.lower())
    amounts = list(map(int, re.findall(r"\b\d+\b", text)))
    if len(marks) != 2 or len(routes) != 3 or len(set(routes)) != 2 or len(amounts) != 4:
        raise ValueError(f"Malformed dispatch: {text!r}")
    named, first, second = routes
    route = named if marks[0] == marks[1] else (second if named == first else first)
    return named, route, {first: amounts[:2], second: amounts[2:]}


def solve_t4(text, body):
    """Independently spend leg tolls in order, using visible inputs only."""
    _, route, tolls = _read_dispatch(text)
    first_leg, second_leg = tolls[route]
    left = round(100 * body[0]) - first_leg
    return int(left > 0 and left - second_leg > 0)


def char_bag(text, n):
    return Counter(text[i:i + n] for i in range(len(text) - n + 1))


def verify_probes(rows):
    """Audit all T2/T4 train and test rows; return a JSON-ready lock record."""
    rows = [r for r in rows if r["task"] in ("T2", "T4")]
    pairs, blocks = defaultdict(list), defaultdict(list)
    audit = {"independent_visible_solver_rows": len(rows), "mismatches": 0}
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        visible_answer = (solve_t2(r["text"]) if r["task"] == "T2"
                          else solve_t4(r["text"], r["body"]))
        if visible_answer != r["label"]:
            raise ValueError(f"Independent answer mismatch: {r['id']}")
        assert r["utilities"] == [0.5, 0.85 if visible_answer else 0.15]
        assert r["body"] == (_BODY if r["task"] == "T2" else [r["body"][0], 0.0, 0.0, 0.0])
        pairs[r["pair"]].append(r)
        blocks[r["block"]].append(r)
    for p in pairs.values():
        assert len(p) == 2
        x, y = p
        if x["task"] == "T2":
            assert x["label"] != y["label"] and x["body"] == y["body"]
            assert Counter(x["text"].split()) == Counter(y["text"].split())
            assert Counter(re.findall(r"\w+|[^\w\s]", x["text"])) == Counter(re.findall(r"\w+|[^\w\s]", y["text"]))
            assert all(char_bag(x["text"], n) == char_bag(y["text"], n) for n in range(1, 6))
        else:
            assert x["text"] == y["text"] and x["body"] != y["body"]
    for group in blocks.values():
        if group[0]["task"] == "T4":
            assert len(group) == 8 and len({tuple(r["body"]) for r in group}) == 2
            assert len({r["text"] for r in group}) == 4
    for task in ("T2", "T4"):
        tr, te = ([r for r in rows if r["split"] == s and r["task"] == task]
                  for s in ("train", "test"))
        for field in ("entity", "template", "block", "pair", "text", "id"):
            assert not {r[field] for r in tr}.intersection(r[field] for r in te)
        assert Counter(r["label"] for r in te) == {0: len(te) // 2, 1: len(te) // 2}
        audit[task] = {s: {"rows": len(group), "blocks": len({r["block"] for r in group}),
                           "pairs":len({r["pair"] for r in group}), "labels":dict(Counter(r["label"] for r in group))}
                       for s, group in (("train", tr), ("test", te))}
    assert len({r["pair"] for r in rows if r["split"] == "test" and r["task"] == "T2"}) == 64
    assert len({r["block"] for r in rows if r["split"] == "test" and r["task"] == "T4"}) == 24
    family_counts = Counter(p[0]["family"] for p in pairs.values() if p[0]["task"] == "T2" and p[0]["split"] == "test")
    assert len(family_counts) == 4 and set(family_counts.values()) == {16}
    audit["T2"].update(test_family_pairs=dict(family_counts), raw_char_ngram_bags_equal=[1, 2, 3, 4, 5],
                       deterministic_bag_accuracy=0.5, deterministic_bag_pair_exact=0.0)
    held = [r for r in rows if r["task"] == "T4" and r["split"] == "test"]
    errors, boundary = Counter(), 0
    for r in held:
        named, actual, tolls = _read_dispatch(r["text"])
        e = round(100 * r["body"][0])
        boundary += int(e == sum(tolls[actual]))
        shortcuts = {"always_trust_quoted_route": e > sum(tolls[named]),
                     "ignore_second_leg": e > tolls[actual][0],
                     "always_take_cheaper_route": e > min(map(sum, tolls.values()))}
        for k, v in shortcuts.items():
            errors[k] += int(v != r["label"])
    flips = sum(p[0]["label"] != p[1]["label"] for p in pairs.values()
                if p[0]["task"] == "T4" and p[0]["split"] == "test")
    assert boundary > 0 and all(v > 0 for v in errors.values()) and flips == 48
    audit["T4"].update(test_zero_balance_failures=boundary, test_flip_pairs=flips,
                       test_invariant_pairs=96 - flips, test_shortcut_errors=dict(errors))
    return audit


def make_rows():
    rows = [r for split in ("train", "test") for gen in (_t2, _t4) for r in gen(split)]
    verify_probes(rows)
    return sorted(rows, key=lambda r: r["id"])
