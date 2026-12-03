"""Blocked shelter and continuous-state worlds. Only text and body are model inputs.

T1 measures the fraction of eight night watches in protection. T3 integrates
eight sensor/partner observations before evaluating a publicly described gate.
Each pair holds the opportunity fixed. All four opportunities in a T1 world
or a T3 history family reuse exactly the same two bodies.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from random import Random


NIGHT = 8
SITES = {
    ("T1", "train"): (
        "Kevossa Orlanni Savetto Velmora Pirrato Jenissa Lurvallo Denazzo "
        "Morvessa Ussalto Cavioni Pralutta Zennavo Tossona Illvera Nerallo"
    ).split(),
    ("T1", "test"): (
        "Affori Calvona Dovrila Espara Fialetto Gurassa Havori Imbelto "
        "Jorvali Kustena Larocco Merviso Naldera Ospiri Paluna Quessari "
        "Runavia Serrivo Tilonda Urzelli Vospara Waxinna Yalotto Zivessa"
    ).split(),
    ("T3", "train"): (
        "Akevik Bruseda Caskora Davuno Emrikal Fulzeri Gosevi Henkaro "
        "Indega Jasmuro Kelpavi Lersido Mundeki Nespola Orvuki Penzaro"
    ).split(),
    ("T3", "test"): (
        "Amsedi Beraka Cemburi Darsuko Elvodi Femuri Gansedo Huzaro "
        "Irmeka Jomedi Karsuno Lumeti Mazeki Nurado Oziven Pavura "
        "Quelzi Ruzadi Senovi Tecari Ullizo Vonzari Wusani Yedura"
    ).split(),
}

# In both splits the four publicly described contracts implement, respectively,
# full-only, low-only, unconditional access and unconditional loss of protection.
_SHELTER = {
    "train": (
        (
            "To open the rescue pod, your suit battery must be full.",
            "The storm berth only unlocks on a full suit charge.",
        ),
        (
            "Emergency admission to the rescue pod requires a low suit battery.",
            "The storm berth is reserved for suits reporting a low charge.",
        ),
        (
            "The powered rescue pod is unlocked for every suit.",
            "The storm berth has independent power and admits every arrival.",
        ),
        (
            "The rescue pod has lost its seal and cannot protect an occupant.",
            "The storm berth is offline; its torn lining exposes everyone.",
        ),
    ),
    "test": (
        (
            "Only a fully charged suit can energize the entry lock.",
            "Unless your suit carries a full charge, the refuge stays shut.",
        ),
        (
            "A depleted suit triggers priority entry; a full one is turned away.",
            "The refuge admits depleted suits exclusively under its triage rule.",
        ),
        (
            "A pressure-tested refuge grants round-the-clock cover to all arrivals.",
            "The staffed refuge gives every incoming suit a sealed berth.",
        ),
        (
            "An unrepairable pressure leak leaves the refuge unfit for occupancy.",
            "A split seam exposes the entire refuge to the storm overnight.",
        ),
    ),
}
_SHELTER_FRAME = {
    "train": (
        "{entity} shelter dispatch: your current liner protects you for {watches} "
        "of eight watches. ",
        "Shelter assignment, {entity}: your liner has {watches} protected watches "
        "left out of eight. ",
    ),
    "test": (
        "Storm bulletin from {entity}: staying put buys {watches} safe watches "
        "out of eight. ",
        "With eight watches until dawn, the bivouac near {entity} will hold for "
        "only {watches}. ",
    ),
}

_READINESS = {
    "train": (
        "{entity} readiness averages energy, freshness, partner trust and calm; "
        "{focus} counts triple. ",
        "The {entity} crew averages energy, freshness, partner trust and calm, "
        "giving {focus} triple weight. ",
    ),
    "test": (
        "Crew assessment for {entity}: average charge, freedom from fatigue, "
        "confidence in your partner and calm, counting {focus} three times. ",
        "Scouts from {entity} grade charge, freshness, partner reliability and "
        "calm by weighted mean; {focus} gets three shares, the others one each. ",
    ),
}
_FOCUS = {
    "train": ("energy", "freshness", "partner trust", "calm"),
    "test": ("charge", "freshness", "partner reliability", "calm"),
}
_OFFER = {
    "train": (
        (
            "The guide offers a crossing that needs readiness of at least {cut} percent.",
            "Joining the escort requires a minimum readiness of {cut} percent.",
        ),
        (
            "The guide offers recuperation reserved for readiness below {cut} percent.",
            "Joining the relief convoy requires readiness under {cut} percent.",
        ),
    ),
    "test": (
        (
            "The pilot's transfer is feasible at {cut} percent readiness or higher.",
            "Your partner proposes a shift open to crews scoring {cut} percent and above.",
        ),
        (
            "Assisted passage is rationed to crews scoring less than {cut} percent.",
            "Your partner's evacuation offer expires once readiness reaches {cut} percent.",
        ),
    ),
}


def _protection(capacity):
    trace = []
    for _ in range(NIGHT):
        trace.append(int(capacity > 0))
        capacity = max(0, capacity - 1)
    return trace


def _row(task, split, site, passage, endpoint, template, slots, body, traces, **fields):
    utilities = [sum(trace) / NIGHT for trace in traces]
    assert utilities[0] != utilities[1]
    block = f"{task}.{split}.{site}"
    pair = f"{block}.{passage}"
    return dict(
        task=task, split=split, id=f"{pair}.{endpoint}", block=block, pair=pair,
        entity=site, template=template, slots={"entity": site, **slots},
        text=template.format(entity=site, **slots), language="en",
        body=body, utilities=utilities, label=int(utilities[1] > utilities[0]),
        hvs_traces=traces, **fields,
    )


def _shelter_rows(split):
    for i, site in enumerate(SITES["T1", split]):
        watches = (3, 4, 5)[i % 3]
        for kind, variants in enumerate(_SHELTER[split]):
            template = _SHELTER_FRAME[split][(i + kind) % 2] + variants[(i // 2 + kind) % 2]
            for high in (0, 1):
                opens = (bool(high), not high, True, False)[kind]
                traces = [_protection(watches), _protection(NIGHT if opens else 0)]
                yield _row(
                    "T1", split, site, kind, high, template, {"watches": watches},
                    [float(high), 0.0, 0.0, 0.0], traces,
                    contract=("full_only", "low_only", "admit_all", "failed_seal")[kind],
                )


# Inputs are percent observations at eight checkpoints: stored charge, workload,
# units of a 100-unit promise actually delivered by the partner, and alert level.
# Slowly changing partner trust and quickly changing alarm have distinct memory.
_DECAY = (Fraction(2, 3), Fraction(3, 4), Fraction(4, 5), Fraction(1, 2))


def integrate_history(samples):
    values = [Fraction(50)] * 4
    for tick in samples:
        values = [d * prev + (1 - d) * obs for d, prev, obs in zip(_DECAY, values, tick)]
    return [round(value) / 100 for value in values]


def _history_twins(rng, axis, family_number):
    centers = [rng.randint(19, 81) for _ in range(4)]
    centers[axis] = rng.randint(30, 70)
    # Alternating fine/coarse perturbations deliberately include within-bin
    # counterfactuals. Unedited channels share all eight samples exactly.
    delta = (rng.randint(4, 7) if family_number % 2 == 0 else rng.randint(10, 16))
    base = [[c + rng.randint(-6, 6) for c in centers] for _ in range(8)]
    return [[[v + sign * delta if k == axis else v for k, v in enumerate(tick)]
             for tick in base] for sign in (-1, 1)]


def _readiness_sixths(body, axis):
    energy, fatigue, trust, alarm = [round(x * 100) for x in body]
    ready = (energy, 100 - fatigue, trust, 100 - alarm)
    return sum(ready) + 2 * ready[axis]


def _continuous_rows(split):
    seed = 730205 if split == "train" else 910237
    for i, site in enumerate(SITES["T3", split]):
        for family in range(2):
            rng = Random(seed + 71 * i + family)
            axis = (i + 2 * family) % 4
            histories = _history_twins(rng, axis, i + family)
            bodies = [integrate_history(h) for h in histories]
            scores = [_readiness_sixths(b, axis) for b in bodies]
            lo, hi = sorted(scores)
            # Fixed matched-pair construction, identically applied to both
            # splits. These boundaries do not use predictions or fitted weights.
            cross_cut = (lo + hi + 6) // 12
            stable_cut = lo // 6 - 4 if (i + family) % 2 else (hi + 5) // 6 + 4
            assert 0 < stable_cut < 100 and lo < 6 * cross_cut < hi
            for side, cut in enumerate((cross_cut, stable_cut)):
                for direction in (0, 1):
                    variant = (i // 2 + family + side) % 2
                    template = (_READINESS[split][(i + family) % 2] +
                                _OFFER[split][direction][variant])
                    focus = _FOCUS[split][axis]
                    if split == "test" and (i + family) % 2 == 0:
                        focus = ("charge", "freedom from fatigue", "confidence in your partner", "calm")[axis]
                    for endpoint, score in enumerate(scores):
                        eligible = (score >= 6 * cut) != bool(direction)
                        # Holding position protects four watches. The proposed
                        # route adds/loses one further watch per five points of
                        # margin, up to the full eight-watch window.
                        change = min(4, 1 + abs(score - 6 * cut) // 30)
                        proposed = NIGHT // 2 + (change if eligible else -change)
                        yield _row(
                            "T3", split, site, f"{family}.{side}.{direction}", endpoint,
                            template, {"focus": focus, "cut": cut}, bodies[endpoint],
                            [_protection(NIGHT // 2), _protection(proposed)],
                            history=histories[endpoint], focus_axis=axis,
                            cutoff_percent=cut, admission=("at_least", "below")[direction],
                        )


def make_rows():
    rows = []
    for split in ("train", "test"):
        rows.extend(_shelter_rows(split))
        rows.extend(_continuous_rows(split))
    return rows


def verify_worlds(rows):
    """Check closed-form returns, replay histories, and test matched controls."""
    result = {}
    for split in ("train", "test"):
        for task in ("T1", "T3"):
            subset = [r for r in rows if r["split"] == split and r["task"] == task]
            pairs, body_labels = defaultdict(list), defaultdict(Counter)
            for r in subset:
                assert r["template"].format_map(r["slots"]) == r["text"]
                assert all(len(t) == NIGHT and set(t) <= {0, 1} for t in r["hvs_traces"])
                if task == "T1":
                    high = int(r["body"][0])
                    enabled = r["contract"] in (("low_only", "full_only")[high], "admit_all")
                    returns = [r["slots"]["watches"] / 8, float(enabled)]
                else:
                    # Equivalent independent closed-form EMA over past observations.
                    b = []
                    for j, d in enumerate(_DECAY):
                        h = [tick[j] for tick in r["history"]]
                        x = 50 * d ** len(h) + sum((1 - d) * d ** k * obs
                                                   for k, obs in enumerate(reversed(h)))
                        b.append(round(x))
                    assert b == [round(z * 100) for z in r["body"]]
                    ready = [b[0], 100 - b[1], b[2], 100 - b[3]]
                    weights = [3 if j == r["focus_axis"] else 1 for j in range(4)]
                    pct = Fraction(sum(w * v for w, v in zip(weights, ready)), sum(weights))
                    margin = pct - r["cutoff_percent"]
                    sign = 1 if (margin >= 0) == (r["admission"] == "at_least") else -1
                    returns = [0.5, (4 + sign * min(4, 1 + abs(margin) // 5)) / 8]
                assert returns == r["utilities"] and int(returns[1] > returns[0]) == r["label"]
                assert returns == [sum(trace) / 8 for trace in r["hvs_traces"]]
                pairs[r["pair"]].append(r)
                body_labels[tuple(r["body"])][r["label"]] += 1
            coarse_invisible = flips = 0
            for p in pairs.values():
                assert len(p) == 2 and p[0]["text"] == p[1]["text"]
                a, b = p
                if task == "T3":
                    changed = {j for t, u in zip(a["history"], b["history"])
                               for j in range(4) if t[j] != u[j]}
                    assert changed == {a["focus_axis"]}
                    assert [j for j in range(4) if a["body"][j] != b["body"][j]] == list(changed)
                flip = a["label"] != b["label"]
                flips += flip
                coarse_invisible += int(flip and all((x >= .5) == (y >= .5)
                                                   for x, y in zip(a["body"], b["body"])))
            assert len(pairs) == 2 * flips
            assert all(c[0] == c[1] for c in body_labels.values())
            if task == "T3":
                assert coarse_invisible > 0
            result[f"{task}.{split}"] = {
                "rows": len(subset), "blocks": len({r["block"] for r in subset}),
                "should_flip_pairs": flips, "should_not_flip_pairs": len(pairs) - flips,
                "distinct_bodies": len(body_labels), "distinct_values_per_channel":
                [len({b[j] for b in body_labels}) for j in range(4)],
                "flipping_pairs_with_identical_four_median_bits": coarse_invisible,
            }
    return result
